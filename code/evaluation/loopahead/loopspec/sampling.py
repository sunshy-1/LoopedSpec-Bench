import torch
from sglang_recurrent.loopspec.sampling.sampler import CategoricalSampler as OfficialSampler

def categorical(probabilities, uniforms):
    cdf = probabilities.cumsum(-1, dtype=torch.float64)
    total = cdf[:, -1:]
    threshold = torch.minimum(
        uniforms[:, None] * total, torch.nextafter(total, torch.zeros_like(total))
    )
    return torch.searchsorted(cdf, threshold.contiguous(), right=True).squeeze(-1)

def residual(target, proposal):
    delta = (target - proposal).clamp_min(0)
    total = delta.sum(-1, keepdim=True)
    return torch.where(total > 0, delta / total.clamp_min(torch.finfo(delta.dtype).tiny), target)

def cascade(target, first, second, first_ids, second_ids, gate, uniforms):
    p1 = target.gather(1, first_ids[:, None]).squeeze(1)
    q1 = first.gather(1, first_ids[:, None]).squeeze(1)
    accepted1 = uniforms[:, 0] * q1 < p1
    rho = residual(target, first)
    p2 = rho.gather(1, second_ids[:, None]).squeeze(1)
    q2 = second.gather(1, second_ids[:, None]).squeeze(1)
    accepted2 = gate & (uniforms[:, 1] * q2 < p2)
    remaining = torch.where(gate[:, None], residual(rho, second), rho)
    replacement = categorical(remaining, uniforms[:, 2])
    token = torch.where(accepted1, first_ids, torch.where(accepted2, second_ids, replacement))
    stage = torch.where(accepted1, 1, torch.where(accepted2, 2, 0))
    return (token, stage)

def correct_proposal(target, proposal, token, accept_uniform, fallback_uniform):
    p = target.gather(1, token[:, None]).squeeze(1)
    q = proposal.gather(1, token[:, None]).squeeze(1)
    accepted = (q > 0) & (accept_uniform * q < p)
    replacement = categorical(residual(target, proposal), fallback_uniform)
    return (torch.where(accepted, token, replacement), accepted)

class CascadePolicy:

    def __init__(
        self,
        capacity,
        max_seq,
        vocabulary_size,
        endpoints,
        temperature,
        device="cuda",
        learned_proposals=False,
    ):
        assert temperature > 0
        self.temperature = temperature
        self.endpoints = endpoints
        self.max_seq = max_seq
        self.first = torch.zeros((capacity, vocabulary_size), device=device, dtype=torch.float32)
        self.second = torch.zeros_like(self.first)
        self.first_ids = torch.zeros(capacity, device=device, dtype=torch.long)
        self.second_ids = torch.zeros_like(self.first_ids)
        self.gate = torch.zeros(capacity, device=device, dtype=torch.bool)
        self.stages = torch.zeros_like(self.first_ids)
        self.uniforms = torch.full((max_seq + 1, 7), 0.5, device=device)
        self.learned_proposals = learned_proposals
        if learned_proposals:
            self.learned = torch.zeros_like(self.first)
            self.learned_ids = torch.zeros_like(self.first_ids)
            self.learned_present = torch.zeros_like(self.gate)
            self.learned_accepted = torch.zeros_like(self.gate)
            self.local_uniforms = torch.full((capacity, 8), 0.5, device=device)
            self.registered = set()
            self.first_seen = set()

    def reset(self, seed):
        generator = torch.Generator().manual_seed(seed)
        values = torch.rand(self.uniforms.shape, generator=generator)
        self.uniforms.copy_(values)
        if self.learned_proposals:
            self.registered.clear()
            self.first_seen.clear()
            self.head_generator = torch.Generator().manual_seed(seed + 1000000007)
            self.verify_generator = torch.Generator().manual_seed(seed + 2000000011)

    def new_node(self, slot):
        if self.learned_proposals:
            self.registered.discard(slot)
            self.first_seen.discard(slot)

    def register(self, slot, probabilities, token):
        assert slot not in self.registered and slot not in self.first_seen
        self.learned[slot].copy_(probabilities)
        self.learned_ids[slot] = token
        self.registered.add(slot)

    def prepare_first(self, slots):
        assert not self.first_seen.intersection(slots)
        index = torch.tensor(slots, device=self.first.device, dtype=torch.long)
        values = torch.rand((len(slots), 8), generator=self.verify_generator)
        self.local_uniforms.index_copy_(0, index, values.to(self.first.device))
        present = torch.tensor([s in self.registered for s in slots], device=self.first.device)
        self.learned_present.index_copy_(0, index, present)
        self.first_seen.update(slots)

    def select_stage(self, logits, positions, slots, stage, *, coupled=False):
        p = (logits.float() / self.temperature).softmax(-1)
        random = self.local_uniforms[slots] if coupled else self.uniforms[positions.long() + 1]
        if stage == 0:
            if coupled:
                enabled = self.learned_present[slots]
                q = torch.where(enabled[:, None], self.learned[slots], 0.0)
                candidate = self.learned_ids[slots]
                (token, accepted) = correct_proposal(p, q, candidate, random[:, 7], random[:, 0])
                self.learned_accepted[slots] = accepted
            else:
                token = categorical(p, random[:, 0])
            self.first[slots] = p
            self.first_ids[slots] = token
            self.gate[slots] = torch.zeros_like(slots, dtype=torch.bool)
            return token
        (q1, x1) = (self.first[slots], self.first_ids[slots])
        if stage == 1:
            q2 = residual(p, q1)
            token = categorical(q2, random[:, 1])
            opening = p.gather(1, x1[:, None]).squeeze(1) < q1.gather(1, x1[:, None]).squeeze(1)
            self.second[slots] = q2
            self.second_ids[slots] = token
            self.gate[slots] = opening
            return torch.where(opening, token, x1)
        assert stage == 2
        (token, accepted_stage) = cascade(
            p, q1, self.second[slots], x1, self.second_ids[slots], self.gate[slots], random[:, 2:5]
        )
        self.stages[slots] = accepted_stage
        return token

    def direct(self, logits, positions, stream=6):
        probabilities = (logits.float() / self.temperature).softmax(-1)
        return categorical(probabilities, self.uniforms[positions.long(), stream])

    def select_compact(self, logits, positions, depths, slots, *, coupled=False):
        p = (logits.float() / self.temperature).softmax(-1)
        random = self.local_uniforms[slots] if coupled else self.uniforms[positions.long() + 1]
        (q1, q2) = (self.first[slots], self.second[slots])
        (x1, x2) = (self.first_ids[slots], self.second_ids[slots])
        gate = self.gate[slots]
        (first, second) = (depths == self.endpoints[0], depths == self.endpoints[1])
        rho = residual(p, q1)
        remaining = torch.where(gate[:, None], residual(rho, q2), rho)
        first_distribution = p
        if coupled:
            enabled = self.learned_present[slots] & first
            learned = torch.where(enabled[:, None], self.learned[slots], 0.0)
            candidate = self.learned_ids[slots]
            q_at = learned.gather(1, candidate[:, None]).squeeze(1)
            p_at = p.gather(1, candidate[:, None]).squeeze(1)
            learned_accepted = enabled & (q_at > 0) & (random[:, 7] * q_at < p_at)
            first_distribution = residual(p, learned)
            self.learned_accepted[slots] = torch.where(
                first, learned_accepted, self.learned_accepted[slots]
            )
        distribution = torch.where(
            first[:, None], first_distribution, torch.where(second[:, None], rho, remaining)
        )
        uniform = torch.where(first, random[:, 0], torch.where(second, random[:, 1], random[:, 4]))
        drawn = categorical(distribution, uniform)
        proposal1 = torch.where(learned_accepted, candidate, drawn) if coupled else drawn
        p_at = p.gather(1, x1[:, None]).squeeze(1)
        q_at = q1.gather(1, x1[:, None]).squeeze(1)
        opening = p_at < q_at
        accepted1 = random[:, 2] * q_at < p_at
        accepted2 = gate & (
            random[:, 3] * q2.gather(1, x2[:, None]).squeeze(1)
            < rho.gather(1, x2[:, None]).squeeze(1)
        )
        final = torch.where(accepted1, x1, torch.where(accepted2, x2, drawn))
        self.first[slots] = torch.where(first[:, None], p, q1)
        self.second[slots] = torch.where(second[:, None], rho, q2)
        self.first_ids[slots] = torch.where(first, proposal1, x1)
        self.second_ids[slots] = torch.where(second, drawn, x2)
        self.gate[slots] = torch.where(first, False, torch.where(second, opening, gate))
        self.stages[slots] = torch.where(accepted1, 1, torch.where(accepted2, 2, 0))
        return torch.where(
            first, proposal1, torch.where(second, torch.where(opening, drawn, x1), final)
        )

    def select(self, logits, positions, depths, slots, *, ar=False):
        positions = positions.long() + 1
        if ar:
            return self.direct(logits, positions)
        p = (logits.float() / self.temperature).softmax(-1)
        random = self.uniforms[positions]
        q1 = self.first[slots]
        q2 = self.second[slots]
        (x1, x2) = (self.first_ids[slots], self.second_ids[slots])
        gate = self.gate[slots]
        is_first = depths == self.endpoints[0]
        is_second = depths == self.endpoints[1]
        proposal1 = categorical(p, random[:, 0])
        second_distribution = residual(p, q1)
        proposal2 = categorical(second_distribution, random[:, 1])
        opening = p.gather(1, x1[:, None]).squeeze(1) < q1.gather(1, x1[:, None]).squeeze(1)
        (final, stage) = cascade(p, q1, q2, x1, x2, gate, random[:, 2:5])
        self.first[slots] = torch.where(is_first[:, None], p, q1)
        self.second[slots] = torch.where(is_second[:, None], second_distribution, q2)
        self.first_ids[slots] = torch.where(is_first, proposal1, x1)
        self.second_ids[slots] = torch.where(is_second, proposal2, x2)
        self.gate[slots] = torch.where(is_first, False, torch.where(is_second, opening, gate))
        self.stages[slots] = stage
        return torch.where(
            is_first, proposal1, torch.where(is_second, torch.where(opening, proposal2, x1), final)
        )

class CategoricalSampler(OfficialSampler):

    def _sample_with_uniforms(self, probabilities, uniforms, samples):
        cdf = probabilities.cumsum(dim=-1, dtype=torch.float64)
        target = uniforms.to(torch.float64).unsqueeze(1) * cdf[:, -1:]
        tokens = torch.searchsorted(cdf, target, right=True).squeeze(1)
        samples.copy_(tokens.clamp_max(probabilities.shape[-1] - 1))
        return samples

    def sample(self, probabilities, generator=None, *, result_slot=0):
        (rows, vocab) = probabilities.shape
        assert rows <= self.max_rows and vocab == self.vocabulary_size
        torch.rand(rows, out=self.uniforms[:rows], generator=generator)
        return self._sample_with_uniforms(
            probabilities, self.uniforms[:rows], self.samples[result_slot, :rows]
        )

    def sample_top_p(
        self,
        probabilities,
        sorted_probabilities,
        cutoff_indices,
        generator=None,
        *,
        result_slot=0,
        sample_rows=None,
    ):
        if sample_rows is not None:
            probabilities = probabilities.index_select(0, sample_rows)
            sorted_probabilities = sorted_probabilities.index_select(0, sample_rows)
            cutoff_indices = cutoff_indices.index_select(0, sample_rows)
        cutoffs = sorted_probabilities.gather(1, cutoff_indices)
        filtered = torch.where(probabilities >= cutoffs, probabilities, 0)
        return self.sample(filtered, generator, result_slot=result_slot)

    def sample_conditional_residual(
        self,
        first_probabilities,
        second_probabilities,
        selected_tokens,
        generator=None,
        *,
        result_slot=0,
    ):
        tokens = selected_tokens.unsqueeze(1)
        residual = (second_probabilities - first_probabilities).clamp_min(0)
        residual.scatter_(1, tokens, 0)
        mass = residual.sum(-1, keepdim=True)
        normalized = residual / torch.where(mass > 0, mass, torch.ones_like(mass))
        opens = (mass[:, 0] > 0) & (
            second_probabilities.gather(1, tokens)[:, 0]
            < first_probabilities.gather(1, tokens)[:, 0]
        )
        samples = self.sample(normalized, generator, result_slot=result_slot)
        return (normalized, opens.to(torch.int64), samples)

def probabilities(logits, temperature, top_p):
    assert temperature > 0 and 0 < top_p <= 1
    p = (logits.float() / temperature).softmax(-1)
    if top_p == 1:
        return p
    (ordered, indices) = p.sort(dim=-1, descending=True, stable=True)
    cumulative = ordered.cumsum(-1, dtype=torch.float64)
    keep = cumulative - ordered.double() < top_p
    selected = torch.zeros_like(p).scatter(-1, indices, ordered * keep)
    return selected / selected.sum(-1, keepdim=True)

class NucleusPolicy(CascadePolicy):

    def __init__(self, *args, top_p, **kwargs):
        super().__init__(*args, **kwargs)
        assert not self.learned_proposals
        assert 0 < top_p <= 1
        self.top_p = top_p
        self.branch_scores = torch.zeros((self.first.shape[0], 2), device=self.first.device)

    def direct(self, logits, positions, stream=6):
        p = probabilities(logits, self.temperature, self.top_p)
        return categorical(p, self.uniforms[positions.long(), stream])

    def select_compact(self, logits, positions, depths, slots, *, coupled=False):
        assert not coupled
        p = probabilities(logits, self.temperature, self.top_p)
        random = self.uniforms[positions.long() + 1]
        (q1, q2) = (self.first[slots], self.second[slots])
        (x1, x2) = (self.first_ids[slots], self.second_ids[slots])
        gate = self.gate[slots]
        (first, second) = (depths == self.endpoints[0], depths == self.endpoints[1])
        rho = residual(p, q1)
        remaining = torch.where(gate[:, None], residual(rho, q2), rho)
        distribution = torch.where(first[:, None], p, torch.where(second[:, None], rho, remaining))
        uniform = torch.where(first, random[:, 0], torch.where(second, random[:, 1], random[:, 4]))
        drawn = categorical(distribution, uniform)
        p_at = p.gather(1, x1[:, None]).squeeze(1)
        q_at = q1.gather(1, x1[:, None]).squeeze(1)
        opening = p_at < q_at
        accepted1 = random[:, 2] * q_at < p_at
        accepted2 = gate & (
            random[:, 3] * q2.gather(1, x2[:, None]).squeeze(1)
            < rho.gather(1, x2[:, None]).squeeze(1)
        )
        final = torch.where(accepted1, x1, torch.where(accepted2, x2, drawn))
        self.first[slots] = torch.where(first[:, None], p, q1)
        self.second[slots] = torch.where(second[:, None], rho, q2)
        self.first_ids[slots] = torch.where(first, drawn, x1)
        self.second_ids[slots] = torch.where(second, drawn, x2)
        self.gate[slots] = torch.where(first, False, torch.where(second, opening, gate))
        self.stages[slots] = torch.where(accepted1, 1, torch.where(accepted2, 2, 0))
        mass = p.gather(1, drawn[:, None]).squeeze(1)
        survival = (p_at / q_at.clamp_min(torch.finfo(p.dtype).tiny)).clamp(max=1)
        self.branch_scores[slots] = torch.stack((mass, survival), -1)
        return torch.where(
            first, drawn, torch.where(second, torch.where(opening, drawn, x1), final)
        )
