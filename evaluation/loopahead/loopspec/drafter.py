import torch
from torch import nn
from torch.nn import functional as F
from loopspec.utils import DEPTH_INDEX, DEPTHS

class DraftBlock(nn.Module):

    def __init__(self, dim, intermediate, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-06)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attention_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=1e-06)
        self.gate = nn.Linear(dim, intermediate, bias=False)
        self.up = nn.Linear(dim, intermediate, bias=False)
        self.down = nn.Linear(intermediate, dim, bias=False)

    def forward(self, x):
        (b, length, dim) = x.shape
        (q, k, v) = (
            self.qkv(self.norm1(x)).view(b, length, 3, self.heads, dim // self.heads).unbind(2)
        )
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.attention_out(y.transpose(1, 2).reshape(b, length, dim))
        z = self.norm2(x)
        return x + self.down(F.silu(self.gate(z)) * self.up(z))

class BlockDrafter(nn.Module):

    def __init__(self, config, variant, embedding_weight, head_weight):
        super().__init__()
        self.config = dict(config)
        self.variant = variant
        self.depth = DEPTHS[variant]
        self.register_buffer("embedding_weight", embedding_weight.detach(), persistent=False)
        self.register_buffer("head_weight", head_weight.detach(), persistent=False)
        (dim, target_dim) = (config["hidden_size"], head_weight.shape[1])
        self.fuse = nn.Linear(2 * target_dim, dim, bias=False)
        self.anchor_projection = nn.Linear(target_dim, dim, bias=False)
        self.position = nn.Embedding(config["window"] + config["max_drafts"], dim)
        self.depth_embedding = nn.Embedding(4, dim)
        self.blocks = nn.ModuleList(
            [
                DraftBlock(dim, config["intermediate_size"], config["num_heads"])
                for _ in range(config["num_layers"])
            ]
        )
        self.norm = nn.RMSNorm(dim, eps=1e-06)
        self.output = nn.Linear(dim, target_dim, bias=False)
        nn.init.normal_(self.position.weight, std=0.02)
        nn.init.normal_(self.depth_embedding.weight, std=0.02)
        nn.init.zeros_(self.output.weight)

    def hidden_states(self, features, anchors, horizons=None):
        horizons = self.config["max_drafts"] if horizons is None else horizons
        index = DEPTH_INDEX[self.depth]
        current = features[:, :, index]
        if self.variant == "r12":
            previous = features[:, :, 0]
        elif self.variant == "delta12":
            previous = current - features[:, :, 0]
        else:
            previous = current
        window = current.shape[1]
        positions = self.position.weight
        memory = self.fuse(torch.cat([current, previous], dim=-1))
        memory = memory + positions[:window]
        anchor = self.anchor_projection(F.embedding(anchors, self.embedding_weight))
        queries = (
            anchor[:, None]
            + memory[:, -1:]
            + positions[window : window + horizons]
            + self.depth_embedding.weight[self.depth - 1]
        )
        x = torch.cat([memory, queries], dim=1)
        for layer in self.blocks:
            x = layer(x)
        return current[:, -1:] + self.output(self.norm(x[:, window:]))

    def forward(self, features, anchors, horizons=None):
        return F.linear(self.hidden_states(features, anchors, horizons), self.head_weight)

class DraftRunner:

    @torch.inference_mode()
    def __init__(self, model, engine, widths=(2, 4, 8)):
        self.model = model.eval().requires_grad_(False)
        self.depth = model.depth
        self.engine = engine
        self.graphs = {}
        window = model.config["window"]
        available = {1: [0, 0, 0], 2: [0, 1, 1], 4: [0, 1, 3]}[self.depth]
        self.feature_depths = torch.tensor(available, device="cuda")
        for width in widths:
            positions = torch.arange(window, device="cuda")
            anchor = torch.zeros(1, dtype=torch.long, device="cuda")

            def forward():
                features = engine.features[
                    self.feature_depths[:, None], positions[None, :]
                ].permute(1, 0, 2)[None]
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    return self.model(features, anchor, width - 1).argmax(-1)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = forward()
            self.graphs[width] = (graph, positions, anchor, output)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def propose(self, end_position, anchor_id, width):
        (graph, positions, anchor, output) = self.graphs[width]
        window = self.model.config["window"]
        assert end_position + 1 >= window
        positions.copy_(torch.arange(end_position - window + 1, end_position + 1, dtype=torch.long))
        anchor.copy_(torch.tensor([anchor_id], dtype=torch.long))
        graph.replay()
        return output[0].tolist()

def load_drafter(checkpoint, engine):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = BlockDrafter(
        saved["config"],
        saved["variant"],
        engine.hf.model.embed_tokens.weight,
        engine.hf.lm_head.weight,
    ).to("cuda")
    model.load_state_dict(saved["model"])
    return model

class SelectiveDraftRunner:

    @torch.inference_mode()
    def __init__(self, model, engine, horizons=1, compute_confidence=True, *, token_ids=None):
        assert model.variant in ("r1", "r2")
        assert 1 <= horizons <= model.config["max_drafts"]
        self.horizons = horizons
        self.compute_confidence = compute_confidence
        self.model = model.eval().requires_grad_(False)
        self.engine = engine
        self.window = model.config["window"]
        self.slots = torch.arange(self.window, device="cuda")
        self.anchor = torch.zeros(1, dtype=torch.long, device="cuda")

        def forward():
            state = engine.features[0, self.slots]
            features = state[None, :, None, :].expand(1, self.window, 3, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                logits = self.model(features, self.anchor, horizons)[0]
            tokens = logits.argmax(-1)
            if token_ids is not None:
                tokens = token_ids[tokens]
            if not compute_confidence:
                return tokens
            confidence = (logits.float().amax(-1) - logits.float().logsumexp(-1)).exp()
            return torch.stack((tokens.float(), confidence), dim=-1)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = forward()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def propose(self, prefix_slots, anchor_id):
        assert len(prefix_slots) >= self.window
        self.slots.copy_(torch.tensor(prefix_slots[-self.window :], dtype=torch.long))
        self.anchor.copy_(torch.tensor([anchor_id], dtype=torch.long))
        self.graph.replay()
        if not self.compute_confidence:
            return [(int(token), None) for token in self.output.tolist()]
        return [(int(token), confidence) for (token, confidence) in self.output.tolist()]

class NucleusDraftRunner:

    @torch.inference_mode()
    def __init__(self, model, engine, horizons, token_ids=None):
        self.model = model.eval().requires_grad_(False)
        self.window = (model.backbone if hasattr(model, "backbone") else model).config["window"]
        self.slots = torch.arange(self.window, device="cuda")
        self.anchor = torch.zeros(1, dtype=torch.long, device="cuda")
        self.graphs = {}
        for length in range(1, horizons + 1):

            def forward():
                state = engine.features[0, self.slots]
                features = state[None, :, None, :].expand(1, self.window, 3, -1)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    logits = self.model(features, self.anchor, length)[0].float()
                (values, indices) = logits.topk(2, dim=-1)
                confidence = (values - logits.logsumexp(-1, keepdim=True)).exp()
                tokens = indices if token_ids is None else token_ids[indices]
                return torch.stack((tokens.float(), confidence), -1)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = forward()
            self.graphs[length] = (graph, output)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def propose(self, prefix, anchor, length):
        self.slots.copy_(torch.tensor(prefix[-self.window :], dtype=torch.long))
        self.anchor.copy_(torch.tensor([anchor], dtype=torch.long))
        (graph, output) = self.graphs[length]
        graph.replay()
        values = output.tolist()
        chain = [(int(row[0][0]), row[0][1]) for row in values]
        alternative = (int(values[0][1][0]), values[0][1][1])
        return (chain, alternative)

def projected_chain(
    model, features, anchors, projection, correction, token_ids, valid, horizons, labels=None
):
    base = model.backbone.hidden_states(features, anchors, horizons)
    baseline = F.linear(base, projection)
    context = model.context(model.norm(base))
    (previous, results) = (anchors, [])
    for j in range(horizons):
        token = model.predecessor(F.embedding(previous, model.backbone.embedding_weight))
        value = baseline[:, j] + F.linear(F.silu(context[:, j] + token), correction)
        value = value.masked_fill(~valid, -torch.inf)
        results.append(value)
        previous = token_ids[value.argmax(-1)] if labels is None else labels[:, j].clamp_min(0)
    return torch.stack(results, 1)

def precast_linears(model):
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.to(dtype=torch.bfloat16)
    return model

class RavenCandidateHead(nn.Module):

    @torch.inference_mode()
    def __init__(self, model, base_ids, extra_capacity, stop_ids):
        super().__init__()
        self.model = model
        self.backbone = model.backbone
        self.base_ids = tuple(base_ids)
        self.stop_ids = tuple(stop_ids)
        assert len(set(base_ids)) == len(base_ids) and extra_capacity > 0
        device = self.backbone.head_weight.device
        capacity = len(base_ids) + extra_capacity + len(set(stop_ids))
        self.register_buffer("token_ids", torch.zeros(capacity, dtype=torch.long, device=device))
        self.register_buffer("valid", torch.zeros(capacity, dtype=torch.bool, device=device))
        self.register_buffer(
            "projection",
            self.backbone.head_weight.new_zeros((capacity, self.backbone.head_weight.shape[1])),
        )
        self.register_buffer(
            "correction", model.correction.weight.new_zeros((capacity, model.rank))
        )
        (self.known, self.size) = (set(), 0)
        self._append(base_ids)
        self.prepare([])

    @torch.inference_mode()
    def _append(self, tokens):
        added = list(dict.fromkeys((t for t in tokens if t not in self.known)))
        if not added:
            return 0
        end = self.size + len(added)
        assert end <= self.token_ids.numel(), "request exceeds frozen vocabulary capacity"
        ids = torch.tensor(added, dtype=torch.long, device=self.token_ids.device)
        self.token_ids[self.size : end].copy_(ids)
        self.projection[self.size : end].copy_(self.backbone.head_weight.index_select(0, ids))
        self.correction[self.size : end].copy_(self.model.correction.weight.index_select(0, ids))
        self.valid[self.size : end] = True
        self.known.update(added)
        self.size = end
        return len(added)

    @torch.inference_mode()
    def prepare(self, prompt_ids):
        self.size = len(self.base_ids)
        self.known = set(self.base_ids)
        self.valid[self.size :] = False
        self.prompt_added = self._append([*self.stop_ids, *prompt_ids])
        self.decode_added = self.update_calls = 0

    @torch.inference_mode()
    def commit(self, token):
        if token not in self.known:
            self.decode_added += self._append([token])
            self.update_calls += 1

    def statistics(self):
        return dict(
            base_size=len(self.base_ids),
            projection_capacity=self.token_ids.numel(),
            final_size=self.size,
            prompt_added=self.prompt_added,
            decode_added=self.decode_added,
            decode_update_calls=self.update_calls,
        )

    def forward(self, features, anchors, horizons):
        return projected_chain(
            self.model,
            features,
            anchors,
            self.projection,
            self.correction,
            self.token_ids,
            self.valid,
            horizons,
        )

class OuroCandidateHead(nn.Module):

    @torch.inference_mode()
    def __init__(self, model, base_ids, extra_capacity, stop_ids):
        super().__init__()
        (self.model, self.config, self.variant) = (model, model.config, model.variant)
        (self.base_ids, self.stop_ids) = (tuple(base_ids), tuple(stop_ids))
        assert len(set(base_ids)) == len(base_ids)
        capacity = len(base_ids) + extra_capacity + len(set(stop_ids))
        device = model.head_weight.device
        self.register_buffer("token_ids", torch.zeros(capacity, dtype=torch.long, device=device))
        self.register_buffer("valid", torch.zeros(capacity, dtype=torch.bool, device=device))
        self.register_buffer(
            "projection", model.head_weight.new_zeros((capacity, model.head_weight.shape[1]))
        )
        (self.known, self.size) = (set(), 0)
        self._append(base_ids)
        self.prepare([])

    @torch.inference_mode()
    def _append(self, tokens):
        added = list(dict.fromkeys((t for t in tokens if t not in self.known)))
        if not added:
            return 0
        end = self.size + len(added)
        assert end <= self.token_ids.numel()
        ids = torch.tensor(added, dtype=torch.long, device=self.token_ids.device)
        self.token_ids[self.size : end].copy_(ids)
        self.projection[self.size : end].copy_(self.model.head_weight.index_select(0, ids))
        self.valid[self.size : end] = True
        self.known.update(added)
        self.size = end
        return len(added)

    @torch.inference_mode()
    def prepare(self, prompt_ids):
        (self.size, self.known) = (len(self.base_ids), set(self.base_ids))
        self.valid[self.size :] = False
        self.prompt_added = self._append([*self.stop_ids, *prompt_ids])
        self.decode_added = self.update_calls = 0

    @torch.inference_mode()
    def commit(self, token):
        if token not in self.known:
            self.decode_added += self._append([token])
            self.update_calls += 1

    def statistics(self):
        return dict(
            base_size=len(self.base_ids),
            projection_capacity=self.token_ids.numel(),
            final_size=self.size,
            prompt_added=self.prompt_added,
            decode_added=self.decode_added,
            decode_update_calls=self.update_calls,
        )

    def forward(self, features, anchors, horizons):
        return F.linear(
            self.model.hidden_states(features, anchors, horizons), self.projection
        ).masked_fill(~self.valid, -torch.inf)

class RavenChainHead(nn.Module):

    def __init__(self, backbone, rank=64):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.rank = rank
        dim = backbone.head_weight.shape[1]
        self.norm = nn.RMSNorm(dim, eps=1e-06)
        self.context = nn.Linear(dim, rank, bias=False)
        self.predecessor = nn.Linear(dim, rank, bias=False)
        self.correction = nn.Linear(rank, backbone.head_weight.shape[0], bias=False)
        nn.init.zeros_(self.correction.weight)

    def forward(self, features, anchors, horizons=3, labels=None):
        base = self.backbone.hidden_states(features, anchors, horizons)
        baseline = F.linear(base, self.backbone.head_weight)
        context = self.context(self.norm(base))
        if labels is not None:
            previous = torch.cat((anchors[:, None], labels[:, :-1].clamp_min(0)), 1)
            token = self.predecessor(F.embedding(previous, self.backbone.embedding_weight))
            return baseline + self.correction(F.silu(context + token))
        (logits, previous) = ([], anchors)
        for i in range(horizons):
            token = self.predecessor(F.embedding(previous, self.backbone.embedding_weight))
            value = baseline[:, i] + self.correction(F.silu(context[:, i] + token))
            logits.append(value)
            previous = value.argmax(-1)
        return torch.stack(logits, 1)

def load_chain(checkpoint, engine):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["feature_recurrence"] == engine.endpoints[0]
    backbone = BlockDrafter(
        saved["config"], "r2", engine.model.wte.weight, engine.hf.lm_head.weight
    )
    model = RavenChainHead(backbone, saved["rank"]).to("cuda")
    model.load_state_dict(saved["model"])
    return model

class RavenChainRunner:

    @torch.inference_mode()
    def __init__(self, model, engine, horizons, *, token_ids=None):
        self.model = model.eval().requires_grad_(False)
        (self.engine, self.horizons) = (engine, horizons)
        self.window = model.backbone.config["window"]
        self.slots = torch.arange(self.window, device="cuda")
        self.anchor = torch.zeros(1, dtype=torch.long, device="cuda")

        def forward():
            state = engine.features[0, self.slots]
            features = state[None, :, None].expand(1, self.window, 3, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                indices = self.model(features, self.anchor, horizons).argmax(-1)[0]
                return indices if token_ids is None else token_ids[indices]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = forward()
        torch.cuda.synchronize()

    @torch.inference_mode()
    def propose(self, slots, anchor):
        self.slots.copy_(torch.tensor(slots[-self.window :], dtype=torch.long))
        self.anchor.copy_(torch.tensor([anchor], dtype=torch.long))
        self.graph.replay()
        return [(int(token), None) for token in self.output.tolist()]

def chain_loss(forced, rollout, labels):
    valid = labels >= 0
    hit = rollout.detach().argmax(-1).eq(labels) & valid
    prefix = torch.cat((torch.ones_like(hit[:, :1]), hit[:, :-1].long().cumprod(1).bool()), 1)
    weights = forced.new_tensor([1.0, 0.75, 0.5])[: labels.shape[1]]
    teacher_loss = F.cross_entropy(
        forced.float().flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    rollout_loss = F.cross_entropy(
        rollout.float().flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    teacher_weight = weights * valid
    rollout_weight = weights * valid * prefix
    return (
        (teacher_loss * teacher_weight).sum() / teacher_weight.sum()
        + (rollout_loss * rollout_weight).sum() / rollout_weight.sum()
    ) / 2
