import time
import torch
from dataclasses import dataclass, field

@dataclass(eq=False)
class Branch:
    slot: int
    token: int
    prefix: list
    depth: int = 0
    children: list = field(default_factory=list)

def subtree(node):
    return [node] + [desc for child in node.children for desc in subtree(child)]

class Stopper:

    def __init__(self, tokenizer, until=None):
        self.tokenizer = tokenizer
        self.until = ["Q:", "</s>", "<|im_end|>"] if until is None else list(until)

    def __call__(self, tokens):
        if tokens[-1] == self.tokenizer.eos_token_id:
            return True
        text = self.tokenizer.decode(tokens[-12:], skip_special_tokens=False)
        return any((s in text for s in self.until))

    def text(self, tokens):
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        for s in self.until:
            text = text.split(s)[0]
        return text

@torch.inference_mode()
def generate_ouro(
    engine,
    input_ids,
    method,
    max_new_tokens=512,
    *,
    second_proposal=True,
    until=None,
    record_committed=False,
):
    assert method in ("ar", "loopspec")
    assert method == "ar" or engine.recurrences == 4
    assert len(input_ids) + max_new_tokens + 4 <= engine.max_seq
    stopper = Stopper(engine.tokenizer, until)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits = engine.prefill(input_ids)
    first = int(logits[-1].argmax())
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - t0
    output = [first]
    committed_slots = []
    counts = {"first": 0, "second": 0, "restart": 0}
    sources = ["prefill"]
    (steps, branch_sum, peak_branches, gate_checks, gate_open) = (0, 0, 0, 0, 0)
    free = list(range(engine.capacity - 1, len(input_ids) - 1, -1))

    def spawn(token, prefix):
        slot = free.pop()
        return Branch(slot, token, prefix + [slot])

    root = spawn(first, list(range(len(input_ids))))
    active = [root]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while len(output) < max_new_tokens and (not stopper(output)):
        if method == "ar":
            token = engine.step([root], ar=True)[0]
            steps += engine.recurrences
            branch_sum += engine.recurrences
            peak_branches = 1
            output.append(token)
            sources.append("ar")
            if record_committed:
                committed_slots.append(root.slot)
            root = spawn(token, root.prefix)
            continue
        engine.step(active)
        steps += 1
        branch_sum += len(active)
        peak_branches = max(peak_branches, len(active))
        for node in active:
            node.depth += 1
        readers = [n for n in active if n.depth in (1, 4) or (second_proposal and n.depth == 2)]
        predictions = engine.readout(readers)
        new_nodes = []
        verified_token = None
        for node, token in zip(readers, predictions):
            if node.depth == 1:
                child = spawn(token, node.prefix)
                node.children.append(child)
                new_nodes.append(child)
            elif node.depth == 2:
                gate_checks += 1
                if token != node.children[0].token:
                    gate_open += 1
                    child = spawn(token, node.prefix)
                    node.children.append(child)
                    new_nodes.append(child)
            elif node.depth == 4:
                assert node is root
                verified_token = token
        active.extend(new_nodes)
        if verified_token is None:
            continue
        chosen = None
        source = "restart"
        for i, child in enumerate(root.children):
            if child.token == verified_token:
                chosen = child
                source = "first" if i == 0 else "second"
                break
        if chosen is None:
            chosen = spawn(verified_token, root.prefix)
            active.append(chosen)
        keep = subtree(chosen)
        keep_set = set(keep)
        for node in active:
            if node is not root and node not in keep_set:
                free.append(node.slot)
        counts[source] += 1
        output.append(verified_token)
        sources.append(source)
        if record_committed:
            committed_slots.append(root.slot)
        (root, active) = (chosen, keep)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    n = len(output) - 1
    cost = counts["first"] + 2 * counts["second"] + 4 * counts["restart"]
    result = {
        "method": method,
        "recurrences": engine.recurrences,
        "second_proposal": second_proposal,
        "token_ids": output,
        "text": stopper.text(output),
        "commit_sources": sources,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": seconds,
        "decode_tokens": n,
        "tokens_per_second": n / seconds,
        "recurrent_steps": steps,
        "accepted": counts,
        "gamma": 4 * n / cost if cost else 1.0,
        "realized_gamma": engine.recurrences * n / steps if steps else 0.0,
        "mean_active_branches": branch_sum / steps if steps else 0.0,
        "peak_active_branches": peak_branches,
        "gate_checks": gate_checks,
        "gate_open": gate_open,
    }
    if record_committed:
        result["committed_slots"] = committed_slots
    return result

@dataclass(eq=False)
class RavenBranch(Branch):
    first_token: int | None = None
    second_token: int | None = None

@torch.inference_mode()
def generate_raven(
    engine, input_ids, method, max_new_tokens=512, *, until=None, seed=1234, record_committed=False
):
    assert method in ("ar", "loopspec")
    assert method == "ar" or engine.endpoints == (2, 8, 32)
    assert len(input_ids) + max_new_tokens + 32 <= engine.max_seq
    stopper = Stopper(engine.tokenizer, until)
    torch.cuda.synchronize()
    start = time.perf_counter()
    first = int(engine.prefill(input_ids, seed).argmax())
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - start
    (output, sources) = ([first], ["prefill"])
    committed_slots = []
    counts = dict(first=0, second=0, restart=0)
    free = list(range(engine.alloc_capacity - 1, len(input_ids) - 1, -1))

    def spawn(token, prefix):
        slot = free.pop()
        return RavenBranch(slot, token, prefix + [slot])

    root = spawn(first, list(range(len(input_ids))))
    active = [root]
    steps = branch_sum = peak = gate_checks = gate_open = 0
    start = time.perf_counter()
    while len(output) < max_new_tokens and (not stopper(output)):
        if method == "ar":
            token = engine.execute([root], "ar")[0]
            steps += 32
            branch_sum += 32
            peak = 1
            output.append(token)
            sources.append("ar")
            if record_committed:
                committed_slots.append(root.slot)
            root = spawn(token, root.prefix)
            continue
        assert len(active) <= engine.max_branches, "Live branches exceeded captured capacity."
        fresh = [n for n in active if n.depth == 0]
        if fresh:
            engine.execute(fresh, "pre")
        engine.execute(active, "core")
        steps += engine.stride
        branch_sum += len(active) * engine.stride
        peak = max(peak, len(active))
        for node in active:
            node.depth += engine.stride
        readers = [n for n in active if n.depth in engine.endpoints]
        predictions = engine.execute(readers, "post") if readers else []
        (new_nodes, verified_token) = ([], None)
        for node, token in zip(readers, predictions):
            can_extend = len(node.prefix) - len(input_ids) + 1 < max_new_tokens
            if node.depth == 2:
                node.first_token = token
                if can_extend:
                    child = spawn(token, node.prefix)
                    node.children.append(child)
                    new_nodes.append(child)
            elif node.depth == 8:
                gate_checks += 1
                if token != node.first_token:
                    gate_open += 1
                    node.second_token = token
                    if can_extend:
                        child = spawn(token, node.prefix)
                        node.children.append(child)
                        new_nodes.append(child)
            else:
                assert node is root
                verified_token = token
        active.extend(new_nodes)
        if verified_token is None:
            continue
        source = (
            "first"
            if verified_token == root.first_token
            else "second" if verified_token == root.second_token else "restart"
        )
        counts[source] += 1
        output.append(verified_token)
        sources.append(source)
        if record_committed:
            committed_slots.append(root.slot)
        if len(output) == max_new_tokens:
            break
        chosen = None
        for child in root.children:
            if child.token == verified_token:
                chosen = child
                break
        if chosen is None:
            chosen = spawn(verified_token, root.prefix)
            active.append(chosen)
        keep = subtree(chosen)
        keep_set = set(keep)
        for node in active:
            if node is not root and node not in keep_set:
                free.append(node.slot)
        (root, active) = (chosen, keep)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    n = len(output) - 1
    cost = 2 * counts["first"] + 8 * counts["second"] + 32 * counts["restart"]
    result = dict(
        method=method,
        recurrences=32,
        proposal_depths=[2, 8],
        token_ids=output,
        text=stopper.text(output),
        commit_sources=sources,
        prefill_seconds=prefill_seconds,
        decode_seconds=seconds,
        decode_tokens=n,
        tokens_per_second=n / seconds,
        recurrent_steps=steps,
        accepted=counts,
        gamma=32 * n / cost if cost else 1.0,
        realized_gamma=32 * n / steps if steps else 0.0,
        mean_active_branches=branch_sum / steps if steps else 0.0,
        peak_active_branches=peak,
        gate_checks=gate_checks,
        gate_open=gate_open,
    )
    if record_committed:
        result["committed_slots"] = committed_slots
    return result
