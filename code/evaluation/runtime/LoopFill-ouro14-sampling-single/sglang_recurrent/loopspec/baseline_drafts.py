"""Greedy B1 extensions for the CopyLoop recurrent executor. No target weights are changed."""
import ctypes as ct
from pathlib import Path
from types import SimpleNamespace

class Edge(ct.Structure):
    _fields_ = (("token", ct.c_int), ("parent", ct.c_int), ("weight", ct.c_double))

class Index:
    def __init__(self):
        lib = self.lib = ct.CDLL(str(Path(__file__).with_name("suffix.so")))
        ptr, i, ids = ct.c_void_p, ct.c_int, ct.POINTER(ct.c_int)
        for name, args, result in [
            ("create_index", [], ptr), ("free_index", [ptr], None),
            ("begin_prefix", [ptr, ids, i], None), ("append_token", [ptr, i], None),
            ("finish_output", [ptr, ids, i], None),
            ("propose_suffix", [ptr, ids, i, ct.POINTER(Edge)], i),
        ]:
            api = getattr(lib, name)
            api.argtypes, api.restype = args, result
        self.handle = lib.create_index()
        self.buf = (Edge * 4)()

    def close(self):
        if self.handle:
            self.lib.free_index(self.handle)
            self.handle = None

    def begin(self, ids):
        self.lib.begin_prefix(self.handle, (ct.c_int * len(ids))(*ids), len(ids))

    def append(self, token):
        self.lib.append_token(self.handle, token)

    def finish(self, ids):
        self.lib.finish_output(self.handle, (ct.c_int * len(ids))(*ids), len(ids))

    def lookup(self, prefix):
        tail = prefix[-64:]
        n = self.lib.propose_suffix(self.handle, (ct.c_int * len(tail))(*tail), len(tail), self.buf)
        return [(e.parent, e.token, e.weight) for e in self.buf[:n]]

class PromptLookup:
    """Index the first occurrence with ten available successors, once per prefix."""
    def __init__(self):
        self.first = {}
        self.end = 1

    def propose(self, ids):

        while self.end + 10 <= len(ids):
            end = self.end
            for n in range(1, min(3, end) + 1):
                self.first.setdefault(tuple(ids[end-n:end]), end)
            self.end += 1
        for n in range(min(3, len(ids)), 0, -1):
            end = self.first.get(tuple(ids[-n:]))
            if end is not None:
                return ids[end:end+10]
        return []

def pld(first, maximum, ex, Lane):
    s = ex.schedule
    if s.step_size != s.stages or s.chain_k != 10:
        raise ValueError("PLD requires a single full-depth pass and ten lookup slots")
    output, prefix = [first], list(ex.request.prompt_ids) + [first]
    root, serial = Lane(stage=0, index=1, token=first), 0
    lookup = PromptLookup()
    stats = dict(pld_rounds=0, pld_proposed=0, pld_accepted=0)
    while len(output) < maximum:
        proposals = lookup.propose(prefix)[:maximum-len(output)-1]
        rows = [root]
        for t in proposals:
            serial += 1
            rows.append(Lane(stage=0, index=rows[-1].index+1, token=t, branch=serial,
                             parent_branch=rows[-1].branch))
        stats["pld_rounds"] += 1
        stats["pld_proposed"] += len(proposals)
        results = ex.forward(rows)
        for i, (lane, r) in enumerate(zip(rows, results, strict=True)):
            output.append(r.prediction)
            prefix.append(r.prediction)
            hit = i < len(proposals) and proposals[i] == r.prediction
            stats["pld_accepted"] += int(hit)
            if ex.should_stop(output) or len(output) == maximum:
                ex.retain_branches(())
                ex.metrics.update(stats)
                return output
            if not hit:
                serial += 1
                root = Lane(stage=0, index=len(output), token=r.prediction,
                            branch=serial, parent_branch=lane.branch)
                ex.retain_branches((root,))
                break
    raise RuntimeError("first-token stop must be handled by the executor")

class Readout:
    """Use the native final argmax. Bring both shallow probabilities back in one readback."""
    def __init__(self, policy):
        self.resolve = policy.resolve
        self.policy = policy
        self.shallow = {}

    def queue(self, post_output, endpoints, lanes):
        import torch
        logits = post_output.next_token_logits
        choice = self.policy.choices(post_output,endpoints,lanes) if hasattr(self.policy,"choices") else logits.argmax(-1,keepdim=True)
        if all(kind == "final" for kind in endpoints.values()):
            data = choice.int()
        else:

            probs, tokens = torch.topk(torch.softmax(logits, -1, dtype=torch.float32), 2, dim=-1)
            data = torch.cat((choice.int(), tokens.int(),
                              probs.contiguous().view(torch.int32)), dim=1)
        return SimpleNamespace(staged=data, proposal_states={})

    def read(self, lanes, endpoints, batch):
        import struct
        result = {}
        for row, item in zip(endpoints, batch.staged.cpu().tolist(), strict=True):
            result[row] = [item[0]]
            if endpoints[row] != "final":
                a, b = struct.unpack("=ff", struct.pack("=ii", item[3], item[4]))
                self.shallow[lanes[row].branch] = ((item[1], a), (item[2], b))
        return result

class Node:
    __slots__ = ("lane", "children", "weight", "score", "suffix", "shallow")
    def __init__(self, lane, weight=1.0):
        self.lane, self.weight, self.score = lane, weight, weight
        self.children = {}
        self.suffix = lane.token,
        self.shallow = None

def rank(root):

    root.score = 1.0
    ordered = [root]
    for node in ordered:
        for child in node.children.values():
            child.score = node.score * child.weight
            ordered.append(child)
    if len(ordered) <= 17:
        return ordered
    ordered.sort(key=lambda v: -v.score)
    keep = set(ordered[:17])
    for node in ordered[:17]:
        node.children = {t: child for t, child in node.children.items() if child in keep}
    return ordered[:17]

def loopfill(first, maximum, ex, Lane, index, *, record_history=True):
    """LoopFill §3, Eqs 2–5 and Fig 8. Two readouts, top-2, N=16, Q=4, c=1."""
    s = ex.schedule
    if (s.step_size, s.second_step) != (1, 2) or s.stages not in (3, 4):
        raise ValueError("two distinct shallow readouts are required")
    output = [first]
    serial = 0
    root = Node(Lane(stage=0, index=1, token=first))
    prefix = list(ex.request.prompt_ids) + [first]
    root.suffix = tuple(prefix[-64:])
    index.begin(prefix)
    stats = dict(lf_ticks=0, lf_shallow1=0, lf_shallow2=0, lf_lookups=0,
                 lf_suffix_created=0, lf_promoted=0, lf_missed=0, lf_peak=0,
                 lf_reused_loops=0, lf_merged=0)

    def insert(parent, token, weight):
        nonlocal serial
        if token in parent.children:
            stats["lf_merged"] += 1
            return parent.children[token]
        serial += 1
        lane = Lane(stage=0, index=parent.lane.index+1, token=token, branch=serial,
                    parent_branch=parent.lane.branch)
        v = Node(lane, weight)
        v.suffix = parent.suffix[-63:] + (token,)
        parent.children[token] = v
        return v

    def retrieve(parent):
        if parent.lane.index >= maximum-1:
            return
        stats["lf_lookups"] += 1
        stack = []
        for k, token, q in index.lookup(parent.suffix):
            ancestor = parent if k == -1 else stack[k]
            if ancestor is None or ancestor.lane.index >= maximum-1:
                stack.append(None)
                continue
            if token not in ancestor.children:
                stats["lf_suffix_created"] += 1
            stack.append(insert(ancestor, token, min(1.0, q)))

    retrieve(root)
    live = rank(root)
    while True:
        stats["lf_ticks"] += 1
        stats["lf_peak"] = max(stats["lf_peak"], len(live))
        result = ex.forward([v.lane for v in live])
        fresh = []
        for v, r in zip(live, result, strict=True):
            lane = v.lane
            lane.stage += 1
            lane.state = r.state
            if lane.stage == s.stages:
                lane.final_token = r.prediction
            elif lane.stage in (1, 2):
                scores = ex.decisions.shallow.pop(lane.branch)
                stats["lf_shallow" + str(lane.stage)] += 1
                if lane.index >= maximum-1:
                    continue
                for child in v.children.values():
                    child.weight = 0.0
                for token, prob in scores:
                    child = insert(v, token, prob)
                    child.weight = prob
                    fresh.append(child)

        while root.lane.stage == s.stages:
            if root.lane.index != len(output):
                raise RuntimeError("non-causal root")
            gold = root.lane.final_token
            output.append(gold)
            index.append(gold)
            if ex.should_stop(output) or len(output) == maximum:
                ex.retain_branches(())
                if record_history:
                    index.finish(output)
                ex.metrics.update(stats)
                return output
            child = root.children.get(gold)
            if child is None:
                stats["lf_missed"] += 1
                child = insert(root, gold, 1.0)
            else:
                stats["lf_promoted"] += 1
                stats["lf_reused_loops"] += child.lane.stage
            root = child
            retrieve(root)
        live = rank(root)
        retained = set(live)
        for child in dict.fromkeys(fresh):
            if child in retained and child is not root:
                retrieve(child)
        live = rank(root)
        ex.retain_branches(tuple(v.lane for v in live))

_history = None

def extend(method, first, maximum, ex, Lane):
    global _history
    if method == "PLD":
        return pld(first, maximum, ex, Lane)
    if method != "LoopFill":
        raise ValueError(method)
    if _history is None:
        _history = Index()
    ex.decisions = Readout(ex.decisions)
    return loopfill(first, maximum, ex, Lane, _history, record_history=maximum >= 1024)
