"""LoopAhead target readout for independent requests sharing a staged forward."""
import ast
from copy import copy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import torch

PIN = 'b3cf2dfc480e7172f1bf2ee6902c243e8c60fda1abb1dbd6034071b73ea5321d'

@lru_cache(maxsize=1)
def nucleus_policy(source):

    src = Path(source).read_text(encoding='utf8')
    if sha256(src.encode()).hexdigest() != PIN:
        raise ValueError('unrecognized LoopAhead sampling policy')
    names = {'NucleusPolicy', 'CascadePolicy', 'categorical', 'residual', 'probabilities'}
    body = [n for n in ast.parse(src).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
            and n.name in names]
    if len(body) != len(names):
        raise RuntimeError('missing policy')
    scope = {'torch': torch, '__name__': 'loopahead19_official'}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), 'exec'), scope)
    return scope['NucleusPolicy']

class TargetReadout:
    """Run the published greedy or nucleus rule across disjoint branch banks.

    Proposals and terminal verification on a single path share the author's
    random stream per absolute token position. Lane refills get a fresh stream
    keyed by the input's seed independently of slot, ordering and batch size.
    """
    def __init__(self, depth, batch, max_seq, vocab_size, temperature, device,
                 source, *, stride=80):
        if depth not in (3, 4) or batch not in (1, 4, 8, 16, 32) or stride < 32:
            raise ValueError('invalid schedule')
        if temperature not in (0, 1) or max_seq <= 32 or not 1 < vocab_size < 2**24:
            raise ValueError('invalid target settings')
        self.depth, self.stride, self.width = depth, stride, vocab_size
        self.span = max_seq + 1
        self.prompt = [None] * batch
        self.previous = [{} for _ in range(batch)]
        self.sampler = None
        if temperature:
            self.sampler = nucleus_policy(source)(
                batch*32, self.span*batch-1, vocab_size, (1, 2, depth),
                temperature, top_p=.7, device=device)

    @torch.inference_mode()
    def first(self, lane, length, logits, seed):
        if logits.shape != (1, self.width) or not 0 < length < self.span-32:
            raise ValueError('invalid prompt or logits')
        if not 0 <= lane < len(self.prompt):
            raise ValueError('invalid request lane')
        self.prompt[lane] = length
        self.previous[lane].clear()
        if self.sampler is None:
            return int(logits.argmax(-1).item())

        local = copy(self.sampler)
        local.max_seq = self.span-1
        local.uniforms = self.sampler.uniforms[lane*self.span:(lane+1)*self.span]
        local.reset(seed)
        position = torch.tensor([length], device=logits.device, dtype=torch.long)
        return int(local.direct(logits, position, stream=5).item())

    @torch.inference_mode()
    def select(self, endpoints, logits, nodes):
        """Read active endpoints in graph order and attach the author's admission scores."""
        if len(endpoints) == 0 or logits.shape != (len(endpoints), self.width):
            raise ValueError('invalid endpoint logits')
        if self.sampler is None:
            return logits.argmax(-1).tolist()
        addresses, readers, used = [], [], set()
        for r in endpoints:
            offset = r.state - r.lane*self.stride
            if not (0 <= r.lane < len(self.prompt) and 0 <= offset < 32 and
                    r.terminal == self.depth and r.readout and r.index > 0):
                raise ValueError('invalid readout row')
            slot = r.lane*32 + offset
            node = nodes[r.lane, r.branch]
            if slot in used or node.slot != r.feature_slot or node.depth != r.stage:
                raise RuntimeError('invalid policy slot')
            used.add(slot)
            length = len(node.prefix)
            if length != self.prompt[r.lane] + r.index or length >= self.span:
                raise RuntimeError('incorrect token position')
            depth = r.stage+1

            if depth > 1:
                prior = 1 if depth == 2 else 2
                if self.previous[r.lane].get(offset) != (r.branch, length, prior):
                    raise RuntimeError('missing predecessor distribution')
            self.previous[r.lane][offset] = (r.branch, length, depth)
            readers.append(node)
            addresses.append((r.lane*self.span + length-1, depth, slot))
        positions, depths, slots = torch.tensor(addresses, dtype=torch.long,
                                               device=logits.device).unbind(dim=1)

        ids = self.sampler.select_compact(logits, positions, depths, slots, coupled=False)
        packed = torch.cat((ids.float()[:, None], self.sampler.branch_scores[slots]), -1).tolist()
        result = []
        for node, row, (token, mass, survival) in zip(readers, endpoints, packed, strict=True):
            if row.stage == 0:
                node.score = mass
            elif row.stage == 1:
                node.risk_score = survival
            result.append(int(token))
        return result
