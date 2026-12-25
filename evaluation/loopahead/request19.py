"""Per-request prompt ownership and lifecycle for a single SGLang worker."""
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

from cooperative19 import Lane, make_request
from stages19 import StagedForward
from timelines19 import Timeline

def row_budget(depth):

    if depth not in (3, 4):
        raise ValueError('unknown recurrent target')
    return (7 if depth == 3 else 4) * 33 + 16

def device_ids(values, device):
    import torch
    return torch.tensor(values, dtype=torch.int64, device=device)

@contextmanager
def prompt_slots(runner, length, pools, owned, convert=device_ids):
    """Borrow the existing graph ring during eager prefill, never other lanes' KV."""
    allocator = runner.token_to_kv_pool_allocator
    if getattr(allocator, 'page_size', 1) != 1 or owned:
        raise ValueError('requires a fresh prompt and page size one')
    counts = Counter()
    expected = {'recurrent': length * runner.recurrent_stages}
    if runner.recurrent_stages == 3:
        expected.update(pre=length, post=length*3)
    if set(pools) != set(expected):
        raise ValueError('wrong role allocation')

    def alloc(count):
        count = int(count)
        role = allocator.cb_prefill_role if 'pre' in pools else 'recurrent'
        pool = pools[role]
        if count <= 0 or counts[role]+count > expected[role]:
            raise RuntimeError('unexpected prefill allocation')
        values = pool.allocate(count)
        pool.allocation_cursor.add_(count)
        owned.append((role, values))
        counts[role] += len(values)
        return convert(values, runner.device)

    previous = allocator.alloc
    allocator.alloc = alloc
    try:
        yield
    finally:
        allocator.alloc = previous
    if counts != expected:
        raise RuntimeError(('prefill count mismatch', counts, expected))
    for pool in pools.values():
        if pool.allocation_cursor.item() % pool.capacity != pool.ring_head:
            raise RuntimeError('KV ring mismatch')

@dataclass
class Prompt:
    index: int
    lane: int
    native: object
    request: object
    owned: list
    first: int

    def stop(self, output):

        req = self.native
        n = len(req.output_ids)
        if len(output) < n or (n and req.output_ids[-1] != output[n-1]):
            raise ValueError('changed committed prefix')
        for j in range(n, len(output)):
            if req.finished():
                raise RuntimeError('commit after native stop')
            req.output_ids.append(int(output[j]))
            req.update_finish_state(1)
        return req.finished()

class RecurrentBackend:
    """Owns a fresh FIFO run. A lane is opened exactly once per admitted prompt."""
    def __init__(self, runner, request_type, ops, native, pool, readout, seeds,
                 synchronize, *, policy=None, probe=False, pure=False, convert=device_ids):
        self.runner, self.request_type = runner, request_type
        self.native, self.seeds = native, seeds
        self.pool, self.readout = pool, readout
        self.depth = runner.recurrent_stages
        self.policy, self.probe = policy, probe
        self.pure = pure
        if pure and not (probe and pool.sampled and policy and policy.probe and len(native) == 1):
            raise ValueError('pure schedule is only for single-prompt cost calibration')
        self.sync_prefill = self.sync_decode = synchronize
        self.convert = convert
        self.prompts, self.requests, self.timelines = {}, {}, {}
        self.stats = {}
        self.step_batch = StagedForward(self.requests, self.timelines, ops, pool, readout)
        self.draft_batch = pool.draft_batch
        if (len(native) != len(seeds) or readout.depth != self.depth or
                pool.sampled != (policy is not None) or pool.sampled != (readout.sampler is not None)
                or pool.capacity != readout.span-1):
            raise ValueError('inconsistent runtime configuration')
        if pool.sampled and len(set(seeds)) != len(seeds):
            raise ValueError('repeated request seed')
        gr = runner.decode_cuda_graph_runner
        self.pools = gr.cb_pools if self.depth == 3 else {'recurrent': gr.decode_slots}
        runner.req_to_token_pool.clear()
        runner.token_to_kv_pool_allocator.clear()
        gr.begin_recurrent_request(0)

    def prefill(self, new):
        handles = []
        for i, k, row in new:
            native = self.native[k]
            ids, limit = native.origin_input_ids, row['limit']
            if (i in self.prompts or native.output_ids or native.finished() or not ids or
                    len(ids)+limit+32 > self.pool.capacity or
                    native.sampling_params.max_new_tokens != limit):
                raise RuntimeError('invalid prefill request')
            r = copy(self.runner)
            r.la19_slot, r.la19_pool = i, self.pool
            r.cb_forks = row_budget(self.depth) - (7 if self.depth == 3 else 4)
            q = self.request_type(r, ids, limit)
            owned = []
            self.pool.written[i].clear()
            with prompt_slots(r, len(ids), self.pools, owned, self.convert):
                logits = q.prefill()
            if self.pool.written[i] != set(range(max(0, len(ids)-self.pool.window), len(ids))):
                raise RuntimeError('missing first-pass prompt features')
            token = self.readout.first(i, len(ids), logits, self.seeds[k])
            handles.append(Prompt(k, i, native, q, owned, token))
            self.prompts[i] = handles[-1]
        return handles

    def open_lane(self, i, k, row, handle):
        if self.prompts[i] is not handle or (handle.index, handle.lane) != (k, i):
            raise ValueError('refill handle mismatch')
        ids = list(handle.native.origin_input_ids)
        self.requests[i] = handle.request
        self.timelines[i] = Timeline(i, len(ids), self.depth, handle.request.branch_manager)
        engine = SimpleNamespace(recurrences=self.depth, endpoints=(1, 2, self.depth),
                                 backend='compact', temperature=int(self.pool.sampled),
                                 coupled=False, stopper=handle.stop, first=handle.first,
                                 max_seq=self.pool.capacity, capacity=self.pool.capacity)
        return Lane(make_request(engine, ids, self.pool, row['limit'], self.pool.vocabs[i],
                                 self.policy, probe=self.probe, pure=self.pure))

    def _release(self, i):
        p = self.prompts.pop(i)
        self.timelines.pop(i).close()
        if self.requests.pop(i) is not p.request:
            raise RuntimeError('incorrect request ownership')
        for role, slots in p.owned:
            self.pools[role].release(slots)
        p.owned.clear()

    def finish_reason(self, i, k, row, lane):
        p = self.prompts[i]
        if p.index != k or not p.stop(lane.output):
            raise RuntimeError('scheduler terminated before target stop')
        if list(p.native.output_ids_through_stop) != lane.output:
            raise RuntimeError('stop boundary mismatch')
        reason = str(p.native.finished_reason)
        self.stats[k] = {key: lane.result[key] for key in (
            'accepted', 'pipeline_steps', 'branch_loop_evaluations', 'draft_calls',
            'draft_added', 'discarded_branch_loop_evaluations', 'draft_audit',
            'draft_checks_by_index', 'draft_correct_by_index') if key in lane.result}
        self._release(i)
        return reason

    def close(self):
        """Release the remaining unmeasured tail without running another tick."""
        for i in list(self.prompts):
            self._release(i)
        self.sync_decode()
        if self.timelines or self.requests or any(p.live for p in self.pools.values()):
            raise RuntimeError('leaked graph or prompt rows')
