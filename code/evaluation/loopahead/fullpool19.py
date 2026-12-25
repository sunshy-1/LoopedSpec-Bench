"""LoopAhead FIFO driver. The backend owns SGLang state and synchronizes prefill.

Each step_batch returns CPU target tokens (in the order of endpoint readers)
for all lanes, including an empty list for a pass without readout. draft_batch
also returns CPU proposals. The benchmark timing includes every such pass,
even when no lane has yet committed a token.
"""
from time import perf_counter_ns
from cooperative19 import tick

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def run_pool(rows, b, backend, clock=perf_counter_ns):
    """backend.prefill takes [(physical lane, FIFO index, row), ...].

    backend.open_lane consumes a stored prefill result. This keeps vocabulary
    initialization, the active graph and all draft decisions on the clock.
    backend.finish_reason must distinguish length/EOS/string stop.
    """
    n = len(rows)
    require(n >= b > 0, 'insufficient requests')
    require(len({r['id'] for r in rows}) == n, 'duplicate request id')
    live = [None] * b
    rid = [None] * b
    fence = getattr(backend, 'sync_decode', None)
    outputs, fills, decode, setup = [], [], [], []
    nxt = tokens = decode_ns = 0
    drafts = [0] * n
    work = [0] * n
    while n - len(outputs) >= b:
        vacancies = [i for i in range(b) if live[i] is None]
        if vacancies:
            new = [(i, nxt + j, rows[nxt + j]) for j, i in enumerate(vacancies)]
            t0 = clock()
            handles = backend.prefill(new)
            backend.sync_prefill()
            prefill_ns = clock() - t0
            require(len(handles) == len(new), 'prefill mismatch')
            fills.append((prefill_ns, [k for _, k, _ in new]))
            nxt += len(new)
            t0 = clock()
            for (i, k, row), handle in zip(new, handles, strict=True):
                lane = backend.open_lane(i, k, row, handle)
                require(len(lane.output) == 1, 'prefill must provide one target token')
                if lane.event == 'done':
                    outputs.append((k, lane.output, backend.finish_reason(i, k, row, lane)))
                else:
                    require(lane.event == 'step', 'invalid first event')
                    live[i], rid[i] = lane, k
            if fence and any(lane is None for lane in live):
                fence()
            elapsed = clock() - t0
            setup.append(elapsed)
            decode_ns += elapsed
            if any(lane is None for lane in live):
                continue
        require(len(set(rid)) == b and None not in rid, 'incomplete batch')
        before = [len(lane.output) for lane in live]
        ids = list(rid)
        for k, lane in zip(ids, live):
            work[k] += len(lane.work)
        t0 = clock()
        tick(live, backend.step_batch, backend.draft_batch)
        delta = []
        for i, lane in enumerate(live):
            k = ids[i]
            size = len(lane.output)
            require(before[i] <= size <= rows[k]['limit'], 'invalid committed length')
            delta.append(size - before[i])
            drafts[k] = lane.drafts
            if lane.event == 'done':
                require(work[k] == lane.result['branch_loop_evaluations'], 'branch work mismatch')
                outputs.append((k, lane.output, backend.finish_reason(i, k, rows[k], lane)))
                live[i], rid[i] = None, None
        if fence and any(lane is None for lane in live):
            fence()
        elapsed = clock() - t0
        decode.append((elapsed, ids, delta))
        tokens += sum(delta)
        decode_ns += elapsed
    partial = [(k, lane.output, None) for k, lane in zip(rid, live) if lane is not None]
    require(tokens > 0 and decode_ns > 0, 'no measured decode tokens')
    metrics = dict(n=n, b=b, admitted=nxt, finished=len(outputs), partial=len(partial),
                   unstarted=n-nxt, total_decode_slots=len(decode)*b, steps=len(decode),
                   tokens=tokens, decode_ns=decode_ns, decode_tps=tokens*1e9/decode_ns,
                   committed_per_slot=tokens/(len(decode)*b), prefill_rounds=len(fills),
                   prefill_ns=sum(t for t, _ in fills), setup_ns=sum(setup),
                   draft_calls=sum(drafts), branch_loop_evaluations=sum(work))
    require(len(outputs) + len(partial) == nxt, 'inconsistent admission')
    require(tokens == sum(len(ids)-1 for _, ids, _ in outputs+partial), 'inconsistent token count')
    return metrics
