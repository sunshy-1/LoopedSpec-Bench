"""Issue the LoopAhead schedule through the existing SGLang recurrent graphs."""
from itertools import groupby
from operator import attrgetter

from r1tap19 import store_readouts
from packed20 import dispatch, align

class StagedForward:
    """Graphs and backing pools are shared, branch and position IDs are local.

    ops exposes the existing continuous-batch direct/decode padding helpers and
    MetadataRow enum. The host updates requests and timelines together at FIFO
    refill. Each graph group advances a logical node by exactly one recurrence.
    """
    def __init__(self, requests, timelines, ops, pool, readout, *, max_rows=80):
        if not 1 <= max_rows <= 80:
            raise ValueError('invalid graph width')
        self.requests, self.timelines = requests, timelines
        self.ops, self.pool, self.readout = ops, pool, readout
        self.max_rows = max_rows
        self.nodes = None
        self.serial = False
        self.serial_groups = self.ticks = self.linked_rows = 0
        self.launches = self.core_rows = self.pre_rows = self.post_rows = 0

    def __call__(self, groups):
        if self.nodes is not None or not groups:
            raise RuntimeError('invalid staged forward')
        graph = None
        for i, work in groups:
            q, timeline = self.requests[i], self.timelines[i]
            if (q.branch_manager is not timeline.manager or q.stages != timeline.depth or
                    q.stages != self.readout.depth or q.prefill_len+1 != timeline.n or
                    not work):
                raise ValueError('request assigned to wrong timeline')
            if graph is None:
                graph = q.runner.decode_cuda_graph_runner
            if graph is not q.runner.decode_cuda_graph_runner:
                raise RuntimeError('different target graphs in one batch')
            q.begin_decode_cycle()
        self.nodes = {(i, node.uid): node for i, work in groups for node in work}
        try:
            return dispatch(self.timelines, groups, self.launch, max_rows=self.max_rows)
        finally:
            self.nodes = None

    def cursors(self, kind, rows):
        out = []
        for lane, group in groupby(rows, key=attrgetter('lane')):
            part = list(group)
            q = self.requests[lane]
            cursors = q.branch_manager.get_or_create_cursors(
                kind, [r.stage for r in part], [r.branch for r in part],
                [r.parent_branch for r in part])
            align(cursors, part, q.prefill_len, kind)
            for r, c in zip(part, cursors, strict=True):
                if c.seq_len != q.prefill_len + r.index:
                    raise RuntimeError(('prefix length mismatch', kind, r, c.seq_len))
            out.extend(cursors)
        return out

    def launch(self, rows):
        ops, meta = self.ops, self.ops.M
        self.launches += 1
        self.core_rows += len(rows)
        pre = [r for r in rows if r.stage == 0]
        if pre:
            self.pre_rows += len(pre)
            q = self.requests[pre[0].lane]
            tokens = [r.token for r in pre]
            slots = [r.state for r in pre]
            if q.has_pre_attention:
                ops.decode(q, self.cursors('pre', pre), tokens, 'pre', dest=slots)
            else:
                positions = [self.requests[r.lane].prefill_len + r.index for r in pre]
                ops.direct(q, 'pre', q.pre_decode_template, len(pre),
                           {meta.POSITION: positions, meta.TOKEN: tokens, meta.STATE_OUTPUT: slots})
        q = self.requests[rows[0].lane]
        slots = [r.state for r in rows]
        _, core = ops.decode(q, self.cursors('core', rows), [r.token for r in rows],
                             'recurrent', slots, slots)
        endpoints = [r for r in rows if r.readout]
        if not endpoints:
            return []
        self.post_rows += len(endpoints)
        post = [r.state for r in endpoints]
        n = len(post)
        if q.has_post_attention:
            q = self.requests[endpoints[0].lane]
            out, _ = ops.decode(q, self.cursors('post', endpoints), [0]*n, 'post', src=post)
        else:
            out = ops.direct(q, 'post', core, n, {meta.STATE_INPUT: post})

        store_readouts(q, self.pool, endpoints)
        return self.readout.select(endpoints, out.next_token_logits[:n], self.nodes)
