"""Translate the author's per-query Node objects into SGLang branch/timeline rows.

SGLang forks from the current seq_len of the parent. When adjacent draft
positions are scheduled at the same depth, advance the parent first so
that the child inherits its newest entry. Independent rows across requests
and different depths remain in one call.
"""
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Row:
    lane: int
    branch: int
    parent_branch: int | None
    stage: int
    index: int
    token: int
    state: int
    feature_slot: int
    terminal: int

    @property
    def readout(self):
        return self.stage + 1 in (1, 2, self.terminal)

class Timeline:
    """One manager per prompt, paired with one physical request slot."""
    def __init__(self, lane, prompt_len, depth, manager, bank_stride=80):
        if depth not in (3, 4) or prompt_len < 1 or lane < 0 or bank_stride < 32:
            raise ValueError('invalid timeline')
        self.lane, self.n, self.depth = lane, prompt_len, depth
        self.manager = manager
        self.slots = range(lane*bank_stride, lane*bank_stride+32)
        self.previous = {}
        self.by_slot = {}
        self.closed = False

    def prepare(self, work):
        if self.closed or not 1 <= len(work) <= 16 or not len(work) <= len(work.active) <= 32:
            raise ValueError('invalid active tree')
        retained = {}
        previous = self.previous
        occupied = {previous[v.uid].state for v in work.active if v.uid in previous}
        free = (slot for slot in self.slots if slot not in occupied)
        for node in sorted(work.active, key=lambda x: x.uid):
            old = previous.get(node.uid)
            if node.uid == 0:
                parent = None
            elif old is not None:
                parent = old.parent_branch
            elif node.parent is not None:
                parent = node.parent.uid
            else:

                parent = self.by_slot[node.prefix[-2]]
            if node.uid and (parent is None or parent >= node.uid):
                raise ValueError('invalid branch ancestry')
            if old is None and parent is not None and parent not in previous and parent not in retained:
                raise ValueError('parent unavailable before branch retention')
            if old is not None and (old.feature_slot != node.slot or old.token != node.token):
                raise ValueError('live branch reused')
            if node.uid in retained or node.slot != node.prefix[-1]:
                raise ValueError('invalid branch identity')
            retained[node.uid] = Row(self.lane, node.uid, parent, node.depth,
                                     len(node.prefix)-self.n, node.token,
                                     old.state if old is not None else next(free),
                                     node.slot, self.depth)
        self.manager.retain_branches(tuple(retained.values()))
        self.previous = retained
        self.by_slot = {row.feature_slot: uid for uid, row in retained.items()}
        if len(self.by_slot) != len(retained):
            raise ValueError('duplicate feature slot')
        levels, selected = {}, []
        for node in work:
            row = retained[node.uid]
            if not 0 <= row.stage < self.depth or row.branch in levels:
                raise ValueError('repeated or terminal row')
            parent = retained.get(row.parent_branch)
            rank = 0
            if parent and parent.stage <= row.stage:
                if parent.stage != row.stage or parent.branch not in levels:
                    raise ValueError('parent timeline not ready')
                rank = levels[parent.branch] + 1
            levels[row.branch] = rank
            selected.append((rank, row))
        return selected

    def close(self):
        if self.closed:
            raise ValueError('timeline already closed')
        self.manager.retain_branches(())
        self.previous.clear()
        self.by_slot.clear()
        self.closed = True

def dispatch(timelines, groups, launch, max_rows=80):
    """Return target tokens in the exact readout order requested by each lane.

    launch receives a mixed list of Row from any active requests. It returns
    one token per endpoint and is responsible for saving R1 features for all
    stage-zero rows before the recurrent state can be overwritten.
    """
    if max_rows < 1:
        raise ValueError('max_rows')
    levels, order, selected = [], [], set()
    for i, batch in groups:
        if i in selected or timelines[i].lane != i:
            raise ValueError('request slot assigned twice or incorrectly')
        selected.add(i)
        reads = []
        for j, row in timelines[i].prepare(batch):
            while len(levels) <= j:
                levels.append([])
            levels[j].append(row)
            if row.readout:
                reads.append(row.state)
        order.append(reads)
    results = {}
    for rows in levels:
        for start in range(0, len(rows), max_rows):
            chunk = rows[start:start+max_rows]
            response = launch(chunk)
            for entry, token in zip((r for r in chunk if r.readout), response, strict=True):
                if entry.state in results:
                    raise ValueError('duplicate state bank row')
                results[entry.state] = token
    return [[results[k] for k in expected] for expected in order]
