from itertools import product

def r2_path_conflict(node, root):
    while node is not root:
        parent = node.parent
        if parent.second is not None and node.token != parent.second:
            return True
        node = parent
    return False

def should_pause(node, root, guard_tokens, risk_threshold=None):
    if len(node.prefix) - len(root.prefix) <= guard_tokens:
        return False
    if risk_threshold is None:
        return r2_path_conflict(node, root)
    while node is not root:
        conflict = (
            node.risk_score < risk_threshold
            if node.risk_score is not None
            else node.parent.second is not None and node.token != node.parent.second
        )
        if conflict:
            return True
        node = node.parent
    return False

def select_work(active, root, pause_conflicts, guard_tokens=0, risk_threshold=None):
    ordered = sorted((node for node in active if node.depth < 4), key=lambda n: len(n.prefix))
    (working, paused, blocked, selected) = ([], [], [], set())
    for node in ordered:
        if pause_conflicts and should_pause(node, root, guard_tokens, risk_threshold):
            paused.append(node)
            continue
        ancestor = node.parent
        ready = True
        while node is not root and ancestor is not root.parent:
            if ancestor.depth < node.depth + 1 and (
                not (ancestor.depth == node.depth and ancestor in selected)
            ):
                ready = False
                break
            ancestor = ancestor.parent
        if ready:
            working.append(node)
            selected.add(node)
        else:
            blocked.append(node)
    assert root in selected
    return (working, paused, blocked)

def limit_execution(working, limit):
    if limit is None:
        return (working, [])
    assert limit >= 1
    return (working[:limit], working[limit:])

def choose_load_length(depth_counts, available, limit):
    assert limit >= 1 and 0 <= available <= 3
    (n0, n1, n2, n3, _) = depth_counts
    forecast = [n0 + n1 + n2 + n3 + 3, 2 * n0 + 2 * n1 + n2 + 6]
    length = 3 if available == 3 and max(forecast) <= limit else min(2, available)
    return (length, forecast)

def frontier_key(distance, unknown, root_depth, rule):
    if rule == "deepest":
        return (distance,)
    if rule == "nearest":
        return (-distance,)
    assert rule == "deadline"
    return (min(distance, 4 - root_depth) / (1 + unknown), -distance)

def choose_frontier(eligible, root, rule):
    if rule == "deepest":
        return max(eligible, key=lambda pair: len(pair[0].prefix))
    if rule == "nearest":
        return min(eligible, key=lambda pair: len(pair[0].prefix))

    def key(pair):
        anchor = pair[1]
        distance = len(anchor.prefix) - len(root.prefix)
        (unknown, node) = (0, anchor)
        while node is not root:
            unknown += node.parent.second is None
            node = node.parent
        return frontier_key(distance, unknown, root.depth, rule)

    return max(eligible, key=key)

def ideal_fourth(reference, output, path, proposals, available):
    assert len(proposals) == 4
    if available < 4:
        return (proposals, "capacity")
    start = len(output) - 1
    assert reference[:start] == output[:-1]
    prefix = path + [token for (token, _) in proposals[:3]]
    end = start + len(prefix)
    if end >= len(reference):
        return (proposals, "censored")
    if reference[start:end] != prefix:
        return (proposals, "wrong_prefix")
    token = reference[end]
    status = "already_correct" if proposals[3][0] == token else "replaced"
    return ([*proposals[:3], (token, proposals[3][1])], status)

def ideal_rescue(reference, output, path, proposals):
    start = len(output) - 1
    end = start + len(path)
    assert reference[:start] == output[:-1]
    if end >= len(reference) or reference[start:end] != path:
        return (proposals, 0)
    replaced = [(reference[end], proposals[0][1]), *proposals[1:]]
    return (replaced, 1)

def unconfirmed_mtp(node, root):
    while node is not root:
        if node.origin == "draft":
            return True
        node = node.parent
    return False

def cells():
    result = {}
    for draft, schedule, vocabulary in product((0, 1), repeat=3):
        name = f"d{draft}s{schedule}v{vocabulary}"
        result[name] = dict(
            draft=bool(draft),
            scheduling=bool(schedule),
            vocabulary=bool(vocabulary),
            measured_as=f"d{draft}s{schedule}v{(vocabulary if draft else 0)}",
        )
    return result

def measured_methods():
    return [name for (name, cell) in cells().items() if cell["measured_as"] == name]

def ouro_options(cell):
    return dict(
        max_active=32,
        execution_limit=16 if cell["scheduling"] else 32,
        extension_tokens=3 if cell["draft"] else 0,
        path_gate=cell["scheduling"],
        pause_conflicts=cell["scheduling"],
        pause_guard_tokens=2,
        recursive_drafts=True,
        frontier_rule="nearest",
    )

DRAFT_DEPTHS = (2, 4, 6)
FEEDBACK_DEPTHS = (6, 8, 12, 16)

def depth_grid():
    return {f"d{d}_v{v}": (d, v) for d in DRAFT_DEPTHS for v in FEEDBACK_DEPTHS if d < v}

def adopted_method(model):
    return "d2_v8" if model == "raven_tinyllama" else "d4_v8"

def removable_suffix(anchor, native_supported):
    from loopspec.decoding import subtree

    removable = []
    for child in anchor.children:
        branch = subtree(child)
        if (
            child.origin == "draft"
            and child.depth < 8
            and all((n.uid not in native_supported for n in branch))
        ):
            removable.extend(branch)
    return removable

def raven_path_conflict(node, root, early):
    if not early:
        return r2_path_conflict(node, root)
    while node is not root:
        parent = node.parent
        prediction = parent.second if parent.second is not None else parent.first
        if prediction is not None and node.token != prediction:
            return True
        node = parent
    return False

def raven_should_pause(node, root, guard, early):
    return len(node.prefix) - len(root.prefix) > guard and raven_path_conflict(node, root, early)

class LengthRunner:

    def __init__(self, model, engine, maximum=2, *, token_ids=None):
        from loopspec.drafter import RavenChainRunner

        self.window = model.backbone.config["window"]
        self.runners = {
            h: RavenChainRunner(model, engine, h, token_ids=token_ids)
            for h in range(1, maximum + 1)
        }

    def propose(self, slots, anchor, horizon):
        return self.runners[horizon].propose(slots, anchor)
