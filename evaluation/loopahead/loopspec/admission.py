from collections import defaultdict

def bin_key(index, confidence, distance):
    return f"{index}:{min(3, int(confidence * 4))}:{min(2, distance)}"

def calibrate(bundles, first_steps):
    (cells, marginal) = (defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]))
    head_time = calls = pure_time = pure_steps = probe_time = probe_steps = nodes = 0
    for bundle in bundles:
        (pure, probe) = (bundle["results"]["schedule"], bundle["results"]["probe"])
        pure_time += pure["decode_seconds"]
        pure_steps += pure["pipeline_steps"]
        probe_time += probe["decode_seconds"]
        probe_steps += probe["pipeline_steps"]
        head_time += probe["draft_seconds"]
        calls += probe["draft_calls"]
        nodes += probe["draft_added"]
        for row in probe["draft_audit"]:
            if row["joint_hit"] is None:
                continue
            keys = (
                cells[bin_key(row["index"], row["confidence"], row["distance"])],
                marginal[f"{row['index']}:{min(2, row['distance'])}"],
            )
            for counts in keys:
                counts[0] += row["joint_hit"]
                counts[1] += 1
    assert calls and pure_steps and probe_steps and nodes
    step_seconds = pure_time / pure_steps
    node_seconds = max(0.0, (probe_time - head_time - probe_steps * step_seconds) / nodes)
    return dict(
        cells=dict(cells),
        marginal=dict(marginal),
        head_seconds=head_time / calls,
        node_seconds=node_seconds,
        saved_seconds=first_steps * step_seconds,
        step_seconds=step_seconds,
        calls=calls,
        nodes=nodes,
        label="Joint match from the committed frontier through the candidate; censored tails excluded.",
    )

class ValuePolicy:

    def __init__(self, calibration, *, cost_scale=1.0, fork=False, probe=False):
        (self.data, self.scale, self.fork, self.probe) = (calibration, cost_scale, fork, probe)

    def probability(self, index, confidence, distance):
        marginal = self.data["marginal"].get(f"{index}:{min(2, distance)}", [0, 0])
        prior = (marginal[0] + 1) / (marginal[1] + 4)
        (hits, count) = self.data["cells"].get(bin_key(index, confidence, distance), [0, 0])
        return (hits + 8 * prior) / (count + 8)

    def precall_length(self, available, distance):
        if self.probe:
            return available
        (best, value, benefit) = (0, 0.0, 0.0)
        for j in range(1, available + 1):
            (hits, count) = self.data["marginal"].get(f"{j}:{min(2, distance)}", [0, 0])
            benefit += (hits + 1) / (count + 4) * self.data["saved_seconds"]
            utility = benefit - self.scale * (
                self.data["head_seconds"] + j * self.data["node_seconds"]
            )
            if utility > value:
                (best, value) = (j, utility)
        if self.fork and best == 1 and (available >= 2):
            return 2
        return best

    def choose(self, chain, alternative, distance, available):
        if self.probe:
            return [(j, token, confidence) for (j, (token, confidence)) in enumerate(chain)]
        (best, value) = ([], 0.0)
        (plan, benefit) = ([], 0.0)
        for j, (token, confidence) in enumerate(chain):
            plan.append((j, token, confidence))
            benefit += self.probability(j + 1, confidence, distance) * self.data["saved_seconds"]
            utility = benefit - self.scale * len(plan) * self.data["node_seconds"]
            if utility > value:
                (best, value) = (list(plan), utility)
        if self.fork and available >= 2:
            confidence = alternative[1]
            candidates = [(0, *chain[0]), (0, *alternative)]
            benefit = min(1.0, sum((self.probability(1, q, distance) for (_, _, q) in candidates)))
            utility = (
                benefit * self.data["saved_seconds"] - self.scale * 2 * self.data["node_seconds"]
            )
            if utility > value:
                best = candidates
        return best

def joint_label(sequence, observed):
    if any((a != b for (a, b) in zip(sequence, observed))):
        return 0
    return 1 if len(observed) >= len(sequence) else None

def branch_value(node, root):
    value = 1.0
    while node is not root:
        parent = node.parent
        if parent.final is not None:
            factor = float(node.token == parent.final)
        elif parent.second is not None and parent.risk_score is not None:
            factor = parent.risk_score if node.token == parent.first else 1 - parent.risk_score
        elif node.token == parent.first:
            factor = 1.0
        elif node.origin == "draft":
            factor = getattr(node, "draft_value", 0.25)
        else:
            factor = 0.25
        value *= factor
        node = parent
    return value
