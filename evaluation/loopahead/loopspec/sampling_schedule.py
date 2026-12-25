import time
import torch
from loopspec.decoding import Stopper, subtree
from loopspec.ouro_schedule import Node
from loopspec.admission import branch_value, joint_label

def sampling_path_conflict(node, root, early, support=True):
    while node is not root:
        parent = node.parent
        if support and parent.final is not None:
            allowed = (parent.final,)
        elif parent.second is not None:
            allowed = (parent.first, parent.second) if support else (parent.second,)
        elif early and parent.first is not None:
            allowed = (parent.first,)
        else:
            allowed = None
        if allowed is not None and node.token not in allowed:
            return True
        node = parent
    return False

def select_sampling_work(
    active, root, limit, *, stride, final_depth, early, guard, native_supported, support
):
    (working, selected) = ([], set())
    priority = lambda n: (
        native_supported is not None and n.uid not in native_supported,
        len(n.prefix),
    )
    for node in sorted((n for n in active if n.depth < final_depth), key=priority):
        if len(node.prefix) - len(root.prefix) > guard and sampling_path_conflict(
            node, root, early, support
        ):
            continue
        ancestor = node.parent
        ready = True
        while node is not root and ancestor is not root.parent:
            if ancestor.depth < node.depth + stride and (
                not (ancestor.depth == node.depth and ancestor in selected)
            ):
                ready = False
                break
            ancestor = ancestor.parent
        if ready:
            working.append(node)
            selected.add(node)
        if len(working) == limit:
            break
    assert root in selected
    return working

@torch.inference_mode()
def generate_stochastic(
    engine,
    ids,
    runner=None,
    max_new_tokens=512,
    *,
    until=None,
    seed=42,
    support=True,
    max_active=32,
    execution_limit=16,
    diagnostics=False,
    draft_vocabulary=None,
):
    raven = engine.endpoints[-1] == 32
    (stride, final_depth) = (2, 32) if raven else (1, 4)
    early = raven and engine.endpoints[0] == 4
    guard = 1 if early else 2
    horizon = 2 if raven else 3
    assert not engine.coupled or (runner is not None and support)
    assert len(ids) + max_new_tokens + 32 <= engine.max_seq
    stopper = Stopper(engine.tokenizer, until)
    torch.cuda.synchronize()
    start = time.perf_counter()
    logits = engine.prefill(ids, seed) if raven else engine.prefill(ids)[-1]
    first = int(logits.argmax())
    if draft_vocabulary is not None:
        draft_vocabulary.prepare([*ids, first])
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - start
    capacity = engine.alloc_capacity if raven else engine.capacity
    free = list(range(capacity - 1, len(ids) - 1, -1))
    (active, output, committed_slots) = ([], [first], [])
    native_supported = set() if raven else None
    uid = steps = work = discarded = head_calls = head_added = 0
    head_seconds = 0.0
    (peak, last_burst) = (0, -4)
    accepted = dict(first=0, second=0, draft=0, restart=0)
    draft_checked = [0] * horizon
    draft_correct = [0] * horizon
    batch_histogram = {}

    def create(token, prefix, parent=None, origin="prefill", draft_index=0):
        nonlocal uid, peak
        slot = free.pop()
        node = Node(uid, slot, token, prefix + [slot], parent, origin, draft_index=draft_index)
        uid += 1
        active.append(node)
        peak = max(peak, len(active))
        if parent is not None:
            parent.children.append(node)
        elif raven:
            native_supported.add(node.uid)
        if engine.coupled:
            engine.sampling.new_node(slot)
        return node

    def paused(node):
        return len(node.prefix) - len(root.prefix) > guard and sampling_path_conflict(
            node, root, early, support
        )

    def fill_native():
        for node in sorted(list(active), key=lambda n: len(n.prefix)):
            if paused(node) or (raven and len(node.prefix) - len(ids) + 1 >= max_new_tokens):
                continue
            for token, origin in ((node.first, "first"), (node.second, "second")):
                if token is None:
                    continue
                child = next((c for c in node.children if c.token == token), None)
                if child is None and len(active) < max_active:
                    child = create(token, node.prefix, node, origin)
                if raven and child is not None and (node.uid in native_supported):
                    native_supported.add(child.uid)

    root = create(first, list(range(len(ids))))
    torch.cuda.synchronize()
    start = time.perf_counter()
    while len(output) < max_new_tokens and (not stopper(output)):
        working = select_sampling_work(
            active,
            root,
            execution_limit,
            stride=stride,
            final_depth=final_depth,
            early=early,
            guard=guard,
            native_supported=native_supported,
            support=support,
        )
        if raven:
            fresh = [n for n in working if n.depth == 0]
            if fresh:
                engine.execute(fresh, "pre")
            engine.execute(working, "core")
        else:
            engine.step(working)
        steps += 1
        work += len(working) * stride
        batch_histogram[len(working)] = batch_histogram.get(len(working), 0) + 1
        for node in working:
            node.depth += stride
        readers = [n for n in working if n.depth in engine.endpoints]
        predictions = (
            (engine.execute(readers, "post") if raven else engine.readout(readers))
            if readers
            else []
        )
        new_first = []
        for node, token in zip(readers, predictions):
            if node.depth == engine.endpoints[0]:
                node.first = token
                new_first.append(node)
            elif node.depth == engine.endpoints[1]:
                node.second = token
            else:
                node.final = token
        fill_native()
        while root.depth == final_depth:
            token = root.final
            output.append(token)
            chosen = next((c for c in root.children if c.token == token), None)
            source = (
                ("first" if token == root.first else "second" if token == root.second else "draft")
                if chosen
                else "restart"
            )
            accepted[source] += 1
            committed_slots.append(root.slot)
            for child in root.children:
                if child.origin == "draft":
                    draft_checked[child.draft_index - 1] += 1
                    draft_correct[child.draft_index - 1] += child.token == token
            if len(output) == max_new_tokens or stopper(output):
                break
            if draft_vocabulary is not None:
                draft_vocabulary.commit(token)
            keep = subtree(chosen) if chosen else []
            kept = set(keep)
            removed = [n for n in active if n is not root and n not in kept]
            discarded += sum((n.depth for n in removed))
            free.extend((n.slot for n in removed))
            active = keep
            if chosen is None:
                chosen = create(token, root.prefix)
            root = chosen
            if raven:
                native_supported.intersection_update((n.uid for n in active))
                native_supported.add(root.uid)
        if len(output) == max_new_tokens or stopper(output):
            break
        fill_native()
        if runner is None or len(active) >= max_active:
            continue
        (live, eligible) = (set(active), [])
        for parent in new_first:
            if parent not in live or len(parent.prefix) < runner.window:
                continue
            anchor = next((c for c in parent.children if c.token == parent.first), None)
            if (
                anchor is None
                or anchor.children
                or sampling_path_conflict(anchor, root, early, support)
            ):
                continue
            if engine.coupled and anchor.first is not None:
                continue
            eligible.append((parent, anchor))
        if not eligible:
            continue
        (parent, anchor) = min(eligible, key=lambda pair: len(pair[0].prefix))
        available = min(horizon, max_active - len(active))
        if raven:
            available = min(available, max_new_tokens - (len(anchor.prefix) - len(ids) + 1))
            pending = len(
                select_sampling_work(
                    active,
                    root,
                    len(active),
                    stride=stride,
                    final_depth=final_depth,
                    early=early,
                    guard=guard,
                    native_supported=native_supported,
                    support=support,
                )
            )
            bucket = min(execution_limit, 1 << (pending - 1).bit_length())
            if (
                pending == bucket == 8
                and execution_limit == 16
                and (len(output) - last_burst >= 4)
                and (available > 0)
            ):
                bucket = 16
                last_burst = len(output)
            available = min(available, max(0, bucket - pending))
        if available <= 0:
            continue
        before = time.perf_counter()
        proposals = (
            runner.propose(parent.prefix, anchor.token, available)
            if raven
            else runner.propose(parent.prefix, anchor.token)
        )
        head_seconds += time.perf_counter() - before
        head_calls += 1
        for i, (token, _) in enumerate(proposals[:available]):
            if engine.coupled:
                runner.bind(anchor, i, token)
            anchor = create(token, anchor.prefix, anchor, "draft", i + 1)
            head_added += 1
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    result = dict(
        method="ours",
        token_ids=output,
        text=stopper.text(output),
        decode_tokens=len(output) - 1,
        decode_seconds=seconds,
        tokens_per_second=(len(output) - 1) / seconds,
        prefill_seconds=prefill_seconds,
        pipeline_steps=steps,
        recurrent_steps=steps * stride,
        branch_loop_evaluations=work,
        discarded_branch_loop_evaluations=discarded,
        draft_calls=head_calls,
        draft_seconds=head_seconds,
        draft_added=head_added,
        accepted=accepted,
        peak_active=peak,
        core_batch_histogram=batch_histogram,
        draft_checks_by_index=draft_checked,
        draft_correct_by_index=draft_correct,
        coupled=engine.coupled,
        residual_aware=support,
        sampler_backend=engine.backend,
    )
    if diagnostics:
        result["committed_slots"] = committed_slots
    if engine.coupled:
        s = engine.sampling
        (present, hit) = (s.learned_present[committed_slots], s.learned_accepted[committed_slots])
        result["learned_proposal_checks"] = int(present.sum())
        result["learned_proposal_accepted"] = int((present & hit).sum())
    return result

def nucleus_path_conflict(node, root, early, support=True):
    while node is not root:
        parent = node.parent
        if support and parent.final is not None:
            allowed = (parent.final,)
        elif parent.second is not None:
            allowed = (parent.first, parent.second) if support else (parent.second,)
        elif early and parent.first is not None:
            allowed = (parent.first,)
        else:
            allowed = None
        if allowed is not None and node.token not in allowed:
            return True
        node = parent
    return False

def select_nucleus_work(
    active,
    root,
    limit,
    *,
    stride,
    final_depth,
    early,
    guard,
    native_supported,
    support,
    value_order=False,
):
    (working, selected) = ([], set())
    priority = (
        (lambda n: (len(n.prefix), -branch_value(n, root)))
        if value_order
        else lambda n: (
            native_supported is not None and n.uid not in native_supported,
            len(n.prefix),
        )
    )
    for node in sorted((n for n in active if n.depth < final_depth), key=priority):
        if len(node.prefix) - len(root.prefix) > guard and nucleus_path_conflict(
            node, root, early, support
        ):
            continue
        ancestor = node.parent
        ready = True
        while node is not root and ancestor is not root.parent:
            if ancestor.depth < node.depth + stride and (
                not (ancestor.depth == node.depth and ancestor in selected)
            ):
                ready = False
                break
            ancestor = ancestor.parent
        if ready:
            working.append(node)
            selected.add(node)
        if len(working) == limit:
            break
    assert root in selected
    return working

@torch.inference_mode()
def generate_nucleus(
    engine,
    ids,
    runner=None,
    max_new_tokens=512,
    *,
    until=None,
    seed=42,
    support=True,
    max_active=32,
    execution_limit=16,
    diagnostics=False,
    draft_vocabulary=None,
    policy=None,
    audit=False,
):
    raven = engine.endpoints[-1] == 32
    (stride, final_depth) = (2, 32) if raven else (1, 4)
    early = raven and engine.endpoints[0] == 4
    guard = 1 if early else 2
    horizon = 2 if raven else 3
    assert engine.temperature > 0 and (not engine.coupled) and support
    assert policy is not None
    assert len(ids) + max_new_tokens + 32 <= engine.max_seq
    stopper = Stopper(engine.tokenizer, until)
    torch.cuda.synchronize()
    start = time.perf_counter()
    logits = engine.prefill(ids, seed) if raven else engine.prefill(ids)[-1]
    first = int(logits.argmax())
    if draft_vocabulary is not None:
        draft_vocabulary.prepare([*ids, first])
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - start
    capacity = engine.alloc_capacity if raven else engine.capacity
    free = list(range(capacity - 1, len(ids) - 1, -1))
    (active, output, committed_slots) = ([], [first], [])
    native_supported = set() if raven else None
    uid = steps = work = discarded = head_calls = head_added = 0
    head_seconds = 0.0
    (peak, last_burst) = (0, -4)
    accepted = dict(first=0, second=0, draft=0, restart=0)
    draft_checked = [0] * horizon
    draft_correct = [0] * horizon
    batch_histogram = {}
    (audit_rows, lengths) = ([], {})
    rejected_calls = fork_calls = 0

    def create(token, prefix, parent=None, origin="prefill", draft_index=0):
        nonlocal uid, peak
        slot = free.pop()
        node = Node(uid, slot, token, prefix + [slot], parent, origin, draft_index=draft_index)
        uid += 1
        active.append(node)
        peak = max(peak, len(active))
        if parent is not None:
            parent.children.append(node)
        elif raven:
            native_supported.add(node.uid)
        return node

    def paused(node):
        return len(node.prefix) - len(root.prefix) > guard and nucleus_path_conflict(
            node, root, early, support
        )

    def fill_native():
        for node in sorted(list(active), key=lambda n: len(n.prefix)):
            if paused(node) or (raven and len(node.prefix) - len(ids) + 1 >= max_new_tokens):
                continue
            for token, origin in ((node.first, "first"), (node.second, "second")):
                if token is None:
                    continue
                child = next((c for c in node.children if c.token == token), None)
                if child is None and len(active) < max_active:
                    child = create(token, node.prefix, node, origin)
                if raven and child is not None and (node.uid in native_supported):
                    native_supported.add(child.uid)

    root = create(first, list(range(len(ids))))
    torch.cuda.synchronize()
    start = time.perf_counter()
    while len(output) < max_new_tokens and (not stopper(output)):
        working = select_nucleus_work(
            active,
            root,
            execution_limit,
            stride=stride,
            final_depth=final_depth,
            early=early,
            guard=guard,
            native_supported=native_supported,
            support=support,
            value_order=not policy.probe,
        )
        if raven:
            fresh = [n for n in working if n.depth == 0]
            if fresh:
                engine.execute(fresh, "pre")
            engine.execute(working, "core")
        else:
            engine.step(working)
        steps += 1
        work += len(working) * stride
        batch_histogram[len(working)] = batch_histogram.get(len(working), 0) + 1
        for node in working:
            node.depth += stride
        readers = [n for n in working if n.depth in engine.endpoints]
        predictions = (
            (engine.execute(readers, "post") if raven else engine.readout(readers))
            if readers
            else []
        )
        new_first = []
        for node, token in zip(readers, predictions):
            if node.depth == engine.endpoints[0]:
                node.first = token
                new_first.append(node)
            elif node.depth == engine.endpoints[1]:
                node.second = token
            else:
                node.final = token
        fill_native()
        while root.depth == final_depth:
            token = root.final
            output.append(token)
            chosen = next((c for c in root.children if c.token == token), None)
            source = (
                ("first" if token == root.first else "second" if token == root.second else "draft")
                if chosen
                else "restart"
            )
            accepted[source] += 1
            committed_slots.append(root.slot)
            for child in root.children:
                if child.origin == "draft":
                    draft_checked[child.draft_index - 1] += 1
                    draft_correct[child.draft_index - 1] += child.token == token
            if len(output) == max_new_tokens or stopper(output):
                break
            if draft_vocabulary is not None:
                draft_vocabulary.commit(token)
            keep = subtree(chosen) if chosen else []
            kept = set(keep)
            removed = [n for n in active if n is not root and n not in kept]
            discarded += sum((n.depth for n in removed))
            free.extend((n.slot for n in removed))
            active = keep
            if chosen is None:
                chosen = create(token, root.prefix)
            root = chosen
            if raven:
                native_supported.intersection_update((n.uid for n in active))
                native_supported.add(root.uid)
        if len(output) == max_new_tokens or stopper(output):
            break
        fill_native()
        if runner is None or len(active) >= max_active:
            continue
        (live, eligible) = (set(active), [])
        for parent in new_first:
            if parent not in live or len(parent.prefix) < runner.window:
                continue
            anchor = next((c for c in parent.children if c.token == parent.first), None)
            if (
                anchor is None
                or anchor.children
                or nucleus_path_conflict(anchor, root, early, support)
            ):
                continue
            eligible.append((parent, anchor))
        if not eligible:
            continue
        (parent, anchor) = min(eligible, key=lambda pair: len(pair[0].prefix))
        available = min(horizon, max_active - len(active))
        if raven:
            available = min(available, max_new_tokens - (len(anchor.prefix) - len(ids) + 1))
            pending = len(
                select_nucleus_work(
                    active,
                    root,
                    len(active),
                    stride=stride,
                    final_depth=final_depth,
                    early=early,
                    guard=guard,
                    native_supported=native_supported,
                    support=support,
                    value_order=not policy.probe,
                )
            )
            bucket = min(execution_limit, 1 << (pending - 1).bit_length())
            if (
                pending == bucket == 8
                and execution_limit == 16
                and (len(output) - last_burst >= 4)
                and (available > 0)
            ):
                bucket = 16
                last_burst = len(output)
            available = min(available, max(0, bucket - pending))
        if available <= 0:
            continue
        distance = len(parent.prefix) - len(root.prefix)
        length = policy.precall_length(available, distance)
        if length == 0:
            rejected_calls += 1
            continue
        before = time.perf_counter()
        (proposals, alternative) = runner.propose(parent.prefix, anchor.token, length)
        head_seconds += time.perf_counter() - before
        head_calls += 1
        if audit:
            (path, cursor) = ([], anchor)
            while cursor is not root:
                path.append(cursor.token)
                cursor = cursor.parent
            path.reverse()
            start_index = len(root.prefix) - len(ids)
            for j, (token, confidence) in enumerate(proposals):
                audit_rows.append(
                    dict(
                        index=j + 1,
                        confidence=confidence,
                        distance=distance,
                        start=start_index,
                        prefix=path + [t for (t, _) in proposals[: j + 1]],
                        kind="chain",
                    )
                )
            audit_rows.append(
                dict(
                    index=1,
                    confidence=alternative[1],
                    distance=distance,
                    start=start_index,
                    prefix=path + [alternative[0]],
                    kind="alternative",
                )
            )
        plan = policy.choose(proposals, alternative, distance, available)
        forked = len(plan) == 2 and plan[0][0] == plan[1][0] == 0
        fork_calls += forked
        lengths[len(plan)] = lengths.get(len(plan), 0) + 1
        base = anchor
        for j, token, confidence in plan:
            previous = base if forked else anchor
            anchor = create(token, previous.prefix, previous, "draft", j + 1)
            anchor.draft_value = (
                0.25 if policy.probe else policy.probability(j + 1, confidence, distance)
            )
            head_added += 1
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    result = dict(
        method="ours",
        token_ids=output,
        text=stopper.text(output),
        decode_tokens=len(output) - 1,
        decode_seconds=seconds,
        tokens_per_second=(len(output) - 1) / seconds,
        prefill_seconds=prefill_seconds,
        pipeline_steps=steps,
        recurrent_steps=steps * stride,
        branch_loop_evaluations=work,
        discarded_branch_loop_evaluations=discarded,
        draft_calls=head_calls,
        draft_seconds=head_seconds,
        draft_added=head_added,
        accepted=accepted,
        peak_active=peak,
        core_batch_histogram=batch_histogram,
        draft_checks_by_index=draft_checked,
        draft_correct_by_index=draft_correct,
        coupled=False,
        residual_aware=support,
        sampler_backend=engine.backend,
        draft_length_histogram=lengths,
        skipped_draft_calls=rejected_calls,
        fork_calls=fork_calls,
    )
    if audit:
        for row in audit_rows:
            observed = output[row["start"] : row["start"] + len(row["prefix"])]
            row["joint_hit"] = joint_label(row["prefix"], observed)
            del row["prefix"]
        result["draft_audit"] = audit_rows
    if diagnostics:
        result["committed_slots"] = committed_slots
    return result
