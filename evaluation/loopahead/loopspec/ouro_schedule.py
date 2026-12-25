import time
import torch
from dataclasses import dataclass, field
from loopspec.decoding import Stopper, subtree
from loopspec.policy import (
    r2_path_conflict,
    select_work,
    should_pause,
    choose_frontier,
    choose_load_length,
    limit_execution,
)

def decision_state(root, parent, anchor, active, available):
    (path, node, known) = ([], anchor, 0)
    while node is not root:
        path.append(node.depth)
        known += node.parent.second is not None
        node = node.parent
    path.append(root.depth)
    depths = [0] * 5
    for node in active:
        depths[node.depth] += 1
    return dict(
        distance=len(parent.prefix) - len(root.prefix),
        active=len(active),
        available=available,
        root_depth=root.depth,
        path_depths=path[::-1],
        depth_counts=depths,
        known_r2=known,
    )

@dataclass(eq=False)
class Node:
    uid: int
    slot: int
    token: int
    prefix: list
    parent: object = None
    origin: str = "prefill"
    depth: int = 0
    children: list = field(default_factory=list)
    first: object = None
    second: object = None
    final: object = None
    score: object = None
    draft_index: int = 0
    suspended: bool = False
    pause_steps: int = 0
    draft_attempted: bool = False
    draft_kind: str = "r1"
    rescue_step: int = 0
    risk_score: object = None

@torch.inference_mode()
def generate_selective(
    engine,
    input_ids,
    runner=None,
    threshold=0.9,
    max_new_tokens=512,
    max_active=32,
    diagnostics=False,
    *,
    path_gate=False,
    extension_tokens=1,
    length_policy=None,
    precall_gate=False,
    extension_budget=None,
    replay=None,
    pause_conflicts=False,
    pause_guard_tokens=0,
    r2_rescue=False,
    rescue_reference=None,
    frontier_rule="deepest",
    execution_limit=None,
    load_gate=False,
    fourth_reference=None,
    state_context=False,
    branch_policy=None,
    revision=None,
    until=None,
    recursive_drafts=True,
    draft_vocabulary=None,
    lifecycle=None,
    execution_pause=True,
):
    assert engine.recurrences == 4 and max_active >= 8
    assert lifecycle is None or (revision is None and (not r2_rescue))
    assert not state_context or (runner is not None and extension_tokens == 3 and (not r2_rescue))
    assert revision is None or (
        runner is not None
        and extension_tokens == 3
        and (not r2_rescue)
        and (fourth_reference is None)
        and (replay is None)
        and (length_policy is None)
    )
    if revision is not None:
        revision.reset()
    risk_threshold = branch_policy.threshold if branch_policy is not None else None
    assert risk_threshold is None or (pause_conflicts and 0 <= risk_threshold <= 1)
    assert 0 <= extension_tokens <= 5 and (extension_tokens > 0 or runner is None)
    assert fourth_reference is None or (
        extension_tokens == 4
        and (not r2_rescue)
        and (length_policy is None)
        and (replay is None)
        and (not load_gate)
    )
    assert frontier_rule in ("deepest", "nearest", "deadline")
    assert length_policy is None or extension_tokens == 2
    assert execution_limit is None or 1 <= execution_limit <= max_active
    assert not load_gate or (
        extension_tokens == 3 and execution_limit is not None and (length_policy is None)
    )
    assert not precall_gate or length_policy is not None
    assert 0 <= pause_guard_tokens <= 2
    assert not r2_rescue or (path_gate and length_policy is not None and (runner is not None))
    assert rescue_reference is None or r2_rescue
    assert not r2_rescue or (replay is None and (not precall_gate))
    assert len(input_ids) + max_new_tokens + 16 <= engine.max_seq
    stopper = Stopper(engine.tokenizer, until)
    torch.cuda.synchronize()
    started = time.perf_counter()
    first = int(engine.prefill(input_ids)[-1].argmax())
    if draft_vocabulary is not None:
        draft_vocabulary.prepare([*input_ids, first])
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - started
    free = list(range(engine.capacity - 1, len(input_ids) - 1, -1))
    (active, events) = ([], [])
    next_uid = 0
    step = work = discarded = peak = 0
    draft_calls = draft_added = draft_low_confidence = draft_budget_skips = 0
    draft_eligible = draft_path_filtered = draft_path_skips = 0
    draft_direct_checks = draft_direct_correct = draft_ancestor_pruned = 0
    deferred_native = 0
    draft_seconds = 0.0
    policy_seconds = 0.0
    precall_checks = precall_skips = extension_budget_skips = 0
    pause_events = resume_events = paused_node_steps = dependency_waits = 0
    paused_committed = committed_pause_steps = 0
    schedule_seconds = 0.0
    execution_waits = execution_limited_steps = 0
    rescue_calls = rescue_added = rescue_checks = rescue_correct = rescue_pruned = 0
    rescue_seconds = 0.0
    rescue_latencies = []
    fourth_oracle_counts = dict(
        capacity=0, censored=0, wrong_prefix=0, already_correct=0, replaced=0
    )
    risk_calls = risk_nodes = 0
    risk_seconds = 0.0
    counts = dict(first=0, second=0, draft=0, restart=0)
    (commit_steps, commit_sources, committed_slots) = ([], [], [])
    commit_sizes = []
    batch_size_histogram = {}
    deferred_drafts = set()
    recursion_blocks = 0
    positions = max(2, extension_tokens)
    extension_lengths = {i: 0 for i in range(positions + 1)}
    draft_checks_by_index = {i: 0 for i in range(1, positions + 1)}
    draft_correct_by_index = {i: 0 for i in range(1, positions + 1)}

    def record(kind, **values):
        if diagnostics:
            events.append(dict(event=kind, step=step, **values))

    def create(
        token, prefix, parent=None, origin="prefill", score=None, draft_index=0, draft_kind="r1"
    ):
        nonlocal next_uid
        slot = free.pop()
        node = Node(
            next_uid,
            slot,
            token,
            prefix + [slot],
            parent,
            origin,
            score=score,
            draft_index=draft_index,
            draft_kind=draft_kind,
            rescue_step=step if draft_kind == "r2" else 0,
        )
        next_uid += 1
        active.append(node)
        if lifecycle is not None:
            lifecycle.create(node)
        if parent is not None:
            parent.children.append(node)
        record(
            "create",
            uid=node.uid,
            parent=parent.uid if parent else None,
            position=len(prefix),
            token=token,
            origin=origin,
            confidence=score,
            draft_index=draft_index,
            draft_kind=draft_kind,
        )
        return node

    def native_child(parent, token, origin):
        nonlocal deferred_native
        if any((child.token == token for child in parent.children)):
            return
        if len(active) >= max_active:
            deferred_native += 1
            return
        create(token, parent.prefix, parent, origin)

    def fill_native():
        for node in sorted(list(active), key=lambda x: len(x.prefix)):
            if pause_conflicts and should_pause(node, root, pause_guard_tokens, risk_threshold):
                continue
            if node.first is not None:
                native_child(node, node.first, "first")
            if node.second is not None and node.second != node.first:
                native_child(node, node.second, "second")

    root = create(first, list(range(len(input_ids))))
    output = [first]
    torch.cuda.synchronize()
    started = time.perf_counter()
    while len(output) < max_new_tokens and (not stopper(output)):
        scheduling_started = time.perf_counter()
        if branch_policy is not None:
            candidates = [
                n
                for n in active
                if n is not root and n.parent.depth in (2, 3) and (n.risk_score is None)
            ]
            if candidates:
                before = time.perf_counter()
                probabilities = branch_policy.score(candidates)
                risk_seconds += time.perf_counter() - before
                risk_calls += 1
                risk_nodes += len(candidates)
                for node, probability in zip(candidates, probabilities):
                    node.risk_score = probability
                record(
                    "risk",
                    root_uid=root.uid,
                    nodes=[
                        dict(
                            uid=n.uid,
                            parent_uid=n.parent.uid,
                            parent_depth=n.parent.depth,
                            probability=p,
                        )
                        for (n, p) in zip(candidates, probabilities)
                    ],
                )
        (working, paused, blocked) = select_work(
            active, root, pause_conflicts and execution_pause, pause_guard_tokens, risk_threshold
        )
        (working, delayed) = limit_execution(working, execution_limit)
        execution_waits += len(delayed)
        execution_limited_steps += bool(delayed)
        for node in paused:
            pause_events += int(not node.suspended)
            node.suspended = True
            node.pause_steps += 1
        for node in working:
            resume_events += int(node.suspended)
            node.suspended = False
        paused_node_steps += len(paused)
        dependency_waits += len(blocked)
        schedule_seconds += time.perf_counter() - scheduling_started
        assert working and len(working) <= max_active
        peak = max(peak, len(working))
        batch_size_histogram[len(working)] = batch_size_histogram.get(len(working), 0) + 1
        engine.step(working)
        step += 1
        if diagnostics:
            record(
                "execute",
                root_uid=root.uid,
                nodes=[dict(uid=n.uid, depth=n.depth) for n in working],
                paused=[n.uid for n in paused],
                blocked=[n.uid for n in blocked],
                delayed=[n.uid for n in delayed],
            )
        work += len(working)
        for node in working:
            node.depth += 1
        if lifecycle is not None:
            lifecycle.advance(working, 1)
        readers = [node for node in working if node.depth in (1, 2, 4)]
        predictions = engine.readout(readers) if readers else []
        (new_first, new_second) = ([], [])
        for node, token in zip(readers, predictions):
            if node.depth == 1:
                node.first = token
                new_first.append(node)
            elif node.depth == 2:
                node.second = token
                new_second.append(node)
            else:
                node.final = token
            record(
                "readout",
                uid=node.uid,
                position=len(node.prefix) - 1,
                depth=node.depth,
                token=token,
            )
        fill_native()
        committed = 0
        while root.depth == 4:
            token = root.final
            output.append(token)
            committed += 1
            paused_committed += int(root.pause_steps > 0)
            committed_pause_steps += root.pause_steps
            commit_steps.append(step)
            if diagnostics:
                committed_slots.append(root.slot)
            chosen = next((child for child in root.children if child.token == token), None)
            if lifecycle is not None:
                lifecycle.commit(root, chosen)
            source = (
                ("first" if token == root.first else "second" if token == root.second else "draft")
                if chosen
                else "restart"
            )
            counts[source] += 1
            commit_sources.append(source)
            drafted = [child for child in root.children if child.origin == "draft"]
            draft_direct_checks += len(drafted)
            draft_direct_correct += sum((child.token == token for child in drafted))
            for child in drafted:
                draft_checks_by_index[child.draft_index] += 1
                draft_correct_by_index[child.draft_index] += child.token == token
                if child.draft_kind == "r2":
                    rescue_checks += 1
                    rescue_correct += child.token == token
                    if child.token == token:
                        rescue_latencies.append(step - child.rescue_step)
            record(
                "commit",
                uid=root.uid,
                position=len(root.prefix),
                token=token,
                source=source,
                child_depth=chosen.depth if chosen else 0,
                pause_steps=root.pause_steps,
                learned_candidates=[
                    {"token": c.token, "correct": c.token == token} for c in drafted
                ],
            )
            if len(output) == max_new_tokens or stopper(output):
                break
            if draft_vocabulary is not None:
                draft_vocabulary.commit(token)
            keep = subtree(chosen) if chosen else []
            kept = set(keep)
            removed = [node for node in active if node is not root and node not in kept]
            if lifecycle is not None:
                lifecycle.discard(removed, root)
            removed_work = sum((node.depth for node in removed))
            discarded += removed_work
            draft_ancestor_pruned += sum(
                (node.origin == "draft" and node.parent is not root for node in removed)
            )
            rescue_pruned += sum(
                (
                    node.origin == "draft" and node.draft_kind == "r2" and (node.parent is not root)
                    for node in removed
                )
            )
            record(
                "prune",
                root_uid=root.uid,
                work=removed_work,
                nodes=[
                    {
                        "uid": n.uid,
                        "parent": n.parent.uid,
                        "depth": n.depth,
                        "position": len(n.prefix) - 1,
                        "origin": n.origin,
                    }
                    for n in removed
                ],
            )
            for node in removed:
                free.append(node.slot)
            active = keep
            if chosen is None:
                chosen = create(token, root.prefix)
            root = chosen
        if committed:
            commit_sizes.append(committed)
        if len(output) == max_new_tokens or stopper(output):
            break
        if revision is not None:
            update = revision.propose(new_second, active, root, output, step)
            if update is not None:
                (group, revised_tokens, info) = update
                record("revision_ready", **info)
                if revision.action is not None:
                    max_new_tokens = min(max_new_tokens, len(output) + revision.action["span"])
                if info["apply"]:
                    revision.applied += 1
                    first_change = next(
                        (
                            j
                            for (j, (n, t)) in enumerate(zip(group.nodes, revised_tokens))
                            if n.token != t
                        ),
                        None,
                    )
                    if first_change is not None:
                        revision.changed += 1
                        old = group.nodes[first_change]
                        removed = subtree(old)
                        removed_set = set(removed)
                        removed_work = sum((n.depth for n in removed))
                        assert root not in removed_set and all((n in active for n in removed))
                        record(
                            "revision_prune",
                            parent_uid=old.parent.uid,
                            old_uid=old.uid,
                            anchor_uid=group.anchor.uid,
                            first_change=first_change,
                            work=removed_work,
                            nodes=[dict(uid=n.uid, depth=n.depth) for n in removed],
                        )
                        old.parent.children.remove(old)
                        active = [n for n in active if n not in removed_set]
                        free.extend((n.slot for n in removed))
                        discarded += removed_work
                        draft_ancestor_pruned += sum((n.origin == "draft" for n in removed))
                        revision.removed_work += removed_work
                        anchor = (
                            group.anchor if first_change == 0 else group.nodes[first_change - 1]
                        )
                        path_nodes = group.nodes[:first_change]
                        for j in range(first_change, len(revised_tokens)):
                            existing = next(
                                (c for c in anchor.children if c.token == revised_tokens[j]), None
                            )
                            if existing is None:
                                assert len(active) < max_active
                                existing = create(
                                    revised_tokens[j],
                                    anchor.prefix,
                                    anchor,
                                    "revision",
                                    None,
                                    j + 1,
                                )
                                revision.added += 1
                            anchor = existing
                            path_nodes.append(anchor)
                        record(
                            "revision_end",
                            anchor_uid=group.anchor.uid,
                            path_uids=[n.uid for n in path_nodes],
                            tokens=revised_tokens,
                        )
        fill_native()
        if runner is not None:
            if len(active) >= max_active:
                draft_budget_skips += 1
                continue
            live = set(active)
            eligible = []
            if not recursive_drafts:
                from loopspec.policy import unconfirmed_mtp

                deferred_drafts.intersection_update(live)
                for parent in new_first:
                    if parent in live and unconfirmed_mtp(parent, root):
                        deferred_drafts.add(parent)
                        recursion_blocks += 1
                released = [
                    p
                    for p in sorted(deferred_drafts, key=lambda n: n.uid)
                    if not unconfirmed_mtp(p, root)
                ]
                deferred_drafts.difference_update(released)
                new_first = [
                    p for p in new_first if p in live and (not unconfirmed_mtp(p, root))
                ] + released
            for parent in dict.fromkeys(new_first):
                if parent not in live or len(parent.prefix) < runner.window:
                    continue
                anchor = next((n for n in parent.children if n.token == parent.first), None)
                if anchor is not None and (not anchor.children):
                    eligible.append((parent, anchor))
            (candidates, draft_kind) = ([], "r1")
            if path_gate and eligible:
                candidates = [
                    (parent, anchor, r2_path_conflict(anchor, root), "r1")
                    for (parent, anchor) in eligible
                ]
                eligible = [(p, a) for (p, a, conflict, _) in candidates if not conflict]
            if r2_rescue and (not eligible):
                draft_kind = "r2"
                for parent in new_second:
                    if (
                        parent not in live
                        or len(parent.prefix) < runner.window
                        or parent.second == parent.first
                    ):
                        continue
                    anchor = next((n for n in parent.children if n.token == parent.second), None)
                    if (
                        anchor is None
                        or anchor.depth != 0
                        or anchor.children
                        or anchor.draft_attempted
                    ):
                        continue
                    conflict = r2_path_conflict(anchor, root)
                    candidates.append((parent, anchor, conflict, "r2"))
                    if not conflict:
                        eligible.append((parent, anchor))
            if path_gate:
                draft_eligible += len(candidates)
                draft_path_filtered += sum((c for (_, _, c, _) in candidates))
                draft_path_skips += int(bool(candidates) and (not eligible))
                if candidates:
                    record(
                        "gate",
                        root_uid=root.uid,
                        candidates=[
                            dict(parent_uid=p.uid, anchor_uid=a.uid, conflict=c, draft_kind=k)
                            for (p, a, c, k) in candidates
                        ],
                    )
            else:
                draft_eligible += len(eligible)
            if eligible:
                if draft_kind == "r2":
                    (parent, anchor) = min(
                        eligible, key=lambda pair: (len(pair[0].prefix), pair[0].uid)
                    )
                else:
                    (parent, anchor) = choose_frontier(eligible, root, frontier_rule)
                policy_start = time.perf_counter()
                budget = (
                    max_active if extension_budget is None else min(max_active, extension_budget)
                )
                available = max(
                    0, min(1 if draft_kind == "r2" else extension_tokens, budget - len(active))
                )
                state = decision_state(root, parent, anchor, active, available)
                distance = state["distance"]
                forced = replay is not None and step == replay.step
                if forced:
                    replay.begin(state, root, active, output, work, draft_calls)
                    max_new_tokens = min(max_new_tokens, len(output) + replay.span)
                if not available:
                    extension_budget_skips += 1
                    policy_seconds += time.perf_counter() - policy_start
                    continue
                if forced and replay.length == 0:
                    policy_seconds += time.perf_counter() - policy_start
                    continue
                if precall_gate:
                    precall_checks += 1
                    upper = length_policy.upper_scores(state)
                    if max(upper) <= 0:
                        precall_skips += 1
                        record(
                            "precall_skip",
                            state=state,
                            upper_scores=upper,
                            parent_uid=parent.uid,
                            anchor_uid=anchor.uid,
                            root_uid=root.uid,
                        )
                        policy_seconds += time.perf_counter() - policy_start
                        continue
                policy_seconds += time.perf_counter() - policy_start
                before = time.perf_counter()
                context_depths = None
                if state_context:
                    (proposals, context_depths) = runner.propose_with_state(parent, anchor.token)
                else:
                    proposals = runner.propose(parent.prefix, anchor.token)
                call_seconds = time.perf_counter() - before
                draft_seconds += call_seconds
                draft_calls += 1
                anchor.draft_attempted = True
                if draft_kind == "r2":
                    rescue_calls += 1
                    rescue_seconds += call_seconds
                assert len(proposals) >= extension_tokens
                (token, confidence) = proposals[0]
                policy_start = time.perf_counter()
                scores = None
                load_forecast = None
                if forced:
                    length = replay.length
                    assert length <= available
                    (replay.proposals, replay.draft_seconds) = (proposals, call_seconds)
                elif load_gate:
                    (length, load_forecast) = choose_load_length(
                        state["depth_counts"], available, execution_limit
                    )
                elif length_policy is None:
                    assert confidence is not None or threshold == 0
                    length = available if confidence is None or confidence >= threshold else 0
                else:
                    (length, scores) = length_policy.choose([p for (_, p) in proposals], state)
                raw_proposals = proposals
                path = []
                if (
                    diagnostics
                    or fourth_reference is not None
                    or revision is not None
                    or (draft_kind == "r2" and rescue_reference is not None)
                ):
                    node = anchor
                    while node is not root:
                        path.append(node.token)
                        node = node.parent
                    path.append(root.token)
                    path.reverse()
                oracle_override = draft_kind == "r2" and rescue_reference is not None
                fourth_status = None
                if oracle_override:
                    from loopspec.policy import ideal_rescue

                    (proposals, length) = ideal_rescue(rescue_reference, output, path, proposals)
                    (token, confidence) = proposals[0]
                elif fourth_reference is not None:
                    from loopspec.policy import ideal_fourth

                    oracle_override = True
                    (proposals, fourth_status) = ideal_fourth(
                        fourth_reference, output, path, proposals, length
                    )
                    fourth_oracle_counts[fourth_status] += 1
                initial_oracle_status = None
                if revision is not None:
                    (revised, initial_oracle_status) = revision.initial(
                        output, path, [t for (t, _) in proposals]
                    )
                    if initial_oracle_status is not None:
                        proposals = [(t, None) for t in revised]
                        (token, confidence) = proposals[0]
                        oracle_override = True
                policy_seconds += time.perf_counter() - policy_start
                admitted = length > 0
                extension_lengths[length] += 1
                record(
                    "draft",
                    parent_uid=parent.uid,
                    anchor_uid=anchor.uid,
                    root_uid=root.uid,
                    token=token,
                    confidence=confidence,
                    admitted=admitted,
                    ancestor_distance=distance,
                    active_before=len(active),
                    available=available,
                    proposals=proposals,
                    length=length,
                    utility_scores=scores,
                    load_forecast=load_forecast,
                    state=state,
                    draft_kind=draft_kind,
                    raw_proposals=raw_proposals,
                    oracle_override=oracle_override,
                    fourth_oracle_status=fourth_status,
                    initial_oracle_status=initial_oracle_status,
                    context_depths=context_depths,
                    path_start=len(output) - 1,
                    path_tokens=path,
                )
                if admitted:
                    (group_anchor, group_nodes) = (anchor, [])
                    for index, (token, confidence) in enumerate(proposals[:length], 1):
                        anchor = create(
                            token, anchor.prefix, anchor, "draft", confidence, index, draft_kind
                        )
                        group_nodes.append(anchor)
                        draft_added += 1
                        rescue_added += draft_kind == "r2"
                    if revision is not None:
                        revision.observe(parent, group_anchor, group_nodes, runner, step)
                else:
                    draft_low_confidence += 1
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    replay_result = replay.finish(output, step, work, draft_calls) if replay is not None else None
    if replay_result is not None:
        replay_result["terminal_work"] = dict(
            active_nodes=len(active),
            unfinished_nodes=sum((n.depth < 4 for n in active)),
            remaining_recurrences=sum((4 - n.depth for n in active)),
            active_depths=[n.depth for n in active],
        )
    count = len(output) - 1
    assert sum(counts.values()) == sum(commit_sizes) == count
    result = dict(
        method="selective_r1",
        token_ids=output,
        text=stopper.text(output),
        decode_tokens=count,
        decode_seconds=seconds,
        tokens_per_second=count / seconds,
        prefill_seconds=prefill_seconds,
        pipeline_steps=step,
        branch_loop_evaluations=work,
        discarded_branch_loop_evaluations=discarded,
        peak_batch=peak,
        accepted=counts,
        batch_size_histogram=batch_size_histogram,
        commit_steps=commit_steps,
        commit_sources=commit_sources,
        commit_sizes=commit_sizes,
        draft_seconds=draft_seconds,
        draft_calls=draft_calls,
        draft_added=draft_added,
        policy_seconds=policy_seconds,
        precall_checks=precall_checks,
        precall_skips=precall_skips,
        extension_budget_skips=extension_budget_skips,
        extension_budget=extension_budget,
        precall_gate=precall_gate,
        pause_conflicts=pause_conflicts,
        pause_events=pause_events,
        frontier_rule=frontier_rule,
        pause_guard_tokens=pause_guard_tokens,
        execution_limit=execution_limit,
        load_gate=load_gate,
        execution_waits=execution_waits,
        execution_limited_steps=execution_limited_steps,
        resume_events=resume_events,
        paused_node_steps=paused_node_steps,
        dependency_waits=dependency_waits,
        paused_committed=paused_committed,
        committed_pause_steps=committed_pause_steps,
        schedule_seconds=schedule_seconds,
        draft_low_confidence=draft_low_confidence,
        draft_budget_skips=draft_budget_skips,
        draft_eligible=draft_eligible,
        draft_path_filtered=draft_path_filtered,
        draft_path_skips=draft_path_skips,
        path_gate=path_gate,
        deferred_native=deferred_native,
        draft_direct_checks=draft_direct_checks,
        draft_direct_correct=draft_direct_correct,
        draft_ancestor_pruned=draft_ancestor_pruned,
        threshold=threshold if runner is not None else None,
        max_active=max_active,
        extension_tokens=extension_tokens,
        extension_lengths=extension_lengths,
        draft_checks_by_index=draft_checks_by_index,
        draft_correct_by_index=draft_correct_by_index,
    )
    result.update(
        r2_rescue=r2_rescue,
        oracle_tokens_used=rescue_reference is not None
        or fourth_reference is not None
        or (revision is not None and revision.is_oracle),
        revision_oracle=revision is not None and revision.is_oracle,
        revision=revision.finish() if revision is not None else None,
        state_context=state_context,
        risk_scoring=branch_policy is not None,
        risk_threshold=risk_threshold,
        risk_calls=risk_calls,
        risk_nodes=risk_nodes,
        risk_seconds=risk_seconds,
        fourth_oracle=fourth_reference is not None,
        fourth_oracle_counts=fourth_oracle_counts,
        rescue_calls=rescue_calls,
        rescue_added=rescue_added,
        rescue_seconds=rescue_seconds,
        rescue_checks=rescue_checks,
        rescue_correct=rescue_correct,
        rescue_ancestor_pruned=rescue_pruned,
        rescue_latency_steps=rescue_latencies,
    )
    if replay is not None:
        result["replay"] = replay_result
    if diagnostics:
        result.update(events=events, committed_slots=committed_slots)
    result.update(
        recursive_drafts=recursive_drafts,
        recursion_blocks=recursion_blocks,
        padded_branch_loop_evaluations=sum(
            ((1 << (n - 1).bit_length()) * c for (n, c) in batch_size_histogram.items())
        ),
    )
    if draft_vocabulary is not None:
        result["draft_vocabulary"] = draft_vocabulary.statistics()
    if lifecycle is not None:
        result["draft_lifecycle"] = lifecycle.finish(active, draft_added)
    return result
