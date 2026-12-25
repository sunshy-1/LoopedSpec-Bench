"""SGLang-backed batch-1 serving runtime for lossless recurrent LoopSpec.

The external workload contains one request at a time. Internal lanes process
token replicas at different recurrent depths. This class connects those lanes
to SGLang batches, branch-local KV timelines, and graph-owned state banks.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from copy import copy
import os
import torch

from sglang.srt.sampling.sampling_params import SamplingParams

from ..modeling.contracts import RecurrentState
from .batch_pool import DecodeBatchPool
from .branching.manager import BranchManager, TimelineCursor
from .metadata import MetadataRow

from torch import Tensor

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner

from .pipeline import PipelineLane

class RecurrentRequest:
    """One request with native rows for its role and recurrence timelines."""

    def __init__(
        self,
        runner: ModelRunner,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
    ) -> None:
        """Create per-request bookkeeping without running the model.

        runner must have a LoopSpec schedule and recurrent graph runner installed.
        prompt_ids is a nonempty token sequence, copied into this request.
        max_new_tokens is the completion budget including the prefill prediction.
        This object owns batch reuse and KV branch tracking, not token selection.
        """
        if not prompt_ids:
            raise ValueError("the prompt must contain at least one token")
        self.runner = runner
        self.call_events = []
        self.call_widths = []
        self.bucket_hist = {}
        self.real_hist = {}
        self.mapping_checks = 0
        model = runner.model
        self.prompt_ids = list(prompt_ids)
        self.stages = runner.recurrent_stages
        schedule = runner.pipeline_schedule
        if schedule is None:
            raise ValueError("LoopSpec requires a pipeline schedule")
        self.endpoint_stages = schedule.endpoint_stages
        self.has_pre_attention = bool(model.attention_layers["pre"])
        self.has_post_attention = bool(model.attention_layers["post"])

        self.prefill_len = len(self.prompt_ids) - 1

        sampling_params = SamplingParams(temperature=0, max_new_tokens=max_new_tokens + 1)
        self.batches = DecodeBatchPool(runner)
        self.branch_manager = BranchManager(runner, sampling_params)

    def begin_decode_cycle(self) -> None:
        """Reset CPU staging-slot counters at the start of executor.forward().

        Keep allocated buffers and cached batches. This call does not itself
        wait for GPU completion; staging slots protect their own pending uploads.
        """
        self.batches.begin_cycle()

    def retain_branches(self, lanes: Iterable[PipelineLane]) -> None:
        """Keep KV timelines needed by lanes and release discarded branches.

        Lane branch IDs identify logical ancestry, not physical request rows.
        Passing no lanes closes the branch manager's request. Hidden-state bank
        slot ownership is tracked separately by the executor.
        """
        self.branch_manager.retain_branches(lanes)

    def _forward(
        self,
        role: str,
        forward_batch: ForwardBatch,
        state: RecurrentState | None = None,
    ) -> RecurrentState | LogitsProcessorOutput:
        """Run pre, recurrent, or post using eager prefill or an exact decode graph.

        Attach role to the batch. Eager prefill passes state explicitly between
        roles, so its hidden/injected tensors are attached to the batch too.
        Decode omits state: captured kernels gather it from GPU state banks.
        Return RecurrentState for pre/core or LogitsProcessorOutput for post.
        Returning from a graph launch does not imply GPU work has completed.
        """
        forward_batch.recurrent_role = role
        if state is not None:
            forward_batch.hidden_states = state.hidden
            forward_batch.injected = state.injected
        if forward_batch.forward_mode.is_cuda_graph():
            self.call_widths.append((role, forward_batch.batch_size))
            if os.environ.get('CHAIN_TRACE', '1') != '1':
                return self.runner.decode_cuda_graph_runner.execute_exact(forward_batch)
            started = torch.cuda.Event(enable_timing=True)
            ended = torch.cuda.Event(enable_timing=True)
            started.record()
            output = self.runner.decode_cuda_graph_runner.execute_exact(forward_batch)
            ended.record()
            self.call_events.append((role, forward_batch.batch_size, started, ended))
            return output
        result = self.runner.forward(forward_batch)
        return result.logits_output

    def prefill(self) -> Tensor:
        """Populate prompt KV timelines and return final-depth logits [1, vocab_size].

        Process every prompt token eagerly: pre once, core at every recurrence,
        and post at every readout depth that needs its own prefix KV. An
        attention-free post runs only at final depth. Only the final prompt
        position's final-depth logits are returned; the caller selects the first
        completion token. The returned tensor stays on the model's device.

        Reset shared request/KV pools first: this requires the server's single
        external-request execution model, not concurrent HTTP request execution.
        """
        processed_ids = self.prompt_ids
        self.branch_manager.reset_for_request()

        if self.has_pre_attention:
            pre_cursor, pre_batch = (self.branch_manager.create_prefilled_timeline("pre", processed_ids))
            state = self._forward("pre", pre_batch)
        else:
            pre_cursor = None
            state = None

        endpoint_states: dict[int, RecurrentState] = {}
        core_cursors: list[TimelineCursor] = []
        for stage in range(self.stages):
            cursor, core_batch = (self.branch_manager.create_prefilled_timeline(f"core-{stage}", processed_ids))
            if state is None:

                pre_batch = copy(core_batch)
                pre_batch.mark_forward_metadata_ready()
                state = self._forward("pre", pre_batch)
                self.pre_decode_template = pre_batch
            state.positions = core_batch.positions
            state = self._forward("recurrent", core_batch, state)
            core_cursors.append(cursor)

            if self.has_post_attention and stage in self.endpoint_stages:

                endpoint_states[stage] = RecurrentState(
                    hidden=state.hidden.clone(),
                    positions=state.positions,
                    injected=(None if state.injected is None else state.injected.clone()),
                )

        final_output: LogitsProcessorOutput | None = None
        post_cursors: dict[int, TimelineCursor] = {}
        if self.has_post_attention:

            for stage in self.endpoint_stages:
                cursor, post_batch = (self.branch_manager.create_prefilled_timeline(f"post-{stage}", processed_ids))
                endpoint_state = endpoint_states[stage]
                endpoint_state.positions = post_batch.positions
                endpoint_output = self._forward("post", post_batch, endpoint_state)
                post_cursors[stage] = cursor
                if stage == self.stages - 1:
                    final_output = endpoint_output
        else:

            state.positions = core_batch.positions
            core_batch.mark_forward_metadata_ready()
            final_output = self._forward("post", core_batch, state)

        if final_output is None:
            raise RuntimeError("prefill did not reach the final endpoint")
        self.branch_manager.initialize_root(
            pre_cursors={} if pre_cursor is None else {0: pre_cursor},
            core_cursors=dict(enumerate(core_cursors)),
            post_cursors=dict(post_cursors),
        )

        graph_runner = self.runner.decode_cuda_graph_runner
        allocator = self.runner.token_to_kv_pool_allocator

        allocated_slots = allocator.size - allocator.available_size()
        if not hasattr(self.runner,"cb_forks"): graph_runner.begin_recurrent_request(allocated_slots)

        return final_output.next_token_logits[-1:]

    def finish_without_pipeline(self) -> None:
        """Release the full-prompt root when no decode lane will start."""
        self.branch_manager.retain_branches(())

    def _decode(
        self,
        cursors: Sequence[TimelineCursor],
        token_ids: Sequence[int],
        role: str,
        state_input_slots: Sequence[int] | None = None,
        state_output_slots: Sequence[int] | None = None,
    ) -> tuple[RecurrentState | LogitsProcessorOutput, ForwardBatch]:
        """Run one token per attention-bearing timeline and advance its cursor.

        cursors and token_ids have equal lengths and matching lane order. role
        selects pre/recurrent/post. Optional state-slot lists index hidden/injected
        banks; they are not KV slots. Return the role output and reusable batch.
        Record each reserved KV slot and increment prefix lengths only after
        _forward returns successfully; this is not a CUDA completion barrier.
        """
        from .buckets import bucket_width
        real = len(cursors)
        width = bucket_width(real)
        dummy = []
        manager = self.branch_manager._timeline_manager
        for unused in range(width - real):
            cursor = manager.fork(cursors[0])
            cursor.seq_len = 0
            cursor.pending_parent_req_pool_idx = None
            dummy.append(cursor)
        cursors = list(cursors) + dummy
        token_ids = list(token_ids) + [0] * len(dummy)
        if state_input_slots is not None:
            state_input_slots = list(state_input_slots) + [-1] * len(dummy)
        if state_output_slots is not None:
            state_output_slots = list(state_output_slots) + [-1] * len(dummy)
        if role == 'recurrent':
            self.bucket_hist[width] = self.bucket_hist.get(width, 0) + 1
            self.real_hist[real] = self.real_hist.get(real, 0) + 1
        forward_batch, graph_slots = self.batches.decode(role, cursors, token_ids, state_input_slots, state_output_slots)
        expected = None
        if getattr(self.runner, 'chain_validate', False):
            mapping = self.runner.req_to_token_pool.req_to_token
            expected = {}
            for cursor, slot in zip(cursors, graph_slots, strict=True):
                parent = cursor.pending_parent_req_pool_idx
                if parent in expected:
                    prefix = expected[parent]
                else:
                    source = cursor.req_pool_idx if parent is None else parent
                    prefix = mapping[source, :cursor.seq_len].cpu().tolist()
                expected[cursor.req_pool_idx] = prefix + [slot]
        output = self._forward(role, forward_batch)
        if expected is not None:
            for cursor in cursors:
                actual = mapping[cursor.req_pool_idx, :cursor.seq_len + 1].cpu().tolist()
                if actual != expected[cursor.req_pool_idx]:
                    raise AssertionError('causal depth KV mapping mismatch')
                self.mapping_checks += 1

        for cursor, slot in zip(cursors, graph_slots, strict=True):
            cursor.owned_kv_slots.append(slot)
            cursor.pending_parent_req_pool_idx = None
        for cursor in cursors:
            cursor.seq_len += 1
        for cursor in dummy:
            manager.release(cursor)
        if hasattr(output, 'next_token_logits') and width != real:
            from types import SimpleNamespace
            output = SimpleNamespace(next_token_logits=output.next_token_logits[:real])
        return output, forward_batch

    def _direct_state_role(
        self,
        role: str,
        template: ForwardBatch,
        batch_size: int,
        metadata_rows: Mapping[MetadataRow, Sequence[int]],
    ) -> RecurrentState | LogitsProcessorOutput:
        """Prepare and replay attention-free pre/post without creating KV timelines.

        template seeds the cached batch on its first use; metadata_rows supplies
        current token/position/state-slot values for batch_size selected lanes.
        Return pre state or post logits; no cursor or KV ownership is advanced.
        """
        from .buckets import bucket_width
        width = bucket_width(batch_size)
        metadata_rows = {key: list(values) + ([-1] if key in (MetadataRow.STATE_INPUT, MetadataRow.STATE_OUTPUT) else [0]) * (width - batch_size)
                         for key, values in metadata_rows.items()}
        forward_batch = self.batches.direct(role, template, width, metadata_rows)
        output = self._forward(role, forward_batch)
        if hasattr(output, 'next_token_logits') and width != batch_size:
            from types import SimpleNamespace
            output = SimpleNamespace(next_token_logits=output.next_token_logits[:batch_size])
        return output

    def pre_batch(
        self,
        tokens: Sequence[int],
        indexes: Sequence[int],
        branches: Sequence[int],
        parent_branches: Sequence[int | None],
        state_output_slots: Sequence[int],
    ) -> None:
        """Initialize the selected new lanes' hidden states with one pre pass.

        All sequences have matching order and length. tokens are the input IDs;
        indexes are their lanes' next-token completion indices (index=1 means
        the input is completion[0]). branches/parent_branches are logical IDs
        used only when pre has attention. state_output_slots selects GPU bank
        rows receiving pre's hidden and, for Raven, injected state. Return nothing;
        later recurrent graphs read the results from those bank slots.
        """
        if not self.has_pre_attention:
            batch_size = len(tokens)
            self._direct_state_role("pre", self.pre_decode_template, batch_size,
                {
                    MetadataRow.POSITION: [self.prefill_len + index for index in indexes],
                    MetadataRow.TOKEN: tokens,
                    MetadataRow.STATE_OUTPUT: state_output_slots,
                },
            )
            return

        cursors = self.branch_manager.get_or_create_cursors("pre", [0] * len(branches), branches, parent_branches)
        self._decode(cursors, tokens, "pre", state_output_slots=state_output_slots)

    def recurrent(
        self,
        stage_ids: Sequence[int],
        token_ids: Sequence[int],
        branch_ids: Sequence[int],
        parent_branch_ids: Sequence[int | None],
        state_slots: Sequence[int],
    ) -> ForwardBatch:
        """Execute ONE core iteration per lane, using that iteration's KV timeline.

        All sequences share lane order and length. stage_ids are zero-based
        core repetition numbers, not transformer layer IDs. branch IDs select
        logical ancestry; state_slots selects bank rows for both input and output.
        The executor calls this K times per cycle. Return the reusable batch as
        a possible post template; updated hidden states remain in the GPU bank.
        """
        cursors = self.branch_manager.get_or_create_cursors("core", stage_ids, branch_ids, parent_branch_ids)
        _, forward_batch = self._decode(cursors, token_ids, "recurrent", state_input_slots=state_slots, state_output_slots=state_slots)
        return forward_batch

    def pre_chain(
        self,
        tokens: Sequence[int],
        indexes: Sequence[int],
        branches: Sequence[int],
        parent_branches: Sequence[int | None],
        state_output_slots: Sequence[int],
    ) -> None:
        """Initialize linked chain positions in causal order, one at a time.

        Each position after the first must name the previous position's branch
        as its parent. Serial calls ensure attention-bearing pre roles copy the
        already-populated parent mapping rather than a stale same-batch prefix.
        """
        rows = zip(tokens, indexes, branches, parent_branches, state_output_slots, strict=True)
        for token, index, branch, parent, slot in rows:
            self.pre_batch([token], [index], [branch], [parent], [slot])

    def recurrent_chain(
        self,
        stage_id: int,
        token_ids: Sequence[int],
        branch_ids: Sequence[int],
        parent_branch_ids: Sequence[int | None],
        state_slots: Sequence[int],
    ) -> ForwardBatch:
        """Advance linked chain positions one causal position at a time.

        All positions execute the same recurrent depth. The next position's
        branch is forked only after its predecessor has appended this depth's
        KV, preserving prefix causality. This is intentionally serial and is a
        correctness primitive, not a throughput-optimized chain scheduler.
        """
        last_batch = None
        rows = zip(token_ids, branch_ids, parent_branch_ids, state_slots, strict=True)
        for token, branch, parent, slot in rows:
            last_batch = self.recurrent(
                [stage_id], [token], [branch], [parent], [slot]
            )
        if last_batch is None:
            raise ValueError("a causal chain must contain at least one position")
        return last_batch

    def post(
        self,
        forward_batch: ForwardBatch,
        rows: Collection[int],
        endpoint_stages: Sequence[int],
        branch_ids: Sequence[int],
        parent_branch_ids: Sequence[int | None],
        state_slots: Sequence[int],
    ) -> LogitsProcessorOutput:
        """Compute next-token logits for selected q1/q2/final lanes, in rows order.

        forward_batch is the last core batch, used as an attention-free template.
        rows contains indices into the full core batch (the caller passes a dict,
        whose keys preserve order). state_slots covers that full batch; select
        only rows' entries. endpoint_stages and both branch-ID sequences already
        cover only the selected lanes in the same order. Endpoint stages are the
        last core iteration before each readout, not a post-layer index.

        Return LogitsProcessorOutput with next_token_logits [len(rows), vocab_size].
        Sampling and final proposal verification happen later in the executor.
        """
        selected_state_slots = [state_slots[row] for row in rows]
        if not self.has_post_attention:
            return self._direct_state_role("post", forward_batch, len(rows),
                {MetadataRow.STATE_INPUT: selected_state_slots},
            )

        cursors = self.branch_manager.get_or_create_cursors("post", endpoint_stages, branch_ids, parent_branch_ids)

        return self._decode(cursors, [0] * len(rows), "post", state_input_slots=selected_state_slots)[0]
