"""Serve LoopSpec requests using SGLang's tokenizer/detokenizer IPC protocol.

This module owns its request loop rather than subclassing SGLang's Scheduler.
External requests run one at a time; parallel LoopSpec lanes belong to one request.
"""

import logging
import signal
from array import array
from collections.abc import Sequence
from multiprocessing.connection import Connection
from time import perf_counter
from typing import Any

import psutil
import torch
import zmq
from transformers import PreTrainedTokenizerBase

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.managers.io_struct import (
    BatchTokenIDOutput,
    BatchTokenizedGenerateReqInput,
    ShutdownReq,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.schedule_batch import (
    FINISH_LENGTH,
    Req,
)
from sglang.srt.managers.scheduler import configure_scheduler_process
from sglang.srt.plugins import load_plugins
from sglang.srt.utils.network import get_zmq_socket
from traceback import format_exc as get_exception_traceback
from sglang.srt.managers.io_struct import sock_recv
from ..modeling.inkling_ipc import create_output_streamer, send_generation_output

from ..integrations.flashinfer import install_linear_backend
from ..integrations.sglang import (
    install_sglang_config_compatibility,
    register_recurrent_models,
    use_recurrent_tokenizer_special_tokens,
)
from ..loopspec.executor import generate_loopspec
from .metrics import log_decode_metrics

logger = logging.getLogger(__name__)

def _unsupported_options(request: TokenizedGenerateReqInput) -> list[str]:
    """List unsupported request features; an empty list means none were found.

    SGLang has already tokenized the request and normalized sampling options.
    This check does not mutate it or validate prompt length/token budget.
    """
    params = request.sampling_params
    unsupported: list[str] = []

    if request.mm_inputs:
        unsupported.append("multimodal input")
    if any(
        (
            request.need_wait_for_mm_inputs,
            request.num_items_assigned,
            getattr(request, "mm_data_mooncake", None),
            request.encoder_urls,
        )
    ):
        unsupported.append("multimodal IPC state")

    if request.input_embeds is not None:
        unsupported.append("input_embeds")
    if request.token_type_ids is not None:
        unsupported.append("token_type_ids")
    if request.session_params is not None:
        unsupported.append("sessions")
    if request.lora_id is not None:
        unsupported.append("LoRA")
    if any(
        value is not None
        for value in (
            request.bootstrap_host,
            request.bootstrap_port,
            request.bootstrap_room,
            request.bootstrap_pair_key,
            request.decode_tp_size,
            request.routed_dp_rank,
            request.disagg_prefill_dp_rank,
        )
    ):
        unsupported.append("distributed request routing")

    if request.return_logprob:
        unsupported.append("return_logprob")
    if request.return_hidden_states:
        unsupported.append("return_hidden_states")
    if request.return_routed_experts:
        unsupported.append("return_routed_experts")
    if request.return_indexer_topk:
        unsupported.append("return_indexer_topk")
    if request.return_entropy:
        unsupported.append("return_entropy")
    if request.return_bytes:
        unsupported.append("return_bytes")

    if request.custom_logit_processor is not None:
        unsupported.append("custom_logit_processor")
    if request.positional_embed_overrides is not None:
        unsupported.append("positional_embed_overrides")
    if request.require_reasoning:
        unsupported.append("hybrid reasoning")
    if request.multi_item_delimiter_indices is not None:
        unsupported.append("multi-item scoring")

    if any(
        (
            params.json_schema,
            params.regex,
            params.ebnf,
            params.structural_tag,
        )
    ):
        unsupported.append("constrained decoding")
    if params.logit_bias:
        unsupported.append("logit_bias")
    if params.custom_params:
        unsupported.append("custom sampling parameters")
    if params.min_p != 0:
        unsupported.append("min_p")
    if params.min_new_tokens != 0:
        unsupported.append("min_new_tokens")
    if params.max_new_tokens is None:
        unsupported.append("unbounded max_new_tokens")
    if request.stream and params.stream_interval not in (None, 1):
        unsupported.append("stream_interval other than 1")
    if any(
        (
            params.frequency_penalty != 0,
            params.presence_penalty != 0,
            params.repetition_penalty != 1,
        )
    ):
        unsupported.append("sampling penalties")

    return unsupported

def _make_req(
    request: TokenizedGenerateReqInput,
    runner: Any,
    tokenizer: PreTrainedTokenizerBase,
) -> Req:
    """Adapt a tokenizer IPC request into SGLang's mutable generation Req.

    runner supplies the model's EOS IDs and vocabulary size. Req tracks
    committed output tokens, stop conditions, and incremental detokenization;
    it is not the LoopSpec RecurrentRequest that owns recurrent execution state.
    Preserve routing fields so normal and error responses reach the requester.
    """

    input_ids = request.input_ids
    if input_ids is None:
        input_ids = array("q")
    req = Req(
        request.rid,
        request.input_text,
        input_ids,
        request.sampling_params,
        return_logprob=request.return_logprob,
        top_logprobs_num=request.top_logprobs_num,
        token_ids_logprob=request.token_ids_logprob,
        stream=request.stream,
        input_embeds=request.input_embeds,
        positional_embed_overrides=request.positional_embed_overrides,
        token_type_ids=request.token_type_ids,
        lora_id=request.lora_id,
        custom_logit_processor=request.custom_logit_processor,
        require_reasoning=request.require_reasoning,
        return_hidden_states=request.return_hidden_states,
        return_routed_experts=request.return_routed_experts,
        routed_experts_start_len=request.routed_experts_start_len,
        return_indexer_topk=request.return_indexer_topk,
        eos_token_ids=runner.model_config.hf_eos_token_id,
        bootstrap_host=request.bootstrap_host,
        bootstrap_port=request.bootstrap_port,
        bootstrap_room=request.bootstrap_room,
        routed_dp_rank=request.routed_dp_rank,
        disagg_prefill_dp_rank=request.disagg_prefill_dp_rank,
        vocab_size=runner.model_config.vocab_size,
        priority=request.priority,
        extra_key=request.extra_key,
        routing_key=request.routing_key,
        http_worker_ipc=request.http_worker_ipc,
        time_stats=request.time_stats,
        multi_item_delimiter_indices=request.multi_item_delimiter_indices,
    )

    req.tokenizer = tokenizer
    return req

def _send_output(
    socket: zmq.Socket,
    req: Req,
) -> None:
    send_generation_output(socket, req)

def _run_request(
    request: TokenizedGenerateReqInput,
    runner: Any,
    tokenizer: PreTrainedTokenizerBase,
    send_to_detokenizer: zmq.Socket,
) -> None:
    """Handle one request to completion, including validation and output.

    runner is the model runner returned by make_loopspec_runner(). Invalid
    options/empty prompts produce an abort response without running the model.
    The stop callback below connects LoopSpec's committed tokens to SGLang's Req.
    """
    request.unwrap_pickle_fields()
    req = _make_req(request, runner, tokenizer)
    unsupported = _unsupported_options(request)
    if unsupported:
        req.set_finish_with_abort(f"LoopSpec does not support: {', '.join(unsupported)}")
        _send_output(send_to_detokenizer, req)
        return
    if not req.origin_input_ids:
        req.set_finish_with_abort("LoopSpec requires a nonempty prompt")
        _send_output(send_to_detokenizer, req)
        return
    if req.sampling_params.max_new_tokens == 0:

        req.finished_reason = FINISH_LENGTH(length=0)
        _send_output(send_to_detokenizer, req)
        return

    params = req.sampling_params
    sampling = None
    generator: torch.Generator | None = None

    if params.top_k != 1:
        sampling = {
            "temperature": params.temperature,
            "top_k": params.top_k,
            "top_p": params.top_p,
        }
        if params.sampling_seed is not None:

            generator = torch.Generator(device=runner.device).manual_seed(params.sampling_seed)

    def should_stop(output_ids: Sequence[int]) -> bool:
        """Consume cumulative committed output and report whether Req finished."""

        new_accepted_len = len(output_ids) - len(req.output_ids)
        req.output_ids.extend(output_ids[len(req.output_ids) :])
        req.update_finish_state(new_accepted_len)

        if (
            req.stream
            and not req.finished()
            and not req.check_match_stop_str_prefix()
        ):
            _send_output(send_to_detokenizer, req)
        return req.finished()

    output_ids, stats = generate_loopspec(
        runner,
        req.origin_input_ids,
        params.max_new_tokens,
        sampling=sampling,
        generator=generator,
        should_stop=should_stop,
    )

    if list(req.output_ids) != list(output_ids):
        raise RuntimeError("LoopSpec request state diverged from pipeline output")
    _send_output(send_to_detokenizer, req)

    decode_finished_at = perf_counter()

    if req.rid.startswith(HEALTH_CHECK_RID_PREFIX):
        return

    output_token_count = len(req.output_ids)
    decode_started_at = stats.pop("decode_started_at", None)

    if decode_started_at is None or output_token_count <= 1:
        log_decode_metrics(logger, 0, 0.0, stats)
    else:

        log_decode_metrics(logger, output_token_count - 1, decode_finished_at - decode_started_at, stats)

def _run_scheduler_loop(
    recv_from_tokenizer: zmq.Socket,
    runner: Any,
    tokenizer: PreTrainedTokenizerBase,
    send_to_detokenizer: zmq.Socket,
) -> None:
    """Block on tokenizer IPC and run requests sequentially until ShutdownReq.

    recv_from_tokenizer is a PULL socket; send_to_detokenizer is a PUSH socket.
    Batched input is unpacked into individual requests, not a GPU request batch.
    Other control messages are warned about and ignored. Incoming messages
    (including shutdown) are read only after the active request finishes.
    """

    send_to_detokenizer = create_output_streamer(send_to_detokenizer, runner)
    while True:
        received = sock_recv(recv_from_tokenizer)
        if isinstance(received, ShutdownReq):
            return
        if isinstance(received, TokenizedGenerateReqInput):
            _run_request(received, runner, tokenizer, send_to_detokenizer)
        elif isinstance(received, BatchTokenizedGenerateReqInput):
            for request in received:
                _run_request(request, runner, tokenizer, send_to_detokenizer)
        else:
            logger.warning(
                "LoopSpec scheduler ignored unsupported control request %s",
                type(received).__name__,
            )

def run_loopspec_scheduler_process(
    server_args: Any,
    port_args: Any,
    gpu_id: int,
    tp_rank: int,
    pp_rank: int,
    dp_rank: int | None,
    pipe_writer: Connection,
    display_tp_rank=None, display_dp_rank=None, display_moe_ep_rank=None,
) -> None:
    """Load LoopSpec, report readiness, and serve requests in a child process.

    server_args/port_args are SGLang ServerArgs/PortArgs. gpu_id selects the
    local GPU; the rank arguments identify tensor, attention-context, MoE
    data/expert, pipeline, and data-parallel workers. LoopSpec requires one worker
    in each dimension, with rank zero (dp_rank may initially be None).
    pipe_writer is the multiprocessing connection used to notify the parent
    that initialization finished and report the model's request-size limits.
    Argument order matches SGLang's scheduler-process launch contract.
    """

    if any(
        size != 1
        for size in (
            server_args.tp_size,
            server_args.pp_size,
            server_args.dp_size,
            server_args.ep_size,
            server_args.attn_cp_size,
            server_args.moe_dp_size,
        )
    ):
        raise ValueError("LoopSpec currently requires every parallel size to be 1")
    if (
        tp_rank != 0
        or pp_rank != 0
        or dp_rank not in (None, 0)
    ):
        raise ValueError("LoopSpec must run on rank zero")

    load_plugins()
    from sglang.srt.managers.scheduler import resolve_spawn_dp_rank
    from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
    dp_rank = resolve_spawn_dp_rank(dp_rank)
    publish(server_args, role="scheduler", ranks=SpawnRanks(
        world_rank=spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=pp_rank),
        dp_rank=dp_rank, gpu_id=gpu_id))
    configure_scheduler_process(server_args, gpu_id, display_tp_rank=display_tp_rank,
        display_dp_rank=display_dp_rank, display_moe_ep_rank=display_moe_ep_rank)
    parent_process = psutil.Process().parent()

    try:

        install_linear_backend(device=gpu_id)
        install_sglang_config_compatibility("RecurrentServingModel")
        register_recurrent_models()

        from .loopspec_runner import make_loopspec_runner

        runner, tokenizer = make_loopspec_runner(server_args, port_args, gpu_id, tp_rank)
        use_recurrent_tokenizer_special_tokens(runner.model_config, tokenizer)

        context = zmq.Context(2)
        recv_from_tokenizer = get_zmq_socket(context, zmq.PULL, port_args.scheduler_input_ipc_name, False)
        send_to_detokenizer = get_zmq_socket(context, zmq.PUSH, port_args.detokenizer_ipc_name, False)
        pipe_writer.send(
            {
                "status": "ready",
                "max_total_num_tokens": runner.max_total_num_tokens,

                "max_req_input_len": min(
                    runner.model_config.context_len - 1,
                    runner.max_total_num_tokens - 1,
                ),
            }
        )

        _run_scheduler_loop(
            recv_from_tokenizer,
            runner,
            tokenizer,
            send_to_detokenizer,
        )
    except Exception:

        traceback = get_exception_traceback()
        logger.error("LoopSpec scheduler hit an exception: %s", traceback)
        if parent_process is not None:
            parent_process.send_signal(signal.SIGQUIT)
