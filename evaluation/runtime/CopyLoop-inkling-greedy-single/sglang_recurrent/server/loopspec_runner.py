"""Load the model/tokenizer and prepare role-specific LoopSpec CUDA graphs.

Called inside the scheduler subprocess after model registration and backend
setup. This module builds execution resources; loopspec_scheduler owns the IPC
loop, request handling, and tokenizer special-token alignment afterward.
"""

import copy
import os
import json
from functools import partial
from types import MethodType
from typing import Any

from transformers import PreTrainedConfig, PreTrainedTokenizerBase

from sglang.benchmark import one_batch
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner import (
    decode_cuda_graph_runner as decode_graph_module,
)
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.utils import set_random_seed
from sglang.srt.hf_transformers import get_config

from ..modeling.contracts import recurrence_count
from ..loopspec.cuda_graph import RecurrentCudaGraphRunner
from ..loopspec.pipeline import PipelineSchedule
from ..loopspec.sampling.sampler import CategoricalSampler

def _graph_configuration(
    stages: int,
    step_size: int,
    second_step: int | None,
) -> tuple[PipelineSchedule, dict[str, list[int]], list[int], int]:
    """Return (schedule, role graph sizes, union graph sizes, request capacity).

    stages is the fixed recurrence count S, not the physical layer count.
    step_size is K; second_step is the optional q2 multiplier X (depth K*X).
    PipelineSchedule validates these values and bounds live pipeline rows.
    Graph sizes count internal rows, not independent user requests.
    """
    schedule = PipelineSchedule(stages, step_size, second_step, int(os.environ.get('LOOPSPEC_CHAIN_K', '0')))

    role_batch_sizes = schedule.role_batch_sizes()
    if os.environ.get("LOOPSPEC_BUCKET_GRAPHS") == "1":
        buckets = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80]
        role_batch_sizes = {role: buckets[:] for role in ('pre', 'recurrent', 'post')}
    elif schedule.chain_k and os.environ.get("LOOPSPEC_CHAIN_FLATTEN") == "1":
        role_batch_sizes = {role: list(range(1, schedule.max_rows + 1))
                            for role in ('pre', 'recurrent', 'post')}

    graph_batch_sizes = {size for sizes in role_batch_sizes.values() for size in sizes}
    graph_batch_sizes = sorted(graph_batch_sizes)

    max_requests = schedule.request_pool_capacity() + (80 if os.environ.get('LOOPSPEC_BUCKET_GRAPHS') == '1' else 0)
    return schedule, role_batch_sizes, graph_batch_sizes, max_requests

def _install_eager_recurrent_state_bridge(runner: ModelRunner) -> None:
    """Patch this runner's eager load_batch in place; return nothing.

    SGLang extracts a ForwardBatch from its registered eager buffers. The
    project-added recurrent_role and Raven injected state must survive that
    extraction too, particularly during the eager full-prompt prefill.
    """
    eager_runner = runner.eager_runner
    original_load_batch = eager_runner.load_batch

    def load_batch(
        self: EagerRunner,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: PPProxyTensors | None = None,
        **kwargs: Any,
    ) -> ForwardBatch:
        """Load standard buffers, then restore the two project-owned fields.

        pp_proxy_tensors carries upstream pipeline-parallel intermediates;
        LoopSpec does not use PP, but preserves the upstream method signature.
        Additional keyword arguments are forwarded unchanged.
        """
        loaded = original_load_batch(forward_batch, pp_proxy_tensors=pp_proxy_tensors, **kwargs)

        for name in ("recurrent_role", "hidden_states", "injected", "inkling_pass_indices", "inkling_later_mask", "inkling_timeline_cache"):
            if hasattr(forward_batch, name):
                setattr(loaded, name, getattr(forward_batch, name))
        return loaded

    eager_runner.load_batch = MethodType(load_batch, eager_runner)

def _load_loopspec_config(server_args: Any) -> PreTrainedConfig:
    """Read the normalized HF config without loading weights or a tokenizer.

    server_args is SGLang ServerArgs with the project's recurrent options.
    The scheduler must register the recurrent config/parser in this process
    before calling this loader; this function does not install compatibility.
    Require the LoopSpec parser so recurrence/graph sizing uses the same config
    interpretation as the later model load; a different parser raises ValueError.
    """

    configured_parser = server_args.model_config_parser
    if configured_parser != "looped_transformer_loopspec":
        raise ValueError(
            "LoopSpec requires its recurrent SGLang config parser, got "
            f"{configured_parser!r}"
        )
    return get_config(
        server_args.model_path,
        trust_remote_code=server_args.trust_remote_code,
        revision=server_args.revision,
        model_override_args=json.loads(server_args.json_model_override_args),
        model_config_parser=configured_parser,
    )

def make_loopspec_runner(
    server_args: Any,
    port_args: Any,
    gpu_id: int,
    tp_rank: int,
) -> tuple[ModelRunner, PreTrainedTokenizerBase]:
    """Return (initialized PyTorch model runner, loaded tokenizer).

    server_args/port_args are SGLang ServerArgs/PortArgs. gpu_id selects the
    local device; tp_rank is the tensor-parallel rank (zero in supported LoopSpec).
    The runner owns model weights, KV/request pools, role CUDA graphs, and
    sampling buffers. The caller applies family-specific tokenizer fixes.
    """
    config = _load_loopspec_config(server_args)
    stages = recurrence_count(config)
    schedule, role_sizes, graph_sizes, max_requests = _graph_configuration(
        stages,
        *json.loads(os.environ["INKLING_AUTHOR_PROPOSALS"]),
    )

    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.runtime_context import get_context
    runner_args = server_args
    os.environ["INKLING_AUTHOR_ROLE_SIZES"] = json.dumps(role_sizes)
    bank_capacity = max(schedule.max_rows, 80 if os.environ.get("LOOPSPEC_BUCKET_GRAPHS") == "1" else 0)
    os.environ["INKLING_AUTHOR_STATE_CAPACITY"] = str(bank_capacity)
    graph_config = copy.deepcopy(resolving_view(server_args).cuda_graph_config)
    graph_config.prefill.backend = Backend.DISABLED
    graph_config.decode.backend = Backend.FULL
    graph_config.decode.bs = graph_sizes
    graph_config.decode.max_bs = bank_capacity
    get_context().override("author recurrent runner internal lane capacity",
                           cuda_graph_config=graph_config, max_running_requests=max_requests)

    original_graph_runner = decode_graph_module.DecodeCudaGraphRunner
    original_tokenizer_loader = one_batch.get_tokenizer

    patched_tokenizer_loader = partial(
        original_tokenizer_loader,
        tokenizer_revision=runner_args.revision,
        tokenizer_backend=runner_args.tokenizer_backend,
    )
    decode_graph_module.DecodeCudaGraphRunner = RecurrentCudaGraphRunner
    one_batch.get_tokenizer = patched_tokenizer_loader

    try:

        loaded_runner, tokenizer = one_batch.load_model(runner_args, port_args, gpu_id, tp_rank)
        runner = loaded_runner.torch_runner
        _install_eager_recurrent_state_bridge(runner)

        set_random_seed(runner_args.random_seed)
        runner.recurrent_stages = stages
        runner.pipeline_schedule = schedule

        sampler = CategoricalSampler(
            schedule.max_rows,
            runner.model_config.vocab_size,
            runner.device,
        )

        sampler.warmup()
        sampler.warmup_filtered(runner.model_config.dtype)
        sampler.capture_rejection_graph()
        runner.loopspec_categorical_sampler = sampler

        return runner, tokenizer
    finally:

        decode_graph_module.DecodeCudaGraphRunner = original_graph_runner
        one_batch.get_tokenizer = original_tokenizer_loader
