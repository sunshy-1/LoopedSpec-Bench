"""Short-convolution ownership for an Inkling-2 author-LoopSpec timeline.

The author's timeline manager allocates separate SGLang KV slots for each
role/depth, including prefill. It shares only the immutable prefix KV on fork.
Inkling also overwrites a short-convolution window on every decode. Restore
that window when a branch is created, while the parent's prefix is current.
All cache operations run on the same stream as the staged model forward.
"""

from dataclasses import dataclass

import torch

def _inkling_config(runner):
    config = runner.model_config.hf_config
    if "Inkling2LoopForConditionalGeneration" in (config.architectures or ()):
        return config.text_config
    return None

@dataclass
class _ForkLease:
    rows: frozenset
    index: torch.Tensor
    slots: torch.Tensor

def reserve_inkling_forks(runner, rows):
    """Reserve one working conv slot per author-leased request row."""
    if _inkling_config(runner) is None:
        return
    if getattr(runner, "_inkling_fork_lease", None) is not None:
        raise RuntimeError("Inkling fork rows are already bound")
    if len(set(rows)) != len(rows) or not rows or min(rows) <= 0:
        raise ValueError("Fork rows must be distinct nonzero SGLang request rows")
    pool = runner.req_to_token_pool
    if not getattr(pool, "holds_state_slots", False):
        raise RuntimeError("Inkling requires SGLang's hybrid request/state pool")
    mapping = pool.req_index_to_mamba_index_mapping
    index = torch.tensor(rows, dtype=torch.long, device=mapping.device)
    if index.max().item() >= len(mapping):
        raise IndexError("Fork row is outside SGLang's request mapping")

    if mapping.index_select(0, index).any().item():
        raise RuntimeError("SGLang fork rows already have working state slots")
    if not callable(getattr(pool.mamba_pool, "copy_from", None)):
        raise RuntimeError("SGLang's state pool does not support branch cloning")
    slots = pool.mamba_allocator.alloc(len(rows))
    if slots is None:
        raise RuntimeError("Insufficient SGLang convolution slots for fork rows")
    try:
        mapping.index_copy_(0, index, slots.to(mapping.dtype))
    except BaseException:
        pool.mamba_allocator.free(slots)
        raise
    runner._inkling_fork_lease = _ForkLease(frozenset(rows), index, slots)

def release_inkling_forks(runner):
    """Called after the author has retired the last timeline and before row reuse."""
    lease = getattr(runner, "_inkling_fork_lease", None)
    if lease is None:
        return
    pool = runner.req_to_token_pool
    pool.req_index_to_mamba_index_mapping.index_fill_(0, lease.index, 0)
    pool.mamba_allocator.free(lease.slots)
    runner._inkling_fork_lease = None

def fork_inkling_timeline(runner, parent, child):
    """Clone four native conv streams at every visit before the parent advances."""
    if _inkling_config(runner) is None:
        return
    lease = getattr(runner, "_inkling_fork_lease", None)
    src, dst = parent.req_pool_idx, child.req_pool_idx
    if lease is None or dst not in lease.rows or src == dst:
        raise RuntimeError("A branch must own a distinct, reserved state destination")
    if parent.seq_len != child.seq_len or child.pending_parent_req_pool_idx != src:
        raise RuntimeError("Branch prefix changed before the conv snapshot")
    pool = runner.req_to_token_pool
    mapping = pool.req_index_to_mamba_index_mapping
    if not 0 < src < len(mapping):
        raise ValueError("Invalid parent request row")

    physical = runner.runner_ids.state_ids(pool.state_sub_pool)
    src_slot = physical.ids(mapping[src : src + 1]).long()
    dst_slot = physical.ids(mapping[dst : dst + 1]).long()
    pool.mamba_pool.copy_from(src_slot, dst_slot)

def bind_inkling_batch(runner, batch, pass_indices, role, *, static_later_mask=None):
    """Bind an author batch; graph replay supplies the captured [token, 1] mask."""
    config = _inkling_config(runner)
    if config is None:
        return
    if role not in {"pre", "post", "recurrent"}:
        raise ValueError(f"Unknown author role {role}")
    passes = tuple(pass_indices)
    if len(passes) != batch.batch_size or any(
        type(depth) is not int or depth < 0 or depth >= config.loop_config["num_passes"]
        for depth in passes
    ):
        raise ValueError("Every timeline must specify its own valid zero-based pass")
    if batch.forward_mode.is_decode():
        if any(t.numel() != len(passes) for t in (batch.input_ids, batch.out_cache_loc)):
            raise ValueError("Each decode lane needs one input and one KV write location")
    elif batch.forward_mode.is_target_verify():

        width = batch.spec_info.draft_token_num
        if width < 1 or batch.input_ids.numel() != len(passes) * width:
            raise ValueError("TARGET_VERIFY requires contiguous equal-width chains")
        passes = tuple(p for p in passes for _ in range(width))
    elif batch.forward_mode.is_extend():
        lengths = batch.extend_seq_lens_cpu
        if lengths is None or len(lengths) != len(passes) or min(lengths) < 0:
            raise ValueError("Inkling prefill requires per-request CPU extend lengths")
        passes = tuple(p for p, n in zip(passes, lengths) for _ in range(n))
        if len(passes) != batch.input_ids.numel():
            raise ValueError("Prefill depths do not cover the native input tensor")

        if not runner.req_to_token_pool.get_mamba_indices(batch.req_pool_indices).all().item():
            raise RuntimeError("Native prefill timeline has no working conv slot")
    else:
        raise ValueError("Author timeline must be SGLang extend or decode")
    batch.inkling_pass_indices = passes
    mask = torch.tensor(
        [p > 0 for p in passes], device=batch.input_ids.device, dtype=torch.bool
    ).view(-1, 1)
    if static_later_mask is not None:
        if (static_later_mask.shape != mask.shape or static_later_mask.dtype != mask.dtype
                or static_later_mask.device != mask.device):
            raise ValueError("Static depth mask must be bool [token, 1] on the batch device")
        static_later_mask.copy_(mask)
        mask = static_later_mask
    batch.inkling_later_mask = mask
    batch.inkling_timeline_cache = True

def publish_chain_windows(runner, batch, role, chain_rows, chain_steps, destinations):
    """Persist native TARGET_VERIFY windows at selected chain steps in leased rows.

    chain_rows indexes requests in this verify forward, chain_steps indexes
    positions within them. Only layers executed by this author role may write:
    other scratch layers may be stale. Destinations must be unique.
    """
    config = _inkling_config(runner)
    if config is None or not batch.forward_mode.is_target_verify():
        raise ValueError("Window publication requires an Inkling TARGET_VERIFY batch")
    core = config.loop_core_layers
    visits = {
        "pre": range(core.start),
        "recurrent": core,
        "post": range(core.stop, config.num_hidden_layers),
    }[role]
    if not (len(chain_rows) == len(chain_steps) == len(destinations)):
        raise ValueError("Each destination needs one source chain and step")
    if not destinations:
        return
    lease = getattr(runner, "_inkling_fork_lease", None)
    if (lease is None or not set(destinations).issubset(lease.rows)
            or len(set(destinations)) != len(destinations)):
        raise ValueError("Windows require distinct leased destination timelines")
    if min(chain_rows) < 0 or max(chain_rows) >= batch.batch_size:
        raise ValueError("Invalid source chain")
    if min(chain_steps) < 0 or max(chain_steps) >= batch.spec_info.draft_token_num:
        raise ValueError("Invalid source step")
    pool = runner.req_to_token_pool
    device = batch.input_ids.device
    dst_rows = torch.tensor(destinations, device=device, dtype=torch.long)
    dst_slots = runner.runner_ids.state_ids(pool.state_sub_pool).ids(pool.get_mamba_indices(dst_rows))
    src_rows = torch.tensor(chain_rows, device=device, dtype=torch.int32)
    steps = torch.tensor(chain_steps, device=device, dtype=torch.int32)
    cache = pool.mamba_pool.get_speculative_mamba2_params_all_layers()

    indices = [pool.mamba_map[layer] for layer in visits]
    if indices != list(range(indices[0], indices[0] + len(indices))):
        raise RuntimeError("Expected contiguous Inkling state layers within each role")
    region = slice(indices[0], indices[-1] + 1)
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
    )
    for conv, window in zip(cache.conv, cache.intermediate_conv_window, strict=True):
        fused_conv_window_scatter_with_mask(conv[region], window[region], dst_slots, steps, src_rows)
