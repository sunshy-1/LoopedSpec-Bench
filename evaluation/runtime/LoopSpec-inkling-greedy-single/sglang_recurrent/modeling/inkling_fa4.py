"""Refresh a native SGLang FA4/Inkling decode graph after the author KV writes.

The author records (allocate KV -> copy branch mappings -> stage forward) in
one graph. The stock SGLang graph runner has already prepared metadata before
the stage is entered. That metadata still refers to the previous request rows.
Both FA4 page tables and per-request convolution slots must see the new rows.
"""

def refresh_author_fa4(runner, backend, batch):
    """Invoke on the graph stream immediately after the author's map update."""
    config = runner.model_config.hf_config
    if "Inkling2LoopForConditionalGeneration" not in (config.architectures or ()):
        backend.init_forward_metadata_out_graph(batch)
        return
    full = backend.full_attn_backend
    if full.fa_impl_ver != 4 or not hasattr(backend, "short_conv_backend"):
        raise RuntimeError("Inkling requires its native FA4 and short-convolution backends")
    if full.page_size != 1 or full.runner_ids.is_translating or full.use_sliding_window_kv_pool:
        raise RuntimeError("Author slot addressing requires page size 1 and a static, single KV pool")
    if full.needs_cpu_seq_lens or full.is_prefill_aware_swa or full.local_attn_builder is not None:
        raise RuntimeError("This capture supports device-only Inkling page table updates")
    if batch.forward_mode.is_target_verify():
        if (batch.spec_info.draft_token_num != full.speculative_num_draft_tokens
                or full.topk > 1 or batch.ragged_verify_layout is not None):
            raise RuntimeError("FA4 chain verification requires its configured dense chain width")
    elif not batch.forward_mode.is_decode() or batch.spec_info is not None:
        raise RuntimeError("Author graph stages use plain decode or native chain verification")

    if batch.iteration_ids is None:
        runner.runner_ids.bind_runner_slots(batch)
    bound = runner.runner_ids.write_ids(batch)
    if bound is None or bound.data_ptr() != batch.out_cache_loc.data_ptr():
        raise RuntimeError("FA4's iteration write ids do not alias the authored KV locations")

    batch.mamba_track_mask = None
    batch.mamba_track_indices = None
    backend.init_forward_metadata_out_graph(batch)
    backend.init_forward_metadata_in_graph(batch)
    starts = getattr(batch, "inkling_chain_starts", None)
    if starts is not None and batch.batch_size > 1:
        from .inkling_copyloop import bind_copyloop_chains
        bind_copyloop_chains(backend, starts)
