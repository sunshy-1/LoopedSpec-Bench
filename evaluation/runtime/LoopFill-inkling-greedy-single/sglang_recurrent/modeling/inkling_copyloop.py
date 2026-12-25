"""Pack CopyLoop's unequal-length causal chains into Inkling's native verify kernels.

The author's attention page table already makes all earlier positions of a
chain visible in the same forward. An Inkling causal convolution also needs
the inputs of those positions. Its native verify kernel takes a sequence start
and a prefix state per row, and can save the convolution window at every row.
Each row here reads its chain's prefix and writes to its own timeline's cache.
"""

import torch

class ChainLayout:
    def __init__(self, decode_meta, starts):
        slots = decode_meta["safe_idx"].flatten()
        if starts.ndim != 1 or starts.shape != slots.shape or starts.device != slots.device:
            raise ValueError("CopyLoop needs a chain start for each physical decode lane")
        from ..loopspec.tree_ops import setup_paths
        starts = setup_paths(starts.long())
        rows = torch.arange(len(slots), dtype=torch.int32, device=slots.device)
        live = decode_meta["cache_mask"].reshape(-1)
        root_slots = slots.index_select(0, starts)
        self.metadata = {
            "safe_idx": root_slots,
            "cache_mask": live & live.index_select(0, starts) & (root_slots > 0),
            "cu": starts,
            "si": rows,
        }
        self.rows = rows
        self.destinations = slots.int()
        self.steps = torch.where(live & (slots > 0), 0, -1).int()

    def window(self, cache):

        size = len(self.rows)
        history, width = cache.shape[1:]
        return torch.empty_strided(
            (size, size, history, width), (history * width, 0, width, 1),
            dtype=cache.dtype, device=cache.device,
        )

    def commit(self, cache, windows):
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_conv_window_scatter_with_mask,
        )
        if cache.stride(2) != 1 or cache.stride(1) != cache.shape[2]:
            raise RuntimeError("The Inkling state pool must store contiguous token windows")

        fused_conv_window_scatter_with_mask(
            cache.unsqueeze(0), windows.unsqueeze(0), self.destinations, self.steps, self.rows,
        )

def _allow_verify(kwargs):
    if any(kwargs.get(key) is not None for key in ("track_mask", "window", "verify_windows", "shear")):
        raise RuntimeError("Author CopyLoop graph requires untracked compact decode")

    kwargs["track_indices"] = None

def _wrap_short_convolution(original):
    def apply(x, weight, cache, metadata, **kwargs):
        chain = metadata.get("inkling_copyloop")
        if chain is None:
            return original(x, weight, cache, metadata, **kwargs)
        if not kwargs.get("decode"):
            raise RuntimeError("Only a flattened author decode carries CopyLoop chain metadata")
        _allow_verify(kwargs)
        window = chain.window(cache)
        kwargs.update(decode=False, window=window)
        out = original(x, weight, cache, chain.metadata, **kwargs)
        chain.commit(cache, window)
        return out
    return apply

def _wrap_routed_epilogue(original):
    def apply(down, src2dst, top_k, weight, cache, metadata, attention, partial=None, **kwargs):
        chain = metadata.get("inkling_copyloop")
        if chain is None:
            return original(down, src2dst, top_k, weight, cache, metadata, attention, partial, **kwargs)
        _allow_verify(kwargs)
        window = chain.window(cache)
        kwargs["window"] = window
        out = original(down, src2dst, top_k, weight, cache, chain.metadata,
                       attention, partial, **kwargs)
        chain.commit(cache, window)
        return out
    return apply

def _wrap_attention_prologue(original):
    def apply(q, k, v, r, heads, kv_heads, d_rel, padded_group, k_weight, v_weight,
              k_cache, v_cache, metadata, *args, **kwargs):
        chain = metadata.get("inkling_copyloop")
        if chain is None:
            return original(q, k, v, r, heads, kv_heads, d_rel, padded_group, k_weight, v_weight,
                            k_cache, v_cache, metadata, *args, **kwargs)
        _allow_verify(kwargs)
        k_window, v_window = chain.window(k_cache), chain.window(v_cache)
        kwargs["verify_windows"] = (k_window, v_window)
        result = original(q, k, v, r, heads, kv_heads, d_rel, padded_group, k_weight, v_weight,
                          k_cache, v_cache, chain.metadata, *args, **kwargs)
        chain.commit(k_cache, k_window)
        chain.commit(v_cache, v_window)
        return result
    return apply

def bind_copyloop_chains(backend, starts):
    from sglang.srt.models.inkling_common import inkling2_attn, inkling2_sconv

    if not getattr(inkling2_sconv, "_author_copyloop_installed", False):
        inkling2_sconv.short_convolution = _wrap_short_convolution(inkling2_sconv.short_convolution)
        inkling2_sconv.routed_sconv_epilogue = _wrap_routed_epilogue(inkling2_sconv.routed_sconv_epilogue)
        inkling2_attn.attention_prologue = _wrap_attention_prologue(inkling2_attn.attention_prologue)
        inkling2_sconv._author_copyloop_installed = True
    md = backend.short_conv_backend.sconv_metadata
    md.precomputed = {**md.precomputed, "inkling_copyloop": ChainLayout(md.precomputed, starts)}
