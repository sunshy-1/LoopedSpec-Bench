"""Graph-compatible row maps for a tree whose rows have different recurrent depths."""
import triton
import triton.language as tl

@triton.jit
def _map_paths(mapping, destinations, sources, copy_lens, positions, slots, parents,
               stride: tl.constexpr, width: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    length = tl.load(copy_lens + row)
    target = tl.load(destinations + row)
    source = tl.load(sources + row)
    pos = tl.load(positions + row)
    cols = block * width + tl.arange(0, width)
    mask = cols < length
    prefix = tl.load(mapping + source * stride + cols, mask, other=0)
    tl.store(mapping + target * stride + cols, prefix, mask)

    if (block == 0) & (length >= 0):
        current = row
        parent = tl.load(parents + current).to(tl.int32)
        tl.store(mapping + target * stride + pos, tl.load(slots + current))
        while (parent >= 0) & (parent < current):
            current = parent
            pos = pos - 1
            tl.store(mapping + target * stride + pos, tl.load(slots + current), pos >= 0)
            parent = tl.load(parents + current).to(tl.int32)

def update_chain_mapping(mapping, destinations, sources, copy_lens, positions, slots, starts):
    _map_paths[(destinations.shape[0], triton.cdiv(mapping.shape[1], 256))](
        mapping, destinations, sources, copy_lens, positions, slots, starts, mapping.stride(0), 256)

@triton.jit
def _ink_paths(parents, roots, lags):
    row = tl.program_id(0)
    current = row
    offset = 0
    for lag in tl.static_range(16):
        tl.store(lags + row * 16 + lag, current - offset)
        parent = tl.load(parents + current).to(tl.int32)
        valid = (parent >= 0) & (parent < current)
        current = tl.where(valid, parent, current)
        offset = tl.where(valid, offset, offset + 1)
    tl.store(roots + row, current)

_ink_paths_by_shape = {}
_active = None

def setup_paths(parents):
    import torch
    global _active
    key = (parents.device, parents.numel())
    if key not in _ink_paths_by_shape:
        roots = torch.empty_like(parents)
        lags = torch.empty((parents.numel(), 16), dtype=torch.int32, device=parents.device)
        _ink_paths_by_shape[key] = roots, lags
    roots, _active = _ink_paths_by_shape[key]
    _ink_paths[(parents.numel(),)](parents, roots, _active)
    return roots

def lag_table():
    if _active is None:
        raise RuntimeError("No Inkling ancestor table for this graph")
    return _active
