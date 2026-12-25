"""Tree verification state for the private Inkling SGLang benchmark image."""

import logging

import torch

from dd_batch import propose as batch_propose, commit

MAX_B = 4
BLOCK = 16
CONTEXT = int(__import__("os").environ["TREE_CONTEXT"])
LOGGER = logging.getLogger(__name__)
_buffers = None
_logged = False

def ancestry(parents):
    """Return the root-first path and the convolution lag indices of each node."""
    if len(parents) != BLOCK or parents[0] != -1:
        raise ValueError("Expected a rooted 16-row verify tree")
    paths, lag_rows = [], []
    for row, parent in enumerate(parents):
        if row and not 0 <= parent < row:
            raise ValueError("The author tree is not topologically ordered")
        path = [row] if row == 0 else paths[parent] + [row]
        lags = list(reversed(path))
        lags.extend(-i for i in range(1, BLOCK - len(path) + 1))
        paths.append(path)
        lag_rows.append(lags)
    return [path + [0] * (BLOCK - len(path)) for path in paths], lag_rows

class VerifyBuffers:
    def __init__(self, device):
        self.columns = torch.arange(CONTEXT, dtype=torch.long, device=device)
        self.pages = torch.zeros((MAX_B * BLOCK, CONTEXT), dtype=torch.int32, device=device)
        self.lengths = torch.ones(MAX_B * BLOCK, dtype=torch.int32, device=device)
        _, lags = ancestry([-1, *range(BLOCK - 1)])
        self.lags = torch.tensor(lags * MAX_B, dtype=torch.int32, device=device)

def buffers(device):
    global _buffers
    if _buffers is None:
        _buffers = VerifyBuffers(device)
    if _buffers.pages.device != device:
        raise ValueError("Inkling DDTree uses one GPU per server")
    return _buffers

def propose(worker, draft_hidden, lm_head, root_token, prefix, batch, verify_slots):
    runner = worker.target_worker.model_runner
    if draft_hidden.shape[0] != BLOCK * len(batch.req_pool_indices) or not 1<=len(batch.req_pool_indices)<=MAX_B:
        raise ValueError("Inkling DDTree requires valid batch and a 16-token verify block")
    if runner.token_to_kv_pool.page_size != 1:
        raise ValueError("Inkling DDTree expects the native page-size-1 KV pool")
    if batch.has_grammar or (batch.sampling_info is not None and not batch.sampling_info.is_all_greedy):
        raise ValueError("Inkling DDTree pilot supports unconstrained greedy decoding")

    vocab = runner.model_config.hf_config.text_config.vocab_size
    table = runner.req_to_token_pool.req_to_token

    return batch_propose(worker,draft_hidden,lm_head,vocab,"inkling",root_token,prefix,CONTEXT,
                         ink=buffers(draft_hidden.device),ptable=table,slots=verify_slots,req=batch.req_pool_indices)

def accept_tree(worker, batch, prediction, candidates, children, slots, hidden=None):
    global _logged
    runner = worker.target_worker.model_runner
    if not worker._need_mamba_verify_commit or batch.mamba_track_indices is not None:
        raise RuntimeError("Inkling DDTree requires short-conv commit and radix cache disabled")
    path, commit_lens, out_tokens, bonus = commit(
        prediction, candidates, children, slots, runner.token_to_kv_pool, hidden,
    )
    runner.attn_backend.update_mamba_state_after_mtp_verify(
        last_correct_step_indices=path.last,
        mamba_track_indices=None,
        mamba_steps_to_track=None,
        req_pool_indices=batch.req_pool_indices,
    )
    if not _logged:
        LOGGER.info("Inkling DDTree verified author tree and committed the selected short-conv state")
        _logged = True
    return path, commit_lens, out_tokens, bonus
