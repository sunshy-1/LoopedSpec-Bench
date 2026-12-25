"""Add author DDTree candidates to SGLang's native DFlash verification worker."""

import inspect
import logging
import textwrap
import time

import torch

from ddtree_device import engine, commit

logger = logging.getLogger(__name__)

def propose(worker, draft_hidden, lm_head, seed, prefix):
    """Replace the linear DFlash candidates with a 15-node author DDTree."""
    assert draft_hidden.shape[0:2] == (1, 16) and prefix.numel() == 1
    return engine(worker, draft_hidden, worker.server_args.context_length).from_head(
        draft_hidden[0,1:], lm_head, lm_head.shard_indices.org_vocab_end_index, "ouro", seed, prefix)

def install():
    """Patch only the three tree-specific operations in the installed worker."""
    from sglang.srt.speculative import dflash_utils, dflash_worker_v2

    worker = dflash_worker_v2.DFlashWorkerV2
    origin = worker.forward_batch_generation
    text = textwrap.dedent(inspect.getsource(origin))
    if text.count("    draft_next = self._greedy_sample_from_vocab_parallel_head(") != 1:
        raise RuntimeError("Unexpected DFlash draft projection in installed SGLang")
    start = text.index("    draft_next = self._greedy_sample_from_vocab_parallel_head(")
    stop = text.index("    model_worker_batch.out_cache_loc = verify_out_cache_loc", start)
    text = text[:start] + """    if bs != 1 or self.tp_rank != 0 or self.server_args.tp_size != 1:
        raise ValueError("Ouro DDTree currently requires B1 and TP1")
    _sinfo_1215 = model_worker_batch.sampling_info
    draft_tokens, tree_positions, custom_mask, tree_children = _ouro_ddtree_propose(
        self, draft_hidden, lm_head, block_ids[:, 0], prefix_lens)
    verify_input = DFlashVerifyInput(
        draft_token=draft_tokens.reshape(-1), positions=tree_positions,
        draft_token_num=int(self.block_size), custom_mask=custom_mask, topk=2,
        capture_hidden_mode=CaptureHiddenMode.FULL)

""" + text[stop:]
    start = text.index("    candidates = draft_tokens")
    stop = text.index("    if need_mamba_verify_commit:", start)
    text = text[:start] + """    if not can_run_cuda_graph:
        raise RuntimeError("Ouro DDTree target verification missed the captured CUDA graph")
    if _sinfo_1215 is None or _sinfo_1215.is_all_greedy:
        target_predict = torch.argmax(logits_output.next_token_logits, dim=-1).view(1, int(self.block_size))
    else:
        target_predict = _sample_parent_1215(logits_output.next_token_logits, _sinfo_1215).view(1,int(self.block_size))
        if not getattr(self,"_sampled_tree_1215",False):
            print("TARGET_NUCLEUS_1215",flush=True)
            self._sampled_tree_1215=True
    tree_path, commit_lens, out_tokens, bonus = _ouro_ddtree_commit(
        target_predict, draft_tokens, tree_children, verify_out_cache_loc_2d,
        self.model_runner.token_to_kv_pool, logits_output.hidden_states)
    if not getattr(self, "_ouro_ddtree_logged", False):
        _ouro_ddtree_logger.info("Ouro DDTree verified with native SGLang CUDA graph and tree mask")
        self._ouro_ddtree_logged = True
    new_seq_lens = None

""" + text[stop:]
    anchor = "    hidden = hidden.view(bs, int(self.block_size), -1)\n"
    if text.count(anchor) != 1:
        raise RuntimeError("Unexpected DFlash feature materialization in installed SGLang")
    text = text.replace(anchor, anchor + """    # Hidden path was committed with the KV cache.
""")
    original_policy = dflash_utils.resolve_dflash_verify_mask_policy

    def tree_mask_policy(backend):
        name, _ = original_policy(backend)
        if name != "TritonAttnBackend":
            raise ValueError(f"Ouro DDTree needs the SGLang Triton backend, got {name}")
        return name, True

    namespace = dict(vars(dflash_worker_v2), _sample_parent_1215=sample_parent_1215, _ouro_ddtree_propose=propose,
                     _ouro_ddtree_commit=commit, _ouro_ddtree_logger=logger)
    exec(compile(text, "ouro_ddtree_installed_sglang_worker.py", "exec"), namespace)
    worker.forward_batch_generation = namespace["forward_batch_generation"]
    dflash_utils.resolve_dflash_verify_mask_policy = tree_mask_policy

def sample_parent_1215(logits, info):
    import torch
    p=logits.float().softmax(dim=-1)
    v,i=p.sort(descending=True,dim=-1)
    v.masked_fill_(v.cumsum(-1)-v >= 0.7,0)
    noise=torch.empty_like(v).exponential_()
    return i.gather(-1,(v/noise.clamp_min_(torch.finfo(v.dtype).tiny)).argmax(-1,keepdim=True)).flatten()
