"""Batched R1 drafter and per-request author candidate vocabularies.

The target supplies its own embedding table (including embed_norm on Inkling)
and its unpadded LM-head rows. R1 means the hidden vector before the first
readout projection, not an arbitrary layer from the last recurrent pass.
"""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from loopspec import drafter

AUTHOR = 'aa06c80eecdcb09af7d2e8383ad54ec6f0bef012cdf8bda7f4806a9c240acc10'

def checked(ok, message):
    if not ok:
        raise ValueError(message)

def sha(p):
    checked(p.is_file() and p.resolve() == p, 'invalid artifact path')
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def load_final(root,key,revision,embedding,output):
    ck=torch.load(root/'final.pt',weights_only=True,map_location='cpu')
    checked(ck['variant']=='r1' and ck['target_revision']==revision,'Incompatible LoopAhead head')
    checked(embedding.shape==output.shape and embedding.ndim==2 and embedding.device==output.device,'projection')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        dtype=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            model=drafter.BlockDrafter(ck['config'],'r1',embedding,output)
        finally:
            torch.set_default_dtype(dtype)
        model.load_state_dict(ck['model'],strict=True)
    base=read(root/'vocabulary.json')['ids']['8192']
    checked(len(base)==len(set(base))==8192 and min(base)>=0 and max(base)<len(output),'bad vocabulary')
    return model.eval().requires_grad_(False).to(output.device),base

class R1Pool:
    def __init__(self, model, base, stop_ids, batch, capacity, sampled, *, softcap=None):
        checked(model.variant == 'r1' and model.config['max_drafts'] >= 3, 'unsupported head')
        checked(softcap is None or softcap > 0, 'invalid logit softcap')
        self.model = model.eval().requires_grad_(False)
        self.window = model.config['window']
        self.device = model.head_weight.device
        self.capacity = capacity
        self.sampled = sampled
        self.softcap = softcap
        self.features = model.head_weight.new_empty((batch*capacity, model.head_weight.shape[1]))
        self.written = [set() for _ in range(batch)]

        self.vocabs = [drafter.OuroCandidateHead(model, base, capacity, stop_ids)
                       for _ in range(batch)]

    @torch.inference_mode()
    def prefill(self, slot, prompt_length, features):
        n = min(self.window, prompt_length)
        checked(0 <= slot < len(self.vocabs) and 0 < prompt_length < self.capacity, 'prompt')
        checked(features.ndim == 2 and n <= len(features) <= prompt_length and
                features.shape[1] == self.features.shape[1], 'R1 prompt shape')
        end = slot*self.capacity + prompt_length
        self.features[end-n:end].copy_(features[-n:])
        self.written[slot] = set(range(prompt_length-n, prompt_length))

    @torch.inference_mode()
    def store(self, rows, hidden):
        """Save only first-depth readouts, never the later verification states."""
        if not rows:
            return
        checked(hidden.shape == (len(rows), self.features.shape[1]), 'R1 decode shape')
        addresses = []
        for r in rows:
            checked(r.stage == 0 and 0 <= r.lane < len(self.vocabs) and
                    0 <= r.feature_slot < self.capacity, 'wrong R1 readout')
            self.written[r.lane].add(r.feature_slot)
            addresses.append(r.lane*self.capacity + r.feature_slot)
        checked(len(set(addresses)) == len(addresses), 'R1 write collision')
        idx = torch.tensor(addresses, device=self.device, dtype=torch.long)
        self.features.index_copy_(0, idx, hidden.to(dtype=self.features.dtype))

    @torch.inference_mode()
    def draft_batch(self, groups):
        """Preserve each policy's selected horizon and each request's lookup order."""
        grouped = {}
        result = [None] * len(groups)
        for i, (slot, (prefix, anchor, length)) in enumerate(groups):
            checked(0 <= slot < len(self.vocabs) and 0 < length <= 3 and
                    (self.sampled or length == 3), 'draft length or slot')
            keys = prefix[-self.window:]
            checked(len(keys) == self.window and self.written[slot].issuperset(keys),
                    'missing R1 features')
            grouped.setdefault(length, []).append((i, slot, keys, anchor))
        for length, batch in grouped.items():
            address = [[slot*self.capacity+k for k in keys] for _, slot, keys, _ in batch]
            ids = torch.tensor(address, device=self.device, dtype=torch.long)
            features = self.features[ids][:, :, None, :].expand(-1, -1, 3, -1)
            anchors = torch.tensor([a for _, _, _, a in batch], device=self.device, dtype=torch.long)
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False,
                                enabled=self.device.type == 'cuda'):
                h = self.model.hidden_states(features, anchors, length)

                logits = torch.stack([F.linear(x, self.vocabs[slot].projection)
                                      for x, (_, slot, _, _) in zip(h, batch)])
            if self.softcap is not None:
                logits = torch.tanh(logits.float()/self.softcap)*self.softcap
            valid = torch.stack([self.vocabs[slot].valid for _, slot, _, _ in batch])
            logits.masked_fill_(~valid[:, None, :], -torch.inf)
            token_ids = torch.stack([self.vocabs[slot].token_ids for _, slot, _, _ in batch])
            if self.sampled:
                scores = logits.float()
                values, indices = scores.topk(2, dim=-1)
                confidence = (values - scores.logsumexp(-1, keepdim=True)).exp()
                ids = token_ids.gather(1, indices.flatten(1)).view_as(indices)
                data = torch.stack((ids.float(), confidence), -1).tolist()
                for (i, _, _, _), values in zip(batch, data):
                    chain = [(int(r[0][0]), r[0][1]) for r in values]
                    result[i] = (chain, (int(values[0][1][0]), values[0][1][1]))
            else:
                ids = token_ids.gather(1, logits.argmax(-1)).tolist()
                for (i, _, _, _), values in zip(batch, ids):
                    result[i] = [(int(t), None) for t in values]
        return result
