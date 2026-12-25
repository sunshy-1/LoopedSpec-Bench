"""Model interface between the authors' recurrent scheduler and native SGLang Inkling 2.

The scheduler supplies token and convolution-cache rows private to each timeline.
With those rows isolated, every role can use physical pass zero for cache access.
The true pass of each row still controls the checkpoint's cross-pass messages.
"""

import torch
from torch import nn

from sglang.srt.models.inkling2 import Inkling2LoopForConditionalGeneration
from sglang.srt.models.inkling_common.inkling2_attn_res import Inkling2AttnResState
from sglang.srt.models.inkling_common.inkling2_loop import LoopMessageBank

from .contracts import RecurrentState

class _MixedMessages:
    """Use the checkpoint's controller only on rows beyond the first pass."""

    def __init__(self, bank, later):
        self.bank = bank
        self.later = later.reshape(1, -1, 1)

    def mix(self, layer, destinations, weights, side):
        mixed = self.bank.mix(layer, destinations, weights, side)
        return torch.where(self.later, mixed, torch.stack(destinations))

class InklingLoopedRecurrentServingModel(Inkling2LoopForConditionalGeneration):
    """Unmodified native full model for the AR control."""

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        if getattr(forward_batch, "recurrent_role", None) is not None:
            raise RuntimeError("A staged speculative call reached the AR control")
        return super().forward(
            input_ids, positions, forward_batch, input_embeds=input_embeds, **kwargs
        )

class InklingRecurrentServingModel(Inkling2LoopForConditionalGeneration):
    """Run one author-scheduled prelude, core pass or coda on the native weights."""

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        core = self.text_config.loop_core_layers
        self.recurrent_steps = self.text_config.loop_config["num_passes"]
        self.pre_layers = range(core.start)
        self.core_layers = core
        self.post_layers = range(core.stop, len(self.llm.layers))
        is_boundary = self.llm.attn_res.is_block_boundary
        if not core or not is_boundary(core.start):
            raise ValueError("Inkling's core must start on an attention residual boundary")
        self.pre_blocks = sum(map(is_boundary, self.pre_layers))
        self.core_blocks = sum(map(is_boundary, core))
        self.stream_count = self.pre_blocks + self.core_blocks + 1
        self.inkling_state_width = self.stream_count * self.text_config.hidden_size
        self._buffer_cache = {}
        self._state_dtype = None
        self.attention_layers = {
            name: tuple(self._first_radix(i) for i in ids)
            for name, ids in (
                ("pre", self.pre_layers),
                ("recurrent", self.core_layers),
                ("post", self.post_layers),
            )
        }

    def _first_radix(self, physical):
        attn = self.llm.layers[physical].attn.attn
        return attn[0] if isinstance(attn, nn.ModuleList) else attn

    def cuda_graph_inputs(self, batch_size):
        """The scheduler indexes one fixed-width residual payload per live token."""
        weight = self.llm.embed_tokens.weight
        if self._state_dtype is None:

            example = torch.zeros(1, dtype=torch.long, device=weight.device)
            self._state_dtype = self.llm.get_input_embeddings()(example).dtype
        if batch_size not in self._buffer_cache:
            storage = torch.zeros(
                batch_size, self.inkling_state_width,
                device=weight.device, dtype=torch.float32,
            )
            self._buffer_cache[batch_size] = storage, None
        return self._buffer_cache[batch_size]

    def _serialize(self, state, positions, *, prelude=False):

        streams = [*state.blocks, state.partial]
        if prelude:
            if len(streams) != self.pre_blocks + 1:
                raise RuntimeError("Native prelude produced an unexpected block layout")
            if self._state_dtype is not None and self._state_dtype != state.partial.dtype:
                raise RuntimeError("Native prelude residual dtype changed across requests")
            self._state_dtype = state.partial.dtype
            streams.extend([torch.zeros_like(state.partial)] * self.core_blocks)
        if len(streams) != self.stream_count or any(x.dtype != self._state_dtype for x in streams):
            raise RuntimeError("Unexpected native Inkling residual shape or precision")
        hidden = torch.cat(streams, dim=-1).float()
        return RecurrentState(hidden=hidden, positions=positions, injected=None)

    def _streams(self, payload):
        if payload.ndim != 2 or payload.shape[1] != self.inkling_state_width:
            raise ValueError("Scheduler supplied an incomplete Inkling residual state")
        if self._state_dtype is None:
            raise RuntimeError("Inkling staged execution must first initialize the prelude")
        return tuple(
            stream.to(self._state_dtype).contiguous()
            for stream in payload.split(self.text_config.hidden_size, dim=-1)
        )

    def _messages(self, streams, forward_batch):
        depths = forward_batch.inkling_pass_indices
        mask = getattr(forward_batch, "inkling_later_mask", None)
        capturing = streams[0].is_cuda and torch.cuda.is_current_stream_capturing()
        if isinstance(depths, tuple) and not capturing:
            if not any(depths):
                return None
            if all(depths):
                return LoopMessageBank(streams[self.pre_blocks + 1:], self.llm.loop_scaled_queries)
        if mask is None:
            if isinstance(depths, torch.Tensor):
                mask = depths != 0
            else:
                if capturing:
                    raise RuntimeError("CUDA graph capture requires a static GPU Inkling pass mask")
                mask = torch.tensor(depths, device=streams[0].device) != 0
        bank = LoopMessageBank(streams[self.pre_blocks + 1:], self.llm.loop_scaled_queries)
        if mask.dtype != torch.bool or mask.numel() != streams[0].shape[0]:
            raise ValueError("Pass mask must contain one boolean per packed token")
        return _MixedMessages(bank, mask)

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        role = getattr(forward_batch, "recurrent_role", None)
        if role is None:
            raise RuntimeError("The speculative runner must provide an explicit Inkling role")
        if not getattr(forward_batch, "inkling_timeline_cache", False):
            raise RuntimeError("Native Inkling requires isolated per-timeline KV and convolution state")
        if role == "pre":
            if forward_batch.contains_mm_inputs():
                raise ValueError("This benchmark stages text-only inputs")
            hidden = (
                self.llm.get_input_embeddings()(input_ids)
                if input_embeds is None else self.llm.embed_norm(input_embeds)
            )
            state = Inkling2AttnResState(self.llm.attn_res, hidden, [])
            for i in self.pre_layers:
                self.llm.layers[i](state, positions, forward_batch)
            return self._serialize(state, positions, prelude=True)
        streams = self._streams(forward_batch.hidden_states)
        if role == "recurrent":
            messages = self._messages(streams, forward_batch)
            state = Inkling2AttnResState(
                self.llm.attn_res, streams[self.pre_blocks], list(streams[:self.pre_blocks])
            )
            for i in self.core_layers:
                self.llm.layers[i](state, positions, forward_batch, pass_idx=0, messages=messages)
            return self._serialize(state, positions)
        if role == "post":
            state = Inkling2AttnResState(self.llm.attn_res, streams[-1], list(streams[:-1]))
            for i in self.post_layers:
                self.llm.layers[i](state, positions, forward_batch)
            final = self.llm.norm(state.compute_output())
            if forward_batch.forward_mode.is_cuda_graph():
                self.la19_post[:final.shape[0]].copy_(final)
            elif getattr(forward_batch, "la19_prompt", None) is not None:
                pool, lane, length = forward_batch.la19_prompt
                pool.prefill(lane, length, final)
            return self.llm.logits_processor(input_ids, final, self.llm.lm_head, forward_batch)
        raise ValueError(f"Unknown Inkling recurrent role {role!r}")
