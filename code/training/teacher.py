"""Read target states in execution order, including repeated calls to shared layers."""

from contextlib import ExitStack
import os
import shutil
import sys
from common import MODELS, local, dump
from training.recipe import draft_config


def frozen_teacher(key, run):
    import torch
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    model = MODELS[key]
    target = local(model["target"])
    device = torch.cuda.current_device()
    ink = key == "inkling"
    if ink:
        from transformers import AutoModelForMultimodalLM

        config = AutoConfig.from_pretrained(target, local_files_only=True)
        if getattr(config, "quantization_config", None):
            del config.quantization_config
        network, info = AutoModelForMultimodalLM.from_pretrained(
            target,
            config=config,
            dtype=torch.bfloat16,
            local_files_only=True,
            device_map={"": device},
            output_loading_info=True,
        )
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")) or any(
            "mtp" not in k for k in info.get("unexpected_keys", [])
        ):
            raise ValueError("Incomplete Inkling target")
        core = network.model.language_model
    else:
        network = AutoModelForCausalLM.from_pretrained(
            target,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).cuda(device)
        core = network.model
        cache = getattr(sys.modules[type(network).__module__], "UniversalTransformerCache", None)
        if cache:
            for field in ("key_cache", "value_cache"):
                if isinstance(getattr(cache, field, None), property):
                    setattr(cache, field, None)
            cache.get_mask_sizes = lambda self, positions, layer: (
                self.get_seq_length(layer) + positions.shape[0],
                0,
            )
    network.eval().requires_grad_(False)
    meta = draft_config(key, "DFlash")
    if int(os.environ.get("RANK", 0)) == 0:
        path = run / "teacher"
        path.mkdir(exist_ok=True)
        vocab = meta["vocab_size"]
        with torch.no_grad():
            embedding = torch.cat(
                [
                    core.embed_tokens(torch.arange(i, min(i + 1024, vocab), device=device)).cpu()
                    for i in range(0, vocab, 1024)
                ]
            )
            head = network.lm_head.weight.detach()[:vocab].cpu().contiguous()
            if embedding.shape != head.shape or head.shape != (vocab, model["width"]):
                raise ValueError("Embedding or vocabulary mismatch")
            save_file(
                {"model.embed_tokens.weight": embedding.contiguous(), "lm_head.weight": head.clone()},
                str(path / "model.safetensors"),
            )
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "merges.txt",
            "vocab.json",
        ):
            if (target / name).is_file():
                shutil.copyfile(target / name, path / name)
        keys = [
            "hidden_size",
            "vocab_size",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
            "tie_word_embeddings",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "model_type",
        ]
        dump(path / "config.json", dict({k: meta[k] for k in keys}, num_hidden_layers=model["layers"]))
    taps = set(model["taps"])

    @torch.no_grad()
    def features(ids):
        captured = []
        index = 0

        def record(_, args, output):
            nonlocal index
            if index in taps:
                captured.append(output if torch.is_tensor(output) else output[0])
            index += 1

        with ExitStack() as stack, torch.cuda.device(device), torch.autocast("cuda", enabled=False):
            for layer in core.layers:
                stack.callback(layer.register_forward_hook(record).remove)
            result = core(input_ids=ids.reshape(1, -1).cuda(device), use_cache=False)
        if index != model["layers"] or len(captured) != len(taps):
            raise RuntimeError("Target depth does not match the draft configuration")
        last = (result if ink else result[0]).last_hidden_state
        return torch.cat(captured, dim=-1).squeeze(0).cpu(), last.squeeze(0).cpu()

    return features
