"""Export the trained drafter for evaluation."""

import json
import re
import tempfile
from pathlib import Path

from common import MODELS, asset, dump, local


def check_config(cfg, key, method):
    model = MODELS[key]
    inner = cfg["dflash_config"]
    if (
        cfg["architectures"] != [method + "DraftModel"]
        or cfg["hidden_size"] != model["width"]
        or cfg["num_target_layers"] != model["layers"]
        or inner["target_layer_ids"] != model["taps"]
        or cfg["block_size"] != (16 if method == "DFlash" else 7)
        or cfg["vocab_size"] != (200058 if key == "inkling" else 49152)
        or method == "DSpark"
        and inner.get("markov_rank") != 256
    ):
        raise ValueError(f"Incompatible draft for {key}/{method}")


def checked_dict(data, keys):
    if set(keys) - set(data):
        raise ValueError("Missing configuration fields")
    result = {k: data[k] for k in keys}

    def validate(item):
        if type(item) in (int, bool, float, type(None)):
            return
        if isinstance(item, str) and re.fullmatch("[A-Za-z0-9_.-]{1,64}", item):
            return
        if isinstance(item, list):
            for value in item:
                validate(value)
            return
        raise ValueError("Unexpected metadata in a draft configuration")

    for value in result.values():
        validate(value)
    return result


def safe_config(cfg):
    fields = (
        "architectures",
        "model_type",
        "num_hidden_layers",
        "num_target_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "block_size",
        "layer_types",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "head_dim",
        "attention_bias",
        "attention_dropout",
        "rms_norm_eps",
        "rope_theta",
        "hidden_act",
        "torch_dtype",
        "dtype",
        "max_position_embeddings",
        "tie_word_embeddings",
        "sliding_window",
        "use_sliding_window",
        "initializer_range",
        "use_cache",
        "max_window_layers",
    )
    inner = (
        "target_layer_ids",
        "mask_token_id",
        "projector_type",
        "attention_mode",
        "markov_rank",
        "markov_head_type",
        "confidence_head_alpha",
        "enable_confidence_head",
        "confidence_head_with_markov",
    )
    result = checked_dict(cfg, [k for k in fields if k in cfg])
    details = cfg["dflash_config"]
    if set(details) - set(inner):
        raise ValueError("Review extra draft configuration fields before exporting")
    result["dflash_config"] = checked_dict(details, details.keys())
    return result


def write_draft(key, method, source, config, dest):
    import torch
    from safetensors.torch import save_file

    cfg = json.loads(config.read_bytes())
    check_config(cfg, key, method)
    raw = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    if str(raw.get("strategy", method)).lower() != method.lower():
        raise ValueError("Unexpected training strategy")
    if list(raw.get(method.lower() + "_target_layer_ids", MODELS[key]["taps"])) != MODELS[key]["taps"]:
        raise ValueError("Feature layers differ from target")
    state = raw["draft_state_dict"]
    if not state or any(
        not isinstance(v, torch.Tensor)
        or not v.is_floating_point()
        or not re.fullmatch(r"[A-Za-z0-9_.]+", k)
        or re.search(r"optim|scheduler|rng_state|.*(?:embed_tokens|lm_head)\.weight", k, re.I)
        for k, v in state.items()
    ):
        raise ValueError("Unexpected draft tensors")
    if method == "DFlash":
        width = MODELS[key]["width"]
        if tuple(state["fc.weight"].shape) != (width, width * 5):
            raise ValueError("Invalid DFlash projection")
    weights = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in state.items()}
    if not all(torch.isfinite(w).all().item() for w in weights.values()):
        raise ValueError("Nonfinite weights")
    save_file(weights, str(dest / "model.safetensors"), metadata={"format": "pt"})
    dump(dest / "config.json", safe_config(cfg))


def export_training(key, method, run):
    candidates = list((run / "checkpoints").glob("*-step*/training_state.pt"))
    if not candidates:
        raise FileNotFoundError("Missing completed SpecForge state")
    source = max(candidates, key=lambda i: int(i.parent.name.rsplit("step", 1)[1]))
    target = local(asset(key, method)["path"])
    if target.exists():
        target = run / "export"
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as d:
        path = Path(d) / "new"
        path.mkdir()
        write_draft(key, method, source, run / "draft.json", path)
        path.rename(target)
    print("Exported", target.name)
