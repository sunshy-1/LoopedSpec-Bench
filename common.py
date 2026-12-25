"""Local model catalog and input layout."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / "assets.json").read_text(encoding="utf-8"))
MODELS = CATALOG["models"]
METHODS = (
    "AR",
    "PLD",
    "WaveFront",
    "LoopSpec",
    "CopyLoop",
    "LoopFill",
    "LoopAhead",
    "DFlash",
    "DDTree",
    "DSpark",
)
TASKS = ("GSM8K", "MATH-500", "HumanEval+", "MBPP+")
BATCHES = (1, 4, 8, 16, 32)


def local(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not (ROOT / path).resolve().is_relative_to(ROOT):
        raise ValueError(f"Expected a repository-relative path, got {name!r}")
    return ROOT / path


def offline():
    os.chdir(ROOT)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HOME=str(local("outputs/cache/hf")),
        WANDB_DISABLED="true",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
        XDG_CACHE_HOME=str(local("outputs/cache")),
        PYTHONDONTWRITEBYTECODE="1",
    )


def asset(key, method):
    return MODELS[key]["drafts"].get("DFlash" if method == "DDTree" else method)


def check_model(key, method="AR"):
    model = MODELS[key]
    root = local(model["target"])
    missing = []
    for name in ("config.json", "tokenizer.json"):
        if not (root / name).is_file():
            missing.append(str(Path(model["target"]) / name))
    if not any(root.glob("model*.safetensors")):
        missing.append(model["target"] + "/model*.safetensors")
    index = root / "model.safetensors.index.json"
    if index.exists():
        for name in set(json.loads(index.read_text())["weight_map"].values()):
            if not local(Path(model["target"]) / name).is_file():
                missing.append(model["target"] + "/" + name)
    entry = asset(key, method)
    if entry:
        for name in entry["files"]:
            path = Path(entry["path"]) / name
            if not local(path).is_file():
                missing.append(path.as_posix())
    return missing


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                ids = row.get("input_ids")
                if (
                    not isinstance(ids, list)
                    or not ids
                    or any(type(t) is not int or t < 0 for t in ids)
                ):
                    raise ValueError(f"{path.name}, row {number} needs nonempty input_ids")
                yield row


def dump(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)
