"""Assemble one local runtime without modifying installed packages."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from common import MODELS, asset, dump, local
from evaluation.metrics import PIPELINED

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
PROFILES = json.loads((RUNTIME / "profiles.json").read_text(encoding="utf-8"))


def profile(key, method, task, batch, temp):
    if method in {"AR", "DSpark", "DFlash", "LoopAhead"}:
        temp = 0
    if key == "ouro26" and method not in {"CopyLoop", "WaveFront", "PLD", "LoopFill"}:
        key = "ouro14"
    case = "single" if batch == 1 else "batch"
    if key == "inkling":
        if batch == 4 and method in {"DFlash", "DDTree"}:
            case = "four"
        if method in PIPELINED | {"PLD"}:
            if method != "LoopAhead" and (
                batch == 32 or task == "HumanEval+" and batch >= 8 or task == "MATH-500" and batch == 16
            ):
                case = "role"
            if task == "HumanEval+" and batch >= 16:
                case = "wide"
    name = f"{method}/{key}/{temp}/{case}"
    files = {}
    chain = []
    while name:
        item = PROFILES[name]
        chain.append(item)
        name = item["base"]
    for item in reversed(chain):
        for path in item["remove"]:
            files.pop(path)
        files.update(item["files"])
    if key == "inkling" and method == "LoopFill":
        for path in (RUNTIME / "loopfill_kernels").glob("*.py"):
            files["patched/" + path.name] = "loopfill_kernels/" + path.name
    return files


def render(name, batch):
    content = (RUNTIME / name).read_text(encoding="utf-8")
    return re.sub(r"__BATCH_X(\d+)__", lambda match: str(batch * int(match[1])), content)


def prepare(key, method, task, batch, temp, directory, compile_kernels=True):
    folder = directory / "worker"
    folder.mkdir()
    for relative, source in profile(key, method, task, batch, temp).items():
        target = folder / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(render(source, batch), encoding="utf-8", newline="\n")
    if key == "inkling" and method in {"DFlash", "DDTree"} and compile_kernels:
        from evaluation.inkling import install

        install(folder)
    if (folder / "patched").exists():
        shutil.copyfile(HERE / "overrides.py", folder / "sitecustomize.py")
    if compile_kernels:
        if method in {"PLD", "LoopFill"}:
            so = folder / "sglang_recurrent/loopspec/suffix.so"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    str(RUNTIME / "suffix.cpp"),
                    "-o",
                    str(so),
                ],
                check=True,
            )
        if method == "DDTree":
            import torch

            arch = "".join(map(str, torch.cuda.get_device_capability()))
            obj = folder / "tree_sm90.cubin"
            kernel = folder / "tree.cu"
            subprocess.run(
                [
                    "nvcc",
                    "-std=c++17",
                    f"-arch=sm_{arch}",
                    "-O3",
                    "--fmad=false",
                    "--cubin",
                    str(kernel),
                    "-o",
                    str(obj),
                ],
                check=True,
            )
            obj.with_suffix(".sha256").write_text(
                " ".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in (kernel, obj))
            )
    return folder


def command(key, method, task, batch, temp, directory, port, n):
    model = MODELS[key]
    target = local(model["target"])
    draft = asset(key, method)
    folder = directory / "worker"
    pipeline = method in PIPELINED | {"PLD"}
    ink = key == "inkling"
    native = not pipeline and (ink or method == "DSpark")
    ctx = 16384 if ink and task == "HumanEval+" else 4096
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LOOPSPEC_", "CB_", "LA_", "SGLANG_EXTERNAL_MODEL_PACKAGE"))
    }
    env.update(
        CB_TRACE=str(directory),
        CB_B=str(batch),
        CB_N=str(n),
        CB_METHOD=method,
        TREE_CONTEXT=str(ctx),
        DDTREE_SCORE_GRAPH="0",
        PYTHONPATH=os.pathsep.join(map(str, [folder, HERE, HERE / "loopahead"])),
    )
    if method == "DSpark" and not ink:
        mount = directory / "target"
        mount.mkdir()
        for path in target.iterdir():
            if path.name != "config.json" and path.is_file():
                (mount / path.name).symlink_to(os.path.relpath(path, mount))
        config = json.loads((target / "config.json").read_text())
        config.pop("auto_map", None)
        layers = model["layers"]
        config.update(
            model_type="llama",
            architectures=["OuroFourPassForCausalLM"],
            num_hidden_layers=layers,
            ouro_physical_layers=layers // 4,
            max_window_layers=layers,
            layer_types=["full_attention"] * layers,
            strict_recurrent_weights=True,
        )
        dump(mount / "config.json", config)
        target = mount
        env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "ouro_cb"
    if key == "ouro26" and batch == 32:
        env.update(SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION="128", SGLANG_INIT_NEW_TOKEN_RATIO="0.20")
    fraction = 0.925 if key == "ouro26" and batch == 32 else (0.865 if ink else 0.76)
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "native" if native else "sglang_recurrent.server",
        "--model-path",
        str(target),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "fa4" if ink else "triton",
        "--max-running-requests",
        str(1 if pipeline else batch),
        "--context-length",
        str(ctx),
        "--mem-fraction-static",
        str(fraction),
        "--random-seed",
        "0" if ink else "1234",
        "--disable-radix-cache",
        "--chunked-prefill-size",
        "-1",
        "--skip-server-warmup",
    ]
    if ink and native:
        cmd.append("--disable-hybrid-swa-memory")
    if pipeline:
        cmd.extend(["--loopspec", "--first", str(model["depth"] if method == "PLD" else 1)])
        if method in ("LoopSpec", "LoopFill", "LoopAhead"):
            cmd.extend(["--second", "2"])
        if method in ("PLD", "CopyLoop", "LoopFill"):
            cmd.extend(
                ["--chain-k", str({"PLD": 10, "CopyLoop": 6, "LoopFill": 4}[method]), "--chain-flatten"]
            )
            env.update(LOOPSPEC_BUCKET_GRAPHS="1", LOOPSPEC_CHAIN_W_CAP="80")
        if method == "CopyLoop":
            cmd.extend(["--chain-truncate", "shallow"])
        if method == "WaveFront":
            env["LOOPSPEC_WAVEFRONT"] = "1"
        if method == "LoopAhead":
            env.update(
                CB_METHOD="LoopSpec",
                LA_MODEL=key,
                LA_SEQUENCE=str(local(draft["path"])),
                LA_TASK=task,
                LA_T=str(temp),
                LA_FIFO=str(directory / "queue.json"),
            )
    else:
        if batch > 1 or method == "DSpark":
            cmd.extend(
                [
                    "--schedule-policy",
                    "fcfs",
                    "--disable-overlap-schedule",
                    "--cuda-graph-max-bs-decode",
                    str(batch),
                ]
            )
        if draft:
            cmd.extend(
                [
                    "--speculative-algorithm",
                    "DSPARK" if method == "DSpark" else "DFLASH",
                    "--speculative-draft-model-path",
                    str(local(draft["path"])),
                ]
            )
            if method != "DSpark":
                cmd.extend(["--speculative-num-draft-tokens", "16"])
    return cmd, env
