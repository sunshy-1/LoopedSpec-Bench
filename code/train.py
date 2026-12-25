"""Train DFlash and DSpark on local target responses."""

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from common import MODELS, check_model, local, dump, offline
from training.recipe import draft_config, training_config
from training.corpus import index, encode
import json


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--methods", nargs="+", choices=["DFlash", "DSpark"], default=["DFlash", "DSpark"])
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--microbatch", type=int, default=1)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--interval", type=int, default=500)
    args = p.parse_args()
    offline()
    jobs = [
        (k, m)
        for k in dict.fromkeys(args.models)
        for m in dict.fromkeys(args.methods)
        if MODELS[k]["drafts"][m]["source"] == "trained"
    ]
    if not jobs:
        p.error("Inkling 2 Mini already includes DSpark")
    missing = set()
    for k, _ in jobs:
        missing.update(check_model(k))
        for split in ["train", "validation"]:
            path = f"data/train/{k}/{split}.jsonl"
            if not local(path).is_file():
                missing.add(path)
    if missing:
        raise SystemExit("Missing local inputs under code/\n" + "\n".join(sorted(missing)))
    root = Path("outputs/training") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    jobspecs = []
    for key, m in jobs:
        run = root / key / m
        for split in ("validation", "train"):
            file, offsets = index(key, split)
            with file.open("rb") as f:
                f.seek(offsets[0])
                encode(json.loads(f.readline()))
        cfg = training_config(
            key, m, run, len(offsets), args.devices, args.microbatch, args.epochs, args.interval
        )
        jobspecs.append((key, m, run, cfg))
        print(key, m, "maximum steps", cfg["training"]["max_steps"])
    import yaml

    for key, m, run, cfg in jobspecs:
        for d in ("train", "validation", "checkpoints"):
            (run / d).mkdir(parents=True)
        dump(run / "draft.json", draft_config(key, m))
        (run / "specforge.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={args.devices}",
                "-m",
                "training.worker",
                key,
                m,
                str(run),
            ],
            check=True,
        )
        from training.export import export_training

        export_training(key, m, run)


if __name__ == "__main__":
    main()
