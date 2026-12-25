"""Run single-request and continuous-batching benchmarks with local models."""

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from common import BATCHES, METHODS, MODELS, TASKS, ROOT, check_model, local, offline
from evaluation.run import prompts, run
from evaluation.tables import make_rows, write_tables


def arguments():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["single", "continuous", "both"], default="both")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--methods", choices=METHODS, nargs="+")
    parser.add_argument("--temperature", type=int, nargs="+", choices=[0, 1], default=[0, 1])
    parser.add_argument("--batches", type=int, nargs="+", choices=BATCHES)
    args = parser.parse_args()
    allowed = {"single": BATCHES[:1], "continuous": BATCHES[1:], "both": BATCHES}[args.mode]
    args.batches = sorted(set(args.batches or allowed))
    if not set(args.batches) <= set(allowed):
        parser.error("Inconsistent mode and batch sizes")
    args.tasks = list(dict.fromkeys(args.tasks))
    args.models = list(dict.fromkeys(args.models))
    args.temperature = sorted(set(args.temperature))
    methods = list(dict.fromkeys(["AR", *(args.methods or METHODS)]))
    args.methods_by_model = {key: methods.copy() for key in args.models}
    if args.methods is None:
        for key in args.models:
            for method, draft in MODELS[key]["drafts"].items():
                if not draft.get("optional", False):
                    continue
                path = local(draft["path"])
                if not any((path / name).exists() for name in draft["files"]):
                    args.methods_by_model[key].remove(method)
                    print(f"Skipping {method} on {MODELS[key]['name']}: "
                          f"optional weights missing in code/{draft['path']}/", file=sys.stderr)
    return args


def validate_inputs(args):
    missing = set()
    for key in args.models:
        for method in args.methods_by_model[key]:
            missing.update(check_model(key, method))
        for task in args.tasks:
            name = f"data/eval/{key}/{task}.jsonl"
            if not local(name).is_file():
                missing.add(name)
            elif sum(1 for _ in prompts(key, task)) < max(args.batches):
                raise SystemExit(f"Insufficient prompts in {name} for batch size {max(args.batches)}")
    if missing:
        raise SystemExit("Missing local inputs under code/\n" + "\n".join(sorted(missing)))


def benchmark(args, root):
    root.mkdir(parents=True, exist_ok=False)
    print("Output folder", root.relative_to(ROOT.parent), flush=True)
    tables = {1: [], 2: []}
    total = (
        sum(len(methods) for methods in args.methods_by_model.values())
        * len(args.tasks)
        * len(args.batches)
        * len(args.temperature)
    )
    completed = 0
    for batch in args.batches:
        number = 1 if batch == 1 else 2
        for temp in args.temperature:
            for key in args.models:
                model = MODELS[key]["name"].replace("Inkling-2-Mini", "Inkling 2 Mini")
                measurements = {}
                for task in args.tasks:
                    rows = list(prompts(key, task))
                    group = measurements[task] = {}
                    for method in args.methods_by_model[key]:
                        print(
                            f"[{completed + 1}/{total}] {model}  {task}  B={batch}  T={temp}  {method}",
                            flush=True,
                        )
                        with TemporaryDirectory(dir=root, prefix=".worker-") as tmp:
                            work = Path(tmp) / "job"
                            try:
                                group[method] = run(key, task, rows, method, batch, temp, work)
                            except Exception:
                                log = work / "server.log"
                                if log.is_file():
                                    with log.open("rb") as stream:
                                        stream.seek(max(0, log.stat().st_size - 4000))
                                        print(stream.read().decode(errors="replace"), file=sys.stderr)
                                raise
                        completed += 1
                tables[number].extend(make_rows(model, batch, temp, measurements))
                write_tables(root, args.tasks, tables, number, completed, total)
        print("Updated", (root / f"table{number}.csv").relative_to(ROOT.parent), flush=True)
    print("Open", (root / "tables.html").relative_to(ROOT.parent))


def main():
    args = arguments()
    offline()
    validate_inputs(args)
    if sys.platform != "linux" or not __debug__:
        raise SystemExit("Run inference on Linux with Python assertions enabled")
    benchmark(args, local("outputs/evaluation") / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))


if __name__ == "__main__":
    main()
