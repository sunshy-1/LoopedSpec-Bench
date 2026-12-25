"""Stop after three consecutive validation checks have stabilized."""

import json
import math
import os


def stable(history):
    if len(history) < 3:
        return False
    for field, tolerance in (("length", 0.10), ("accuracy", 0.003)):
        values = [m[field] for m in history[-3:]]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Nonfinite validation metric")
        if max(values) - min(values) > tolerance + 1e-12:
            return False
    return True


def monitor(run, method):
    import torch
    import torch.distributed as dist
    from specforge.eval.evaluator import Evaluator
    from specforge.training.controller import TrainerController

    original = Evaluator.run
    evaluate = TrainerController.evaluate_configured
    history = []
    totals = []

    def measure(self, forward_fn, batches):
        def wrapped(batch):
            result = forward_fn(batch)
            ratios = result.ratio_metrics
            if method == "DFlash":
                a, b = ratios["dflash/hard_label/unary_greedy_accepted_length"]
                c, d = ratios["position_1/hard_label/unary_top1_accuracy"]
            else:
                a, b = ratios["dspark/hard_label/walk_accepted_length"]
                c, d = [x[0] for x in ratios["accuracy_position"]]
            totals.append([torch.as_tensor(x).detach().double().sum().item() for x in (a, b, c, d)])
            return result

        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(2026111709)
            return original(self, wrapped, batches)

    def validation(self):
        totals.clear()
        result = evaluate(self)
        stats = torch.tensor(totals, dtype=torch.float64, device="cuda").reshape(-1, 4).sum(0)
        if dist.is_initialized():
            dist.all_reduce(stats)
        a, b, c, d = stats.tolist()
        if b <= 0 or d <= 0:
            raise ValueError("No usable validation anchors")
        entry = dict(step=self.global_step, length=a / b - 1, accuracy=c / d)
        history.append(entry)
        if int(os.environ.get("RANK", 0)) == 0:
            with (run / "validation.jsonl").open("a") as f:
                f.write(json.dumps(entry) + "\n")
        if stable(history):
            self.max_steps = self.global_step
        return result

    Evaluator.run = measure
    TrainerController.evaluate_configured = validation
