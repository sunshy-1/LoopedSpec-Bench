import os
import time
from pathlib import Path
import sys
from common import offline, local
from training import corpus, teacher, validation


def main():
    offline()
    import torch
    from specforge.cli import main as launch

    key, method, name = sys.argv[1:]
    run = local(name)
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    features = teacher.frozen_teacher(key, run)
    ready = run / "teacher/config.json"
    deadline = time.monotonic() + 900
    while not ready.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Waiting for frozen teacher weights")
        time.sleep(0.25)
    corpus.attach(key, run, features)
    validation.monitor(run, method)
    if key == "inkling":
        from specforge.modeling.target.target_head import TargetHead

        original = TargetHead.forward

        def capped(self, hidden):
            return 30 * torch.tanh(original(self, hidden).float() / 30)

        TargetHead.forward = capped
    return launch(["train", "--config", str(Path(name) / "specforge.yaml")])


if __name__ == "__main__":
    raise SystemExit(main())
