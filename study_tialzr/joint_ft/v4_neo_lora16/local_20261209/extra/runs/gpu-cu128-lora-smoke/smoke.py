"""Three-step CUDA training smoke using the original 1000-step schedule and checks."""
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

WORK = Path(__file__).resolve().parent
PACKAGE = WORK.parent.parent
STEPS = 3
sys.path.insert(0, str(PACKAGE))

from run_local import Run, sha

run = Run(SimpleNamespace(work=WORK, device="cuda", gpu="0", threads=2, freeze_minutes=30))
os.environ.update(run.env, DP_TRITON_INFER="0", NUM_WORKERS="0", NEO_RUN_ROOT=str(PACKAGE))
training = WORK / "training"
mode = sys.argv[1]
if mode in ("prepare", "record_plan"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from prepare import prepare, write_json

    if mode == "prepare":
        training.mkdir()
    os.chdir(training)
    if mode == "prepare":
        prepare(PACKAGE / "data", PACKAGE / "base.pt")
    assert json.loads(Path("source_counts.json").read_bytes())["base_sha256"] == sha(PACKAGE / "base.pt")
    write_json(WORK / "smoke-plan.json", dict(
        update_limit=STEPS, schedule_steps=1000, device="cuda", rank=16, alpha=16,
        seed=20261207, batch_size=1, loader_workers=0, training_sha256=sha(PACKAGE / "train.py"),
        prepare_sha256=sha(PACKAGE / "prepare.py"), input_sha256=sha(Path("input.json")),
        base_sha256=sha(PACKAGE / "base.pt"),
        method="Limit the native training loop after optimizer and original learning-rate schedule initialization",
    ))
    sys.exit(0)
if mode != "train":
    raise ValueError(mode)
os.chdir(training)
if Path("optimizer-steps.json").exists() or Path("checkpoints").exists():
    raise RuntimeError("Prior training output exists; keep it and select a fresh test directory")
import train
import torch
from evaluate_neo import check_runtime
from prepare import write_json

runtime = check_runtime(eager=True)
assert runtime["cuda"] == "12.8" and runtime["torch_build"].endswith("+cu128"), runtime
assert sha(train.SOURCE) == train.BASE_SHA256
torch.manual_seed(train.SEED)
updates = []

def initialize(trainer, *args, **kwargs):
    train.initialize(trainer, *args, **kwargs)
    trainer.num_steps = STEPS
    adapter_parameters = [(train.role(n, p), p) for n, p in trainer.wrapper.named_parameters()
                          if train.role(n, p).startswith("adapter_")]

    def before_step(optimizer, arguments, keywords):
        maxima = {}
        for role in ("adapter_A", "adapter_B"):
            grads = [p.grad.detach().norm() for kind, p in adapter_parameters
                     if kind == role and p.grad is not None]
            if not grads or any(g.device.type != "cuda" for g in grads):
                raise RuntimeError("Missing CUDA adapter gradients")
            maxima[role] = torch.stack(grads).amax().item()
        if not all(math.isfinite(value) for value in maxima.values()) or max(maxima.values()) <= 0:
            raise RuntimeError(f"Invalid adapter gradients {maxima}")
        updates.append(dict(step=len(updates) + 1, gradient_max_l2=maxima, optimizer_returned=False))

    def after_step(optimizer, arguments, keywords):
        updates[-1]["optimizer_returned"] = True
        write_json("optimizer-steps.json", updates)

    trainer.optimizer.register_step_pre_hook(before_step)
    trainer.optimizer.register_step_post_hook(after_step)

train.Trainer.__init__ = initialize
train.Trainer.save_model = train.save_weights
train.EnergyStdLoss.forward = train.checked_loss
sys.argv = ["train.py", "--pt", "train", "input.json", "--init-model", str(training / "initialization.pt")]
train.main()
summary = json.loads(Path("training-summary.json").read_bytes())
assert len(updates) == summary["steps"] == STEPS and all(item["optimizer_returned"] for item in updates)
assert all(summary["changed_numel_by_role"][key] > 0 for key in ("adapter_A", "adapter_B"))
assert summary["optimizer_state_entries"] and summary["frozen_changed"] == 0
assert sha(Path(summary["optimizer_checkpoint"])) == summary["optimizer_checkpoint_sha256"]
write_json(WORK / "smoke-summary.json", dict(runtime=runtime, updates=updates, **summary))
print(json.dumps(dict(runtime=runtime, steps=STEPS, optimizer=summary["optimizer"],
                      optimizer_state_entries=summary["optimizer_state_entries"])), flush=True)
