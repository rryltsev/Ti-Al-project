"""Initialize from exact Air weights, retain its energy origin, and audit the labels seen by loss."""
from collections import Counter
import inspect
import json
from pathlib import Path
import sys

import torch
from deepmd.main import main
from deepmd.pt.loss.ener import EnergyStdLoss
from deepmd.pt.train.training import Trainer


source = Path(sys.argv[-1]).resolve()
original = torch.load(source, map_location="cpu", weights_only=True)
state = original["model"] if "model" in original else original
# The regular backend's --init-model reads an optimizer key if a wrapped checkpoint
# is supplied. A bare state_dict carries the same state and starts a fresh optimizer.
torch.save(state, "initialization.pt")
sys.argv[-1] = str(Path("initialization.pt").resolve())

native_init = Trainer.__init__
native_save = Trainer.save_model
native_loss = EnergyStdLoss.forward
loss_signature = inspect.signature(native_loss)
observed = Counter()
initial = {}


def init(trainer, *args, **kwargs):
    native_init(trainer, *args, **kwargs)
    if trainer.start_step != 0 or trainer.restart_training:
        raise ValueError("Expected a fresh optimizer and schedule")
    for name, param in trainer.wrapper.named_parameters():
        if not torch.equal(param.detach().cpu(), state[name]):
            raise ValueError("Initial parameter differs from source: " + name)
        if param.requires_grad:
            initial[name] = param.detach().cpu().clone()
    for name, value in trainer.wrapper.named_buffers():
        if name in state and not torch.equal(value.detach().cpu(), state[name]):
            raise ValueError("Initial buffer differs from source: " + name)


def forward(self, *args, **kwargs):
    label = loss_signature.bind(self, *args, **kwargs).arguments["label"]
    flags = tuple(float(torch.as_tensor(label["find_"+name]).reshape(-1)[0]) for name in ("energy","force","virial"))
    if flags not in ((0.,1.,0.), (1.,1.,1.)):
        raise ValueError(f"Unexpected DeePMD find flags for energy/forces/virial: {flags}")
    observed["F" if flags[0]==0 else "EFS"] += 1
    return native_loss(self, *args, **kwargs)


def save(trainer, save_path, lr=0., step=0, **kwargs):
    native_save(trainer, save_path, lr=lr, step=step, **kwargs)
    if step+1 != trainer.num_steps or Path("adapted.pt").exists():
        return
    changed = []
    for name, param in trainer.wrapper.named_parameters():
        if name not in initial:
            continue
        current = param.detach().cpu()
        if not torch.isfinite(current).all():
            raise ValueError("Nonfinite trained parameter: " + name)
        if not torch.equal(current, initial[name]):
            changed.append(name)
    if not any("bias" not in name.lower() for name in changed) or set(observed)!={"F","EFS"}:
        raise ValueError("Expected changed parameters and both label masks")
    trainer.save_model_merged(Path("adapted.pt"), lr=lr, step=step)
    Path("training_summary.json").write_text(json.dumps({
        "steps": step+1, "changed_parameters":changed, "source_checkpoint":str(source),
        "optimizer_checkpoint":str(save_path), "loss_calls_by_mask_including_validation":observed,
        "initialization":"Exact source parameters; no bias reset; fresh optimizer.",
        "gpu":torch.cuda.get_device_name(), "learning_rate_at_save":float(lr),
    },indent=2))


Trainer.__init__ = init
Trainer.save_model = save
EnergyStdLoss.forward = forward
if torch.cuda.device_count()!=1 or "A100" not in torch.cuda.get_device_name():
    raise RuntimeError("Expected one A100")
main()
