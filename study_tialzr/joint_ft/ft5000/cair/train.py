"""Audit original weights and the actual masks passed to the pt-expt optimizer."""
from collections import Counter
from importlib.util import find_spec
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import sys

import torch
from deepmd.main import main
from deepmd.pt_expt.loss.ener import EnergyLoss
from deepmd.pt_expt.train.training import Trainer


def train():
    source = Path(sys.argv[sys.argv.index("--init-model") + 1])
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    init = Trainer.__init__
    train_step = Trainer.train_step
    original_loss = EnergyLoss.call
    active = False
    masks = Counter()
    trainable = []
    trainers = []

    def checked_init(trainer, *args, **kwargs):
        init(trainer, *args, **kwargs)
        if trainer.start_step or trainer.restart_training or trainer.change_bias_after_training:
            raise ValueError("Unexpected restart or bias adjustment")
        if trainer.num_steps != 5000 or trainer.optimizer.state:
            raise ValueError("Expected 5000 steps and a new optimizer")
        for name, val in trainer._unwrapped.state_dict().items():
            if torch.is_tensor(val) and not torch.equal(val.cpu(), state[name]):
                raise ValueError(f"Source state did not initialize {name}")
        trainable.extend(name for name, p in trainer._unwrapped.named_parameters() if p.requires_grad)
        trainers.append(trainer)

    def checked_loss(self, learning_rate, natoms, model_dict, label_dict, mae=False):
        if active:
            flags = tuple(float(label_dict[f"find_{k}"]) for k in ("energy", "force", "virial"))
            if flags not in ((0.0, 1.0, 0.0), (1.0, 1.0, 1.0)):
                raise ValueError(f"Unexpected E/F/V flags at optimizer loss: {flags}")
            masks["december_EFV" if flags[0] else "october_F"] += 1
        return original_loss(self, learning_rate, natoms, model_dict, label_dict, mae)

    def checked_step(trainer, *args, **kwargs):
        nonlocal active
        active = True
        try:
            return train_step(trainer, *args, **kwargs)
        finally:
            active = False

    Trainer.__init__ = checked_init
    Trainer.train_step = checked_step
    EnergyLoss.call = checked_loss
    main()
    trainer, = trainers
    saved = Path(trainer.ckpt_store.path_for(5000))
    final = torch.load(saved, map_location="cpu", weights_only=True)
    updated = final["model"]
    if updated["_extra_state"]["train_infos"]["step"] != 5000 or not final["optimizer"]["state"]:
        raise ValueError("Missing final optimizer state")
    if sum(masks.values()) != 5000 or len(masks) != 2:
        raise ValueError(f"Unexpected count of optimizer loss calls: {masks}")
    changed = [name for name in trainable if not torch.equal(state[name], updated[name])]
    if not any("bias" not in name.lower() for name in changed):
        raise ValueError("Expected an update beyond bias parameters")
    if any(not bool(torch.isfinite(updated[name]).all()) for name in trainable):
        raise ValueError("Nonfinite final parameters")
    torch.save(updated, "adapted.pt")
    root = Path(find_spec("deepmd").origin).parent
    sources = ("pt_expt/train/training.py", "pt_expt/entrypoints/main.py",
               "pt_expt/loss/ener.py", "dpmodel/loss/ener.py")
    Path("training_summary.json").write_text(json.dumps({
        "steps": 5000, "changed_parameters": changed, "optimizer_loss_masks": masks,
        "source_checkpoint": str(source), "optimizer_checkpoint": str(saved), "backend": "pt-expt",
        "optimizer": "Adam", "starting_weights": "all source tensors checked for equality",
        "change_bias_after_training": False, "device": "cpu",
        "versions": {k: version(k) for k in ("torch", "ase", "deepmd-kit")},
        "backend_source_sha256": {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in sources},
    }, indent=2) + "\n")


if __name__ == "__main__":
    train()
