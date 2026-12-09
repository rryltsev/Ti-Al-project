"""Run the frozen v4 Neo rank-16 LoRA recipe on one local device."""
import hashlib
import inspect
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from ase.io import iread
from deepmd.calculator import DP
from deepmd.main import main
from deepmd.pt.loss.ener import EnergyStdLoss
from deepmd.pt.model.descriptor.sezm_nn.lora import LoRASO2, LoRASO3
from deepmd.pt.train.training import Trainer

from prepare import BASE_SHA256, SEED, checksum, write_json


ROOT = Path(os.environ["NEO_RUN_ROOT"])
SOURCE = Path(os.environ.get("NEO_BASE", ROOT / "base.pt"))
INITIAL = {}
MASKS = Counter()
NATIVE_INIT = Trainer.__init__
NATIVE_SAVE = Trainer.save_model
NATIVE_LOSS = EnergyStdLoss.forward
LOSS_SIGNATURE = inspect.signature(NATIVE_LOSS)


def tensor_hash(value):
    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def role(name, parameter):
    parts = set(name.split("."))
    if parts & {"A_by_l", "A_m0", "A_m"}:
        return "adapter_A"
    if parts & {"B_by_l", "B_m0", "B_m"}:
        return "adapter_B"
    return "trainable_base" if parameter.requires_grad else "frozen_base"


def train_probes():
    # Use only training geometries, including a periodic image of one alloy.
    representatives = {}
    for atoms in iread(ROOT / "data/train.extxyz", format="extxyz"):
        domain = atoms.info["domain"]
        if domain not in representatives or len(atoms) < len(representatives[domain]):
            representatives[domain] = atoms
    probes = [representatives[key] for key in sorted(representatives)]
    periodic = probes[0].copy()
    periodic.positions[0] += periodic.cell[0]
    periodic.info["config_id"] += "/pbc_image"
    return probes + [periodic]


def live_efs(module, atoms):
    device = next(module.parameters()).device
    coord = torch.as_tensor(atoms.positions[None], dtype=torch.float64, device=device)
    cell = torch.as_tensor(atoms.cell.array.reshape(1, 9), dtype=torch.float64, device=device)
    types = [[module.get_type_map().index(s) for s in atoms.get_chemical_symbols()]]
    with torch.enable_grad():
        out = module(coord=coord, atype=torch.tensor(types, device=device), box=cell)
    energy = out["energy"].detach().item()
    force = out["force"].detach().cpu().numpy().reshape(-1, 3)
    virial = out["virial"].detach().cpu().numpy().reshape(3, 3)
    stress = -(virial + virial.T) / (2 * atoms.get_volume())
    return energy, force, stress.flat[[0, 4, 8, 5, 2, 1]]


def check_merge(module, merged, at_start):
    # These few eager comparisons are explicit training/merge diagnostics.
    limits = np.array([1e-5, 2e-4, 1e-6])
    paths = {"merged": merged}
    if at_start:
        paths["original"] = SOURCE
    references = {key: DP(model=str(path.resolve())) for key, path in paths.items()}
    was_training = module.training
    module.eval()
    checks = []
    try:
        for atoms in train_probes():
            live_energy, live_forces, live_stress = live_efs(module, atoms)
            row = {"config_id": atoms.info["config_id"]}
            for key, calculator in references.items():
                geometry = atoms.copy()
                geometry.calc = calculator
                delta = np.array([
                    abs(live_energy - geometry.get_potential_energy()) / len(atoms),
                    np.max(np.abs(live_forces - geometry.get_forces(apply_constraint=False))),
                    np.max(np.abs(live_stress - geometry.get_stress(apply_constraint=False))),
                ])
                if not np.isfinite(delta).all() or np.any(delta > limits):
                    raise ValueError(f"LoRA equivalence failed: {row['config_id']}, {key}, {delta}")
                row[key] = delta.tolist()
            checks.append(row)
    finally:
        module.train(was_training)
    write_json("initial-equivalence.json" if at_start else "final-equivalence.json",
               {"passed": True, "limits_eV_atom_eV_A_eV_A3": limits.tolist(), "checks": checks})


def initialize(trainer, *args, **kwargs):
    NATIVE_INIT(trainer, *args, **kwargs)
    if any(p.device.type != os.environ["DEVICE"] for p in trainer.wrapper.parameters()):
        raise RuntimeError("Trainer parameters are on the wrong device")
    assert trainer._lora_enabled and trainer.num_steps == 5000 and trainer.start_step == 0
    state = torch.load("initialization.pt", map_location="cpu", weights_only=True)
    modules = [m for m in trainer.wrapper.modules() if isinstance(m, (LoRASO2, LoRASO3))]
    assert modules and all(m.rank == 16 and m.scaling == 1 for m in modules)
    counts = Counter()
    for name, p in trainer.wrapper.named_parameters():
        kind = role(name, p)
        if kind.startswith("adapter"):
            assert name not in state and p.requires_grad, name
            axis = -2 if kind == "adapter_A" else -1
            assert p.shape[axis] == 16, name
            if kind == "adapter_B":
                assert torch.count_nonzero(p).item() == 0, name
        else:
            assert name in state and torch.equal(state[name], p.detach().cpu()), name
        INITIAL[name] = {"role": kind, "numel": p.numel(), "trainable": p.requires_grad,
                         "initial_sha256": tensor_hash(p)}
        counts[kind] += p.numel()
    assert {"frozen_base", "adapter_A", "adapter_B"} <= counts.keys()
    write_json("parameters.json", {"counts": counts, "parameters": INITIAL,
                                   "lora_modules": len(modules), "backend": inspect.getfile(Trainer),
                                   "backend_sha256": checksum(inspect.getfile(Trainer))})
    trainer.save_model_merged(Path("initial-merged.pt"))
    check_merge(trainer.wrapper.model["Default"], Path("initial-merged.pt"), True)


def checked_loss(self, *args, **kwargs):
    label = LOSS_SIGNATURE.bind(self, *args, **kwargs).arguments["label"]
    flags = tuple(float(torch.as_tensor(label["find_" + k]).item()) for k in ("energy", "force", "virial"))
    if flags not in ((0., 1., 0.), (1., 1., 1.)):
        raise ValueError(f"Invalid E/F/V mask: {flags}")
    MASKS["EFS" if flags[0] else "F"] += 1
    return NATIVE_LOSS(self, *args, **kwargs)


def save_weights(trainer, save_path, lr=0., step=0, **kwargs):
    NATIVE_SAVE(trainer, save_path, lr=lr, step=step, **kwargs)
    if (step + 1) % 500 == 0:
        from shutil import copyfile
        snapshot = Path("milestones") / f"step-{step + 1:04d}"
        snapshot.mkdir()
        checkpoint = snapshot / "optimizer.pt"
        merged = snapshot / "adapted.pt"
        copyfile(save_path, checkpoint)
        trainer.save_model_merged(merged, lr=lr, step=step)
        write_json(snapshot / "ready.json", {
            "step": step + 1, "learning_rate": float(lr),
            "native_checkpoint_sha256": checksum(checkpoint),
            "merged_checkpoint_sha256": checksum(merged),
        })
    if step + 1 != trainer.num_steps or Path("training-summary.json").is_file():
        return
    native = torch.load(save_path, map_location="cpu", weights_only=True)
    if not native["optimizer"]["state"] or set(MASKS) != {"EFS", "F"}:
        raise ValueError("Missing optimizer state or label masks")
    trained = {}
    changed = Counter()
    for name, p in trainer.wrapper.named_parameters():
        item = INITIAL[name]
        if item["trainable"] != p.requires_grad:
            raise ValueError(f"Trainability changed: {name}")
        if tensor_hash(p) != item["initial_sha256"]:
            if not p.requires_grad or not torch.isfinite(p).all().item():
                raise ValueError(f"Frozen or nonfinite changed parameter: {name}")
            changed[item["role"]] += p.numel()
        if p.requires_grad:
            trained[name] = p.detach().cpu().clone()
            assert torch.equal(trained[name], native["model"][name]), name
    assert changed["adapter_A"] and changed["adapter_B"]
    torch.save({"base_sha256": BASE_SHA256, "rank": 16, "alpha": 16, "step": step + 1,
                "trainable_state": trained}, "adapter.pt")
    merged = Path("adapted.pt")
    trainer.save_model_merged(merged, lr=lr, step=step)
    check_merge(trainer.wrapper.model["Default"], merged, False)
    write_json("training-summary.json", {
        "steps": step + 1, "rank": 16, "alpha": 16, "seed": SEED, "batch_size": 1,
        "base_sha256": BASE_SHA256, "adapter_sha256": checksum("adapter.pt"),
        "merged_sha256": checksum(merged), "optimizer_checkpoint": str(save_path),
        "optimizer_checkpoint_sha256": checksum(save_path), "optimizer": type(trainer.optimizer).__name__,
        "optimizer_state_entries": len(native["optimizer"]["state"]), "lr_at_save": float(lr),
        "changed_numel_by_role": changed, "frozen_changed": 0, "loss_calls_including_validation": MASKS,
        "device": os.environ["DEVICE"], "host": os.uname().nodename,
        "threads": torch.get_num_threads(),
    })


if __name__ == "__main__":
    from evaluate_neo import check_runtime

    check_runtime(eager=True)
    assert checksum(SOURCE) == BASE_SHA256
    torch.manual_seed(SEED)
    Trainer.__init__ = initialize
    Trainer.save_model = save_weights
    EnergyStdLoss.forward = checked_loss
    main()
