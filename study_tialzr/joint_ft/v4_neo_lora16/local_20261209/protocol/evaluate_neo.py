"""Validate Neo serialization, lock the validation winner, and score the frozen v4 splits."""
import argparse
from collections import defaultdict
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from ase.io import iread, read
import platform
from ase.units import GPa


SPLITS = {
    "train": (190, 74, "aec992b57990e5d1ee934692904cf1b1e1599041daea305701efea638868d089"),
    "validation": (58, 26, "8cb3ce85f43014e3adb0d912c92306a2203cc4864c4b393bf657bc51401d5842"),
    "test": (102, 23, "a462b32f9acf1b7ea3f2268942eb3b4d15bd70154fc5930ab1f357329f797fcb"),
    "external": (8, 8, "6327071616fe6157ba581e8217c0ae4bebabf6cf3724df4da19a1240b1cb3d99"),
}
LIMITS = {"energy_eV_per_atom": 1e-5, "force_max_eV_per_A": 2e-4, "stress_max_eV_per_A3": 1e-6}
CANDIDATES = ("pretrained", "lora16")
UNITS = "ASE E in eV, F in eV/Angstrom, tensile-positive stress in eV/Angstrom^3, Voigt xx yy zz yz xz xy"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_split(root, split):
    path = root / "data" / (split + ".extxyz")
    n, full, sha = SPLITS[split]
    if checksum(path) != sha:
        raise ValueError(f"Changed {split} labels or membership")
    atoms = list(iread(path, format="extxyz"))
    ids = {a.info["config_id"] for a in atoms}
    if len(atoms) != n or len(ids) != n:
        raise ValueError(f"Incorrect size or duplicate ID in {split}")
    for flag in ("use_energy", "use_virial"):
        mask = [a.info[flag] for a in atoms]
        if set(mask) - {0, 1} or sum(mask) != full:
            raise ValueError(f"Incorrect {flag} mask in {split}")
    return atoms


def probes(root):
    frames = read_split(root, "train")
    full = [a for a in frames if a.info["use_energy"] and a.info["use_virial"]]

    def skew(atoms):
        cell = atoms.cell.array
        lengths = np.linalg.norm(cell, axis=1)
        return np.max(np.abs((cell @ cell.T) / np.outer(lengths, lengths) - np.eye(3)))

    # Choose real triclinic, high-stress and liquid structures from training only.
    liquid = next(a for a in full if "liquid" in str(a.info["domain"]).lower())
    chosen = [full[0], max(full, key=skew), max(full, key=lambda a: abs(a.get_stress()).max()), liquid]
    image = liquid.copy()
    image.positions[0] += image.cell.array[0]
    image.info["config_id"] += "/pbc_image"
    # Cover the previously failing 144-atom Air case and the v4 size range.
    chosen.append(max(frames, key=len))
    size144 = next((a for a in frames if len(a) == 144), None)
    if size144 is not None:
        chosen.append(size144)
    props = root / "property_inputs"
    for name, natoms in (("mp-134", 1), ("mp-1953", 2)):
        a = read(props / "references/structures" / (name + ".vasp"), format="vasp")
        assert len(a) == natoms
        a.info["config_id"] = "property-probe/" + name
        chosen.append(a)
    gamma = read(props / "gamma/inputs.extxyz", index=0, format="extxyz")
    assert len(gamma) == 256
    gamma.info["config_id"] = "property-probe/gamma-256"
    chosen.append(gamma)
    return list({a.info["config_id"]: a for a in chosen + [image]}.values())


def models(root, name):
    if name == "pretrained":
        return root / "base.pt", root / "base.pt2"
    return root / "training/adapted.pt", root / "selection/lora16.pt2"


def predict(calc, frame):
    a = frame.copy()
    a.calc = calc
    e = float(a.get_potential_energy())
    f = a.get_forces(apply_constraint=False)
    s = a.get_stress(apply_constraint=False)
    if f.shape != (len(a), 3) or s.shape != (6,) or not all(np.isfinite(x).all() for x in (e, f, s)):
        raise ValueError(f"Invalid F/E/stress from Neo on {frame.info['config_id']}")
    return e, f, s


def receipt(root, name):
    return root / "selection" / f"{name}-acceptance.json"


def acceptance(root, name, hardware):
    native, frozen = models(root, name)
    rec = json.loads(receipt(root, name).read_bytes())
    if not (rec["passed"] and rec["hardware"] == hardware and rec["freeze_triton_level"] == 2
            and all(rec["versions"].get(k) == version(k) for k in ("deepmd-kit", "torch", "ase"))
            and rec["model"] == str(frozen.resolve()) and rec["model_sha256"] == checksum(frozen)
            and rec["source_sha256"] == checksum(native)):
        raise ValueError(f"Export/hardware receipt mismatch for {name}")
    return rec


def validate(root, name, eager, hardware):
    from deepmd.calculator import DP

    native, frozen = models(root, name)
    native_sha = checksum(native)
    if name == "pretrained" and native_sha != "fd7f34ae28f921201e4a0328ddf56179892752084f8363e7796038201471c989":
        raise ValueError("Unexpected original DPA4-Neo-OMat24 weights")
    if not eager:
        manifest = root / "selection" / f"{name}-freeze.sha256"
        archived = {}
        for line in manifest.read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            archived[(root / path.strip()).resolve()] = digest
        if archived.get(native.resolve()) != native_sha or archived.get(frozen.resolve()) != checksum(frozen):
            raise ValueError("Frozen model hash differs from the local freeze record")
    model = native if eager else frozen
    calc = DP(model=str(model.resolve()))
    ref_path = root / "selection" / f"{name}-reference.json"
    expected = None
    if not eager:
        ref = json.loads(ref_path.read_bytes())
        if ((ref["source_sha256"], ref["hardware"], ref["train_sha256"]) != (native_sha, hardware, SPLITS["train"][2])
                or any(ref["versions"].get(k) != version(k) for k in ("deepmd-kit", "torch", "ase"))):
            raise ValueError("Eager reference provenance mismatch")
        expected = {r["id"]: r for r in ref["rows"]}
    rows = []
    for a in probes(root):
        print(name, "native" if eager else "frozen", a.info["config_id"], len(a), flush=True)
        cid = a.info["config_id"]
        e, f, s = predict(calc, a)
        if eager:
            rows.append(dict(id=cid, e=e, f=f.tolist(), s=s.tolist()))
        else:
            old = expected.pop(cid)
            err = [abs(e - old["e"]) / len(a), abs(f - old["f"]).max(), abs(s - old["s"]).max()]
            rows.append(dict(id=cid, errors=dict(zip(LIMITS, map(float, err)))))
    backend = "CPU AOTInductor .pt2" if hardware["device"] == "cpu" else "CUDA AOTInductor Triton2 .pt2"
    provenance = dict(source=str(native.resolve()), source_sha256=native_sha, hardware=hardware, rows=rows,
                      inference_device=hardware["device"], backend="native PyTorch" if eager else backend,
                      hostname=platform.node(),
                      train_sha256=SPLITS["train"][2], units=UNITS,
                      versions={k: version(k) for k in ("deepmd-kit", "torch", "ase")},
                      flags={k: os.environ[k] for k in ("DEVICE", "CUDA_VISIBLE_DEVICES", "DP_TRITON_INFER", "DP_CUDA_INFER", "DP_TF32_INFER", "DP_AMP_INFER", "DP_COMPILE_INFER")})
    if eager:
        put(ref_path, provenance)
    else:
        ok = not expected and all(row["errors"][k] <= limit for row in rows for k, limit in LIMITS.items())
        put(receipt(root, name), dict(**provenance, passed=ok, model=str(frozen.resolve()),
                                      model_sha256=checksum(frozen), limits=LIMITS, freeze_triton_level=2))
        if not ok:
            raise RuntimeError(f"{name}: failed serialization equivalence; see {receipt(root, name)}")


def frame_errors(a, e, f, s):
    df = f - a.get_forces(apply_constraint=False)
    de = (e - a.get_potential_energy()) * 1000 / len(a) if a.info["use_energy"] else None
    ds = (s - a.get_stress(apply_constraint=False)) / GPa if a.info["use_virial"] else None
    return dict(id=a.info["config_id"], group=a.info["split_group"], natoms=len(a),
                domain=a.info["domain"], force_mse=float(np.mean(df**2)),
                energy_diff_meV_atom=de, stress_mse_GPa2=None if ds is None else float(np.mean(ds**2)))


def metrics(rows):
    def summarize(extract):
        groups = defaultdict(list)
        for row in rows:
            value = extract(row)
            if value is not None:
                groups[row["group"]].append(value)
        if not groups:
            return dict(nframes=0, ngroups=0, group_rmse=None)
        values = [np.mean(v) for v in groups.values()]
        return dict(nframes=sum(map(len, groups.values())), ngroups=len(groups),
                    group_rmse=float(np.sqrt(np.mean(values))))

    return dict(force_eV_A=summarize(lambda r: r["force_mse"]),
                energy_meV_atom=summarize(lambda r: None if r["energy_diff_meV_atom"] is None
                                          else r["energy_diff_meV_atom"] ** 2),
                stress_GPa=summarize(lambda r: r["stress_mse_GPa2"]),
                force_pooled_RMSE_eV_A=float(np.sqrt(np.average([r["force_mse"] for r in rows],
                                                                 weights=[r["natoms"] for r in rows]))))


def score(root, name, split, hardware):
    from deepmd.calculator import DP

    rec = acceptance(root, name, hardware)
    if split != "validation":
        lock = json.loads((root / "selection/selection.json").read_bytes())
        if lock["candidate_sha256"][name] != rec["model_sha256"] or checksum(root / "selection/selected.pt2") != lock["selected_sha256"]:
            raise ValueError("Locked selection mismatch")
    calc = DP(model=rec["model"])
    rows = []
    output = root / "selection" / f"{name}-{split}"
    temp = output.with_suffix(".jsonl.tmp")
    with temp.open("w") as writer:
        for a in read_split(root, split):
            e, f, s = predict(calc, a)
            row = frame_errors(a, e, f, s)
            rows.append(row)
            writer.write(json.dumps(dict(**row, energy_eV=e, forces_eV_A=f.tolist(), stress_eV_A3=s.tolist()),
                                    separators=(",", ":"), allow_nan=False) + "\n")
    predictions = output.with_suffix(".jsonl")
    temp.replace(predictions)
    put(output.with_suffix(".json"), dict(candidate=name, model_sha256=rec["model_sha256"], split=split,
                                          dataset_sha256=SPLITS[split][2], predictions_sha256=checksum(predictions),
                                          metrics=metrics(rows)))


def lock_selection(root, hardware):
    destination = root / "selection"
    lockfile = destination / "selection.json"
    scores, hashes, predictions = {}, {}, {}
    for name in CANDIDATES:
        rec = acceptance(root, name, hardware)
        score_file = destination / f"{name}-validation.json"
        report = json.loads(score_file.read_bytes())
        prediction_sha = checksum(score_file.with_suffix(".jsonl"))
        if ((name, "validation", SPLITS["validation"][2], prediction_sha, rec["model_sha256"]) !=
                (report["candidate"], report["split"], report["dataset_sha256"],
                 report["predictions_sha256"], report["model_sha256"])):
            raise ValueError(f"Inconsistent validation score file for {name}")
        scores[name] = report["metrics"]["force_eV_A"]["group_rmse"]
        hashes[name] = rec["model_sha256"]
        predictions[name] = prediction_sha
    selected = min(CANDIDATES, key=scores.get)
    link = destination / "selected.pt2"
    record = dict(selected=selected, selected_sha256=hashes[selected], candidate_sha256=hashes,
                  validation_sha256=SPLITS["validation"][2], validation_prediction_sha256=predictions,
                  scores_eV_A=scores, tie_order=list(CANDIDATES),
                  criterion="Force-component RMSE over all 58 ternary validation frames, averaging squared errors equally within each frame, then equally within each split_group, then equally across groups.")
    if lockfile.exists() and json.loads(lockfile.read_bytes()) != record:
        raise RuntimeError("Existing validation lock differs")
    if not link.is_symlink() and not link.exists():
        link.symlink_to(os.path.relpath(models(root, selected)[1], destination))
    if checksum(link) != hashes[selected]:
        raise RuntimeError("Selected export digest mismatch")
    if not lockfile.exists():
        put(lockfile, record)


def check_runtime(eager=False):
    import torch
    from deepmd.pt.utils import env as pt_env

    flags = dict(DP_TRITON_INFER="0" if eager else "2", DP_TF32_INFER="0",
                 DP_AMP_INFER="0", DP_COMPILE_INFER="0")
    device = os.environ["DEVICE"]
    if (device not in ("cpu", "cuda") or pt_env.DEVICE.type != device
            or torch.cuda.device_count() != int(device == "cuda")
            or any(os.environ.get(k) != v for k, v in flags.items())):
        raise RuntimeError(f"Unexpected device or precision flags: {pt_env.DEVICE}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    details = dict(device=device, machine=platform.machine(), host=platform.node(),
                   torch_build=torch.__version__)
    if device == "cuda":
        details.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                       cuda_capability=list(torch.cuda.get_device_capability()))
    else:
        details["cpu_model"] = next(s.split(":", 1)[1].strip()
                                    for s in Path("/proc/cpuinfo").read_text().splitlines()
                                    if s.startswith("model name"))
    return details


def main():

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("reference", "accept", "score", "lock"))
    p.add_argument("name", nargs="?", choices=CANDIDATES)
    p.add_argument("split", nargs="?", choices=("validation", "test", "external"))
    args = p.parse_args()
    eager = args.action == "reference"
    hardware = check_runtime(eager)
    if args.action == "lock":
        lock_selection(args.root, hardware)
    elif args.action == "score":
        score(args.root, args.name, args.split, hardware)
    else:
        validate(args.root, args.name, eager, hardware)


if __name__ == "__main__":
    main()
