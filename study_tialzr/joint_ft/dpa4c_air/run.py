"""Package the shared data, validation selector and CPU DPA4C training branch."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex


LOCAL = Path(__file__).resolve().parent
STUDY = LOCAL.parents[1]
AIR = LOCAL.parent / "dpa4_air"
spec = importlib.util.spec_from_file_location("shared_ft_run", AIR / "run.py")
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)

VERIFIED_U2626 = {
    "activate": "/misc/home4/u2626/SOFT/anaconda3/bin/activate",
    "environment": "/home/u2626/.conda/envs/ase_deepmd_fit_dp4",
    "gcc": "/home/u2626/.conda/envs/gcc15",
    "model_root": "/misc/home6/u2626/ml_models/deepmd/dpa4c",
}


def payload(args):
    runtime = {key: getattr(args, key) or (VERIFIED_U2626[key] if args.account == "u2626" else None)
               for key in VERIFIED_U2626}
    if not all(runtime.values()) or not all(str(p).startswith("/") for p in runtime.values()):
        raise ValueError("Supply verified absolute activation, environment, GCC and DPA4C paths for this account")
    root = runtime.pop("model_root").rstrip("/")
    stem = "DPA4C-Air-OMat24-v20260819"
    shell_vars = dict(ACTIVATE=runtime["activate"], ENV=runtime["environment"], GCC=runtime["gcc"],
                      PRE=root+"/models/"+stem+".pt", CONFIG=root+"/configs/"+stem+".json")
    shell = "".join(f"{key}={shlex.quote(value)}\n" for key, value in shell_vars.items())
    data = LOCAL.parent / "data"
    frozen = json.loads((data / "summary.json").read_bytes())["file_sha256"]
    staged = {}
    for split in ("train", "validation", "test"):
        source = data / f"{split}.extxyz"
        body = source.read_bytes()
        if shared.checksum(body) != frozen[source.name]:
            raise ValueError(f"Curated {split} digest mismatch")
        if split == "test":
            staged["data/test_geometry.extxyz"] = shared.geometry_only(source)
        else:
            staged["data/"+source.name] = body
    staged.update({"runtime.sh": shell.encode(),
                   "prepare_joint.py": (AIR/"prepare_joint.py").read_bytes(),
                   "lock_selection.py": (STUDY/"dpa4"/"lock_selection.py").read_bytes(),
                   "evaluate_panel.py": (STUDY/"analysis"/"fm_pair_panel"/"dpa4c_run"/"evaluate_panel.py").read_bytes()})
    staged.update({name: (LOCAL/name).read_bytes() for name in ("prepare.py","train.py","score.py","job.sbatch")})
    return staged


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("inspect", "submit"):
        p = sub.add_parser(mode)
        p.add_argument("account", choices=("u2626", "u3129"))
        if mode == "submit":
            p.add_argument("host")
            p.add_argument("remote")
        for key in VERIFIED_U2626:
            p.add_argument("--"+key.replace("_", "-"), dest=key)
    sub.add_parser("collect")
    args = parser.parse_args()
    if args.mode == "collect":
        shared.collect(LOCAL)
    elif args.mode == "submit":
        shared.dispatch(args, LOCAL, payload(args))
    else:
        print(json.dumps({k: shared.checksum(v) for k,v in payload(args).items()}, indent=2))
