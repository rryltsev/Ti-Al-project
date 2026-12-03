"""Run the fixed pilot on one accepted rank-16 Air candidate after validation has been locked."""
import argparse
import importlib.util
import json
from pathlib import Path
import re


LOCAL = Path(__file__).resolve().parent
PILOT = LOCAL.parent
JOINT = PILOT.parent
STUDY = JOINT.parent
TRAINED = JOINT/"lora16_air/collected"
spec = importlib.util.spec_from_file_location("air_pilot", PILOT/"air/run.py")
air = importlib.util.module_from_spec(spec)
spec.loader.exec_module(air)
from run import geometry_only


def pilot_inputs():
    paths = air.pilot_files()
    for name in ("worker.py", "properties.py", "job.sbatch"):
        paths.pop(name)
    paths.update({"worker.py": LOCAL/"worker.py", "benchmark_common.py": PILOT/"cair/benchmark.py",
                  "evaluate_panel.py": STUDY/"analysis/fm_pair_panel/dpa4c_run/evaluate_panel.py"})
    payload = {k: p.read_bytes() for k, p in paths.items()}
    for split in air.SIZES:
        name = f"data/{split}.extxyz"
        payload[name] = geometry_only(STUDY/name)
    return payload


def prepare(cpu_partition=None):
    raw = pilot_inputs()
    files = {"reference.json": TRAINED/"results/finetuned-reference.json",
             "acceptance.json": TRAINED/"results/finetuned-acceptance.json",
             "selection.json": TRAINED/"results/selection.json", "lora16.pt2": TRAINED/"adapted.pt2",
             "training-summary.json": TRAINED/"training-summary.json"}
    raw.update({name: path.read_bytes() for name, path in files.items()})
    ac = json.loads(raw["acceptance.json"])
    lock = json.loads(raw["selection.json"])
    training = json.loads(raw["training-summary.json"])
    digest = air.checksum(raw["lora16.pt2"])
    if not ac["passed"] or ac["model_sha256"] != digest or ac["freeze_triton_level"] != 2:
        raise ValueError("Upstream export has not passed acceptance")
    if lock["candidate_sha256"].get("lora16") != digest or training["rank"] != 16 or training["alpha"] != 16:
        raise ValueError("Unexpected rank or unregistered validation candidate")
    if training["merged_sha256"] != ac["source_sha256"]:
        raise ValueError("Export source does not match the rank-16 merged weights")
    flags = {"DP_TRITON_INFER": "2", "DP_TF32_INFER": "0", "DP_AMP_INFER": "0", "DP_COMPILE_INFER": "0"}
    flags.update(ac.get("flags", {}))
    if "A100" in str(ac.get("gpu", "")):
        target = dict(device="a100", hardware=ac["gpu"], flags=flags)
        scheduler = ("#SBATCH --partition=v100\n#SBATCH --account=imet-2026-2\n#SBATCH --qos=normal\n"
                     "#SBATCH --gres=gpu:a100:1\n#SBATCH --cpus-per-task=4\n#SBATCH --mem=32G\n#SBATCH --time=01:00:00")
    else:
        host = ac.get("host") or ac.get("cpu_host")
        if (not isinstance(host, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host)
                or ac.get("device", ac.get("model_target", ac.get("target_device"))) != "cpu"):
            raise ValueError("CPU acceptance does not identify its execution node")
        partition = cpu_partition or ac.get("partition") or ("debug" if host == "tesla31" else "apollo")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", partition):
            raise ValueError("Invalid CPU partition")
        flags["DP_CUDA_INFER"] = "0"
        target = dict(device="cpu", hardware=host, partition=partition, flags=flags)
        scheduler = (f"#SBATCH --partition={partition}\n#SBATCH --nodelist={host}\n"
                     "#SBATCH --cpus-per-task=8\n#SBATCH --mem=36G\n#SBATCH --time=01:29:00")
        raw["cpu-target"] = (host+"\n").encode()
    raw["job.sbatch"] = (LOCAL/"job.sbatch").read_bytes().replace(b"#SCHEDULER", scheduler.encode())
    raw["target.json"] = json.dumps(target, indent=2).encode()
    return raw


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["inspect-inputs", "check-accepted", "submit", "collect"])
    p.add_argument("--account", choices=["u2626"])
    p.add_argument("--host")
    p.add_argument("--remote")
    p.add_argument("--cpu-partition", help="Partition containing the CPU node recorded by acceptance")
    args = p.parse_args()
    if args.mode == "inspect-inputs":
        data = pilot_inputs()
        print("Pilot panels", air.SIZES, "inputs", len(data), "bytes", sum(map(len, data.values())))
    elif args.mode == "collect":
        upstream = {"lora16": TRAINED/"results/finetuned-acceptance.json"}
        air.collect(LOCAL, lambda out: air.verify(out, upstream, family="DPA4-Air-LoRA16"))
    else:
        data = prepare(args.cpu_partition)
        if args.mode == "submit":
            if not args.account or not args.host or not args.remote:
                p.error("Provide the confirmed Slurm owner, host and remote run directory")
            air.dispatch(args, LOCAL, data)
        else:
            print(data["target.json"].decode())
