"""Run the Ti–Al–Zr v4 LoRA series on a single local Linux device."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


PACKAGE = Path(__file__).resolve().parent
BASE_SHA = "fd7f34ae28f921201e4a0328ddf56179892752084f8363e7796038201471c989"
COUNTS = dict(train=190, validation=58, test=102, external=8)
FULL = dict(train=74, validation=26, test=23, external=8)
MODELS = ("pretrained", "lora16")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def manifest_check(root, path):
    for line in path.read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        if sha(root / name) != expected:
            raise ValueError(f"Checksum mismatch: {root / name}")


def verify():
    manifest_check(PACKAGE, PACKAGE / "SHA256SUMS")
    if sha(PACKAGE / "base.pt") != BASE_SHA:
        raise ValueError("Unexpected Neo source checkpoint")
    data = PACKAGE / "data"
    summary = json.loads((data / "summary.json").read_bytes())
    if summary["frames"] != COUNTS or summary["full_energy_force_stress"] != FULL:
        raise ValueError("Unexpected v4 split or label counts")
    for name, digest in summary["files"].items():
        if sha(data / name) != digest:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    counts, full = Counter(), Counter()
    ids, geometries, groups = set(), set(), {}
    for line in (data / "membership.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        split, ident, geo = row["split"], row["config_id"], row["geometry_sha256"]
        if ident in ids or geo in geometries:
            raise ValueError(f"Duplicate v4 frame: {ident}")
        for key in ("parent_group", "split_group"):
            if groups.setdefault((key, row[key]), split) != split:
                raise ValueError(f"Group crosses splits: {row[key]}")
        flag = int(row["use_energy"])
        if flag not in (0, 1) or flag != int(row["use_virial"]):
            raise ValueError(f"Inconsistent label mask: {ident}")
        ids.add(ident)
        geometries.add(geo)
        counts[split] += 1
        full[split] += flag
    if dict(counts) != COUNTS or dict(full) != FULL:
        raise ValueError("Dataset membership counts differ from the frozen split")
    print(f"v4 verified: {dict(counts)}. Full E/F/stress labels: {dict(full)}.", flush=True)


class Run:
    def __init__(self, args):
        self.root = args.work.resolve()
        self.device = args.device
        self.timeout = args.freeze_minutes * 60
        self.train_dir = self.root / "training"
        self.select_dir = self.root / "selection"
        self.env = os.environ.copy()
        threads = str(args.threads)
        compile_threads = str(min(4, args.threads))
        self.env.update(
            DEVICE=args.device, DP_CUDA_INFER="0", DP_TF32_INFER="0", DP_AMP_INFER="0",
            DP_COMPILE_INFER="0", NVIDIA_TF32_OVERRIDE="0", NEO_RUN_ROOT=str(self.root),
            NEO_BASE=str(PACKAGE / "base.pt"), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1", OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
            OPENBLAS_NUM_THREADS=threads, DP_INTRA_OP_PARALLELISM_THREADS=threads,
            DP_INTER_OP_PARALLELISM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS=compile_threads,
            MAX_JOBS=compile_threads, TORCHINDUCTOR_CACHE_DIR=str(self.root / "cache/inductor"),
            TRITON_CACHE_DIR=str(self.root / "cache/triton"),
        )
        if args.device == "cpu":
            self.env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            self.env["CUDA_VISIBLE_DEVICES"] = args.gpu

    def call(self, args, *, eager=False, cwd=None, log=None, timeout=None):
        env = dict(self.env, DP_TRITON_INFER="0" if eager else "2")
        print("+", *args, f"(log: {log})" if log else "", flush=True)
        if log is None:
            subprocess.run([sys.executable, *args], check=True, env=env, cwd=cwd, timeout=timeout)
        else:
            with log.open("wb") as stream:
                subprocess.run([sys.executable, *args], check=True, env=env, cwd=cwd,
                               stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)

    def script(self, name, *args, **options):
        self.call([str(PACKAGE / name), *map(str, args)], **options)

    def doctor(self):
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("Execution requires x86_64 Linux or WSL2; verify works on Windows")
        compiler = self.env.get("CXX") or "g++"
        if not shutil.which(compiler):
            raise RuntimeError(f"C++ compiler not found: {compiler}")
        check = (
            "from importlib.metadata import version\n"
            "from deepmd.pt.model.descriptor.sezm_nn.lora import LoRASO2, LoRASO3\n"
            "from deepmd.pt.train.training import Trainer\n"
            "from evaluate_neo import check_runtime\n"
            "versions = {k: version(k) for k in ('deepmd-kit', 'ase', 'torch')}\n"
            "print(versions)\n"
            "if (versions['deepmd-kit'], versions['ase'], versions['torch'].split('+')[0])"
            " != ('3.2.0', '3.29.0', '2.11.0') or not hasattr(Trainer, 'save_model_merged'):\n"
            "    raise RuntimeError('The pinned DPA4 training runtime is required')\n"
            "print(check_runtime())\n"
        )
        self.call(["-c", check], cwd=PACKAGE)
        self.script("run_v4_properties.py", "check")

    def stage(self):
        receipt = self.root / "run.json"
        configuration = dict(package=str(PACKAGE), device=self.device,
                             visible_devices=self.env["CUDA_VISIBLE_DEVICES"],
                             threads=int(self.env["OMP_NUM_THREADS"]),
                             payload_sha256=sha(PACKAGE / "SHA256SUMS"))
        if receipt.exists():
            if json.loads(receipt.read_bytes()) != configuration:
                raise ValueError("Use a new work directory for changed inputs, device or threads")
        else:
            receipt.write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
        for name in ("data", "base.pt", "property_inputs"):
            link = self.root / name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(PACKAGE / name, target_is_directory=(PACKAGE / name).is_dir())
            if link.resolve(strict=True) != (PACKAGE / name).resolve(strict=True):
                raise ValueError(f"Unexpected input path: {link}")
        self.select_dir.mkdir(exist_ok=True)

    def train(self):
        complete = self.train_dir / "completed.txt"
        if complete.is_file():
            manifest_check(self.train_dir, self.train_dir / "results.sha256")
            print(f"Training already completed: {self.train_dir}")
            return
        if self.train_dir.exists():
            raise RuntimeError(f"Incomplete training in {self.train_dir}; preserve checkpoints and use a fresh work directory for a clean rerun")
        self.train_dir.mkdir()
        self.script("prepare.py", self.root / "data", self.root / "base.pt",
                    cwd=self.train_dir, eager=True)
        self.script("train.py", "--pt", "train", "input.json", "--init-model",
                    self.train_dir / "initialization.pt", cwd=self.train_dir,
                    eager=True, log=self.train_dir / "train.log")
        names = ("adapted.pt", "adapter.pt", "checkpoints/model.ckpt-1000.pt",
                 "training-summary.json", "initial-equivalence.json", "final-equivalence.json",
                 "parameters.json", "input.json", "source_counts.json", "lcurve.out", "train.log")
        manifest = "".join(f"{sha(self.train_dir / name)}  {name}\n" for name in names)
        (self.train_dir / "results.sha256").write_text(manifest, encoding="ascii")
        self.mark(complete)

    def evaluate_model(self, action, *args, eager=False):
        self.script("evaluate_neo.py", self.root, action, *args, eager=eager)

    def accept(self, name):
        native, frozen = ((self.root / "base.pt", self.root / "base.pt2") if name == "pretrained"
                          else (self.train_dir / "adapted.pt", self.select_dir / "lora16.pt2"))
        proof = self.select_dir / f"{name}-freeze.sha256"
        if frozen.is_file():
            manifest_check(self.root, proof)
        else:
            self.evaluate_model("reference", name, eager=True)
            attempt = self.select_dir / f"{name}-{os.getpid()}.pending.pt2"
            self.call(["-c", "from deepmd.main import main; main()", "--pt", "freeze",
                       "-c", str(native), "-o", str(attempt)],
                      timeout=self.timeout, log=self.select_dir / f"{name}-freeze.log")
            proof.write_text(f"{sha(native)}  {native}\n{sha(attempt)}  {frozen}\n", encoding="utf-8")
            attempt.replace(frozen)
        self.evaluate_model("accept", name)

    def evaluate(self):
        if not (self.train_dir / "completed.txt").is_file():
            raise RuntimeError("Complete the training stage first")
        manifest_check(self.train_dir, self.train_dir / "results.sha256")
        if not (self.select_dir / "selection.json").is_file():
            for name in MODELS:
                self.accept(name)
                self.evaluate_model("score", name, "validation")
        self.evaluate_model("lock")
        for split in ("test", "external"):
            for name in MODELS:
                self.evaluate_model("score", name, split)
        self.mark(self.select_dir / "evaluation.complete")

    def properties(self):
        if not (self.select_dir / "evaluation.complete").is_file():
            raise RuntimeError("Complete validation and held-out evaluation first")
        for name in MODELS:
            self.script("run_v4_properties.py", name)
        self.script("run_v4_properties.py", "score")
        self.mark(self.root / "property_results/properties.complete")

    @staticmethod
    def mark(path):
        path.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "doctor", "baseline", "train",
                                          "evaluate", "properties", "all"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA_VISIBLE_DEVICES index")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--work", type=Path, default=Path("neo-v4-run"))
    parser.add_argument("--freeze-minutes", type=int, default=None)
    args = parser.parse_args()
    if args.freeze_minutes is None:
        args.freeze_minutes = 30 if args.device == "cuda" else 65
    if args.threads < 1 or args.freeze_minutes < 1 or args.gpu < 0:
        parser.error("threads and freeze-minutes must be positive and gpu nonnegative")
    verify()
    if args.stage == "verify":
        return
    args.gpu = str(args.gpu)
    run = Run(args)
    run.doctor()
    if args.stage == "doctor":
        return
    import fcntl

    run.root.mkdir(parents=True, exist_ok=True)
    with (run.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run.stage()
        if args.stage == "all":
            run.accept("pretrained")
            run.train()
            run.evaluate()
            run.properties()
        elif args.stage == "baseline":
            run.accept("pretrained")
        else:
            getattr(run, args.stage)()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Local run stopped: {exc}")
