"""Produce the study's frozen tables and plots from completed Slurm results."""
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import ase
import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parent
DPA_ROOT = Path("/home6/u3129/tialzr-study/dpa4-neo-20261201-01")
MAIN = DPA_ROOT / "execution-21035122"
EXTERNAL = DPA_ROOT / "external-01/execution-21035472"
GAMMA = DPA_ROOT / "gamma-01/execution-21035488"
MODELS = ("pretrained", "finetuned")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], check=True, cwd=ROOT)


def main():
    if not all(path.is_file() for path in [MAIN / "comparison.complete", EXTERNAL / "properties.complete",
                                          GAMMA / "gamma.complete"]):
        raise RuntimeError("Missing DPA completion marker")
    locked = json.loads((MAIN / "results/selection.json").read_bytes())
    inputs = [MAIN / "results/selection.json"]
    accepted = {}
    for model in MODELS:
        approval = MAIN / "results" / (model + "-acceptance.json")
        a = json.loads(approval.read_bytes())
        export = Path(a["model"])
        if (a["passed"] is not True or a["freeze_triton_level"] != 2 or export.suffix != ".pt2" or
                a["model_sha256"] != digest(export) or a["model_sha256"] != locked["candidate_sha256"][model]):
            raise ValueError(f"Unverified DPA {model} export")
        accepted[model] = a["model_sha256"]
        inputs.extend([approval, EXTERNAL / (model + "-legacy_test.jsonl")])
        inputs.extend(MAIN / "results" / (model + "-" + s + ".jsonl") for s in ("train", "validation", "test"))
        props = EXTERNAL / (model + "-properties.json")
        lattice = GAMMA / (model + "-gamma.json")
        if json.loads(props.read_bytes())["model_sha256"] != accepted[model]:
            raise ValueError(f"Elastic-property export mismatch: {model}")
        gamma_output = json.loads(lattice.read_bytes())
        if gamma_output["model_id"] != "DPA4-neo/" + accepted[model]:
            raise ValueError(f"Gamma-property export mismatch: {model}")
        inputs.extend([props,lattice])
    grace = ROOT / "grace"
    analysis = ROOT / "analysis"
    score = analysis / "prediction_scores"
    run("analysis/score_predictions.py", "--run", "GRACE", grace, "--run", "DPA4", MAIN / "results",
        "--run", "DPA4", EXTERNAL, "--data-dir", ROOT / "data", "--out", score)
    expected = {s: n for s,n in [("train",332),("validation",91),("test",91),("legacy_test",49)]}
    with (score / "scores.csv").open() as stream:
        actual = {(r["family"],r["model"],r["split"]): int(r["n_frames"]) for r in csv.DictReader(stream)
                  if r["group_type"] == "cohort" and r["group"] == "all"}
    if actual != {(f,m,s):n for f in ("GRACE","DPA4") for m in MODELS for s,n in expected.items()}:
        raise ValueError("Incomplete four-split frame comparison")
    reference = ROOT / "references/benchmark.json"
    phase_ids = {p["id"] for p in json.loads(reference.read_bytes())["phases"]}
    for family, directory in [("grace",grace / "properties"),("dpa4",EXTERNAL)]:
        args = []
        for flag, model in [("--pre","pretrained"),("--ft","finetuned")]:
            paths = sorted(directory.glob(model + "-[0-9]*.json")) if family == "grace" else [directory / (model + "-properties.json")]
            phases = []
            for path in paths:
                doc = json.loads(path.read_bytes())
                if doc["reference_sha256"] != digest(reference):
                    raise ValueError(f"Unexpected property references in {path}")
                phases.extend(r["id"] for r in doc["phases"])
            if len(phases) != len(phase_ids) or set(phases) != phase_ids:
                raise ValueError(f"Incomplete {family}/{model} phases")
            args.extend([flag, *paths])
        run("analysis/score_properties.py", *args, "--spec", reference, "--out", analysis / family)
    lattice = ROOT / "gamma_lattice/results/comparison.json"
    args = []
    for model in MODELS:
        args.extend(["--run", "GRACE_" + model, grace / "gamma_results" / (model + "-*.json"),
                     "--run", "DPA4_" + model, GAMMA / (model + "-gamma.json")])
    run("gamma_lattice/score_gamma.py", *args, "--spec", ROOT / "gamma_lattice/spec.json", "--out", lattice)
    for value in json.loads(lattice.read_bytes())["models"]:
        if sum(c["n_received"] for c in value["compositions"]) != 6:
            raise ValueError(f"Missing generated lattice result: {value['model']}")
    run("analysis/plot_results.py")
    generated = [*score.glob("*.csv"), score / "protocol.json", lattice,
                 *analysis.glob("*/properties_by_phase.csv"), *analysis.glob("*/property_comparison.csv"),
                 analysis / "figures/formation_errors.png", analysis / "figures/gamma_lattice.png"]
    manifest = dict(job=os.environ["SLURM_JOB_ID"], dependencies=["21035122","21035472","21035488"],
                    python=sys.version, ase=ase.__version__, numpy=np.__version__, matplotlib=matplotlib.__version__,
                    accepted_DPA4_Triton2_pt2=accepted,
                    source_runs=dict(GRACE="/home1/u3129/tialzr-20261201/grace",DPA4=str(MAIN),external=str(EXTERNAL),gamma=str(GAMMA)),
                    source_sha256={str(p):digest(p) for p in inputs},
                    result_sha256={str(p.relative_to(ROOT)):digest(p) for p in generated})
    metadata = ROOT / "result_manifest.json"
    metadata.write_text(json.dumps(manifest, indent=2) + "\n")
    bundle = ROOT / "Ti-Al-Zr-comparison.zip"
    with ZipFile(bundle.with_suffix(".partial"), "w", ZIP_DEFLATED, strict_timestamps=False) as out:
        for p in [*generated, metadata, reference, ROOT / "references/experimental_lattice.csv", ROOT / "gamma_lattice/spec.json",
                  ROOT / "payload.sha256", MAIN / "results/selection.json", grace / "selection.json"]:
            name = "model_selection/DPA4.json" if p == MAIN / "results/selection.json" else str(p.relative_to(ROOT))
            out.write(p, name)
    bundle.with_suffix(".partial").replace(bundle)
    (ROOT / "comparison.complete").write_text(digest(bundle) + "  " + bundle.name + "\n")
    print("Produced", bundle, flush=True)


if __name__ == "__main__":
    main()
