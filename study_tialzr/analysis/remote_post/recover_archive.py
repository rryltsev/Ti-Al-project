"""Package the existing post-21036768 result files after checking their preexisting hashes."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path.cwd()
result = json.loads(Path("result_manifest.json").read_bytes())
if result["job"] != "21036768":
    raise ValueError("Unexpected analysis job")
paths = {name: root / name for name in result["result_sha256"]}
for name, p in paths.items():
    if hashlib.sha256(p.read_bytes()).hexdigest() != result["result_sha256"][name]:
        raise ValueError(f"Result digest mismatch: {p}")
for name in ("result_manifest.json", "references/benchmark.json", "references/experimental_lattice.csv",
             "gamma_lattice/spec.json", "payload.sha256", "grace/selection.json"):
    paths[name] = root / name
paths["model_selection/DPA4.json"] = Path(result["source_runs"]["DPA4"]) / "results/selection.json"
if hashlib.sha256(paths["model_selection/DPA4.json"].read_bytes()).hexdigest() != result["source_sha256"][str(paths["model_selection/DPA4.json"])]:
    raise ValueError("DPA selection digest changed")
archive = root / "Ti-Al-Zr-comparison.zip"
if not archive.exists():
    tmp = archive.with_suffix(".recovery-partial")
    with ZipFile(tmp, "w", ZIP_DEFLATED, strict_timestamps=False) as zipped:
        for name,p in paths.items():
            zipped.write(p, name)
    tmp.rename(archive)
with ZipFile(archive) as zipped:
    if set(zipped.namelist()) != paths.keys() or zipped.testzip():
        raise ValueError("ZIP membership or CRC error")
    for name,p in paths.items():
        if hashlib.sha256(zipped.read(name)).digest() != hashlib.sha256(p.read_bytes()).digest():
            raise ValueError(f"ZIP bytes differ for {name}")
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
line = f"{digest}  {archive.name}\n"
receipt = root / "comparison.complete"
if receipt.exists() and receipt.read_text() != line:
    raise ValueError("Conflicting archive receipt")
receipt.write_text(line)
print(line.rstrip())
