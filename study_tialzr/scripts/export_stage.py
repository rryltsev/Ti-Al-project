"""Export the audited Ti-Al-Zr closed-source snapshot over read-only SSH."""
import base64
import csv
import gzip
import io
import json
from pathlib import Path
import subprocess

base = Path(__file__).resolve().parents[2]
audit = base / "audit/status_2026-12-01"
target = base / "study_tialzr/data"
target.mkdir(parents=True, exist_ok=True)
def read(name):
    with (audit/name).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))

dirs = {r["directory"]:r for r in read("coverage_and_core.csv") if r["TiAlZr_role"]!="outside"}
selection = []
for f in read("frames.csv"):
    if f["directory"] not in dirs or f["keep_geometry"]!="1" or f["scf_ok"]!="1" or f["finite"]!="1":
        continue
    r = dict(dirs[f["directory"]], core_source=f["source_relative"], core_step_1based=f["step"],
             core_source_sha256=f["source_sha256"],core_geometry_sha256=f["geometry_sha256"],core_stage=f["stage"])
    for key in ("toten_eV","E_sigma0_eV","Fmax_eV_A","V_A3"):
        r[key]=float(f[key])
    selection.append(r)
assert len(selection)==1771 and len({r["core_geometry_sha256"] for r in selection})==1771
encoded=base64.b64encode(gzip.compress(json.dumps(selection).encode())).decode()
reader=Path(__file__).with_name("vasp_snapshot_reader.py").read_text(encoding="utf-8")
program=reader+"\nimport gzip, sys, itertools\nselection=json.loads(gzip.decompress(base64.b64decode("+repr(encoded)+")))\n"+'''
with gzip.GzipFile(fileobj=sys.stdout.buffer,mode="wb",compresslevel=3,mtime=0) as out:
    for (directory,filename), rows in itertools.groupby(sorted(selection,key=lambda r:(r["directory"],r["core_source"],int(r["core_step_1based"]))),key=lambda r:(r["directory"],r["core_source"])):
        path=root/directory/filename
        data=path.read_bytes()
        checksum=hashlib.sha256(data).hexdigest()
        for row in rows:
            assert checksum==row["core_source_sha256"],path
            step=int(row["core_step_1based"])-1
            record=(parse_xml if path.suffix==".xml" else parse_h5)(data,step)
            out.write(render(row,record).encode())
'''
p=target/"stage_all.extxyz.gz"
with p.with_suffix(".partial").open("wb") as out:
    subprocess.run(["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","umt-u2626",
        "OPENBLAS_NUM_THREADS=1 /home/u2626/.conda/envs/ase_project_grace_upd/bin/python -B -"],
        input=program.encode(),stdout=out,check=True)
with gzip.open(p.with_suffix(".partial"),"rt") as f:
    n=0
    while (line:=f.readline()):
        count=int(line); header=f.readline()
        assert "geometry_sha256=" in header
        for _ in range(count): assert len(f.readline().split())==7
        n+=1
    assert n==len(selection)
p.with_suffix(".partial").replace(p)
print(n,p.stat().st_size)
