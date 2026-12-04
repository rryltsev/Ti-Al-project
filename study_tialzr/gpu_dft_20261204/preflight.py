"""Verify live staged input identity and the two historical calculation records."""
from collections import Counter
import json

from cpu_overlap import tags, verify_inputs
from export_labels import prior_membership
from stage import BASE, CONTROL, GPU_EXAMPLE, RUN, FILES
from validate import GPUS, outcar_steps, poscar_header, sha, xml_steps


def main():
    manifest = json.loads((RUN/"manifest.json").read_text())
    rows = manifest["rows"]
    if len(rows) != 31 or Counter(r["split"] for r in rows) != {
        "control":1,"train":18,"validation":2,"test":8,"external":2}:
        raise ValueError("Unexpected worklist")
    _, _, old, _ = prior_membership(RUN/"frozen_v2.csv")
    for r in rows:
        case = RUN/"cases"/r["id"]
        assert r["input_sha256"] == {f:sha(case/f) for f in FILES}
        params = tags((case/"INCAR").read_text())
        assert params["NCORE"] == params["KPAR"] == "1" and params["ENCUT"]=="520"
        if r["mode"] == "relax":
            assert params["ISIF"]=="3" and params["IBRION"]=="2" and float(params["EDIFFG"])<0
            assert "Selective" not in (case/"POSCAR").read_text()
        elif r["source"]:
            verify_inputs(BASE/r["source"],case)
        if r["source"] in old:
            assert old[r["source"]] == (r["parent_group"],r["split_group"],r["split"])
    # Test the very same E/F/stress reader on real outputs. This CPU reference
    # has no GPU banner; check device initialization separately on the GPU log.
    syms = poscar_header(CONTROL/"POSCAR")
    steps,_ = outcar_steps(CONTROL/"OUTCAR",len(syms))
    _,symbols,frames = xml_steps(CONTROL/"vasprun.xml")
    assert len(steps)==len(frames)==1 and syms==symbols and steps[0]["ediff"]
    idx = [(0,0),(1,1),(2,2),(0,1),(1,2),(2,0)]
    df = max(abs(a-b) for x,y in zip(steps[0]["forces"],frames[0]["forces"]) for a,b in zip(x,y))
    ds = max(abs(frames[0]["stress"][i][j]-s) for (i,j),s in zip(idx,steps[0]["stress"]))
    assert df < 2e-5 and ds < 1e-3 and abs(steps[0]["toten"]-frames[0]["toten"])<2e-5
    banner = GPUS.search((GPU_EXAMPLE/"slurm-21013258.out").read_text()).group(0)
    receipt = dict(inputs_verified=len(rows), cpu_control_sha=sha(CONTROL/"vasprun.xml"),
                   cpu_control_steps=frames[0]["scf_steps"], previous_gpu_banner=banner,
                   cpu_control_max_force_difference=df, cpu_control_max_stress_difference_kbar=ds)
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
