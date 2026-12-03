"""Export the validation-locked fine-tuned model and verify its E/F/stress."""
import json
import os
from pathlib import Path
import tarfile

import numpy as np
from ase.io import read
from tensorpotential.calculator import TPCalculator
from backend import MODEL_NAME,SOURCE,calculator,native,predict,save,sha

def main():
    root=Path.cwd()
    lock=json.loads((root/"selection.json").read_text())
    name=lock["best_finetuned"]
    cp=root/"models"/name
    assert all(sha(cp/k)==v for k,v in lock["best_finetuned_hashes"].items())
    tp=native(cp/"checkpoint")
    output=root/"deployment"/f"{MODEL_NAME}-TiAlZr-{name}"
    output.parent.mkdir(parents=True,exist_ok=True)
    tp.save_model(exact_path=str(output),jit_compile=True)
    native_calc=calculator(native(cp/"checkpoint"))
    exported_calc=TPCalculator(str(output),enable_uq_if_available=False)
    aa=read("data/validation.extxyz",index=":")
    by_count={k:[] for k in (1,2,3)}
    for a in aa:
        by_count[len(set(a.get_chemical_symbols()))].append(a)
    checks=[]
    limits=np.array([5e-5,5e-4,2e-5])
    for group in by_count.values():
        if not group:
            continue
        a=group[0]
        e1,f1,s1=predict(native_calc,a)
        e2,f2,s2=predict(exported_calc,a)
        error=np.array([abs(e2-e1)/len(a),np.max(np.abs(f2-f1)),np.max(np.abs(s2-s1))])
        assert np.all(error<limits),error
        checks.append({"config_id":a.info["config_id"],"E_eV_atom":error[0],
                       "Fmax_eV_A":error[1],"stress_max_eV_A3":error[2]})
    report={"source_checkpoint":name,"checkpoint_hashes":lock["best_finetuned_hashes"],
            "validation_predictions":checks,"tolerances_E_F_S":limits.tolist(),
            "savedmodel_files":{str(p.relative_to(output)):sha(p) for p in sorted(output.rglob("*")) if p.is_file()},
            "umtp_path":str(output),"job":os.environ["SLURM_JOB_ID"],"status":"accepted"}
    save("deployment/verification.json",report)
    bundle=root/"deployment"/"Ti-Al-Zr-GRACE-finetuned.tar.gz"
    with tarfile.open(str(bundle)+".partial","w:gz",compresslevel=3) as arc:
        arc.add(output,arcname="saved_model")
        for p in cp.glob("checkpoint.*"):
            arc.add(p,arcname="checkpoint/"+p.name)
        arc.add(SOURCE/"model.yaml",arcname="checkpoint/model.yaml")
        arc.add("deployment/verification.json",arcname="verification.json")
        arc.add("selection.json",arcname="validation_selection.json")
    Path(str(bundle)+".partial").replace(bundle)
    report["bundle_sha256"]=sha(bundle)
    report["bundle_bytes"]=bundle.stat().st_size
    save("deployment/verification.json",report)

if __name__=="__main__":
    main()
