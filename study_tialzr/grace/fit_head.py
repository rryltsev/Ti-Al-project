"""Fit native GRACE head parameters on training-only energy and projected derivatives."""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from ase.io import read
from backend import CHECKPOINT_HASHES, calculator, native, save, sha
from head_features import ELEMENTS, head_variables, feature_engine, build

CANDIDATES = {"ridge001":.01,"ridge1":1.,"ridge100":100.}

def main():
    aa=read("data/train.extxyz",index=":")
    xs,ys=[],[]
    energy_rows,energy_targets=[],[]
    finite_diff=[]
    scales={"E":.02,"F":.1,"S":.005}  # eV/atom, eV/A, eV/A^3
    for i,a in enumerate(aa):
        with np.load(Path("features")/f"{i:05d}.npz",allow_pickle=False) as d:
            assert str(d["config_id"])==a.info["config_id"]
            x,y,kinds=d["design"],d["target"],d["kind"]
            assert x.shape==(len(y),67) and np.isfinite(x).all() and np.isfinite(y).all()
            energy_rows.append(x[0,-3:])
            energy_targets.append(y[0])
            finite_diff.append(float(d["fd_error"]))
            # Equal weight per structure for each observable, across its projections.
            for kind,scale in scales.items():
                ix=kinds==kind
                if not ix.any():
                    continue
                fac=1/(np.sqrt(len(aa)*ix.sum())*scale)
                xs.append(x[ix]*fac)
                ys.append(y[ix]*fac)
    x=np.vstack(xs)
    y=np.hstack(ys)
    assert np.linalg.matrix_rank(energy_rows)==3
    aligned=np.linalg.lstsq(energy_rows,energy_targets,rcond=None)[0]
    tp=native()
    calc=calculator(tp)
    head,shift=head_variables(tp)
    h0=head.numpy().copy()
    s0=shift.numpy().copy()
    species_index=np.asarray([calc.element_map[s] for s in ELEMENTS],dtype=int)
    diag=np.diag(np.r_[np.ones(64),np.zeros(3)])
    metadata={"method":"Readout-only linear ridge correction in the 64 native output weights and 3 species shifts. Per-structure equal observable weight; energy per atom, random force and strain projections. E/weight derivatives analytic; positional and strain derivatives via central differences. No optimizer updates to the encoder.",
              "training_structures":len(aa),"design_rows":len(y),"unregularized_rank":int(np.linalg.matrix_rank(x)),
              "scales":scales,"train_only_pretrained_energy_offsets":dict(zip(ELEMENTS,aligned.tolist())),
              "source_sha256":CHECKPOINT_HASHES,"training_file_sha256":sha("data/train.extxyz"),
              "max_projected_baseline_force_fd_discrepancy":float(max(finite_diff)),
              "p95_projected_baseline_force_fd_discrepancy":float(np.quantile(finite_diff,.95)),
              "candidates":{}}
    for name,alpha in CANDIDATES.items():
        delta=np.linalg.solve(x.T@x+alpha*diag,x.T@y)
        assert np.isfinite(delta).all() and np.linalg.norm(delta[:64])>0
        head.assign(h0+delta[:64,None].astype(h0.dtype))
        s=s0.copy()
        s[species_index,0]+=delta[64:]
        shift.assign(s)
        folder=Path("models")/name
        folder.mkdir(parents=True,exist_ok=True)
        tf.train.Checkpoint(model=tp.model).write(str(folder/"checkpoint"))
        metadata["candidates"][name]={"ridge":alpha,"head_delta":delta[:64].tolist(),
            "shift_delta":dict(zip(ELEMENTS,delta[64:].tolist())),
            "head_delta_L2":float(np.linalg.norm(delta[:64])),
            "hashes":{p.name:sha(p) for p in folder.glob("checkpoint.*")}}
        if name=="ridge1":
            index=next(i for i,a in enumerate(aa) if set(a.get_chemical_symbols())==set(ELEMENTS))
            a=aa[index]
            raw=np.load(Path("features")/f"{index:05d}.npz",allow_pickle=False)
            x0,y0,kinds=raw["design"],raw["target"],raw["kind"]
            _,y_new,_,_=build(a,calc,feature_engine(tp,calc,a),index)
            errors=np.abs((y0-y_new)-x0@delta)
            limits={"E":1e-4,"F":.002,"S":5e-5}
            maxerr={k:float(np.max(errors[kinds==k])) for k in limits}
            assert all(maxerr[k]<limits[k] for k in limits),(maxerr,limits)
            metadata["native_readout_response_check"]={"configuration":a.info["config_id"],
                 "candidate":name,"max_errors":maxerr,"limits":limits}
    save("training.json",metadata)
if __name__=="__main__":
    main()
