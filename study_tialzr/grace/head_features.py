"""Derivatives of structure energy w.r.t. the existing 64-weight linear readout.

Position/strain derivatives of these features provide projected force/stress
design rows. The fitted native model still returns analytic forces and stress.
"""
import hashlib
import os
import time
from pathlib import Path
import numpy as np
from ase.io import read
from ase.stress import voigt_6_to_full_3x3_stress
from backend import calculator, native, predict

ELEMENTS = ("Ti","Al","Zr")

def head_variables(tp):
    weights = [v for v in tp.model.trainable_variables if "LinMLPOut2ScalarTarget_MLP_layer1/" in v.name]
    shifts = [v for v in tp.model.trainable_variables if "tr_atomic_shift:" in v.name]
    assert len(weights)==len(shifts)==1 and tuple(weights[0].shape)==(64,1) and tuple(shifts[0].shape)==(89,1)
    return weights[0],shifts[0]

def feature_engine(tp,calc,first):
    import tensorflow as tf
    from tensorpotential import constants as C
    from tensorpotential.tpmodel import execute_instructions
    head,_ = head_variables(tp)
    calc.get_data(first)
    signature={key:tf.TensorSpec([None]+value.shape.as_list()[1:] if value.shape.rank else [], value.dtype)
               for key,value in calc.data.items()}
    @tf.function(input_signature=[signature], jit_compile=False)
    def energy_and_feature(inputs):
        data = dict(inputs)
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(head)
            execute_instructions(data,tp.model.instructions,training=False)
            n=data[C.N_ATOMS_BATCH_REAL]
            e=tf.reduce_sum(tf.cast(data[C.PREDICT_ATOMIC_ENERGY][:n],tf.float64))
        return e,tape.gradient(e,head)
    def get(a):
        calc.get_data(a)
        e,grad=energy_and_feature(calc.data)
        v=grad.numpy().ravel().astype(float)
        assert np.isfinite(v).all() and v.shape==(64,)
        return float(e.numpy()),v
    return get

def displace(a,u,step):
    b=a.copy()
    b.positions+=step*u
    return b

def strain(a,m,step):
    b=a.copy()
    b.set_cell(a.cell.array@(np.eye(3)+step*m),scale_atoms=True)
    return b

def build(a,calc,features,idx):
    cfg=a.info["config_id"]
    rnd=np.random.default_rng(int(hashlib.sha256(cfg.encode()).hexdigest()[:16],16))
    n=len(a)
    counts=np.array([a.get_chemical_symbols().count(s) for s in ELEMENTS])
    symbols=np.asarray(a.get_chemical_symbols())
    base_e,base_f,base_s=predict(calc,a)
    center_e,center_phi=features(a)
    assert abs(center_e-base_e)/n<5e-5,(cfg,center_e,base_e)
    dforce=a.get_forces(apply_constraint=False)-base_f
    dstress=voigt_6_to_full_3x3_stress(a.get_stress(apply_constraint=False)-base_s)
    x=[np.r_[center_phi/n,counts/n]]
    y=[(a.get_potential_energy()-base_e)/n]
    kinds=["E"]
    base_fd_error=[]
    # Real-atom, translation-free directions reduce redundant force constraints.
    directions=[np.ones(n,bool),np.ones(n,bool)]+[symbols==s for s in ELEMENTS if n>1 and np.any(symbols==s)]
    for mask in directions:
        u=np.zeros((n,3))
        u[mask]=rnd.normal(size=(mask.sum(),3))
        u-=u.mean(axis=0)
        norm=np.linalg.norm(u)
        if norm < 1e-8:
            continue
        h=.002
        ep,pp=features(displace(a,u,h))
        em,pm=features(displace(a,u,-h))
        x.append(np.r_[-(pp-pm)/(2*h*norm),np.zeros(3)])
        y.append(np.sum(u*dforce)/norm)
        kinds.append("F")
        base_fd_error.append(abs((ep-em)/(2*h*norm)+np.sum(u*base_f)/norm))
    # A hydrostatic and two general strain directions; full stresses used in validation.
    for j in range(3):
        if j==0:
            mat=np.eye(3)/np.sqrt(3)
        else:
            mat=rnd.normal(size=(3,3))
            mat=(mat+mat.T)/2
            mat-=np.eye(3)*np.trace(mat)/3
            mat/=np.linalg.norm(mat)
        h=.0008
        ep,pp=features(strain(a,mat,h))
        em,pm=features(strain(a,mat,-h))
        v=a.get_volume()
        x.append(np.r_[(pp-pm)/(2*h*v),np.zeros(3)])
        y.append(np.sum(mat*dstress))
        kinds.append("S")
    return np.asarray(x), np.asarray(y),kinds, max(base_fd_error or [0.])

def main():
    shard=int(os.environ.get("SLURM_ARRAY_TASK_ID",0))
    nshard=int(os.environ.get("FEATURE_SHARDS",8))
    aa=read("data/train.extxyz",index=":")
    tp=native()
    calc=calculator(tp)
    features=feature_engine(tp,calc,aa[shard])
    out=Path("features")
    out.mkdir(exist_ok=True)
    start=time.monotonic()
    for i in range(shard,len(aa),nshard):
        a=aa[i]
        f=out/f"{i:05d}.npz"
        if f.exists():
            continue
        x,y,kinds,fd=build(a,calc,features,i)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        # Save the source identity and check it again immediately before fitting.
        tmp=out/f"{i:05d}.tmp.npz"
        np.savez_compressed(tmp,config_id=a.info["config_id"],design=x,target=y,kind=kinds,fd_error=fd)
        tmp.replace(f)
        print("feature",i,len(a),"seconds",round(time.monotonic()-start,1),"fd_check",fd,flush=True)
if __name__=="__main__":
    main()
