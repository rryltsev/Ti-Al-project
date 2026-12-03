"""One native Adam epoch on train only, including the second-layer ACE products."""
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorpotential import TensorPotential
from tensorpotential.cli import gracemaker
from tensorpotential.cli.train import get_dataset_num_batches

from backend import CHECKPOINT_HASHES, SOURCE, calculator, native, save, sha, verify_source
from head_features import ELEMENTS, head_variables

ROOT=Path.cwd().resolve()
class Finished(Exception):
    pass

def alignment():
    rows=[]
    for path in sorted((ROOT/"predictions/pretrained").glob("train-*.jsonl.gz")):
        with gzip.open(path,"rt") as f:
            rows.extend(json.loads(line) for line in f)
    assert len(rows)==len({r["config_id"] for r in rows})==332
    x=np.array([[r["species"].count(s)/len(r["species"]) for s in ELEMENTS] for r in rows])
    y=np.array([(r["reference_energy"]-r["energy"])/len(r["species"]) for r in rows])
    assert np.linalg.matrix_rank(x)==3
    return np.linalg.lstsq(x,y,rcond=None)[0]

def main():
    verify_source()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    work=ROOT/"encoder"
    work.mkdir(exist_ok=True)
    os.chdir(work)
    model=native()
    shifts=alignment()
    _,s=head_variables(model)
    s0=s.numpy().copy()
    emap=calculator(model).element_map
    for element,delta in zip(ELEMENTS,shifts):
        s0[emap[element],0]+=delta
    s.assign(s0)
    aligned=work/"aligned"
    aligned.mkdir(exist_ok=True)
    prefix=str(aligned/"checkpoint")
    tf.train.Checkpoint(model=model.model).write(prefix)
    del model
    mask=["I2/reducing_","LinMLPOut2ScalarTarget_MLP_layer","tr_atomic_shift"]
    cfg={"seed":20261201,"cutoff":6,"data":{"filename":str(ROOT/"data/train.extxyz"),
         "max_workers":1,"stress_units":"eV/A3","reference_energy":0,"save_dataset":False},
         "potential":{"filename":str(SOURCE/"model.yaml"),"checkpoint_name":prefix,
         "param_dtype":"float32","reduce_elements":False},
         "fit":{"loss":{"energy":{"weight":16,"type":"huber","delta":.01},
                        "forces":{"weight":32,"type":"huber","delta":.01},
                        "stress":{"weight":128,"type":"huber","delta":.01}},
              "maxiter":1,"trainable_variable_names":mask,"optimizer":"Adam",
              "opt_params":{"learning_rate":1e-4,"use_ema":False,"clipnorm":1.},
              "scheduler_params":{},
              "compute_convex_hull":False,"batch_size":1,"test_batch_size":1,
              "jit_compile":False,"eval_init_stats":False,"reset_epoch_and_step":True,
              "reset_optimizer":True,"train_max_n_buckets":10,"checkpoint_freq":1,"train_shuffle":True}}
    save("input.yaml",cfg)
    original_load=TensorPotential.load_checkpoint
    def load(self,checkpoint_name=None,**kwargs):
        assert Path(checkpoint_name).resolve()==Path(prefix)
        original_load(self,checkpoint_name=prefix,model_only=True,expect_partial=True,assert_existing_objects_matched=True)
    TensorPotential.load_checkpoint=load
    original_train=gracemaker.train_adam
    def train(tp,**kwargs):
        steps=get_dataset_num_batches(kwargs["train_ds"])
        assert steps==332,steps
        variables=tp.model.variables_to_train
        initial={v.name:tf.reduce_sum(tf.cast(v,tf.float64)).numpy().item() for v in variables}
        assert all(any(m in v.name for m in mask) for v in variables)
        assert any("I2/reducing_" in v.name for v in variables)
        start=time.monotonic()
        original_step=tp.distributed_train_step
        def step(batch):
            out=original_step(batch)
            i=int(tp.optimizer.iterations.numpy())
            if i<=2 or i%25==0 or i==steps:
                for a in tf.nest.flatten(out):
                    assert np.isfinite(a.numpy()).all()
                save("progress.json",{"steps":i,"seconds":time.monotonic()-start})
                print("Adam",i,steps,"seconds",time.monotonic()-start,flush=True)
            return out
        tp.distributed_train_step=step
        original_train(tp,**kwargs)
        assert int(tp.optimizer.iterations.numpy())==steps
        changed=[v.name for v in variables if initial[v.name]!=tf.reduce_sum(tf.cast(v,tf.float64)).numpy().item()]
        assert any("I2/reducing_" in name for name in changed)
        folder=ROOT/"models/encoder"
        folder.mkdir(parents=True,exist_ok=True)
        tf.train.Checkpoint(model=tp.model).write(str(folder/"checkpoint"))
        save(ROOT/"encoder-training.json",{"training_file_sha256":sha(ROOT/"data/train.extxyz"),
             "source_sha256":CHECKPOINT_HASHES,"n_training_structures":332,"steps":steps,
             "elapsed_s":time.monotonic()-start,"trainable_parameters":sum(int(np.prod(v.shape)) for v in variables),
             "changed_variables":changed,"train_only_offset":dict(zip(ELEMENTS,shifts.tolist())),
             "hashes":{x.name:sha(x) for x in folder.glob("checkpoint.*")}})
        raise Finished()
    gracemaker.train_adam=train
    try:
        gracemaker.main(["input.yaml"])
    except Finished:
        return
    raise RuntimeError("Incomplete native Adam run")

if __name__=="__main__":
    main()
