import os
import time
from importlib.metadata import version
import numpy as np
from ase.build import bulk
from backend import calculator, native, predict, save

def main():
    import tensorflow as tf
    tp=native()
    record={"job":os.environ.get("SLURM_JOB_ID"),"tensorflow":version("tensorflow"),
            "tensorpotential":version("tensorpotential"),"variable_shapes":{v.name:v.shape.as_list() for v in tp.model.trainable_variables},
            "gpus":[d.name for d in tf.config.list_physical_devices("GPU")],"examples":[]}
    a=bulk("Al","fcc",a=4.03,cubic=True).repeat((2,2,2))
    a[1].symbol="Ti"
    a[2].symbol="Zr"
    a.positions[0]+=[.03,.01,-.02]
    original=calculator()
    cal=calculator(tp)
    for label,n,m in (("trinary32",a,1),("trinary256",a.repeat((2,2,2)),8)):
        t=time.monotonic()
        e,f,s=predict(cal,n)
        elapsed=time.monotonic()-t
        er,fr,sr=predict(original,n)
        diff=[abs(e-er)/len(n),float(np.max(abs(f-fr))),float(np.max(abs(s-sr)))]
        record["examples"].append({"case":label,"n":len(n),"seconds":elapsed,"error_E_F_S":diff})
        save("probe-results.json",record)
        assert diff[0]<5e-5 and diff[1]<5e-4 and diff[2]<2e-5,diff
    record["passed"]=True
    save("probe-results.json",record)

if __name__=="__main__":
    main()
