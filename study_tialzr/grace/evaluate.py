"""Emit full predictions and DFT residuals for a single frozen split."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from ase.io import read
from backend import calculator, native, predict, save

def evaluate(args):
    atoms=read(str(args.data),index=":",format="extxyz")
    if args.shards>1:
        atoms=atoms[args.shard::args.shards]
    model=native(args.checkpoint)
    calc=calculator(model)
    target=Path(args.output)
    target.parent.mkdir(exist_ok=True,parents=True)
    temporary=Path(str(target)+".incomplete")
    with gzip.open(temporary,"wt",encoding="utf-8") as out:
        for i,a in enumerate(atoms):
            e,f,s=predict(calc,a)
            row={"config_id":a.info["config_id"],"species":a.get_chemical_symbols(),
                 "energy":e,"forces":f.tolist(),"stress":s.tolist(),
                 "reference_energy":float(a.get_potential_energy()),
                 "reference_forces":a.get_forces(apply_constraint=False).tolist(),
                 "reference_stress":a.get_stress(apply_constraint=False).tolist()}
            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            if i%20==0:
                print(i,len(atoms),row["config_id"],flush=True)
    temporary.replace(target)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--checkpoint")
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    evaluate(p.parse_args())
