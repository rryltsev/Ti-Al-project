"""Reproduce the pilot's E/F/S scoring for four families on the exact frozen inputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from ase.io import iread

from overlap import JOINT, OUT, STUDY, rows

sys.path.insert(0,str(STUDY/"analysis"))
import score_predictions as pilot

VARIANTS = ("pretrained","finetuned")
BRANCHES = {"DPA4-Air":("air","dpa4_air"),"DPA4C-Air":("cair","dpa4c_air")}


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    indexed = {r["config_id"]:r for r in records}
    assert len(indexed)==len(records)
    return indexed


def verify_file(path, root, model, relative):
    for name in ("receipt.json",model+"-recovery.json"):
        receipt_path=root/name
        if receipt_path.is_file():
            receipt=json.loads(receipt_path.read_bytes())
            if relative in receipt["files"]:
                assert pilot.file_hash(path)==receipt["files"][relative]
                return
            warmup=receipt.get("source_warmup")
            if warmup and relative==model+"-warmup.json":
                assert Path(warmup["path"]).name==relative and pilot.file_hash(path)==warmup["sha256"]
                return
    raise ValueError(f"Missing checksum for {path}")


def put(path,record):
    (OUT/path).write_text(json.dumps(record,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def write_tables(scores):
    indexed={(r["split"],r["group"],r["family"],r["model"]):r for r in scores}
    with_lora=any(r["model"]=="lora16" for r in scores)
    panels=[
        ("Основной тест, 91 структура","test","all"),
        ("Тройные Ti–Al–Zr дефекты, 6 структур","test","strict_ternary"),
        ("Дополнительные чистые и бинарные структуры, 83 структуры","test","stage83_disjoint_from_joint_test"),
        ("Внешний тест Ti–Al, 49 структур","legacy_test","all"),
        ("Внешние жидкости Ti–Al, 24 структуры","legacy_test","legacy_liquid"),
    ]
    lines=["# Сопоставление моделей на фиксированных DFT-панелях","",
           "Каждая ячейка показывает исходное и дообученное состояние одной архитектуры. "
           "Для энергий приведена MAE в мэВ/атом, для сил — компонентная RMSE в эВ/Å, "
           "для напряжений — RMSE шести компонент в ГПа. Энергия с OLS учитывает три сдвига "
           "по элементам, независимо подобранные для каждого состояния на одном train из 332 структур.",""]
    if with_lora:
        lines.extend(["В строке DPA4-Air значения приведены в порядке исходная модель → полное дообучение → LoRA ранга 16.",""])
    metrics=[("E_raw_MAE_meV_atom",2),("E_OLS_MAE_meV_atom",2),("F_RMSE_eV_A",5),
             ("F_parent_balanced_RMSE_eV_A",5),("ZrF_RMSE_eV_A",5),("S_RMSE_GPa",3)]
    for title,split,group in panels:
        with_zr=group in ("all","strict_ternary") and split=="test"
        chosen=[(k,n) for k,n in metrics if with_zr or not k.startswith("ZrF")]
        labels=["Модель","E","E с OLS","Силы","Силы по группам"]+(["Силы на Zr"] if with_zr else [])+["Напряжения"]
        lines.extend(["## "+title,"","| "+" | ".join(labels)+" |",
                      "|---|"+"---:|"*(len(labels)-1)])
        for family,name in (("DPA4-Air","DPA4-Air"),("DPA4C-Air","DPA4C-Air"),
                            ("DPA4","DPA4-Neo"),("GRACE","GRACE-2L")):
            vals=[]
            for metric,digits in chosen:
                cells=[]
                for model in ((*VARIANTS,"lora16") if family=="DPA4-Air" and with_lora else VARIANTS):
                    row=indexed.get((split,group,family,model))
                    cells.append(format(float(row[metric]),f".{digits}f").replace(".",",") if row else "ожидается")
                vals.append(" → ".join(cells))
            lines.append("| "+" | ".join([name,*vals])+" |")
        lines.append("")
    lines.append("Все значения с полной точностью доступны по группам, родителям и исходным каталогам. "
                 "[Полные метрики](scores.csv) · [Дополнительные срезы](comparison.csv) · "
                 "[Изменения по родительским группам](paired_parents.csv)")
    (OUT/"tables.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def same_atoms(a,b):
    """Map pilot indices to joint test indices by chemistry and periodic coordinates."""
    assert np.allclose(a.cell.array,b.cell.array,rtol=0,atol=2e-6)
    x,y=a.get_scaled_positions(),b.get_scaled_positions()
    diff=x[:,None,:]-y[None,:,:]
    diff-=np.rint(diff)
    distances=np.linalg.norm(diff @ a.cell.array,axis=-1)
    distances[np.asarray(a.numbers)[:,None]!=np.asarray(b.numbers)[None,:]]=np.inf
    order=distances.argmin(axis=1)
    assert len(set(order))==len(order) and np.max(distances[np.arange(len(a)),order])<2e-6
    return order


def verify_replicas(available):
    old={a.info["config_id"]:a for a in iread(STUDY/"data/test.extxyz")
         if set(a.get_chemical_symbols())=={"Ti","Al","Zr"}}
    joint={a.info["config_id"]:a for a in iread(JOINT/"data/test.extxyz")}
    assert len(old)==6
    maps={cid:same_atoms(a,joint["dec/"+cid]) for cid,a in old.items()}
    output={}
    metrics=["E_eV_atom","F_max_component_eV_A","stress_max_component_eV_A3"]
    for family,(external,prior) in BRANCHES.items():
        output[family]={}
        for model in (*VARIANTS,"lora16"):
            if (family,model) not in available:
                continue
            is_lora=model=="lora16"
            train_tag="finetuned" if is_lora else model
            p = OUT.parent/("air_lora16" if is_lora else external)/"collected"
            train = JOINT/("lora16_air" if is_lora else prior)/"collected"
            pn = f"{model}-test.jsonl"
            jn = f"results/{train_tag}-test.jsonl"
            pp,jp=p/pn,train/jn
            for file,root,name in ((pp,p,pn),(jp,train,jn)):
                verify_file(file,root,model,name)
            prev_path=train/"results"/(train_tag+"-acceptance.json")
            verify_file(prev_path,train,model,"results/"+prev_path.name)
            prev = json.loads(prev_path.read_bytes())
            tag = "-warmup.json" if family=="DPA4-Air" else "-receipt.json"
            rerun_path=p/(model+tag)
            verify_file(rerun_path,p,model,rerun_path.name)
            rerun = json.loads(rerun_path.read_bytes())
            assert prev["passed"]
            if family=="DPA4-Air":
                assert rerun["passed"] and rerun["source_sha256"]==prev["source_sha256"]
            else:
                assert rerun["acceptance_sha256"]==pilot.file_hash(prev_path)
            if prev["model_sha256"]!=rerun["model_sha256"]:
                assert family=="DPA4-Air" and rerun["model_target"]=="cpu" and rerun["freeze_triton_level"]==2
                assert rerun["original_gpu_export"]==prev["model_sha256"] and rerun["limits"]==prev["limits"]
            old_pred, joint_pred = jsonl(pp),jsonl(jp)
            records=[]
            for cid,a in old.items():
                x,y=old_pred[cid],joint_pred["dec/"+cid]
                order=maps[cid]
                dE=abs(x["energy_eV"]-y["energy_eV"])/len(a)
                df=np.array(x["forces_eV_A"])-np.array(y["forces_eV_A"])[order]
                ds=np.array(x["stress_eV_A3"])-y["stress_eV_A3"]
                measured=[dE,float(abs(df).max()),float(abs(ds).max())]
                records.append(dict(config_id=cid,**dict(zip(metrics,measured))))
            maxima={key:max(r[key] for r in records) for key in metrics}
            assert all(maxima[k]<=lim for k,lim in zip(metrics,[1e-5,2e-4,1e-6])),(family,model,maxima)
            output[family][model]=dict(model_sha256=rerun["model_sha256"],joint_model_sha256=prev["model_sha256"],
                                      maxima=maxima,frames=records)
    put("six_replica_equivalence.json",output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available",action="store_true",help="Publish verified complete model states received so far.")
    parser.add_argument("--with-lora",action="store_true",help="Include the separately accepted rank-16 DPA4-Air candidate.")
    options=parser.parse_args()
    original = STUDY/"analysis/prediction_scores/protocol.json"
    archive = json.loads(original.read_text(encoding="utf-8"))
    args = [sys.executable,"-B",str(STUDY/"analysis/score_predictions.py"),
            "--data-dir",str(STUDY/"data"),"--out",str(OUT)]
    for split,digest in archive["labels_sha256"].items():
        assert pilot.file_hash(STUDY/"data"/(split+".extxyz"))==digest
    for r in archive["prediction_files"]:
        normalized=r["path"].replace(chr(92),"/")
        path=STUDY/normalized.split("/study_tialzr/")[-1]
        assert pilot.file_hash(path)==r["sha256"]
        args.extend(["--pred",r["family"],r["model"],r["split"],str(path)])
    available=[]
    for family,(external,prior) in BRANCHES.items():
        p=OUT.parent/external/"collected"
        variants=(*VARIANTS,"lora16") if options.with_lora and family=="DPA4-Air" else VARIANTS
        for model in variants:
            p=OUT.parent/("air_lora16" if model=="lora16" else external)/"collected"
            if options.available and not all((p/f"{model}-{s}.jsonl").is_file() for s in pilot.SPLITS):
                continue
            for split in pilot.SPLITS:
                name=f"{model}-{split}.jsonl"
                path=p/name
                verify_file(path,p,model,name)
                args.extend(["--pred",family,model,split,str(path)])
            available.append((family,model))
    verify_replicas(available)
    subprocess.run(args,check=True)
    # Keep output portable; all prediction files are contained in the preserved study.
    protocol=json.loads((OUT/"protocol.json").read_text())
    for r in protocol["prediction_files"]:
        r["path"]=Path(r["path"]).relative_to(STUDY).as_posix()
    protocol["path_base"]="study_tialzr"
    protocol["original_score_predictions_sha256"]=pilot.file_hash(STUDY/"analysis/score_predictions.py")
    protocol["complete"]=len(available)==4+int(options.with_lora)
    protocol["includes_lora16"]=("DPA4-Air","lora16") in available
    protocol["verified_joint_states"]=[list(key) for key in available]
    put("protocol.json",protocol)
    # Require reproduction of every archived GRACE and Neo scalar before cross-family comparison.
    key=("family","model","split","group_type","group")
    get_id=lambda r:tuple(r[k] for k in key)
    all_rows=rows(OUT/"scores.csv")
    present={get_id(r):r for r in all_rows if r["family"] in ("GRACE","DPA4")}
    archived=rows(STUDY/"analysis/prediction_scores/scores.csv")
    assert len(archived)==len(present)
    max_delta=0
    compared=0
    for ref in archived:
        actual=present[get_id(ref)]
        for k,v in ref.items():
            if k in key or not v:
                assert actual[k]==v
                continue
            delta=abs(float(actual[k])-float(v))
            assert delta<=1e-8, (get_id(ref),k,delta)
            max_delta=max(max_delta,delta);compared+=1
    summary = [r for r in all_rows if r["group_type"]=="cohort" and
               ((r["split"]=="test" and r["group"] in ("all","strict_ternary","stage_control_bcc"))
                or (r["split"]=="legacy_test" and r["group"] in ("all","legacy_liquid","legacy_hcp","legacy_bcc","legacy_gamma"))
                or (r["split"]=="validation" and r["group"]=="strict_ternary"))]
    # Evaluate genuinely additional stage families as distinct from the six exact joint-test repeats.
    refs = pilot.reference_frames(STUDY/"data/test.extxyz")
    independent = [r["config_id"] for r in rows(OUT/"overlap.csv") if r["pilot_split"]=="test"
                   and not any(r["joint_test_"+k] for k in ("id","geometry","near","source","parent"))]
    assert len(independent)==83 and not any(refs[c]["counts"][2] for c in independent)
    for item in protocol["offsets"]:
        family,model=item["family"],item["model"]
        shifts=np.array([item["add_eV_per_element_atom"][el] for el in pilot.ELEMENTS])
        paths=[STUDY/r["path"] for r in protocol["prediction_files"]
               if (r["family"],r["model"],r["split"])==(family,model,"test")]
        error=pilot.residuals(refs,paths)
        for cid,ref in refs.items():
            counts=ref["counts"]
            error[cid]["E_shifted"]=error[cid]["E"] + 1000*(counts@shifts)/sum(counts)
        summary.append(dict(family=family,model=model,split="test",group_type="cohort",
                            group="stage83_disjoint_from_joint_test",**pilot.aggregate(independent,refs,error)))
    pilot.write_csv(OUT/"comparison.csv",summary,summary[0].keys())
    write_tables(summary)
    criterion={}
    for family in ("DPA4","GRACE",*BRANCHES):
        criterion[family]={r["model"]:float(r["F_parent_balanced_RMSE_eV_A"]) for r in summary
                           if r["family"]==family and r["split"]=="validation"}
    put("reproduction.json",dict(archived_score_rows=len(archived),checked_numeric_cells=compared,
                                 max_absolute_delta=max_delta,old_validation_metric_eV_A=criterion))


if __name__ == "__main__":
    main()
