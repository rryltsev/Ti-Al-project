"""Reproduce the solid starting cells and freeze the follow-up worklist locally."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
BASE = STUDY / "gpu_dft_20261204"
sys.path.insert(0, str(BASE))
import generate as g


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    original = json.loads((STUDY / "gpu_dft_20261205_normal60/manifest.json").read_text())
    known, sources = g.known_compositions()
    inventory = STUDY.parent / "audit/status_2026-12-01/structures.csv"
    rows = csv_rows(inventory)
    known.update(g.composition(tuple(int(r[e]) for e in g.ELEMENTS)) for r in rows if r["system"] == "Ti-Al-Zr")
    known.update(g.composition(tuple(r["counts"][e] for e in g.ELEMENTS)) for r in original["rows"])
    sources[inventory.name] = g.sha(inventory)
    sources["parent_manifest"] = g.sha(STUDY / "gpu_dft_20261205_normal60/manifest.json")
    g.HERE = HERE
    spec = []
    for r in csv_rows(BASE / "legacy_selection.csv"):
        if r["cohort"] == "reserve":
            spec.append(dict(id="reserve_" + r["directory"].split("/")[-1], source=r["directory"],
                             group=r["split_group"], split=r["split"], mode="spe", domain="liquid",
                             counts={e:int(r[e]) for e in g.ELEMENTS}, temperature_K=int(r["target_K"]),
                             purpose=r["purpose"]))
    prototypes = STUDY / "references/structures"
    def ref(name):
        path = prototypes / name
        return g.read_poscar(path), {"file": name, "sha256": g.sha(path)}
    hcp, hcp_ref = ref("mp-46.vasp")
    d019, d019_ref = ref("mp-1823.vasp")
    cubic = [(1,0,0),(0,1,0),(0,0,1)]
    bcc = (cubic, [(0,0,0),(.5,.5,.5)], ["Ti"]*2)
    l12 = (cubic, [(0,0,0),(0,.5,.5),(.5,0,.5),(.5,.5,0)], ["Ti"]+["Al"]*3)
    d022 = ([(1,0,0),(0,1,0),(0,0,2.18)],
            [(0,0,0),(.5,.5,.5),(0,0,.5),(.5,.5,0),(0,.5,.25),(.5,0,.25),(0,.5,.75),(.5,0,.75)],
            ["Ti"]*2+["Al"]*6)

    def solid(phase, template, provenance, reps, counts, split, ordered, purpose):
        if g.composition(counts) in known:
            raise ValueError(f"Already covered composition {counts}")
        group = "followup_bulk_" + "_".join(map(str, counts))
        formula = "".join(f"{e}{n}" for e,n in zip(g.ELEMENTS,counts))
        case = dict(id=phase+"_"+formula, group=group, split=split, domain="bulk_alloy", purpose=purpose)
        cell, xyz, parent = g.tile(*template, reps)
        v = sum(n*v for n,v in zip(counts,(17.37,16.47,23.53)))
        cell = [[x*(v/g.volume(cell))**(1/3) for x in axis] for axis in cell]
        sites = [i for i,el in enumerate(parent) if el=="Ti" or not ordered]
        assert len(parent)==sum(counts) and len(sites)==(counts[0]+counts[2] if ordered else sum(counts))
        pairs = g.distances(cell,xyz)
        symbols, stats = g.decorate(parent, sites, (counts[0],0,counts[2]) if ordered else counts,
                                    pairs, case["id"])
        case["provenance"] = dict(prototype=provenance, reps=reps, decoration=stats, fixed_Al_sublattice=ordered)
        spec.append(g.emit(case,cell,xyz,symbols,counts,pairs))

    for counts,split in [((24,6,24),"train"),((12,3,39),"train"),((23,16,15),"validation")]:
        for phase,template,origin in [("alpha_hcp",hcp,hcp_ref),("beta_bcc",bcc,"bcc conventional two-site cell")]:
            solid(phase,template,origin,(3,3,3),counts,split,False,"Matched hcp/bcc energy and volume")
    for counts in [(12,48,4),(5,48,11)]:
        for phase,template,reps in [("D022",d022,(2,2,2)),("L12",l12,(2,2,4))]:
            solid(phase,template,phase+" conventional cell",reps,counts,"train",True,
                  "Competing ordered Al3(Ti,Zr) structures at the same composition")
    for counts in [(45,16,3),(33,16,15)]:
        for phase,template,origin,reps,ordered in [("alpha2_D019",d019,d019_ref,(2,2,2),True),
                                                   ("alpha_hcp",hcp,hcp_ref,(4,4,2),False)]:
            solid(phase,template,origin,reps,counts,"train",ordered,"Ordered/disordered hcp energy and volume")
    for parent in ("gamma_L10_Ti29Al32Zr3","alpha2_D019_Ti43Al16Zr5"):
        prev = next(r for r in original["rows"] if r["id"]==parent)
        for mode, factor, tag in [("volume",.97,"vol097"),("volume",1.03,"vol103"),
                                  ("axial_ratio",.98,"ca098"),("axial_ratio",1.02,"ca102")]:
            spec.append(dict(id=parent+"_"+tag, source="", mode="spe", domain="strain", group=prev["group"],
                             split=prev["split"], parent_group=prev["parent_group"], counts=prev["counts"],
                             parent_relax=parent, strain_kind=mode, factor=factor,
                             purpose="Clamped-ion energy and stress around the accepted relaxed cell"))
    assert len(spec)==26 and len({r["id"] for r in spec})==26
    (HERE/"selection.json").write_text(json.dumps(dict(coverage_sha256=sources,rows=spec),indent=2)+"\n")


if __name__=="__main__":
    main()
