import base64
import collections
import hashlib
import io
import json
import pathlib
import xml.etree.ElementTree as ET
from ase import Atoms, units
import h5py
import numpy as np

root = pathlib.Path("/home/u2626/_scratch2/sacred_anchor_dataset/dft_pipline_stage/dft_calculations_fast")


def parse_h5(data, step):
    with h5py.File(io.BytesIO(data), "r") as f:
        p = f["input/poscar"]
        dyn = f["intermediate/ion_dynamics"]
        symbols = np.repeat([b.decode().split("_")[0] for b in p["ion_types"][()]], p["number_ion_types"][()]).tolist()
        tags = [b.decode() for b in dyn["energies_tags"][()]]
        ener = dyn["energies"][step]
        return dict(symbols=symbols,cell=dyn["lattice_vectors"][step]*dyn["scale"][()],pos=dyn["position_ions"][step],
                    forces=dyn["forces"][step],raw_stress=dyn["stress"][step],toten=float(ener[tags.index("free energy    TOTEN")]),
                    e0=float(ener[tags.index("energy(sigma->0)")]))


def parse_xml(data, step):
    index = 0
    for _,e in ET.iterparse(io.BytesIO(data),events=("end",)):
        if e.tag=="atominfo":
            symbols = [x.text.strip() for x in e.findall("./array[@name='atoms']/set/rc/c[1]")]
        if e.tag!="calculation":continue
        if index == step:
            def table(path):
                return np.array([list(map(float,x.text.split())) for x in e.findall(path)])
            return dict(symbols=symbols,cell=table("./structure/crystal/varray[@name='basis']/v"),
                        pos=table("./structure/varray[@name='positions']/v"),forces=table("./varray[@name='forces']/v"),
                        raw_stress=table("./varray[@name='stress']/v"),
                        toten=float(e.find("./energy/i[@name='e_fr_energy']").text),
                        e0=float(e.find("./energy/i[@name='e_0_energy']").text))
        index+=1
    raise RuntimeError("No complete XML calculation at requested index")


def num(val):
    return format(float(val), ".17g")


def series(values):
    return " ".join(num(v) for v in np.asarray(values).ravel())


def geometry_hash(d):
    lat = np.rint(d["cell"]*1e7).astype("<i8")
    frac = np.rint(d["pos"]*1e7).astype("<i8")%10000000
    sites = np.column_stack((Atoms(d["symbols"]).numbers,frac))
    return hashlib.sha256(lat.tobytes()+sites[np.lexsort(sites[:,::-1].T)].astype("<i8").tobytes()).hexdigest()


def render(row, d):
    # The standard ASE VASP XML reader takes upper-triangular components in
    # xx, yy, zz, yz, xz, xy order. Preserve the full original tensor as well.
    tensor = -0.1 * units.GPa * d["raw_stress"]
    xx,yy,zz,yz,xz,xy = tensor.flat[[0,4,8,5,2,1]]
    d["stress"] = np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])
    d["cartesian"] = d["pos"] @ d["cell"]
    for x in ("cell","pos","forces","raw_stress","toten","e0","stress","cartesian"):
        assert np.isfinite(d[x]).all(), (row["directory"],x)
    N = len(d["symbols"])
    assert d["cell"].shape==d["stress"].shape==(3,3) and d["cartesian"].shape==d["forces"].shape==(N,3)
    counts=collections.Counter(d["symbols"])
    assert all(counts[k]==int(row[k]) for k in ("Ti","Al","Zr","Si"))
    assert abs(d["toten"]-row["toten_eV"])<1e-8 and abs(d["e0"]-row["E_sigma0_eV"])<1e-8
    assert abs(np.linalg.det(d["cell"])-row["V_A3"])<1e-7
    assert abs(np.linalg.norm(d["forces"],axis=1).max()-row["Fmax_eV_A"])<1e-8
    geom = geometry_hash(d)
    assert geom == row["core_geometry_sha256"]
    provenance = {
        "config_id":row["directory"]+"@"+geom[:16], "source_directory":row["directory"],
        "source_relative":row["core_source"],
        "source_step_1based":int(row["core_step_1based"]), "source_sha256":row["core_source_sha256"],
        "geometry_sha256":geom, "domain":row["domain"], "topology":row["topology"],
        "parent_group":row["parent_group"], "source_stage":row["core_stage"]}
    metadata = " ".join(k+"="+json.dumps(v,ensure_ascii=True) for k,v in provenance.items())
    header = ('Lattice="'+series(d["cell"])+'" Properties=species:S:1:pos:R:3:forces:R:3 pbc="T T T" '+
              'energy='+num(d["toten"])+' free_energy='+num(d["toten"])+' E_sigma0_eV='+num(d["e0"])+
              ' stress="'+series(d["stress"].T)+'" vasp_stress_kbar_rowmajor="'+series(d["raw_stress"])+'" '+ metadata)
    lines = [str(N),header]
    for s,p,f in zip(d["symbols"],d["cartesian"],d["forces"]):
        lines.append(s+" "+series(p)+" "+series(f))
    return "\n".join(lines)+"\n"


