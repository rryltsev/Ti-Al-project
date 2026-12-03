from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
import csv,gzip,io,hashlib,json,shlex
import numpy as np

base=Path('study_tialzr/analysis/fm_pair_panel')
old=base/'refs/legacy_fast_202610'
def records(text):
    for line in text:
        n=int(line)
        h=dict(z.split('=',1) for z in shlex.split(next(text)) if '=' in z)
        atoms=[next(text).split() for _ in range(n)]
        yield h,tuple(a[0] for a in atoms),np.asarray([a[1:] for a in atoms],dtype=float)
def lattice(h):
    return np.array(h['Lattice'].split(),dtype=float).reshape(3,3)
def reorder(h,y,rh,ry,els,rels):
    cell=lattice(h)
    if sorted(els)!=sorted(rels) or np.max(np.abs(cell-lattice(rh)))>2.e-6:return None
    inv=np.linalg.inv(cell)
    def per(diff):
        frac=diff@inv
        return np.linalg.norm((frac-np.rint(frac))@cell,axis=-1)
    if els==rels and max(per(y[:,:3]-ry[:,:3]))<2.e-6:return np.arange(len(els))
    idx=[]
    for elem in set(els):
        ai=np.where(np.array(els)==elem)[0]
        aj=np.where(np.array(rels)==elem)[0]
        dist=per(y[ai,None,:3]-ry[None,aj,:3]);j=np.argmin(dist,axis=1)
        if np.max(dist[np.arange(len(ai)),j])>=2.e-6 or len(set(j))!=len(j):return None
        idx.extend(zip(ai,aj[j]))
    return np.array([j for _,j in sorted(idx)])
refs=defaultdict(list)
with gzip.open('study_tialzr/data/stage_all.extxyz.gz','rt') as f:
    for h,el,ar in records(f):refs[h['source_directory']].append((h,el,ar))
with ZipFile('audit/status_2026-12-01/pilot_datasets.zip') as z:
    with io.TextIOWrapper(z.open('Ti-Al-Si.extxyz')) as f:
        for h,el,ar in records(f):
            if 'Si' in el:refs[h['config_id']].append((h,el,ar))
for file in (base/'refs/si_zr_core17.extxyz',base/'refs/new_complete_20261203_1150.extxyz'):
    with file.open() as f:
        for h,el,ar in records(f):refs[h['source_directory']].append((h,el,ar))
with (base/'si/unlabelled10.extxyz').open() as f:
    targets={h['config_id']:(h,el,ar) for h,el,ar in records(f)}
model={r['config_id']:r for r in map(json.loads,(base/'grace_run/unlabelled10.jsonl').open())}
dftaudit={(r['category']+'/'+r['structure']):r for r in csv.DictReader((old/'dft_analysis_step2.csv').open(),delimiter=';')}
print('audit',Counter(r['status'] for r in dftaudit.values()))
stats=[];sel=[];counts=Counter();chem=Counter(); unique_src=defaultdict(set); six=[]
with gzip.open(old/'fast_dataset_log.extxyz.gz','rt') as f:
    for h,el,ar in records(f):
        key=h['domain']+'/'+h['source']
        label=float(h['energy'])
        S=np.array(h['stress'].split(),dtype=float).reshape(3,3)
        d=dftaudit.get(key,{})
        counts[(d.get('status','no_audit'),d.get('stress_ok','?'),d.get('last_frame_broken','?'))]+=1
        cl='-'.join(sorted(set(el)));chem[cl]+=1;unique_src[cl].add(key)
        if key in targets:
            rh,rel,ra=targets[key]
            reorder_idx=reorder(rh,ra,h,ar,rel,el)
            if reorder_idx is not None:
                perm=ar[reorder_idx]
                pred=model[key]
                force_rmse=float(np.sqrt(np.mean((perm[:,3:]-np.array(pred['forces_eV_A']))**2)))
                maxr=float(np.sqrt(np.mean((perm[:,3:]-np.array(pred['forces_eV_A']))**2,axis=1)).max())
                sel.append(key)
                six.append((key,h,perm,rh,rel,d,force_rmse,maxr,len(el),label))
        for rh,rel,ra in refs.get(key,()):
            ix=reorder(rh,ra,h,ar,rel,el)
            if ix is None:continue
            e0_label=float(rh['E_sigma0_eV']); ef_label=float(rh['energy'])
            stats.append((key,cl,len(el),(label-e0_label)/len(el),(label-ef_label)/len(el),float(np.sqrt(np.mean((ra[:,3:]-ar[ix,3:])**2))),float(np.max(abs(np.array(rh['stress'].split(),dtype=float)-S.ravel()))),h.get('step'),d.get('status'),rh['geometry_sha256']))
            break
print('states',counts,'chemistry',[(k,chem[k],len(v)) for k,v in unique_src.items()])
print('common count',len(stats),len(set(r[0] for r in stats)))
print('summary quantiles',np.quantile(abs(np.array([[r[i] for i in (3,4,5,6)] for r in stats],dtype=float)),[0,.5,.9,.95,1],axis=0))
print('example largest',sorted([(abs(r[5]),r[0]) for r in stats],reverse=True)[:3])
for cut in [1.e-4,.001,.01,.05]:print('F RMSE under',cut,sum(r[5]<=cut for r in stats))
with (old/'overlap_vs_primary.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['directory','elements','natoms','dE_vs_sigma0_eV_atom','dE_vs_TOTEN_eV_atom','F_component_RMSE_eV_A','stress_max_abs_diff_eV_A3','legacy_step','October_Status','primary_geometry_sha256']);w.writerows(stats)
print('selected',sel)
assert len(six)==len(set(sel))==6
with (old/'six_geometry_matched.extxyz').open('w',encoding='utf-8',newline='\n') as f:
 for key,h,ordered,rh,rel,d,rm,maxr,n,e in six:
    f.write(str(n)+'\n')
    f.write('Lattice="'+rh['Lattice']+'" Properties=species:S:1:pos:R:3:forces:R:3 pbc="T T T" config_id='+json.dumps(key)+' geometry_sha256="'+rh['geometry_sha256']+'" energy='+h['energy']+' stress="'+h['stress']+'" energy_origin=archive_ASE_energy\n')
    ra=targets[key][2]
    for el,p,fo in zip(rel,ra[:,:3],ordered[:,3:]): f.write(el+' '+' '.join(format(v,'.17g') for v in [*p,*fo])+'\n')
    print(key,h['step'],d['status'],d['frames_count'],abs(e-float(d['energy'])),rm,maxr)
