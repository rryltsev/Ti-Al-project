import pandas as pd
import numpy as np
from pathlib import Path
from ase.io import read

# ============================================================================
# CONFIGURATION
# ============================================================================
work_dir = Path("/home/u2626/_scratch2/sacred_anchor_dataset")
dft_base = work_dir / "dft_pipline_stage" / "dft_calculations_fast"

categories = [
    "basic",
    "sqs_mod",
    "basic_md",
    "basic_displacement",
    "sqs_md",
    "strain",
    "defect",
    "planar_defect",
    "liquid",
]

# ============================================================================
# FUNCTIONS
# ============================================================================

def get_potcar_elements(potcar_path):
    """Ручной парсинг POTCAR — порядок элементов"""
    elements = []
    try:
        with open(potcar_path, 'r') as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith('PAW_PBE'):
                    parts = stripped.split()
                    if len(parts) >= 2:
                        element = parts[1].split('_')[0]
                        if element not in elements:
                            elements.append(element)
        return elements
    except Exception:
        return []

def check_element_order(poscar_path, potcar_path):
    """Проверка соответствия порядка элементов в POSCAR и POTCAR"""
    try:
        atoms = read(poscar_path, format='vasp')
        poscar_elements = atoms.get_chemical_symbols()
        poscar_order = []
        for el in poscar_elements:
            if el not in poscar_order:
                poscar_order.append(el)
    except Exception:
        return "no_poscar", [], []
    
    potcar_order = get_potcar_elements(potcar_path)
    
    if not potcar_order:
        return "no_potcar", poscar_order, []
    
    if poscar_order == potcar_order:
        return "ok", poscar_order, potcar_order
    else:
        return "mismatch", poscar_order, potcar_order

def count_frames_and_get_last(struct_path):
    """
    Читает vasprun.xml, возвращает (n_frames, last_frame, is_broken).
    Если vasprun.xml нет — fallback на OUTCAR (с санитайзом или без).
    """
    vasprun = struct_path / "vasprun.xml"
    outcar  = struct_path / "OUTCAR"

    if vasprun.exists():
        try:
            frames = read(str(vasprun), format="vasp-xml", index=":")
            if not frames:
                return 0, None, False
            last = frames[-1]
            try:
                last.get_forces()
                return len(frames), last, False
            except Exception:
                if len(frames) >= 2:
                    return len(frames) - 1, frames[-2], True
                return 0, None, True
        except Exception:
            print(f"fallback to outcar")

    # fallback на OUTCAR
    if outcar.exists():
        try:
            frames = read(str(outcar), format="vasp-out", index=":")
            if not frames:
                return 0, None, False
            last = frames[-1]
            try:
                last.get_forces()
                return len(frames), last, False
            except Exception:
                if len(frames) >= 2:
                    return len(frames) - 1, frames[-2], True
                return 0, None, True
        except Exception:
            return 0, None, False

    return 0, None, False

def classify_forces(force_rms, force_max):
    if force_rms < 0.02 and force_max < 0.07:
        return "A (force_rms<0.02, force_max<0.07)"
    elif force_rms < 0.02:
        return "A (force_rms<0.02, force_max>=0.07)"
    elif force_rms < 0.05:
        return "B (0.02-0.05)"
    elif force_rms < 0.1:
        return "C (0.05-0.1)"
    elif force_rms < 0.2:
        return "D (0.1-0.2)"    
    else:
        return "E (>=0.2)"

def check_stress(atoms):
    """
    Возвращает dict с информацией о стрессе.
    Работает через ASE get_stress() -> eV/Å³, tensile-positive (Voigt 6).
    """
    try:
        s = atoms.get_stress(voigt=False)  # 9 значений, eV/Å³
        if not np.all(np.isfinite(s)):
            return {"ok": False, "reason": "non-finite", "norm": np.nan, "max_abs": np.nan}
        norm = float(np.linalg.norm(s))
        max_abs = float(np.abs(s).max())
        return {"ok": True, "reason": None, "norm": norm, "max_abs": max_abs}
    except Exception as e:
        return {"ok": False, "reason": str(e), "norm": np.nan, "max_abs": np.nan}

def get_status(struct_path):
    """Определяем статус расчета"""
    status_file = struct_path / ".status"
    if not status_file.exists():
        return "NOT_STARTED"
    
    with open(status_file, "r") as f:
        content = f.read().strip().upper()
    
    if "DONE" in content:
        return "DONE"
    elif "PARTIAL" in content:
        return "PARTIAL"
    elif "FAILED" in content:
        return "FAILED"
    elif "RUNNING" in content:
        return "RUNNING"
    elif "PENDING" in content:
        return "PENDING"
    else:
        return "UNKNOWN"

def check_oom_in_slurm(folder):
    """Проверяет есть ли OOM в slurm логе"""
    slurm_files = list(folder.glob("slurm*.out"))
    if not slurm_files:
        return None  # нет лога
    
    latest = max(slurm_files, key=lambda f: f.stat().st_mtime)
    try:
        with open(latest, 'r') as f:
            content = f.read().lower()
            if "oom_kill" in content or "out of memory" in content:
                return True
            return False
    except Exception:
        return None

# ============================================================================
# MAIN
# ============================================================================

# Счетчики по статусам
status_counts = {
    "NOT_STARTED": 0,
    "PENDING": 0,
    "RUNNING": 0,
    "DONE": 0,
    "PARTIAL": 0,
    "FAILED": 0,
}

# Статистика по POTCAR/POSCAR
potcar_stats = {
    "DONE": {"total": 0, "ok": 0, "mismatch": 0, "no_potcar": 0, "no_poscar": 0},
    "PARTIAL": {"total": 0, "ok": 0, "mismatch": 0, "no_potcar": 0, "no_poscar": 0},
    "FAILED": {"total": 0, "ok": 0, "mismatch": 0, "no_potcar": 0, "no_poscar": 0},
    "OTHER": {"total": 0, "ok": 0, "mismatch": 0, "no_potcar": 0, "no_poscar": 0},
}

# Данные для анализа сил (только DONE и PARTIAL с ok)
results = []

# Списки для вывода проблем
mismatch_list = []      # DONE/PARTIAL с mismatch
failed_list = []        # FAILED с информацией
partial_broken_list = [] # PARTIAL с битым последним кадром

# Счетчик фреймов
total_frames_all = 0

print("=" * 80)
print("DFT CALCULATIONS ANALYZER (STEP 2)")
print(f"Directory: {dft_base}")
print("=" * 80)

# ============================================================================
# СКАНИРОВАНИЕ
# ============================================================================

for cat in categories:
    cat_path = dft_base / cat
    if not cat_path.exists():
        continue
    
    for struct_path in cat_path.iterdir():
        if not struct_path.is_dir():
            continue
        
        status = get_status(struct_path)
        status_counts[status] += 1
        
        # Проверяем POTCAR/POSCAR порядок
        poscar_path = struct_path / "POSCAR"
        potcar_path = struct_path / "POTCAR"
        elem_status, poscar_els, potcar_els = check_element_order(poscar_path, potcar_path)
        
        # Статистика по POTCAR
        if status in ["DONE", "PARTIAL", "FAILED"]:
            potcar_stats[status]["total"] += 1
            if elem_status == "ok":
                potcar_stats[status]["ok"] += 1
            elif elem_status == "mismatch":
                potcar_stats[status]["mismatch"] += 1
            elif elem_status == "no_potcar":
                potcar_stats[status]["no_potcar"] += 1
            elif elem_status == "no_poscar":
                potcar_stats[status]["no_poscar"] += 1
        else:
            potcar_stats["OTHER"]["total"] += 1
            if elem_status == "ok":
                potcar_stats["OTHER"]["ok"] += 1
            elif elem_status == "mismatch":
                potcar_stats["OTHER"]["mismatch"] += 1
            elif elem_status == "no_potcar":
                potcar_stats["OTHER"]["no_potcar"] += 1
            elif elem_status == "no_poscar":
                potcar_stats["OTHER"]["no_poscar"] += 1
        
        # Если mismatch — запоминаем для вывода
        if elem_status == "mismatch" and status in ["DONE", "PARTIAL"]:
            mismatch_list.append({
                "path": str(struct_path),
                "status": status,
                "poscar": " ".join(poscar_els),
                "potcar": " ".join(potcar_els)
            })
        
        # Анализируем DONE и PARTIAL с корректным POTCAR
        if status in ["DONE", "PARTIAL"] and elem_status == "ok":
            outcar_path = struct_path
            n_frames, last_frame, is_broken = count_frames_and_get_last(outcar_path)
            
            if n_frames == 0:
                print(f"  ⚠️ {status}: {struct_path.name} — no valid frames in OUTCAR")
                continue
            
            total_frames_all += n_frames
            
            # Если PARTIAL и последний битый — запоминаем
            if status == "PARTIAL" and is_broken:
                partial_broken_list.append(str(struct_path))
            
            # Считаем силы по последнему целому кадру
            if last_frame is not None:
                try:
                    forces = last_frame.get_forces()
                    force_rms = float(np.sqrt((forces**2).sum(axis=1).mean()))
                    force_max = float(np.abs(forces).max())
                    energy = float(last_frame.get_potential_energy())
                    natoms = len(last_frame)
                    # --- stress check ---
                    stress_info = check_stress(last_frame)
                    
                    results.append({
                        "category": cat,
                        "structure": struct_path.name,
                        "status": status,
                        "natoms": natoms,
                        "frames_count": n_frames,
                        "energy": energy,
                        "energy_per_atom": energy / natoms,
                        "force_rms": force_rms,
                        "force_max": force_max,
                        "force_class": classify_forces(force_rms, force_max),
                        "poscar_elements": " ".join(poscar_els),
                        "potcar_elements": " ".join(potcar_els),
                        "last_frame_broken": is_broken,
                        "stress_ok":     stress_info["ok"],
                        "stress_reason": stress_info["reason"],
                        "stress_norm":   stress_info["norm"],
                        "stress_max_abs": stress_info["max_abs"],
                    })
                except Exception as e:
                    print(f"  ⚠️ {status}: {struct_path.name} — force calculation failed: {e}")
        
        # Собираем FAILED для анализа
        if status == "FAILED":
            oom_status = check_oom_in_slurm(struct_path)
            failed_list.append({
                "path": str(struct_path),
                "oom": oom_status
            })

# ============================================================================
# ВЫВОД СТАТИСТИКИ
# ============================================================================

print("\n" + "=" * 80)
print("STATUS DISTRIBUTION")
print("=" * 80)
for status, count in status_counts.items():
    print(f"  {status}: {count}")

print("\n" + "=" * 80)
print("POTCAR/POSCAR ORDER STATISTICS")
print("=" * 80)

for status in ["DONE", "PARTIAL", "FAILED", "OTHER"]:
    s = potcar_stats[status]
    if s["total"] == 0:
        continue
    print(f"\n{status}: total={s['total']}")
    print(f"  ✅ OK: {s['ok']} ({s['ok']/s['total']*100:.1f}%)")
    print(f"  ❌ MISMATCH: {s['mismatch']} ({s['mismatch']/s['total']*100:.1f}%)")
    print(f"  ⚠️ NO POTCAR: {s['no_potcar']} ({s['no_potcar']/s['total']*100:.1f}%)")
    print(f"  ⚠️ NO POSCAR: {s['no_poscar']} ({s['no_poscar']/s['total']*100:.1f}%)")

# ============================================================================
# СТАТИСТИКА ПО ФРЕЙМАМ И СИЛАМ
# ============================================================================

df = pd.DataFrame(results)

print("\n" + "=" * 80)
print("FRAMES & FORCES ANALYSIS (DONE + PARTIAL with correct POTCAR)")
print("=" * 80)

print(f"\n📊 Total frames collected: {total_frames_all}")
print(f"📊 Valid structures analyzed: {len(df)}")
print(f"   - DONE: {len(df[df['status'] == 'DONE'])}")
print(f"   - PARTIAL: {len(df[df['status'] == 'PARTIAL'])}")

if not df.empty:
    print("\n📈 Force classification (by last valid frame):")
    class_counts = df["force_class"].value_counts()
    class_percent = (class_counts / len(df)) * 100
    for cls, count in class_counts.items():
        print(f"  {cls}: {count} ({class_percent[cls]:.1f}%)")
    
    print("\n📈 By category (force classes, %):")
    cat_stats = df.groupby("category")["force_class"].value_counts(normalize=True).unstack().fillna(0) * 100
    print(cat_stats.round(1))
    
    # Сохраняем CSV
    output_csv = work_dir / "dft_analysis_step2.csv"
    df.to_csv(output_csv, index=False, sep=";")
    print(f"\n✅ Saved to: {output_csv}")
else:
    print("\n⚠️ No valid structures with correct POTCAR order found.")

# ============================================================================
# STRESS / VIRIAL ANALYSIS
# ============================================================================

print("\n" + "=" * 80)
print("STRESS ANALYSIS (last valid frame, eV/Å³ via ASE get_stress)")
print("=" * 80)

if not df.empty:
    # --- NaN/Inf ---
    bad_stress = df[~df["stress_ok"]]
    print(f"\n❌ Non-finite / failed stress: {len(bad_stress)}")
    if len(bad_stress) > 0:
        print("   Examples:")
        for _, row in bad_stress.head(10).iterrows():
            print(f"     {row['category']:20s} | {row['structure']}: {row['stress_reason']}")

    # --- Распределение нормы ---
    good = df[df["stress_ok"]]
    if len(good) > 0:
        norms = good["stress_norm"].values
        print(f"\n📊 Stress norm (eV/Å³), N={len(norms)}:")
        print(f"   min:    {np.min(norms):.3e}")
        print(f"   p1:     {np.percentile(norms, 1):.3e}")
        print(f"   median: {np.median(norms):.3e}")
        print(f"   p99:    {np.percentile(norms, 99):.3e}")
        print(f"   max:    {np.max(norms):.3e}")

        # --- Кластеры по величине ---
        print("\n📊 Distribution buckets:")
        buckets = [
            ("< 1e-6",   norms < 1e-6),
            ("1e-6 – 1e-4", (norms >= 1e-6) & (norms < 1e-4)),
            ("1e-4 – 1e-2", (norms >= 1e-4) & (norms < 1e-2)),
            ("1e-2 – 1e-1", (norms >= 1e-2) & (norms < 1e-1)),
            ("1e-1 – 1.0",  (norms >= 1e-1) & (norms < 1.0)),
            ("1.0 – 10",    (norms >= 1.0) & (norms < 10)),
            ("10 – 100",    (norms >= 10) & (norms < 100)),
            (">= 100",      norms >= 100),
        ]
        for label, mask in buckets:
            n = int(mask.sum())
            if n > 0:
                print(f"   {label:15s}: {n:6d} ({100*n/len(norms):5.1f}%)")

        # --- По категориям ---
        print("\n📈 Stress norm by category:")
        cat_stress = good.groupby("category")["stress_norm"].agg(
            ["count", "median", "max"]
        )
        cat_stress["median"] = cat_stress["median"].map(lambda x: f"{x:.3e}")
        cat_stress["max"]    = cat_stress["max"].map(lambda x: f"{x:.3e}")
        print(cat_stress.to_string())

        # --- ТОП-20 самых больших ---
        print("\n🔥 Top-20 largest stress norms:")
        top20 = good.nlargest(20, "stress_norm")[
            ["category", "structure", "status", "stress_norm", "stress_max_abs"]
        ]
        for _, row in top20.iterrows():
            print(f"   {row['category']:20s} | {row['structure'][:50]:50s} | "
                  f"norm={row['stress_norm']:.3e} | max_abs={row['stress_max_abs']:.3e}")

        # --- ТОП-20 самых маленьких (подозрение на не-eV/Å³) ---
        print("\n🧊 Top-20 smallest stress norms (suspicious if dataset is eV/Å³):")
        bot20 = good.nsmallest(20, "stress_norm")[
            ["category", "structure", "status", "stress_norm", "stress_max_abs"]
        ]
        for _, row in bot20.iterrows():
            print(f"   {row['category']:20s} | {row['structure'][:50]:50s} | "
                  f"norm={row['stress_norm']:.3e} | max_abs={row['stress_max_abs']:.3e}")

else:
    print("\n⚠️ No valid structures to analyze stress.")

# ============================================================================
# ПРОБЛЕМНЫЕ СЛУЧАИ (ТОЛЬКО ИНФОРМАЦИЯ, БЕЗ ИСПРАВЛЕНИЙ)
# ============================================================================

print("\n" + "=" * 80)
print("PROBLEM REPORTS (INFO ONLY — NO AUTOMATIC FIXES)")
print("=" * 80)

if mismatch_list:
    print(f"\n⚠️ DONE/PARTIAL with POTCAR/POSCAR mismatch ({len(mismatch_list)}):")
    for item in mismatch_list[:10]:  # показываем первые 10
        print(f"  {item['status']}: {Path(item['path']).name}")
        print(f"     POSCAR: {item['poscar']}")
        print(f"     POTCAR: {item['potcar']}")
    if len(mismatch_list) > 10:
        print(f"  ... and {len(mismatch_list) - 10} more")
else:
    print("\n✅ No POTCAR/POSCAR mismatches in DONE/PARTIAL")

if partial_broken_list:
    print(f"\n⚠️ PARTIAL with broken last frame ({len(partial_broken_list)}):")
    for path in partial_broken_list[:10]:
        print(f"  {Path(path).name}")
    if len(partial_broken_list) > 10:
        print(f"  ... and {len(partial_broken_list) - 10} more")
else:
    print("\n✅ No broken frames in PARTIAL")

if failed_list:
    oom_count = sum(1 for f in failed_list if f["oom"] is True)
    non_oom_count = sum(1 for f in failed_list if f["oom"] is False)
    unknown_count = sum(1 for f in failed_list if f["oom"] is None)
    
    print(f"\n💀 FAILED calculations: {len(failed_list)}")
    print(f"   - OOM detected: {oom_count}")
    print(f"   - Non-OOM: {non_oom_count}")
    print(f"   - No slurm log: {unknown_count}")
    
    if non_oom_count > 0:
        print(f"\n   Non-OOM failures (need manual inspection):")
        for f in failed_list[:5]:
            if f["oom"] is False:
                print(f"     {Path(f['path']).name}")
        if non_oom_count > 5:
            print(f"     ... and {non_oom_count - 5} more")
else:
    print("\n✅ No FAILED calculations")

print("\n" + "=" * 80)
print("SCAN COMPLETE")
print("=" * 80)