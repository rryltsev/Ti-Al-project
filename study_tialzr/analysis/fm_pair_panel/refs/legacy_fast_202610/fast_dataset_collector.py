# fast_dataset_collector.py

import logging
import numpy as np
from pathlib import Path
from ase.io import read, write

# ============================================================
# ЛОГГЕР
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# ============================================================
# КОНСТАНТЫ
# ============================================================

FORCE_LIMIT = 10.0      # eV/Å

ROOT_DIR = Path("/home/u2626/_scratch2/sacred_anchor_dataset")
DFT_BASE = ROOT_DIR / "dft_pipline_stage" / "dft_calculations_fast"
OUTPUT_BASE = ROOT_DIR / "training_data"
OUTPUT_DIR_NAME = "DFT_fast"
OUTPUT_FILE = "fast_dataset_log.extxyz"

CATEGORIES = [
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

# Сколько кадров брать с одной структуры.
# Единственный источник правды: поменяешь тут — код не трогаешь.
N_POINTS_BY_DOMAIN = {
    "basic":              10,
    "sqs_mod":            10,
    "basic_md":            1,
    "basic_displacement": 10,
    "sqs_md":              1,
    "strain":             10,
    "defect":              4,
    "planar_defect":       2,
    "liquid":              1,
}

ALLOWED_STATUSES = {"DONE", "PARTIAL"}

# ============================================================
# СТАТУС
# ============================================================

def read_status(struct_path: Path) -> str:
    """Возвращает DONE / PARTIAL / RUNNING / FAILED / NOT_STARTED."""
    status_file = struct_path / ".status"
    if not status_file.exists():
        return "NOT_STARTED"
    content = status_file.read_text().strip().upper()
    for key in ("DONE", "PARTIAL", "RUNNING", "FAILED", "PENDING"):
        if key in content:
            return key
    return "UNKNOWN"

# ============================================================
# ОТБОР ИНДЕКСОВ
# ============================================================

def _fill_gaps(unique, n_points):
    """Добивает недостающие точки в самые узкие промежутки."""
    if len(unique) >= n_points:
        return unique

    missing = n_points - len(unique)
    gaps = []
    for i in range(len(unique) - 1):
        diff = unique[i + 1] - unique[i]
        if diff > 1:
            gaps.append((unique[i], unique[i + 1], diff))

    gaps.sort(key=lambda x: x[2])

    for start, end, diff in gaps:
        if missing <= 0:
            break
        mid = (start + end) // 2
        if mid not in unique:
            unique.append(mid)
            missing -= 1

    return sorted(unique)


def select_indices(total, n_points, mode="log"):
    """
    Отбирает n_points индексов из [0, total-1].
    Инвариант: при n_points >= 2 в выборке всегда есть 0 и total-1.
    mode: 'log' | 'log_reverse' | 'linear'
    """
    if total <= n_points:
        return list(range(total))

    # Особые случаи, где geomspace ведёт себя неинтуитивно
    if n_points == 1:
        return [total - 1]

    if n_points == 2:
        return [0, total - 1]

    if mode == "log":
        raw = np.geomspace(1, total - 2, n_points - 2, dtype=int)
        result = [0] + raw.tolist() + [total - 1]

    elif mode == "log_reverse":
        raw = np.geomspace(1, total - 2, n_points - 2, dtype=int)
        mirrored = (total - 1) - raw
        result = sorted([0] + mirrored.tolist() + [total - 1])

    elif mode == "linear":
        raw = np.linspace(0, total - 1, n_points, dtype=int)
        result = raw.tolist()

    else:
        raise ValueError(
            f"Unknown mode: {mode!r}. Use 'log', 'log_reverse' or 'linear'."
        )

    unique = sorted(set(result))

    if len(unique) == n_points:
        return unique

    return _fill_gaps(unique, n_points)

# ============================================================
# ЧТЕНИЕ КАДРОВ ИЗ vasprun.xml
# ============================================================

def read_frames(struct_path: Path):
    """Читает все кадры из vasprun.xml. Возвращает список Atoms или None."""
    vasprun = struct_path / "vasprun.xml"
    if not vasprun.exists():
        return None
    try:
        frames = read(str(vasprun), format="vasp-xml", index=":")
        if not frames:
            return []
        return frames
    except Exception as e:
        logger.error(f"  read vasprun failed: {type(e).__name__}: {e}")
        return None

# ============================================================
# ФИЛЬТР КАДРОВ
# ============================================================

def filter_frames(frames):
    """Оставляет кадры с E/atom < 0 и max|F| <= FORCE_LIMIT."""
    valid = []
    for atoms in frames:
        try:
            energy = atoms.get_potential_energy()
            natoms = len(atoms)
            if natoms == 0:
                continue
            if energy / natoms >= 0:
                continue
            forces = atoms.get_forces()
            if np.max(np.abs(forces)) > FORCE_LIMIT:
                continue
            valid.append(atoms)
        except Exception:
            continue
    return valid

# ============================================================
# MAIN
# ============================================================

def main():
    output_dir = OUTPUT_BASE / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / OUTPUT_FILE

    if output_path.exists():
        output_path.unlink()
        logger.info(f"Removed old: {output_path}")

    logger.info(f"Output: {output_path}")
    logger.info(f"Force limit: {FORCE_LIMIT} eV/Å")
    logger.info("=" * 60)

    total_stats = {
        "domains": 0,
        "structures_seen": 0,
        "structures_skipped_status": 0,
        "structures_skipped_no_vasprun": 0,
        "structures_skipped_no_frames": 0,
        "structures_processed": 0,
        "frames_read": 0,
        "frames_valid": 0,
        "frames_selected": 0,
        "frames_written": 0,
    }
    domain_contributions = {}

    for domain in CATEGORIES:
        cat_path = DFT_BASE / domain
        if not cat_path.exists():
            logger.warning(f"[{domain}] {cat_path} not found - SKIP")
            continue

        total_stats["domains"] += 1
        struct_dirs = [p for p in cat_path.iterdir() if p.is_dir()]

        domain_stats = {
            "structures_seen": len(struct_dirs),
            "structures_skipped_status": 0,
            "structures_skipped_no_vasprun": 0,
            "structures_skipped_no_frames": 0,
            "structures_processed": 0,
            "frames_read": 0,
            "frames_valid": 0,
            "frames_selected": 0,
            "frames_written": 0,
        }

        logger.info(f"[{domain}] Found {len(struct_dirs)} structure dirs")

        for struct_path in struct_dirs:
            total_stats["structures_seen"] += 1

            # 1) гейт по статусу
            status = read_status(struct_path)
            if status not in ALLOWED_STATUSES:
                total_stats["structures_skipped_status"] += 1
                domain_stats["structures_skipped_status"] += 1
                continue

            source_name = struct_path.name

            # 2) читаем vasprun.xml
            frames = read_frames(struct_path)
            if frames is None:
                logger.warning(f"[{domain}] {source_name}: no vasprun.xml - SKIP")
                total_stats["structures_skipped_no_vasprun"] += 1
                domain_stats["structures_skipped_no_vasprun"] += 1
                continue

            total_stats["frames_read"] += len(frames)
            domain_stats["frames_read"] += len(frames)

            # 3) фильтр
            valid_frames = filter_frames(frames)
            total_stats["frames_valid"] += len(valid_frames)
            domain_stats["frames_valid"] += len(valid_frames)

            if not valid_frames:
                total_stats["structures_skipped_no_frames"] += 1
                domain_stats["structures_skipped_no_frames"] += 1
                continue

            # 4) отбор — всегда через select_indices, без веток по домену
            n_points = N_POINTS_BY_DOMAIN[domain]
            selected_indices = select_indices(len(valid_frames), n_points, mode="log")
            selected_frames = [valid_frames[i] for i in selected_indices]

            total_stats["frames_selected"] += len(selected_frames)
            domain_stats["frames_selected"] += len(selected_frames)

            total_stats["structures_processed"] += 1
            domain_stats["structures_processed"] += 1

            # 5) запись
            for step_idx, atoms in enumerate(selected_frames):
                atoms.info['domain'] = domain
                atoms.info['source'] = source_name
                atoms.info['step'] = selected_indices[step_idx]
                atoms.info['total_steps'] = len(valid_frames)

                write(output_path, atoms, format='extxyz', append=True)
                total_stats["frames_written"] += 1
                domain_stats["frames_written"] += 1

        domain_contributions[domain] = domain_stats["frames_written"]

        logger.info(
            f"[{domain}] seen: {domain_stats['structures_seen']} | "
            f"skip_status: {domain_stats['structures_skipped_status']} | "
            f"skip_no_vasprun: {domain_stats['structures_skipped_no_vasprun']} | "
            f"skip_no_frames: {domain_stats['structures_skipped_no_frames']} | "
            f"processed: {domain_stats['structures_processed']} | "
            f"read: {domain_stats['frames_read']} | "
            f"valid: {domain_stats['frames_valid']} | "
            f"selected: {domain_stats['frames_selected']} | "
            f"written: {domain_stats['frames_written']}"
        )

    # Итоговая статистика
    total_written = total_stats["frames_written"]

    logger.info("=" * 60)
    logger.info("FINAL STATISTICS")
    logger.info("=" * 60)
    logger.info(f"Domains processed:            {total_stats['domains']}")
    logger.info(f"Structures seen:              {total_stats['structures_seen']}")
    logger.info(f"  skipped (bad status):       {total_stats['structures_skipped_status']}")
    logger.info(f"  skipped (no vasprun.xml):   {total_stats['structures_skipped_no_vasprun']}")
    logger.info(f"  skipped (no valid frames):  {total_stats['structures_skipped_no_frames']}")
    logger.info(f"  processed:                  {total_stats['structures_processed']}")
    logger.info(f"Frames read:                  {total_stats['frames_read']}")
    if total_stats["frames_read"] > 0:
        logger.info(
            f"Frames valid:                 {total_stats['frames_valid']} "
            f"({total_stats['frames_valid']/total_stats['frames_read']*100:.1f}% of read)"
        )
    if total_stats["frames_valid"] > 0:
        logger.info(
            f"Frames selected:              {total_stats['frames_selected']} "
            f"({total_stats['frames_selected']/total_stats['frames_valid']*100:.1f}% of valid)"
        )
    logger.info(f"Frames written:               {total_stats['frames_written']}")
    logger.info("=" * 60)
    logger.info("DOMAIN CONTRIBUTION:")
    for domain, count in domain_contributions.items():
        percent = (count / total_written * 100) if total_written > 0 else 0
        logger.info(f"  {domain:20s} : {count:6d} frames ({percent:5.1f}%)")
    logger.info("=" * 60)
    logger.info(f"Output: {output_path}")
    logger.info("DONE")


if __name__ == "__main__":
    main()