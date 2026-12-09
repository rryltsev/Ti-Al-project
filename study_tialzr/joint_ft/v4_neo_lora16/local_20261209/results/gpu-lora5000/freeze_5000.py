import json
import sys
from importlib.metadata import version
from pathlib import Path

from deepmd.kernels.triton.sezm import sweep_tile_configs as sweep
from deepmd.kernels.triton.sezm.tile_configs import register_tile_configs
from deepmd.main import main
from evaluate_neo import check_runtime, put

table_path = Path(sys.argv.pop(1))
runtime = check_runtime()
runtime["triton"] = version("triton")
entries = {}
if table_path.exists():
    saved = json.loads(table_path.read_bytes())
    if saved["runtime"] != runtime:
        raise ValueError("Triton table runtime differs")
    entries = {
        family: {tuple(key): tuple(value) if value is not None else None for key, value in table}
        for family, table in saved["families"].items()
    }
    for family, table in entries.items():
        register_tile_configs(family, table)

tune = sweep.tune_missing_configs

def tune_and_record(*args, **kwargs):
    registered = tune(*args, **kwargs)
    for family, table in registered.items():
        entries.setdefault(family, {}).update(table)
    put(table_path, {
        "runtime": runtime,
        "families": {family: sorted(table.items()) for family, table in entries.items()},
    })
    return registered

sweep.tune_missing_configs = tune_and_record
main()

