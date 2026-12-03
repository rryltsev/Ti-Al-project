"""Inspect the exact PyTorch archive-reader branch under four external filenames."""
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

from torch.export.pt2_archive._package import PT2ArchiveReader, _load_extra_files


with tempfile.TemporaryDirectory() as td:
    results = []
    for original in map(Path, sys.argv[1:]):
        with zipfile.ZipFile(original) as package:
            internal_roots = sorted({x.split("/", 1)[0] for x in package.namelist()})
        for name in ("model.pt2", "adapted.pt2"):
            alias = Path(td) / name
            os.symlink(original, alias)
            try:
                with PT2ArchiveReader(str(alias)) as archive:
                    _load_extra_files(archive, archive.archive_file.get_all_records())
                outcome = "new_reader_succeeded"
            except (RuntimeError, UnicodeDecodeError) as err:
                outcome = type(err).__name__
                detail = str(err).splitlines()[0]
            finally:
                alias.unlink()
            results.append(dict(frozen_as=original.name, opened_as=name, internal_roots=internal_roots,
                                outcome=outcome, detail=detail if outcome != "new_reader_succeeded" else ""))
    assert [r["outcome"] for r in results] == ["UnicodeDecodeError", "UnicodeDecodeError", "RuntimeError", "RuntimeError"]
    print(json.dumps(results, indent=2))
