"""Check the published Ti–Al–Zr series on a new machine using Python 3.11+."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    records = (HERE / "published_files.sha256").read_text(encoding="utf-8").splitlines()
    checked = set()
    for record in records:
        sha, path = record.split("  ", 1)
        file = (ROOT / path).resolve()
        if len(sha) != 64 or not file.is_relative_to(ROOT) or file in checked:
            raise ValueError(f"Unexpected manifest entry: {record}")
        with file.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != sha:
            raise ValueError(f"SHA-256 mismatch: {path}")
        checked.add(file)
    if not checked:
        raise ValueError("Empty publication manifest")
    print(f"Verified {len(checked)} published Ti–Al–Zr files.")


if __name__ == "__main__":
    main()
