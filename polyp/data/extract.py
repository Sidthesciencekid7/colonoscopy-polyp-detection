"""Unpack a dataset zip into a new, empty folder. The zip is treated as untrusted.

Usage: python -I extract.py path/to/dataset.zip path/to/new_folder [folder names]
With folder names, only files inside a folder of one of those names are written.
"""

import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".json", ".csv"}


def safe_extract(zip_path: Path, target: Path, folders: tuple = ()) -> int:
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f"{target} is not empty; choose a new folder.")
    with zipfile.ZipFile(zip_path) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        for member in members:  # check every entry before writing anything
            name = member.filename.replace("\\", "/")
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or ":" in name:
                raise SystemExit(f"Unsafe path in {zip_path.name}: {member.filename}")
        wanted = [m for m in members
                  if Path(m.filename).suffix.lower() in ALLOWED_SUFFIXES
                  and (not folders or PurePosixPath(m.filename).parent.name in folders)]
        for member in wanted:
            destination = target / member.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open("wb") as out:
                shutil.copyfileobj(source, out)
    print(f"{zip_path.name}: wrote {len(wanted)} files, skipped {len(members) - len(wanted)}")
    return len(wanted)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    safe_extract(Path(sys.argv[1]), Path(sys.argv[2]), tuple(sys.argv[3:]))
