"""Temporary files that survive a crash, and how to tell they are ours and unused.

A folder is marked with a file holding MARKER and an operating-system lock. The lock
lasts exactly as long as the process that took it, so "marker present and lockable"
means the folder is this app's and no running instance is using it.
"""

import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

MARKER = "polyp-review-prototype in use\n"
UPLOAD_PREFIX = "polyp-review-uploads-"
UPLOAD_MARKER = "owner.lock"
RUN_MARKER = ".in-progress"
_LOCK_AT = 1024  # lock a byte past the text, so others can still read it


def _lock(file) -> None:
    """Lock without waiting; raises OSError if someone else holds it."""
    if os.name == "nt":
        import msvcrt

        file.seek(_LOCK_AT)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


class Marker:
    """Marks a folder as in use until release() is called or the process ends."""

    def __init__(self, folder: Path, name: str):
        self.path = folder / name
        self._file = open(self.path, "w", encoding="ascii")
        _lock(self._file)  # lock first, so the text is never visible unlocked
        self._file.seek(0)
        self._file.write(MARKER)
        self._file.flush()

    def release(self) -> None:
        self._file.close()
        self.path.unlink(missing_ok=True)


def is_abandoned(folder: Path, name: str) -> bool:
    marker = folder / name
    try:
        if folder.is_symlink() or not marker.is_file():
            return False
        with open(marker, "r+", encoding="ascii") as file:
            if file.read(len(MARKER)) != MARKER:
                return False
            _lock(file)  # fails while the owner is alive
        return True
    except (OSError, ValueError):
        return False


def remove_abandoned(parent: Path, pattern: str, marker_name: str) -> None:
    for folder in parent.glob(pattern):
        if folder.is_dir() and is_abandoned(folder, marker_name):
            shutil.rmtree(folder, ignore_errors=True)


class UploadStore:
    """Keeps uploaded clips in this instance's own temp folder and deletes them."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or tempfile.gettempdir())
        self.folder: Path | None = None
        self._marker: Marker | None = None
        self._lock = threading.Lock()
        self._holds: dict[Path, int] = {}
        self._discarded: set[Path] = set()

    def remove_leftovers(self) -> None:
        remove_abandoned(self.root, UPLOAD_PREFIX + "*", UPLOAD_MARKER)

    def adopt(self, path) -> Path:
        """Move a finished upload into our folder and return its new path."""
        with self._lock:
            if self.folder is None:
                self.folder = Path(tempfile.mkdtemp(prefix=UPLOAD_PREFIX, dir=self.root))
                self._marker = Marker(self.folder, UPLOAD_MARKER)
        target = self.folder / (uuid.uuid4().hex + Path(path).suffix)
        shutil.move(path, target)
        return target

    def hold(self, path: Path) -> None:
        with self._lock:
            self._holds[path] = self._holds.get(path, 0) + 1

    def release(self, path: Path) -> None:
        with self._lock:
            self._holds[path] -= 1
            if not self._holds[path]:
                del self._holds[path]
                if path in self._discarded:
                    self._delete(path)

    def discard(self, path: Path) -> None:
        """Delete now, or as soon as nothing is reading it."""
        with self._lock:
            if path in self._holds:
                self._discarded.add(path)
            else:
                self._delete(path)

    def _delete(self, path: Path) -> None:
        self._discarded.discard(path)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass  # still open somewhere; removed with the folder or at the next start

    def close(self) -> None:
        with self._lock:
            if self.folder is None:
                return
            for path in self.folder.iterdir():
                if path.name != UPLOAD_MARKER:
                    self._delete(path)
            # Keep the marker if anything is left, so the next start can remove it.
            if [p.name for p in self.folder.iterdir()] == [UPLOAD_MARKER]:
                self._marker.release()
                shutil.rmtree(self.folder, ignore_errors=True)
                self.folder = None
