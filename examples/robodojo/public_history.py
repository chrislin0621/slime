"""Snapshot only regular, single-link episode files through pinned directory descriptors."""

import hashlib
import json
import os
import stat
from pathlib import Path


def capture(workspace, destination, previous):
    current = {}
    changed = []
    total = 0
    visited = 0
    for component in ("submission", "scratch"):
        root = Path(workspace) / component
        owner = root.lstat().st_uid
        for parent, directories, files, directory in os.fwalk(root, follow_symlinks=False):
            visited += len(directories) + len(files)
            if visited > 4096:
                raise ValueError("Episode history exceeds file count limit")
            for name in sorted(files):
                try:
                    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
                except (FileNotFoundError, OSError):
                    continue
                try:
                    info = os.fstat(descriptor)
                    if not stat.S_ISREG(info.st_mode) or info.st_uid != owner or info.st_nlink != 1:
                        continue
                    with os.fdopen(descriptor, "rb", closefd=False) as stream:
                        data = stream.read(8 * 1024**2 + 1)
                    total += len(data)
                    if len(data) > 8 * 1024**2 or total > 32 * 1024**2:
                        raise ValueError("Episode history exceeds byte limit")
                finally:
                    os.close(descriptor)
                relative = str((Path(parent) / name).relative_to(workspace))
                digest = hashlib.sha256(data).hexdigest()
                current[relative] = digest
                if previous.get(relative) != digest:
                    target = Path(destination) / "files" / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    changed.append(relative)
    (Path(destination) / "files.json").write_text(json.dumps({"changed": changed, "deleted": sorted(previous.keys() - current.keys()), "files": current}))
    return current
