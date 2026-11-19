"""Inspect output files without loading their contents."""

import os
import stat
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OutputFile:
    path: Path
    size: int
    mtime_ns: int
    status: str

    @property
    def output(self) -> str:
        return self.path.stem


def format_file_size(size: int) -> str:
    """Format a byte count using units that scale by 1024."""
    units = ("B", "KB", "MB", "GB", "TB", "PB", "EB")
    unit = 0
    scale = 1
    while unit < len(units) - 1 and size >= scale * 1024:
        unit += 1
        scale *= 1024
    amount = f"{size / scale:.1f}".removesuffix(".0")
    return f"{amount} {units[unit]}"


def scan_outputs(directory: Path, stale_threshold_secs: float) -> tuple[OutputFile, ...]:
    records = []
    try:
        paths = sorted(directory.glob("*.out"))
    except OSError:
        return ()
    for path in paths:
        try:
            info = path.stat()
        except OSError:
            continue  # The file may have disappeared since discovery.
        if stat.S_ISREG(info.st_mode):
            records.append((path, info))
    if not records:
        return ()

    newest = max(info.st_mtime_ns for _, info in records)
    files = []
    for path, info in records:
        if not os.access(path, os.R_OK):
            status = "Unreadable"
        elif not info.st_size:
            status = "Empty"
        elif newest - info.st_mtime_ns > stale_threshold_secs * 1e9:
            status = "Stale"
        else:
            status = "Available"
        files.append(OutputFile(path, info.st_size, info.st_mtime_ns, status))
    return tuple(files)
