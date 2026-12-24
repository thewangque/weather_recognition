"""Portable paths for files produced by the radar services."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value).absolute()
    try:
        return Path(os.path.relpath(path, ROOT)).as_posix()
    except ValueError:  # An external Windows drive has no relative path.
        return path.as_posix()
