"""Download helper with a local cache and checksum verification."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path


def data_directory() -> Path:
    """Cache location; override with the environment variable ``RATIOBOOST_DATA``."""
    default = Path.home() / ".cache" / "ratioboost"
    path = Path(os.environ.get("RATIOBOOST_DATA", default)).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def fetch(url: str, name: str, sha256: str) -> Path:
    """Return the cached file, downloading it first if necessary."""
    target = data_directory() / name
    if not target.exists():
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as part,
        ):
            shutil.copyfileobj(response, part)
        Path(part.name).replace(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != sha256:
        raise RuntimeError(
            f"{target} has checksum {digest}, expected {sha256}. The file was changed upstream or "
            "the download is incomplete; delete it to try again."
        )
    return target
