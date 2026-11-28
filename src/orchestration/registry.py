"""Small, explicit version manifest for reproducible runs."""
from __future__ import annotations

import hashlib
from pathlib import Path


def fingerprint(paths: list[str | Path]) -> str:
    """Return a content fingerprint; missing inputs are represented explicitly."""
    digest = hashlib.sha256()
    for raw in sorted(map(str, paths)):
        path = Path(raw)
        digest.update(raw.encode())
        digest.update(path.read_bytes() if path.exists() else b"<missing>")
    return digest.hexdigest()[:16]


def versions(data_paths: list[str | Path], model_paths: list[str | Path] | None = None) -> dict[str, str]:
    return {"data_version": fingerprint(data_paths), "model_version": fingerprint(model_paths or [])}
