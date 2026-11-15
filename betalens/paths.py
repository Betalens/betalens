"""Locations shared by independently installed Betalens components."""
from __future__ import annotations

import os
from pathlib import Path


def runtime_directory() -> Path:
    """Return runtime storage without creating directories or changing the environment."""
    configured = os.environ.get("BETALENS_RUNTIME_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        return base / "Betalens/runtime"
    return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "betalens"


def resolve_path(value: str | Path, base_dir: str | Path) -> Path:
    """Resolve a YAML-relative path, including the portable runtime placeholder."""
    expanded = str(value).replace("${BETALENS_RUNTIME_DIR}", str(runtime_directory()))
    expanded = expanded.replace("$BETALENS_RUNTIME_DIR", str(runtime_directory()))
    path = Path(expanded).expanduser()
    return path.resolve() if path.is_absolute() else (Path(base_dir) / path).resolve()
