"""Version, branch, commit and commit date of the running code, for the Settings dialog.

The Space has no git checkout, so `scripts/write_build_info.py` writes
`splat_studio/build_info.json` before the upload. Locally, git is asked directly.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from splat_studio import __version__

FILE = Path(__file__).resolve().parent.parent / "build_info.json"
KEYS = ("version", "branch", "commit", "date")
TZ = "Europe/Amsterdam"


def _git(*args: str, cwd: Path) -> str:
    out = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=5, check=True
    )
    return out.stdout.strip()


def from_git(cwd: Path | None = None) -> dict:
    """Build info from the git checkout at `cwd` (default: this file's repo); {} without git."""
    cwd = cwd or Path(__file__).resolve().parent
    try:
        return {
            "version": __version__,
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD", cwd=cwd),
            "commit": _git("rev-parse", "HEAD", cwd=cwd),
            "date": _git("log", "-1", "--format=%cI", cwd=cwd),
        }
    except (OSError, subprocess.SubprocessError):
        return {}


def load(path: Path = FILE) -> dict:
    """The deploy-time file if present, else git; missing fields read "unknown"."""
    info: dict = {}
    try:
        info = json.loads(path.read_text())
    except (OSError, ValueError):
        info = from_git()
    if not isinstance(info, dict):
        info = {}
    info = {k: str(info.get(k) or "unknown") for k in KEYS}
    if info["version"] == "unknown":
        info["version"] = __version__
    return info


def label(info: dict) -> str:
    """One line for the Settings dialog."""
    commit = info["commit"][:7] if info["commit"] != "unknown" else "unknown"
    date = _local(info["date"])
    return f"Version {info['version']} · branch {info['branch']} · commit {commit} · {date}"


def _local(iso: str) -> str:
    """ISO date as Amsterdam time (CET/CEST); the raw text if it does not parse."""
    try:
        return datetime.fromisoformat(iso).astimezone(ZoneInfo(TZ)).strftime("%Y-%m-%d %H:%M %Z")
    except (ValueError, KeyError, OSError):
        return iso.replace("T", " ")[:16]
