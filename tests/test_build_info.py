import json

import pytest

from splat_studio import __version__
from splat_studio.space import build_info


def test_load_reads_file(tmp_path):
    f = tmp_path / "b.json"
    f.write_text(
        json.dumps({"branch": "main", "commit": "abcdef1234", "date": "2026-12-03T10:20:30+00:00"})
    )
    info = build_info.load(f)
    assert info["version"] == __version__
    assert build_info.label(info) == (
        f"Version {__version__} · branch main · commit abcdef1 · 2026-12-03 11:20 CET"
    )


def test_load_bad_file_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(build_info, "from_git", lambda: {})
    (tmp_path / "b.json").write_text("not json")
    info = build_info.load(tmp_path / "b.json")
    assert info["commit"] == "unknown" and "commit unknown" in build_info.label(info)


def test_from_git_in_repo():
    info = build_info.from_git()
    if not info:
        pytest.skip("git not available")
    assert len(info["commit"]) == 40 and info["branch"]


def test_label_uses_amsterdam_summer_time():
    info = {"version": "1", "branch": "main", "commit": "abc", "date": "2026-07-01T10:00:00+00:00"}
    assert build_info.label(info).endswith("2026-07-01 12:00 CEST")
