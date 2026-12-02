"""Scene refinement (add-foliage-refinement): settings, cameras, checks, Space side."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

from splat_studio import models
from splat_studio.reconstruction import errors, pipeline, refine, refine_settings
from splat_studio.space import jobs
from splat_studio.space import refine as space_refine
from splat_studio.space.versions import Version, add_version, list_versions, refine_blocker

ROOT = Path(__file__).resolve().parent.parent

# --- licence and model ------------------------------------------------------------------


def test_difix_is_research_only_and_pinned() -> None:
    assert models.DIFIX.licence in models.RESEARCH_ONLY_LICENCES
    assert models.DIFIX in models.RESEARCH_ONLY_TOOLS and models.DIFIX in models.ALL
    assert re.fullmatch(r"[0-9a-f]{40}", models.DIFIX_CODE_COMMIT)


def test_worker_pins_the_same_difix_code() -> None:
    app = (ROOT / "modal_app" / "app.py").read_text()
    assert f'DIFIX_COMMIT = "{models.DIFIX_CODE_COMMIT}"' in app


# --- settings and estimate --------------------------------------------------------------


def test_presets_and_defaults() -> None:
    assert refine_settings.check_settings(None) == refine_settings.PRESETS["Light"]
    assert refine_settings.check_settings("Strong")["rounds"] == 4
    assert refine_settings.preset_of({"rounds": 4, "views": 120, "steps": 2500}) is None
    assert refine_settings.preset_of(refine_settings.PRESETS["Strong"]) == "Strong"


@pytest.mark.parametrize(
    ("settings", "match"),
    [("Medium", "unknown refinement preset"), ({"bogus": 1}, "unknown"),
     ({"rounds": 0}, "between"), ({"views": 1.5}, "whole"), ({"steps": True}, "whole")],
)  # fmt: skip
def test_bad_settings_are_refused(settings, match) -> None:
    with pytest.raises(ValueError, match=match):
        refine_settings.check_settings(settings)


def test_strong_costs_more_and_older_scenes_add_poses() -> None:
    light = refine_settings.estimate_seconds("Light")
    strong = refine_settings.estimate_seconds("Strong")
    assert light < strong < refine_settings.MAX_S
    older = refine_settings.estimate_breakdown("Light", camera_data=False)
    assert older["poses"] > 0 and "poses" not in refine_settings.estimate_breakdown("Light")
    assert refine_settings.estimate_usd(strong) > refine_settings.estimate_usd(light) > 0


def test_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(refine_settings, "MAX_S", 60)
    with pytest.raises(ValueError, match="limit"):
        refine_settings.check_time("Light")


# --- cameras ----------------------------------------------------------------------------


def _path_cameras(n: int = 12) -> np.ndarray:
    """Cameras on a circle of radius 2 around the origin, looking at it (OpenCV axes)."""
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n
        eye = np.array([2 * math.cos(a), 2 * math.sin(a), 0.0])
        z = -eye / np.linalg.norm(eye)  # forward
        y = np.array([0.0, 0.0, -1.0])  # down
        x = np.cross(y, z)
        c2w = np.eye(4)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
        out.append(c2w)
    return np.stack(out)


def test_slerp_endpoints_and_rotation() -> None:
    c2ws = _path_cameras()
    r0, r1 = c2ws[0, :3, :3], c2ws[3, :3, :3]
    assert np.allclose(refine.slerp_rotation(r0, r1, 0), r0, atol=1e-9)
    assert np.allclose(refine.slerp_rotation(r0, r1, 1), r1, atol=1e-9)
    mid = refine.slerp_rotation(r0, r1, 0.5)
    assert np.allclose(mid @ mid.T, np.eye(3), atol=1e-9)


def test_novel_cameras_move_further_in_later_rounds() -> None:
    c2ws = _path_cameras()
    first = refine.novel_cameras(c2ws, 1, 4, 40, 20, seed=1)
    last = refine.novel_cameras(c2ws, 4, 4, 40, 20, seed=1)
    assert len(first) == len(last) == 40

    def moved(cams):
        return np.mean([np.linalg.norm(c.c2w[:3, 3] - c2ws[c.source, :3, 3]) for c in cams])

    assert 0 < moved(first) < moved(last)
    for c in first + last:
        assert 0 <= c.source < len(c2ws) and 0 <= c.reference < len(c2ws)
        assert np.allclose(c.c2w[:3, :3] @ c.c2w[:3, :3].T, np.eye(3), atol=1e-9)
        # the reference looks roughly the same way
        assert c.c2w[:3, 2] @ c2ws[c.reference, :3, 2] > 0.4


def test_novel_cameras_are_repeatable_and_checked() -> None:
    c2ws = _path_cameras()
    a = refine.novel_cameras(c2ws, 2, 2, 10, 10, seed=3)
    b = refine.novel_cameras(c2ws, 2, 2, 10, 10, seed=3)
    assert all(np.array_equal(x.c2w, y.c2w) for x, y in zip(a, b, strict=True))
    with pytest.raises(ValueError):
        refine.novel_cameras(c2ws, 3, 2, 10, 10)
    with pytest.raises(ValueError):
        refine.novel_cameras(c2ws[:1], 1, 2, 10, 10)


def test_psnr_and_difix_size() -> None:
    a = np.zeros((4, 4, 3))
    assert refine.psnr(a, a) == 99.0
    assert refine.psnr(a, a + 0.1) == pytest.approx(20.0)
    w, h = refine.difix_size(1600, 900)
    assert w % 16 == 0 and h % 16 == 0 and abs(w / h - 16 / 9) < 0.05
    assert abs(w * h - refine.DIFIX_PIXELS) / refine.DIFIX_PIXELS < 0.05


# --- camera data stored with a scene ---------------------------------------------------------


def test_camera_files_keep_model_and_images(tmp_path: Path) -> None:
    (tmp_path / "sparse" / "0").mkdir(parents=True)
    (tmp_path / "images").mkdir()
    for f in ["sparse/0/cameras.bin", "sparse/0/images.bin", "images/0001.jpg", "database.db"]:
        (tmp_path / f).write_bytes(b"x")
    files = pipeline.camera_files(tmp_path, "jobs/j1/colmap")
    assert set(files) == {
        "jobs/j1/colmap/sparse/0/cameras.bin",
        "jobs/j1/colmap/sparse/0/images.bin",
        "jobs/j1/colmap/images/0001.jpg",
    }


# --- which versions can be refined -------------------------------------------------------


def _v(n, mode="reconstruction", parent=None, objects=()):
    return Version("s", n, mode=mode, parent=parent, objects=objects)


def test_refine_blocker() -> None:
    versions = [
        _v(1),
        _v(2, "refine", 1),
        _v(3, "add_object", 2, ({"id": "o1", "start": 0, "count": 5},)),
        _v(4, "refine", 3),  # a refinement on top of an object is still blocked
        _v(5, "edit_scene", 1),
    ]
    assert refine_blocker(versions, 1) is None
    assert refine_blocker(versions, 2) is None
    assert refine_blocker(versions, 3) == "generated"
    assert refine_blocker(versions, 4) == "generated"
    assert refine_blocker(versions, 5) == "generated"
    assert "not found" in refine_blocker(versions, 9)


def test_refined_version_is_marked(tmp_path: Path) -> None:
    store = jobs.LocalStore(tmp_path)
    ply = tmp_path / "a.ply"
    ply.write_bytes(b"ply")
    add_version(store, "s", {"ply": ply}, mode="reconstruction")
    add_version(store, "s", {"ply": ply}, mode="refine", model=models.DIFIX.label, parent=1)
    from splat_studio.space.versions import history_rows

    rows = history_rows(list_versions(store, "s"))
    assert "refined" in rows[0][2] and "research use only" in rows[0][2]
    assert rows[0][4] == models.DIFIX.label and rows[0][5] == "v1"


# --- Space side ---------------------------------------------------------------------------


class FakeClient:
    def __init__(self) -> None:
        self.submitted: list[tuple] = []
        self.results: dict[str, object] = {}

    def submit_refinement(self, job_id, scene_id, number, settings, seed=0) -> str:
        self.submitted.append((job_id, scene_id, number, settings, seed))
        return f"fc-{job_id}"

    def poll(self, call_id: str):
        r = self.results.get(call_id)
        if isinstance(r, Exception):
            raise r
        return ("finished", r) if r is not None else ("running", None)


def test_create_refinement_records_and_starts(tmp_path: Path) -> None:
    store, client = jobs.LocalStore(tmp_path), FakeClient()
    mgr = jobs.JobManager(store, client, prefix="refines", timeout_s=jobs.REFINE_TIMEOUT_S)
    job = mgr.create_refinement("scene1", 2, "Strong", seed=7, camera_data=False)
    assert job.kind == "refine" and job.call_id == f"fc-{job.job_id}"
    assert client.submitted == [(job.job_id, "scene1", 2, refine_settings.PRESETS["Strong"], 7)]
    assert job.params["model"] == models.DIFIX.label and job.params["camera_data"] is False
    assert (tmp_path / "refines" / job.job_id / "job.json").is_file()
    with pytest.raises(ValueError):
        mgr.create_refinement("scene1", 1, "Medium")


def test_refinement_failure_is_readable(tmp_path: Path) -> None:
    store, client = jobs.LocalStore(tmp_path), FakeClient()
    mgr = jobs.JobManager(store, client, prefix="refines")
    job = mgr.create_refinement("scene1", 1, "Light")
    client.results[job.call_id] = RuntimeError("worker crashed")
    job = mgr.refresh(job)
    assert job.status == "failed" and job.error["code"] == "refine_failed"
    err = errors.refine_not_allowed(3).to_dict()
    assert "v3" in err["message"] and err["tip"]


def test_has_camera_data_and_photos(tmp_path: Path) -> None:
    store = jobs.LocalStore(tmp_path)
    assert not space_refine.has_camera_data(store, "s")
    (tmp_path / "jobs" / "s" / "colmap" / "sparse" / "0").mkdir(parents=True)
    assert space_refine.has_camera_data(store, "s")
    video = jobs.Job("s", "video", "clip.mp4, 60 s", 0.0)
    photos = jobs.Job("p", "photos", "42 photos", 0.0, params={"steps": 3000, "x": 1})
    assert space_refine.scene_photos(video) is None
    assert space_refine.scene_photos(photos) == 42
    assert space_refine.scene_params(photos) == {"steps": 3000}


def test_blocker_message_and_estimate() -> None:
    versions = [_v(1), _v(2, "edit_scene", 1)]
    assert space_refine.blocker_message(versions, 1) is None
    assert "v1" in space_refine.blocker_message(versions, 2)
    text, ok = space_refine.estimate_markdown("Light", True, None, lambda s: f"{s:.0f} s")
    assert ok and "$" in text and "found again" not in text
    text, ok = space_refine.estimate_markdown("Strong", False, None, lambda s: f"{s:.0f} s")
    assert ok and "found again" in text


def test_stage_label() -> None:
    assert space_refine.stage_label([]) == "starting"
    assert space_refine.stage_label(["load_scene", "check_frames"]).startswith("cleaning")
    assert space_refine.stage_label(["fix_round_1"]) == "training (round 1)"
    assert space_refine.stage_label(["train_round_1"], rounds=2).endswith("(round 2)")
    assert space_refine.stage_label(["train_round_2"], rounds=2) == "saving"


def test_rows_for_densified_scene() -> None:
    v = np.zeros(3, dtype=[(f, "<f4") for f in
                           ["x", "y", "z", "nx", "scale_0", "scale_1", "scale_2",
                            "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                            "rot_0", "rot_1", "rot_2", "rot_3"]])  # fmt: skip
    v["nx"] = 7.0

    def arrays(n):
        return {"means": np.ones((n, 3), np.float32), "scales": np.zeros((n, 3), np.float32),
                "quats": np.tile([1, 0, 0, 0], (n, 1)).astype(np.float32),
                "opacities": np.zeros(n, np.float32), "sh0": np.zeros((n, 1, 3), np.float32),
                "shN": np.zeros((n, 0, 3), np.float32)}  # fmt: skip

    same = refine.rows_for(v, arrays(3))
    assert len(same) == 3 and (same["nx"] == 7).all() and (same["x"] == 1).all()
    grown = refine.rows_for(v, arrays(5))
    assert len(grown) == 5 and grown.dtype == v.dtype and (grown["nx"] == 0).all()


def test_compare_images_for_refined_version(tmp_path: Path) -> None:
    store = jobs.LocalStore(tmp_path)
    ply = tmp_path / "a.ply"
    ply.write_bytes(b"ply")
    v1 = add_version(store, "s", {"ply": ply}, mode="reconstruction")
    v2 = add_version(store, "s", {"ply": ply}, mode="refine", parent=1,
                     extra={"refine_job": "r1"})  # fmt: skip
    assert space_refine.compare_images(store, v1) == []
    assert space_refine.compare_images(store, v2) == []  # job folder missing
    (tmp_path / "refines" / "r1").mkdir(parents=True)
    for name in ["before.png", "after.png", "offpath_after.png"]:
        (tmp_path / "refines" / "r1" / name).write_bytes(b"png")
    got = space_refine.compare_images(store, v2)
    assert [c for _, c in got] == [
        "v1 (before), filmed view",
        "v2 (refined), filmed view",
        "v2 (refined), off the filmed path",
    ]


def test_revised_presets_cost_more_than_the_first_run() -> None:
    # The first Light run (1,500 steps, 60 views) took 725 s; the revision trains more.
    light = refine_settings.estimate_seconds("Light")
    assert 900 < light < 2400
    assert refine_settings.estimate_seconds("Strong") < refine_settings.MAX_S
