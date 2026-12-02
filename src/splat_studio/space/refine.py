"""Refine scene in the Space (add-foliage-refinement): checks, estimate and wording.

The GPU work is `modal_app/app.py::refine`; this module only decides whether a version
can be refined and what it will cost, so it works without a GPU.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from splat_studio.reconstruction import refine_settings
from splat_studio.reconstruction import settings as scene_settings

from .jobs import Job, Store
from .validation import MAX_PHOTOS
from .versions import Version, refine_blocker

PRESETS = list(refine_settings.PRESETS)  # Light, Strong
INTRO = (
    "Make trees, leaves and grass look sharper from many viewpoints. Views between and "
    "around the filmed camera path are rendered, cleaned by Difix3D+ (NVIDIA) and trained "
    "back into the scene; the result is a new version and the open version is kept. "
    "The model **invents plausible detail**, so a refined scene looks convincing but is "
    "not more accurate. **Research use only** (NVIDIA licence, non-commercial)."
)
PRESET_HINT = {
    "Light": "2 rounds of 80 new views, up to 20 % off the filmed path.",
    "Strong": "4 rounds of 120 new views, up to 35 % off the path; slower.",
}
STAGE_NAMES = {"loading": "loading", "poses": "camera positions", "fixing": "cleaning views",
               "training": "training", "saving": "saving"}  # fmt: skip
# Last stage in the run log -> what the job does now.
RUN_STAGES = {
    "download_scene": "loading the camera positions",
    "download_cameras": "loading Difix",
    "download_inputs": "finding the camera positions again",
    "frames": "finding the camera positions again",
    "poses": "loading Difix",
    "load_difix": "loading the scene",
    "load_scene": "checking the scene",
    "check_frames": "cleaning new views (round 1)",
}


def has_camera_data(store: Store, scene_id: str) -> bool:
    """Whether the scene stored its COLMAP model and frames (`jobs/<id>/colmap/`)."""
    try:
        return "sparse" in store.list_dirs(f"jobs/{scene_id}/colmap")
    except Exception:  # cannot tell: estimate the slower case
        return False


def scene_photos(job: Job | None) -> int | None:
    """Photos of a photo-set scene (from its input summary), None for a video.

    An unreadable summary counts as the maximum, so the estimate stays an upper bound.
    """
    if job is None or job.kind != "photos":
        return None
    m = re.match(r"\s*(\d+)", job.summary or "")
    return int(m.group(1)) if m else MAX_PHOTOS


def scene_params(job: Job | None) -> dict:
    """The reconstruction settings a scene ran with (older scenes: none, so Standard)."""
    params = job.params if job else {}
    return {k: params[k] for k in scene_settings.LIMITS if k in params}


def stage_label(stages: list[str], rounds: int | None = None) -> str:
    """What a running refinement does now, from its run log's stage names."""
    if not stages:
        return "starting"
    last = stages[-1]
    if last.startswith("fix_round_"):
        return f"training (round {last.rsplit('_', 1)[1]})"
    if last.startswith("train_round_"):
        n = int(last.rsplit("_", 1)[1])
        return "saving" if rounds and n >= rounds else f"cleaning new views (round {n + 1})"
    return RUN_STAGES.get(last, "working")


def blocker_message(versions: list[Version], number: int | None) -> str | None:
    """Why the open version cannot be refined (shown before any job starts), or None."""
    if number is None:
        return "Pick a finished scene first."
    why = refine_blocker(versions, number)
    if why == "generated":
        return (
            f"v{number} contains added objects or text edits, which are not in the real "
            "footage, so refining would pull them back towards it. Open the reconstructed "
            "version (v1) or a refined version, refine that, then add objects or edits."
        )
    return why


def estimate_markdown(
    preset: str, camera_data: bool, job: Job | None, minutes: Callable[[float], str]
) -> tuple[str, bool]:
    """(Markdown estimate, whether the job may start). `minutes` formats seconds."""
    kwargs = {"camera_data": camera_data, "scene_settings_used": scene_params(job),
              "photos": scene_photos(job)}  # fmt: skip
    try:
        parts = refine_settings.estimate_breakdown(preset, **kwargs)
        refine_settings.check_time(preset, **kwargs)
    except ValueError as e:
        return f"⚠️ {e}", False
    total = sum(parts.values())
    detail = ", ".join(f"{STAGE_NAMES[k]} {minutes(v)}" for k, v in parts.items() if v)
    older = (
        ""
        if camera_data
        else " This scene was made before camera positions were stored, so they are "
        "found again first; if they do not match the scene, the job stops with a message."
    )
    return (
        f"⏱️ About **{minutes(total)}** on the GPU ({detail}), about "
        f"${refine_settings.estimate_usd(total):.2f}, plus any wait for a free GPU. Not "
        f"measured yet, so treat it as a rough guess.{older}",
        True,
    )


# Compare views the worker renders (design.md): file in refines/<job>/, which version, view.
COMPARE = (
    ("before.png", "parent", "filmed view"),
    ("after.png", "refined", "filmed view"),
    ("offpath_before.png", "parent", "off the filmed path"),
    ("offpath_after.png", "refined", "off the filmed path"),
)


def compare_images(store: Store, version: Version | None) -> list[tuple[Path, str]]:
    """Full-detail before/after renders of a refined version, with captions; else []."""
    if version is None or version.mode != "refine":
        return []
    meta = store.read_json(f"{version.path}/version.json") or {}
    job = meta.get("refine_job")
    if not job:
        return []
    out = []
    for name, which, view in COMPARE:
        try:
            local = store.download(f"refines/{job}/{name}")
        except Exception:  # missing or unreachable: show the others
            local = None
        if local is not None:
            number = version.parent if which == "parent" else version.number
            out.append((local, f"v{number} ({'refined' if which == 'refined' else 'before'}), "
                        f"{view}"))  # fmt: skip
    return out
