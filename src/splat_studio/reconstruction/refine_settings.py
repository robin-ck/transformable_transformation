"""Settings, time and cost of a scene refinement (add-foliage-refinement).

The user picks Light or Strong in the Space. `check_settings` also takes a dict with the
single values, so a test run (`modal run`) can try other values within `LIMITS`. The Space
checks the time limit before it starts a job, and the worker checks again before any work.
"""

from __future__ import annotations

from . import settings as scene_settings
from .cost import estimate_cost

# rounds: progressive rounds; views: novel views fixed per round; steps: training steps
# per round; offset: how far the last round's views move off the camera path, in
# percent of the camera spread (earlier rounds move less).
LIMITS: dict[str, tuple[int, int]] = {
    "rounds": (1, 6),
    "views": (10, 200),
    "steps": (200, 5000),
    "offset": (2, 40),
}
# Revised after the first run (design.md); still to be tuned on workshop scenes (5.2).
PRESETS: dict[str, dict[str, int]] = {
    "Light": {"rounds": 2, "views": 80, "steps": 3000, "offset": 20},
    "Strong": {"rounds": 4, "views": 120, "steps": 4000, "offset": 35},
}
DEFAULT_PRESET = "Light"


def check_settings(settings: str | dict | None) -> dict[str, int]:
    """Full settings from a preset name or a dict (missing keys: Light). Raises ValueError."""
    if isinstance(settings, str):
        if settings not in PRESETS:
            raise ValueError(f"unknown refinement preset {settings!r}; use {', '.join(PRESETS)}")
        return dict(PRESETS[settings])
    out = dict(PRESETS[DEFAULT_PRESET])
    for key, value in (settings or {}).items():
        if key not in LIMITS:
            raise ValueError(f"unknown refinement setting {key!r}")
        lo, hi = LIMITS[key]
        whole = isinstance(value, int) or (isinstance(value, float) and value.is_integer())
        if isinstance(value, bool) or not whole:
            raise ValueError(f"{key} must be a whole number, got {value!r}")
        n = int(value)
        if not lo <= n <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}, got {n}")
        out[key] = n
    return out


def preset_of(settings: dict) -> str | None:
    full = check_settings(settings)
    return next((name for name, p in PRESETS.items() if p == full), None)


# --- time and cost --------------------------------------------------------------------

GPU = "A10G"  # keep in sync with REFINE_GPU in modal_app/app.py
CPU_CORES = scene_settings.CPU_CORES
# Measured on the first Light run (20261202-142718-58e8ec: 5.3 M Gaussians, 140 frames,
# A10G): loading 74 s, 2.36 s per cleaned view, 0.105 s per training step, saving 45 s.
LOAD_S = 40.0  # imports, warming gsplat, loading Difix (cached on the volume)
DOWNLOAD_S = 60.0  # the scene file and the stored camera data
FIX_VIEW_S = 2.4  # render one novel view and clean it with Difix (fp32, about 1024 x 576)
TRAIN_STEP_S = 0.12  # one step; 0.105 measured, plus densification (a guess)
SAVING_S = 60.0  # export, upload and the new version
MAX_S = scene_settings.MAX_S  # the same limit as a reconstruction


def estimate_breakdown(
    settings: str | dict | None,
    *,
    camera_data: bool = True,
    scene_settings_used: dict | None = None,
    photos: int | None = None,
) -> dict[str, float]:
    """Rough GPU seconds per stage. Without stored `camera_data`, the frames and camera
    positions are estimated again with the scene's own reconstruction settings."""
    s = check_settings(settings)
    out = {"loading": LOAD_S + DOWNLOAD_S}
    if not camera_data:
        recon = scene_settings.estimate_breakdown(scene_settings_used, photos)
        out["poses"] = recon["frames"] + recon["poses"]
    out["fixing"] = s["rounds"] * s["views"] * FIX_VIEW_S
    out["training"] = s["rounds"] * s["steps"] * TRAIN_STEP_S
    out["saving"] = SAVING_S
    return out


def estimate_seconds(settings: str | dict | None, **kwargs) -> float:
    return sum(estimate_breakdown(settings, **kwargs).values())


def estimate_usd(seconds: float) -> float:
    return estimate_cost(GPU, seconds, CPU_CORES)


def check_time(settings: str | dict | None, **kwargs) -> float:
    """The estimated seconds; raises ValueError if they exceed `MAX_S`."""
    seconds = estimate_seconds(settings, **kwargs)
    if seconds > MAX_S:
        raise ValueError(
            f"This refinement would take about {seconds / 60:.0f} min on the GPU; the limit "
            f"is {MAX_S // 60} min. Pick Light instead."
        )
    return seconds
