"""End-to-end reconstruction on one machine (runs inside the Modal GPU container)."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import colmap, errors, export, frames
from . import settings as scene_settings

VIDEO_EXT = {".mp4", ".mov"}
PHOTO_EXT = {".jpg", ".jpeg", ".png"}
MIN_FRAMES = 20


@dataclass
class Result:
    ply: Path
    splat: Path
    num_gaussians: int
    num_frames: int
    settings: dict[str, int]
    data_dir: Path | None = None  # images/ and sparse/0/ (see `camera_files`)


def classify_inputs(input_dir: Path) -> tuple[str, list[Path]]:
    """Return ("video", [file]) or ("photos", files); raises on mixed or empty input."""
    files = sorted(p for p in input_dir.rglob("*") if p.is_file())
    videos = [p for p in files if p.suffix.lower() in VIDEO_EXT]
    photos = [p for p in files if p.suffix.lower() in PHOTO_EXT]
    if len(videos) == 1 and not photos:
        return "video", videos
    if photos and not videos:
        return "photos", photos
    raise errors.ReconstructionError(
        "bad_input", "Upload either one video or a set of photos, not both or neither."
    )


# gsplat's schedule is tuned for 30,000 steps: it grows Gaussians until step 15,000 and
# resets opacities every 3,000. Cutting only --max_steps stopped Standard (7,000) while
# the scene was still growing, 1,000 steps after a reset, which left fine detail such as
# foliage soft and see-through. --steps_scaler shrinks the whole schedule instead.
GSPLAT_STEPS = 30_000
# AbsGS (gsplat's `absgrad`): grow where absolute gradients are high, so busy textures
# like leaves and grass, whose gradients cancel out on average, get split into small
# Gaussians. gsplat's docs pair it with this higher threshold (default 0.0002).
ABSGS_GROW_GRAD2D = 0.0008


def train_command(
    gsplat_dir: Path, data_dir: Path, result_dir: Path, steps: int, sharp_foliage: bool = False
) -> list[str]:
    """`sharp_foliage` turns on AbsGS (scene setting, off by default)."""
    # +0.5 so gsplat's int(30,000 * scaler) gives exactly `steps`, not one fewer.
    scaler = (steps + 0.5) / GSPLAT_STEPS
    absgs = ["--strategy.absgrad", "--strategy.grow_grad2d", str(ABSGS_GROW_GRAD2D)]
    return [
        "python", str(gsplat_dir / "examples" / "simple_trainer.py"), "default",
        "--data_dir", str(data_dir), "--result_dir", str(result_dir),
        "--data_factor", "1", "--steps_scaler", repr(scaler),
        "--max_steps", str(GSPLAT_STEPS), "--save_steps", str(GSPLAT_STEPS),
        "--ply_steps", str(GSPLAT_STEPS), "--save_ply",
        *(absgs if sharp_foliage else []),
        "--disable_viewer",
    ]  # fmt: skip


def find_ply(result_dir: Path) -> Path:
    plys = sorted((result_dir / "ply").glob("*.ply"), key=lambda p: p.stat().st_mtime)
    if not plys:
        raise errors.training_failed("trainer finished without writing a .ply file")
    return plys[-1]


def prepare_data(
    input_dir: Path,
    work_dir: Path,
    settings: dict | None = None,
    on_stage: Callable[[str, float], None] | None = None,
) -> tuple[Path, int, dict[str, int]]:
    """Frames -> poses: a gsplat data dir (`images/`, `sparse/0/`). Raises ReconstructionError.

    Returns the data dir, the number of frames and the full settings. Scene refinement
    (add-foliage-refinement) reruns this for scenes that did not store their camera data.
    """

    def timed(name: str, fn: Callable):
        t = time.time()
        out = fn()
        if on_stage:
            on_stage(name, time.time() - t)
        return out

    kind, files = classify_inputs(input_dir)
    photos = len(files) if kind == "photos" else None
    if photos is not None and photos < MIN_FRAMES:
        raise errors.too_few_frames(photos, MIN_FRAMES)
    try:
        s = scene_settings.check_settings(settings)
        scene_settings.check_time(s, photos)
    except ValueError as e:
        raise errors.bad_settings(str(e)) from e
    data_dir = work_dir / "data"
    images = data_dir / "images"
    images.mkdir(parents=True, exist_ok=True)

    def prepare_images() -> int:
        if kind == "video":
            return frames.extract_frames(files[0], images, s["frames"], s["max_side"])
        return frames.copy_photos(files, images, s["max_side"])

    n = timed("frames", prepare_images)
    if n < MIN_FRAMES:
        raise errors.too_few_frames(n, MIN_FRAMES)

    timed("poses", lambda: colmap.run(data_dir, sequential=kind == "video"))
    return data_dir, n, s


CAMERA_DIRS = ("sparse/0", "images")  # what `camera_files` keeps of a data dir


def camera_files(data_dir: Path, prefix: str) -> dict[str, Path]:
    """Repo paths under `prefix` for the COLMAP model and training images of `data_dir`.

    Stored with every new scene (`jobs/<id>/colmap/`), so refinement can train on the
    same cameras without estimating them again. COLMAP's database is left out (large and
    not needed for training).
    """
    out = {}
    for sub in CAMERA_DIRS:
        for f in sorted((data_dir / sub).glob("*")):
            if f.is_file():
                out[f"{prefix}/{sub}/{f.name}"] = f
    return out


def run(
    input_dir: Path,
    work_dir: Path,
    gsplat_dir: Path,
    settings: dict | None = None,
    on_stage: Callable[[str, float], None] | None = None,
) -> Result:
    """Frames -> poses -> training -> export. Raises ReconstructionError on failure.

    `settings` (`reconstruction.settings.LIMITS`) are checked before any work; missing
    keys take the default preset.
    """

    def timed(name: str, fn: Callable):
        t = time.time()
        out = fn()
        if on_stage:
            on_stage(name, time.time() - t)
        return out

    data_dir, n, s = prepare_data(input_dir, work_dir, settings, on_stage)
    result_dir = work_dir / "result"
    res = timed(
        "train",
        lambda: subprocess.run(
            train_command(gsplat_dir, data_dir, result_dir, s["steps"], s["sharp_foliage"]),
            capture_output=True,
            text=True,
        ),
    )
    if res.returncode != 0:
        raise errors.training_failed(res.stderr)
    ply = find_ply(result_dir)

    splat = work_dir / "scene.splat"
    count = timed("export", lambda: export.ply_to_splat(ply, splat))
    return Result(
        ply=ply, splat=splat, num_gaussians=count, num_frames=n, settings=s, data_dir=data_dir
    )
