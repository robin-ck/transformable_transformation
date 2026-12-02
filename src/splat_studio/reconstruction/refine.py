"""Scene refinement with Difix3D+ (add-foliage-refinement).

Progressive refinement after Difix3D+ (Wu et al., CVPR 2025), on the scene's own
Gaussians and its training cameras:

1. Novel cameras: each round moves training cameras part of the way towards a
   neighbouring camera and a little off the path (sideways, up, a small turn). Later
   rounds move further (`novel_cameras`).
2. Fix: render each novel camera and clean the render with Difix, with the nearest real
   frame as the reference image (`difix_ref`).
3. Train: continue training the Gaussians on the real frames and the fixed views (lower
   loss weight), with gsplat's densification, so blurry parts can gain Gaussians (capped).

The camera code is plain numpy (tested without a GPU). `run_refine` needs torch, gsplat
(with its examples' COLMAP parser) and Difix's pipeline; it runs in the Modal worker.
The stored `.ply` is in the frame of gsplat's `Parser(normalize=True)`, which is what
the trainer used, so the training cameras come from the same parser.
"""

from __future__ import annotations

import math
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import refine_settings

DIFIX_PROMPT = "remove degradation"  # the prompt Difix was trained with
DIFIX_TIMESTEP = 199
DIFIX_PIXELS = 1024 * 576  # Difix's training resolution (model card)
FIXED_WEIGHT = 0.6  # loss weight of a fixed view relative to a real frame
REAL_SHARE = 0.4  # share of training steps on real frames
MAX_GROWTH = 1.5  # densification stops at this many times the starting Gaussians
MAX_GAUSSIANS = 8_000_000  # and at this many (A10G memory)
GROW_STOP_BEFORE_END = 500  # steps at the end without growing, so new Gaussians settle
COMPARE_FILES = ("before.png", "after.png", "offpath_before.png", "offpath_after.png")
MIN_FRAME_PSNR = 18.0  # dB; a training view of a matching frame is normally above 22
MAX_TURN_DEG = 0.5  # novel-view turn per percent of offset in the last round
REF_MAX_ANGLE_DEG = 60.0  # reference frames must look roughly the same way


# --- cameras (numpy) ------------------------------------------------------------------


def _rotation_to_quat(r: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    m = r
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def _quat_to_rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def slerp_rotation(r0: np.ndarray, r1: np.ndarray, t: float) -> np.ndarray:
    """Rotation `t` of the way from `r0` to `r1` (spherical interpolation)."""
    q0, q1 = _rotation_to_quat(r0), _rotation_to_quat(r1)
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        theta = math.acos(dot)
        q = (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / math.sin(theta)
    return _quat_to_rotation(q)


def camera_spread(c2ws: np.ndarray) -> float:
    """Typical distance of the cameras from their centre (median), at least 1e-6."""
    pos = c2ws[:, :3, 3]
    return max(float(np.median(np.linalg.norm(pos - np.median(pos, axis=0), axis=1))), 1e-6)


def nearest_neighbours(c2ws: np.ndarray) -> np.ndarray:
    """Index of each camera's nearest other camera (by position)."""
    pos = c2ws[:, :3, 3]
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return np.argmin(d, axis=1)


@dataclass(frozen=True)
class NovelCamera:
    c2w: np.ndarray  # 4x4, OpenCV axes (x right, y down, z forward), like gsplat's parser
    source: int  # training camera it was made from (its K and image size are used)
    reference: int  # nearest training camera looking the same way (Difix's reference)


def reference_index(c2w: np.ndarray, c2ws: np.ndarray) -> int:
    """The nearest training camera whose view direction is within `REF_MAX_ANGLE_DEG`."""
    pos = c2ws[:, :3, 3]
    d = np.linalg.norm(pos - c2w[:3, 3], axis=1)
    facing = c2ws[:, :3, 2] @ c2w[:3, 2] >= math.cos(math.radians(REF_MAX_ANGLE_DEG))
    if facing.any():
        d = np.where(facing, d, np.inf)
    return int(np.argmin(d))


def _turn(c2w_rot: np.ndarray, yaw: float) -> np.ndarray:
    """Turn a camera about its own up axis (-y in OpenCV axes) by `yaw` radians."""
    c, s = math.cos(yaw), math.sin(yaw)
    about_y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return c2w_rot @ about_y


def novel_cameras(
    c2ws: np.ndarray, round_index: int, rounds: int, views: int, offset_pct: int, seed: int = 0
) -> list[NovelCamera]:
    """`views` novel cameras for round `round_index` (1-based) of `rounds`.

    Each starts from a training camera, moves up to half-way towards its nearest
    neighbour, then sideways (up to `offset_pct` percent of the camera spread in the
    last round), a little up, and turns a little. Earlier rounds move less.
    """
    c2ws = np.asarray(c2ws, dtype=np.float64)
    n = len(c2ws)
    if n < 2:
        raise ValueError("need at least two training cameras")
    if not 1 <= round_index <= rounds:
        raise ValueError(f"round {round_index} is not in 1..{rounds}")
    rng = np.random.default_rng([seed, round_index])
    frac = round_index / rounds
    spread = camera_spread(c2ws)
    neighbours = nearest_neighbours(c2ws)
    max_side = offset_pct / 100 * spread * frac
    max_turn = math.radians(MAX_TURN_DEG * offset_pct * frac)
    sources = rng.choice(n, size=views, replace=views > n)
    out = []
    for i in sources:
        i = int(i)
        j = int(neighbours[i])
        t = 0.5 * frac * rng.uniform(0.5, 1.0)
        rot = slerp_rotation(c2ws[i, :3, :3], c2ws[j, :3, :3], t)
        pos = (1 - t) * c2ws[i, :3, 3] + t * c2ws[j, :3, 3]
        pos = pos + rot[:, 0] * rng.uniform(-1, 1) * max_side  # sideways (camera x)
        pos = pos - rot[:, 1] * rng.uniform(0, 0.5) * max_side  # up (camera -y)
        rot = _turn(rot, rng.uniform(-1, 1) * max_turn)
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = rot, pos
        out.append(NovelCamera(c2w, i, reference_index(c2w, c2ws)))
    return out


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB of two images in [0, 1]."""
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return 99.0 if mse <= 1e-10 else 10 * math.log10(1.0 / mse)


def difix_size(width: int, height: int, pixels: int = DIFIX_PIXELS) -> tuple[int, int]:
    """Size for Difix: about `pixels`, the view's aspect, sides multiples of 16."""
    scale = math.sqrt(pixels / (width * height))
    w, h = (max(16, int(round(x * scale / 16)) * 16) for x in (width, height))
    return w, h


def rows_for(v: np.ndarray, arrays: dict[str, np.ndarray]) -> np.ndarray:
    """PLY rows for trained arrays; their count may differ from `v`'s after densification.

    Same fields as `v`; fields the trainer does not know (e.g. normals) are zero.
    """
    from splat_studio.editing.scene_edit import join_ply

    n = len(arrays["means"])
    return join_ply(v if n == len(v) else np.zeros(n, dtype=v.dtype), arrays)


# --- GPU side ---------------------------------------------------------------------------


@dataclass
class RefineResult:
    ply: Path
    splat: Path
    before: Path
    after: Path
    example: Path
    num_gaussians: int
    stats: dict = field(default_factory=dict)


class Fixer:
    """Difix (`difix_ref`), loaded once; `__call__` cleans one render with a reference."""

    def __init__(self, code_dir: Path, repo_id: str, revision: str) -> None:
        import torch

        sys.path.insert(0, str(code_dir / "src"))
        from pipeline_difix import DifixPipeline

        pipe = DifixPipeline.from_pretrained(repo_id, revision=revision, trust_remote_code=True)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe.to("cuda")
        self.torch = torch

    def __call__(self, render, reference, seed: int = 0):
        """`render`, `reference`: H,W,3 float tensors in [0, 1]; returns the fixed H,W,3."""
        import torch.nn.functional as F
        from PIL import Image

        h, w = render.shape[:2]
        size = difix_size(w, h)

        def pil(img):
            arr = (img.detach().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
            return Image.fromarray(arr).resize(size, Image.BICUBIC)

        gen = self.torch.Generator("cuda").manual_seed(seed)
        out = self.pipe(
            DIFIX_PROMPT,
            image=pil(render),
            ref_image=pil(reference),
            num_inference_steps=1,
            timesteps=[DIFIX_TIMESTEP],
            guidance_scale=0.0,
            generator=gen,
        ).images[0]
        x = self.torch.as_tensor(np.asarray(out), dtype=self.torch.float32, device="cuda") / 255
        x = F.interpolate(x.permute(2, 0, 1)[None], size=(h, w), mode="bilinear")[0]
        return x.permute(1, 2, 0).clamp(0, 1)


def load_frames(data_dir: Path, gsplat_dir: Path):
    """Training frames as gsplat's trainer saw them: (c2ws, Ks, images uint8, scene_scale).

    Uses the trainer's own parser (normalised world frame, every 8th frame held out).
    """
    sys.path.insert(0, str(gsplat_dir / "examples"))
    from datasets.colmap import Dataset, Parser

    parser = Parser(str(data_dir), factor=1, normalize=True, test_every=8)
    train = Dataset(parser, split="train")
    c2ws, ks, images = [], [], []
    for i in range(len(train)):
        d = train[i]
        c2ws.append(d["camtoworld"].numpy().astype(np.float64))
        ks.append(d["K"].numpy().astype(np.float64))
        images.append(d["image"].numpy().clip(0, 255).astype(np.uint8))
    return np.stack(c2ws), np.stack(ks), images, float(parser.scene_scale) * 1.1


def run_refine(
    ply_path: Path,
    data_dir: Path,
    gsplat_dir: Path,
    out_dir: Path,
    fixer: Fixer,
    settings: str | dict | None = None,
    seed: int = 0,
    on_stage: Callable[[str, float], None] | None = None,
    check_frames: bool = False,
) -> RefineResult:
    """Refine the scene in `ply_path` on the cameras in `data_dir`; results go to `out_dir`.

    With `check_frames` (cameras estimated again for an older scene), a training view
    must match its frame (`MIN_FRAME_PSNR`), else `errors.refine_frame_mismatch`.
    """
    import torch
    import torch.nn.functional as F

    from splat_studio.editing.edit_worker import _save, _ssim_loss
    from splat_studio.editing.scene_edit import sh_degree, split_ply

    from . import errors
    from .export import read_ply, to_splat_bytes, write_ply

    s = refine_settings.check_settings(settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)
    clock = [time.time()]

    def stage(name: str) -> None:
        if on_stage:
            on_stage(name, time.time() - clock[0])
        clock[0] = time.time()

    c2ws, ks, images, scene_scale = load_frames(data_dir, gsplat_dir)
    if len(c2ws) < 2:
        raise errors.refine_failed("fewer than two training frames")
    v = read_ply(ply_path)
    p = torch.nn.ParameterDict(
        {
            k: torch.nn.Parameter(torch.as_tensor(np.ascontiguousarray(a), device="cuda"))
            for k, a in split_ply(v).items()
        }
    )
    degree = sh_degree(1 + p["shN"].shape[1])
    stage("load_scene")

    def t(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device="cuda")

    def render(c2w: np.ndarray, k: np.ndarray, w: int, h: int):
        """Render (H,W,3) and gsplat's info (for densification)."""
        from gsplat import rasterization

        out, _, info = rasterization(
            means=p["means"],
            quats=p["quats"],
            scales=torch.exp(p["scales"]),
            opacities=torch.sigmoid(p["opacities"]),
            colors=torch.cat([p["sh0"], p["shN"]], dim=1),
            sh_degree=degree,
            viewmats=t(np.linalg.inv(c2w))[None],
            Ks=t(k)[None],
            width=w,
            height=h,
            packed=False,  # the densification strategy below reads unpacked [C, N] info
        )
        return out[0], info

    def frame(i: int):
        return torch.as_tensor(images[i], device="cuda").float() / 255

    def size(i: int) -> tuple[int, int]:
        return images[i].shape[1], images[i].shape[0]

    # Compare views (design.md): a filmed view and the furthest off-path view, rendered
    # before and after at full detail.
    off_path = novel_cameras(c2ws, s["rounds"], s["rounds"], 1, s["offset"], seed=seed)[0]

    def compare_views(tag: str) -> tuple[Path, Path, object]:
        with torch.no_grad():
            filmed = render(c2ws[0], ks[0], *size(0))[0].clamp(0, 1)
            off = render(off_path.c2w, ks[off_path.source], *size(off_path.source))[0]
        return (
            _save(filmed, out_dir / f"{tag}.png"),
            _save(off.clamp(0, 1), out_dir / f"offpath_{tag}.png"),
            filmed,
        )

    before, _, first = compare_views("before")
    match = psnr(first.cpu().numpy(), images[0] / 255)
    if check_frames and match < MIN_FRAME_PSNR:
        raise errors.refine_frame_mismatch(match)
    stage("check_frames")

    from gsplat.strategy import DefaultStrategy

    lrs = {"means": 1.6e-5 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}  # fmt: skip
    optimizers = {
        k: torch.optim.Adam([{"params": p[k], "lr": lr, "name": k}], eps=1e-15)
        for k, lr in lrs.items()
    }
    total = s["rounds"] * s["steps"]
    start = len(v)
    cap = max(start, min(int(start * MAX_GROWTH), MAX_GAUSSIANS))
    strategy = DefaultStrategy(
        refine_start_iter=0,
        refine_stop_iter=max(0, total - GROW_STOP_BEFORE_END),
        reset_every=10**9,  # an opacity reset would undo the scene's training
        refine_every=100,
    )
    strategy.check_sanity(p, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)
    ssim = _ssim_loss()
    step = [0]

    def step_on(c2w, k, w, h, target, weight: float) -> float:
        img, info = render(c2w, k, w, h)
        strategy.step_pre_backward(p, optimizers, state, step[0], info)
        loss = F.l1_loss(img, target)
        if ssim is not None:
            loss = 0.8 * loss + 0.2 * ssim(img, target)
        (weight * loss).backward()
        for o in optimizers.values():
            o.step()
            o.zero_grad(set_to_none=True)
        strategy.step_post_backward(p, optimizers, state, step[0], info, packed=False)
        if len(p["means"]) >= cap:
            strategy.refine_stop_iter = 0  # cap reached: no more growing or pruning
        step[0] += 1
        return float(loss)

    fixed: list[tuple[NovelCamera, torch.Tensor]] = []
    example = None
    loss = 0.0
    for r in range(1, s["rounds"] + 1):
        cams = novel_cameras(c2ws, r, s["rounds"], s["views"], s["offset"], seed=seed)
        with torch.no_grad():
            for n, cam in enumerate(cams):
                w, h = size(cam.source)
                img = render(cam.c2w, ks[cam.source], w, h)[0].clamp(0, 1)
                ref = frame(cam.reference)
                if ref.shape[:2] != img.shape[:2]:
                    ref = F.interpolate(ref.permute(2, 0, 1)[None], size=img.shape[:2],
                                        mode="bilinear")[0].permute(1, 2, 0)  # fmt: skip
                out = fixer(img, ref, seed=seed + r * 10_000 + n)
                if example is None:
                    _save(img, out_dir / "novel_before.png")
                    example = _save(out, out_dir / "novel_fixed.png")
                fixed.append((cam, (out * 255).round().to(torch.uint8).cpu()))
        stage(f"fix_round_{r}")
        for _ in range(s["steps"]):
            if random.random() < REAL_SHARE:
                i = random.randrange(len(c2ws))
                loss = step_on(c2ws[i], ks[i], *size(i), frame(i), 1.0)
            else:
                cam, target = fixed[random.randrange(len(fixed))]
                tgt = target.to("cuda").float() / 255
                step_on(cam.c2w, ks[cam.source], *size(cam.source), tgt, FIXED_WEIGHT)
        stage(f"train_round_{r}")

    arrays = {k: a.detach().cpu().numpy() for k, a in p.items()}
    arrays["quats"] /= np.linalg.norm(arrays["quats"], axis=1, keepdims=True) + 1e-12
    refined = rows_for(v, arrays)
    ply, splat = out_dir / "scene.ply", out_dir / "scene.splat"
    write_ply(ply, refined)
    splat.write_bytes(to_splat_bytes(refined))
    after, _, after_img = compare_views("after")
    stage("export")
    return RefineResult(
        ply=ply,
        splat=splat,
        before=before,
        after=after,
        example=example or after,
        num_gaussians=len(refined),
        stats={
            "frames": len(c2ws),
            "fixed_views": len(fixed),
            "gaussians_before": start,
            "gaussians_after": len(refined),
            "frame_psnr": round(match, 2),
            "frame_psnr_after": round(psnr(after_img.cpu().numpy(), images[0] / 255), 2),
            "loss": round(loss, 4),
            **s,
        },
    )
