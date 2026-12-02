"""Readable failure reasons for reconstruction jobs."""

from __future__ import annotations

from dataclasses import dataclass

DETAIL_CHARS = 2000

FILMING_TIP = (
    "Tip: move slowly around the subject, keep it in view, overlap each shot by about "
    "two thirds with the previous one, avoid motion blur, and avoid shiny or blank surfaces."
)


@dataclass
class ReconstructionError(Exception):
    """A failure the user can understand and act on."""

    code: str
    message: str
    tip: str = ""
    detail: str = ""  # technical log tail for debugging; kept in run.json, not shown in the UI

    def __str__(self) -> str:
        return f"{self.message} {self.tip}".strip()

    def to_dict(self) -> dict[str, str]:
        out = {"code": self.code, "message": self.message, "tip": self.tip}
        if self.detail:
            out["detail"] = self.detail
        return out


def too_few_frames(n: int, minimum: int) -> ReconstructionError:
    return ReconstructionError(
        "too_few_frames",
        f"Only {n} usable frames were extracted; at least {minimum} are needed.",
        "Tip: upload a longer video (at least 10 seconds) or more photos.",
    )


def bad_settings(reason: str) -> ReconstructionError:
    return ReconstructionError(
        "bad_settings",
        f"The scene settings were not accepted: {reason}",
        "Tip: pick a preset (Fast, Standard or High) and try again.",
    )


def no_poses(detail: str = "") -> ReconstructionError:
    return ReconstructionError(
        "pose_failed",
        "Camera positions could not be recovered from your footage.",
        FILMING_TIP,
        detail[-DETAIL_CHARS:],
    )


def pose_tool_failed(step: str, detail: str) -> ReconstructionError:
    """COLMAP itself crashed or was misconfigured: our fault, not the footage."""
    return ReconstructionError(
        "pose_tool_failed",
        f"The camera pose step (COLMAP {step}) failed with an internal error. "
        "This is a problem on our side, not with your footage.",
        "Please try again later or report the job ID.",
        detail[-DETAIL_CHARS:],
    )


def low_registration(registered: int, total: int, min_ratio: float) -> ReconstructionError:
    return ReconstructionError(
        "pose_partial",
        f"Camera positions were found for only {registered} of {total} frames "
        f"(at least {min_ratio:.0%} needed), so the scene would be incomplete.",
        FILMING_TIP,
    )


def training_failed(detail: str) -> ReconstructionError:
    return ReconstructionError(
        "training_failed",
        "Building the splat scene failed on the GPU. Please try again later.",
        f"Technical detail: {detail[-300:]}" if detail else "",
    )


def timeout(limit_s: int) -> ReconstructionError:
    return ReconstructionError(
        "timeout",
        f"The job exceeded its runtime limit of {limit_s // 60} minutes and was stopped.",
        "Tip: use a shorter video or fewer photos.",
    )


def stopped() -> ReconstructionError:
    return ReconstructionError("stopped", "Stopped by you before it finished.")


def object_failed(detail: str) -> ReconstructionError:
    return ReconstructionError(
        "object_failed",
        "Generating the object failed on the GPU. Please try again, or reword the prompt.",
        f"Technical detail: {detail[-300:]}" if detail else "",
    )


def preview_failed(detail: str) -> ReconstructionError:
    return ReconstructionError(
        "preview_failed",
        "Making the preview failed on the GPU. Please try again.",
        f"Technical detail: {detail[-300:]}" if detail else "",
    )


def preview_empty() -> ReconstructionError:
    return ReconstructionError(
        "preview_empty",
        "The current view shows almost nothing of the scene.",
        "Tip: turn the camera towards the scene (or press Reset view) and try again.",
    )


def object_not_found(query: str) -> ReconstructionError:
    """'Object to change' (add-object-masking) found nothing in the start image."""
    return ReconstructionError(
        "object_not_found",
        f'Nothing matching "{query}" was found in this view, so nothing was changed.',
        'Tip: try another word (e.g. "chair" or "bench"), or leave "Object to change" '
        "empty to edit the whole view.",
    )


def area_empty() -> ReconstructionError:
    """'Area to change' (add-area-layout) arrived empty or too small at the worker."""
    return ReconstructionError(
        "area_empty",
        "The drawn area is empty or too small, so nothing was changed.",
        "Tip: paint over the part of the view that should change, or clear the drawing "
        "to change the whole view.",
    )


def edit_failed(detail: str) -> ReconstructionError:
    return ReconstructionError(
        "edit_failed",
        "Editing the scene failed on the GPU. Please try again, or reword the instruction.",
        f"Technical detail: {detail[-300:]}" if detail else "",
    )


def edit_empty() -> ReconstructionError:
    return ReconstructionError(
        "edit_empty",
        "The current view shows almost nothing of the scene, so there is nothing to edit.",
        "Tip: turn the camera towards the part you want to change (or press Reset view).",
    )


def region_empty() -> ReconstructionError:
    return ReconstructionError(
        "region_empty",
        "The marked region holds almost no part of the scene.",
        "Tip: drag the box over a visible surface, or edit without a region.",
    )


def model_access(repo_id: str, detail: str = "") -> ReconstructionError:
    """A gated model could not be downloaded with the configured HF token."""
    return ReconstructionError(
        "model_access",
        f"The model {repo_id} could not be downloaded.",
        f"Accept its terms on huggingface.co/{repo_id} with the account of the HF token "
        "in the Modal secret, then try again.",
        detail[-DETAIL_CHARS:],
    )


# --- scene refinement (add-foliage-refinement) ----------------------------------------


def refine_failed(detail: str) -> ReconstructionError:
    return ReconstructionError(
        "refine_failed",
        "Refining the scene failed on the GPU. The original version is unchanged.",
        f"Technical detail: {detail[-300:]}" if detail else "",
    )


def refine_not_allowed(number: int) -> ReconstructionError:
    return ReconstructionError(
        "refine_not_allowed",
        f"v{number} contains added objects or text edits, which are not in the real "
        "footage, so refining would pull them back towards it.",
        "Tip: refine the reconstructed version (v1) or a refined version first, then add "
        "objects or edits.",
    )


def refine_frame_mismatch(psnr: float) -> ReconstructionError:
    return ReconstructionError(
        "refine_frame_mismatch",
        "The camera positions found again for this older scene do not match the stored "
        f"scene (a training view matches its photo with only {psnr:.1f} dB), so it cannot "
        "be refined.",
        "Tip: create the scene again from the same footage; new scenes keep their camera "
        "positions and can always be refined.",
    )
