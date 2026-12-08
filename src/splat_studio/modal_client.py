"""Thin client the Space uses to start and check Modal GPU jobs.

`modal` is imported lazily so the rest of the package (and tests) work without it.
"""

from __future__ import annotations

from typing import Any

APP_NAME = "splat-studio"


def _modal() -> Any:
    import modal

    return modal


def spawn(function_name: str, *args: Any, **kwargs: Any) -> str:
    """Start a deployed Modal function in the background; returns its call id."""
    fn = _modal().Function.from_name(APP_NAME, function_name)
    return fn.spawn(*args, **kwargs).object_id


def spawn_method(class_name: str, method: str, *args: Any, **kwargs: Any) -> str:
    """Start a method of a deployed Modal class in the background; returns its call id."""
    cls = _modal().Cls.from_name(APP_NAME, class_name)
    return getattr(cls(), method).spawn(*args, **kwargs).object_id


def poll(call_id: str) -> tuple[str, dict | None]:
    """Return ("running", None) or ("finished", result) without blocking.

    Errors from the job itself (including a hit runtime cap, FunctionTimeoutError) are raised.
    """
    modal = _modal()
    call = modal.FunctionCall.from_id(call_id)
    # FunctionTimeoutError subclasses modal's TimeoutError, so it must be re-raised first.
    function_timeout = getattr(modal.exception, "FunctionTimeoutError", ())
    try:
        return "finished", call.get(timeout=0)
    except function_timeout:
        raise
    except (TimeoutError, modal.exception.TimeoutError):
        return "running", None


def cancel(call_id: str) -> None:
    """Stop a running Modal call (the GPU container stops working on it)."""
    _modal().FunctionCall.from_id(call_id).cancel()


def submit_reconstruction(job_id: str, settings: dict | None = None) -> str:
    """`settings` override the default preset (`reconstruction.settings.LIMITS`)."""
    return spawn("reconstruct", job_id, settings=settings)


def submit_refinement(
    job_id: str, scene_id: str, number: int, settings: str | dict, seed: int = 0
) -> str:
    """Refine version `number` of a scene (add-foliage-refinement; research use only)."""
    return spawn("refine", job_id, scene_id, number, settings=settings, seed=seed)


def submit_object(
    job_id: str, prompt: str, seed: int = 0, reference_path: str | None = None
) -> str:
    """`reference_path` (a dataset path) makes the worker skip text-to-image."""
    kwargs = {"reference_path": reference_path} if reference_path else {}
    return spawn_method("ObjectGenerator", "generate", job_id, prompt, seed=seed, **kwargs)


def submit_edit(
    job_id: str,
    scene_id: str,
    number: int,
    camera: dict,
    prompt: str,
    region: list[float] | None = None,
    seed: int = 0,
    budget: dict | None = None,
) -> str:
    """`budget` overrides the edit's work settings (`editing.scene_edit.BUDGET_LIMITS`)."""
    kwargs = {"budget": budget} if budget else {}
    return spawn_method(
        "SceneEditor", "edit", job_id, scene_id, number, camera, prompt,
        region=region, seed=seed, **kwargs,
    )  # fmt: skip


def submit_preview(
    job_id: str,
    scene_path: str,
    camera: dict,
    prompt: str,
    seed: int = 0,
    strength: float = 0.7,
    view_prefix: str | None = None,
    input_path: str | None = None,
    class_name: str = "PreviewRenderer",
    steps: int | None = None,
    object_query: str | None = None,
    area_png: bytes | None = None,
    instructions: dict | None = None,
) -> str:
    """A preview, or a future when `view_prefix` names a viewpoint (add-viewpoint-futures);
    `input_path` (a parent future's preview.png) is restyled instead of the render.
    `class_name` is the editor's Modal class (`models.EditorSpec.modal_class`); `steps`
    None leaves the editor's default. `object_query` limits the change to that object
    (add-object-masking; editors with `can_mask` only); `area_png` limits it to a painted
    area (add-area-layout; same editors). `instructions` are the scene's editor
    instruction texts (edit-editor-instructions)."""
    pairs = (("view_prefix", view_prefix), ("input_path", input_path), ("steps", steps),
             ("object_query", object_query), ("area_png", area_png),
             ("instructions", instructions))  # fmt: skip
    kwargs = {k: v for k, v in pairs if v}
    return spawn_method(
        class_name,
        "render",
        job_id,
        scene_path,
        camera,
        prompt,
        seed=seed,
        strength=strength,
        **kwargs,
    )


def submit_lab(
    job_id: str,
    out_prefix: str,
    main_path: str,
    ref_paths: list[str],
    prompt: str,
    class_name: str,
    seed: int = 0,
    steps: int | None = None,
    negative: str | None = None,
) -> str:
    """An Image lab edit (add-image-lab) on the editor's Modal class: no scene, no render.
    `prompt` is the full text sent (`lab_prompts.sent_prompt`)."""
    return spawn_method(
        class_name, "edit_images", job_id, out_prefix, main_path, list(ref_paths), prompt,
        seed=seed, steps=steps, negative=negative,
    )  # fmt: skip


def submit_view(
    scene_path: str, camera: dict, out_prefix: str, class_name: str = "PreviewRenderer"
) -> str:
    """Render a new viewpoint once and store it under `out_prefix`; returns the call id."""
    return spawn_method(class_name, "render_view", scene_path, camera, out_prefix)


def submit_detect(view_prefix: str, object_query: str, class_name: str) -> str:
    """ "Detect objects" (add-detection-preview): detection only, on a viewpoint's render."""
    return spawn_method(class_name, "detect", view_prefix, object_query)


def warm_preview(class_name: str = "PreviewRenderer") -> str:
    """Start a preview container ahead of a future, so its models are loaded in time."""
    return spawn_method(class_name, "warm")
