"""Futures (add-viewpoint-futures): restyled images of saved viewpoints.

A future is a preview job (`previews/<job_id>/`, see `jobs.py`) whose `params` also hold
  viewpoint   the viewpoint id (`viewpoints.Viewpoint.id`)
  view_prefix the viewpoint's folder, whose render and depth the restyle started from
  starter     {"id", "label", "text"} of the starter direction used, or None
  own_prompt  the user's own text; `prompt` is what the editor got (starter first)
  parent      the job id of the future it was built on, or None
  editor      the `models.EDITORS` key
  object_query  "Object to change" (add-object-masking): only that object may change;
              absent when none was named. run.json's `mask` holds what was found.
  area        "Area to change" (add-area-layout): {"bounds", "cover"} of the area the
              user painted; only that area may change. The mask itself is area.png,
              written by the worker; run.json's `area` holds the crop. Absent when
              none was drawn.
  instructions  the full set of editor instruction texts (`editing.instructions`) the
              scene had when the future was made; the worker adds them to the prompt.
Old previews have no `viewpoint` and are not futures. Pure logic, no GPU.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from splat_studio import models
from splat_studio.editing import annotate, area, instructions, masking

from . import viewpoints
from .jobs import FINAL, Job, JobManager
from .viewpoints import Starter, Viewpoint

MAX_PROMPT = 300  # SDXL reads at most 77 tokens; the starter comes first, so it is kept
THUMB_SIDE = 512
VIEWER_SIDE = 1280  # image laid over the 3D viewer (sent inline as a data URL)


class FutureError(ValueError):
    """A future cannot be started as asked; the message says why."""


def compose_prompt(starter: Starter | None, own: str | None) -> str:
    """The prompt sent to the editor: the starter's text, then the user's own text."""
    own = " ".join((own or "").split())
    parts = [starter.text.strip() if starter else "", own]
    prompt = ", ".join(p for p in parts if p)
    if not prompt:
        raise FutureError("Type what should change.")
    if len(prompt) > MAX_PROMPT:
        raise FutureError(
            f"The prompt is {len(prompt)} characters long (starter included); the limit is "
            f"{MAX_PROMPT}. Shorten your text."
        )
    return prompt


SPEEDS, DEFAULT_SPEED = viewpoints.SPEEDS, viewpoints.DEFAULT_SPEED  # Settings dialog


def steps_for(editor: str | None, speed: str | None) -> int:
    """Denoising steps of `editor` for a speed ("fast" or "quality"; None: the default)."""
    spec = models.editor_spec(editor)
    speed = speed or DEFAULT_SPEED
    if speed not in SPEEDS:
        raise FutureError(f"Unknown speed {speed!r}; pick one of {', '.join(SPEEDS)}.")
    return spec.fast_steps if speed == "fast" else spec.steps


def future_params(
    vp: Viewpoint,
    view_prefix: str,
    starter: Starter | None,
    own: str | None,
    parent: Job | None = None,
    editor: str | None = None,
    speed: str | None = None,
    object_query: str | None = None,
    area_mask=None,
    texts: dict | None = None,
) -> dict:
    """The future-specific fields of the preview job's `params` (see the module doc).

    `area_mask` (bool array, the painted "Area to change") limits the change to that area;
    it cannot be combined with `object_query`. `texts` are the scene's changed editor
    instructions (`Setup.instructions`); the future stores the full set."""
    spec = models.editor_spec(editor)
    if parent is not None and parent.params.get("viewpoint") != vp.id:
        raise FutureError("A future can only be built on a future of the same viewpoint.")
    try:
        named = masking.object_phrases(object_query)
    except masking.MaskError as e:
        raise FutureError(str(e)) from e
    if named and not spec.can_mask:
        raise FutureError(
            f"Only instruction editors ({instruct_names()}) can limit changes to an object; "
            f"this scene uses {spec.name}. Leave 'Object to change' empty, or pick one of "
            "them under Settings."
        )
    extra = {"object_query": " ".join(object_query.split())} if named else {}
    if area_mask is not None and np.asarray(area_mask).any():
        if named:
            raise FutureError(
                "Use either 'Object to change' or a drawn area, not both. Clear one of them."
            )
        if not spec.can_mask:
            raise FutureError(
                f"Only instruction editors ({instruct_names()}) can limit changes to a drawn "
                f"area; this scene uses {spec.name}. Clear the drawing, or pick one of them "
                "under Settings."
            )
        try:
            extra["area"] = area.summary(area_mask)
        except area.AreaError as e:
            raise FutureError(str(e)) from e
    return {
        "viewpoint": vp.id,
        "view_prefix": view_prefix,
        "starter": {"id": starter.id, "label": starter.label, "text": starter.text}
        if starter
        else None,
        "own_prompt": " ".join((own or "").split()),
        "parent": parent.job_id if parent else None,
        "editor": spec.key,
        "model": spec.label,
        "speed": speed or DEFAULT_SPEED,
        "steps": steps_for(spec.key, speed),
        "instructions": instructions.resolve(texts),
        **extra,
    }


def sent_preview(
    starter: Starter | None,
    own: str | None,
    editor: str | None,
    object_query: str | None = None,
    has_area: bool = False,
    texts: dict | None = None,
) -> str:
    """Markdown of exactly what the editor will get for these inputs (the prompt with the
    scene's instructions added, and SDXL's negative prompt), shown under the prompt."""
    spec = models.editor_spec(editor)
    try:
        prompt = compose_prompt(starter, own)
    except FutureError:
        return "*Type what should change to see what the editor gets.*"
    texts = instructions.resolve(texts)
    if not spec.can_mask:
        object_query, has_area = None, False
    try:
        sent = instructions.editor_prompt(prompt, object_query, has_area, texts)
    except masking.MaskError as e:
        return f"*{e}*"
    lines = [f"**Sent to {spec.name}:** {sent}"]
    if spec.key == "sdxl-depth":
        lines.append(f"**Negative prompt:** {texts['negative'] or '(none)'}")
    elif spec.key == "sdxl-union":
        lines.append("**Negative prompt:** not used (Lightning runs without guidance)")
    elif spec.key == "step1x-edit":
        lines.append("Step1X rewrites this prompt first; the future's details show both.")
    return "  \n".join(lines)


def instruct_names() -> str:
    """Short names of the editors that can limit changes to an object or area, for
    messages: "Kontext, Qwen, ..." (Image lab editors are instruction editors too, but
    cannot mask, add-image-lab)."""
    return ", ".join(s.tag for s in models.EDITORS.values() if s.can_mask)


def editor_tag(job: Job) -> str:
    """Short editor name of a future, for gallery tiles and Compare (add-futures-editors).
    Unknown keys (an editor removed later) show the stored key."""
    key = job.params.get("editor") or models.DEFAULT_EDITOR
    return models.EDITORS[key].tag if key in models.EDITORS else key


def try_editors(keys: list[str] | None, limited: bool) -> tuple[list[str], list[str]]:
    """ "Try editors" (add-futures-editors): the editor keys to start, in registry order
    without duplicates, and the names of those skipped because an object or area is
    given (`limited`) and they cannot mask. Unknown keys raise FutureError."""
    chosen = list(dict.fromkeys(keys or []))
    unknown = [k for k in chosen if k not in models.EDITORS]
    if unknown:
        raise FutureError(f"Unknown editor {unknown[0]!r}; refresh the page.")
    if not chosen:
        raise FutureError("Tick at least one editor to try.")
    run = [k for k in models.EDITORS if k in chosen]
    skipped = [models.EDITORS[k].tag for k in run if limited and not models.EDITORS[k].can_mask]
    run = [k for k in run if not (limited and not models.EDITORS[k].can_mask)]
    if not run:
        raise FutureError(
            f"None of the ticked editors can limit changes to an object or area; tick one "
            f"of {instruct_names()}, or clear 'Object to change' and the drawing."
        )
    return run, skipped


def detect_query(editor: str | None, object_query: str | None) -> str:
    """The query for "Detect objects" (add-detection-preview), whitespace normalised.
    Raises FutureError when nothing is named or the editor cannot mask."""
    spec = models.editor_spec(editor)
    try:
        named = masking.object_phrases(object_query)
    except masking.MaskError as e:
        raise FutureError(str(e)) from e
    if not named:
        raise FutureError("Type the object to look for in 'Object to change' first.")
    if not spec.can_mask:
        raise FutureError(
            f"Only instruction editors ({instruct_names()}) can detect objects; this scene "
            f"uses {spec.name}. Pick one of them under Settings."
        )
    return " ".join(object_query.split())


def is_limited(params: dict) -> bool:
    """True when only part of the view could change (an object query or a drawn area),
    so the future has a mask.png and a "Changed area" image."""
    return bool(params.get("object_query") or params.get("area"))


def summary(params: dict) -> str:
    """Short name of a future: the user's own text, else the starter's label."""
    own = params.get("own_prompt") or ""
    starter = (params.get("starter") or {}).get("label")
    return (own or starter or params.get("prompt") or "")[:80]


def is_future(job: Job) -> bool:
    return job.kind == "preview" and bool(job.params.get("viewpoint"))


def viewpoint_futures(jobs: list[Job], vp_id: str | None) -> list[Job]:
    """Finished futures of one viewpoint, newest first (failed and running ones left out)."""
    mine = [j for j in jobs if is_future(j) and j.params["viewpoint"] == vp_id]
    return sorted((j for j in mine if j.status == "done"), key=lambda j: j.created_at, reverse=True)


class FutureIndex:
    """The preview jobs of the dataset, keeping finished records in memory.

    Finished jobs never change, so a refresh reads only folders it has not seen finished.
    """

    def __init__(self, manager: JobManager) -> None:
        self.manager = manager
        self.final: dict[str, Job] = {}

    def put(self, job: Job) -> None:
        if job.status in FINAL:
            self.final[job.job_id] = job

    def jobs(self) -> list[Job]:
        out = []
        for job_id in self.manager.store.list_dirs(self.manager.prefix):
            job = self.final.get(job_id) or self.manager.get(job_id)
            if job is None:
                continue
            self.put(job)
            out.append(job)
        return out


def caption(job: Job, chars: int = 48) -> str:
    """Gallery caption: the start of the future's own text (or starter label)."""
    text = summary(job.params)
    return text if len(text) <= chars else text[: chars - 1].rstrip() + "…"


def _date(t: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(t)) if t else "date unknown"


def details_markdown(job: Job, vp_name: str | None = None) -> str:
    """Full prompt, starter, date and provenance of one future (gallery, Compare)."""
    p = job.params
    starter = p.get("starter") or {}
    lines = [f"**{_date(job.created_at)}** · view **{vp_name or p.get('viewpoint', '?')}**"]
    lines.append(f"**Prompt:** {p.get('own_prompt') or '(starter only)'}")
    if starter:
        lines.append(f"**Starter:** {starter.get('label')} ({starter.get('text')})")
    if p.get("parent"):
        lines.append(f"**Built on:** future `{p['parent']}`")
    if p.get("object_query"):
        n = (job.run.get("mask") or {}).get("detections")
        found = f" ({n} found; the rest of the view is unchanged)" if n else ""
        lines.append(f"**Object to change:** {p['object_query']}{found}")
        mask = job.run.get("mask") or {}
        pairs = zip(mask.get("labels") or [], mask.get("scores") or [], strict=False)
        listed = [annotate.label_text(i, lb, sc) for i, (lb, sc) in enumerate(pairs, 1)]
        if listed:
            lines.append("**Detected:** " + " · ".join(listed))
    if p.get("area"):
        cover = p["area"].get("cover") or 0
        lines.append(f"**Area to change:** drawn, {cover:.0%} of the view (the rest is "
                     "unchanged)")  # fmt: skip
    sent = job.run.get("editor_prompt")
    if sent and sent != job.run.get("prompt"):
        lines.append(f"**Sent to the editor:** {sent}")
    if job.run.get("editor_prompt_rewritten"):  # Step1X-Edit (add-futures-editors)
        lines.append(f"**Rewritten by the editor:** {job.run['editor_prompt_rewritten']}")
    if job.run.get("negative_prompt"):
        lines.append(f"**Negative prompt:** {job.run['negative_prompt']}")
    model = job.run.get("model") or p.get("model")
    steps = f" · {p['steps']} steps" if p.get("steps") else ""
    lines.append(f"**Editor:** {model}{steps} · seed {p.get('seed', 0)} · job `{job.job_id}`")
    return "  \n".join(lines)


def detections_caption(job: Job) -> str | None:
    """ "Detected: 3 × chair, 1 × stool" for a masked future (None without detections)."""
    labels = (job.run.get("mask") or {}).get("labels")
    return annotate.detections_caption(labels) if labels else None


def thumbnail(src: Path, dest: Path, side: int = THUMB_SIDE) -> Path:
    """A JPEG copy of `src` whose longer side is at most `side` (made once, then reused)."""
    from PIL import Image

    dest = Path(dest)
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img = img.convert("RGB")
        img.thumbnail((side, side))
        img.save(dest, format="JPEG", quality=85)
    return dest


def data_url(path: Path) -> str:
    """A JPEG file as a `data:` URL, for the viewer overlay (no file route needed)."""
    import base64

    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def delete_future(index: FutureIndex, job_id: str) -> Job:
    """Delete a finished future's folder (`previews/<job_id>/`) and forget it.

    Running futures are refused (the worker would write the folder again). The image
    stays in the dataset's git history, like a deleted scene. Futures built on it keep
    their own image; their details still name it as the parent.
    """
    job = index.final.get(job_id) or index.manager.get(job_id)
    if job is None or not is_future(job):
        raise FutureError("This future was not found; refresh the gallery.")
    if job.status not in FINAL:
        raise FutureError("This future is still being made; delete it once it has finished.")
    index.manager.store.delete_folders(
        [f"{index.manager.prefix}/{job_id}"], f"Delete future {job_id}"
    )
    index.final.pop(job_id, None)
    return job
