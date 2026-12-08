"""Image lab (add-image-lab): scene-free edits of an uploaded photo, private per browser.

The Space has no logins, so a random owner key kept in the browser (`gr.BrowserState`)
decides what a visitor sees. Everything of one browser lives under `lab/<owner>/`:
  lab/<owner>/settings.json          the changed prompt texts (`editing.lab_prompts`)
  lab/<owner>/in-<batch>/main.png    the main photo of one click of Run
  lab/<owner>/in-<batch>/ref1.png .. ref4.png   its reference images
  lab/<owner>/<job_id>/job.json      one job per ticked editor (`JobManager`,
  lab/<owner>/<job_id>/run.json      prefix "lab/<owner>", kind "lab")
  lab/<owner>/<job_id>/result.png
A job's `params` hold `batch`, `editor`, `model`, `own_prompt`, `prompt_texts` (the
full set), `sent_prompt`, `negative_prompt`, `seed`, `speed`, `steps`, `main_path` and
`ref_paths`. Handlers only ever build paths from the caller's own key, and job ids are
checked before use, so another browser's runs cannot be read or deleted.
Pure logic plus Store calls; no GPU, no Gradio.
"""

from __future__ import annotations

import re
import secrets
import time
from pathlib import Path

from splat_studio import models
from splat_studio.editing import lab_prompts

from . import futures
from .jobs import FINAL, Job, JobManager, new_job_id

MAX_REFERENCES = 4
MAX_FILE_BYTES = 20 * 1024 * 1024  # per uploaded image
MAX_SIDE = 2048  # longer side of an uploaded image after resizing
MIN_SIDE = 64
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
TOP = "lab"
INPUTS = "in-"  # input folders: lab/<owner>/in-<batch>
_OWNER = re.compile(r"^[A-Za-z0-9_-]{32,64}$")
_JOB_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")  # jobs.new_job_id
_INPUT = re.compile(r"^(main|ref[1-4])\.png$")


class LabError(ValueError):
    """A lab action cannot be done as asked; the message says why."""


# --- owner key and paths ------------------------------------------------------------


def new_owner_key() -> str:
    """A random key for a new browser (32 URL-safe characters, 192 bits)."""
    return secrets.token_urlsafe(24)


def check_owner(owner: str | None) -> str:
    """The key itself when it looks like one `new_owner_key` makes; else LabError."""
    if not owner or not _OWNER.match(owner):
        raise LabError("This browser has no lab key yet; reload the page.")
    return owner


def check_job_id(job_id: str | None) -> str:
    if not job_id or not _JOB_ID.match(job_id):
        raise LabError("This run was not found; refresh the gallery.")
    return job_id


def prefix(owner: str) -> str:
    """The job prefix of one browser: `lab/<owner>`."""
    return f"{TOP}/{check_owner(owner)}"


def settings_path(owner: str) -> str:
    return f"{prefix(owner)}/settings.json"


def inputs_folder(owner: str, batch: str) -> str:
    return f"{prefix(owner)}/{INPUTS}{check_job_id(batch)}"


def check_job_prefix(out_prefix: str, job_id: str) -> str:
    """For the worker: `out_prefix` must be `lab/<owner>/<job_id>` of this job."""
    parts = (out_prefix or "").split("/")
    if len(parts) != 3 or parts[0] != TOP or parts[2] != job_id:
        raise LabError(f"refusing to write lab output to {out_prefix!r}")
    check_owner(parts[1])
    check_job_id(job_id)
    return out_prefix


def check_input_path(path: str, out_prefix: str) -> str:
    """For the worker: an input must be `lab/<owner>/in-<batch>/{main,refN}.png` of the
    same owner as the job's output folder."""
    parts = (path or "").split("/")
    owner = out_prefix.split("/")[1] if out_prefix.count("/") == 2 else None
    if (
        len(parts) != 4
        or parts[0] != TOP
        or parts[1] != owner
        or not parts[2].startswith(INPUTS)
        or not _JOB_ID.match(parts[2][len(INPUTS):])
        or not _INPUT.match(parts[3])
    ):  # fmt: skip
        raise LabError(f"refusing to read lab input {path!r}")
    return path


# --- editors and validation ---------------------------------------------------------


def editor_choices(n_images: int) -> tuple[list[str], dict[str, str]]:
    """Lab editor keys that can run with `n_images` images (main photo included), and
    the others with the reason, e.g. {"flux-kontext": "takes one image only"}."""
    usable, disabled = [], {}
    for key, spec in models.lab_editors().items():
        if n_images <= spec.max_images:
            usable.append(key)
        elif spec.max_images == 1:
            disabled[key] = "takes one image only"
        else:
            disabled[key] = f"takes at most {spec.max_images} images"
    return usable, disabled


def check_image_file(path: str | Path | None, what: str) -> Path:
    """An uploaded image file: exists, an image suffix, not too large."""
    if not path:
        raise LabError(f"Upload {what}.")
    p = Path(path)
    if p.suffix.lower() not in IMAGE_SUFFIXES:
        raise LabError(f"{what.capitalize()} must be a PNG, JPEG or WebP image.")
    if not p.is_file():
        raise LabError(f"{what.capitalize()} could not be read; upload it again.")
    if p.stat().st_size > MAX_FILE_BYTES:
        raise LabError(f"{what.capitalize()} is larger than {MAX_FILE_BYTES // 2**20} MB.")
    return p


def check_run(
    main: str | Path | None, refs: list | None, own: str | None, editors: list[str] | None
) -> tuple[Path, list[Path], str, list[str]]:
    """Validate one click of Run; returns (main, refs, own text, editor keys in registry
    order). Raises LabError with a message for the user."""
    main_p = check_image_file(main, "a main photo")
    refs = [r for r in (refs or []) if r]
    if len(refs) > MAX_REFERENCES:
        raise LabError(f"At most {MAX_REFERENCES} reference images are allowed.")
    ref_ps = [check_image_file(r, f"reference image {i}") for i, r in enumerate(refs, 1)]
    try:
        own_text = lab_prompts.own_prompt(own)
    except lab_prompts.LabPromptError as e:
        raise LabError(str(e)) from e
    chosen = list(dict.fromkeys(editors or []))
    lab = models.lab_editors()
    unknown = [k for k in chosen if k not in lab]
    if unknown:
        raise LabError(f"Unknown editor {unknown[0]!r}; refresh the page.")
    if not chosen:
        raise LabError("Tick at least one editor.")
    usable, disabled = editor_choices(1 + len(ref_ps))
    blocked = [k for k in chosen if k in disabled]
    if blocked:
        names = ", ".join(lab[k].tag for k in blocked)
        raise LabError(f"{names} cannot use reference images; untick it or remove the references.")
    return main_p, ref_ps, own_text, [k for k in lab if k in chosen]


def prepare_image(src: Path, dest: Path) -> Path:
    """`src` as an RGB PNG at `dest`, upright (EXIF) and at most MAX_SIDE on its longer
    side. Raises LabError for an unreadable or tiny image."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise LabError(f"{Path(src).name} is not an image that can be read.") from e
    if min(img.size) < MIN_SIDE:
        raise LabError(f"{Path(src).name} is smaller than {MIN_SIDE} pixels on one side.")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, format="PNG")
    return dest


def upload_inputs(
    manager: JobManager, owner: str, batch: str, main: Path, refs: list[Path], tmp: Path
) -> tuple[str, list[str]]:
    """Prepare and upload one run's images once (all its jobs share them); returns the
    dataset paths (main, refs)."""
    folder = inputs_folder(owner, batch)
    files = {f"{folder}/main.png": prepare_image(main, Path(tmp) / "main.png")}
    for i, ref in enumerate(refs, 1):
        files[f"{folder}/ref{i}.png"] = prepare_image(ref, Path(tmp) / f"ref{i}.png")
    manager.store.upload_files(files, f"Lab inputs {batch}")
    paths = list(files)
    return paths[0], paths[1:]


def lab_params(
    batch: str,
    editor: str,
    own: str,
    texts: dict | None,
    n_images: int,
    seed: int,
    speed: str | None,
    main_path: str,
    ref_paths: list[str],
) -> dict:
    """The `params` of one lab job (see the module doc)."""
    spec = models.editor_spec(editor)
    full = lab_prompts.resolve(texts)
    try:
        steps = futures.steps_for(editor, speed)
        sent = lab_prompts.sent_prompt(editor, own, n_images, full)
    except (futures.FutureError, lab_prompts.LabPromptError) as e:
        raise LabError(str(e)) from e
    return {
        "batch": batch,
        "editor": spec.key,
        "model": spec.label,
        "own_prompt": own,
        "prompt_texts": full,
        "sent_prompt": sent,
        "negative_prompt": lab_prompts.negative(editor, full),
        "seed": int(seed),
        "speed": speed or futures.DEFAULT_SPEED,
        "steps": steps,
        "main_path": main_path,
        "ref_paths": list(ref_paths),
    }


def new_batch_id(now: float | None = None) -> str:
    return new_job_id(now if now is not None else time.time())


# --- settings -----------------------------------------------------------------------


def load_texts(manager: JobManager, owner: str) -> dict[str, str]:
    """This browser's saved (changed) texts; {} when none."""
    data = manager.store.read_json(settings_path(owner)) or {}
    return dict(data.get("texts") or {})


def save_texts(manager: JobManager, owner: str, texts: dict) -> dict[str, str]:
    """Check and save the changed texts; returns what was stored."""
    try:
        changed = lab_prompts.clean(texts)
    except lab_prompts.LabPromptError as e:
        raise LabError(str(e)) from e
    manager.store.write_json(settings_path(owner), {"texts": changed})
    return changed


def reset_texts(manager: JobManager, owner: str) -> None:
    manager.store.write_json(settings_path(owner), {"texts": {}})


# --- gallery and deletion -----------------------------------------------------------


def is_lab(job: Job) -> bool:
    return job.kind == "lab" and bool(job.params.get("batch"))


def job_folders(manager: JobManager) -> list[str]:
    """Job ids under the manager's prefix (input folders and odd names left out)."""
    return [d for d in manager.store.list_dirs(manager.prefix) if _JOB_ID.match(d)]


def runs(jobs: list[Job]) -> list[tuple[str, list[Job]]]:
    """Finished lab jobs grouped by batch, newest batch first; jobs in registry order."""
    order = list(models.EDITORS)
    groups: dict[str, list[Job]] = {}
    for job in jobs:
        if is_lab(job) and job.status == "done":
            groups.setdefault(job.params["batch"], []).append(job)

    def rank(job: Job) -> int:
        key = job.params.get("editor")
        return order.index(key) if key in order else len(order)

    for group in groups.values():
        group.sort(key=rank)
    return sorted(groups.items(), key=lambda kv: max(j.created_at for j in kv[1]), reverse=True)


def caption(job: Job) -> str:
    return futures.editor_tag(job)


def details_markdown(job: Job) -> str:
    """Prompt, sent text, inputs, editor, steps, seed and date of one lab result."""
    p = job.params
    refs = p.get("ref_paths") or []
    date = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(job.created_at))
    lines = [f"**{date}** · {futures.editor_tag(job)}"]
    lines.append(f"**Your text:** {p.get('own_prompt', '')}")
    lines.append(f"**Sent to the editor:** {p.get('sent_prompt', '')}")
    if p.get("negative_prompt"):
        lines.append(f"**Negative prompt:** {p['negative_prompt']}")
    if job.run.get("editor_prompt_rewritten"):
        lines.append(f"**Rewritten by the editor:** {job.run['editor_prompt_rewritten']}")
    extra = f" + {len(refs)} reference image(s)" if refs else ""
    lines.append(f"**Inputs:** main photo{extra}")
    model = job.run.get("model") or p.get("model")
    lines.append(f"**Editor:** {model} · {p.get('steps')} steps · seed {p.get('seed', 0)} · "
                 f"job `{job.job_id}`")  # fmt: skip
    return "  \n".join(lines)


def get_own(manager: JobManager, job_id: str) -> Job:
    """A lab job of this browser (the manager's prefix is the caller's own); LabError
    when the id is malformed or not found there."""
    job = manager.get(check_job_id(job_id))
    if job is None or not is_lab(job):
        raise LabError("This run was not found; refresh the gallery.")
    return job


def delete_result(manager: JobManager, job_id: str) -> Job:
    """Delete one finished result; its run's images go too once no other job uses them."""
    job = get_own(manager, job_id)
    if job.status not in FINAL:
        raise LabError("This result is still being made; delete it once it has finished.")
    batch = job.params["batch"]
    others = [
        other
        for other_id in job_folders(manager)
        if other_id != job.job_id
        and (other := manager.get(other_id)) is not None
        and other.params.get("batch") == batch
    ]
    folders = [f"{manager.prefix}/{job.job_id}"]
    if not others:
        folders.append(f"{manager.prefix}/{INPUTS}{batch}")
    manager.store.delete_folders(folders, f"Delete lab result {job.job_id}")
    return job


def delete_all(manager: JobManager, owner: str) -> int:
    """Delete every finished lab job, input folder and the saved texts of this browser.
    Running jobs stay (with their inputs). Returns the number of results deleted."""
    owner = check_owner(owner)
    jobs = [j for d in job_folders(manager) if (j := manager.get(d)) is not None]
    running = {j.params.get("batch") for j in jobs if j.status not in FINAL}
    done = [j for j in jobs if j.status in FINAL]
    folders = [f"{manager.prefix}/{j.job_id}" for j in done]
    for name in manager.store.list_dirs(manager.prefix):
        if name.startswith(INPUTS) and name[len(INPUTS) :] not in running:
            folders.append(f"{manager.prefix}/{name}")
    if folders:
        manager.store.delete_folders(folders, "Delete all lab runs of one browser")
    reset_texts(manager, owner)
    return len(done)
