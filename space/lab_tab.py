"""The Image lab tab (add-image-lab): edit an uploaded photo with one or more models.

Built into the page by `app.build()` with `build_tab(...)` inside its `gr.Tabs`, and
wired with `wire(...)` after the other tabs. The logic is in `splat_studio.space.lab`
and `splat_studio.editing.lab_prompts`; this module only holds the Gradio parts.
Each browser has its own owner key (`gr.BrowserState`), so it sees only its own runs.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import gradio as gr

from splat_studio import models
from splat_studio.editing import lab_prompts
from splat_studio.space import futures, lab
from splat_studio.space.jobs import FINAL, Job, JobManager, format_elapsed

LAB_TIMEOUT_S = 10 * 60  # keep in sync with modal_app (PREVIEW_TIMEOUT_S)
TEXT_KEYS = tuple(lab_prompts.defaults())  # order of the prompt text boxes
INTRO = (
    "Edit any photo without a scene: upload a **main photo** (and, for the models that "
    "take them, up to 4 **reference images**), say what should change, tick one or more "
    "models and click **Run**. Each model makes its own result from the same photo, text "
    "and seed."
)
PRIVACY = (
    "*Your runs, uploads and saved prompt texts are private to this browser. Clearing the "
    "site data or using another browser or device loses access to them (they stay in the "
    "dataset). The dataset owner can read all lab data, and deleted files stay in the "
    "dataset's history.*"
)


def _secret() -> str:
    """Key that encrypts the owner key in the browser. Stable across restarts, or every
    browser would lose its runs at each deploy: LAB_BROWSER_SECRET, else derived from
    HF_TOKEN (never sent anywhere)."""
    given = os.environ.get("LAB_BROWSER_SECRET")
    if given:
        return given
    seed = os.environ.get("HF_TOKEN") or "splat-studio-local"
    return hashlib.sha256(f"splat-studio-lab:{seed}".encode()).hexdigest()


class Lab:
    """Per-owner job managers and the jobs this Space started (polled by the timer)."""

    def __init__(self, store) -> None:
        self.store = store
        self.managers: dict[str, JobManager] = {}
        self.final: dict[str, Job] = {}  # finished jobs never change: read them once

    def manager(self, owner: str) -> JobManager:
        owner = lab.check_owner(owner)
        if owner not in self.managers:
            self.managers[owner] = JobManager(
                self.store, prefix=lab.prefix(owner), timeout_s=LAB_TIMEOUT_S
            )
        return self.managers[owner]

    def jobs(self, owner: str) -> list[Job]:
        mgr = self.manager(owner)
        out = []
        for job_id in lab.job_folders(mgr):
            key = f"{owner}/{job_id}"
            job = self.final.get(key) or mgr.get(job_id)
            if job is None:
                continue
            if job.status in FINAL:
                self.final[key] = job
            out.append(job)
        return out

    def forget(self, owner: str, job_id: str | None = None) -> None:
        prefix = f"{owner}/"
        for key in list(self.final):
            if key == f"{owner}/{job_id}" or (job_id is None and key.startswith(prefix)):
                self.final.pop(key)

    def local(self, owner: str, *parts: str) -> Path:
        return Path(self.store.file_dir).joinpath("thumbs", "lab", owner, *parts)

    def image(self, owner: str, job: Job) -> Path | None:
        """The result's full image: the JPEG the worker returned, else result.png."""
        mgr = self.manager(owner)
        path = self.local(owner, f"{job.job_id}.jpg")
        if path.is_file():
            return path
        data = mgr.images.pop(job.job_id, None)
        if data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return path
        try:
            src = self.store.download(f"{mgr.prefix}/{job.job_id}/result.png")
        except Exception:
            return None
        return futures.thumbnail(src, path, side=futures.VIEWER_SIDE) if src else None

    def thumb(self, owner: str, job: Job) -> Path | None:
        full = self.image(owner, job)
        dest = self.local(owner, f"{job.job_id}.thumb.jpg")
        return futures.thumbnail(full, dest) if full else None


# --- handlers -----------------------------------------------------------------------


def _models_note(n_refs: int) -> str:
    _, disabled = lab.editor_choices(1 + n_refs)
    if not disabled:
        return ""
    names = "; ".join(f"{models.EDITORS[k].tag} {why}" for k, why in disabled.items())
    return f"*Not available with reference images: {names}.*"


def _model_choices(n_refs: int, ticked: list[str] | None):
    usable, _ = lab.editor_choices(1 + n_refs)
    lab_editors = models.lab_editors()
    choices = [(lab_editors[k].tag, k) for k in usable]
    value = [k for k in (ticked or []) if k in usable] or usable[:1]
    return gr.update(choices=choices, value=value)


def _refs(files) -> list[str]:
    return [getattr(f, "name", f) for f in (files or []) if f]


def _gallery(state: Lab, owner: str):
    """Tiles of this browser's finished results (newest run first) and their job ids."""
    items, keys = [], []
    for _, jobs in lab.runs(state.jobs(owner)):
        for job in jobs:
            thumb = state.thumb(owner, job)
            if thumb:
                items.append((str(thumb), f"{lab.caption(job)} · {futures.caption(job, 36)}"))
                keys.append(job.job_id)
    label = f"Your results ({len(keys)}; newest run first)" if keys else "Your results"
    return gr.update(value=items, label=label), keys


def _texts_from(values) -> dict[str, str]:
    return dict(zip(TEXT_KEYS, values, strict=True))


def make_handlers(state: Lab):
    """The tab's handlers, bound to the Space's store (`state`)."""

    def on_open(owner):
        """Page load: make the owner key if needed, then fill texts and gallery.
        Outputs: owner, gallery, tile keys, *texts."""
        try:
            owner = lab.check_owner(owner)
        except lab.LabError:
            owner = lab.new_owner_key()
        saved = lab.load_texts(state.manager(owner), owner)
        full = lab_prompts.resolve(saved)
        gallery, keys = _gallery(state, owner)
        return [owner, gallery, keys, *[full[k] for k in TEXT_KEYS]]

    def on_refs(files, ticked):
        """Reference images changed: offer only models that can take that many images.
        Outputs: models, note."""
        n = len(_refs(files))
        return _model_choices(n, ticked), _models_note(n)

    def on_sent(ticked, own, files, *texts):
        """ "What the model gets" for every ticked model."""
        if not ticked:
            return "*Tick at least one model.*"
        n = 1 + len(_refs(files))
        given = _texts_from(texts)
        lines = []
        for key in models.lab_editors():
            if key not in ticked:
                continue
            tag = models.EDITORS[key].tag
            try:
                sent = lab_prompts.sent_prompt(key, own, n, given)
            except lab_prompts.LabPromptError as e:
                return f"*{e}*"
            neg = lab_prompts.negative(key, given)
            lines.append(f"**{tag}:** {sent}" + (f"  \n*Negative:* {neg}" if neg else ""))
        return "\n\n".join(lines)

    def on_run(owner, main, files, own, ticked, seed, speed, *texts):
        """Upload the images once and start one job per ticked model.
        Outputs: status, running job ids, timer."""
        try:
            mgr = state.manager(owner)
            main_p, ref_ps, own_text, keys = lab.check_run(main, _refs(files), own, ticked)
            texts_d = lab_prompts.resolve(_texts_from(texts))
            lab_prompts.clean(texts_d)  # same checks as Save
            batch = lab.new_batch_id()
            with tempfile.TemporaryDirectory() as tmp:
                main_path, ref_paths = lab.upload_inputs(mgr, owner, batch, main_p, ref_ps,
                                                         Path(tmp))  # fmt: skip
            all_params = [
                lab.lab_params(
                    batch,
                    key,
                    own_text,
                    texts_d,
                    1 + len(ref_ps),
                    int(seed or 0),
                    speed,
                    main_path,
                    ref_paths,
                )  # fmt: skip
                for key in keys
            ]
        except (lab.LabError, lab_prompts.LabPromptError) as e:
            raise gr.Error(str(e)) from e
        jobs = [mgr.create_lab(params, own_text) for params in all_params]
        started = [j for j in jobs if j.status != "failed"]
        failed = "".join(
            f" {(j.error or {}).get('message', '')}" for j in jobs if j.status == "failed"
        )  # noqa: E501
        if not started:
            return f"❌ **Could not start.**{failed}", None, gr.Timer(active=False)
        names = ", ".join(futures.editor_tag(j) for j in started)
        msg = (f"⏳ Running {names}, seed {int(seed or 0)}. Models that were not warm "
               "start cold (1 to 3 min; the first run ever also downloads the model).")  # fmt: skip
        if failed:
            msg += f" Some models could not start:{failed}"
        return msg, ",".join(j.job_id for j in started), gr.Timer(active=True)

    def on_tick(owner, running):
        """Poll the running jobs. Outputs: status, running ids, result, details, gallery,
        tile keys, shown job, timer."""
        out = [gr.skip()] * 8
        if not running:
            out[7] = gr.Timer(active=False)
            return out
        mgr = state.manager(owner)
        waiting, lines, changed = [], [], False
        for job_id in running.split(","):
            job = mgr.get(job_id)
            if job is None:
                continue
            job = mgr.refresh(job)
            tag = futures.editor_tag(job)
            if job.status == "failed":
                err = job.error or {}
                lines.append(f"❌ **{tag} failed.** {err.get('message', '')} {err.get('tip', '')}")
            elif job.status == "done":
                image = state.image(owner, job)
                took = format_elapsed(job.elapsed(mgr.clock()))
                lines.append(f"✅ {tag}: ready {took} after the click.")
                out[2] = str(image) if image else None
                out[3] = lab.details_markdown(job)
                out[6] = job.job_id
                changed = True
            else:
                waiting.append(job_id)
                what = "⏳ Waiting for a GPU" if job.status == "queued" else "⚙️ Editing"
                lines.append(f"{what} ({tag}) ({format_elapsed(job.elapsed(mgr.clock()))})")
        if changed:
            out[4], out[5] = _gallery(state, owner)
        out[0] = "  \n".join(lines)
        remaining = ",".join(waiting) or None
        out[1] = gr.skip() if remaining == running else remaining
        out[7] = gr.Timer(active=bool(waiting))
        return out

    def on_pick(owner, keys, evt: gr.SelectData):
        """A gallery tile: show it. Outputs: result, details, shown job."""
        if evt.index is None or evt.index >= len(keys or []):
            return gr.skip(), gr.skip(), gr.skip()
        try:
            job = lab.get_own(state.manager(owner), keys[evt.index])
        except lab.LabError as e:
            raise gr.Error(str(e)) from e
        image = state.image(owner, job)
        return (str(image) if image else None), lab.details_markdown(job), job.job_id

    def _cleanup(owner: str, job_id: str | None = None) -> None:
        state.forget(owner, job_id)
        folder = state.local(owner)
        names = [f"{job_id}.jpg", f"{job_id}.thumb.jpg"] if job_id else None
        for f in folder.glob("*") if folder.is_dir() else []:
            if names is None or f.name in names:
                f.unlink(missing_ok=True)

    def on_delete(owner, shown):
        """Delete the shown result. Outputs: status, result, details, gallery, keys, shown."""
        if not shown:
            raise gr.Error("Pick a result in the gallery first.")
        try:
            lab.delete_result(state.manager(owner), shown)
        except lab.LabError as e:
            raise gr.Error(str(e)) from e
        _cleanup(owner, shown)
        gallery, keys = _gallery(state, owner)
        return "Deleted the result.", None, "", gallery, keys, None

    def on_delete_all(owner):
        """Delete everything of this browser. Outputs: status, result, details, gallery,
        keys, shown, *texts."""
        try:
            n = lab.delete_all(state.manager(owner), owner)
        except lab.LabError as e:
            raise gr.Error(str(e)) from e
        _cleanup(owner)
        gallery, keys = _gallery(state, owner)
        full = lab_prompts.defaults()
        return [f"Deleted {n} result{'s' if n != 1 else ''}, their uploads and your saved "
                "texts. Runs still being made were kept.", None, "", gallery, keys, None,
                *[full[k] for k in TEXT_KEYS]]  # fmt: skip

    def on_save_texts(owner, *texts):
        try:
            changed = lab.save_texts(state.manager(owner), owner, _texts_from(texts))
        except lab.LabError as e:
            raise gr.Error(str(e)) from e
        n = len(changed)
        return f"Saved: {n or 'no'} text{'s' if n != 1 else ''} changed from the defaults."

    def on_reset_texts(owner):
        lab.reset_texts(state.manager(owner), owner)
        full = lab_prompts.defaults()
        return ["Reset to the defaults.", *[full[k] for k in TEXT_KEYS]]

    return {
        "open": on_open, "refs": on_refs, "sent": on_sent, "run": on_run, "tick": on_tick,
        "pick": on_pick, "delete": on_delete, "delete_all": on_delete_all,
        "save_texts": on_save_texts, "reset_texts": on_reset_texts,
    }  # fmt: skip


# --- layout and wiring --------------------------------------------------------------


def owner_state() -> gr.BrowserState:
    """This browser's owner key. Create it at the top level of the page, outside the
    tabs: inside a tab it is not mounted when the page-load event sets it, and the key
    is never written to the browser."""
    return gr.BrowserState(None, storage_key="splat-studio-lab", secret=_secret())


def build_tab(owner: gr.BrowserState) -> dict:
    """The tab's components; call inside `gr.Tabs`. Returns them by name for `wire`."""
    c: dict = {"owner": owner}
    with gr.Tab("Image lab", id="lab"):
        gr.Markdown(INTRO)
        first = next(iter(models.lab_editors()))
        c["models"] = gr.CheckboxGroup(
            [(e.tag, k) for k, e in models.lab_editors().items()], value=[first],
            label="Models",
            info="One result per ticked model, same photo, text and seed, in parallel.",
        )  # fmt: skip
        c["models_note"] = gr.Markdown()
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=320):
                c["main"] = gr.Image(
                    label="Main photo (the image that changes)", type="filepath",
                    sources=["upload", "clipboard"], height=280,
                )  # fmt: skip
                c["refs"] = gr.File(
                    label=f"Reference images (optional, up to {lab.MAX_REFERENCES})",
                    file_count="multiple", file_types=["image"], height=120,
                )  # fmt: skip
                c["prompt"] = gr.Textbox(
                    label="What changes (English)", lines=2,
                    max_length=lab_prompts.MAX_PROMPT,
                    placeholder="paint the walls dark green",
                )  # fmt: skip
                with gr.Row(equal_height=True):
                    c["run"] = gr.Button("Run", variant="primary", scale=2)
                    c["seed"] = gr.Number(label="Seed", value=0, precision=0, minimum=0,
                                          scale=1, min_width=90)  # fmt: skip
                    c["speed"] = gr.Radio([("Fast", "fast"), ("Quality", "quality")],
                                          value=futures.DEFAULT_SPEED, label="Speed",
                                          scale=1, min_width=150)  # fmt: skip
                c["status"] = gr.Markdown()
                with gr.Accordion("What the model gets", open=False):
                    c["sent"] = gr.Markdown()
                with gr.Accordion("Prompt texts (added to your text)", open=False):
                    gr.Markdown(
                        "Every text the lab adds to yours, per model. Change or empty "
                        "any of them; **What the model gets** above shows the result. "
                        "Saved for this browser only; each run keeps the texts it used."
                    )  # fmt: skip
                    c["texts"] = []
                    for key in TEXT_KEYS:
                        name, when = lab_prompts.label(key)
                        c["texts"].append(gr.Textbox(
                            value=lab_prompts.defaults()[key], label=name, info=when,
                            lines=1, max_length=lab_prompts.MAX_TEXT,
                        ))  # fmt: skip
                    with gr.Row():
                        c["save_texts"] = gr.Button("Save texts", variant="primary")
                        c["reset_texts"] = gr.Button("Reset to defaults")
                    c["texts_status"] = gr.Markdown()
            with gr.Column(scale=3, min_width=320):
                c["result"] = gr.Image(label="Result (download with the arrow)",
                                       interactive=False, format="jpeg", height=420)  # fmt: skip
                with gr.Accordion("Details", open=False):
                    c["details"] = gr.Markdown()
                c["gallery"] = gr.Gallery(label="Your results", columns=4, height=320,
                                          object_fit="cover", allow_preview=False)  # fmt: skip
                with gr.Row():
                    c["delete"] = gr.Button("Delete shown result", size="sm")
                    c["delete_all"] = gr.Button("Delete all my lab runs", size="sm")
                with gr.Row(visible=False) as c["confirm_row"]:
                    gr.Markdown("Delete all your lab runs, uploads and saved texts?")
                    c["confirm_yes"] = gr.Button("Yes, delete everything", size="sm",
                                                 variant="stop")  # fmt: skip
                    c["confirm_no"] = gr.Button("Cancel", size="sm")
                gr.Markdown(PRIVACY)
        c["running"], c["keys"], c["shown"] = gr.State(None), gr.State([]), gr.State(None)
        c["timer"] = gr.Timer(1, active=False)
    return c


def wire(demo: gr.Blocks, c: dict, state: Lab, clicked) -> None:
    """Connect the tab's events. `clicked` is app.py's busy-button helper."""
    h = make_handlers(state)
    texts = c["texts"]
    quick = {"queue": False, "show_progress": "hidden"}
    demo.load(h["open"], c["owner"], [c["owner"], c["gallery"], c["keys"], *texts],
              show_progress="hidden")  # fmt: skip
    c["refs"].change(h["refs"], [c["refs"], c["models"]], [c["models"], c["models_note"]],
                     **quick)  # fmt: skip
    sent_in = [c["models"], c["prompt"], c["refs"], *texts]
    for comp in (c["models"], c["prompt"], c["refs"], *texts):
        comp.change(h["sent"], sent_in, c["sent"], **quick)
    run_in = [c["owner"], c["main"], c["refs"], c["prompt"], c["models"], c["seed"],
              c["speed"], *texts]  # fmt: skip
    clicked(c["run"], "⏳ Starting…", h["run"], run_in, [c["status"], c["running"], c["timer"]])
    c["timer"].tick(
        h["tick"], [c["owner"], c["running"]],
        [c["status"], c["running"], c["result"], c["details"], c["gallery"], c["keys"],
         c["shown"], c["timer"]],
        concurrency_limit=1, show_progress="hidden",
    )  # fmt: skip
    c["gallery"].select(h["pick"], [c["owner"], c["keys"]],
                        [c["result"], c["details"], c["shown"]])  # fmt: skip
    shown_out = [c["status"], c["result"], c["details"], c["gallery"], c["keys"], c["shown"]]
    clicked(c["delete"], "Deleting…", h["delete"], [c["owner"], c["shown"]], shown_out)
    show, hide = (lambda: gr.update(visible=True)), (lambda: gr.update(visible=False))
    c["delete_all"].click(show, None, c["confirm_row"], **quick)
    c["confirm_no"].click(hide, None, c["confirm_row"], **quick)
    c["confirm_yes"].click(hide, None, c["confirm_row"], **quick).then(
        h["delete_all"], c["owner"],
        [c["status"], c["result"], c["details"], c["gallery"], c["keys"], c["shown"], *texts],
    )  # fmt: skip
    clicked(c["save_texts"], "Saving…", h["save_texts"], [c["owner"], *texts],
            c["texts_status"])  # fmt: skip
    c["reset_texts"].click(h["reset_texts"], c["owner"], [c["texts_status"], *texts])
