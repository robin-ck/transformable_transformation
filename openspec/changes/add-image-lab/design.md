# Design: add-image-lab

Written 2026-12-08 from a brainstorm with Robin. "Robin decided" marks what Robin chose; "my call" marks what Claude filled in and Robin can still change.

## Intent
A new top-level tab in the existing Space, **Image lab**, that works like Futures but does not need a scene. You upload a photo (and optionally reference images), type what should change, pick one or more image editors, and get one result per editor. Every prompt text that goes to a model is visible and editable in the tab itself.

Why: Robin did not give a reason. My reading: try and compare the edit models on any image, including before a scene exists, without the viewpoint, starter and area machinery of Futures.

## Goals
- Edit an uploaded photo with text, scene-free.
- Pick several editors at once and compare their results side by side (like "Try editors").
- Optional reference images for editors that accept several input images.
- All prompt texts shown and editable in the tab, with a live "what the model gets" preview.
- Add four newer editors, which Futures can then use too.

## Non-goals
- **SDXL** (`sdxl-depth`, `sdxl-union`) in this tab: they need a depth map from a scene. Robin decided to drop them here; Futures keeps them.
- **Object to change / drawn area / Detect objects** in this tab (my call): they would double the tab's size. They can be added later, since the instruction editors already support masking.
- A separate page or subdomain: Robin considered it and decided against it. Same Space, same container, same Caddy site.
- Turning a lab result into a scene, or a scene into a lab run.

## Anti-goals
- Futures must not change behaviour or get harder to use. The only visible change there is a longer editor list.
- The tab must not grow into a second Futures: no viewpoints, no starters, no build-on chains in v1.
- No model whose licence excludes the EU (HunyuanImage 3.0, MiniMax H3-Image).

## Constraints
- Licences: Robin decided research-only licences are allowed, as with Kontext. `openspec/project.md` gets two new exception lines (Qwen research licence, FLUX Kommunity licence), and `models.RESEARCH_ONLY_LICENCES` gets both licence ids. No new model becomes the default editor.
- Modal free credit: each new editor has its own Modal class with `max_containers=1` and the existing `WARM_S` scaledown, like the futures editors.
- The Space runs in Robin's Docker container behind Caddy. Nothing in the deployment changes.
- The Space and the Modal workers must be deployed from the same branch (README rule).

## Approaches
- **A. New tab in the Space, sharing the editor registry and workers with Futures** (Robin picked this). New editors go into `models.EDITORS`, the workers gain a scene-free entry point, and a new module holds the tab's prompt texts. The cost: the new editors also show up in Futures' picker.
- **B. Separate module with its own model list and workers.** This leaves Futures untouched, but it duplicates four editor wrappers and gives two places to pin models and licences. Rejected.
- **C. A "no scene" mode inside `futures.py`.** This is the least new code, but it fills the futures logic with no-viewpoint branches. Rejected.
- **A', a separate Gradio page on its own subdomain with the same backend.** Robin considered this, then chose to keep it in the same page.

## Inputs (Robin decided)
- **Main photo**, required. Every lab editor can use it.
- **Reference images**, optional, at most 4 (my call). When there are any, editors that take one image are disabled in the picker, with a short note saying why.
- **Your text:** what should change.
- **Editors:** tick one or more. Each ticked editor becomes its own job, with the same seed and prompt texts, running in parallel.
- Seed and Speed (Fast/Quality), as in Futures (my call).

## Editors in the lab
| Key | Model | Licence | Input images | Status |
|---|---|---|---|---|
| `flux-kontext` | FLUX.1 Kontext dev | FLUX.1 dev NC (research-only) | 1 | existing |
| `qwen-edit` | Qwen-Image-Edit-2511 + Lightning | apache-2.0 | 1 (see note) | existing |
| `flux2-klein` | FLUX.2 klein 4B | apache-2.0 | 1 (see note) | existing |
| `step1x-edit` | Step1X-Edit v1.2 | apache-2.0 | 1 | existing |
| `qwen-image-21` | Qwen/Qwen-Image-2.1-Turbo (8 steps) | qwen-research (research-only) | up to 10 | new |
| `flux3-klein` | black-forest-labs/flux-3-image-klein (16 steps, distilled) | flux-kommunity-license (research-only) | up to 10 | new |
| `mage-flow-edit` | microsoft/Mage-Flow-Edit-Turbo (4 steps) | MIT (confirm on Microsoft's repo first) | several | new |
| `llada-image` | inclusionAI/LLaDA-Image-Turbo (4 steps) | apache-2.0 | 1 | new |
| `fibo2-edit` | briaai/Fibo-2.0-edit-turbo (4 steps, added 2026-12-15) | bria-fibo, CC BY-NC 4.0 (research-only) | up to 5 | new |
| `gpt-image-sunburst` | OpenAI gpt-image-2.6-sunburst via images/edits, quality max (added 2026-12-15) | OpenAI Services Agreement (hosted API, `models.API_LICENCES`) | up to 5 (API takes 16) | new |

Note: Qwen-Image-Edit-2511 and FLUX.2 klein may accept several images in their pipelines. The builder checks this in the trial and sets `max_images` to match. Until then they count as 1.

`EditorSpec` gets `max_images: int = 1`. The lab tab lists only instruction editors (`kind == INSTRUCT`). The four new editors are added with `kind=INSTRUCT` and no `mask_models` (they are not wired to masking in v1). Futures then lists them as well, as instruction editors that cannot mask.

Facts gathered on 2026-12-08 from the Hugging Face cards (still to be pinned to revisions):
- Qwen-Image-2.1-Turbo: 7.1B, uses `QwenImage21Pipeline`, needs diffusers from git and transformers 5.17 or newer. VRAM is not stated.
- FLUX 3 Image Klein: a 5.6B transformer plus a Qwen3-VL-4B text encoder. Peak memory is about 31 GB in bf16 with the prompt upsampler off, so the upsampler stays off. Runs through diffusers ModularPipeline from git.
- Mage-Flow-Edit-Turbo: 4B, about 20 GB peak. The card documents its own `mage_flow` package.
- LLaDA-Image-Turbo: 6.5B. The card imports its pipeline from the project's own `src/`.
- Fibo 2.0 Edit Turbo (added 2026-12-15, pinned @f14db8d): an 8B transformer plus a Qwen3-VL-4B encoder, about 25 GB of bf16 weights, `BriaFibo2Pipeline` in diffusers 0.42+ (pinned 0.43.0). Gated: the HF token's account must accept Bria's form. Bria's own route writes a structured JSON (VGL) prompt with an LLM; the lab sends plain text instead (Robin's choice), which the pipeline takes as the edit instruction. Results may be weaker than Bria's for that reason.
- GPT Image 2.6 Sunburst (added 2026-12-15, Robin's choice): OpenAI's hosted model, released 2026-11-04, the detailed variant of GPT Image 2.6 (Flare is the fast one). No weights: `GptImageEditor` posts the main image and references as PNGs to `images/edits` with `quality="max"` and `size="auto"`, then resizes the result to the main image. No seed or steps. Key in the Modal secret `openai-secret`; `check_openai_image` checks it. Photos leave the pipeline for OpenAI's servers; the customer owns the output under OpenAI's Services Agreement. Quality levels and the 16-image limit come from third-party API pages; OpenAI's docs were not reachable from the build session.

## Prompt texts (Robin approved this list)
All of these are shown in the tab, in a collapsed "Prompt texts" section under the prompt:
1. **Added text**, one per editor, placed after your prompt. Defaults: "Keep everything else unchanged." for every editor, which the user can change per editor.
2. **Reference wording**, one per editor with `max_images > 1`. It is placed before your prompt when references are given, for example "Image 1 is the scene to edit. Images 2 to {n} are references." Placeholders: `{n}` (number of images) only.
3. **Negative prompt**, only for editors that actually use one at the chosen speed. The builder settles which ones in the trial. Where it is not used, the field is hidden or marked "not used".
4. **What the model gets:** a live, read-only preview of the final text per ticked editor, like Futures' "What the editor gets".

Storage (my call): the tab's own defaults live in a new module `editing/lab_prompts.py`, which follows `editing/instructions.py` (`DEFAULTS`, `LABELS`, `resolve`, `clean`, a length limit, and placeholder checks). The user's changed set is saved to the dataset as `lab/<owner_key>/settings.json` (private to that browser, see Privacy), with Save and Reset buttons. Every run stores the full resolved set in its job params, so the worker uses exactly what the user saw. The scene-level editor instructions are not used here.

## Privacy (Robin decided: private to whoever made them)
The Space has no logins, so "whoever made them" means **this browser** (my call on how):
- On first visit the lab tab creates a random owner key (`secrets.token_urlsafe`, 128 bits or more) and keeps it in the browser with Gradio's `gr.BrowserState` (localStorage). It never shows in a URL.
- All of a browser's lab data lives under `lab/<owner_key>/`. The gallery, details, delete and saved prompt texts only ever read that folder. Every handler checks that a job id belongs to the caller's key before showing or deleting it, so guessing job ids does not help.
- Clearing site data or switching browser or device loses access: the runs stay in the dataset but are no longer listed. The tab says this in one line. No "export my key" in v1.
- Delete removes the run's result **and its input images** (once no other job of the batch uses them), plus a "Delete all my lab runs" button.
- Limits, stated in the tab's help text and the README: the HF dataset keeps deleted files in its git history, and the dataset owner (Robin) can read everything in it. Squashing history to really erase files is out of scope for v1.
- No automatic expiry in v1.

## Storage of runs (my call)
- A run is one job per editor under `lab/<owner_key>/<job_id>/`, using `JobManager(prefix=f"lab/{owner_key}")` with a new job kind `"lab"`.
- Inputs are uploaded once per click to `lab/<owner_key>/inputs/<batch_id>/main.<ext>` and `ref1..ref4.<ext>`. All jobs of that click point to the same paths, so the images are not uploaded once per editor.
- Params: `batch`, `editor`, `model`, `own_prompt`, `prompt_texts` (full set), `sent_prompt`, `seed`, `speed`, `steps`, `main_path`, `ref_paths`.
- The output is `result.png` and `run.json`, as in previews.
- Gallery: results grouped by batch, newest first, with an editor tag on each tile, a details panel (prompt, sent text, editor, steps, seed, date) and a delete button (finished jobs only). This reuses `futures.thumbnail`, `data_url` and the details-markdown pattern.

## Workers
- `_ViewRestyler` gets a new `@modal.method()` `edit_images(job_id, out_prefix, main_path, ref_paths, prompt, seed, steps, negative)` that downloads the images from the dataset, calls the editor and uploads `result.png` and `run.json` to the job's folder (`out_prefix`, i.e. `lab/<owner_key>/<job_id>`, passed in by the Space). It renders nothing and needs no scene, camera or depth. The existing `render` method does not change.
- The `Editor` protocol gets `edit(images: list, prompt, seed, **options)`. The existing instruction editors implement it by passing `images[0]` (or all images where `max_images > 1`).
- Each new editor gets a Modal class and its own image if its packages conflict. The new pipelines need diffusers from git or their own packages, so expect at least one or two new images. Whether they need gsplat is the builder's call: `edit_images` does not render, so a new editor that is only used through lab and Futures-on-stored-views can skip gsplat if `render` is never called on it. Futures with a view that has no stored render does call `render`, so the simplest choice is to keep the `gsplat_image` base.
- `modal_client` gets `submit_lab(...)`. `JobManager.create_lab(...)` records and starts the job, like `create_preview`.

## UI layout (my call; the builder may adjust)
"Image lab" is a third top-level tab after "Scene":
1. **Images:** the main photo upload and a "Reference images (optional)" multi-upload.
2. **Describe the change:** the prompt box, editor checkboxes (disabled ones show why), Speed, Seed under "More options", and the Run button. Under it, "Prompt texts" (collapsed) and "What the model gets" (collapsed).
3. **Results:** a status line per job, the gallery grouped by run, and details for the selected image.

## Calls after the builder check (mine; Robin can change them)
- **Base (updated 2026-12-08):** built on `main` after `redesign-futures-tab` (Futures in its own tab, default models, seed and speed per scene in the Settings dialog). The earlier plan to build on `futures-settings-dialog` was dropped: `main` had already replaced that design (Robin decided; the old commit is on the local branch `backup/futures-settings-dialog`). The lab's prompt texts stay in the lab tab (Robin decided), not in the Settings dialog.
- **Each new editor can be dropped on its own.** Each of the four is a separate task with its own trial. The lab ships with the existing four editors plus whichever new ones pass the trial. A new editor that fails (packages clash, quality, cost) is left out and noted in the change, and does not block the rest.
- **GPU ceiling:** no bigger than what Futures already uses (Qwen-Image-Edit-2511 runs on A100-80GB/H100). The same `max_containers=1` and `WARM_S` rules apply.
- **Mage-Flow licence fallback:** if Microsoft's repo shows a research-only licence, it is allowed under Robin's general yes to research-only licences, and gets its own line in `project.md` and its own id in `RESEARCH_ONLY_LICENCES`. If the licence excludes the EU or is otherwise not usable for research, the editor is dropped.
- **Futures and the new editors:** the new editors are *not* offered as a scene's default models in the Settings dialog, because they cannot mask and the scene's first default model is the fallback for Detect. In the Futures tab they can be ticked like any model; the tab already skips models that can't mask when an object or area is given and names them. `EditorSpec` gets a flag for this (e.g. `scene_editor: bool = True`, False for the new four). The comment "Instruction editors can mask" is corrected to say only those with `mask_models` can.

## Left to the builder
- Pinned revisions, Modal GPU lists, image builds and torch/gsplat compatibility for the four new editors.
- Exact step counts and guidance per Speed, tuned in a trial on a few test photos.
- Whether Qwen-Image-Edit-2511 and klein 4B take several images, and which editors use a negative prompt.
- Error messages, the polling interval for job status, and the image size limits (follow Futures).
- Tests: pure logic in `lab_prompts.py` and the new `space/lab.py` (sent prompt, editor filtering by image count, param building, validation), like `tests/test_futures.py`. No GPU tests.
