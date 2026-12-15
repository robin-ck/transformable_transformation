# Tasks: add-image-lab

Built on `main` after `redesign-futures-tab` (the plan to build on `futures-settings-dialog` was dropped, see design.md). Tasks 3.x are per editor and can each be dropped: if one fails its trial, note why under it and leave it out of `EDITORS`.

## 1. Licences and registry
- [x] 1.1 Check Mage-Flow-Edit-Turbo's licence on `microsoft/Mage-Flow-Edit-Turbo`; read FLUX 3 Klein's and Qwen research licences for EU or research limits; record the outcome here
  - Read 2026-12-08 from huggingface.co/api/models and the licence files.
  - **Mage-Flow-Edit-Turbo dropped:** `microsoft/Mage-Flow-Edit-Turbo` returns 401 (model page and API), `github.com/microsoft/Mage-Flow` 404; only personal or community copies exist, with unverified provenance. Task 3.3 is not done.
  - Qwen-Image-2.1-Turbo @fc13ba1: Qwen Research License (2026-09-20): research or evaluation only, no territory exclusion, "Built with Qwen" if outputs train a distributed model. CFG 1 by default (no negative prompt). Multi-image input shown on the card but not documented in code.
  - flux-3-image-klein @3b767ff: FLUX Kommunity License v1.0: non-commercial research allowed, no territory exclusion (sanctions only), GDPR/AI Act compliance clause. Gated (auto-approve). Up to 10 reference images; guidance none. The card says to always run the 9B prompt upsampler (`flux-3-image-klein-pup`); it stays off here for memory, to be judged in the trial.
  - LLaDA-Image-Turbo @f4afc52: apache-2.0 in the card metadata, no LICENSE file in the repo. Pipeline comes from the GitHub repo's `src` package (torch 2.8, transformers 4.57.6, diffusers 0.39.0). One reference image; guidance 1.0.
  - Existing: Qwen-Image-Edit-2511's `QwenImageEditPlusPipeline` takes a list of images (max not stated) and uses true CFG 4.0 with a negative prompt at the card's 40-step settings. FLUX.2 klein 4B supports multi-reference editing (max not stated).
- [x] 1.2 `openspec/project.md`: research-only exception lines (Qwen research, FLUX Kommunity, and Mage-Flow if needed), dated
  - One line for Qwen-Image-2.1-Turbo and FLUX 3 Image Klein; Mage-Flow was dropped.
- [x] 1.3 `models.py`: `EditorSpec.max_images` (default 1) and `scene_editor` (default True); fix the "instruction editors can mask" comment; licence ids in `RESEARCH_ONLY_LICENCES`; `lab_editors()` (instruct, ordered) and `scene_editors()`; tests in `tests/test_models.py`
  - Three new editors (`qwen-image-21`, `flux3-klein`, `llada-image`), `scene_editor=False`, no mask models. `qwen-edit.max_images=3` (its pipeline takes a list); klein 4B stays 1 until 2.4. `futures.instruct_names()` now lists the editors that can mask. 2 new tests; two existing tests now allow Fast = Quality steps for lab editors and instruction editors without masking.

## 2. Shared worker path
- [x] 2.1 `editing/restyle.py`: `edit(images, prompt, seed, **options)` on the instruction editors (first image, or all where `max_images > 1`); CPU tests without weights
  - `edit_images()` checks the count against `max_images` and passes `references=` to `restyle`; Qwen-Image-Edit sends `[image, *references]`.
- [x] 2.2 `modal_app/app.py`: `_ViewRestyler.edit_images(job_id, out_prefix, main_path, ref_paths, prompt, seed, steps, negative)`: download inputs, edit, upload `result.png` and `run.json` to `out_prefix`; refuse prefixes outside `lab/`; tests in `tests/test_preview_worker.py`
  - Written, not yet run on Modal (7.1). Paths are checked with `lab.check_job_prefix` / `check_input_path`, which are tested in `tests/test_lab.py`; no worker test with a fake editor yet.
- [x] 2.3 `modal_client.submit_lab` and `JobManager.create_lab` (job kind `"lab"`, inputs uploaded once per batch); tests
  - `check_folders` also accepts `lab/<owner>/<id>` and refuses a whole `lab/<owner>`; failed lab jobs report as preview failures.
- [ ] 2.4 Trial: check whether Qwen-Image-Edit-2511 and klein 4B take several images; set their `max_images`

## 3. New editors (each droppable)
Code done for 3.1, 3.2 and 3.4 (specs, editor classes, Modal images and classes, `check_lab_image` / `check_llada_image`); left per editor: pin the diffusers and LLaDA git refs, build, import check, `warm`, trial. For each: `ModelSpec` with pinned revision, `EditorSpec` (`kind=INSTRUCT`, `scene_editor=False`, `max_images`, steps Fast/Quality), editor class in `restyle.py`, Modal image and class, import check, `warm` once, and a trial on 3 test photos (time, quality, memory).
- [ ] 3.1 Qwen-Image-2.1-Turbo (`qwen-image-21`)
- [ ] 3.2 FLUX 3 Image Klein (`flux3-klein`), prompt upsampler off
- [ ] 3.3 ~~Mage-Flow-Edit-Turbo (`mage-flow-edit`)~~ dropped, see 1.1
- [ ] 3.4 LLaDA-Image-Turbo (`llada-image`)
- [ ] 3.6 Fibo 2.0 Edit Turbo (`fibo2-edit`), plain-text prompts (no VGL); accept the gated licence with the HF token's account first. Code done; left: build, `check_fibo2_image`, `warm`, trial
- [ ] 3.7 GPT Image 2.6 Sunburst (`gpt-image-sunburst`, OpenAI API, quality max). Code done; left: create Modal secret `openai-secret` (OPENAI_API_KEY), `check_openai_image`, `warm`, trial
- [ ] 3.5 Record in this file which editors shipped, their GPUs, steps, and which use a negative prompt

## 4. Lab logic (pure, no GPU)
- [x] 4.1 `editing/lab_prompts.py`: `DEFAULTS` per editor (added text, reference wording, negative), `LABELS`, `resolve`, `clean` (length limit, only `{n}`), `sent_prompt(editor, own, n_images, texts)`; tests
  - `tests/test_lab_prompts.py`, 7 tests. No editor uses a negative prompt yet (`NEGATIVE` is empty until 3.5).
- [x] 4.2 `space/lab.py`: owner key creation and validation, folder paths, `lab_params`, editor filtering by image count, input validation (main photo, ≤ 4 references, size limits as in Futures), ownership check, gallery grouping, details markdown, delete one / delete all (inputs removed with the last result); tests in `tests/test_lab.py`
  - Inputs live in `lab/<owner>/in-<batch>/`; images are made upright RGB PNGs, at most 2048 px. `tests/test_lab.py`, 12 tests.

## 5. Space
- [x] 5.1 `space/app.py`: "Image lab" tab (images, prompt, editors with disabled notes, Speed, Seed, Run, Prompt texts with Save/Reset, What the model gets, status, gallery, details, delete, delete all with confirm); owner key in `gr.BrowserState`; privacy note
  - UI in `space/lab_tab.py` (built and wired from `app.py`). The owner key is a `gr.BrowserState` (encrypted with `LAB_BROWSER_SECRET`, else a key derived from `HF_TOKEN`, so it survives restarts) at the top level of the page: inside the tab it was never written. Models that cannot take the given number of images are removed from the choice with a note naming them and why (a CheckboxGroup cannot disable single choices). Delete all asks in a confirm row. `tests/test_lab_tab.py`, 5 tests.
- [x] 5.2 Futures: scene editor picker uses `scene_editors()`; Try editors lists the lab editors and skips non-masking ones when an object or area is given; tests in `tests/test_futures.py`
  - Default models in the Settings dialog and `viewpoints.set_future_settings` / `Setup.from_dict` use `scene_editors()`; the Futures tab's choice lists every model. Its note for models that cannot mask now says "changes the whole view". Test in `tests/test_viewpoints.py`.
- [x] 5.3 Check in the local Space: tab builds, editors enable and disable with references, prompt preview updates, two browsers see separate galleries
  - Local Space: the tab builds, the browser key is written and survives a reload, "What the model gets" follows the prompt. Run was not clicked: the local Space uses the real dataset and Modal. Two-browser separation is covered by tests only.

## 6. Check and docs
- [x] 6.1 ruff check, ruff format --check, pytest
  - ruff clean; pytest 2 failures that also fail on main on Windows (`/etc/passwd` path, cp1252 read in `test_tool_options`).
- [x] 6.2 README: Image lab section (what it does, editors and licences, privacy limits)
  - README: Image lab bullet and the `LAB_BROWSER_SECRET` secret.

## 7. Deploy
- [ ] 7.1 `modal deploy modal_app/app.py`, then the Space; one real run per shipped editor from the deployed Space
