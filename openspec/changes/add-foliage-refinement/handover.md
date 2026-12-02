# Handover: add-foliage-refinement

## Goal
Make trees, leaves and grass in landscape splat scenes look better, for an **academic workshop**. The user (PhD researcher, NbS planning) accepts invented detail: scenes need to look convincing, not be accurate. A **research or non-commercial licence is fine**.

## Status (2026-12-02)
- Proposal drafted with the `spec-driven-dev` workflow and pushed to branch `claude/vigilant-faraday-hrp6wg`:
  `proposal.md`, `design.md`, `tasks.md`, `specs/scene-reconstruction/spec.md` in this folder.
- Approved and implemented on 2026-12-02 (branch `claude/nice-feynman-8tem8h`); see `tasks.md`.
- Open: 2.1 (`modal run modal_app/app.py::check_difix` on a GPU) and 5.2 (deploy, refine two workshop scenes, tune the settings).

## Chosen approach
Difix3D+ (NVIDIA, CVPR 2025): render novel views around the training cameras, clean them with the `nvidia/difix_ref` single-step diffusion model (nearest real frame as reference), and continue training the splat on them in rounds. The result is saved as a new scene version. Alternatives considered: GSFixer (`GVCLab/GSFixer`, video diffusion; possible later addition) and GSFix3D (no code released). Render-only fixing and training changes (gsplat MCMC, absgrad, antialiasing) are out of scope.

## Decisions the user still has to confirm
1. Light (2 rounds) and Strong (4 rounds) settings, with a cost estimate; cost not measured (guess $0.20 to $0.70).
2. New reconstructions also store the COLMAP model and frames (`jobs/{id}/colmap/`, about 50 to 150 MB each); older scenes rerun COLMAP from `jobs/{id}/input/`.
3. Only versions without added objects or text edits can be refined.
4. Difix goes into `models.RESEARCH_ONLY_LICENCES`, non-default, labelled "research use only", with an exception in `openspec/project.md` (as for FLUX.1 Kontext).

## Facts found in the code
- Training: `src/splat_studio/reconstruction/pipeline.py` calls gsplat's `examples/simple_trainer.py` (`train_command`, line 42). It starts from COLMAP points and cannot load a `.ply`, hence the custom training loop in `design.md`.
- Modal worker `reconstruct` (`modal_app/app.py:324`) uploads **only** `scenes/{id}/v1/scene.ply` and `scene.splat`; COLMAP output and frames are discarded in a temp dir.
- Settings, presets, estimate and time limits: `src/splat_studio/reconstruction/settings.py` (pattern to copy for `refine_settings.py`).
- Licence gate: `src/splat_studio/models.py:19-24` (`ALLOWED_LICENCES`, `RESEARCH_ONLY_LICENCES`); editor registry `EDITORS` at line 220.
- The gsplat image uses torch 2.4.1; `openspec/changes/add-futures-editors/design.md` describes how a separate gsplat build was planned for newer torch.
- Conventions (`openspec/project.md`): ruff + pytest, every edit makes a new version, secrets only in Space/Modal secrets, stay within Modal's free credit.

## Unverified, check first
- The Difix3D GitHub repo (`nv-tlabs/Difix3D`) LICENSE file was **not read**; only the Hugging Face cards were seen via search: `difix_ref` is for research and non-commercial use. Task 1.1.
- Whether Difix runs on torch 2.4.1. Task 2.1, before any other work.
- Exact Difix inference API and its expected reference-image input.

## Working with this user
Concise answers (max 10 sentences unless asked), cite sources, no em-dashes in prose. Do not create a PR unless asked; push only to `claude/vigilant-faraday-hrp6wg`.
