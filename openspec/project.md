# Project: Splat Studio

## Purpose
Turn a user's video or photo set into a 3D Gaussian splat scene, view it in a browser, and change it with text prompts (add objects, edit the scene, make 2D concept previews).

## Stack
- **Interface:** Hugging Face Space (Gradio 5, Python 3.11), with an embedded web splat viewer (JavaScript, e.g. a Three.js-based splat renderer).
- **GPU compute:** Modal serverless functions (Python), called from the Space; jobs start in seconds and bill per second. Free tier: about $30 credit per month.
- **Fallback (later, optional):** Kaggle notebooks for long runs if Modal credit runs out.
- **3DGS:** `gsplat` (Apache-2.0) for training; COLMAP or a learned pose estimator for camera poses.
- **Storage:** Hugging Face Hub dataset repo (private) for inputs, scenes and job outputs.
- **Code hosting:** private GitHub repo; CI with GitHub Actions (lint + unit tests, no GPU).

## Conventions
- Python: `ruff` for lint/format, `pytest` for tests, type hints on public functions.
- Scene files: `.ply` (3DGS standard) as source of truth; compressed `.splat`/`.spz` for the viewer.
- Every edit creates a new scene version; originals are never overwritten.
- Secrets (Modal token, HF token) only in Space secrets / Modal secrets, never in the repo.

## Constraints
- Stay within Modal's free monthly credit for v1: cap job runtime and GPU type per job.
- Only open-licence models whose licence allows the intended (research) use.
  - Hosted APIs (2026-12-15, add-image-lab): GPT Image 2.6 Sunburst (OpenAI API, `models.API_LICENCES`) as an Image lab editor, never the default. Photos sent to it go to OpenAI.
  - Exception (2026-11-17): FLUX.1 Kontext dev (FLUX.1 [dev] non-commercial licence) as an optional, non-default futures editor, for research use only (`models.RESEARCH_ONLY_LICENCES`). Remove or replace it before any commercial use.
  - Exception (2026-12-02): Difix3D+ (`nvidia/difix_ref` and its code, NVIDIA License: research or evaluation use only; fine-tuned from SD-Turbo, Stability AI Community licence) for the optional "Refine scene" action, labelled "research use only" and never run by default (`models.RESEARCH_ONLY_TOOLS`). Remove or replace it before any commercial use.
  - Exception (2026-12-15, add-image-lab): Fibo 2.0 Edit Turbo (`briaai/Fibo-2.0-edit-turbo`, licence "bria-fibo", which is CC BY-NC 4.0; Bria requires a separate agreement for commercial use) as an Image lab editor, never the default, for non-commercial research use only (`models.RESEARCH_ONLY_LICENCES`). Remove or replace it before any commercial use.
  - Exception (2026-12-08, add-image-lab): Qwen-Image-2.1-Turbo (Qwen Research License) and FLUX 3 Image Klein (FLUX Kommunity License v1.0) as Image lab editors, never the default, for research use only (`models.RESEARCH_ONLY_LICENCES`). Remove or replace them before any commercial use.
- Inputs: one video (≤ 5 min, ≤ 2 GB) or 20 to 300 photos.
