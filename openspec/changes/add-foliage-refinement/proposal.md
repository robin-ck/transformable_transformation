# Proposal: add-foliage-refinement

## Why
Trees, leaves and grass in landscape scenes come out blurry or as fuzzy halos, because thin, moving vegetation is hard to reconstruct from a phone video. For the academic workshop, participants need scenes that look convincing from many viewpoints; exact accuracy is not required, and plausible invented detail is acceptable. Difix3D+ (NVIDIA, CVPR 2025) cleans rendered views with a single-step diffusion model and trains the cleaned views back into the splat, which improves exactly these areas.

## What changes
- **Refine scene** action on the Scene tab: refines the open version and saves the result as a new version (the original is kept, as with every edit).
- **Refinement job** on a Modal GPU: render views between and around the training cameras, clean them with Difix (the nearest real frame as reference), add them to the training set and continue training from the scene's Gaussians. This runs in a few rounds, each moving the new views further from the real cameras.
- **Settings:** Light or Strong (rounds and extra training steps), with a GPU time and cost estimate and the same time limit as reconstruction.
- **Camera data kept:** new reconstruction jobs also store the COLMAP model and training frames, so refinement does not need to estimate poses again. Older scenes rerun COLMAP from their stored inputs first, which the estimate includes.
- **Research-only licence:** Difix (`nvidia/difix_ref`, NVIDIA licence, non-commercial) joins `RESEARCH_ONLY_LICENCES`, with an exception recorded in `openspec/project.md` like FLUX.1 Kontext. The button says "research use only".
- **Recorded:** the refined version's `run.json` records the model revision, settings and seed, and the History tab marks it as refined.

## Out of scope
- Cleaning renders only (without retraining) for screenshots and videos. It can be added later as a viewer option.
- Refining versions that contain added objects or text edits: refusal with a message (see the spec). The generated content does not match the real frames, so Difix would pull it back towards the footage.
- Training changes (MCMC, absgrad, antialiasing). These are a separate change.

## Impact
- Specs: `scene-reconstruction` (new requirement Scene refinement; modified Remote reconstruction job: stores camera data).
- Files: new `src/splat_studio/reconstruction/refine.py`, `refine_settings.py`; `reconstruction/pipeline.py`, `models.py`, `modal_app/app.py` (new `refine` function, Difix image), `space/jobs.py`, `modal_client.py`, `space/app.py`; tests in `tests/test_refine.py`, `tests/test_space.py`.
- Storage: about 50 to 150 MB extra per new scene (frames plus COLMAP model) in the HF dataset.
- Cost: not measured yet. A first guess is 10 to 25 min on an A10G or L40S ($0.20 to $0.70) per refinement; task 5.2 measures it.
- Risk: Difix's code and weights may need newer torch or diffusers than the gsplat image (torch 2.4.1). Task 2.1 checks this first, before any other work.
- Risk: invented detail. Refined versions are labelled, and the original version is always kept.
- No breaking changes.
