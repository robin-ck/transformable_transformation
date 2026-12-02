# Tasks: add-foliage-refinement

## 1. Licence and model
- [x] 1.1 Read the Difix3D repo LICENSE and the `nvidia/difix_ref` model card; record licence, revision and commit in `models.py`, and add the licence to `RESEARCH_ONLY_LICENCES`
  - Found: the repo's LICENSE.txt holds the NVIDIA License (research or evaluation only, section 3.3) **and** the Stability AI Community licence, because Difix is fine-tuned from SD-Turbo. Both allow research use; recorded in `models.py` and `project.md`.
- [x] 1.2 Record the exception in `openspec/project.md` (Constraints), like FLUX.1 Kontext

## 2. Worker image
- [ ] 2.1 `difix_image`: install Difix, load `difix_ref` once on a GPU, fix one rendered view; decide whether gsplat needs a rebuild for a newer torch
  - Written: `difix_image` (gsplat image, torch 2.4.1, diffusers 0.25.1 as Difix pins) and `check_difix`. **Not yet run:** needs `modal run modal_app/app.py::check_difix` on a GPU. A local CPU smoke test was not possible in the cloud session.
- [x] 2.2 `reconstruct` stores the COLMAP model and training images (`jobs/{id}/colmap/`); unit test for the upload list

## 3. Refinement
- [x] 3.1 `refine_settings.py`: Light and Strong, `check_settings`, time and cost estimate (including pose estimation for older scenes), time limit; unit tests
- [x] 3.2 `refine.py`: novel cameras between and around training cameras; unit tests on a small camera set
- [x] 3.3 (code done; first GPU run in 5.2) `refine.py`: load Gaussians from `.ply`, render, fix with Difix, training loop with weighted fixed views, export
- [x] 3.4 Older scenes: rerun frames and COLMAP from the inputs, check the frame matches the stored `.ply`, store the camera data
- [x] 3.5 Modal `refine(job_id, scene_id, number, settings, seed)`: writes a new version and `run.json` (model, revision, settings, seed)

## 4. Space
- [x] 4.1 "Refine scene" on the Scene tab: Light / Strong, estimate, "research use only" label
- [x] 4.2 Refuse versions with added objects or edits, and settings over the time limit
- [x] 4.3 History tab marks refined versions; Jobs table shows refinement jobs
- [x] 4.4 `modal_client.submit_refinement`; `JobManager` records the job

## 5. Check and deploy
- [x] 5.1 ruff + pytest pass
- [ ] 5.2 Deploy Modal; refine two workshop landscape scenes (one new, one older) with Light and Strong; record times, cost and before/after screenshots here; tune the settings table in `design.md`
- [x] 5.3 README usage line

## 6. Revision after the first test run (proposal, Revision)
- [x] 6.1 (code done; first GPU run in 5.2) Densification with gsplat's `DefaultStrategy`, capped; export a changed Gaussian count
- [x] 6.2 New Light/Strong values, fixed-view weight and share; estimates from the measured times
- [x] 6.3 Worker renders compare views (filmed and off-path, before and after)
- [x] 6.4 Refine tool shows the compare views of an open refined version
- [x] 6.5 "Full detail" switch for the viewer
- [x] 6.6 Tests, ruff, README
