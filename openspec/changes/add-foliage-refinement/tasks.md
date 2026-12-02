# Tasks: add-foliage-refinement

## 1. Licence and model
- [ ] 1.1 Read the Difix3D repo LICENSE and the `nvidia/difix_ref` model card; record licence, revision and commit in `models.py`, and add the licence to `RESEARCH_ONLY_LICENCES`
- [ ] 1.2 Record the exception in `openspec/project.md` (Constraints), like FLUX.1 Kontext

## 2. Worker image
- [ ] 2.1 `difix_image`: install Difix, load `difix_ref` once on a GPU, fix one rendered view; decide whether gsplat needs a rebuild for a newer torch
- [ ] 2.2 `reconstruct` stores the COLMAP model and training images (`jobs/{id}/colmap/`); unit test for the upload list

## 3. Refinement
- [ ] 3.1 `refine_settings.py`: Light and Strong, `check_settings`, time and cost estimate (including pose estimation for older scenes), time limit; unit tests
- [ ] 3.2 `refine.py`: novel cameras between and around training cameras; unit tests on a small camera set
- [ ] 3.3 `refine.py`: load Gaussians from `.ply`, render, fix with Difix, training loop with weighted fixed views, export
- [ ] 3.4 Older scenes: rerun frames and COLMAP from the inputs, check the frame matches the stored `.ply`, store the camera data
- [ ] 3.5 Modal `refine(job_id, version, settings, seed)`: writes a new version and `run.json` (model, revision, settings, seed)

## 4. Space
- [ ] 4.1 "Refine scene" on the Scene tab: Light / Strong, estimate, "research use only" label
- [ ] 4.2 Refuse versions with added objects or edits, and settings over the time limit
- [ ] 4.3 History tab marks refined versions; Jobs table shows refinement jobs
- [ ] 4.4 `modal_client.submit_refinement`; `JobManager` records the job

## 5. Check and deploy
- [ ] 5.1 ruff + pytest pass
- [ ] 5.2 Deploy Modal; refine two workshop landscape scenes (one new, one older) with Light and Strong; record times, cost and before/after screenshots here; tune the settings table in `design.md`
- [ ] 5.3 README usage line
