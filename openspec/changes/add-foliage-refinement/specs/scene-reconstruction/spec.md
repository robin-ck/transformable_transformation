# Delta: scene-reconstruction

## ADDED Requirements

### Requirement: Scene refinement
The system SHALL let the user refine a reconstructed scene version with a diffusion model that cleans rendered views (Difix3D+), and SHALL save the result as a new version without changing the original. The user SHALL choose Light or Strong and SHALL see the estimated GPU time and cost before starting; settings above the per-job time limit SHALL be refused before any GPU work. Because the model's licence allows research use only, the action SHALL be labelled "research use only" and SHALL never run by default. Each refined version SHALL record the model and its revision, the settings and the seed, and SHALL be marked as refined in the History tab. Refinement MAY add Gaussians where the cleaned views need more detail, up to a cap. The user SHALL be able to compare a refined version with the version it was made from at full detail.

#### Scenario: Refine a scene
- **WHEN** the user opens version 1 of a landscape scene, picks Light and clicks "Refine scene"
- **THEN** a job is submitted, its status is shown, and on completion version 2 opens in the viewer, marked as refined, with version 1 unchanged

#### Scenario: Older scene without camera data
- **WHEN** the user refines a scene that was reconstructed before camera data was stored
- **THEN** the estimate includes pose estimation, the job estimates poses from the stored inputs first, and then refines

#### Scenario: Version with added objects or edits
- **WHEN** the open version contains added objects or text edits
- **THEN** "Refine scene" is refused with a message to refine the reconstructed version first, and no job starts

#### Scenario: Too long
- **WHEN** the chosen setting is estimated to take longer than the time limit
- **THEN** the estimate says so and "Refine scene" refuses to start

#### Scenario: Compare a refined version
- **WHEN** a refined version is open
- **THEN** the Refine tool shows full-detail renders of the same views of the version it was made from and of the refined version: one from a filmed camera and one off the filmed path

#### Scenario: Full detail in the viewer
- **WHEN** the user switches on "Full detail" for the viewer
- **THEN** the viewer shows the open version with all its Gaussians instead of the lighter merged copy, until it is switched off (view only; downloads and edits are unchanged)

#### Scenario: Refinement fails
- **WHEN** the refinement job fails (for example the model cannot be loaded)
- **THEN** the job is marked failed with a readable reason, and no new version is created

## MODIFIED Requirements

### Requirement: Remote reconstruction job
The system SHALL run reconstruction (frame extraction, camera pose estimation, Gaussian splat training) as a job on a remote GPU and SHALL return a `.ply` scene plus a viewer-ready compressed file. The user SHALL be able to choose the training steps, the number of frames taken from a video and the maximum image size, through a preset (Fast, Standard, High) or directly, and SHALL see the estimated GPU time and cost before starting. Settings whose estimated time exceeds the per-job limit SHALL be refused before any GPU work. Each job SHALL record the settings it ran with. Each job SHALL also store the camera poses and training images it used, so later steps can train on them without estimating poses again.

#### Scenario: Successful reconstruction
- **WHEN** the user clicks "Create scene" on a valid upload
- **THEN** a job is submitted, its status is shown, and on completion the scene opens in the viewer as version 1

#### Scenario: Pose estimation fails
- **WHEN** camera poses cannot be recovered (e.g. too little overlap)
- **THEN** the job is marked failed with a human-readable reason and a tip on how to film better

#### Scenario: Default settings
- **WHEN** the user creates a scene without changing the settings
- **THEN** it is trained with the Standard preset (7,000 steps, about 180 frames, 1,600 px), as before this change

#### Scenario: Faster test run
- **WHEN** the user picks Fast for a video
- **THEN** the estimate shows a shorter time and lower cost than Standard, the job runs with Fast's settings, and the Jobs table shows them

#### Scenario: Custom settings
- **WHEN** the user moves the training steps slider away from every preset
- **THEN** the preset shows Custom and the estimate updates

#### Scenario: Too long
- **WHEN** the chosen settings are estimated to take longer than 45 min
- **THEN** the estimate says so, "Create scene" refuses to start with a message to lower the steps or frames, and no input is uploaded

#### Scenario: Large photos
- **WHEN** the user uploads photos whose long side is 4,000 px with a max image size of 1,600 px
- **THEN** the photos are scaled to 1,600 px on the long side before pose estimation and training

#### Scenario: Camera data stored
- **WHEN** a reconstruction job finishes
- **THEN** the job's COLMAP model and training images are stored with the job, next to the scene files
