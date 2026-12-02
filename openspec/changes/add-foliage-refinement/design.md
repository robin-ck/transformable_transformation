# Design: add-foliage-refinement

## Method (Difix3D+, progressive)
Starting from the scene's Gaussians and its training cameras:
1. **Novel cameras:** for each round, make cameras by moving each training camera a step towards its neighbours and slightly off the path (sideways and up). The step grows each round, as in Difix3D+ progressive updates.
2. **Fix:** render each novel camera with gsplat, then run Difix with the nearest training frame as the reference image (`difix_ref`).
3. **Train:** add the fixed views to the training set with a lower loss weight than the real frames, and continue training for N steps.
4. Repeat for the number of rounds, then export `.ply` and `.splat` as a new version.

| Setting | Rounds | Novel views per round | Steps per round | Offset in last round |
|---|---|---|---|---|
| Light | 2 | 80 | 3,000 | 20 % of the camera spread |
| Strong | 4 | 120 | 4,000 | 35 % of the camera spread |

Each novel view starts at a training camera, moves up to half-way to its nearest neighbour (`refine.novel_cameras`), then sideways and slightly up by up to the offset, and turns a little. 40 % of the training steps use real frames (weight 1), 60 % fixed views (weight 0.6). First version (before the revision): Light 2 x 60 views, 1,500 steps, 10 %; Strong 4 x 120, 2,500, 20 %; 50 % real frames, fixed weight 0.3; no densification. That changed too little (proposal, Revision).

## Densification
Training uses gsplat's `DefaultStrategy` (grow by 2D gradient, split or duplicate, prune transparent Gaussians), so cleaned views can add detail where the scene is blurry. Opacity resets are off (they would undo the scene's training), and growth stops at 1.5 times the starting count or 8 M Gaussians (A10G memory), and 500 steps before the end so new Gaussians settle.

## Compare views
Before training, the job renders a filmed view (the first training frame) and the first novel camera of the last round (furthest off the path), and renders both again after training: `compare_*.png` in `refines/<job>/`. The Space shows them for a refined version; they are full detail, unlike the browser viewer's merged copy.

These values are starting points and will be tuned on two workshop scenes (task 5.2).

## Training from an existing scene
`simple_trainer.py` starts from COLMAP points, not from a `.ply`. `refine.py` instead loads the scene's Gaussians from `scene.ply` and the cameras from gsplat's `Parser`/`Dataset`, and trains with `rasterization` in a small loop with gsplat's default strategy (see Densification). This avoids depending on the trainer's checkpoint format, and it works for older scenes, whose checkpoints were never stored.

## Camera data
`reconstruct` uploads `jobs/{id}/colmap/sparse/0/*` and `jobs/{id}/colmap/images/*` (the resized training frames). Refinement of an older scene first runs `frames` and `colmap` from `jobs/{id}/input/` with the job's recorded settings, then saves that camera data too, so a second refinement is cheaper. The Gaussians stay in the frame of the stored `.ply`, so the newly estimated poses must match it; if a rerun gives a different frame, refinement refuses with a message (checked by rendering one training view and comparing it to its frame, PSNR threshold).

## Model and image
- `nvidia/difix_ref` from Hugging Face, pinned to a revision; code from `github.com/nv-tlabs/Difix3D`, pinned to a commit. Licence: NVIDIA licence, research and non-commercial only (added to `RESEARCH_ONLY_LICENCES` as `nvidia-license`).
- New `difix_image` built from `gsplat_image`. If Difix needs a torch newer than 2.4.1, the image gets its own gsplat build against that torch (same approach as in `add-futures-editors`). Task 2.1 decides this.
- Difix's code pins `diffusers==0.25.1` (its UNet and VAE load as remote code from the model repo), which needs `huggingface_hub<0.26`; the image pins 0.25.2. Difix's requirements leave torch unpinned, so the image keeps torch 2.4.1 and the existing gsplat build, pending `check_difix`.

## Which versions can be refined
Only versions whose history holds no added objects or text edits (in practice v1, or an earlier refined version). Generated content does not appear in the real frames, so the real-frame loss would erase it.

## Not chosen
- GSFixer (video diffusion, VGGT geometry): may be more consistent between views, but heavier and newer. Can be added later behind the same `refine` interface.
- Fixing renders only, without retraining: cheaper, but the scene itself would not improve.
