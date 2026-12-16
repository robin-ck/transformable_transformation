# Splat Studio (transformable_transformation)

Upload a video or photos, get a 3D Gaussian splat scene, and change it with text prompts (add objects, edit the scene, 2D concept previews).

Status: early development. The tools next to the viewer (History, Objects, Edit scene, Refine, Preview) can be switched on or off for everyone under **Settings** (page footer) → **Scene tools**. See `openspec/` for the project description, specs and proposed changes.

## Architecture

- **Interface:** Hugging Face Space (Gradio) with an embedded web splat viewer.
- **GPU compute:** Modal serverless functions, called from the Space.
- **Storage:** private Hugging Face Hub dataset repo for inputs, scenes and versions.

## Development setup

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Lint, format check and tests (the same checks CI runs on every push):

```bash
ruff check .
ruff format --check .
pytest
```

## Secrets

Secrets never go into the repository. `.env` and `.modal.toml` are git-ignored.

| Secret | Used by | Where to get it |
|---|---|---|
| Modal token (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) | Space, to start GPU jobs | modal.com → Settings → API Tokens |
| Hugging Face token (`HF_TOKEN`, write access) | Space and Modal, to read/write the private dataset | huggingface.co → Settings → Access Tokens |
| Google service account key (`GOOGLE_SERVICE_ACCOUNT_JSON`) and inbox folder (`DRIVE_INBOX_FOLDER_ID`), optional | Space, for the Drive inbox | see "Drive inbox" below |
| `LAB_BROWSER_SECRET`, optional | Space, to encrypt each browser's Image lab key | any long random string; without it a key derived from `HF_TOKEN` is used. Changing it (or `HF_TOKEN` without it) makes every browser lose access to its lab runs |

**Local development**

```bash
pip install modal
modal token new
```

This stores the Modal token in `~/.modal.toml`. Set `HF_TOKEN` and `SPLAT_STUDIO_DATASET` in your shell, or put them in a `.env` file in the repo root (`KEY=value` per line); `space/app.py` reads it.

**Hugging Face Space:** Space → Settings → Variables and secrets → add `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` and `HF_TOKEN` as *secrets* (not variables).

**Modal functions:** see *GPU jobs (Modal)* below for the `huggingface-secret` Modal secret.

## GPU jobs (Modal)

GPU code lives in `modal_app/app.py`; the shared pipeline logic is in `src/splat_studio/reconstruction/`.

1. Create a private HF dataset repo (e.g. `<you>/splat-studio-data`).
2. Store the HF token and dataset name in one Modal secret:

```bash
modal secret create huggingface-secret HF_TOKEN=<your-token> SPLAT_STUDIO_DATASET=<you>/splat-studio-data
```

3. Run the GPU spike, which prints the GPU name, runtime and estimated cost:

```bash
modal run modal_app/app.py::gpu_probe
```

4. Deploy, so the Space can call the functions:

```bash
modal deploy modal_app/app.py
```

**Redeploy whenever `modal_app/app.py` changes**, including when you only test a branch locally: the Space (local or hosted) always calls the deployed Modal app, never your local copy. Deploy the worker before the Space, from a checkout of the same branch. A Space that is newer than the worker fails with errors such as `got an unexpected keyword argument`. Workers stay warm for a few minutes after a job; if one still runs old code after a deploy, stop it with `modal app stop splat-studio` and deploy again.

**Warm workers and caches.** Add object (`ObjectGenerator`), Preview (`PreviewRenderer`) and Edit scene (`SceneEditor`) keep their models loaded for `WARM_S` (5 min) after a job, so a job soon after the last one skips loading. An idle warm container still bills GPU time: up to about $0.07 (L4), $0.09 (A10G) or $0.16 (L40S) per 5 minutes (approximate). gsplat's CUDA kernels are built into the image (for A10G, L4 and L40S), so no job compiles them; the first deploy after this change rebuilds the image, which takes several minutes. Scene files that Edit scene and Preview read are cached on the `splat-studio-models` volume under `scene-cache/` (capped at 10 GB, least recently used versions go first); an edit also caches the version it creates, so editing it again skips the download.

Reconstruction reads inputs from `jobs/<job_id>/input/` in the dataset and writes `scenes/<job_id>/v1/scene.ply`, `scene.splat` and a run log with stage timings and estimated cost to `jobs/<job_id>/run.json`. GPU prices in `reconstruction/cost.py` are approximate; check modal.com/pricing.

## Space (Gradio UI)

The Space lives in `space/`; the logic it uses is in `src/splat_studio/space/`.

Run it locally (needs `pip install "gradio>=5,<6" huggingface_hub modal`):

```bash
python space/app.py
```

Run `modal deploy modal_app/app.py` from the same checkout first if `modal_app/app.py` changed (see above). With `SPLAT_STUDIO_DATASET` and `HF_TOKEN` set, jobs are stored in the HF dataset; without them, in `./local_data` (UI work only, since the Modal job reads its inputs from HF Hub).

Deploy to a Hugging Face Space (Gradio SDK) by uploading `space/` as the Space root and the package next to it:

```bash
python scripts/write_build_info.py
hf upload <you>/splat-studio space/ . --repo-type space
hf upload <you>/splat-studio src/splat_studio splat_studio --repo-type space
```

`write_build_info.py` records the version, branch, commit and commit date shown at the top of **Settings** (locally, git is read directly). Then add the four secrets (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `HF_TOKEN`, `SPLAT_STUDIO_DATASET`) in the Space settings (plus the two Drive secrets for the optional Drive inbox, below), and make sure `modal deploy modal_app/app.py` has been run.

### Drive inbox (optional)

Large uploads from a phone browser break when the tab goes to the background. With the Drive inbox, the phone's Google Drive app does the upload (it keeps going in the background and resumes by itself) and the Space fetches the file from there.

Set up once:

1. In the Google Cloud console, create a project, enable the **Google Drive API**, and create a **service account** (no roles needed). Under the account's Keys, add a JSON key and download it.
2. In Google Drive, share the inbox folder with the service account's e-mail address (`…@….iam.gserviceaccount.com`) as **Editor**.
3. In the Space settings, add the secrets `GOOGLE_SERVICE_ACCOUNT_JSON` (the whole content of the key file) and `DRIVE_INBOX_FOLDER_ID` (the folder's id or its link), then restart the Space.

**Without keys:** share the folder as "Anyone with the link" (Editor, so the phone can add files) and put `{"folder": "<id or link>"}` into `drive_inbox/config.json` in the dataset, then restart the Space. The Space then reads Drive's public folder view and download links. These are not an official API: Google may change them, a big folder may list only its first entries, no sizes are shown, and anyone with the link can add or delete files. Files are not moved; used items are recorded in `drive_inbox/used.json` and listed as used. A photo subfolder counts as still arriving until its photo count has not changed for 2 minutes (also for 2 minutes after the Space starts).

On the phone: share a video to Drive and save it in the inbox folder (iOS: Photos → Share → Drive; Android: Share → Save to Drive). For photos, first make a subfolder in the inbox, one per scene, and save the photos into it; on an iPhone set Camera → Formats to Most Compatible, since HEIC photos are not accepted yet. In the New scene tab, the **Google Drive** input tab shows the folder as a table (checked every minute, or click **Check Drive**): each item is new, still arriving (a photo subfolder that got a new file in the last 2 minutes), not usable (with the reason), or already made into a scene (with the job's status). Click a row to pick it, choose the speed and quality and click **Create scene**: the Space downloads it, checks it like an upload and starts the job, then moves the item into the inbox's `used` subfolder (without keys: records it as used). Used items stay in the table and can be picked again to make a new scene, e.g. with other settings; the jobs made from each item are kept in `drive_inbox/used.json`. Without a configured folder the tab is hidden.

### Using the Space

The page has three tabs. It opens on **Scene** when a finished scene exists (at its base version, v1, without edits; later versions open from the History table), otherwise on **New scene**.

- **New scene:** upload one video or 20 to 300 photos (or pick one in the Google Drive tab, above), choose the speed and quality (the same for both inputs), click "Create scene", and follow the job in the jobs list. When a job finishes you get a notice; pick it in the "Finished scene" list of the Scene tab to open it. "Speed and quality" (Fast, Standard, High) and "Scene settings" set the training steps, the frames taken from a video and the max image size; the line under them estimates GPU time and cost, and settings estimated above 4 h are refused (the hard limit per job is 5 h).
- **Scene:** pick a scene; the viewer is on the left, the tools on the right. "Scene details" under the scene list shows its date, input and settings, lets you give it a name (shown in the list) and notes, and deletes it: after a second click, the scene, all its versions and its edits, previews, futures, saved views and generated objects are removed from the dataset in one commit (refused while one of its jobs runs; the files stay in the dataset's git history). Switching tools keeps the scene, version, camera and any object being placed. To keep the browser's memory down, the viewer shows scenes with more than 500k Gaussians as a merged copy of about 500k (made the first time a version is opened, 10 to 25 s on the test scenes, then cached under `light/`); downloads, edits and placement use the full scene.
  - **History:** every version with date, mode, prompt, model and the version it was made from. Click a row to open that version. "Prompt log" also lists the 2D previews.
  - **Objects:** a table of the objects in the open version and those generated for the scene. Click **Hide**/**Show** to drop an object from the view only (downloads always contain every object). Click **Add** on a generated object to place another copy. Click a placed object's name to move, turn, tilt or resize it; "Save as new version" re-places it there, the other objects stay put. To make a new object, describe it, or upload a photo of it (PNG, JPG or WebP up to 20 MB; the text then only names it), and generate it (a few minutes). Photos of one object on a plain background work best. Then click the scene to put its base on that spot, drag it to move it, Shift-drag to turn it, or use the sliders. "Show object" hides it while you look around; "Cancel" saves nothing.
  - **Edit scene:** a table lists every edit of the scene (running ones too). **Hide** on an edit the open version builds on shows the scene from before it, plus objects placed after it (view only, downloads unchanged; objects placed between two edits belong to the later edit). **Open** shows an edit from another branch. To make one, aim the camera, write an instruction (e.g. "make the table green"), pick **Speed and quality** (Fast, Balanced, Best, or your own values under "Edit settings") and start the edit; the estimate under the settings shows how long it takes (about 2.5 to 6.5 minutes on the test scene). The result is a new version, saved even if you close the page. Fast and Balanced have not yet been compared with Best for quality. The edit is strongest around the current view. Tick "Limit to a region" and drag a box in the viewer to change only that part (recommended for single objects).
  - **Refine** (research use only): makes trees, leaves and grass look sharper from many viewpoints with Difix3D+ (NVIDIA licence, non-commercial). Open v1 or an earlier refined version, pick Light or Strong (the estimate shows GPU time and cost) and click "Refine scene"; the result is a new version marked as refined, and the open version is kept. Versions with added objects or text edits are refused. The model invents plausible detail, so a refined scene looks convincing but is not more accurate. New scenes store their camera positions and frames under `jobs/<id>/colmap/` for this; older scenes find them again first, and stop with a message if they do not match the scene. Training may add Gaussians where the cleaned views show more detail (at most 1.5 times as many). For a refined version, the Refine tool shows full-detail renders of a filmed view and an off-path view, before and after; the differences show most off the filmed path. The **Full detail in the viewer** switch under the viewer shows every Gaussian instead of the lighter copy used above 500k (view only; heavy on browser memory). Check the worker once after deploying: `modal run modal_app/app.py::check_difix`.
  - **Preview:** aim the camera, describe a look, and get a restyled 2D image of that view. The scene is not changed. **Negative prompt** (what the image should not look like) can be changed; it is kept for the scene when you click **Preview this view**. "Earlier previews" lists the scene's previews, also ones that finished after you closed the page; click one to show it, or to follow one that is still running. A preview takes the first free GPU of L4, A10G and L40S.
  - **Saved views** (under the viewer): move the viewer to a spot and click **Save current view** (typically 4 to 8 views per scene; they are named "view 1", "view 2", …). The view is rendered once and its thumbnail appears in the strip. Click a view to move the viewer there (it opens the version the view was saved on); its trash button removes it from the list after asking (its futures stay in the dataset).
- **Futures** (its own tab): sketch how a saved view could change, as restyled 2D images that are easy to compare. Tick the **models** first (the scene's defaults are ticked), pick a saved view, type what changes in English and click **Make future**: one future per ticked model, same seed, in parallel. **Try another seed** makes the same futures with a random seed (shown in the status and details) without changing the seed in Settings. A future takes about 15 to 20 s with a warm GPU (opening the tab warms the default models up) and about a minute and a half from cold. The result shows large as **After**, next to the view's plain render (**Before**); **Show in 3D** switches to the Scene tab and lays it over the viewer at its view, with a slider that fades between the future and the scene (**Back to 3D** removes it). **Details** holds what was sent to each model, the full prompt and provenance, and the "Changed area" and "Detected objects" images. The gallery shows the view's plain render first, then its futures, newest first; click a tile to show it, click two and **Compare** to see them side by side. The trash button on a future's tile deletes it from the dataset (after asking). **Start from this** makes the next future restyle the shown future's image instead of the plain render, and records it as the parent. The **Settings** dialog (page footer) holds, per scene, the default models, the **seed** and the **speed**, and the **editor instructions**: the fixed text the Space adds to your prompt (SDXL's negative prompt, and Kontext's object and area instructions with their removal variants; `{target}` is the named object), plus two rules as comma-separated word lists: the **removal words** (a prompt with one of them is a removal) and the **words replaced by the named object** ("make it green" becomes "make the chair green"); an empty list turns a rule off. Change or empty any of them and save, or reset them to the defaults; **Details** in the Futures tab shows exactly what each model will get, and each future records the texts it was made with. Six editors exist, of two kinds. **Restyle editors** change the whole view: **SDXL + depth ControlNet** (default) and **SDXL + union ControlNet** (depth and edges of the render, SDXL-Lightning, 4 or 8 steps; no negative prompt). **Instruction editors** follow instructions such as "remove the chairs" or "make the chairs red" and keep the rest of the view: **FLUX.1 Kontext dev** (research use only), **Qwen-Image-Edit-2511** (Lightning, 4 or 8 steps, A100-80GB or H100), **FLUX.2 klein 4B** (small and fast, L4) and **Step1X-Edit v1.2** (rewrites the instruction first; the future's details show the rewritten prompt). Write prompts for instruction editors as instructions. Tiles and Compare name the model, so two models can be compared side by side (restyle editors are skipped when an object or area is given). **Object to change**, **Detect** and the painted area only appear when an instruction editor is ticked. **Object to change** (optional, e.g. "chairs" or "chairs, table") limits the edit to that object: Grounding DINO finds it, SAM outlines it, and outside a slightly grown, soft-edged mask the future is the start image pixel for pixel (removals such as "remove the bench" get a wider margin for the new background and the shadow). A small "Changed area" image under the result shows what could change; if the object is not found, the future fails with a message and nothing is edited. The mask is stored as `mask.png` next to the future, and its details name the object. Next to it, "Detected objects" shows the start view with each match numbered, outlined and tinted in its own colour, labelled with the matched word and score (e.g. "1 chair 0.62"), and captioned "Detected: 3 × chair, 1 × stool"; it is stored as `detections.jpg` and also shown for gallery tiles and in Compare, and the details list every detection. **Paint area** (optional, not together with an object) lets you paint where the change goes instead, for new things and areas without clear edges ("a weeping willow" on a patch of meadow, "a reed bed" on the bank): the editor edits a crop centred on the painted area, and outside the slightly grown, soft-edged area the future is the start image pixel for pixel. The editor shows the next future's start image (the selected view, or the future you start from) and is cleared when that changes; the area is stored as `area.png` next to the future. **Detect** (next to the field) shows the same labelled image for the selected view's plain render without making a future, so you can check what will be matched first (about 1 to 2 s on a warm GPU; nothing is stored). **Speed** (Settings) picks Fast (20 steps, the default) or Quality (SDXL 30, Kontext 28 steps); Fast is about a third quicker. Each editor runs on its own Modal class (`PreviewRenderer`, `KontextRenderer`, `SdxlUnionRenderer`, `QwenEditRenderer`, `Flux2KleinRenderer`, `Step1XRenderer`), so its first future after a switch is a cold start (the first ever also downloads its weights, up to about 57 GB for Qwen). Qwen, klein and Step1X run on a gsplat image built against torch 2.6, the others on torch 2.4. Kontext's licence is non-commercial (research use only), and the Hugging Face account behind `HF_TOKEN` must accept it on the model page first; the other editors are Apache-2.0, MIT or OpenRAIL++. Views are stored under `viewpoints/<scene_id>/`; futures are previews (`previews/<job_id>/`) and also appear in the prompt log and in "Earlier previews".
- **Image lab** (its own tab): edit any photo without a scene. Upload a **main photo** and, for the models that take them, up to 4 **reference images** ("put the chair from image 2 next to the window"), say what should change, tick one or more **models** and click **Run**: one result per model, same photo, text and seed, in parallel. Models that cannot take that many images leave the choice while references are given, with a note. Nine models: the four instruction editors of Futures (Kontext, Qwen-Image-Edit-2511 with up to 3 images, FLUX.2 klein 4B, Step1X) plus **Qwen-Image-2.1 Turbo** (references, research use only, A100-80GB or H100), **FLUX 3 Image Klein** (references, research use only, L40S) **LLaDA-Image Turbo** (fast, one image) and **Fibo 2.0 Edit Turbo** (references, research use only, L40S; gets your text as plain text, not Bria's JSON prompt; its Hugging Face licence form must be accepted with the token's account) and **GPT Image 2.6 Sunburst** (OpenAI's hosted API at quality "max", up to 4 references; needs a Modal secret `openai-secret` with `OPENAI_API_KEY`; your photos are sent to OpenAI; no seed, so reruns differ; billed by OpenAI). SDXL is not offered. **Prompt texts** lists every text added to yours, per model (after your text; the reference wording, where `{n}` is the number of images); change or empty them and save, and **What the model gets** shows the exact text. Runs are **private to the browser**: a random key kept in the browser decides what you see; clearing the site data, or another browser or device, loses access (the runs stay in the dataset). **Delete shown result** removes it and, with the run's last result, its uploads; **Delete all my lab runs** removes everything of this browser. The dataset owner can read all lab data, and deleted files stay in the dataset's history. Stored under `lab/<browser key>/` (`in-<run>/` for the uploads, one folder per result). The new models run on their own Modal classes (`QwenImage21Renderer`, `Flux3KleinRenderer`, `LLaDAImageRenderer`, `Fibo2EditRenderer`, `GptImageSunburstRenderer` on an L4 that only renders Futures views); they can also be ticked in the Futures tab, but not as a scene's default models, since they cannot change just an object or area.

## Licence

Apache-2.0, see `LICENSE`. Third-party models used by the project keep their own licences.
