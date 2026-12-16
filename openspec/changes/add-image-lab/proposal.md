# Proposal: add-image-lab

## Why
Futures can only edit renders of a saved view of a scene. To try and compare the edit models on any photo, including before a scene exists, there is no place in the Space. The prompt text a model gets is set per scene in the Settings dialog, so it cannot be seen or changed next to a scene-free run.

## What changes
- **New top-level tab "Image lab"**, after "Scene". You upload a main photo (required) and up to 4 reference images (optional), type what should change, tick one or more editors, and get one result per editor. Seed and Speed work as in Futures. No scene, viewpoint, object or area.
- **Editors in the lab:** the four instruction editors we already run (Kontext, Qwen-Image-Edit-2511, FLUX.2 klein 4B, Step1X) plus up to four new ones: Qwen-Image-2.1-Turbo, FLUX 3 Image Klein, Mage-Flow-Edit-Turbo and LLaDA-Image-Turbo, and (added 2026-12-15) Fibo 2.0 Edit Turbo and GPT Image 2.6 Sunburst (OpenAI's hosted API). Each new one ships only if it passes its trial. Editors that take one image are disabled while reference images are given. SDXL editors are not offered.
- **All prompt texts in the tab:** per editor, an added text after the prompt, the reference wording (multi-image editors) and the negative prompt (only where used), plus a live "What the model gets" preview. Save and Reset. Every run stores the full set it used.
- **Private per browser:** a random key kept in the browser decides which runs, uploads and saved texts a visitor sees. Delete removes the result and its uploaded images; "Delete all my lab runs" removes everything of that browser.
- **Futures:** the new editors can be ticked in the Futures tab (skipped when an object or area is given), but not chosen as a scene's default models.
- **Licences:** research-only exceptions for the Qwen research licence and the FLUX Kommunity licence (and Mage-Flow's, if Microsoft's repo shows one), recorded in `openspec/project.md`.

## Impact
- Specs: new capability `image-lab`. `viewpoint-futures`: MODIFIED "Exchangeable image editor" and "Try several editors".
- Code: `models.py` (`max_images`, `scene_editor`, new specs and editors), `editing/restyle.py` (`edit(images, …)`, new editor classes), new `editing/lab_prompts.py`, new `space/lab.py`, `space/jobs.py` (`create_lab`), `modal_client.py` (`submit_lab`), `modal_app/app.py` (`edit_images` method, new images and classes), `space/app.py` (the tab; editor filtering in Futures), README, `openspec/project.md`, tests.
- Built on `main` after `redesign-futures-tab`. The tab's UI lives in `space/lab_tab.py`; `space/app.py` only creates and wires it.
- Risks: the new pipelines need diffusers from git or their own packages, so they need new Modal images and may clash with the gsplat/torch base. Each is a droppable task. GPU cost stays at most H100, `max_containers=1`.
- Privacy limits: deleted files stay in the dataset's git history, and the dataset owner can read all lab data. Losing the browser's key loses access to its runs. Said in the tab and the README.
- No breaking changes. Stored futures and previews are untouched.
