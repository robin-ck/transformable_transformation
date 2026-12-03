# Tasks: redesign-futures-tab

## 1. Setup
- [x] 1.1 `viewpoints.Setup`: `editors` (list), `seed`, `speed`; read old `editor`; keep `editor` written for old readers; `set_future_settings`; tests

## 2. Space
- [x] 2.1 Scene tab: saved-views strip under the viewer (go to, save, trash with confirm); Futures sub-tab removed; `futures` dropped from tool options
- [x] 2.2 Futures top-level tab: models, views, prompt, conditional object/area, Make and Try another seed, before/after, Details, Show in 3D, gallery, Compare
- [x] 2.3 Settings dialog: Futures section (default models, seed, speed, Save)
- [x] 2.4 Remove starters from the UI and the sent prompt; update hints

## 3. Check
- [x] 3.1 ruff, pytest; build the Blocks locally and click through the tab with Playwright
  - ruff clean; 336 passed, 1 skipped. Checked locally with Playwright on a fake scene (two views, one future): Scene strip with trash, Futures tab, ticking Qwen shows object/area, tile pick fills After, Show in 3D switches to Scene, Settings dialog section. Not run against Modal (no token here).
  - The object/area group is hidden with a CSS class, not `visible`: Gradio's ImageEditor threw "reading 'background_image'" when it was mounted again.
