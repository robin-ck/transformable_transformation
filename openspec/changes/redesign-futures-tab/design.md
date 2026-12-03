# Design: redesign-futures-tab

## Why
The Futures sub-tab (Scene tab, tool panel, `space/app.py` "Futures" tab) grew to about 25 controls in one narrow column. Three jobs are mixed: picking a view, composing a future, and looking at results. Model choice appears twice (Try editors, Settings accordion), options that only work with instruction editors are always shown, and starter directions are no longer used. The goal is a tab where the model is chosen first, only the options that apply are shown, and there is room to look at results.

## Goals
- Choose the model(s) first; the form below shows only what the ticked models support.
- All model and run settings live in the page Settings dialog (where the prompt instructions already are), not in the tab.
- Futures get their own top-level tab with full page width.
- Fewer visible options overall.

## Non-goals
- No change to how futures are made on the worker, to storage of futures (preview jobs) or to viewpoint rendering.
- No change to the prompt instructions themselves (they stay in Settings as they are).

## Anti-goals (a failure even if it works)
- The new tab is as crowded as the old one, only wider.
- Existing scenes lose saved views, futures or their per-scene settings.
- The 3D overlay of a future becomes unreachable.

## Approaches considered
- **Model picker: one model only vs. one or more (picked: one or more).** One model gives the simplest form, but the user still compares models side by side, so multi-select stays. Cost: the form shows the union of what the ticked models support.
- **Futures tab: 2D images only vs. a second 3D viewer (picked: 2D).** A second viewer costs GPU memory, space and page-script work. 2D gives a large before/after view and keeps the 3D overlay one click away ("Show in 3D").

## Layout

### Scene tab
- The Futures sub-tab is removed from the tool panel.
- A compact **Saved views** strip stays with the viewer: thumbnails (click: move the viewer there), a **Save current view** button, and a trash button on each thumbnail (confirm first, like futures today). New views get the default name ("view 5"); no name box, no rename, no move up/down.

### New top-level tab "Futures" (after "Scene")
Uses the scene picked in the Scene tab; if none is picked, it shows a one-line note pointing there.

```
Models  [✓ Kontext] [ Qwen] [ klein] [ Step1X] [ SDXL depth] …
Saved views  [□][□][□][□]        (pick one; required)
What changes  [______________________________]
Object to change [____] [Detect]    ▸ Paint area      ← instruction models only
(from: "<parent>"  [Start fresh])                       ← only when a parent is set
[Make future] [Try another seed]   status line

Before (plain render)          |  After (selected future)
                               ▸ Details: what was sent, changed area,
                                 detected objects, job details
[Show in 3D]  [Start from this]

Futures of this view  [gallery]               [Compare]
```

- **Models:** checkboxes, ticked from the scene's default models (Settings). At least one must be ticked; Make is disabled otherwise. One future per ticked model, same seed, in parallel (today's Try editors behaviour).
- **Try another seed:** makes the same futures again with a new random seed, without changing the seed in Settings; the status and details show the seed used.
- **Conditional options:** Object to change, Detect and Paint area show when at least one ticked model is an instruction editor (`EditorSpec.instruct`). If SDXL models are also ticked, a small note says they get the prompt without object or area. Area and object stay mutually exclusive, as today.
- **Saved view required:** Make needs a selected view; there is no "make from the current camera" here (the camera lives in the Scene tab).
- **Before/after:** the plain render of the selected view on the left, the selected future on the right, each large. Clicking a gallery tile fills "After".
- **Show in 3D:** switches to the Scene tab, moves the viewer to the view and lays the future over it (today's `SHOW_FUTURE_JS`).
- **Details** (closed accordion): the "what will be sent" line, changed-area image, detected-objects image, details text.
- **Compare** stays as today, below the gallery.

### Removed
- Starter directions: the radio, the "Starter directions" settings box, and the starter text in the sent prompt. Existing `starters` in `setup.json` are read and kept on save but not used or shown.
- The tab's "Settings: starters and editor" accordion.
- Seed and speed in the tab.

## Page Settings dialog
A new **Futures** section above the prompt instructions, per scene (stored in `setup.json`, same as the editor today), with one Save button:
- **Default models** (checkboxes): replaces `editor` with `editors: [keys]`. Reading an old `setup.json`: `editors = [editor]`.
- **Seed** (number, default 0) and **Speed** (Fast / Quality, default `futures.DEFAULT_SPEED`).
- The editor help text from today's dropdown moves here.

## Constraints
- Gradio Blocks app in one file (`space/app.py`) plus helpers in `src/splat_studio/space/`; the Settings dialog is filled by the page script (`TOOLS_HEAD`).
- Old `setup.json` files must load unchanged and keep working.
- Running futures keep polling (`RUNNING`) whichever tab is open.

## Left to the builder
- Exact component placement, sizes and labels within the sketch above.
- How the Futures tab learns the scene (shared state with the Scene picker or a read-only label).
- Whether the saved-views strip in the Futures tab and the Scene tab share one component function.
- Tests: follow the existing `tests/` patterns for `viewpoints.Setup` (old/new `setup.json`) and futures params.
