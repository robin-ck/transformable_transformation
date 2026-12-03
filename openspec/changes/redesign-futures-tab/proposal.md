# Proposal: redesign-futures-tab

## Why
The Futures sub-tab grew to about 25 controls in one narrow column; it mixes picking a view, composing a future and looking at results. See design.md.

## What changes
- Futures moves from the Scene tab's tool panel to its own top-level tab; the Scene tab keeps a small saved-views strip (save, go to, delete).
- Models are picked first (one or more); object, Detect and area show only with an instruction model.
- Default models, seed and speed move to the page Settings dialog (per scene); "Try another seed" next to Make future.
- Starter directions, view rename/reorder and the tab's settings accordion are removed.
- Results show as a large before/after pair; extra images and the sent text fold into Details; "Show in 3D" lays the future over the viewer.
