"""Write src/splat_studio/build_info.json from git, before uploading to the Space.

Run from the checkout you deploy:  python scripts/write_build_info.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from splat_studio.space import build_info  # noqa: E402

info = build_info.from_git(Path(__file__).resolve().parent.parent)
if not info:
    sys.exit("No git checkout found; nothing written.")
build_info.FILE.write_text(json.dumps(info, indent=2) + "\n")
print(f"Wrote {build_info.FILE}: {build_info.label(info)}")
