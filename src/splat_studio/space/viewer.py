"""Browser splat viewer for the Space (task 3.3).

The viewer is a small HTML page placed in an `<iframe srcdoc>` inside a `gr.HTML`
block (Gradio does not run scripts in `gr.HTML` itself). It loads
`@mkkellogg/gaussian-splats-3d` (MIT, Three.js-based) from a CDN, and fetches the
scene's `.splat` file through Gradio's file route. The srcdoc document shares the
Space's origin, so the relative `/gradio_api/file=` URL works and no CORS setup is needed.

Navigation comes from Three.js OrbitControls: left drag orbits, right drag (or
two-finger drag) pans, wheel (or pinch) zooms. "Reset view" (or the R key) returns
to the start camera.

Walking (keyboard and on-screen pad): W/S or the pad's arrows move forward and back
along the view, A/D step sideways, Q/E go down and up, Left/Right turn the view in
place, Up/Down tilt it; Shift moves four times faster. Moving shifts the orbit centre
along with the camera, so you can walk through the scene instead of stopping at the
centre, and orbiting still works afterwards. These keys replace the library's own
(screen panning on WASD, camera roll on the arrows).

Up direction: scenes are assumed z-up, but some come out upside down or on their
side. The "Up" button (or the U key) cycles the up direction through +z, -z, +y, -y,
+x and -x; orbiting, walking and "Reset view" follow it. The page posts
`{type: "up_changed", up: "-z"}` to the Space, which saves it with the scene (`Job.up`,
see `scenes.set_up`), so the scene opens that way for everyone. Placing objects still
assumes z-up.

Look mode: the "Look" button (or the L key) switches left-drag from orbiting around
the centre to turning the camera where it stands: sideways drags turn it about the
vertical axis, up and down drags tilt it. Right-drag and the wheel work as before.

Placement mode (task 4.2): a second `.splat` (a generated object) is loaded next to
the scene with its own position, rotation (turn about the up axis, tilt about the
object's x and y axes) and size. The page listens for
`{type: "placement", x, y, z, turn, size, tiltX, tiltY}` messages from the Space and moves the
object live, so dragging a slider does not reload the scene.

Preview (task 4.3): on `{type: "get_camera", id}` the page replies to the sender with
`{type: "camera", id, matrix, fov, aspect, target}` (Three.js camera-to-world,
column-major; `target` is the orbit centre), so the Modal job can render exactly the
view on screen, and a reloaded viewer can start where the user was looking.

Click and drag (redesign-space-gui): during placement a click on the scene puts the
object's base on the clicked splat (the library's raycast), or on the floor plane
(`floor`, see `add_object.floor_height`) if no splat is hit. Dragging the object moves
it in the horizontal plane at its current height; Shift-drag turns it; Alt-drag tilts
it (sideways about y, up and down about x). Orbiting is paused while dragging. After
a click or drag the page posts
`{type: "placement_changed", x, y, z, turn, size, tiltX, tiltY}` to the Space, answers
`{type: "get_placement", id}` with `{type: "placement", id, ...}`, and shows or hides
the object on `{type: "object_visible", visible}`.

Region (task 4.4): `{type: "region_mode", on}` shows an overlay where dragging draws
a box (as fractions of the view, top left 0,0) instead of moving the camera; the
camera reply then carries `region: [x0, y0, x1, y1]` (or null).

Viewpoints (add-viewpoint-futures): `{type: "set_camera", position: [x, y, z],
target: [x, y, z]}` moves the camera there, looking at `target` (the orbit centre),
without reloading the scene.

Futures in the viewer: `{type: "show_image", src, caption}` lays an image (a future of
the view the camera was just moved to) over the 3D view, with a slider that fades
between it and the 3D view and a "Back to 3D" button; `{type: "hide_image"}` removes
it. The overlay blocks orbiting, since the image only fits the saved camera.

Last view: with a `view_key` (the scene id), the page keeps the camera position and
orbit centre in the browser's localStorage after each move, and a scene opened
without an explicit camera starts at that saved view. "Reset view" still goes to the
start camera. Storage that is blocked or empty just means the start camera is used.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from splat_studio.space.light import light_splat

# Pinned CDN builds; keep three within the viewer's peer range (>=0.160).
VIEWER_JS = "https://cdn.jsdelivr.net/npm/@mkkellogg/gaussian-splats-3d@0.4.7/build/gaussian-splats-3d.module.js"
THREE_JS = "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js"

SPLAT_RECORD_BYTES = 32  # see reconstruction/export.py
# gsplat's simple_trainer normalises the world so that +z points up (it averages the
# training cameras' up vectors), so scenes from our pipeline are z-up.
DEFAULT_UP = (0.0, 0.0, 1.0)
UP_DIRECTIONS = {
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
}
# Scene id -> saved up direction, so opening a scene does not read its job.json each time.
_UP_CACHE: dict[str, str] = {}


def remember_up(scene_id: str, up: str) -> None:
    _UP_CACHE[scene_id] = up


def scene_up(store, scene_id: str) -> tuple[float, float, float]:
    """Up direction saved for a scene (`Job.up` in `jobs/<id>/job.json`), else +z."""
    if scene_id not in _UP_CACHE:
        try:
            data = store.read_json(f"jobs/{scene_id}/job.json") or {}
        except Exception:  # network trouble: show the scene z-up rather than fail
            return DEFAULT_UP
        _UP_CACHE[scene_id] = str(data.get("up") or "+z")
    return UP_DIRECTIONS.get(_UP_CACHE[scene_id], DEFAULT_UP)


@dataclass(frozen=True)
class Camera:
    position: tuple[float, float, float]
    look_at: tuple[float, float, float]
    up: tuple[float, float, float] = DEFAULT_UP


def splat_positions(path: Path, max_points: int = 200_000) -> np.ndarray:
    """Gaussian centres from a `.splat` file, evenly subsampled to at most `max_points`."""
    n = path.stat().st_size // SPLAT_RECORD_BYTES
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    data = np.memmap(path, dtype=np.float32, mode="r", shape=(n, SPLAT_RECORD_BYTES // 4))
    step = max(1, n // max_points)
    return np.array(data[::step, :3])


def camera_for(positions: np.ndarray, up: tuple[float, float, float] = DEFAULT_UP) -> Camera:
    """A start camera that looks at the scene's centre from outside, slightly above.

    Uses the median and a percentile radius so stray floaters far from the scene
    do not push the camera away.
    """
    finite = positions[np.isfinite(positions).all(axis=1)] if len(positions) else positions
    if len(finite) == 0:
        return Camera((0.0, -3.0, 1.5), (0.0, 0.0, 0.0), up)
    centre = np.median(finite, axis=0)
    radius = float(np.percentile(np.linalg.norm(finite - centre, axis=1), 80))
    radius = max(radius, 1e-3)
    up_v = np.asarray(up, dtype=np.float64)
    up_v /= np.linalg.norm(up_v)
    # Any horizontal direction will do; pick the axis least aligned with up.
    side = np.eye(3)[np.argmin(np.abs(up_v))]
    back = side - up_v * (side @ up_v)
    back /= np.linalg.norm(back)
    position = centre - 1.8 * radius * back + 0.8 * radius * up_v
    return Camera(_vec(position), _vec(centre), _vec(up_v))


def floor_height(positions: np.ndarray) -> float:
    """Height (z) of the scene floor: the 5th percentile of Gaussian heights.

    A low percentile rather than the minimum, so floaters below the ground are ignored.
    Clicks in the viewer that hit no splat land on this plane.
    """
    z = positions[:, 2] if len(positions) else positions.reshape(0)
    z = z[np.isfinite(z)]
    return round(float(np.percentile(z, 5)), 3) if len(z) else 0.0


def _vec(v: np.ndarray) -> tuple[float, float, float]:
    x, y, z = (round(float(c), 4) for c in v)
    return (x, y, z)


def file_url(path: Path) -> str:
    """URL of a local file served by Gradio (the folder must be in `allowed_paths`)."""
    return "/gradio_api/file=" + Path(path).resolve().as_posix()


def camera_from_json(text: str | None, up: tuple[float, float, float] = DEFAULT_UP):
    """The viewer's camera from a `get_camera` reply (JSON), or None if unusable.

    Used to reopen the viewer at the same view after a reload (e.g. hiding an object).
    """
    try:
        d = json.loads(text or "")
        m = [float(v) for v in d["matrix"]]
        target = [float(v) for v in d["target"]]
    except (ValueError, TypeError, KeyError):
        return None
    if len(m) != 16 or len(target) != 3:
        return None
    position = np.array(m[12:15])
    if not (np.isfinite(position).all() and np.isfinite(target).all()):
        return None
    if np.linalg.norm(position - np.array(target)) < 1e-6:
        return None
    return Camera(_vec(position), _vec(np.array(target)), up)


def viewer_document(
    scene_url: str,
    camera: Camera,
    obj: dict | None = None,
    floor: float = 0.0,
    view_key: str | None = None,
    restore_view: bool = True,
) -> str:
    """Self-contained HTML page that shows one `.splat` scene.

    `obj` adds a movable object: {"url": ..., "position": [...], "quaternion": [x, y, z, w],
    "scale": [...], "turn": degrees, "tiltX": degrees, "tiltY": degrees, "visible": bool} (see
    `editing.objects.Placement.to_viewer`). Clicks that hit no splat land on the plane
    at height `floor`. With `view_key`, the last view is saved in the browser under that
    key and, if `restore_view`, the page starts there instead of at `camera`.
    """
    config = json.dumps(
        {
            "url": scene_url,
            "position": camera.position,
            "lookAt": camera.look_at,
            "up": camera.up,
            "object": obj,
            "floor": floor,
            "viewKey": view_key,
            "restore": bool(view_key) and restore_view,
        }
    ).replace("</", "<\\/")
    return (
        _PAGE.replace("__CONFIG__", config)
        .replace("__THREE__", THREE_JS)
        .replace("__VIEWER__", VIEWER_JS)
    )


def viewer_iframe(
    scene_url: str,
    camera: Camera,
    height: int = 560,
    obj: dict | None = None,
    floor: float = 0.0,
    view_key: str | None = None,
    restore_view: bool = True,
) -> str:
    """The viewer as an iframe for a `gr.HTML` block."""
    doc = viewer_document(scene_url, camera, obj, floor, view_key, restore_view)
    doc = html.escape(doc, quote=True)
    return (
        f'<iframe class="splat-viewer" title="3D scene viewer" srcdoc="{doc}" '
        f'style="width:100%;height:{int(height)}px;border:0;border-radius:8px;" '
        'allow="fullscreen" allowfullscreen></iframe>'
    )


def placeholder(message: str, height: int = 560) -> str:
    """Grey box with a message, shown where the viewer would be."""
    return (
        f'<div style="height:{int(height)}px;display:flex;align-items:center;'
        "justify-content:center;border-radius:8px;background:#1f2430;color:#c9cfdb;"
        f'font:15px system-ui,sans-serif;text-align:center;padding:16px">'
        f"{html.escape(message)}</div>"
    )


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  html, body { margin: 0; height: 100%; background: #1f2430; overflow: hidden;
    font: 14px system-ui, sans-serif; color: #e6e9ef; }
  #root { position: absolute; inset: 0; touch-action: none; }
  #bar { position: absolute; top: 10px; right: 10px; display: flex; gap: 6px; z-index: 10; }
  #bar button { background: rgba(20,24,32,.8); color: #e6e9ef; border: 1px solid #4a5263;
    border-radius: 6px; padding: 6px 10px; cursor: pointer; font: inherit; }
  #bar button:hover { background: rgba(40,46,60,.9); }
  #bar button[aria-pressed="true"] { background: #3d5a80; border-color: #8fb3e0; }
  #pad { position: absolute; right: 10px; bottom: 10px; z-index: 10; display: grid;
    grid-template-columns: repeat(3, 34px); gap: 4px; user-select: none; }
  #pad button { width: 34px; height: 34px; padding: 0; background: rgba(20,24,32,.75);
    color: #e6e9ef; border: 1px solid #4a5263; border-radius: 6px; cursor: pointer;
    font: 16px system-ui, sans-serif; touch-action: none; }
  #pad button:hover { background: rgba(40,46,60,.9); }
  #pad button:active { background: rgba(70,80,100,.95); }
  #help { position: absolute; left: 10px; bottom: 8px; z-index: 10; opacity: .7;
    font-size: 12px; pointer-events: none; }
  #placehelp { position: absolute; left: 10px; top: 10px; z-index: 10; display: none;
    font-size: 12px; background: rgba(20,24,32,.8); padding: 4px 8px; border-radius: 6px; }
  #area { position: absolute; inset: 0; z-index: 8; display: none; cursor: crosshair;
    touch-action: none; }
  #area .hint { position: absolute; left: 50%; top: 10px; transform: translateX(-50%);
    background: rgba(20,24,32,.85); border: 1px solid #4a5263; border-radius: 6px;
    padding: 4px 10px; font-size: 12px; pointer-events: none; }
  #box { position: absolute; border: 2px dashed #ffb347; background: rgba(255,179,71,.15);
    display: none; pointer-events: none; }
  #future { position: absolute; inset: 0; z-index: 11; display: none; touch-action: none; }
  #future img { position: absolute; inset: 0; width: 100%; height: 100%;
    object-fit: contain; background: rgba(31,36,48,.6); }
  #future .ctl { position: absolute; left: 50%; bottom: 10px; transform: translateX(-50%);
    display: flex; align-items: center; gap: 8px; max-width: calc(100% - 20px);
    background: rgba(20,24,32,.85); border: 1px solid #4a5263; border-radius: 6px;
    padding: 4px 10px; font-size: 12px; }
  #future .cap { overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    max-width: 40ch; }
  #future input { width: 110px; }
  #future button { background: #2b3242; color: #e6e9ef; border: 1px solid #4a5263;
    border-radius: 6px; padding: 3px 8px; cursor: pointer; font: inherit; white-space: nowrap; }
  #msg { position: absolute; inset: 0; display: flex; align-items: center;
    justify-content: center; text-align: center; padding: 16px; z-index: 5; }
</style>
<script type="importmap">{"imports": {"three": "__THREE__"}}</script>
</head><body>
<div id="root"></div>
<div id="msg">Loading scene…</div>
<div id="area"><div class="hint">Drag a box over the part to edit</div><div id="box"></div></div>
<div id="future"><img alt="Future of this view"><div class="ctl">
  <span class="cap"></span><span>3D</span>
  <input type="range" min="0" max="100" value="100" title="Fade between the 3D view and the future">
  <span>future</span><button type="button">Back to 3D</button></div></div>
<div id="bar"><button id="look" title="Drag turns the camera in place instead of orbiting (L)"
  aria-pressed="false">Look: off</button>
<button id="flip" title="Scene upside down or sideways? Change which way is up (U)">Up: +Z</button>
<button id="reset" title="Reset view (R)">Reset view</button></div>
<div id="pad">
  <button data-act="turnL" title="Turn left (Left arrow)">&#x27F2;</button>
  <button data-act="fwd" title="Move forward (W)">&#x25B2;</button>
  <button data-act="turnR" title="Turn right (Right arrow)">&#x27F3;</button>
  <button data-act="left" title="Step left (A)">&#x25C0;</button>
  <button data-act="back" title="Move back (S)">&#x25BC;</button>
  <button data-act="right" title="Step right (D)">&#x25B6;</button>
  <button data-act="down" title="Go down (Q)">&#x2193;</button>
  <button data-act="lookU" title="Look up (Up arrow) / down (Down arrow)"
    data-act2="lookD">&#x2195;</button>
  <button data-act="up" title="Go up (E)">&#x2191;</button>
</div>
<div id="help">Drag: orbit (L: look around) · Right-drag: pan · Wheel: zoom ·
  WASD: walk · Q/E: down/up · Arrows: turn/look · U: flip up · Shift: fast · R: reset</div>
<div id="placehelp"></div>
<script type="module">
const cfg = __CONFIG__;
const msg = document.getElementById("msg");
const root = document.getElementById("root");
const tip = document.getElementById("placehelp");
// Futures in the viewer (see the module docstring); works before the scene has loaded.
{
  const box = document.getElementById("future"), img = box.querySelector("img");
  const fade = box.querySelector("input"), cap = box.querySelector(".cap");
  const hide = () => { box.style.display = "none"; img.removeAttribute("src"); };
  fade.addEventListener("input", () => { img.style.opacity = fade.value / 100; });
  box.querySelector("button").addEventListener("click", hide);
  window.addEventListener("message", (e) => {
    const d = e.data;
    if (!d || (d.type !== "show_image" && d.type !== "hide_image")) return;
    if (d.type === "hide_image" || typeof d.src !== "string" || !d.src) { hide(); return; }
    img.src = d.src;
    cap.textContent = d.caption || "";
    cap.title = d.caption || "";
    fade.value = 100;
    img.style.opacity = 1;
    box.style.display = "block";
  });
}
// Click handlers in order; each returns true if it used the click. Without one, the
// viewer's own handler runs (it moves the orbit centre to the clicked splat).
const clickHandlers = [];

// Last view (see the module docstring): {position, lookAt} per scene in localStorage.
const viewKey = cfg.viewKey ? "splat-studio-view:" + cfg.viewKey : null;
// Up direction (see the module docstring); the Space saves it with the scene.
const UPS = [[0, 0, 1], [0, 0, -1], [0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]];
const UP_NAMES = ["+z", "-z", "+y", "-y", "+x", "-x"];
const upIndex = () => {
  const i = UPS.findIndex((u) => u.every((c, k) => Math.abs(c - cfg.up[k]) < 1e-6));
  return i < 0 ? 0 : i;
};
function savedView() {
  if (!viewKey || !cfg.restore) return null;
  try {
    const v = JSON.parse(localStorage.getItem(viewKey) || "null");
    const ok = (a) => Array.isArray(a) && a.length === 3 && a.every(Number.isFinite);
    if (!v || !ok(v.position) || !ok(v.lookAt)) return null;
    const d = v.position.map((c, i) => c - v.lookAt[i]);
    return Math.hypot(...d) > 1e-6 ? v : null;
  } catch (err) { return null; }
}
function keepView(viewer) {
  const c = viewer.camera, o = viewer.controls;
  if (!viewKey || !c || !o) return;
  const save = () => {
    try {
      localStorage.setItem(viewKey, JSON.stringify({
        position: [c.position.x, c.position.y, c.position.z],
        lookAt: [o.target.x, o.target.y, o.target.z] }));
    } catch (err) { /* storage blocked or full: the start camera is used next time */ }
  };
  let timer = null;
  o.addEventListener("change", () => { clearTimeout(timer); timer = setTimeout(save, 300); });
  window.addEventListener("pagehide", () => { if (timer) { clearTimeout(timer); save(); } });
}

// Point in the scene under the pointer: the library's splat raycast with `hide` (a
// splat scene, e.g. the object being placed) left out, else the floor plane.
function scenePoint(THREE, viewer, mouse, hide) {
  const r = root.getBoundingClientRect();
  const ndc = new THREE.Vector2(((mouse.clientX - r.left) / r.width) * 2 - 1,
                                -((mouse.clientY - r.top) / r.height) * 2 + 1);
  const ray = new THREE.Raycaster();
  ray.setFromCamera(ndc, viewer.camera);
  try {
    const hits = [], dims = new THREE.Vector2(root.offsetWidth, root.offsetHeight);
    const wasVisible = hide ? hide.visible : false;
    if (hide) hide.visible = false;
    viewer.raycaster.setFromCameraAndScreenPosition(
      viewer.camera, new THREE.Vector2(mouse.clientX - r.left, mouse.clientY - r.top), dims);
    viewer.raycaster.intersectSplatMesh(viewer.splatMesh, hits);
    if (hide) hide.visible = wasVisible;
    if (hits.length && hits[0].origin && Number.isFinite(hits[0].origin.x)) {
      return hits[0].origin.clone();
    }
  } catch (err) { console.warn("splat raycast failed, using the floor plane", err); }
  const d = ray.ray.direction, o = ray.ray.origin;
  if (Math.abs(d.z) < 1e-6) return null;
  const t = (cfg.floor - o.z) / d.z;
  return t > 0 ? o.clone().addScaledVector(d, t) : null;
}

// Walking (see the module docstring): held keys or pad buttons move the camera and the
// orbit centre together every frame, or turn the view about the camera.
const KEYS = { KeyW: "fwd", KeyS: "back", KeyA: "left", KeyD: "right", KeyQ: "down",
  KeyE: "up", ArrowUp: "lookU", ArrowDown: "lookD", ArrowLeft: "turnL", ArrowRight: "turnR" };
function setupWalk(THREE, viewer) {
  if (viewer.controls) viewer.controls.zoomSpeed = 2;  // wheel zoom, default 1
  const held = new Set();
  let fast = false, last = 0, running = false;
  const future = document.getElementById("future");
  const up = new THREE.Vector3(), dir = new THREE.Vector3(), side = new THREE.Vector3();
  const move = new THREE.Vector3(), q = new THREE.Quaternion();
  const blocked = () => future.style.display === "block";
  const step = (now) => {
    const c = viewer.camera, o = viewer.controls;
    if (!held.size || !c || !o || blocked()) { running = false; return; }
    const dt = Math.min((now - (last || now)) / 1000, 0.1);
    last = now;
    up.set(...cfg.up).normalize();
    dir.copy(o.target).sub(c.position);
    const dist = Math.max(dir.length(), 1e-3);
    dir.normalize();
    // Walk on the horizontal plane, so forward does not sink into the floor.
    const flat = dir.clone().addScaledVector(up, -dir.dot(up));
    if (flat.lengthSq() < 1e-8) flat.copy(c.up).negate().addScaledVector(up, -c.up.dot(up));
    flat.normalize();
    side.crossVectors(flat, up).normalize();
    const speed = Math.max(dist, 0.3) * 1.5 * (fast ? 4 : 1) * dt;
    const turn = 1.8 * (fast ? 2 : 1) * dt;  // radians per second
    move.set(0, 0, 0);
    if (held.has("fwd")) move.addScaledVector(flat, speed);
    if (held.has("back")) move.addScaledVector(flat, -speed);
    if (held.has("right")) move.addScaledVector(side, speed);
    if (held.has("left")) move.addScaledVector(side, -speed);
    if (held.has("up")) move.addScaledVector(up, speed);
    if (held.has("down")) move.addScaledVector(up, -speed);
    c.position.add(move);
    o.target.add(move);
    const yaw = (held.has("turnL") ? turn : 0) - (held.has("turnR") ? turn : 0);
    const pitch = (held.has("lookU") ? turn : 0) - (held.has("lookD") ? turn : 0);
    turnView(yaw, pitch);
    requestAnimationFrame(step);
  };
  // Turn the view about the camera: `yaw` about the vertical axis, `pitch` up or down.
  function turnView(yaw, pitch) {
    const c = viewer.camera, o = viewer.controls;
    if (!c || !o) return;
    up.set(...cfg.up).normalize();
    const view = o.target.clone().sub(c.position);
    if (yaw) view.applyQuaternion(q.setFromAxisAngle(up, yaw));
    if (pitch) {
      const axis = new THREE.Vector3().crossVectors(view, up).normalize();
      const tilted = view.clone().applyQuaternion(q.setFromAxisAngle(axis, pitch));
      // Stay inside the orbit controls' polar limits, or they would move the camera.
      const polar = Math.acos(THREE.MathUtils.clamp(-tilted.clone().normalize().dot(up), -1, 1));
      if (polar > 0.15 && polar < Math.PI * 0.74) view.copy(tilted);
    }
    o.target.copy(c.position).add(view);
    c.lookAt(o.target);
    o.update();
  }
  // Look mode: left-drag turns the camera in place (capture phase, before orbiting).
  const lookBtn = document.getElementById("look");
  let looking = false, look = null;
  const setLook = (on) => {
    looking = on;
    lookBtn.setAttribute("aria-pressed", String(on));
    lookBtn.textContent = on ? "Look: on" : "Look: off";
  };
  lookBtn.addEventListener("click", () => setLook(!looking));
  root.addEventListener("pointerdown", (e) => {
    if (!looking || e.button !== 0 || e.defaultPrevented || blocked()) return;
    look = { id: e.pointerId, x: e.clientX, y: e.clientY };
    if (viewer.controls) viewer.controls.enabled = false;
    root.setPointerCapture(e.pointerId);
    e.stopPropagation(); e.preventDefault();
  }, true);
  root.addEventListener("pointermove", (e) => {
    if (!look || e.pointerId !== look.id) return;
    const k = 2.5 / Math.max(root.clientWidth, 1);  // a full-width drag turns ~143 degrees
    turnView((e.clientX - look.x) * k, (e.clientY - look.y) * k);
    look.x = e.clientX; look.y = e.clientY;
    e.stopPropagation();
  }, true);
  const endLook = (e) => {
    if (!look || e.pointerId !== look.id) return;
    look = null;
    if (viewer.controls) viewer.controls.enabled = true;
    e.stopPropagation();
  };
  root.addEventListener("pointerup", endLook, true);
  root.addEventListener("pointercancel", endLook, true);
  const go = () => { if (!running) { running = true; last = 0; requestAnimationFrame(step); } };
  const press = (act) => { held.add(act); go(); };
  const release = (act) => held.delete(act);
  // Capture phase on window, so the library's own key handlers never see these keys.
  window.addEventListener("keydown", (e) => {
    fast = e.shiftKey;
    if (e.code === "KeyL" && !e.ctrlKey && !e.metaKey && !e.altKey &&
        !(e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName))) {
      setLook(!looking); return;
    }
    const act = KEYS[e.code];
    if (!act || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    e.preventDefault(); e.stopImmediatePropagation();
    press(act);
  }, true);
  window.addEventListener("keyup", (e) => {
    fast = e.shiftKey;
    const act = KEYS[e.code];
    if (act) { release(act); e.stopImmediatePropagation(); }
  }, true);
  window.addEventListener("blur", () => held.clear());
  // Pad: hold a button to keep moving; the up/down look button splits at its middle.
  for (const b of document.querySelectorAll("#pad button")) {
    let act = null;
    b.addEventListener("pointerdown", (e) => {
      const r = b.getBoundingClientRect();
      act = b.dataset.act2 && e.clientY > r.top + r.height / 2 ? b.dataset.act2 : b.dataset.act;
      fast = e.shiftKey;
      b.setPointerCapture(e.pointerId);
      press(act);
      e.preventDefault();
    });
    const stop = () => { if (act) release(act); act = null; };
    b.addEventListener("pointerup", stop);
    b.addEventListener("pointercancel", stop);
    b.addEventListener("lostpointercapture", stop);
  }
}

// Placement (task 4.2, click and drag from redesign-space-gui).
function setupPlacement(THREE, viewer, o) {
  const obj = viewer.getSplatScene(1);
  const p = { x: o.position[0], y: o.position[1], z: o.position[2],
              turn: Number(o.turn) || 0, size: o.scale[0],
              tiltX: Number(o.tiltX) || 0, tiltY: Number(o.tiltY) || 0 };
  const deg = Math.PI / 180;
  const euler = new THREE.Euler();
  const wrap = (t) => ((t + 180) % 360 + 360) % 360 - 180;
  obj.visible = o.visible !== false;
  const round = (v, n = 1000) => Math.round(v * n) / n;
  const apply = () => {
    obj.position.set(p.x, p.y, p.z);
    // Rz(turn) * Ry(tiltY) * Rx(tiltX), as in editing/objects.py
    euler.set(p.tiltX * deg, p.tiltY * deg, p.turn * deg, "ZYX");
    obj.quaternion.setFromEuler(euler);
    const size = Math.max(p.size, 1e-4);
    obj.scale.set(size, size, size);
  };
  const values = () => ({ x: round(p.x), y: round(p.y), z: round(p.z),
                          turn: Math.round(p.turn), size: round(p.size, 10000),
                          tiltX: Math.round(p.tiltX), tiltY: Math.round(p.tiltY) });
  const tell = () => {
    window.parent.postMessage({ type: "placement_changed", ...values() }, "*");
  };

  window.addEventListener("message", (e) => {
    const d = e.data;
    if (!d) return;
    if (d.type === "placement") {
      p.x = Number(d.x); p.y = Number(d.y); p.z = Number(d.z);
      p.turn = Number(d.turn) || 0; p.size = Number(d.size) || p.size;
      p.tiltX = Number(d.tiltX) || 0; p.tiltY = Number(d.tiltY) || 0;
      apply();
    } else if (d.type === "get_placement" && e.source) {
      e.source.postMessage({ type: "placement", id: d.id, ...values() }, "*");
    } else if (d.type === "object_visible") {
      obj.visible = !!d.visible;
    }
  });

  const ndc = new THREE.Vector2();
  const ray = new THREE.Raycaster();
  const rayAt = (e) => {
    const r = root.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, viewer.camera);
    return ray.ray;
  };
  const onPlane = (r, z) => {
    if (Math.abs(r.direction.z) < 1e-6) return null;
    const t = (z - r.origin.z) / r.direction.z;
    return t > 0 ? r.origin.clone().addScaledVector(r.direction, t) : null;
  };
  // The object is normalised: base centre at the origin, largest side 1.
  const box = new THREE.Box3(new THREE.Vector3(-0.5, -0.5, 0), new THREE.Vector3(0.5, 0.5, 1));
  const inverse = new THREE.Matrix4();
  const hitsObject = (r) => {
    if (!obj.visible) return false;
    obj.updateMatrixWorld(true);
    inverse.copy(obj.matrixWorld).invert();
    return r.clone().applyMatrix4(inverse).intersectsBox(box);
  };

  // Click: put the object's base on the clicked point.
  clickHandlers.unshift((mouse) => {
    const point = scenePoint(THREE, viewer, mouse, obj);
    if (point) { p.x = point.x; p.y = point.y; p.z = point.z; apply(); tell(); }
    return true;
  });

  // Drag (capture phase, so orbiting never sees a drag that starts on the object).
  let drag = null;
  root.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    const r = rayAt(e);
    if (!hitsObject(r)) return;
    const start = onPlane(r, p.z);
    drag = { id: e.pointerId, shift: e.shiftKey, alt: e.altKey, x0: e.clientX, y0: e.clientY,
             turn0: p.turn, tiltX0: p.tiltX, tiltY0: p.tiltY,
             offset: start ? new THREE.Vector3(p.x - start.x, p.y - start.y, 0) : null };
    if (viewer.controls) viewer.controls.enabled = false;
    root.setPointerCapture(e.pointerId);
    root.style.cursor = "grabbing";
    e.stopPropagation(); e.preventDefault();
  }, true);
  root.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== drag.id) {
      if (!drag && e.buttons === 0) root.style.cursor = hitsObject(rayAt(e)) ? "grab" : "";
      return;
    }
    if (drag.alt || e.altKey) {
      p.tiltY = wrap(drag.tiltY0 + (e.clientX - drag.x0) * 0.5);
      p.tiltX = wrap(drag.tiltX0 + (e.clientY - drag.y0) * 0.5);
    } else if (drag.shift || e.shiftKey) {
      p.turn = wrap(drag.turn0 + (e.clientX - drag.x0) * 0.5);
    } else if (drag.offset) {
      const q = onPlane(rayAt(e), p.z);
      if (q) { p.x = q.x + drag.offset.x; p.y = q.y + drag.offset.y; }
    }
    apply();
    e.stopPropagation();
  }, true);
  const end = (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    drag = null;
    if (viewer.controls) viewer.controls.enabled = true;
    root.style.cursor = "";
    e.stopPropagation();
    tell();
  };
  root.addEventListener("pointerup", end, true);
  root.addEventListener("pointercancel", end, true);
  tip.textContent = "Click the scene: put the object there · Drag it: move · " +
    "Shift-drag: turn · Alt-drag: tilt";
  tip.style.display = "block";
}

try {
  const GS = await import("__VIEWER__");
  const THREE = await import("three");
  const startView = savedView() || { position: cfg.position, lookAt: cfg.lookAt };
  const viewer = new GS.Viewer({
    rootElement: root,
    cameraUp: cfg.up,
    initialCameraPosition: startView.position,
    initialCameraLookAt: startView.lookAt,
    sharedMemoryForWorkers: false,
    useBuiltInControls: true,
    dynamicScene: !!cfg.object,  // the object moves after loading
    // Draw only when the view changes (camera, resize, sort, load); the library's default
    // redraws every frame, which keeps the client's GPU busy while nothing moves. A
    // dynamic scene (placing an object) still draws every frame.
    renderMode: GS.RenderMode.OnChange,
    // Drop the page's copies of the splat data once it is on the GPU (about 140 MB per
    // scene, whatever its size: the library's data textures are at least 4096 x 1024).
    freeIntermediateSplatData: true,
  });
  window.splatViewer = viewer;  // for debugging from the browser console
  msg.style.display = "none";  // the viewer shows its own loading progress
  const reset = () => {
    const c = viewer.camera, o = viewer.controls;
    if (!c || !o) return;
    c.up.set(...cfg.up);
    c.position.set(...cfg.position);
    o.target.set(...cfg.lookAt);
    c.lookAt(...cfg.lookAt);
    o.update();
  };
  document.getElementById("reset").addEventListener("click", reset);
  const flipBtn = document.getElementById("flip");
  flipBtn.textContent = "Up: " + UP_NAMES[upIndex()].toUpperCase();
  const flip = () => {
    const c = viewer.camera, o = viewer.controls;
    if (!c || !o) return;
    const i = (upIndex() + 1) % UPS.length;
    cfg.up = UPS[i];
    flipBtn.textContent = "Up: " + UP_NAMES[i].toUpperCase();
    window.parent.postMessage({ type: "up_changed", up: UP_NAMES[i] }, "*");
    const up = new THREE.Vector3(...cfg.up);
    c.up.copy(up);
    // Looking straight along the new up would stop the orbit controls: step sideways.
    const off = c.position.clone().sub(o.target);
    const dist = Math.max(off.length(), 1e-3);
    if (Math.abs(off.clone().normalize().dot(up)) > 0.95) {
      const side = Math.abs(up.x) < 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
      c.position.copy(o.target).addScaledVector(side, dist * 0.9).addScaledVector(up, dist * 0.4);
    }
    c.lookAt(o.target);
    o.update();
  };
  flipBtn.addEventListener("click", flip);
  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    if (e.key === "r" || e.key === "R") reset();
    if (e.code === "KeyU") { e.stopImmediatePropagation(); flip(); }
  }, true);
  // Region (task 4.4): while on, dragging draws a box instead of moving the camera.
  const area = document.getElementById("area"), box = document.getElementById("box");
  let region = null, start = null;
  const frac = (e) => {
    const r = area.getBoundingClientRect();
    return [Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1),
            Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1)];
  };
  const drawBox = (r) => {
    if (!r) { box.style.display = "none"; return; }
    Object.assign(box.style, { display: "block", left: r[0] * 100 + "%", top: r[1] * 100 + "%",
      width: (r[2] - r[0]) * 100 + "%", height: (r[3] - r[1]) * 100 + "%" });
  };
  area.addEventListener("pointerdown", (e) => {
    start = frac(e); area.setPointerCapture(e.pointerId); e.preventDefault();
  });
  area.addEventListener("pointermove", (e) => {
    if (!start) return;
    const [x, y] = frac(e);
    region = [Math.min(start[0], x), Math.min(start[1], y),
              Math.max(start[0], x), Math.max(start[1], y)];
    drawBox(region);
  });
  area.addEventListener("pointerup", () => { start = null; });
  // Preview (4.3) and edit (4.4): the Space asks for the current camera (and box); the
  // orbit target lets a reloaded viewer start at the same view.
  window.addEventListener("message", (e) => {
    const d = e.data, c = viewer.camera;
    if (!d) return;
    if (d.type === "region_mode") {
      area.style.display = d.on ? "block" : "none";
      if (!d.on) { region = null; drawBox(null); }
      return;
    }
    if (d.type === "set_camera" && c && viewer.controls) {
      const ok = (a) => Array.isArray(a) && a.length === 3 && a.every(Number.isFinite);
      if (!ok(d.position) || !ok(d.target)) return;
      c.up.set(...cfg.up);
      c.position.set(...d.position);
      viewer.controls.target.set(...d.target);
      c.lookAt(...d.target);
      viewer.controls.update();
      return;
    }
    if (d.type !== "get_camera" || !c || !e.source) return;
    c.updateMatrixWorld();
    const t = viewer.controls ? viewer.controls.target : null;
    e.source.postMessage({ type: "camera", id: d.id, matrix: Array.from(c.matrixWorld.elements),
      fov: c.fov, aspect: c.aspect, target: t ? [t.x, t.y, t.z] : null,
      region: area.style.display === "block" ? region : null }, "*");
  });
  if (cfg.object) {
    const o = cfg.object;
    await viewer.addSplatScenes([
      { path: cfg.url, format: GS.SceneFormat.Splat },
      { path: o.url, format: GS.SceneFormat.Splat,
        position: o.position, rotation: o.quaternion, scale: o.scale },
    ], true);
    setupPlacement(THREE, viewer, o);
  } else {
    await viewer.addSplatScene(cfg.url, {
      format: GS.SceneFormat.Splat, showLoadingUI: true, progressiveLoad: true,
    });
  }
  const ownClick = viewer.onMouseClick.bind(viewer);
  viewer.onMouseClick = (mouse) => {
    for (const handle of clickHandlers) { if (handle(mouse)) return; }
    ownClick(mouse);
  };
  keepView(viewer);
  setupWalk(THREE, viewer);
  viewer.start();
  window.splatViewerReady = true;
} catch (err) {
  console.error(err);
  msg.style.display = "flex";
  msg.textContent = "The scene could not be shown: " + (err && err.message ? err.message : err);
}
</script>
</body></html>
"""


def scene_html(
    store,
    scene_path: str | None,
    height: int = 560,
    object_path: str | None = None,
    placement: dict | None = None,
    splat: Path | None = None,
    camera: Camera | None = None,
    full_detail: bool = False,
) -> str:
    """Viewer (or a message) for the scene version stored under `scene_path`.

    `store` is a `jobs.Store`; the `.splat` file is fetched to local disk first, unless
    `splat` gives a local file to show instead (e.g. with hidden objects removed).
    With `object_path` (an object job folder) and `placement` (`Placement.to_viewer()`,
    plus optional "floor" and "visible"), the generated object is shown too and can be
    moved live. `camera` keeps the user's view across a reload. `full_detail` shows all
    Gaussians instead of the lighter copy of a big scene (add-foliage-refinement).
    """
    if not scene_path:
        return placeholder("Pick a finished scene to view it here.", height)
    try:
        if splat is None:
            splat = store.download(f"{scene_path}/scene.splat")
    except Exception as e:  # network or auth trouble: say so instead of crashing the UI
        return placeholder(f"The scene file could not be fetched ({type(e).__name__}).", height)
    if splat is None:
        return placeholder(f"No scene file found in {scene_path}.", height)
    obj = None
    if object_path:
        try:
            obj_splat = store.download(f"{object_path}/object.splat")
        except Exception as e:
            return placeholder(
                f"The object file could not be fetched ({type(e).__name__}).", height
            )
        if obj_splat is None:
            return placeholder(f"No object file found in {object_path}.", height)
        obj = {"url": file_url(obj_splat), **(placement or {})}
    positions = splat_positions(splat)
    parts = scene_path.split("/")
    view_key = parts[1] if len(parts) > 1 and parts[0] == "scenes" else scene_path
    up = scene_up(store, parts[1]) if view_key != scene_path else DEFAULT_UP
    # A camera passed in (a reload) wins; otherwise start at the view saved in the browser.
    restore_view = camera is None
    camera = Camera(camera.position, camera.look_at, up) if camera else camera_for(positions, up)
    try:  # the browser gets a lighter copy of big scenes (see `light`)
        shown = splat if full_detail else light_splat(splat, Path(store.file_dir) / "light")
    except Exception:  # memory, disk or a bad file: show the full scene instead
        shown = splat
    return viewer_iframe(
        file_url(shown), camera, height, obj, floor_height(positions), view_key, restore_view
    )
