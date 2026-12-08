import json

import pytest

from splat_studio import models
from splat_studio.space import viewpoints as vps
from splat_studio.space.jobs import LocalStore


def cam(x: float = 0.0) -> dict:
    return {"c2w": [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 5], [0, 0, 0, 1]],
            "fov_deg": 50.0, "aspect": 1.5}  # fmt: skip


def _default_starters() -> list[vps.Starter]:
    text = "\n".join(f"{label}: {body}" for label, body in vps.DEFAULT_STARTERS)
    return vps.parse_starters(text)


def test_new_scene_has_no_viewpoints_and_the_default_future_settings(tmp_path) -> None:
    setup = vps.load_setup(LocalStore(tmp_path), "s1")
    assert setup.viewpoints == [] and setup.starters == []
    assert setup.editors == [models.DEFAULT_EDITOR] and setup.editor == models.DEFAULT_EDITOR
    assert (setup.seed, setup.speed) == (0, vps.DEFAULT_SPEED)


def test_old_setup_with_one_editor_and_starters_loads_and_keeps_them(tmp_path) -> None:
    store = LocalStore(tmp_path)
    store.write_json(vps.setup_path("s1"), {
        "viewpoints": [], "editor": "flux-kontext", "instructions": {},
        "starters": [{"id": "a", "label": "a", "text": "reeds"}],
    })  # fmt: skip
    setup = vps.load_setup(store, "s1")
    assert setup.editors == ["flux-kontext"] and setup.starters[0].text == "reeds"
    assert (setup.seed, setup.speed) == (0, vps.DEFAULT_SPEED)
    vps.save_setup(store, "s1", setup)
    raw = store.read_json(vps.setup_path("s1"))
    assert raw["editor"] == "flux-kontext" and raw["starters"][0]["text"] == "reeds"


def test_future_settings_are_checked_and_round_trip(tmp_path) -> None:
    store, setup = LocalStore(tmp_path), vps.default_setup()
    vps.set_future_settings(setup, ["qwen-edit", "sdxl-depth", "qwen-edit"], "7", "quality")
    assert setup.editors == ["sdxl-depth", "qwen-edit"]  # registry order, no duplicates
    vps.save_setup(store, "s1", setup)
    back = vps.load_setup(store, "s1")
    assert (back.editors, back.seed, back.speed) == (["sdxl-depth", "qwen-edit"], 7, "quality")
    for keys, seed, speed in (([], 0, "fast"), (["nope"], 0, "fast"),
                              (["sdxl-depth"], -1, "fast"), (["sdxl-depth"], "x", "fast"),
                              (["sdxl-depth"], 0, "slow")):  # fmt: skip
        with pytest.raises(vps.ViewpointError):
            vps.set_future_settings(setup, keys, seed, speed)
    assert setup.editors == ["sdxl-depth", "qwen-edit"]  # unchanged after a refusal


def test_viewpoints_add_rename_reorder_remove_round_trip(tmp_path) -> None:
    store = LocalStore(tmp_path)
    setup = vps.load_setup(store, "s1")
    bridge = vps.add_viewpoint(setup, "  bridge ", 1, cam(0), target=[0, 0, 0], now=1.0)
    east = vps.add_viewpoint(setup, "east bank", 1, cam(1), now=2.0)
    auto = vps.add_viewpoint(setup, "", 2, cam(2), now=3.0)
    assert (bridge.name, auto.name, auto.version) == ("bridge", "view 3", 2)
    assert len({bridge.id, east.id, auto.id}) == 3
    vps.rename_viewpoint(setup, east.id, "east  bank, low")
    vps.move_viewpoint(setup, auto.id, -1)
    vps.move_viewpoint(setup, bridge.id, -1)  # already first: stays
    vps.save_setup(store, "s1", setup)

    raw = json.loads((tmp_path / "viewpoints/s1/setup.json").read_text())
    assert set(raw) == {"viewpoints", "starters", "editor", "editors", "seed", "speed",
                        "instructions"}  # fmt: skip
    back = vps.load_setup(store, "s1")
    assert [v.name for v in back.ordered()] == ["bridge", "view 3", "east bank, low"]
    assert back.get(bridge.id).camera == cam(0) and back.get(bridge.id).target == [0, 0, 0]

    vps.remove_viewpoint(back, east.id)
    assert [v.name for v in back.ordered()] == ["bridge", "view 3"]
    with pytest.raises(vps.ViewpointError):
        vps.remove_viewpoint(back, east.id)
    with pytest.raises(vps.ViewpointError):
        vps.rename_viewpoint(back, bridge.id, " ")
    with pytest.raises(vps.ViewpointError):
        vps.add_viewpoint(back, "x" * 41, 1, cam())
    assert vps.view_prefix("s1", bridge.id) == f"viewpoints/s1/{bridge.id}"


def test_same_view_ignores_fov_and_tiny_differences() -> None:
    a, b = cam(0), {**cam(0), "fov_deg": 60.0, "aspect": 1.0}
    b["c2w"][0][3] = 1e-5
    assert vps.same_view(a, b)
    assert not vps.same_view(a, cam(0.5))
    assert not vps.same_view(a, None)


def test_viewer_target_is_ahead_of_camera_without_stored_target() -> None:
    vp = vps.Viewpoint("v", "x", 1, cam(2), 0, 0.0)
    assert vps.viewer_target(vp) == [2.0, 0.0, 4.0]  # one unit along -z
    vp.target = [1, 2, 3]
    assert vps.viewer_target(vp) == [1, 2, 3]


def test_starters_parse_keep_ids_and_reject_bad_lines() -> None:
    old = _default_starters()
    text = vps.starters_text(old).replace("new low-rise housing", "terraced houses")
    new = vps.parse_starters(text + "\n\n", old)
    assert [s.id for s in new] == [s.id for s in old]
    assert new[3].text.startswith("terraced houses")
    renamed = vps.parse_starters("Water play: a beach for children", old)
    assert renamed[0].id == "water-play"
    for bad in ["no colon here", "label:", "a: x\nA: y", ":text", f"a: {'x' * 201}"]:
        with pytest.raises(vps.ViewpointError):
            vps.parse_starters(bad, old)
    assert vps.parse_starters("", old) == []


def test_editor_choice_is_checked_against_registry() -> None:
    setup = vps.default_setup()
    assert vps.set_editor(setup, "sdxl-depth").editor == "sdxl-depth"
    with pytest.raises(vps.ViewpointError):
        vps.set_editor(setup, "unknown")


def test_lab_models_are_not_scene_defaults() -> None:
    setup = vps.Setup()
    with pytest.raises(vps.ViewpointError, match="Unknown model"):
        vps.set_future_settings(setup, ["flux3-klein"], 0, "fast")
    vps.set_future_settings(setup, ["qwen-edit"], 0, "fast")
    assert setup.editors == ["qwen-edit"]
    old = {"viewpoints": [], "starters": [], "editors": ["llada-image", "flux-kontext"]}
    assert vps.Setup.from_dict(old).editors == ["flux-kontext"]
