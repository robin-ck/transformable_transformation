"""The Futures tab's Make handlers (redesign-futures-tab) with the job manager faked.
Needs gradio to import space/app.py; skipped without it."""

from types import SimpleNamespace

import pytest

gr = pytest.importorskip("gradio")

from test_space_detect import _space_app  # noqa: E402


@pytest.fixture
def app(monkeypatch):
    space_app = _space_app()
    from splat_studio.space import viewpoints

    setup = viewpoints.default_setup()
    vp = viewpoints.add_viewpoint(setup, "bridge", 1, {"c2w": [[1, 0, 0, 0]] * 4})
    setup.seed, setup.speed = 5, "quality"
    made = []

    def create_preview(prompt, version_path, camera, seed, future, **kw):
        made.append({"prompt": prompt, "seed": seed, "future": future, **kw})
        return SimpleNamespace(job_id=f"j{len(made)}", status="queued", error=None,
                               params=future)  # fmt: skip

    monkeypatch.setattr(space_app, "_setup", lambda scene_id: setup)
    monkeypatch.setattr(space_app, "_save_setup", lambda scene_id, s: None)
    monkeypatch.setattr(space_app, "_warm_up", lambda *a: None)
    monkeypatch.setattr(space_app, "_view_render", lambda *a: None)
    monkeypatch.setattr(space_app.PREVIEWS, "create_preview", create_preview)
    monkeypatch.setattr(space_app, "RUNNING", {})
    return space_app, setup, vp, made


def test_make_uses_the_scene_seed_and_speed_and_one_job_per_model(app):
    space_app, _, vp, made = app
    out = space_app.on_make_future("s1", "reeds", "", vp.id, None, None, None,
                                   ["qwen-edit", "sdxl-depth"])  # fmt: skip
    assert [m["future"]["editor"] for m in made] == ["sdxl-depth", "qwen-edit"]
    assert {m["seed"] for m in made} == {5} and made[0]["future"]["speed"] == "quality"
    assert out[1] == "j1,j2" and "seed 5" in out[0]


def test_try_another_seed_picks_a_new_seed_and_keeps_the_setting(app, monkeypatch):
    space_app, setup, vp, made = app
    monkeypatch.setattr(space_app.random, "randint", lambda a, b: 4242)
    out = space_app.on_make_future("s1", "reeds", "", vp.id, None, None, None,
                                   ["sdxl-depth"], new_seed=True)  # fmt: skip
    assert made[0]["seed"] == 4242 and "seed 4242" in out[0] and setup.seed == 5


def test_make_needs_a_view_and_a_model_and_ignores_hidden_object(app):
    space_app, _, vp, made = app
    with pytest.raises(gr.Error, match="saved view"):
        space_app.on_make_future("s1", "reeds", "", None, None, None, None, ["sdxl-depth"])
    with pytest.raises(gr.Error, match="at least one"):
        space_app.on_make_future("s1", "reeds", "", vp.id, None, None, None, [])
    # Only SDXL ticked: the object box is hidden, so text left in it does not count.
    space_app.on_make_future("s1", "reeds", "chairs", vp.id, None, None, None, ["sdxl-depth"])
    assert "object_query" not in made[-1]["future"]


def test_models_change_shows_object_and_area_only_for_instruction_models():
    space_app = _space_app()
    group, note = space_app.on_models_change(["sdxl-depth"])
    assert group["elem_classes"] == ["limit-off"] and note["visible"] is False
    group, note = space_app.on_models_change(["sdxl-depth", "qwen-edit"])
    assert group["elem_classes"] == [] and note["visible"] is True and "SDXL" in note["value"]
