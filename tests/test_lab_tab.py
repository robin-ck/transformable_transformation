"""Handlers of the Image lab tab (space/lab_tab.py), without a browser or GPU."""

import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "space"))

gr = pytest.importorskip("gradio")  # CI installs no Gradio; run locally
import lab_tab  # noqa: E402

from splat_studio.space import lab  # noqa: E402
from splat_studio.space.jobs import LocalStore  # noqa: E402


class FakeClient:
    def __init__(self) -> None:
        self.submitted: list[tuple] = []
        self.results: dict[str, dict] = {}

    def submit_lab(self, job_id, out_prefix, main_path, ref_paths, prompt, **kw) -> str:
        self.submitted.append((job_id, out_prefix, main_path, ref_paths, prompt, kw))
        return f"fc-{job_id}"

    def poll(self, call_id):
        r = self.results.get(call_id)
        return ("finished", r) if r is not None else ("running", None)


@pytest.fixture
def tab(tmp_path):
    state = lab_tab.Lab(LocalStore(tmp_path / "store"))
    client = FakeClient()
    real = state.manager

    def manager(owner):
        mgr = real(owner)
        mgr.client = client
        return mgr

    state.manager = manager
    return state, lab_tab.make_handlers(state), client


def _photo(path: Path) -> str:
    Image.new("RGB", (200, 120), (10, 80, 140)).save(path)
    return str(path)


def _texts():
    return list(lab_tab.lab_prompts.defaults().values())


def test_open_makes_a_key_once_and_keeps_it(tab):
    _, h, _ = tab
    owner, *_ = h["open"](None)
    assert lab.check_owner(owner) == owner
    again, *rest = h["open"](owner)
    assert again == owner and len(rest) == 2 + len(lab_tab.TEXT_KEYS)


def test_references_limit_the_models(tab):
    _, h, _ = tab
    update, note = h["refs"](["a.png", "b.png"], ["flux-kontext"])
    keys = [k for _, k in update["choices"]]
    assert "flux-kontext" not in keys and "flux3-klein" in keys
    assert update["value"] == [keys[0]]
    assert "Kontext takes one image only" in note
    update, note = h["refs"]([], ["flux-kontext"])
    assert update["value"] == ["flux-kontext"] and note == ""


def test_sent_text_follows_the_prompt_texts(tab):
    _, h, _ = tab
    texts = _texts()
    texts[lab_tab.TEXT_KEYS.index("qwen-edit.added")] = "Keep the sky."
    md = h["sent"](["flux-kontext", "qwen-edit"], "make it night", [], *texts)
    assert "**Kontext:** make it night. Keep everything else unchanged." in md
    assert "**Qwen:** make it night. Keep the sky." in md
    assert h["sent"]([], "x", [], *texts) == "*Tick at least one model.*"


def test_run_tick_pick_and_delete(tab, tmp_path):
    state, h, client = tab
    owner = h["open"](None)[0]
    main = _photo(tmp_path / "room.png")
    status, running, _ = h["run"](owner, main, [], "paint the walls", ["flux-kontext"], 2,
                                  "fast", *_texts())  # fmt: skip
    assert status.startswith("⏳ Running Kontext") and running
    (job_id, out_prefix, *_rest) = client.submitted[0]
    assert out_prefix == f"lab/{owner}/{job_id}"
    # The worker finishes: the tick shows the image and adds a tile.
    Image.new("RGB", (64, 64)).save(tmp_path / "r.jpg")
    client.results[f"fc-{job_id}"] = {
        "status": "done", "image_jpeg": (tmp_path / "r.jpg").read_bytes()
    }  # fmt: skip
    out = h["tick"](owner, running)
    assert out[0].startswith("✅ Kontext") and out[2] and out[6] == job_id
    assert out[5] == [job_id]
    # Another browser cannot open it.
    other = h["open"](None)[0]
    pick = gr.SelectData(None, {"index": 0, "value": None})
    with pytest.raises(gr.Error):
        h["pick"](other, [job_id], pick)
    image, details, shown = h["pick"](owner, [job_id], pick)
    assert shown == job_id and "paint the walls" in details
    msg, *_, keys, shown = h["delete"](owner, job_id)
    assert msg == "Deleted the result." and keys == [] and shown is None


def test_run_refuses_a_one_image_model_with_references(tab, tmp_path):
    _, h, _ = tab
    owner = h["open"](None)[0]
    main = _photo(tmp_path / "a.png")
    with pytest.raises(gr.Error, match="cannot use reference"):
        h["run"](owner, main, [main], "x", ["flux-kontext"], 0, "fast", *_texts())
