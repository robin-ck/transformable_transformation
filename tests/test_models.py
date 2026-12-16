import re

import pytest

from splat_studio import models


def test_all_models_have_allowed_licence():
    allowed = models.ALLOWED_LICENCES | models.RESEARCH_ONLY_LICENCES
    for spec in models.ALL:
        if spec.api:
            assert spec.licence in models.API_LICENCES, spec.repo_id
        else:
            assert spec.licence in allowed, spec.repo_id


def test_research_only_models_are_never_default_or_outside_editors():
    in_editors = {m for e in models.EDITORS.values() for m in e.models}
    behind_action = set(models.RESEARCH_ONLY_TOOLS)
    for spec in models.ALL:
        if spec.licence in models.RESEARCH_ONLY_LICENCES:
            assert spec in in_editors | behind_action, spec.repo_id
    assert not models.editor_spec(None).research_only
    for editor in models.EDITORS.values():
        assert editor.research_only == ("research use only" in editor.name), editor.key


def test_revisions_are_pinned_commits():
    for spec in models.ALL:
        if spec.api:  # hosted API model: no Hub commit
            assert spec.revision == "" and spec.label == f"{spec.repo_id} (API)"
            continue
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision), spec.repo_id


def test_label_is_short_and_traceable():
    assert models.IMAGE_TO_3D.label == "microsoft/TRELLIS-image-large@25e0d31"


def test_repo_ids_unique():
    ids = [spec.repo_id for spec in models.ALL]
    assert len(ids) == len(set(ids))


def test_editor_registry_has_default_with_allowed_licences():
    spec = models.editor_spec(None)
    assert spec.key == models.DEFAULT_EDITOR == "sdxl-depth"
    assert models.editor_spec("sdxl-depth") is spec
    assert spec.licence == "openrail++"
    allowed = models.ALLOWED_LICENCES | models.RESEARCH_ONLY_LICENCES | models.API_LICENCES
    for editor in models.EDITORS.values():
        assert editor.licence
        assert all(m.licence in allowed for m in editor.models), editor.key


def test_editor_label_matches_what_previews_stored():
    label = f"{models.PREVIEW_BASE.label} + {models.PREVIEW_DEPTH.label}"
    assert models.editor_spec("sdxl-depth").label == label


def test_unknown_editor_is_refused():
    with pytest.raises(KeyError, match="sdxl-depth"):
        models.editor_spec("hidream-e1")


def test_make_editor_builds_without_loading_models():
    from splat_studio.editing import restyle

    editor = restyle.make_editor()
    assert (editor.key, editor.uses_depth, editor.pipe) == ("sdxl-depth", True, None)
    assert editor.label == models.editor_spec(None).label
    with pytest.raises(KeyError):
        restyle.make_editor("nope")


def test_kontext_editor_runs_in_its_own_class_without_depth():
    from splat_studio.editing import restyle

    spec = models.editor_spec("flux-kontext")
    assert (spec.modal_class, spec.uses_depth, spec.research_only) == (
        "KontextRenderer",
        False,
        True,
    )
    editor = restyle.make_editor("flux-kontext")
    assert (editor.key, editor.uses_depth, editor.pipe) == ("flux-kontext", False, None)
    assert editor.label == "black-forest-labs/FLUX.1-Kontext-dev@24e9ded"


def test_sdpa_shim_drops_false_gqa_and_refuses_true():
    import types

    from splat_studio.editing import restyle

    calls = []

    def old_sdpa(query, key, value, attn_mask=None, scale=None):  # torch 2.4 signature
        calls.append((query, scale))
        return "out"

    f = types.SimpleNamespace(scaled_dot_product_attention=old_sdpa)
    restyle.allow_sdpa_without_gqa(f)
    restyle.allow_sdpa_without_gqa(f)  # wrapping twice is a no-op
    assert f.scaled_dot_product_attention(query=1, key=2, value=3, scale=0.5,
                                          enable_gqa=False) == "out"  # fmt: skip
    assert calls == [(1, 0.5)]
    with pytest.raises(NotImplementedError):
        f.scaled_dot_product_attention(query=1, key=2, value=3, enable_gqa=True)

    def new_sdpa(query, key, value, enable_gqa=False):
        return "new"

    g = types.SimpleNamespace(scaled_dot_product_attention=new_sdpa)
    restyle.allow_sdpa_without_gqa(g)
    assert g.scaled_dot_product_attention is new_sdpa


def test_every_editor_sets_its_steps():
    assert models.editor_spec("sdxl-depth").steps == 30  # Preview tool keeps 30
    for spec in models.EDITORS.values():
        # Lab editors with a fixed distilled schedule run the same steps at both speeds.
        assert 0 < spec.fast_steps <= spec.steps, spec.key
        if spec.scene_editor:
            assert spec.fast_steps < spec.steps, spec.key


def test_only_kontext_masks_with_open_models():
    kontext = models.editor_spec("flux-kontext")
    assert kontext.can_mask and not models.editor_spec("sdxl-depth").can_mask
    assert kontext.mask_models == (models.MASK_DETECTOR, models.MASK_SEGMENTER)
    for spec in kontext.mask_models:
        assert spec in models.ALL and spec.licence in models.ALLOWED_LICENCES
    # Mask models stay out of the editor's label, so old futures' labels still match.
    assert kontext.label == models.KONTEXT.label


def test_new_editors_are_open_licence_and_never_default():
    # add-futures-editors
    for key in ("sdxl-union", "qwen-edit", "flux2-klein", "step1x-edit"):
        spec = models.editor_spec(key)
        assert all(m.licence in models.ALLOWED_LICENCES for m in spec.models), key
        assert all(m in models.ALL for m in spec.models), key
        assert not spec.research_only and spec.key != models.DEFAULT_EDITOR
        assert spec.modal_class.endswith("Renderer") and spec.tag != spec.name


def test_kind_decides_masking_and_depth():
    for spec in models.EDITORS.values():
        assert spec.kind in (models.RESTYLE, models.INSTRUCT), spec.key
        # Instruction editors need no depth; restyle editors do. Scene instruction editors
        # mask; Image lab editors (not scene editors) do not.
        assert spec.instruct == (not spec.uses_depth), spec.key
        assert spec.can_mask == (spec.instruct and spec.scene_editor), spec.key
    assert len({s.modal_class for s in models.EDITORS.values()}) == len(models.EDITORS)
    assert len({s.tag for s in models.EDITORS.values()}) == len(models.EDITORS)


def test_union_editor_label_names_all_three_models():
    label = models.editor_spec("sdxl-union").label
    assert label.startswith(models.PREVIEW_BASE.label + " + xinsir/controlnet-union-sdxl-1.0@")
    assert label.endswith("ByteDance/SDXL-Lightning@c9a24f4")


def test_make_editor_for_every_key_without_loading():
    from splat_studio.editing import restyle

    for key, spec in models.EDITORS.items():
        editor = restyle.make_editor(key)
        assert (editor.key, editor.label, editor.pipe) == (key, spec.label, None)
        assert editor.uses_depth == spec.uses_depth


def test_lightning_adapter_and_sizes():
    from splat_studio.editing import restyle

    assert [restyle.lightning_adapter(s) for s in (2, 4, 5, 8)] == [
        "4step", "4step", "8step", "8step"]  # fmt: skip
    for spec in (models.editor_spec("qwen-edit"), models.editor_spec("sdxl-union")):
        assert restyle.lightning_adapter(spec.fast_steps) == "4step"
        assert restyle.lightning_adapter(spec.steps) == "8step"
    assert restyle.multiple_of((1410, 770)) == (1408, 768)
    assert restyle.multiple_of((8, 8)) == (16, 16)


def test_canny_control_is_rgb_edges_of_same_size():
    pytest.importorskip("cv2")
    from PIL import Image, ImageDraw

    from splat_studio.editing import restyle

    img = Image.new("RGB", (64, 48), "black")
    ImageDraw.Draw(img).rectangle((16, 12, 47, 35), fill="white")
    edges = restyle.canny_control(img)
    assert edges.size == img.size and edges.mode == "RGB"
    px = edges.load()
    assert px[0, 0] == (0, 0, 0) and any(px[16, y] == (255, 255, 255) for y in range(12, 36))


def test_lab_editors_are_instruction_editors_and_not_scene_editors():
    lab = models.lab_editors()
    assert all(e.instruct for e in lab.values())
    assert {"flux-kontext", "qwen-edit", "flux2-klein", "step1x-edit"} <= set(lab)
    assert not {"sdxl-depth", "sdxl-union"} & set(lab)
    for key in ("qwen-image-21", "flux3-klein", "llada-image", "fibo2-edit",
                "gpt-image-sunburst"):  # fmt: skip
        spec = models.editor_spec(key)
        assert key in lab and not spec.scene_editor and not spec.can_mask
        assert key not in models.scene_editors()
    assert models.DEFAULT_EDITOR in models.scene_editors()


def test_every_editor_takes_at_least_one_image():
    for editor in models.EDITORS.values():
        assert editor.max_images >= 1, editor.key
        # Restyle editors get one render plus a control image, never references.
        if not editor.instruct:
            assert editor.max_images == 1, editor.key


def test_llada_editor_loads_the_pinned_snapshot_from_a_local_folder(monkeypatch, tmp_path):
    # The authors' LLaDAImagePipeline.from_pretrained takes no `revision`; the pinned
    # commit is fetched with snapshot_download and the pipeline gets the local folder.
    import sys
    import types

    import huggingface_hub

    from splat_studio.editing import restyle

    calls = {}

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, path, *, torch_dtype=None, device=None):
            calls["load"] = (path, torch_dtype, device)
            return cls()

    def fake_download(repo_id, revision=None, **_):
        calls["download"] = (repo_id, revision)
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(bfloat16="bf16"))
    monkeypatch.setitem(sys.modules, "src", types.SimpleNamespace(LLaDAImagePipeline=FakePipeline))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    monkeypatch.setenv(restyle.LLADA_DIR_ENV, str(tmp_path))

    editor = restyle.make_editor("llada-image")
    editor.load()
    (model,) = models.editor_spec("llada-image").models
    assert calls["download"] == (model.repo_id, model.revision)
    assert calls["load"] == (str(tmp_path), "bf16", "cuda")
    assert isinstance(editor.pipe, FakePipeline)


def test_fibo2_edit_sends_plain_text_and_references_without_guidance():
    # The lab sends plain text, which BriaFibo2Pipeline takes as the edit instruction;
    # references follow the main image in one list.
    from PIL import Image

    from splat_studio.editing import restyle

    calls = []

    class FakePipe:
        def __call__(self, **kw):
            calls.append(kw)
            return type("Out", (), {"images": [Image.new("RGB", (1024, 768))]})()

    spec = models.editor_spec("fibo2-edit")
    assert spec.research_only and spec.max_images == 5 and spec.modal_class == "Fibo2EditRenderer"
    editor = restyle.make_editor("fibo2-edit")
    editor.pipe = FakePipe()
    editor._seeded = lambda seed: seed  # no torch in the tests
    main, ref = Image.new("RGB", (640, 480)), Image.new("RGB", (100, 100))
    out = editor.edit([main, ref], "  add a pond  ", 7, steps=4)
    (kw,) = calls
    assert kw["prompt"] == "add a pond" and kw["image"] == [main, ref]
    assert (kw["num_inference_steps"], kw["guidance_scale"], kw["generator"]) == (4, 1.0, 7)
    assert out.size == main.size
    editor.edit([main], "x", 0)
    assert calls[1]["image"] == main


def test_api_editors_are_lab_only_and_never_default():
    for spec in models.EDITORS.values():
        if any(m.api for m in spec.models):
            assert not spec.scene_editor and spec.key != models.DEFAULT_EDITOR, spec.key
            assert spec.licence in models.API_LICENCES and not spec.research_only


def test_gpt_image_sends_all_images_as_pngs_at_max_quality(monkeypatch):
    import base64
    import io
    import types

    from PIL import Image

    from splat_studio.editing import restyle

    calls = []
    buf = io.BytesIO()
    Image.new("RGB", (1536, 1024), "green").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    class FakeImages:
        def edit(self, **kw):
            calls.append(kw)
            return types.SimpleNamespace(data=[types.SimpleNamespace(b64_json=b64)], usage=None)

    spec = models.editor_spec("gpt-image-sunburst")
    assert spec.max_images == 5 and spec.modal_class == "GptImageSunburstRenderer"
    assert spec.label == "openai/gpt-image-2.6-sunburst (API)"
    editor = restyle.make_editor("gpt-image-sunburst")
    editor.pipe = types.SimpleNamespace(images=FakeImages())
    main, ref = Image.new("RGB", (640, 480)), Image.new("RGBA", (100, 100))
    out = editor.edit([main, ref], "  add a pond  ", 7, steps=1)
    (kw,) = calls
    assert kw["model"] == "gpt-image-2.6-sunburst" and kw["quality"] == "max"
    assert kw["prompt"] == "add a pond" and kw["size"] == "auto" and kw["n"] == 1
    names = [f[0] for f in kw["image"]]
    assert names == ["image_1.png", "image_2.png"]
    assert all(f[2] == "image/png" and f[1].startswith(b"\x89PNG") for f in kw["image"])
    assert out.size == main.size  # back to the main image's size
    assert editor.last_info["seed_used"] is False and editor.last_info["api_size"] == [1536, 1024]


def test_gpt_image_load_needs_a_key(monkeypatch):
    import sys
    import types

    from splat_studio.editing import restyle

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda **kw: kw))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    editor = restyle.make_editor("gpt-image-sunburst")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        editor.load()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    editor.load()
    assert editor.pipe == {"max_retries": 2, "timeout": 300}
