import pytest

from splat_studio import models
from splat_studio.editing import lab_prompts


def test_every_lab_editor_has_an_added_text_and_multi_image_ones_reference_wording():
    texts = lab_prompts.defaults()
    for key, spec in models.lab_editors().items():
        assert texts[f"{key}.added"] == lab_prompts.ADDED_DEFAULT
        assert (f"{key}.references" in texts) == (spec.max_images > 1), key
    assert not any(k.startswith(("sdxl-depth.", "sdxl-union.")) for k in texts)


def test_sent_prompt_adds_texts_in_order():
    sent = lab_prompts.sent_prompt("flux-kontext", "  make it   night ", 1)
    assert sent == "make it night. Keep everything else unchanged."
    texts = {"flux-kontext.added": "Keep the furniture unchanged."}
    assert lab_prompts.sent_prompt("flux-kontext", "make it night!", 1, texts) == (
        "make it night! Keep the furniture unchanged."
    )
    # References only with more than one image; {n} counts the main photo.
    refs = lab_prompts.sent_prompt("flux3-klein", "put this chair in", 3)
    assert refs.startswith("The first image is the one to edit. Images 2 to 3 are")
    assert "{n}" not in refs
    assert not lab_prompts.sent_prompt("flux3-klein", "add a lamp", 1).startswith("The first")


def test_emptied_text_adds_nothing():
    texts = {"qwen-edit.added": ""}
    assert lab_prompts.sent_prompt("qwen-edit", "make it red", 1, texts) == "make it red"


def test_own_prompt_must_be_given_and_short_enough():
    with pytest.raises(lab_prompts.LabPromptError, match="Type what"):
        lab_prompts.sent_prompt("qwen-edit", "   ", 1)
    with pytest.raises(lab_prompts.LabPromptError, match="limit is 1000"):
        lab_prompts.own_prompt("x" * 1001)


def test_clean_keeps_changes_only_and_checks_them():
    assert lab_prompts.clean({"qwen-edit.added": "Keep everything else unchanged."}) == {}
    assert lab_prompts.clean({"qwen-edit.added": " Keep  the sky. "}) == {
        "qwen-edit.added": "Keep the sky."
    }
    with pytest.raises(lab_prompts.LabPromptError, match="only use {n}"):
        lab_prompts.clean({"flux3-klein.references": "Images 2 to {count}"})
    with pytest.raises(lab_prompts.LabPromptError, match="Unknown lab text"):
        lab_prompts.clean({"sdxl-depth.added": "x"})
    with pytest.raises(lab_prompts.LabPromptError, match="limit is 400"):
        lab_prompts.clean({"qwen-edit.added": "x" * 401})


def test_no_negative_prompt_until_an_editor_uses_one():
    assert lab_prompts.negative("qwen-edit") is None
    assert all("negative" not in lab_prompts.fields(k) for k in models.lab_editors())


def test_labels_name_the_editor():
    name, when = lab_prompts.label("flux3-klein.references")
    assert name == "FLUX 3 Klein: Reference wording" and "{n}" in when
