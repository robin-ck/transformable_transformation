from pathlib import Path

import pytest
from PIL import Image

from splat_studio import models
from splat_studio.space import lab
from splat_studio.space.jobs import JobManager, LocalStore, check_folders


class FakeClient:
    def __init__(self) -> None:
        self.submitted: list[tuple] = []

    def submit_lab(self, job_id, out_prefix, main_path, ref_paths, prompt, **kw) -> str:
        self.submitted.append((job_id, out_prefix, main_path, ref_paths, prompt, kw))
        return f"fc-{job_id}"

    def poll(self, call_id):
        return ("running", None)


def _photo(path: Path, size=(320, 200)) -> Path:
    Image.new("RGB", size, (90, 120, 60)).save(path)
    return path


def _manager(tmp_path: Path, owner: str) -> tuple[JobManager, FakeClient]:
    client = FakeClient()
    return JobManager(LocalStore(tmp_path / "store"), client, lambda: 100.0,
                      prefix=lab.prefix(owner)), client  # fmt: skip


def _run(tmp_path, owner, editors=("flux-kontext", "qwen-edit"), refs=0):
    mgr, client = _manager(tmp_path, owner)
    main = _photo(tmp_path / "room.jpg")
    ref_files = [_photo(tmp_path / f"chair{i}.png") for i in range(refs)]
    main_p, ref_ps, own, keys = lab.check_run(main, ref_files, "paint the walls", list(editors))
    batch = lab.new_batch_id(100.0)
    main_path, ref_paths = lab.upload_inputs(mgr, owner, batch, main_p, ref_ps, tmp_path / "t")
    jobs = []
    for key in keys:
        params = lab.lab_params(batch, key, own, {}, 1 + len(ref_ps), 3, "fast",
                                main_path, ref_paths)  # fmt: skip
        jobs.append(mgr.create_lab(params, own))
    return mgr, client, jobs


def _finish(mgr, job):
    job.status = "done"
    mgr._save(job)


def test_owner_keys_are_random_and_checked():
    a, b = lab.new_owner_key(), lab.new_owner_key()
    assert a != b and lab.check_owner(a) == a
    for bad in (None, "", "short", "../" + a, a + "/x"):
        with pytest.raises(lab.LabError, match="reload"):
            lab.check_owner(bad)


def test_editors_need_enough_image_slots():
    usable, disabled = lab.editor_choices(1)
    assert usable == list(models.lab_editors()) and not disabled
    usable, disabled = lab.editor_choices(2)
    assert "flux3-klein" in usable and "qwen-edit" in usable
    assert disabled["flux-kontext"] == "takes one image only"
    usable, disabled = lab.editor_choices(5)
    assert "qwen-edit" in disabled and "takes at most 3" in disabled["qwen-edit"]


def test_check_run_refuses_missing_and_extra_inputs(tmp_path):
    main = _photo(tmp_path / "a.png")
    with pytest.raises(lab.LabError, match="main photo"):
        lab.check_run(None, [], "x", ["qwen-edit"])
    with pytest.raises(lab.LabError, match="Type what"):
        lab.check_run(main, [], " ", ["qwen-edit"])
    with pytest.raises(lab.LabError, match="Tick at least one"):
        lab.check_run(main, [], "x", [])
    with pytest.raises(lab.LabError, match="At most 4"):
        lab.check_run(main, [main] * 5, "x", ["flux3-klein"])
    with pytest.raises(lab.LabError, match="Kontext cannot use reference"):
        lab.check_run(main, [main], "x", ["flux-kontext", "flux3-klein"])
    with pytest.raises(lab.LabError, match="Unknown editor"):
        lab.check_run(main, [], "x", ["sdxl-depth"])
    text = tmp_path / "notes.txt"
    text.write_text("hi")
    with pytest.raises(lab.LabError, match="PNG, JPEG or WebP"):
        lab.check_run(text, [], "x", ["qwen-edit"])


def test_run_uploads_inputs_once_and_starts_one_job_per_editor(tmp_path):
    owner = lab.new_owner_key()
    mgr, client, jobs = _run(tmp_path, owner)
    assert [j.params["editor"] for j in jobs] == ["flux-kontext", "qwen-edit"]
    assert len({j.params["batch"] for j in jobs}) == 1
    main_paths = {c[2] for c in client.submitted}
    assert len(main_paths) == 1
    (main_path,) = main_paths
    assert main_path.startswith(f"lab/{owner}/in-") and main_path.endswith("/main.png")
    job_id, out_prefix, _, refs, prompt, kw = client.submitted[0]
    assert out_prefix == f"lab/{owner}/{job_id}" and refs == []
    assert prompt == "paint the walls. Keep everything else unchanged."
    assert kw == {"class_name": "KontextRenderer", "seed": 3, "steps": 20, "negative": None}
    assert jobs[0].params["prompt_texts"]["flux-kontext.added"]
    # The worker accepts exactly these paths, and nothing of another owner.
    assert lab.check_job_prefix(out_prefix, job_id) == out_prefix
    assert lab.check_input_path(main_path, out_prefix) == main_path
    other = f"lab/{lab.new_owner_key()}/{job_id}"
    with pytest.raises(lab.LabError):
        lab.check_input_path(main_path, other)
    with pytest.raises(lab.LabError):
        lab.check_job_prefix(f"previews/{job_id}", job_id)


def test_uploaded_images_are_upright_pngs_and_capped(tmp_path):
    big = _photo(tmp_path / "big.jpg", (4000, 1000))
    out = lab.prepare_image(big, tmp_path / "out" / "main.png")
    with Image.open(out) as img:
        assert img.format == "PNG" and max(img.size) == lab.MAX_SIDE
    with pytest.raises(lab.LabError, match="smaller than 64"):
        lab.prepare_image(_photo(tmp_path / "tiny.png", (40, 300)), tmp_path / "x.png")


def test_references_go_to_multi_image_editors(tmp_path):
    owner = lab.new_owner_key()
    _, client, jobs = _run(tmp_path, owner, editors=("flux3-klein",), refs=2)
    refs, prompt = client.submitted[0][3], client.submitted[0][4]
    assert [r.rsplit("/", 1)[-1] for r in refs] == ["ref1.png", "ref2.png"]
    assert prompt.startswith("The first image is the one to edit. Images 2 to 3")


def test_another_browser_sees_nothing(tmp_path):
    owner, other = lab.new_owner_key(), lab.new_owner_key()
    mgr, _, jobs = _run(tmp_path, owner)
    for job in jobs:
        _finish(mgr, job)
    mine = [mgr.get(d) for d in lab.job_folders(mgr)]
    assert [b for b, _ in lab.runs(mine)] == [jobs[0].params["batch"]]
    theirs, _ = _manager(tmp_path, other)
    assert lab.job_folders(theirs) == []
    with pytest.raises(lab.LabError, match="not found"):
        lab.get_own(theirs, jobs[0].job_id)
    with pytest.raises(lab.LabError, match="not found"):
        lab.delete_result(theirs, jobs[0].job_id)
    with pytest.raises(lab.LabError, match="not found"):
        lab.get_own(mgr, "../../scenes/x")


def test_delete_result_removes_inputs_with_the_last_one(tmp_path):
    owner = lab.new_owner_key()
    mgr, _, jobs = _run(tmp_path, owner)
    inputs = Path(mgr.store.file_dir) / lab.inputs_folder(owner, jobs[0].params["batch"])
    with pytest.raises(lab.LabError, match="still being made"):
        lab.delete_result(mgr, jobs[0].job_id)
    for job in jobs:
        _finish(mgr, job)
    lab.delete_result(mgr, jobs[0].job_id)
    assert inputs.is_dir() and mgr.get(jobs[0].job_id) is None
    lab.delete_result(mgr, jobs[1].job_id)
    assert not inputs.exists()


def test_delete_all_keeps_running_runs(tmp_path):
    owner = lab.new_owner_key()
    mgr, _, done = _run(tmp_path, owner)
    for job in done:
        _finish(mgr, job)
    _, _, running = _run(tmp_path, owner, editors=("qwen-edit",))
    lab.save_texts(mgr, owner, {"qwen-edit.added": "Keep the sky."})
    assert lab.delete_all(mgr, owner) == 2
    left = lab.job_folders(mgr)
    assert left == [running[0].job_id]
    assert lab.load_texts(mgr, owner) == {}
    folders = [d for d in mgr.store.list_dirs(mgr.prefix) if d.startswith(lab.INPUTS)]
    assert folders == [f"{lab.INPUTS}{running[0].params['batch']}"]


def test_saved_texts_are_per_browser_and_checked(tmp_path):
    a, b = lab.new_owner_key(), lab.new_owner_key()
    mgr_a, _ = _manager(tmp_path, a)
    mgr_b, _ = _manager(tmp_path, b)
    assert lab.save_texts(mgr_a, a, {"qwen-edit.added": "Keep the sky."}) == {
        "qwen-edit.added": "Keep the sky."
    }
    assert lab.load_texts(mgr_a, a) == {"qwen-edit.added": "Keep the sky."}
    assert lab.load_texts(mgr_b, b) == {}
    with pytest.raises(lab.LabError, match="only use {n}"):
        lab.save_texts(mgr_a, a, {"flux3-klein.references": "{count}"})
    lab.reset_texts(mgr_a, a)
    assert lab.load_texts(mgr_a, a) == {}


def test_details_show_sent_text_and_inputs(tmp_path):
    owner = lab.new_owner_key()
    _, _, jobs = _run(tmp_path, owner, editors=("flux3-klein",), refs=1)
    md = lab.details_markdown(jobs[0])
    assert "**Your text:** paint the walls" in md
    assert "**Sent to the editor:** The first image" in md
    assert "main photo + 1 reference image(s)" in md and "FLUX 3 Klein" in md


def test_lab_folders_may_be_deleted_but_not_the_owner_folder():
    owner = lab.new_owner_key()
    assert check_folders([f"lab/{owner}/20261208-100000-abcdef"])
    for bad in (f"lab/{owner}", "lab", f"lab/{owner}/..", "lab/short/20261208-100000-abcdef"):
        with pytest.raises(ValueError):
            check_folders([bad])
