"""Drive inbox (add-drive-inbox), with a fake Drive."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from splat_studio.space import drive
from splat_studio.space.drive import FOLDER, Inbox, folder_id
from splat_studio.space.validation import UploadError

NOW = 1_800_000_000.0


def _t(seconds_ago: float) -> str:
    return datetime.fromtimestamp(NOW - seconds_ago, UTC).isoformat().replace("+00:00", "Z")


class FakeDrive:
    def __init__(self) -> None:
        self.files: dict[str, dict] = {}  # id -> {name, mimeType, size, createdTime, parent}
        self.downloads: list[str] = []
        self.n = 0

    def add(self, parent: str, name: str, ago: float = 3600, size: int = 10, folder=False):
        self.n += 1
        fid = f"id{self.n}"
        self.files[fid] = {
            "id": fid, "name": name, "mimeType": FOLDER if folder else "video/mp4",
            "size": str(size), "createdTime": _t(ago), "parent": parent,
        }  # fmt: skip
        return fid

    def children(self, folder_id: str) -> list[dict]:
        return [dict(f) for f in self.files.values() if f["parent"] == folder_id]

    def download(self, file_id: str, dest: Path) -> None:
        self.downloads.append(file_id)
        dest.write_bytes(b"x" * int(self.files[file_id]["size"]))

    def move(self, file_id: str, old_parent: str, new_parent: str) -> None:
        assert self.files[file_id]["parent"] == old_parent
        self.files[file_id]["parent"] = new_parent

    def create_folder(self, name: str, parent: str) -> str:
        return self.add(parent, name, folder=True)


@pytest.fixture
def fake():
    return FakeDrive()


def _inbox(fake) -> Inbox:
    return Inbox(fake, "inbox", clock=lambda: NOW)


def _photos(fake, name: str, n: int, ago: float = 3600, ext: str = ".jpg") -> str:
    folder = fake.add("inbox", name, ago=ago, folder=True)
    for i in range(n):
        fake.add(folder, f"IMG_{i:04d}{ext}", ago=ago)
    return folder


def test_lists_video_and_photo_folder(fake) -> None:
    fake.add("inbox", "garden.mov", ago=100, size=1500 * 1024**2)
    _photos(fake, "Bridge", 42)
    items = _inbox(fake).items()
    assert [(i.name, i.kind, i.count) for i in items] == [
        ("garden.mov", "video", 1),
        ("Bridge", "photos", 42),
    ]
    assert all(i.usable for i in items)
    assert items[0].label() == "garden.mov (video, 1.5 GB)"
    assert items[1].label().startswith("Bridge (42 photos")


def test_photos_still_arriving(fake) -> None:
    _photos(fake, "Park", 25, ago=30)
    [item] = _inbox(fake).items()
    assert item.arriving and not item.usable and item.count == 25


def test_used_folder_is_skipped_and_odd_files_are_unusable(fake) -> None:
    fake.add("inbox", "used", folder=True)
    fake.add("inbox", "notes.pdf")
    fake.add("inbox", "IMG_1.jpg")
    _photos(fake, "Phone", 30, ext=".heic")
    items = {i.name: i for i in _inbox(fake).items()}
    assert set(items) == {"notes.pdf", "IMG_1.jpg", "Phone"}
    assert all(i.kind == "unusable" for i in items.values())
    assert "subfolder" in items["IMG_1.jpg"].reason
    assert "HEIC" in items["Phone"].reason


def test_folder_with_one_video(fake) -> None:
    folder = fake.add("inbox", "River", folder=True)
    fake.add(folder, "clip.mp4", size=50)
    [item] = _inbox(fake).items()
    assert item.kind == "video" and item.folder and item.size == 50


def test_fetch_photos_and_mark_used(fake, tmp_path: Path) -> None:
    folder = _photos(fake, "Bridge", 21)
    fake.add(folder, "readme.txt")
    inbox = _inbox(fake)
    item, paths = inbox.fetch(folder, tmp_path)
    assert item.kind == "photos" and len(paths) == 21 and all(p.is_file() for p in paths)
    assert "readme.txt" not in {p.name for p in paths}
    inbox.mark_used(folder)
    inbox.mark_used(fake.add("inbox", "a.mp4"))
    used = [f for f in fake.files.values() if f["name"] == "used"]
    assert len(used) == 1  # created once, then reused
    fake.add("inbox", "new.mov", ago=10)
    items = inbox.items()
    assert [(i.name, i.used) for i in items][0] == ("new.mov", False)  # new items first
    assert {i.name for i in items if i.used} == {"Bridge", "a.mp4"}
    # A used item can be made into a scene again; it stays in `used`.
    item, paths = inbox.fetch(folder, tmp_path / "again")
    assert item.used and len(paths) == 21
    inbox.mark_used(folder)
    assert fake.files[folder]["parent"] == used[0]["id"]


def test_moving_inbox_records_jobs_in_store(fake, tmp_path: Path) -> None:
    from splat_studio.space.jobs import LocalStore

    store = LocalStore(tmp_path)
    inbox = Inbox(fake, "inbox", clock=lambda: NOW, store=store, moves=True)
    video = fake.add("inbox", "garden.mov")
    inbox.mark_used(video, "j1")
    inbox.mark_used(video, "j2")
    assert store.read_json(drive.USED_PATH) == {"jobs": {video: ["j1", "j2"]}}
    [item] = inbox.items()
    assert item.used and item.jobs == ["j1", "j2"]


def test_fetch_refuses_before_downloading(fake, tmp_path: Path) -> None:
    few = _photos(fake, "Few", 12)
    big = fake.add("inbox", "big.mov", size=3 * 1024**3)
    arriving = _photos(fake, "New", 25, ago=10)
    inbox = _inbox(fake)
    with pytest.raises(UploadError, match="At least 20 photos"):
        inbox.fetch(few, tmp_path)
    with pytest.raises(UploadError, match="the limit is 2048 MB"):
        inbox.fetch(big, tmp_path)
    with pytest.raises(UploadError, match="still arriving"):
        inbox.fetch(arriving, tmp_path)
    with pytest.raises(UploadError, match="no longer in the Drive inbox"):
        inbox.fetch("gone", tmp_path)
    assert fake.downloads == []


def test_folder_id_from_link() -> None:
    link = "https://drive.google.com/drive/folders/1FW-auil76vuopY04CIxXMnm?usp=sharing"
    assert folder_id(link) == "1FW-auil76vuopY04CIxXMnm"
    assert folder_id(" abc ") == "abc"


def test_inbox_from_env(tmp_path: Path) -> None:
    from splat_studio.space.jobs import LocalStore

    store = LocalStore(tmp_path)
    assert drive.inbox_from_env({}) is None
    assert drive.inbox_from_env({}, store) is None
    store.write_json(drive.CONFIG_PATH, {"folder": "https://drive.google.com/drive/folders/abc"})
    inbox = drive.inbox_from_env({}, store)
    assert isinstance(inbox.api, drive.PublicDrive) and inbox.folder_id == "abc"
    assert inbox.store is store
    assert drive.inbox_from_env({"DRIVE_INBOX_FOLDER_ID": "x"}).folder_id == "x"


VIEW = """<html><body><div class="flip-entries">
<div class="flip-entry" id="entry-1AbC_folder" tabindex="0" role="link">
<div class="flip-entry-info">
<a href="https://drive.google.com/drive/folders/1AbC_folder" target="_blank">
<div class="flip-entry-thumb"></div><div class="flip-entry-title">Bridge &amp; river</div></a>
</div><div class="flip-entry-last-modified"><div>Nov 28</div></div></div>
<div class="flip-entry" id="entry-9xY-video" tabindex="0" role="link"><div class="flip-entry-info">
<a href="https://drive.google.com/file/d/9xY-video/view?usp=drive_web" target="_blank">
<div class="flip-entry-title">garden.MOV</div></a></div></div>
</div></body></html>"""


def test_parse_public_folder_view() -> None:
    assert drive.parse_folder_view(VIEW) == [
        {"id": "1AbC_folder", "name": "Bridge & river", "mimeType": FOLDER},
        {"id": "9xY-video", "name": "garden.MOV", "mimeType": ""},
    ]
    assert drive.parse_folder_view("<html>nothing</html>") == []


class PublicFake(FakeDrive):
    """Like PublicDrive: no sizes, no dates, no moving."""

    def children(self, folder_id: str) -> list[dict]:
        return [
            {"id": f["id"], "name": f["name"], "mimeType": f["mimeType"]}
            for f in self.files.values()
            if f["parent"] == folder_id
        ]

    def move(self, *a):
        raise NotImplementedError


def test_public_mode_settles_by_count_and_records_used(tmp_path: Path) -> None:
    from splat_studio.space.jobs import LocalStore

    fake, now = PublicFake(), [NOW]
    store = LocalStore(tmp_path)
    inbox = Inbox(fake, "inbox", clock=lambda: now[0], store=store)
    video = fake.add("inbox", "garden.mov")
    folder = _photos(fake, "Bridge", 20)
    items = {i.name: i for i in inbox.items()}
    assert items["garden.mov"].usable and items["garden.mov"].label() == "garden.mov (video)"
    assert items["Bridge"].arriving  # first seen: wait until the count holds still
    now[0] += 100
    fake.add(folder, "IMG_late.jpg")
    assert {i.name: i for i in inbox.items()}["Bridge"].arriving  # count changed
    now[0] += drive.SETTLE_S + 1
    bridge = {i.name: i for i in inbox.items()}["Bridge"]
    assert bridge.usable and bridge.count == 21
    item, paths = inbox.fetch(video, tmp_path / "dl")
    assert item.kind == "video" and paths[0].is_file()
    inbox.mark_used(video)
    assert store.read_json(drive.USED_PATH) == {"ids": [video]}
    assert [(i.name, i.used) for i in inbox.items()] == [("Bridge", False), ("garden.mov", True)]


def test_used_items_keep_their_jobs_and_can_be_redone(tmp_path: Path) -> None:
    from splat_studio.space.jobs import LocalStore

    fake, store = PublicFake(), LocalStore(tmp_path)
    inbox = Inbox(fake, "inbox", clock=lambda: NOW, store=store)
    video = fake.add("inbox", "garden.mov")
    store.write_json(drive.USED_PATH, {"ids": [video], "jobs": {video: "j1"}})  # older format
    [item] = inbox.items()
    assert item.used and item.usable and item.jobs == ["j1"]
    inbox.fetch(video, tmp_path / "dl")
    inbox.mark_used(video, "j2")
    assert store.read_json(drive.USED_PATH) == {"ids": [video], "jobs": {video: ["j1", "j2"]}}
    assert inbox.items()[0].jobs == ["j1", "j2"]
