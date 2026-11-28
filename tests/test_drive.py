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
    assert [i.name for i in inbox.items()] == []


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


def test_no_secrets_no_inbox() -> None:
    assert drive.inbox_from_env({}) is None
    assert drive.inbox_from_env({"DRIVE_INBOX_FOLDER_ID": "x"}) is None
