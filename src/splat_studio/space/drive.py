"""Drive inbox: start scenes from a shared Google Drive folder (add-drive-inbox).

The phone's Drive app uploads in the background, so large videos arrive reliably. A video
directly in the inbox is one item; a subfolder is one item (its photos, or a single video).
The Space lists the items, downloads the one the user picks, and moves it to the inbox's
`used` subfolder once its job has started.

`GoogleDrive` talks to the Drive REST API v3 with a service account; tests use a fake
`DriveApi`. Secrets: GOOGLE_SERVICE_ACCOUNT_JSON (key file content), DRIVE_INBOX_FOLDER_ID.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from splat_studio.reconstruction.pipeline import PHOTO_EXT, VIDEO_EXT

from .validation import UploadError, photo_count_error, video_size_error

FOLDER = "application/vnd.google-apps.folder"
USED = "used"
SETTLE_S = 120.0  # a photo subfolder with a file newer than this is still arriving
API = "https://www.googleapis.com/drive/v3"
SCOPES = ["https://www.googleapis.com/auth/drive"]
CHUNK = 8 * 1024 * 1024


class DriveApi(Protocol):
    def children(self, folder_id: str) -> list[dict]:
        """Files and folders directly in `folder_id`: id, name, mimeType, size, createdTime."""
        ...

    def download(self, file_id: str, dest: Path) -> None: ...

    def move(self, file_id: str, old_parent: str, new_parent: str) -> None: ...

    def create_folder(self, name: str, parent: str) -> str: ...


@dataclass
class InboxItem:
    id: str
    name: str
    kind: str  # "video", "photos" or "unusable"
    size: int = 0
    count: int = 0
    last_added: float = 0.0  # unix time of the newest file
    arriving: bool = False
    reason: str = ""  # why it cannot be used, or what was skipped
    folder: bool = False

    @property
    def usable(self) -> bool:
        return self.kind != "unusable" and not self.arriving

    def label(self) -> str:
        size = _size(self.size)
        if self.kind == "video":
            return f"{self.name} (video, {size})"
        if self.kind == "photos":
            return f"{self.name} ({self.count} photos, {size})"
        return self.name


def _size(n: int) -> str:
    return f"{n / 1024**3:.1f} GB" if n >= 1024**3 else f"{n / 1024**2:.0f} MB"


def _created(f: dict) -> float:
    value = f.get("createdTime")
    if not value:
        return 0.0
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _ext(name: str) -> str:
    return Path(name).suffix.lower()


def _skipped(files: list[dict]) -> str:
    if not files:
        return ""
    names = ", ".join(f["name"] for f in files[:3]) + (
        f" and {len(files) - 3} more" if len(files) > 3 else ""
    )
    heic = any(_ext(f["name"]) in {".heic", ".heif"} for f in files)
    tip = " HEIC photos are not supported yet: set the camera to Most Compatible (JPG)."
    tip = tip if heic else ""
    return f"Skipped {len(files)} file(s) that are not MP4/MOV/JPG/PNG: {names}.{tip}"


class Inbox:
    """The items in one Drive folder, as the New scene tab lists them."""

    def __init__(
        self, api: DriveApi, folder_id: str, clock: Callable[[], float] = time.time
    ) -> None:
        self.api, self.folder_id, self.clock = api, folder_id, clock

    def _folder_item(self, folder: dict) -> InboxItem:
        files = [f for f in self.api.children(folder["id"]) if f.get("mimeType") != FOLDER]
        videos = [f for f in files if _ext(f["name"]) in VIDEO_EXT]
        photos = [f for f in files if _ext(f["name"]) in PHOTO_EXT]
        other = [f for f in files if f not in videos and f not in photos]
        newest = max((_created(f) for f in files), default=_created(folder))
        item = InboxItem(
            folder["id"], folder["name"], "photos", last_added=newest, folder=True,
            arriving=self.clock() - newest < SETTLE_S, reason=_skipped(other),
        )  # fmt: skip
        if videos and photos:
            item.kind, item.reason = "unusable", "Has both videos and photos; use one or the other."
        elif len(videos) > 1:
            item.kind, item.reason = "unusable", f"Has {len(videos)} videos; use one per scene."
        elif videos:
            item.kind, item.count, item.size = "video", 1, int(videos[0].get("size", 0))
        elif photos:
            item.count = len(photos)
            item.size = sum(int(f.get("size", 0)) for f in photos)
        else:
            item.kind = "unusable"
            item.reason = _skipped(other) or "Empty folder."
        return item

    def items(self) -> list[InboxItem]:
        """Every item in the inbox (newest first), including unusable and arriving ones."""
        out = []
        for f in self.api.children(self.folder_id):
            if f.get("mimeType") == FOLDER:
                if f["name"] != USED:
                    out.append(self._folder_item(f))
            elif _ext(f["name"]) in VIDEO_EXT:
                out.append(
                    InboxItem(f["id"], f["name"], "video", int(f.get("size", 0)), 1, _created(f))
                )
            else:
                reason = _skipped([f])
                if _ext(f["name"]) in PHOTO_EXT:
                    reason = "Put photos into a subfolder (one subfolder per scene)."
                out.append(InboxItem(f["id"], f["name"], "unusable", last_added=_created(f),
                                     reason=reason))  # fmt: skip
        return sorted(out, key=lambda i: i.last_added, reverse=True)

    def fetch(self, item_id: str, dest: Path) -> tuple[InboxItem, list[Path]]:
        """Download one item into `dest`; refuses at once what breaks the input limits."""
        item = next((i for i in self.items() if i.id == item_id), None)
        if item is None:
            raise UploadError("This item is no longer in the Drive inbox. Click Check Drive.")
        if item.kind == "unusable":
            raise UploadError(f"{item.name} cannot be used. {item.reason}")
        if item.arriving:
            raise UploadError(f"{item.name} is still arriving. Try again in a minute or two.")
        if item.kind == "video" and (error := video_size_error(item.size)):
            raise UploadError(error)
        if item.kind == "photos" and (error := photo_count_error(item.count)):
            raise UploadError(error)

        if item.folder:
            ext = VIDEO_EXT if item.kind == "video" else PHOTO_EXT
            files = [f for f in self.api.children(item.id) if _ext(f["name"]) in ext]
        else:
            files = [{"id": item.id, "name": item.name}]
        dest.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, f in enumerate(sorted(files, key=lambda f: f["name"])):
            path = dest / f["name"]
            if path.exists():  # Drive allows equal names in one folder
                path = dest / f"{path.stem}_{i}{path.suffix}"
            self.api.download(f["id"], path)
            paths.append(path)
        return item, paths

    def mark_used(self, item_id: str) -> None:
        """Move an item into the inbox's `used` subfolder (created when missing)."""
        used = next(
            (f["id"] for f in self.api.children(self.folder_id)
             if f.get("mimeType") == FOLDER and f["name"] == USED),
            None,
        ) or self.api.create_folder(USED, self.folder_id)  # fmt: skip
        self.api.move(item_id, self.folder_id, used)


class GoogleDrive:
    """`DriveApi` over the Drive REST API v3, signed in as a service account."""

    def __init__(self, service_account_info: dict) -> None:
        from google.auth.transport.requests import AuthorizedSession
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_info(
            service_account_info, scopes=SCOPES
        )
        self.email = service_account_info.get("client_email", "")
        self.session = AuthorizedSession(creds)

    def _check(self, r):
        if r.status_code >= 400:
            raise RuntimeError(f"Drive API {r.status_code}: {r.text[:300]}")
        return r

    def children(self, folder_id: str) -> list[dict]:
        out, token = [], None
        while True:
            params = {
                "q": f"'{folder_id}' in parents and trashed = false",
                "fields": "nextPageToken, files(id, name, mimeType, size, createdTime)",
                "pageSize": 1000,
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if token:
                params["pageToken"] = token
            data = self._check(self.session.get(f"{API}/files", params=params, timeout=60)).json()
            out += data.get("files", [])
            token = data.get("nextPageToken")
            if not token:
                return out

    def download(self, file_id: str, dest: Path) -> None:
        url = f"{API}/files/{file_id}"
        params = {"alt": "media", "supportsAllDrives": "true"}
        with self.session.get(url, params=params, stream=True, timeout=300) as r:
            self._check(r)
            with open(dest, "wb") as out:
                for chunk in r.iter_content(CHUNK):
                    out.write(chunk)

    def move(self, file_id: str, old_parent: str, new_parent: str) -> None:
        params = {
            "addParents": new_parent,
            "removeParents": old_parent,
            "supportsAllDrives": "true",
        }
        self._check(
            self.session.patch(f"{API}/files/{file_id}", params=params, json={}, timeout=60)
        )

    def create_folder(self, name: str, parent: str) -> str:
        body = {"name": name, "mimeType": FOLDER, "parents": [parent]}
        r = self.session.post(
            f"{API}/files", params={"supportsAllDrives": "true"}, json=body, timeout=60
        )
        return self._check(r).json()["id"]


def inbox_from_env(env: dict) -> Inbox | None:
    """The configured inbox, or None when either Drive secret is missing."""
    key, folder = env.get("GOOGLE_SERVICE_ACCOUNT_JSON"), env.get("DRIVE_INBOX_FOLDER_ID")
    if not key or not folder:
        return None
    return Inbox(GoogleDrive(json.loads(key)), folder_id(folder))


def folder_id(value: str) -> str:
    """The folder id from an id or a Drive folder link (…/folders/<id>?usp=…)."""
    value = value.strip()
    if "/folders/" in value:
        value = value.split("/folders/", 1)[1]
    return value.split("?", 1)[0].split("/", 1)[0]
