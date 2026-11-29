"""Drive inbox: start scenes from a shared Google Drive folder (add-drive-inbox).

The phone's Drive app uploads in the background, so large videos arrive reliably. A video
directly in the inbox is one item; a subfolder is one item (its photos, or a single video).
The Space lists the items, downloads the one the user picks, and moves it to the inbox's
`used` subfolder once its job has started.

Two ways to reach the folder (tests use a fake `DriveApi`):
- `GoogleDrive`: the Drive REST API v3 with a service account. Secrets:
  GOOGLE_SERVICE_ACCOUNT_JSON (key file content) and DRIVE_INBOX_FOLDER_ID.
- `PublicDrive`: no keys, for a folder shared as "anyone with the link". It reads Drive's
  public folder view and download links (not an official API, so it can break), cannot
  move files, and so records used items in the dataset (`drive_inbox/used.json`). The
  folder comes from DRIVE_INBOX_FOLDER_ID or `drive_inbox/config.json` in the dataset.
"""

from __future__ import annotations

import html
import json
import re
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
CONFIG_PATH = "drive_inbox/config.json"  # {"folder": "<id or link>"}
USED_PATH = "drive_inbox/used.json"  # {"ids": [...], "jobs": {id: job_id}}, PublicDrive only
JOB_PATH = "jobs/{}/job.json"  # where jobs.JobManager keeps a scene job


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
        size = f", {_size(self.size)}" if self.size else ""  # PublicDrive has no sizes
        if self.kind == "video":
            return f"{self.name} (video{size})"
        if self.kind == "photos":
            return f"{self.name} ({self.count} photos{size})"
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
        self,
        api: DriveApi,
        folder_id: str,
        clock: Callable[[], float] = time.time,
        store=None,
    ) -> None:
        """With `store` (a jobs.Store), used items are recorded there instead of moved."""
        self.api, self.folder_id, self.clock, self.store = api, folder_id, clock, store
        # Without creation times (PublicDrive): when each subfolder's file count last changed.
        self._seen: dict[str, tuple[int, float]] = {}

    def _used(self) -> dict:
        return (self.store.read_json(USED_PATH) or {}) if self.store is not None else {}

    def _used_ids(self) -> set[str]:
        """Used items, without those whose scene job failed (they can be picked again)."""
        used = self._used()
        jobs = used.get("jobs", {})
        return {i for i in used.get("ids", []) if not self._failed(jobs.get(i))}

    def _failed(self, job_id: str | None) -> bool:
        if not job_id:
            return False
        job = self.store.read_json(JOB_PATH.format(job_id)) or {}
        return job.get("status") == "failed"

    def _arriving(self, folder_id: str, files: list[dict], newest: float) -> bool:
        now = self.clock()
        if any(f.get("createdTime") for f in files):
            return now - newest < SETTLE_S
        count, since = self._seen.get(folder_id, (-1, now))
        if count != len(files):
            since = now
            self._seen[folder_id] = (len(files), since)
        return now - since < SETTLE_S

    def _folder_item(self, folder: dict) -> InboxItem:
        files = [f for f in self.api.children(folder["id"]) if f.get("mimeType") != FOLDER]
        videos = [f for f in files if _ext(f["name"]) in VIDEO_EXT]
        photos = [f for f in files if _ext(f["name"]) in PHOTO_EXT]
        other = [f for f in files if f not in videos and f not in photos]
        newest = max((_created(f) for f in files), default=_created(folder))
        item = InboxItem(
            folder["id"], folder["name"], "photos", last_added=newest, folder=True,
            arriving=self._arriving(folder["id"], files, newest), reason=_skipped(other),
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
        out, used = [], self._used_ids()
        for f in self.api.children(self.folder_id):
            if f["id"] in used:
                continue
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

    def mark_used(self, item_id: str, job_id: str | None = None) -> None:
        """Move an item into the inbox's `used` subfolder (created when missing), or with a
        store, record it there with the `job_id` that used it: if that job fails, the item
        shows up in the inbox again."""
        if self.store is not None:
            used = self._used()
            ids = sorted(set(used.get("ids", [])) | {item_id})
            jobs = used.get("jobs", {})
            if job_id:
                jobs[item_id] = job_id
            self.store.write_json(USED_PATH, {"ids": ids, "jobs": jobs} if jobs else {"ids": ids})
            return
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


_ENTRY = re.compile(
    r'<div class="flip-entry" id="entry-([\w-]+)".*?<a href="([^"]+)".*?'
    r'<div class="flip-entry-title">(.*?)</div>',
    re.S,
)


def parse_folder_view(page: str) -> list[dict]:
    """Entries of Drive's public folder view (`embeddedfolderview`): id, name, mimeType."""
    out = []
    for fid, href, title in _ENTRY.findall(page):
        mime = FOLDER if "/folders/" in href else ""
        out.append({"id": fid, "name": html.unescape(title).strip(), "mimeType": mime})
    return out


class PublicDrive:
    """`DriveApi` for a folder shared as "anyone with the link", without keys.

    Uses Drive's public folder view and download links. They are not an official API:
    Google may change them, the view may list only the first entries of a big folder, and
    it gives no sizes or dates. It cannot move files (`Inbox` records used items instead).
    """

    VIEW = "https://drive.google.com/embeddedfolderview"
    DOWNLOAD = "https://drive.usercontent.google.com/download"

    def __init__(self, session=None) -> None:
        self._session = session

    @property
    def session(self):
        if self._session is None:  # requests is imported on first use only
            import requests

            self._session = requests.Session()
            self._session.headers["User-Agent"] = "Mozilla/5.0 (splat-studio)"
        return self._session

    def children(self, folder_id: str) -> list[dict]:
        r = self.session.get(self.VIEW, params={"id": folder_id}, timeout=60)
        if r.status_code >= 400:
            raise RuntimeError(f"Drive folder view {r.status_code}; is the folder shared?")
        return parse_folder_view(r.text)

    def download(self, file_id: str, dest: Path) -> None:
        params = {"id": file_id, "export": "download", "confirm": "t"}
        with self.session.get(self.DOWNLOAD, params=params, stream=True, timeout=300) as r:
            if r.status_code >= 400 or "text/html" in r.headers.get("Content-Type", ""):
                raise RuntimeError(
                    f"Drive refused the download of {dest.name} ({r.status_code}): the file "
                    "may not be shared, or its daily download limit is reached."
                )
            with open(dest, "wb") as out:
                for chunk in r.iter_content(CHUNK):
                    out.write(chunk)

    def move(self, file_id: str, old_parent: str, new_parent: str) -> None:
        raise NotImplementedError("PublicDrive cannot move files")

    def create_folder(self, name: str, parent: str) -> str:
        raise NotImplementedError("PublicDrive cannot create folders")


def inbox_from_env(env: dict, store=None) -> Inbox | None:
    """The configured inbox, or None when no folder is set.

    With GOOGLE_SERVICE_ACCOUNT_JSON: the Drive API. Otherwise, with a folder from
    DRIVE_INBOX_FOLDER_ID or the dataset's `drive_inbox/config.json`: `PublicDrive`, which
    records used items in `store`.
    """
    folder = env.get("DRIVE_INBOX_FOLDER_ID")
    if not folder and store is not None:
        folder = (store.read_json(CONFIG_PATH) or {}).get("folder")
    if not folder:
        return None
    key = env.get("GOOGLE_SERVICE_ACCOUNT_JSON")
    if key:
        return Inbox(GoogleDrive(json.loads(key)), folder_id(folder))
    return Inbox(PublicDrive(), folder_id(folder), store=store)


def folder_id(value: str) -> str:
    """The folder id from an id or a Drive folder link (…/folders/<id>?usp=…)."""
    value = value.strip()
    if "/folders/" in value:
        value = value.split("/folders/", 1)[1]
    return value.split("?", 1)[0].split("/", 1)[0]
