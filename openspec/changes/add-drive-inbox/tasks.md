# Tasks: add-drive-inbox

## 1. Drive access
- [ ] 1.1 Set up: Google Cloud project, Drive API, service account and key; share the inbox folder with it as Editor; add the two Space secrets (done by the user, steps in README)
- [x] 1.2 `space/drive.py`: `InboxItem`, `list_inbox`, `download_item`, `move_to_used`, behind a small client interface so tests use a fake Drive; tests for listing (video, subfolder, arriving, not usable, `used` skipped)
  - REST API v3 through `google-auth`'s `AuthorizedSession` (no google-api-python-client). A subfolder with one video is a video item. `folder_id` accepts the folder link. `tests/test_drive.py`: 8 tests with a fake Drive.

## 2. Space
- [x] 2.1 `space/app.py`: "From Drive" section in New scene (item list, Check Drive, 60 s timer), hidden without secrets
- [x] 2.2 Create from Drive: re-list, size check, download, `validate_upload`, `JOBS.create`, move to `used`, clean up; messages for each failure; tests with the fake Drive
  - Limit messages shared with `validate_upload` (`video_size_error`, `photo_count_error`). Checked in the local Space on an iPhone-sized page with a fake Drive: list, still arriving, not usable, estimate for a photo set, fetch and validate (the job start then fails locally, as there is no Modal).
- [x] 2.3 Dependencies in `space/requirements.txt` and `pyproject.toml`

## 3. Check
- [x] 3.1 ruff check, ruff format --check, pytest
  - ruff clean; 279 passed, 2 skipped.
- [ ] 3.2 On a phone: a video and a photo subfolder through the Drive app, app closed during upload; check whether iPhone photos arrive as HEIC (design, open questions); for now HEIC files are listed as not usable with a tip to switch the camera to Most Compatible
- [x] 3.3 README: Drive setup and phone use

## 4. Without keys
- [x] 4.1 `PublicDrive` (public folder view and download links), used items in `drive_inbox/used.json`, folder from `drive_inbox/config.json`; tests with a parsed sample page and a fake without sizes or dates
- [x] 4.2 `drive_inbox/config.json` written to the dataset with the inbox folder
- [ ] 4.3 On the deployed Space: the list shows the folder's items; one video goes through

## 5. One flow, redo used items
- [x] 5.1 New scene tab in three steps: 1. Input (Upload | Google Drive tabs), 2. Speed and quality (shared), 3. one Create scene button for the selected input
- [x] 5.2 The Drive list is a table (Item, Input, Status); click a row to pick it. Used items stay listed with the status of the scene job made from them and can be picked again
- [x] 5.3 `drive.py`: `InboxItem.used` and `.jobs`; `items()` lists used items (from the `used` subfolder or `used.json`) after new ones; `used.json` keeps all jobs per item (older single-job entries still read); the service-account inbox also records jobs in the store; tests in `tests/test_drive.py`
- [x] 5.4 ruff + pytest (283 passed, 2 skipped); local Space with a fake Drive: picking a used item enables Create scene, an unusable item cannot be picked
