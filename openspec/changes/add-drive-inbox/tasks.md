# Tasks: add-drive-inbox

## 1. Drive access
- [ ] 1.1 Set up: Google Cloud project, Drive API, service account and key; share the inbox folder with it as Editor; add the two Space secrets (done by the user, steps in README)
- [ ] 1.2 `space/drive.py`: `InboxItem`, `list_inbox`, `download_item`, `move_to_used`, behind a small client interface so tests use a fake Drive; tests for listing (video, subfolder, arriving, not usable, `used` skipped)

## 2. Space
- [ ] 2.1 `space/app.py`: "From Drive" section in New scene (item list, Check Drive, 60 s timer), hidden without secrets
- [ ] 2.2 Create from Drive: re-list, size check, download, `validate_upload`, `JOBS.create`, move to `used`, clean up; messages for each failure; tests with the fake Drive
- [ ] 2.3 Dependencies in `space/requirements.txt` and `pyproject.toml`

## 3. Check
- [ ] 3.1 ruff check, ruff format --check, pytest
- [ ] 3.2 On a phone: a video and a photo subfolder through the Drive app, app closed during upload; check whether iPhone photos arrive as HEIC (design, open questions)
- [ ] 3.3 README: Drive setup and phone use
