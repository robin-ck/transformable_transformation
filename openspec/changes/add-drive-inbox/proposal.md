# Proposal: add-drive-inbox

## Why
Uploading a large video (up to 2 GB) from a phone browser often fails: the whole file goes to the Space in one request, and when the phone puts the tab in the background or reloads it, the upload starts again from zero. A web page cannot upload in the background, especially on iOS. The Google Drive app can: it keeps uploading when the app is closed and resumes by itself. So the Space should take its inputs from a shared Drive folder as well as from the upload field.

## What changes
- **Drive inbox:** one Google Drive folder, owned by the user and shared with a Google service account. A video goes in on its own; the photos of one scene go into their own subfolder.
- **Ready from Drive:** the New scene tab lists what is in the inbox (name, kind, size or photo count, time of the last file added), refreshed every 60 s and with a "Check Drive" button. The user picks one item, chooses the settings and clicks Create scene, as with an upload. Nothing starts by itself.
- **Same rules as an upload:** the Space downloads the item, checks it with `validate_upload` and creates the job through `JobManager.create`, so inputs, limits, jobs and scenes are the same as for the upload field.
- **Used items move away:** after its job has started, the item moves to a `used` subfolder of the inbox, so it is not listed again and stays in the user's Drive.
- **Photos still arriving:** a photo subfolder that got a new file in the last 2 minutes is listed as "still arriving" and cannot be picked yet.
- The upload field stays as it is. Without the Drive secrets the inbox section is hidden.

## Impact
- Specs: `scene-reconstruction`. ADDED: "Inputs from a Drive inbox".
- Files: new `src/splat_studio/space/drive.py` (list, download, move), `space/app.py` (inbox list, Check Drive, Create from Drive), `space/requirements.txt` and `pyproject.toml` (`google-api-python-client`, `google-auth`), README (setup and phone use), tests.
- Secrets (Space only): `GOOGLE_SERVICE_ACCOUNT_JSON`, `DRIVE_INBOX_FOLDER_ID`. Modal is unchanged: it still reads inputs from the HF dataset.
