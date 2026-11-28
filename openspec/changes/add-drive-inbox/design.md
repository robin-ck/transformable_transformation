# Design: add-drive-inbox

## Access
- A Google Cloud service account with the Drive API enabled. The user shares the inbox folder with the service account's e-mail address as Editor (Editor is needed to move items to `used`).
- Space secrets: `GOOGLE_SERVICE_ACCOUNT_JSON` (the key file's content) and `DRIVE_INBOX_FOLDER_ID` (from the folder's URL). Scope `https://www.googleapis.com/auth/drive`, limited in practice to what is shared with the account.
- Files stay owned by the user, so the service account's lack of own storage does not matter.

## Without keys (`PublicDrive`, added 2026-11-28)
The user could not reach the Space settings, so the Space also works with a folder shared as "anyone with the link" and no secrets. The folder id is read from `drive_inbox/config.json` in the dataset (or DRIVE_INBOX_FOLDER_ID). Listing uses `https://drive.google.com/embeddedfolderview?id=<id>` and downloads use `https://drive.usercontent.google.com/download?id=<id>&export=download&confirm=t`. Neither is an official API; both were written without a live test (the sandbox could not reach Drive), so the first check is on the deployed Space. The view has no sizes or dates, so a photo subfolder is "arriving" until its count has held for `SETTLE_S`, and size limits are checked after download. Files cannot be moved, so used ids go to `drive_inbox/used.json`. With GOOGLE_SERVICE_ACCOUNT_JSON set, the API path below is used instead.

## Listing (`drive.py`)
- `list_inbox()` returns `InboxItem(id, name, kind, size, count, last_added, arriving)`:
  - a video file directly in the inbox (`.mp4`, `.mov`) is one item;
  - a subfolder (except `used`) is one photo item; its count and size are over its `.jpg/.jpeg/.png` files;
  - other files are listed as "not usable" with the reason, so the user sees why something does not show up.
- `arriving` is true when the newest file of a subfolder was created less than `SETTLE_S = 120` s ago. The Drive app only creates a file once its upload is complete, so a single video needs no settle time.
- The list is fetched on page load, every 60 s by a `gr.Timer` while the New scene tab is shown, and by "Check Drive". Drive API quota (thousands of requests per minute) is far above this.

## Create from Drive
1. Re-list the chosen item (it may have changed or been used from another browser).
2. Check the size before downloading (video > 2 GB or more than 300 photos: refuse at once).
3. Download to a temporary folder on the Space disk with resumable chunked `MediaIoBaseDownload`, then `validate_upload(paths)` as for the upload field.
4. `JOBS.create(upload, settings)`; the job summary says "from Drive".
5. Move the item to `used` (create the folder if missing). If the move fails, the job still runs and the message says the item could not be moved.
6. Delete the temporary folder.

Steps 3 to 4 copy the input twice (Drive to Space, Space to HF dataset). For 2 GB this is a few minutes of server-to-server transfer, which is acceptable for a first version and keeps Modal unchanged. The button shows "Fetching from Drive..." while this runs.

## Phone use (README)
- iOS: Photos, Share, Drive, pick the inbox (or a new subfolder for photos). Android: Share, Save to Drive.
- Videos can be shared as they are; for photos, first make a subfolder in the inbox.

## Open questions
- iPhone photos are HEIC by default. Whether the Drive app converts them to JPG on upload is to be checked on a phone. If not, convert HEIC to JPG on download (`pillow-heif`) rather than widening the input rules.
- Whether to also offer a direct Drive share link (no inbox) later.
