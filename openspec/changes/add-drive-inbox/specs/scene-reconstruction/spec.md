# Delta: scene-reconstruction

## ADDED Requirements

### Requirement: Inputs from a Drive inbox
The system SHALL let the user start a scene from a video or photo set placed in a shared Google Drive folder (the inbox), so a phone can upload in the background with the Drive app. A video directly in the inbox and a subfolder of photos SHALL each be one item. The New scene tab SHALL list the inbox items and SHALL start a job only when the user picks an item and clicks Create scene. Items from the inbox SHALL meet the same input rules and settings as uploads. After its job has started, an item SHALL be moved to the inbox's `used` subfolder. Without the Drive secrets, the inbox SHALL be hidden and uploads SHALL work as before.

#### Scenario: Video from the phone
- **WHEN** the user saves a 1.5 GB video into the inbox with the Drive app, then picks it in the New scene tab and clicks Create scene
- **THEN** the Space fetches it, starts a reconstruction job with the chosen settings, and the video moves to `used`

#### Scenario: Photos still arriving
- **WHEN** a photo subfolder got a new file less than 2 minutes ago
- **THEN** it is listed as still arriving with its current photo count and cannot be picked yet

#### Scenario: Item breaks the rules
- **WHEN** the user picks a subfolder with 12 photos
- **THEN** no job starts, the message gives the same reason as for an upload of 12 photos, and the subfolder stays in the inbox

#### Scenario: Unusable file
- **WHEN** the inbox holds a `.heic` file or a document directly in the inbox
- **THEN** it is listed as not usable with the reason, and cannot be picked

#### Scenario: Nothing starts by itself
- **WHEN** a new video arrives in the inbox
- **THEN** it appears in the list within a minute, and no job starts until the user clicks Create scene

#### Scenario: No Drive configured
- **WHEN** the Space has no `DRIVE_INBOX_FOLDER_ID` secret
- **THEN** the inbox section is hidden and the upload field works as before

#### Scenario: One flow for both inputs
- **WHEN** the user opens the New scene tab
- **THEN** the input (Upload or Google Drive) comes first, then the shared speed and quality settings, then one Create scene button that uses the selected input

#### Scenario: Redo a used item
- **WHEN** the Drive table lists an item already made into a scene, with the status of its last job
- **THEN** the user can pick it again and Create scene starts a new scene from it with the chosen settings; the item keeps both jobs
