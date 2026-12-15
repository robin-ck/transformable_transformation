# Delta: image-lab

## ADDED Requirements

### Requirement: Image lab tab
The Space SHALL have a top-level tab "Image lab" that edits an uploaded photo from a text prompt, without a scene. The user SHALL upload one main photo and MAY upload up to 4 reference images, type what should change, choose a seed and a speed (Fast or Quality), tick one or more editors, and start a run. The system SHALL start one job per ticked editor with the same images, prompt and seed, run them in parallel, and show each result with its editor's name when it finishes.

#### Scenario: One photo, three editors
- **WHEN** the user uploads a photo of a living room, types "paint the walls dark green", ticks Kontext, Qwen-Image-Edit-2511 and FLUX.2 klein, and clicks Run
- **THEN** three jobs start with the same seed, and each result appears with its editor's name as it finishes

#### Scenario: No photo or no editor
- **WHEN** the user clicks Run without a main photo, without text, or without a ticked editor
- **THEN** no job starts and the message says what is missing

#### Scenario: Too many references
- **WHEN** the user adds a fifth reference image
- **THEN** the run is not started and the message says at most 4 reference images are allowed

### Requirement: Lab editors
The lab SHALL offer only instruction editors: FLUX.1 Kontext dev, Qwen-Image-Edit-2511, FLUX.2 klein 4B, Step1X-Edit v1.2, and each of Qwen-Image-2.1-Turbo, FLUX 3 Image Klein, Mage-Flow-Edit-Turbo, LLaDA-Image-Turbo, Fibo 2.0 Edit Turbo and GPT Image 2.6 Sunburst that is registered. SDXL editors SHALL NOT be offered. Each editor SHALL declare how many input images it accepts. While reference images are given, editors that accept only one image SHALL be disabled with a note saying why. Every lab editor SHALL use models whose licences are in the project's allowed list or research-only list (or, for a hosted API editor, the API list), and none SHALL become the default editor.

#### Scenario: References given
- **WHEN** the user adds one reference image of a chair
- **THEN** only editors that accept several images can be ticked, and the others show "takes one image only"

#### Scenario: References removed
- **WHEN** the user removes all reference images
- **THEN** every lab editor can be ticked again

#### Scenario: Run with a reference
- **WHEN** the user uploads a room photo and a chair photo, types "put this chair next to the window", ticks Qwen-Image-2.1-Turbo and clicks Run
- **THEN** the editor gets both images, and the result's details list both inputs

### Requirement: Editable prompt texts
The lab SHALL show, per lab editor, every text added to the user's prompt: a text added after the prompt, the reference wording for editors that accept several images (used only when references are given, with `{n}` as the number of images), and a negative prompt for editors that use one. It SHALL show a read-only preview of the exact text each ticked editor will get. The user SHALL be able to save the texts and reset them to the defaults. Each run SHALL store the full set of texts it used, and the worker SHALL use exactly that set.

#### Scenario: Change the added text
- **WHEN** the user changes Kontext's added text to "Keep the furniture unchanged." and types "make it night"
- **THEN** the preview for Kontext shows "make it night" followed by "Keep the furniture unchanged.", and a run sends exactly the previewed text

#### Scenario: Unknown placeholder
- **WHEN** the user saves a reference wording containing `{count}`
- **THEN** nothing is saved and the message says only `{n}` is allowed

#### Scenario: Reset
- **WHEN** the user clicks Reset
- **THEN** every text returns to its default and the saved texts are removed

#### Scenario: Run keeps its texts
- **WHEN** the user changes a text after a run
- **THEN** that run's details still show the texts it was made with

### Requirement: Private lab runs
Lab runs, their uploaded images and the saved prompt texts SHALL be private to the browser that made them. The system SHALL create a random owner key on first visit, keep it in the browser, never put it in a URL, and SHALL list, show and delete only runs under that key. A request for a run of another key SHALL be refused as not found. The tab SHALL say that clearing the browser's data loses access to its runs, and that the dataset owner can read all lab data and deleted files stay in the dataset's history.

#### Scenario: Two browsers
- **WHEN** browser A makes a run and browser B opens the Image lab
- **THEN** B's gallery does not show A's run, and A's saved prompt texts do not apply in B

#### Scenario: Same browser later
- **WHEN** browser A is closed and opened again
- **THEN** its runs and saved texts are shown again

#### Scenario: Guessed job id
- **WHEN** a handler gets a job id that is not under the caller's key
- **THEN** nothing is shown or deleted and the message says the run was not found

### Requirement: Lab results and deletion
Finished lab runs SHALL be shown in a gallery, newest first and grouped by run, each tile naming its editor. Clicking a result SHALL show its prompt, the text sent to the editor, the prompt texts, the input images, the editor and its pinned models, steps, seed and date. The user SHALL be able to delete a finished result, which removes its image and, once no other result of that run uses them, its uploaded images; and to delete all lab runs of the browser after confirming. A running job SHALL NOT be deletable.

#### Scenario: Delete one result
- **WHEN** the user deletes one of three results of a run
- **THEN** that result leaves the gallery, and the other two and the run's images stay

#### Scenario: Delete the last result
- **WHEN** the user deletes the last remaining result of a run
- **THEN** the run's uploaded main photo and references are removed from the dataset too

#### Scenario: Delete all
- **WHEN** the user clicks "Delete all my lab runs" and confirms
- **THEN** every finished lab run, upload and saved text of this browser is removed, and the gallery is empty

#### Scenario: Still running
- **WHEN** the user tries to delete a result that is still being made
- **THEN** nothing is deleted and the message says to wait until it finishes
