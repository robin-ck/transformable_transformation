"""Image lab prompt texts (add-image-lab): what a lab run adds to the user's prompt.

Per lab editor (`models.lab_editors()`), stored under flat keys "<editor>.<field>":
  added       added after the user's prompt ("Keep everything else unchanged.")
  references  editors that take several images: put before the prompt when reference
              images are given; `{n}` is the number of images (main image included)
  negative    editors that use a negative prompt at the lab's settings (`NEGATIVE`)

A browser's changed texts are kept in `lab/<owner>/settings.json` (only the ones that
differ from the defaults); every run stores the full set it used, so the worker sends
exactly what the user saw. Pure logic, no GPU, no Gradio.
"""

from __future__ import annotations

from splat_studio import models

MAX_TEXT = 400  # characters per text
MAX_PROMPT = 1000  # characters of the user's own prompt
ADDED_DEFAULT = "Keep everything else unchanged."
REFERENCES_DEFAULT = (
    "The first image is the one to edit. Images 2 to {n} are references to use in it."
)
# Editors that use a negative prompt at the lab's settings. None do yet: the distilled
# editors run without guidance; the add-image-lab trial (task 3.5) fills this in.
NEGATIVE: frozenset[str] = frozenset()

FIELD_LABELS = {
    "added": ("Added after your prompt", "Sent after your text, every run."),
    "references": (
        "Reference wording",
        "Sent before your text when reference images are given. {n} is the number of "
        "images, the main photo included.",
    ),
    "negative": ("Negative prompt", "What the image should not look like."),
}


class LabPromptError(ValueError):
    """A lab prompt text cannot be used; the message says why."""


def fields(editor: str) -> list[str]:
    """The text fields an editor has, in display order."""
    spec = models.editor_spec(editor)
    out = ["added"]
    if spec.max_images > 1:
        out.append("references")
    if spec.key in NEGATIVE:
        out.append("negative")
    return out


def _defaults() -> dict[str, str]:
    out = {}
    for key in models.lab_editors():
        for field in fields(key):
            out[f"{key}.{field}"] = {"added": ADDED_DEFAULT, "references": REFERENCES_DEFAULT,
                                     "negative": ""}[field]  # fmt: skip
    return out


def defaults() -> dict[str, str]:
    """Every lab text with its default (a fresh dict)."""
    return _defaults()


def label(key: str) -> tuple[str, str]:
    """(label, when it is used) for a flat key, with the editor's short name."""
    editor, field = key.split(".", 1)
    name, when = FIELD_LABELS[field]
    return f"{models.editor_spec(editor).tag}: {name}", when


def resolve(custom: dict | None = None) -> dict[str, str]:
    """The full set: the defaults with the known texts of `custom` in their place."""
    out = _defaults()
    for key, text in (custom or {}).items():
        if key in out and text is not None:
            out[key] = " ".join(str(text).split())
    return out


def clean(texts: dict) -> dict[str, str]:
    """The texts that differ from the defaults (what settings.json stores), checked.

    An empty text means "add nothing". Raises LabPromptError for an unknown key, a text
    that is too long, or a `{...}` placeholder other than `{n}`."""
    base = _defaults()
    out = {}
    for key, text in texts.items():
        if key not in base:
            raise LabPromptError(f"Unknown lab text {key!r}; refresh the page.")
        text = " ".join((text or "").split())
        name = label(key)[0]
        if len(text) > MAX_TEXT:
            raise LabPromptError(
                f"'{name}' is {len(text)} characters long; the limit is {MAX_TEXT}."
            )
        try:
            text.format(n=2)
        except (KeyError, IndexError, ValueError) as e:
            raise LabPromptError(
                f"'{name}' may only use {{n}} in braces ({e!s} is not known)."
            ) from e
        if text != base[key]:
            out[key] = text
    return out


def own_prompt(own: str | None) -> str:
    """The user's text, whitespace normalised; LabPromptError when empty or too long."""
    own = " ".join((own or "").split())
    if not own:
        raise LabPromptError("Type what should change.")
    if len(own) > MAX_PROMPT:
        raise LabPromptError(f"Your text is {len(own)} characters long; the limit is {MAX_PROMPT}.")
    return own


def sent_prompt(editor: str, own: str | None, n_images: int, texts: dict | None = None) -> str:
    """Exactly what `editor` gets: the reference wording (with references), the user's
    text, then the added text. Raises LabPromptError for an empty or too long text."""
    own = own_prompt(own)
    full = resolve(texts)
    parts = []
    refs = full.get(f"{editor}.references", "")
    if n_images > 1 and refs:
        parts.append(refs.replace("{n}", str(n_images)))
    added = full.get(f"{editor}.added", "")
    if added and own[-1] not in ".!?":
        own += "."
    parts += [own, added]
    return " ".join(p for p in parts if p)


def negative(editor: str, texts: dict | None = None) -> str | None:
    """The negative prompt `editor` gets, or None when it uses none (or it is empty)."""
    return resolve(texts).get(f"{editor}.negative") or None
