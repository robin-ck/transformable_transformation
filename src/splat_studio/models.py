"""Models for text editing, picked after the licence check in task 4.1.

One place for repo ids, pinned revisions, licences and GPU choice, so the Modal
functions (tasks 4.2-4.4) and the prompt log (task 4.5) use the same names.
`version.json` stores `ModelSpec.label` as its `model` field.

Licences were read from the Hugging Face model cards on 2026-11-13. The project
only allows open licences that permit research use (openspec/project.md).
"""

from __future__ import annotations

from dataclasses import dataclass

# Licences that allow our research use without a non-commercial clause or a
# territory limit. Excluded: FLUX.1 [dev] family (non-commercial), Hunyuan3D
# (licence does not apply in the EU, UK or South Korea), Stability Community
# models (revenue cap). OpenRAIL licences carry use restrictions we follow.
ALLOWED_LICENCES = frozenset(
    {"mit", "apache-2.0", "openrail", "openrail++", "creativeml-openrail-m"}
)
# Licences allowed only for research use, and only for an editor that is not the
# default (the user picks it per scene). Recorded in openspec/project.md.
RESEARCH_ONLY_LICENCES = frozenset(
    {
        "flux-1-dev-non-commercial-license",
        "nvidia-license",
        "qwen-research",
        "flux-kommunity-license",
        "bria-fibo",  # CC BY-NC 4.0
    }
)
# Hosted API models: no weights, run on the provider's servers under its terms. Image lab
# editors only, never the default. Added on the project owner's decision (2026-12-15).
API_LICENCES = frozenset({"openai-services-agreement"})


@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    revision: str  # Hub commit; bump on purpose, never float on main
    licence: str
    gpu: str  # Modal GPU type
    role: str
    # Hosted API model (API_LICENCES): `repo_id` is "<provider>/<API model id>", there
    # are no weights and no Hub commit, so `revision` is empty.
    api: bool = False

    @property
    def label(self) -> str:
        """Short name for the prompt log, e.g. 'microsoft/TRELLIS-image-large@25e0d31'."""
        if self.api:
            return f"{self.repo_id} (API)"
        return f"{self.repo_id}@{self.revision[:7]}"

    @property
    def api_model(self) -> str:
        """The provider's model id, e.g. 'gpt-image-2.6-sunburst'."""
        return self.repo_id.split("/", 1)[1]


# Add object (4.2): text -> image -> Gaussians. TRELLIS recommends this route over
# its text-conditioned models, which it calls less detailed.
TEXT_TO_IMAGE = ModelSpec(
    repo_id="black-forest-labs/FLUX.1-schnell",
    revision="741f7c3ce8b383c54771c7003378a50191e9efe9",
    licence="apache-2.0",
    gpu="L40S",
    role="object reference image from the prompt (4 steps; 24 GB transformer needs 48 GB)",
)
IMAGE_TO_3D = ModelSpec(
    repo_id="microsoft/TRELLIS-image-large",
    revision="25e0d31ffbebe4b5a97464dd851910efc3002d96",
    licence="mit",
    gpu="L40S",
    role="3D Gaussians from the reference image; no mesh conversion needed",
)
TEXT_TO_3D_FALLBACK = ModelSpec(
    repo_id="microsoft/TRELLIS-text-xlarge",
    revision="e0b00432b8e3a8ecee0df806ab1df9f7281f2be4",
    licence="mit",
    gpu="A10G",
    role="one-step text-to-3D if the two-step route fails or is too slow",
)

# Edit scene (4.4): instruction-following editor for the iterative dataset update.
# It runs on hundreds of renders per edit, so speed decides over quality here.
IMAGE_EDIT = ModelSpec(
    repo_id="timbrooks/instruct-pix2pix",
    revision="31519b5cb02a7fd89b906d88731cd4d6a7bbf88d",
    licence="mit",
    gpu="A10G",
    role="per-view edits from the instruction (Instruct-NeRF2NeRF setup)",
)

# Preview (4.3): SDXL img2img with depth ControlNet. Depth comes from the gsplat
# render of the current view, so no depth estimator is needed.
PREVIEW_BASE = ModelSpec(
    repo_id="stabilityai/stable-diffusion-xl-base-1.0",
    revision="462165984030d82259a11f4367a4eed129e94a7b",
    licence="openrail++",
    gpu="L4",
    role="restyle the rendered view from the prompt",
)
PREVIEW_DEPTH = ModelSpec(
    repo_id="diffusers/controlnet-depth-sdxl-1.0",
    revision="17bb97973f29801224cd66f192c5ffacf82648b4",
    licence="openrail++",
    gpu="L4",
    role="keep the scene layout via the rendered depth map",
)

# Futures editor (instruction edits): FLUX.1 Kontext dev changes what the prompt names
# ("remove the chairs", "paint the chairs red") and keeps the rest of the view. Gated on
# the Hub: the HF token's account must accept the licence. Non-commercial licence, so
# research use only (RESEARCH_ONLY_LICENCES). Read on 2026-11-17.
KONTEXT = ModelSpec(
    repo_id="black-forest-labs/FLUX.1-Kontext-dev",
    revision="24e9dedc4ef646698dc8eb4e18ae2cec3c9fea0d",
    licence="flux-1-dev-non-commercial-license",
    gpu="L40S",
    role="instruction edits of a view or future (12 B transformer, bf16, about 34 GB)",
)

# Object masks for Kontext futures (add-object-masking): an open-vocabulary detector finds
# boxes for the object the user names, SAM turns them into a mask; Kontext's result is
# kept inside it only. Both run in the Kontext container. Read on 2026-11-17.
MASK_DETECTOR = ModelSpec(
    repo_id="IDEA-Research/grounding-dino-base",
    revision="12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    licence="apache-2.0",
    gpu="L40S",
    role="boxes of the object named in 'Object to change' (open-vocabulary detection)",
)
MASK_SEGMENTER = ModelSpec(
    repo_id="facebook/sam-vit-large",
    revision="6851e0441005b0fb96f2cc4dfac472f3d1b14af1",
    licence="apache-2.0",
    gpu="L40S",
    role="mask of the detected boxes (Segment Anything, box prompts)",
)

# More futures editors (add-futures-editors), to compare on the same views. Licences
# and commits read from huggingface.co/api/models on 2026-11-18.
QWEN_EDIT = ModelSpec(
    repo_id="Qwen/Qwen-Image-Edit-2511",
    revision="6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
    licence="apache-2.0",
    gpu="H100",
    role="instruction edits (20 B transformer + Qwen2.5-VL encoder, bf16, about 57 GB)",
)
QWEN_LIGHTNING = ModelSpec(
    repo_id="lightx2v/Qwen-Image-Edit-2511-Lightning",
    revision="107d238d68b8387e32843d0b4a2e24ceb0d3ad86",
    licence="apache-2.0",
    gpu="H100",
    role="4- and 8-step distilled LoRAs for Qwen-Image-Edit-2511",
)
FLUX2_KLEIN = ModelSpec(
    repo_id="black-forest-labs/FLUX.2-klein-4B",
    revision="e7b7dc27f91deacad38e78976d1f2b499d76a294",
    licence="apache-2.0",
    gpu="L4",
    role="fast instruction edits (4 B, step-distilled, about 13 GB)",
)
STEP1X_EDIT = ModelSpec(
    repo_id="stepfun-ai/Step1X-Edit-v1p2",
    revision="ca85b97fd19f2235dc0d6fd3633d1319f169e149",
    licence="apache-2.0",
    gpu="L40S",
    role="instruction edits with a thinking step that rewrites the prompt",
)
# Image lab editors (add-image-lab): scene-free edits of uploaded photos, also under
# Futures' "Try editors". Commits and licences read from huggingface.co/api/models and
# the licence files on 2026-12-08. Mage-Flow-Edit-Turbo was dropped: Microsoft's repo
# is not reachable (401), only personal copies exist.
QWEN_IMAGE_21 = ModelSpec(
    repo_id="Qwen/Qwen-Image-2.1-Turbo",
    revision="fc13ba1986fcb905854dc8de2f52eee395f49b5b",
    licence="qwen-research",  # research or evaluation only (openspec/project.md)
    gpu="H100",
    role="instruction edits with reference images (7 B, 8-step saved schedule, CFG 1)",
)
FLUX3_KLEIN = ModelSpec(
    repo_id="black-forest-labs/flux-3-image-klein",
    revision="3b767ff9b5261d71645e2ec49d87d298d955238d",
    licence="flux-kommunity-license",  # non-commercial research (openspec/project.md)
    gpu="L40S",
    role="edits with up to 10 references (5.6 B, distilled, 16 steps, about 31 GB)",
)
LLADA_IMAGE = ModelSpec(
    repo_id="inclusionAI/LLaDA-Image-Turbo",
    revision="f4afc52d925bbac4e22a1c947111fc1f127e37e5",
    licence="apache-2.0",
    gpu="A100-80GB",
    role="fast edits of one image (6.5 B transformer, 49 GB weights in all, 4 steps, guidance 1)",
)
# Fibo 2.0 Edit Turbo, distilled from Fibo 2.0 Dev for editing only. Gated on the Hub:
# the HF token's account must fill in Bria's form. Card licence "bria-fibo", which links
# CC BY-NC 4.0: non-commercial research only (openspec/project.md). The lab sends plain
# text, which the diffusers pipeline accepts as the edit instruction, not Bria's VGL
# JSON (written by an LLM). Commit and licence read from huggingface.co on 2026-12-15.
FIBO2_EDIT = ModelSpec(
    repo_id="briaai/Fibo-2.0-edit-turbo",
    revision="f14db8d1c94a314a5cb803d2fafb9db5664e1ddc",
    licence="bria-fibo",
    gpu="L40S",
    role="edits with up to 4 references (8 B, Qwen3-VL-4B encoder, 4 steps, CFG 1, about 25 GB)",
)
# GPT Image 2.6 Sunburst (OpenAI, released 2026-11-04): the detailed variant of GPT Image
# 2.6, through OpenAI's images/edits endpoint at quality "max". Takes up to 16 input
# images; no seed and no steps. Needs OPENAI_API_KEY (Modal secret "openai-secret").
# Images go to OpenAI; under the Services Agreement the customer owns the output.
GPT_IMAGE_SUNBURST = ModelSpec(
    repo_id="openai/gpt-image-2.6-sunburst",
    revision="",
    licence="openai-services-agreement",
    gpu="L4",  # only renders Try-editors views; the edit runs on OpenAI's servers
    role="hosted edits with up to 4 references (quality max, no seed)",
    api=True,
)
UNION_CONTROLNET = ModelSpec(
    repo_id="xinsir/controlnet-union-sdxl-1.0",
    revision="801a4a3fa3d4c936f4feea95b98607bc6726f80c",
    licence="apache-2.0",
    gpu="L4",
    role="keep the layout via depth and edges of the render (one ControlNet, two modes)",
)
SDXL_LIGHTNING = ModelSpec(
    repo_id="ByteDance/SDXL-Lightning",
    revision="c9a24f48e1c025556787b0c58dd67a091ece2e44",
    licence="openrail++",
    gpu="L4",
    role="4- and 8-step distilled LoRAs for the SDXL base",
)

# Scene refinement (add-foliage-refinement): Difix3D+ cleans renders of novel views, which
# are then trained back into the splat. Licence read on 2026-12-02 from the model card and
# the code repo's LICENSE.txt: NVIDIA License, "non-commercially" means "for research or
# evaluation purposes only" (section 3.3). The model is fine-tuned from SD-Turbo, so the
# Stability AI Community licence also applies (research use is free). Research use only,
# never run by default: the user starts it with "Refine scene".
DIFIX = ModelSpec(
    repo_id="nvidia/difix_ref",
    revision="d4830559772a5795c9d136302c5b197d6418d3fb",
    licence="nvidia-license",
    gpu="A10G",
    role="single-step clean-up of rendered novel views, guided by the nearest real frame",
)
# github.com/nv-tlabs/Difix3D (pipeline_difix.py), pinned; same NVIDIA License.
DIFIX_CODE_REPO = "https://github.com/nv-tlabs/Difix3D"
DIFIX_CODE_COMMIT = "c76edc595586e16732c91ddee82f3a6d83a8a9cc"
# Research-only models used outside the editor registry, each behind an explicit action.
RESEARCH_ONLY_TOOLS = (DIFIX,)

RESTYLE, INSTRUCT = "restyle", "instruct"  # EditorSpec.kind


@dataclass(frozen=True)
class EditorSpec:
    """A restyle editor for previews and futures (add-viewpoint-futures).

    `key` is stored with every future, so keys never change once used. `modal_class` is
    the Modal class that runs it (each editor has its own GPU and image).
    """

    key: str
    name: str  # short, for the editor picker
    models: tuple[ModelSpec, ...]
    uses_depth: bool
    modal_class: str
    steps: int  # denoising steps for Quality (and the Preview tool)
    fast_steps: int  # denoising steps for Fast futures
    # Detector and segmenter for "Object to change" (add-object-masking); empty: the
    # editor cannot mask. Not part of `label`, so stored model labels stay the same.
    mask_models: tuple[ModelSpec, ...] = ()
    # RESTYLE: whole view + control image + negative prompt; INSTRUCT: follows an
    # instruction and keeps the rest (add-futures-editors). Only editors with
    # `mask_models` can limit changes to an object or area (`can_mask`).
    kind: str = RESTYLE
    short: str = ""  # tile and Compare caption, e.g. "Qwen"; empty: `name`
    # add-image-lab: how many input images the editor takes (the main image plus
    # references), and whether a scene may pick it as its editor in Futures Settings.
    # Image lab editors cannot mask, so they are only offered under "Try editors".
    max_images: int = 1
    scene_editor: bool = True

    @property
    def tag(self) -> str:
        """Short editor name for gallery tiles and Compare captions."""
        return self.short or self.name

    @property
    def label(self) -> str:
        """Model label as previews always stored it, e.g. 'sdxl@4621659 + controlnet@17bb979'."""
        return " + ".join(m.label for m in self.models)

    @property
    def licence(self) -> str:
        return " + ".join(sorted({m.licence for m in self.models}))

    @property
    def can_mask(self) -> bool:
        return bool(self.mask_models)

    @property
    def instruct(self) -> bool:
        return self.kind == INSTRUCT

    @property
    def research_only(self) -> bool:
        return any(m.licence in RESEARCH_ONLY_LICENCES for m in self.models)


EDITORS = {
    "sdxl-depth": EditorSpec(
        key="sdxl-depth",
        name="SDXL + depth ControlNet",
        models=(PREVIEW_BASE, PREVIEW_DEPTH),
        uses_depth=True,
        modal_class="PreviewRenderer",
        steps=30,
        fast_steps=20,
        short="SDXL depth",
    ),
    "flux-kontext": EditorSpec(
        key="flux-kontext",
        name="FLUX.1 Kontext dev (instruction edits, research use only)",
        models=(KONTEXT,),
        uses_depth=False,
        modal_class="KontextRenderer",
        # 30 steps took 14.7 s warm on an H100 at 1408 x 768 (2026-11-17). Quality uses
        # Kontext's own default (28); Fast (20) is about a third faster.
        steps=28,
        fast_steps=20,
        mask_models=(MASK_DETECTOR, MASK_SEGMENTER),
        kind=INSTRUCT,
        short="Kontext",
    ),
    # add-futures-editors. Step counts are starting values for the trial.
    "sdxl-union": EditorSpec(
        key="sdxl-union",
        name="SDXL + union ControlNet (depth and edges, Lightning)",
        models=(PREVIEW_BASE, UNION_CONTROLNET, SDXL_LIGHTNING),
        uses_depth=True,
        modal_class="SdxlUnionRenderer",
        steps=8,  # Lightning 8-step LoRA
        fast_steps=4,  # Lightning 4-step LoRA
        short="SDXL union",
    ),
    "qwen-edit": EditorSpec(
        key="qwen-edit",
        name="Qwen-Image-Edit-2511 (instruction edits, Lightning)",
        models=(QWEN_EDIT, QWEN_LIGHTNING),
        uses_depth=False,
        modal_class="QwenEditRenderer",
        steps=8,
        fast_steps=4,
        mask_models=(MASK_DETECTOR, MASK_SEGMENTER),
        kind=INSTRUCT,
        short="Qwen",
        max_images=3,  # QwenImageEditPlusPipeline takes a list; 3 until the trial says more
    ),
    "flux2-klein": EditorSpec(
        key="flux2-klein",
        name="FLUX.2 klein 4B (fast instruction edits)",
        models=(FLUX2_KLEIN,),
        uses_depth=False,
        modal_class="Flux2KleinRenderer",
        steps=8,
        fast_steps=4,  # step-distilled; the card uses 4
        mask_models=(MASK_DETECTOR, MASK_SEGMENTER),
        kind=INSTRUCT,
        short="klein",
    ),
    "step1x-edit": EditorSpec(
        key="step1x-edit",
        name="Step1X-Edit v1.2 (instruction edits, rewrites the prompt)",
        models=(STEP1X_EDIT,),
        uses_depth=False,
        modal_class="Step1XRenderer",
        steps=28,
        fast_steps=20,
        mask_models=(MASK_DETECTOR, MASK_SEGMENTER),
        kind=INSTRUCT,
        short="Step1X",
    ),
    # add-image-lab. Not scene editors: they cannot mask. Steps are starting values.
    "qwen-image-21": EditorSpec(
        key="qwen-image-21",
        name="Qwen-Image-2.1 Turbo (references, research use only)",
        models=(QWEN_IMAGE_21,),
        uses_depth=False,
        modal_class="QwenImage21Renderer",
        steps=8,  # the checkpoint's saved schedule
        fast_steps=8,
        kind=INSTRUCT,
        short="Qwen 2.1",
        max_images=5,
        scene_editor=False,
    ),
    "flux3-klein": EditorSpec(
        key="flux3-klein",
        name="FLUX 3 Image Klein (references, research use only)",
        models=(FLUX3_KLEIN,),
        uses_depth=False,
        modal_class="Flux3KleinRenderer",
        steps=16,
        fast_steps=12,
        kind=INSTRUCT,
        short="FLUX 3 Klein",
        max_images=5,
        scene_editor=False,
    ),
    "llada-image": EditorSpec(
        key="llada-image",
        name="LLaDA-Image Turbo (fast edits)",
        models=(LLADA_IMAGE,),
        uses_depth=False,
        modal_class="LLaDAImageRenderer",
        steps=4,
        fast_steps=4,
        kind=INSTRUCT,
        short="LLaDA",
        scene_editor=False,
    ),
    "fibo2-edit": EditorSpec(
        key="fibo2-edit",
        name="Fibo 2.0 Edit Turbo (references, research use only)",
        models=(FIBO2_EDIT,),
        uses_depth=False,
        modal_class="Fibo2EditRenderer",
        steps=4,  # distilled: the card uses 4 steps without guidance
        fast_steps=4,
        kind=INSTRUCT,
        short="Fibo 2.0",
        max_images=5,  # the pipeline takes up to 5 images; the card says 4 references
        scene_editor=False,
    ),
    "gpt-image-sunburst": EditorSpec(
        key="gpt-image-sunburst",
        name="GPT Image 2.6 Sunburst (OpenAI API, quality max)",
        models=(GPT_IMAGE_SUNBURST,),
        uses_depth=False,
        modal_class="GptImageSunburstRenderer",
        steps=1,  # no steps in the API; one call per image
        fast_steps=1,
        kind=INSTRUCT,
        short="GPT Image 2.6",
        max_images=5,  # the API takes 16; the lab sends the main photo and up to 4 refs
        scene_editor=False,
    ),
}
DEFAULT_EDITOR = "sdxl-depth"


def scene_editors() -> dict[str, EditorSpec]:
    """Editors a scene may pick in Futures Settings, in registry order (add-image-lab)."""
    return {k: e for k, e in EDITORS.items() if e.scene_editor}


def lab_editors() -> dict[str, EditorSpec]:
    """Editors the Image lab offers: every instruction editor, in registry order."""
    return {k: e for k, e in EDITORS.items() if e.instruct}


def editor_spec(key: str | None) -> EditorSpec:
    """The registered editor for `key` (None: the default); KeyError names the known keys."""
    key = key or DEFAULT_EDITOR
    if key not in EDITORS:
        raise KeyError(f"unknown editor {key!r}; registered: {', '.join(EDITORS)}")
    return EDITORS[key]


ALL = (
    TEXT_TO_IMAGE,
    IMAGE_TO_3D,
    TEXT_TO_3D_FALLBACK,
    IMAGE_EDIT,
    PREVIEW_BASE,
    PREVIEW_DEPTH,
    KONTEXT,
    MASK_DETECTOR,
    MASK_SEGMENTER,
    QWEN_EDIT,
    QWEN_LIGHTNING,
    FLUX2_KLEIN,
    STEP1X_EDIT,
    UNION_CONTROLNET,
    SDXL_LIGHTNING,
    DIFIX,
    QWEN_IMAGE_21,
    FLUX3_KLEIN,
    LLADA_IMAGE,
    FIBO2_EDIT,
    GPT_IMAGE_SUNBURST,
)
