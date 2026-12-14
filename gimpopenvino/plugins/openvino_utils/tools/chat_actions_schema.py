#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Shared action schema for the AI Chat plugin.

This module has no GIMP/OpenVINO dependencies on purpose: it is imported both
by the GIMP-side chat window (gimpopenvino/plugins/ai_chat_ov/) and by the
venv-side chat server (ai_chat_ov_server.py) so that the local-LLM prompt and
the Claude API "tools" definition are always built from one source of truth.
"""

import json
import os
import re
import time
from pathlib import Path

try:
    from tools import genai_models  # inside GIMP
except ImportError:
    import genai_models  # chat server and tests

POWER_MODES = ["best performance", "balanced", "best power efficiency"]
# Bounds what the local model may write in one field; the user's own prompt is only held to the larger limit.
MAX_PROMPT_CHARS = 1000
MAX_USER_PROMPT_CHARS = 10000

# How users name the text-to-image models in the GenAI catalog (genai_models.json) that chat can drive.
# Name, path and defaults come from the catalog. "aliases" are checked in table order, so more specific
# patterns come first, and "specific" marks wording that names the model exactly rather than its family.
_GENAI_SD_ALIASES = {
    "sdxl_turbo_square": {"family": "sdxl", "aliases": r"sdxl[\s_-]*turbo|\bxl[\s_-]*turbo"},
    "sdxl_base_1.0_square": {
        "family": "sdxl",
        "aliases": r"\bsdxl\b|stable[\s-]*diffusion[\s_-]*xl\b",
        "specific": r"\bbase\b|1\.0",
    },
    "sd_3.5_med_turbo_square": {"family": "sd3", "aliases": r"\b(sd|stable[\s-]*diffusion)[\s_-]*3\.5\b"},
    "sd_3.0_med_diffuser_square": {"family": "sd3", "aliases": r"\b(sd|stable[\s-]*diffusion)[\s_-]*3(\.0)?\b"},
    "sd_1.5_square_lcm": {"family": "sd15", "aliases": r"\blcm\b|latent[\s-]*consistency"},
    "flux_2_klein_4b": {
        "family": "flux",
        "aliases": r"\bflux[\s._-]*2(?:[\s._-]*klein)?(?:[\s._-]*4b)?\b|\bklein(?:[\s._-]*4b)?\b",
    },
    "flux_1_schnell_int4": {
        "family": "flux",
        "aliases": r"\bflux\b(?![\s-]+capacitor)(?:[\s._-]*1\b)?(?:[\s._-]*schnell\b)?|\bschnell\b",
        "specific": r"\bschnell\b|\bflux[\s._-]*1\b",
    },
    "qwen_image_2_1": {"family": "qwen", "aliases": r"\bqwen[\s_-]*image[\s_-]*2(?:[\s._]*1)?\b"},
    "qwen_image": {"family": "qwen", "aliases": r"\bqwen[\s_-]*image\b"},
    "z_image_turbo": {"family": "zimage", "aliases": r"\bz[\s_-]*image(?:[\s_-]*turbo)?\b"},
}

# SD 1.5 models outside the catalog. Ids, names and subdirs mirror g_supported_model_map in model_manager.py
# (kept in sync by a unit test), which can't be imported here because it pulls in openvino/huggingface_hub.
_LEGACY_SD_MODELS = {
    "sd_1.5_square_int8": {
        "name": "Stable Diffusion 1.5 [Square] [INT8]",
        "subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "square_int8"],
        "family": "sd15",
        "aliases": r"\b(sd|stable[\s-]*diffusion)[\s_-]*1\.?5[\s_-]*int8\b",
    },
    "sd_1.5_square_fp8": {
        "name": "Stable Diffusion 1.5 [Square] [FP8]",
        "subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "square_fp8"],
        "family": "sd15",
        "aliases": r"\b(sd|stable[\s-]*diffusion)[\s_-]*1\.?5[\s_-]*fp8\b",
    },
    "sd_1.5_square": {
        "name": "Stable Diffusion 1.5 [Square] [FP16]",
        "subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "square"],
        "family": "sd15",
        "aliases": r"\b(sd|stable[\s-]*diffusion)[\s_-]*1\.?5\b",
    },
}


def _catalog_spec(entry, **extra):
    defaults = entry.get("defaults", {})
    return {
        **extra,
        "name": entry["name"],
        "steps": defaults.get("steps", 20),
        "guidance": defaults.get("guidance", 7.5),
        "max_guidance": defaults.get("max_guidance"),
        "negative_prompt": defaults.get("negative_prompt", True),
        "genai": True,
    }


def _catalog_alias(model_id, entry):
    """Wording that names a catalog model nobody wrote an alias for: its display name or its id."""
    name_words = re.findall(r"[a-z0-9.+]+", re.sub(r"\[.*?\]|\(.*?\)", "", entry["name"].lower()))
    id_words = re.findall(r"[a-z0-9]+", model_id.lower())
    patterns = []
    for words in (name_words, id_words):
        if words:
            patterns.append(r"(?<![a-z0-9])" + r"[\s_-]*".join(re.escape(word) for word in words) + r"(?![a-z0-9])")
    return "|".join(patterns)


def _build_sd_models():
    models = {}
    for model_id, alias in _GENAI_SD_ALIASES.items():
        entry = genai_models.CATALOG.get(model_id)
        if entry is None:
            continue
        models[model_id] = _catalog_spec(
            entry, **alias, subdir=["stable-diffusion-ov", *entry.get("path", model_id).split("/")]
        )
    # Anything else added to genai_models.json that generates images works in chat too; inpainting is not offered.
    for model_id, entry in genai_models.CATALOG.items():
        if model_id in models or entry.get("kind") == "inpainting":
            continue
        models[model_id] = _catalog_spec(
            entry,
            family=None,
            aliases=_catalog_alias(model_id, entry),
            auto=True,
            subdir=["stable-diffusion-ov", *entry.get("path", model_id).split("/")],
        )
    for model_id, spec in _LEGACY_SD_MODELS.items():
        models[model_id] = {
            **spec, "steps": 20, "guidance": 7.5, "max_guidance": None, "negative_prompt": True, "genai": False,
        }
    return models


SD_MODELS = _build_sd_models()

# ControlNet models the Image Generation dialog offers. Chat can't drive them (they need a control image), like the
# catalog's inpainting models (they need a mask layer). Mirrors g_supported_model_map in model_manager.py (unit-tested).
_CONTROLNET_MODELS = {
    "controlnet_openpose": ("Stable Diffusion 1.5 [Controlnet OpenPose] [FP16]", ["stable-diffusion-ov", "controlnet-openpose"]),
    "controlnet_canny": ("Stable Diffusion 1.5 [Controlnet Canny] [FP16]", ["stable-diffusion-ov", "controlnet-canny"]),
    "controlnet_scribble": ("Stable Diffusion 1.5 [Controlnet Scribble] [FP16]", ["stable-diffusion-ov", "controlnet-scribble"]),
    "controlnet_referenceonly": (
        "Stable Diffusion 1.5 [Controlnet Reference-Only] [FP16]", ["stable-diffusion-ov", "controlnet-referenceonly"]
    ),
}
# Every inpainting model in the catalog works from chat: the selection is the mask. Wording for models nobody wrote an
# alias for comes from their display name or id, as for the text-to-image models.
_INPAINT_ALIASES = {
    "sd_1.5_inpainting": r"\b(?:sd|stable[\s-]*diffusion)[\s_-]*1\.?5[\s_-]*inpaint\w*",
    "sdxl_inpainting": r"\b(?:sdxl|sd[\s-]*xl|stable[\s-]*diffusion[\s-]*xl)[\s_-]*inpaint\w*",
    "flux_1_fill_dev": r"\bflux(?:[\s._-]*1)?[\s_-]*fill(?:[\s_-]*dev)?\b",
}
INPAINT_MODELS = {
    model_id: _catalog_spec(
        entry,
        family=None,
        aliases=_INPAINT_ALIASES.get(model_id) or _catalog_alias(model_id, entry),
        subdir=["stable-diffusion-ov", *entry.get("path", model_id).split("/")],
    )
    for model_id, entry in genai_models.CATALOG.items()
    if entry.get("kind") == "inpainting"
}
CHAT_INPAINT_MODELS = tuple(INPAINT_MODELS)
PLUGIN_ONLY_NOTE = "not usable from chat because they need a control image; use Layer > OpenVINO-AI-Plugins > Image Generation"

# Text-to-image exports the user added themselves, found under the weights folder like the dialog does.
_LOCAL_SD_MODELS = {}
_local_scan = {"weights": None, "time": 0.0}
LOCAL_SCAN_SECONDS = 5
_LOCAL_CUES = r"(?:use|using|with|try|via)"
_NAME_SEPARATOR = r"[\s_./\\-]*"


def _local_name_tokens(model_name, parents):
    parts = re.findall(r"[a-z0-9]+", "/".join(model_name.lower().split("/")[-parents:]))
    return [re.escape(part) for part in parts]


def _local_pattern(tokens):
    """Wording that names a user's model: a cue such as 'with' or 'use', or the word 'model', so a folder
    called 'sketch' doesn't claim every prompt that mentions sketches."""
    name = r"(?<![a-z0-9])" + _NAME_SEPARATOR.join(tokens) + r"(?![a-z0-9])"
    return rf"\b{_LOCAL_CUES}\s+(?:(?:the|my)\s+)*{name}(?:\s+model)?|{name}\s+model\b"


def refresh_local_sd_models(weight_path, force=False):
    """Rescan for the user's own OpenVINO GenAI image exports (at most every few seconds unless forced)."""
    global _LOCAL_SD_MODELS
    now = time.monotonic()
    if not force and weight_path == _local_scan["weights"] and now - _local_scan["time"] < LOCAL_SCAN_SECONDS:
        return
    _local_scan.update(weights=weight_path, time=now)
    models = []
    try:
        for model in genai_models.discover(weight_path) if weight_path else ():
            if not model.id.startswith("local-"):
                continue
            try:
                _family, kind = genai_models.pipeline_kind(model.path, {})
            except (OSError, ValueError):
                continue
            if kind == "text-to-image":
                models.append(model)
    except OSError:
        models = []
    folders = [model.name.split("/")[-1].lower() for model in models]
    found = {}
    for model, folder in zip(models, folders):
        tokens = _local_name_tokens(model.name, 2 if folders.count(folder) > 1 else 1)
        found[model.id] = {
            "name": model.name,
            "folder": model.name.split("/")[-1],
            "path": str(model.path),
            "pattern": _local_pattern(tokens) if tokens else None,
            "family": None,
            "steps": None,  # unset: the pipeline's own defaults apply
            "guidance": None,
            "max_guidance": None,
            "negative_prompt": True,
            "genai": True,
        }
    _LOCAL_SD_MODELS = found


def sd_model_spec(model_id):
    return SD_MODELS.get(model_id) or _LOCAL_SD_MODELS.get(model_id) or INPAINT_MODELS.get(model_id)


def sd_model_name(model_id):
    spec = sd_model_spec(model_id)
    return spec["name"] if spec else model_id


def infer_sd_model(text):
    """SD model id the user explicitly named in `text`, or None. Their own models are checked first."""
    lowered = (text or "").lower()
    if infer_inpaint_model(lowered):
        # 'flux fill' or 'sdxl inpainting' names an inpainting model, not the text-to-image model sharing its first word.
        return None
    for model_id, spec in _LOCAL_SD_MODELS.items():
        if spec["pattern"] and re.search(spec["pattern"], lowered):
            return model_id
    # Catalog additions name themselves exactly, so they win over family wording such as 'sdxl' in the table below.
    for model_id, spec in SD_MODELS.items():
        if spec.get("auto") and re.search(spec["aliases"], lowered):
            return model_id
    for model_id, spec in SD_MODELS.items():
        if re.search(spec["aliases"], lowered):
            return model_id
    return None


def names_model_exactly(model_id, text):
    """False when `text` only used a generic alias (e.g. 'sdxl' for SDXL Base), so a fallback isn't a surprise."""
    specific = SD_MODELS.get(model_id, {}).get("specific")
    return specific is None or bool(re.search(specific, (text or "").lower()))


def _genai_export_present(weight_path, model_id):
    try:
        path = genai_models.catalog_model(weight_path, model_id).path
    except (OSError, ValueError):
        return False
    return (path / "model_index.json").is_file() and genai_models.has_openvino_components(path)


def installed_inpaint_models(weight_path):
    """Installed inpainting model ids, in catalog order (the first is the default)."""
    return [m for m in CHAT_INPAINT_MODELS if _genai_export_present(weight_path, m)]


def infer_inpaint_model(text):
    """Inpainting model id the user explicitly named, or None."""
    lowered = (text or "").lower()
    return next((m for m, spec in INPAINT_MODELS.items() if re.search(spec["aliases"], lowered)), None)


def installed_sd_models(weight_path):
    """GenAI catalog models need an OpenVINO export; the rest need install_info.json (as ModelManager checks).
    The user's own exports are included."""
    refresh_local_sd_models(weight_path)
    return [
        model_id
        for model_id, spec in SD_MODELS.items()
        if (
            _genai_export_present(weight_path, model_id)
            if model_id in genai_models.CATALOG
            else os.path.isfile(os.path.join(weight_path, *spec["subdir"], "install_info.json"))
        )
    ] + list(_LOCAL_SD_MODELS)


def sd_power_modes_supported(model_id, weight_path, devices, npu_arch):
    """Whether the SD server would offer more than 'best performance' for this model on these devices."""
    devices = [d for d in devices or [] if "GNA" not in d]
    if model_id in genai_models.CATALOG:
        try:
            model = genai_models.catalog_model(weight_path, model_id)
        except (OSError, ValueError):
            return False
        return len(model.profiles(devices, str(npu_arch))) > 1
    return "NPU" in devices and ("sd_1.5_square" in model_id or "int8" in model_id)


def resolve_sd_model(requested, installed):
    """Returns (model_id, note) or (None, error) for a requested model given installed ids."""
    if requested in installed:
        return requested, ""
    wanted = sd_model_name(requested)
    family = (sd_model_spec(requested) or {}).get("family")
    for model_id in installed:
        if family and sd_model_spec(model_id).get("family") == family:
            return model_id, f" ({wanted} isn't installed, so {sd_model_name(model_id)} was used.)"
    have = ", ".join(sd_model_name(m) for m in installed) or "none"
    return None, (
        f"{wanted} isn't installed. Installed models: {have}. "
        "Install more from the Stable Diffusion plugin's Model button."
    )


_MODEL_PARAM = {
    "type": "string",
    "required": False,
    "enum": list(SD_MODELS),
    "description": "Only set this if the user names a specific Stable Diffusion model.",
}

CHAT_SR_MODEL = "sr_1033"
# The Image Segmentation plugin's catalog; it is shared with the plugin, which downloads and converts the models.
CHAT_SEG_MODEL = "slimsam-77"
SEG_MODELS = json.loads(Path(__file__).with_name("sam_models.json").read_text())
_SEG_MODEL_FILES = ("encoder.xml", "encoder.bin", "decoder.xml", "decoder.bin")
_SEG_MODEL_ALIASES = {
    "slimsam-77": r"\bslim[\s_-]*sam",
    "sam-vit-base": r"\bsam[\s_-]*(?:vit[\s_-]*)?base\b|\bvit[\s_-]*base\b",
    "sam-vit-large": r"\bsam[\s_-]*(?:vit[\s_-]*)?large\b|\bvit[\s_-]*large\b",
    "sam-vit-huge": r"\bsam[\s_-]*(?:vit[\s_-]*)?huge\b|\bvit[\s_-]*huge\b",
    "sam2.1-hiera-tiny": r"\bsam[\s_-]*2(?:\.1)?[\s_-]*(?:hiera[\s_-]*)?tiny\b|\bhiera[\s_-]*tiny\b",
    "sam2.1-hiera-small": r"\bsam[\s_-]*2(?:\.1)?[\s_-]*(?:hiera[\s_-]*)?small\b|\bhiera[\s_-]*small\b",
    "sam2.1-hiera-base-plus": (
        r"\bsam[\s_-]*2(?:\.1)?[\s_-]*(?:hiera[\s_-]*)?base[\s_-]*(?:\+|plus)|\bhiera[\s_-]*base[\s_-]*(?:\+|plus)"
    ),
    "sam2.1-hiera-large": r"\bsam[\s_-]*2(?:\.1)?[\s_-]*(?:hiera[\s_-]*)?large\b|\bhiera[\s_-]*large\b",
}


def _seg_alias(model, details):
    """Hand-written wording for a known model; any other catalog model matches its display name."""
    if model in _SEG_MODEL_ALIASES:
        return _SEG_MODEL_ALIASES[model]
    words = re.findall(r"[a-z0-9.+]+", re.sub(r"\(.*?\)", "", details.get("name", model).lower()))
    return r"\b" + r"[\s_-]*".join(re.escape(word) for word in words) + r"(?![a-z0-9+])"


def infer_seg_model(text):
    """Segmentation model the user explicitly named, or None. The most specific (longest) wording wins."""
    lowered = (text or "").lower()
    best, best_length = None, 0
    for model, details in SEG_MODELS.items():
        for pattern in (re.escape(model), _seg_alias(model, details)):
            found = re.search(pattern, lowered)
            if found and len(found.group()) > best_length:
                best, best_length = model, len(found.group())
    return best


def infer_seg_output(text):
    """'layer' when the user asks for the object as a cutout layer; otherwise None (the selection)."""
    if re.search(r"\bcut[\s-]*out\b|\b(?:as|on|into|to)\s+(?:a\s+|its\s+own\s+)?(?:new\s+)?layer\b", (text or "").lower()):
        return "layer"
    return None
# sr_1032 is not offered: superresolution_ov.py runs the 1033 weights for it.
CHAT_SR_MODELS = (CHAT_SR_MODEL, "esrgan", "gigagan")
GIGAGAN_NAME = "GigaGAN (AuraSR-v2) 4x super resolution"
GIGAGAN_DOWNLOAD_TEXT = "about 2.4 GB from Hugging Face, converted to OpenVINO once"
# GigaGAN lives in its own folder, not next to the other upscaling models (see PR #265, gigagan_run_ov.py).
GIGAGAN_FOLDER = ("superresolution-ov", "gigagan-aurasr-v2")
_GIGAGAN_ALIAS = r"\bgiga[\s_-]*gan\b|\baura[\s_-]*sr\b"
_SR_MODEL_ALIASES = {
    "esrgan": r"\b(?:real[\s-]*)?esrgan\b",
    "sr_1033": r"\bsr[\s_-]*1033\b",
    "gigagan": _GIGAGAN_ALIAS,
}


def infer_sr_model(text):
    """Super Resolution model the user explicitly named, or None."""
    lowered = (text or "").lower()
    return next((m for m, alias in _SR_MODEL_ALIASES.items() if re.search(alias, lowered)), None)


# Super resolution and segmentation run on one device, picked per request ("upscale on the GPU").
CHAT_DEVICES = ("cpu", "gpu", "npu")  # lower case like every enum; validate_action lower-cases strings
_DEVICE_WORDS = re.compile(r"\b(?:(?:on|using|with|via|use)\s+)(?:the\s+|my\s+)?(cpu|gpu|npu)\b", re.I)


def infer_device(text):
    """Device the user asked to run on ('cpu', 'gpu' or 'npu'), or None."""
    found = _DEVICE_WORDS.search(text or "")
    return found.group(1).lower() if found else None


def resolve_device(requested, supported):
    """The device name to run on, or None when this machine doesn't have it ('GPU' also matches 'GPU.0')."""
    requested = (requested or "").upper()
    for name in supported or []:
        if name == requested or name.startswith(requested + "."):
            return requested
    return None

_SD_SETTINGS_PARAMS = {
    "steps": {
        "type": "integer",
        "required": False,
        "minimum": 1,
        "maximum": 100,
        "description": "Inference steps. Only set if the user states a number of steps.",
    },
    "guidance": {
        "type": "number",
        "required": False,
        "minimum": 0.0,
        "maximum": 20.0,
        "description": "Guidance scale. Only set if the user states one.",
    },
    "seed": {
        "type": "integer",
        "required": False,
        "minimum": 0,
        "maximum": 4294967294,
        "description": "Random seed. Only set if the user states one.",
    },
    "num_images": {
        "type": "integer",
        "required": False,
        "minimum": 1,
        "maximum": 8,
        "description": "How many images to generate. Only set if the user asks for more than one.",
    },
}

# Models with a fixed output size ignore these; checked per model by sd_size_rules.
_SD_SIZE_PARAMS = {
    "width": {
        "type": "integer",
        "required": False,
        "minimum": 64,
        "maximum": 4096,
        "description": "Output width in pixels. Only set if the user states a size such as 1024x768.",
    },
    "height": {
        "type": "integer",
        "required": False,
        "minimum": 64,
        "maximum": 4096,
        "description": "Output height in pixels. Only set if the user states a size such as 1024x768.",
    },
}


def sd_size_rules(weight_path, model_id):
    """(min, max, step) for models whose output size can be set (see genai_models), else None."""
    spec = sd_model_spec(model_id)
    if spec is None or not spec.get("genai"):
        return None
    entry = genai_models.CATALOG.get(model_id, {})
    try:
        if model_id in genai_models.CATALOG:
            path = genai_models.catalog_model(weight_path, model_id).path
        else:
            path = Path(spec["path"])
        family, kind = genai_models.pipeline_kind(path, entry)
        if kind != "text-to-image" or not family.startswith(genai_models.SIZE_CONFIGURABLE_FAMILIES):
            return None
        step = genai_models.size_multiple(path, family)
    except (OSError, ValueError, KeyError):
        return None
    defaults = entry.get("defaults", {})
    return (
        defaults.get("min_size", genai_models.MIN_SIZE),
        defaults.get("max_size", genai_models.MAX_SIZE),
        defaults.get("size_step", step),
    )


def fit_sd_size(width, height, rules):
    """Nearest size the model accepts: each side rounded to a multiple of the step, within the limits."""
    low, high, step = rules
    return tuple(min(max((side + step // 2) // step * step, low), high) for side in (width, height))

def sd_default_settings(model):
    """(steps, guidance) the Stable Diffusion plugin defaults to for `model`; (None, None) when the model's
    own pipeline defaults apply (the user's own models)."""
    spec = sd_model_spec(model)
    return (spec["steps"], spec["guidance"]) if spec else (20, 7.5)


def sd_max_guidance(model):
    """Highest guidance `model` accepts, or None when it has no special limit."""
    return (sd_model_spec(model) or {}).get("max_guidance")


def sd_ignores_negative_prompt(model, guidance=None):
    """Mirrors GenAIEngine, which drops the negative prompt for models without one or at guidance <= 1."""
    spec = sd_model_spec(model)
    if spec is None:
        return False
    if not spec["negative_prompt"]:
        return True
    return bool(spec.get("genai")) and guidance is not None and guidance <= 1


def sd_supports_img2img(model):
    """GenAI pipelines are text-to-image only here; the legacy SD 1.5 models take an initial image."""
    return model not in genai_models.CATALOG and not model.startswith("local-")

# Each action maps to one of the existing plugins/pipelines in this repo.
# "params" describes the JSON object the LLM should emit for that action.
ACTIONS = {
    "generate_image": {
        "description": (
            "Generate a brand new image from a text prompt using the "
            "currently loaded Stable Diffusion model. Use this for any request to make, draw, "
            "create or generate one or more images, unless the user refers to their existing image."
        ),
        "params": {
            "prompt": {
                "type": "string",
                "required": True,
                "description": (
                    "The full description of what to draw, in the user's own words, e.g. 'a blue car'. Keep every "
                    "subject, object and detail they mention; leave out only settings such as model, steps, seed or power mode."
                ),
            },
            "negative_prompt": {
                "type": "string",
                "required": False,
                "default": "",
                "description": "Things to avoid in the generated image.",
            },
            "power_mode": {
                "type": "string",
                "required": False,
                "enum": POWER_MODES,
                "description": (
                    "Only set this if the user explicitly asks for a performance/power "
                    "tradeoff; otherwise omit it and the currently loaded setting is used."
                ),
            },
            "model": _MODEL_PARAM,
            **_SD_SETTINGS_PARAMS,
            **_SD_SIZE_PARAMS,
        },
    },
    "img2img": {
        "description": (
            "Transform the currently active layer using Stable Diffusion "
            "img2img, guided by a text prompt. Only use this when the user refers to their "
            "existing image or layer (e.g. 'turn this into a watercolor')."
        ),
        "params": {
            "prompt": {"type": "string", "required": True},
            "negative_prompt": {"type": "string", "required": False, "default": ""},
            "strength": {
                "type": "number",
                "required": False,
                "default": 0.8,
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "How strongly to change the source layer (0-1).",
            },
            "power_mode": {
                "type": "string",
                "required": False,
                "enum": POWER_MODES,
                "description": "Only set if the user explicitly asks for it.",
            },
            "model": _MODEL_PARAM,
            **_SD_SETTINGS_PARAMS,
        },
    },
    "inpaint": {
        "description": (
            "Redraw only the area the user has selected in their image (the current selection) with Stable "
            "Diffusion inpainting, guided by a text prompt. Use this when the user asks to inpaint, or to "
            "replace, fill, remove or change the selection or the selected area, e.g. 'inpaint the selection "
            "with a red door'. The rest of the image stays as it is."
        ),
        "params": {
            "prompt": {
                "type": "string",
                "required": True,
                "description": "What the selected area should show, in the user's own words, e.g. 'a red door'.",
            },
            "negative_prompt": {
                "type": "string",
                "required": False,
                "default": "",
                "description": "Things to avoid in the new content.",
            },
            "strength": {
                "type": "number",
                "required": False,
                "default": 1.0,
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "How strongly to change the selected area (0-1). Only set if the user states one.",
            },
            "inpaint_model": {
                "type": "string",
                "required": False,
                "enum": list(INPAINT_MODELS),
                "description": "Only set if the user names an inpainting model.",
            },
            **{k: v for k, v in _SD_SETTINGS_PARAMS.items() if k != "num_images"},
            # FLUX Fill takes guidance up to 50; the model's own limit is applied when the action runs.
            "guidance": {**_SD_SETTINGS_PARAMS["guidance"], "maximum": 50.0},
        },
    },
    "super_resolution": {
        "description": "Upscale / enhance the resolution of the currently active layer.",
        "params": {
            "scale": {
                "type": "integer",
                "required": False,
                "default": 2,
                "enum": [1, 2, 3, 4],
            },
            "sr_model": {
                "type": "string",
                "required": False,
                "default": CHAT_SR_MODEL,
                "enum": list(CHAT_SR_MODELS),
                "description": "Only set if the user names a super resolution model.",
            },
            "device": {
                "type": "string",
                "required": False,
                "enum": list(CHAT_DEVICES),
                "description": "Only set if the user names a device to run on (CPU, GPU or NPU).",
            },
        },
    },
    "segment": {
        "description": (
            "Segment the target image with Segment Anything. It uses the current selection or selected "
            "paths to pick the object when there are any, and otherwise segments every object."
        ),
        "params": {
            "seg_model": {
                "type": "string",
                "required": False,
                "enum": list(SEG_MODELS),
                "description": "Only set if the user names a segmentation model.",
            },
            "device": {
                "type": "string",
                "required": False,
                "enum": list(CHAT_DEVICES),
                "description": "Only set if the user names a device to run on (CPU, GPU or NPU).",
            },
            "output": {
                "type": "string",
                "required": False,
                "enum": ["selection", "layer"],
                "description": "Only set to 'layer' if the user wants the selected object as a cutout layer.",
            },
            "object_hint": {
                "type": "string",
                "required": False,
                "default": "",
                "description": "Optional hint of what the user wants segmented.",
            },
        },
    },
    "install_model": {
        "description": (
            "Download and install an image generation or segmentation model the user asks for by name, "
            "for example 'install sdxl turbo' or 'download SlimSAM'. Only for orders to install or download."
        ),
        "params": {
            "model": {
                "type": "string",
                "required": True,
                "description": "The model name exactly as the user said it, e.g. 'sdxl turbo'.",
            },
        },
    },
}


def build_system_prompt(context=""):
    """System prompt used to constrain the *local* GenAI LLM to strict JSON output."""
    lines = [
        "You are an assistant embedded in a GIMP image-editing plugin.",
        "Most messages are questions or chat, and you answer those with a reply. "
        "Choose an action ONLY when the user orders you to carry out a task right "
        "now, for example 'upscale this 2x' or 'draw a cat'. A question is never an "
        "order: if the message asks what, which, how, why, whether, or starts with "
        "can/is/does/are, or asks about models, options or how something works, "
        "reply with an answer, even when it mentions generating, upscaling or "
        "segmenting. Answer from the installed-model facts at the end.",
        "Reply with ONLY a single JSON object (no prose, no markdown fences).",
        "",
        "Available actions:",
    ]
    for name, spec in ACTIONS.items():
        lines.append(f"- {name}: {spec['description']}")
        for pname, pspec in spec["params"].items():
            req = "required" if pspec.get("required") else "optional"
            options = f" Allowed values: {', '.join(str(v) for v in pspec['enum'])}." if "enum" in pspec else ""
            lines.append(f"    - {pname} ({pspec['type']}, {req}): {pspec.get('description', '')}{options}")
    lines += [
        "",
        'If an action applies, reply with: {"action": "<name>", "params": {...}}',
        'If nothing the user said maps to an action (e.g. they are just chatting '
        'or asking a question), reply with: {"reply": "<your response>"}',
        "Always reply with exactly one JSON object and nothing else.",
        'Power mode: "power efficiency", "power saving", "low power" or "battery" means '
        '"best power efficiency". Omit power_mode entirely unless the user asks for one.',
    ]
    if context:
        lines += ["", context]
    return "\n".join(lines)


# For local models that cannot enforce the JSON grammar: one cheap word decides question vs. command first.
INTENT_SYSTEM_PROMPT = (
    "You sort messages sent to an assistant inside the GIMP image editor. The assistant can generate, upscale and "
    "segment images, and can answer questions about itself and its models.\n"
    "Answer with exactly one word: QUESTION or COMMAND.\n"
    "COMMAND means the user orders the assistant to do a task on an image right now.\n"
    "QUESTION means anything else: asking for information, options, lists, advice or how something works, "
    "or chatting. Words like what, which, how, why, is there, are there, can this tool, do I have make it a QUESTION.\n"
    "Examples:\n"
    "what does the blur feature do? -> QUESTION\n"
    "is it possible to render at a different size? -> QUESTION\n"
    "how do I zoom in on a scan? -> QUESTION\n"
    "can this tool remove backgrounds? -> QUESTION\n"
    "thank you -> QUESTION\n"
    "paint a red barn in a field -> COMMAND\n"
    "enlarge this 3x -> COMMAND\n"
    "outline the objects in this photo -> COMMAND\n"
    "could you draw a robot? -> COMMAND\n"
)


def is_command_intent(raw):
    """True only when the intent step answered COMMAND; anything unclear is treated as a question (safe)."""
    return str(raw).strip().upper().startswith("COMMAND")


def build_claude_tools():
    """Claude Messages API `tools` parameter built from ACTIONS."""
    tools = []
    for name, spec in ACTIONS.items():
        properties = {}
        required = []
        for pname, pspec in spec["params"].items():
            prop = {"type": pspec["type"], "description": pspec.get("description", "")}
            for key in ("enum", "minimum", "maximum"):
                if key in pspec:
                    prop[key] = pspec[key]
            properties[pname] = prop
            if pspec.get("required"):
                required.append(pname)
        tools.append(
            {
                "name": name,
                "description": spec["description"],
                "input_schema": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            }
        )
    return tools


_POWER_MODE_PATTERNS = (
    ("best power efficiency", r"power[\s-]*(effi|sav)|low[\s-]*power|energy[\s-]*(effi|sav)|battery|\beco\b|\beffi"),
    ("balanced", r"\bbalanced?\b"),
    ("best performance", r"\b(best|max(imum)?|high|top)[\s-]*performance\b|\bfastest\b"),
)


def infer_power_mode(text):
    """Power mode the user explicitly asked for in `text`, or None. Small local LLMs miss this."""
    lowered = (text or "").lower()
    for mode, pattern in _POWER_MODE_PATTERNS:
        if re.search(pattern, lowered):
            return mode
    return None


_POWER_TOPIC_WORDS = ("power", "efficiency", "efficient", "performance", "balanced", "battery", "saving")


def mentions_power_topic(text):
    """True if `text` has a word close to a power/performance term, so misspellings still count."""
    import difflib

    return any(
        difflib.get_close_matches(word, _POWER_TOPIC_WORDS, n=1, cutoff=0.8)
        for word in re.findall(r"[a-z]{5,}", (text or "").lower())
    )


# Words that clearly name an action. Only used to catch a small local LLM picking the wrong one.
_ORDER_OPENING = (
    r"^\s*(?:(?:please|kindly|can you|could you|would you|will you|i want to|i would like to|i'd like to|i need to|let's|lets|go ahead and)[\s,]+)*"
)
_ACTION_WORDS = {
    "generate_image": r"\b(generate|draw|paint|render|imagine)\b|\bcreate\s+(an?\s+)?(new\s+)?(image|picture|photo|art|illustration)\b",
    "super_resolution": r"\bup[\s-]?scal|\bupsampl|super[\s-]*resolution|\benlarge\b|\bhigher[\s-]*res|\benhance\s+(the\s+)?(image\s+)?resolution",
    "segment": r"\bsegment",
    "inpaint": r"\binpaint",
    # Only an order that opens with the verb; 'draw a download button' must stay an image request.
    "install_model": _ORDER_OPENING + r"(?:install|download)\b",
}
_ACTION_FAMILY = {
    "generate_image": "generate_image",
    "img2img": "generate_image",
    "super_resolution": "super_resolution",
    "segment": "segment",
    "inpaint": "inpaint",
    "install_model": "install_model",
}


def detect_conflict(action, text):
    """Action the user's words clearly ask for when it differs from the proposed `action`, else None."""
    lowered = (text or "").lower()
    hits = [name for name, pattern in _ACTION_WORDS.items() if re.search(pattern, lowered)]
    if not hits or _ACTION_FAMILY.get(action) in hits:
        return None
    return hits[0]


# 'get a cat picture' must not become an install, so these extra verbs count only when the model itself proposed installing.
_INSTALL_ORDER = re.compile(_ORDER_OPENING + r"(?:install|download|add|get|fetch|grab|pull)\b(?P<rest>.*)$", re.I | re.S)
_INSTALL_STOP_WORDS = frozenset("the a an model models please for me to my of new called named".split())
_NO_MODEL_NAMED = frozenset("model models it one this that something anything things stuff".split())


def install_target(text):
    """The model the user asked to install or download, in their own words, or None when it is not such an order."""
    found = _INSTALL_ORDER.match(text or "")
    if not found:
        return None
    rest = found.group("rest").strip()
    previous = None
    while previous != rest:
        previous = rest
        rest = re.sub(r"[\s.!?,]+$", "", rest)
        rest = re.sub(r"\s+(?:please|for me|now)$", "", rest, flags=re.I)
    rest = re.sub(r"^(?:me\s+)?(?:(?:the|a|an)\s+)?(?:new\s+)?(?:models?\s+)?(?:(?:called|named)\s+)?", "", rest, flags=re.I)
    rest = re.sub(r"\s+models?$", "", rest, flags=re.I)
    rest = rest.strip()
    return None if not rest or rest.lower() in _NO_MODEL_NAMED else rest


_HF_REPO = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
_HF_URL = re.compile(rf"https?://(?:www\.)?huggingface\.co/({_HF_REPO})(?:/[^\s]*)?(?=[\s,;)]|$)", re.I)
_HF_ID = re.compile(rf"(?<![\w./:@-])({_HF_REPO})(?![\w/@-])(?!\.\w)")
_NOT_REPOS = frozenset("and/or he/she his/her yes/no on/off w/o i/o either/or input/output read/write".split())


def parse_hf_repo(text):
    """The Hugging Face repo id in the user's words ('owner/name' or a huggingface.co link), else None."""
    text = text or ""
    found = _HF_URL.search(text) or _HF_ID.search(text)
    if not found:
        return None
    repo = found.group(1)
    owner, name = repo.split("/")
    if repo.lower() in _NOT_REPOS or name.lower().endswith((".git", ".co", ".com")) or owner.isdigit() and name.isdigit():
        return None
    return repo


def _install_tokens(text):
    # 'stable diffusion xl', 'sd xl' and 'sdxl' are one name; the catalog spells it several ways.
    lowered = re.sub(r"stable[\s_-]*diffusion", "sd", (text or "").lower())
    lowered = re.sub(r"\bsd[\s_-]*xl\b", "sdxl", lowered)
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", lowered)


def _has_token(token, have):
    # A bare version ('sd 3') also names its decimal versions ('3.0', '3.5').
    return token in have or (token.isdigit() and any(item.startswith(token + ".") for item in have))


def resolve_install_target(query, installable):
    """
    Map the user's words to one model the model manager can install. `installable` is the manager's own list
    ([{id, name, install_status}]), so the id that is sent back always comes from the manager, never from the user.
    Returns ("match", entry), ("ambiguous", [entries]) or ("unknown", None); an entry is {kind, id, name, status}.
    """
    seg = infer_seg_model(query)
    if seg:
        return "match", {"kind": "segmentation", "id": seg, "name": SEG_MODELS[seg]["name"], "status": None}
    if re.search(_GIGAGAN_ALIAS, (query or "").lower()):
        # Checked before the repo id: 'fal/AuraSR-v2' is GigaGAN's source, not an OpenVINO export to download as is.
        return "match", {"kind": "super_resolution", "id": "gigagan", "name": GIGAGAN_NAME, "status": None}
    repo = parse_hf_repo(query)
    if repo:
        return "match", {"kind": "hf_repo", "id": repo, "name": repo, "status": None}
    if re.search(_SEG_MODEL_TOPIC, (query or "").lower()):
        # 'sam' or 'segmentation' without a model: offer the segmentation catalog.
        return "ambiguous", [
            {"kind": "segmentation", "id": model, "name": details["name"], "status": None}
            for model, details in SEG_MODELS.items()
        ]
    # The exact words first, so a model really named 'My New Model' survives the filler-word filter; then without filler.
    words = _install_tokens(query)
    wanted = [token for token in words if token not in _INSTALL_STOP_WORDS]
    attempts = []
    if any(token not in _GENERIC_WORDS for token in words):
        attempts.append(words)
    if wanted and wanted != words:
        attempts.append(wanted)
    for attempt in attempts:
        found = _match_catalog_images(attempt, query, installable)
        if found:
            return found
    return "unknown", None


_GENERIC_WORDS = frozenset("the a an model models please for me to of".split())


def _match_catalog_images(wanted, query, installable):
    """("match", entry) or ("ambiguous", entries) for the manager's models containing every wanted word, else None."""
    candidates = []
    for item in installable or []:
        id_tokens = _install_tokens(item.get("id"))
        have = set(id_tokens) | set(_install_tokens(item.get("name")))
        if "sdxl" in have:
            have |= {"sd", "xl"}  # 'xl base' and 'stable diffusion' also name the SDXL models
        if all(_has_token(token, have) for token in wanted):
            entry = {"kind": "image", "id": item["id"], "name": item.get("name", item["id"]), "status": item.get("install_status")}
            if id_tokens == wanted or item["id"].lower() == (query or "").strip().lower():
                return "match", entry
            candidates.append(entry)
    if len(candidates) == 1:
        return "match", candidates[0]
    return ("ambiguous", candidates) if candidates else None


_QUESTION = r"^\s*(what|which|how|who|why|when|where|can you|could you|do you|does|is|are)\b|\?\s*$"


_POLITE_REQUEST = (
    r"^\s*(?:please\s+)?(?:can|could|would|will)\s+you\s+(?:please\s+)?"
    r"(?!tell\b|explain\b|show\b|list\b|describe\b|help\b|do\b|give\s+me\b)[a-z]+"
)


def is_polite_request(text):
    return bool(re.search(_POLITE_REQUEST, (text or "").lower()))


# Asking what something is or how it works is never an order, even when it names an action ('what is inpainting?').
_EXPLAIN_QUESTION = r"^\s*(?:what\s+is|what's|what\s+are|what\s+does|how\s+(?:does|do)\b.*\bwork|tell\s+me\s+about)\b"


def is_help_question(text):
    """A question that names no action (e.g. 'what can you do?'), or asks what an action is; it should get a reply,
    not an action."""
    lowered = (text or "").lower()
    if is_polite_request(lowered):
        return False  # 'could you make this bigger?' is a request
    if re.search(_EXPLAIN_QUESTION, lowered):
        return True
    return bool(re.search(_QUESTION, lowered)) and not any(re.search(p, lowered) for p in _ACTION_WORDS.values())


_CAPABILITY = (
    r"\bwhat\s+(can\s+you\s+do|do\s+you\s+do|are\s+you\s+(able|capable)|can\s+i\s+(ask|do|say)|commands)\b"
    r"|^\s*(help|how\s+do\s+i\s+use)\b"
)


def is_capability_question(text):
    """'What can you do?' / 'help' - answered with fixed text because small local LLMs answer it badly."""
    return bool(re.search(_CAPABILITY, (text or "").lower()))


_EXISTING_IMAGE = (
    r"\b(this|that|the|my|current|selected|target|existing|open)\s+(image|picture|photo|layer|canvas)\b"
    r"|\b(transform|restyle|modify|convert|img2img)\b|\bimage[\s-]*to[\s-]*image\b"
    r"|\b(make|turn|change)\s+(it|this|that)\b|\bin\s+the\s+style\s+of\b"
)


def refers_to_existing_image(text):
    """True when the user points at the image they already have (needed for img2img)."""
    return bool(re.search(_EXISTING_IMAGE, (text or "").lower()))


_SOURCE_IMAGE = (
    r"\b(this|that|my|current|selected|existing)\s+(image|picture|photo|layer|canvas)\b"
    r"|\b(restyle|img2img)\b|\bimage[\s-]*to[\s-]*image\b"
)


def names_source_image(text):
    """Stricter than refers_to_existing_image: only wording that clearly points at the user's own image."""
    return bool(re.search(_SOURCE_IMAGE, (text or "").lower()))


_MODELS_WORD = r"\bmodels?\b"
_MODELS_ASKING = r"\b(which|what|list|show|installed|available|have|loaded|using|download(?:able)?|installable|uninstalled)\b"
_NOT_INSTALLED_ASK = (
    r"\bnot\s+(?:yet\s+)?installed\b|\buninstalled\b|\bdownloadable\b|\binstallable\b|\bmissing\b"
    r"|\b(?:to|can|could|may|should)\s+(?:i\s+|we\s+)?(?:download|install)\b|\bavailable\s+(?:to|for)\s+(?:download|install)"
)
_NOT_SD_MODELS = r"\b(llm|chat\s+model|qwen|phi)\b"
_SR_MODEL_TOPIC = r"\b(?:super[\s-]*resolution|up[\s-]?scal(?:e|es|ed|ing))\b"
_MODEL_INVENTORY_LEAD = (
    r"^\s*(?:(?:please\s+)?(?:what|which|list|show)\b|do\s+i\s+have\b"
    r"|(?:can|could)\s+(?:i|we|you)\s+switch\s+(?:between\s+)?models?\b)"
)
_SR_MODEL_FILES = {
    "esrgan": "realesrgan-x4-fp16",
    "sr_1033": "single-image-super-resolution-1033",
    "sr_1032": "single-image-super-resolution-1032",
}


def is_super_resolution_models_question(text):
    lowered = (text or "").lower()
    without_topic, topics = re.subn(_SR_MODEL_TOPIC, "", lowered)
    return (
        topics > 0
        and bool(re.search(_MODEL_INVENTORY_LEAD, lowered))
        and bool(re.search(_MODELS_WORD, lowered))
        and not any(re.search(pattern, without_topic) for pattern in _ACTION_WORDS.values())
    )


_SEG_MODEL_TOPIC = r"\bsegment(?:ation|ing|s)?\b|\bsam\b"


def is_segmentation_models_question(text):
    """'What segmentation models can I download?' - answered from the catalog, never by the LLM."""
    lowered = (text or "").lower()
    without_topic, topics = re.subn(_SEG_MODEL_TOPIC, "", lowered)
    return (
        topics > 0
        and bool(re.search(_MODEL_INVENTORY_LEAD, lowered))
        and bool(re.search(_MODELS_WORD, lowered))
        and not any(re.search(pattern, without_topic) for pattern in _ACTION_WORDS.values())
    )


def installed_sr_models(weight_path):
    directory = os.path.join(weight_path, "superresolution-ov")
    found = [
        model for model, stem in _SR_MODEL_FILES.items()
        if all(os.path.isfile(os.path.join(directory, stem + ext)) for ext in (".xml", ".bin"))
    ]
    if all(os.path.isfile(os.path.join(weight_path, *GIGAGAN_FOLDER, f)) for f in ("gigagan.xml", "gigagan.bin")):
        found.append("gigagan")
    return found


def _sr_choice_text(installed):
    usable = [m for m in CHAT_SR_MODELS if m in installed]
    if not usable:
        return f"AI Chat can't upscale until {' or '.join(CHAT_SR_MODELS)} is installed."
    names = ", ".join(f"{m} (default)" if m == CHAT_SR_MODEL else m for m in usable)
    text = f"AI Chat can upscale with: {names}."
    if len(usable) > 1:
        text += " Name one to switch, e.g. 'upscale 2x with esrgan'."
    if "gigagan" in usable:
        text += " GigaGAN always upscales 4x; 2x and 3x are shrunk from that."
    return text


def installed_seg_models(weight_path):
    return [
        model for model in SEG_MODELS
        if all(os.path.isfile(os.path.join(weight_path, "sam-ov", model, name)) for name in _SEG_MODEL_FILES)
    ]


def default_seg_model(installed):
    return CHAT_SEG_MODEL if CHAT_SEG_MODEL in installed else (installed[0] if installed else None)


def sam_prompts(selection_bounds, image_size, paths):
    """
    SAM prompts (points, labels, box) from the selection's (x1, y1, x2, y2) bounds, or None when nothing is
    selected, and from the selected paths as (name, [stroke control points]). Anchors of a path named '-...'
    mark what to leave out.
    """
    box = None
    if selection_bounds and tuple(selection_bounds) != (0, 0, *image_size):
        x1, y1, x2, y2 = selection_bounds
        box = [x1, y1, x2 - 1, y2 - 1]
    points, labels = [], []
    for name, strokes in paths:
        label = 0 if name.startswith("-") else 1
        for control_points in strokes:
            # Bezier control points come in (handle, anchor, handle) triples of x, y pairs.
            for i in range(2, len(control_points) - 1, 6):
                points.append([control_points[i], control_points[i + 1]])
                labels.append(label)
    return points, labels, box


def plugin_only_sd_models(weight_path):
    """(name, installed) for the ControlNet models the Image Generation dialog has and chat can't use."""
    found = [
        (name, os.path.isfile(os.path.join(weight_path, *subdir, "install_info.json")))
        for name, subdir in _CONTROLNET_MODELS.values()
    ]
    return found


def chat_inpaint_models(weight_path):
    """(name, installed) for the inpainting models chat can use through the 'inpaint' action."""
    return [(sd_model_name(m), _genai_export_present(weight_path, m)) for m in CHAT_INPAINT_MODELS]


def installed_models_context(weight_path):
    """Installed-model facts for the chat model's system prompt; empty when the weights folder is unknown."""
    if not weight_path:
        return ""
    sd = ", ".join(sd_model_name(m) for m in installed_sd_models(weight_path)) or "none"
    sd_missing = ", ".join(sd_model_name(m) for m in uninstalled_sd_models(installed_sd_models(weight_path)))
    if sd_missing:
        sd += f". Not installed (say 'install <name>' to download): {sd_missing}"
    installed_sr = installed_sr_models(weight_path)
    sr = ", ".join(installed_sr) or "none"
    if "gigagan" not in installed_sr:
        sr += f". Not installed (say 'install gigagan' to download it): gigagan, {GIGAGAN_NAME}"
    plugin_only = ", ".join(
        f"{name} ({'installed' if present else 'not installed'})" for name, present in plugin_only_sd_models(weight_path)
    )
    inpaint = ", ".join(
        f"{name} ({'installed' if present else 'not installed'})" for name, present in chat_inpaint_models(weight_path)
    )
    installed_seg = installed_seg_models(weight_path)
    downloadable = ", ".join(m for m in SEG_MODELS if m not in installed_seg)
    if installed_seg:
        seg = (
            f"{', '.join(installed_seg)}. Default: {default_seg_model(installed_seg)}. "
            "To choose another installed model, name it in a segmentation request."
        )
    else:
        seg = "none. Install one with the Model button in Layer > OpenVINO-AI-Plugins > Image Segmentation."
    if downloadable:
        seg += f" Available to download there: {downloadable}."
    return (
        "Models installed on this computer (answer questions about installed models from this list only):\n"
        f"- Stable Diffusion: {sd}\n"
        f"- Inpainting from chat (the user selects an area and says 'inpaint the selection with ...'): {inpaint}\n"
        f"- ControlNet models ({PLUGIN_ONLY_NOTE}): {plugin_only}\n"
        f"- Super Resolution: {sr}. {_sr_choice_text(installed_sr)}\n"
        f"- Image Segmentation: {seg}"
    )


def format_segmentation_models(weight_path):
    installed = installed_seg_models(weight_path)
    default = default_seg_model(installed)
    lines = ["Image Segmentation models (Segment Anything):"]
    for model, details in SEG_MODELS.items():
        mb = details.get("download_mb", 0)
        size = f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb} MB"
        status = "installed" + (", default" if model == default else "") if model in installed else "not installed"
        lines.append(f"- {details['name']}: {size} download, {status}")
    lines.append(
        "To download one, say 'install' followed by its name, e.g. 'install SAM 2.1 Hiera-Small'. "
        "You can also install or remove models with the Model button in Layer > OpenVINO-AI-Plugins > Image Segmentation. "
        "Name an installed model in a request to use it, e.g. 'segment this with SAM 2.1 Hiera-Small'."
    )
    return "\n".join(lines)


def format_super_resolution_models(weight_path):
    installed = installed_sr_models(weight_path)
    if not installed:
        return (
            "No Super Resolution models are installed. "
            f"GigaGAN ({GIGAGAN_NAME}, {GIGAGAN_DOWNLOAD_TEXT}) can be downloaded: say 'install gigagan'."
        )
    lines = ["Installed Super Resolution models:"]
    lines.extend(f"- {model}" for model in installed)
    lines.append(_sr_choice_text(installed))
    if "gigagan" not in installed:
        lines.append(f"Not installed: gigagan ({GIGAGAN_NAME}, {GIGAGAN_DOWNLOAD_TEXT}). Say 'install gigagan' to download it.")
    return "\n".join(lines)


def is_models_question(text):
    """'Which SD models do I have?' - answered from the installed list, never by the LLM."""
    lowered = (text or "").lower()
    return (
        bool(re.search(_MODELS_WORD, lowered))
        and bool(re.search(_MODELS_ASKING, lowered))
        and not any(re.search(p, lowered) for p in _ACTION_WORDS.values())
        and not re.search(_NOT_SD_MODELS, lowered)
    )


def asks_for_uninstalled_models(text):
    """'Show models not installed' / 'which models can I download': the answer lists only what is missing."""
    return bool(re.search(_NOT_INSTALLED_ASK, (text or "").lower()))


def uninstalled_sd_models(installed):
    """Models that are not installed but can be downloaded; local-only catalog entries (no repo) cannot."""
    return [
        model_id for model_id in SD_MODELS
        if model_id not in installed and (model_id not in genai_models.CATALOG or "repo" in genai_models.CATALOG[model_id])
    ]


def format_installed_models(
    installed, loaded=None, power_mode_ids=(), uninstalled_only=False, plugin_only=(), inpaint=()
):
    """Plain-text answer for Stable Diffusion models (`loaded` and `power_mode_ids` are model ids): what is
    installed and, below it, what can be installed. With `uninstalled_only` just the second part. `plugin_only`
    is (name, installed) pairs for models the Image Generation dialog has but chat can't use; `inpaint` is
    (name, installed) pairs for the inpainting models chat can use on the current selection."""
    lines = []
    if not uninstalled_only:
        if not installed:
            lines.append("No Stable Diffusion models are installed yet.")
        else:
            lines.append("Installed Stable Diffusion models:")
            for model_id in installed:
                tags = []
                if model_id == loaded:
                    tags.append("loaded")
                if model_id in power_mode_ids:
                    tags.append("power modes")
                lines.append(f"- {sd_model_name(model_id)}" + (f" ({', '.join(tags)})" if tags else ""))
            if loaded not in installed:
                lines.append("None is loaded right now; one loads on your next image request.")
            lines.append("Name one in a request to use it, e.g. 'generate a castle with sdxl turbo'.")
    missing = uninstalled_sd_models(installed)
    if missing:
        if lines:
            lines.append("")
        lines.append("Not installed yet (available to download):")
        lines.extend(f"- {sd_model_name(model_id)}" for model_id in missing)
        lines.append("To download one, say 'install' followed by its name.")
    elif uninstalled_only:
        lines.append("Every Stable Diffusion model AI Chat can use is already installed.")
    if inpaint and not uninstalled_only:
        lines.append("")
        lines.append("For inpainting, select an area and say 'inpaint the selection with ...':")
        lines.extend(
            f"- {name} ({'installed' if present else 'not installed'})" for name, present in inpaint
        )
        if not all(present for _name, present in inpaint):
            lines.append("To download one, say 'install' followed by its name.")
    if plugin_only and not uninstalled_only:
        lines.append("")
        lines.append(f"Also available, but {PLUGIN_ONLY_NOTE}:")
        lines.extend(f"- {name} ({'installed' if present else 'not installed'})" for name, present in plugin_only)
    return "\n".join(lines)


def requested_scale(text):
    """Upscale factor as written ('2x', 'x8', '3 times'), even when outside 1-4, else None."""
    match = re.search(r"\b(\d+)\s*x\b|\bx\s*(\d+)\b|\b(\d+)\s*times\b", (text or "").lower())
    return int(next(g for g in match.groups() if g)) if match else None


def infer_scale(text):
    """Upscale factor 1-4 stated as '2x', 'x4' or '3 times', else None."""
    scale = requested_scale(text)
    return scale if scale in (1, 2, 3, 4) else None


_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def infer_steps(text):
    """Inference steps stated as '8 steps' or 'steps: 8', else None."""
    match = re.search(
        r"\b(\d+)\s*(?:inference\s+)?steps?\b|\bsteps?\s*(?:(?:=|:|of|to|as|at|be|being|set\s+to)\s*)?(\d+)\b",
        (text or "").lower(),
    )
    return int(next(g for g in match.groups() if g)) if match else None


def infer_guidance(text):
    """Guidance scale stated as 'guidance 1.5' or 'cfg 7', else None."""
    match = re.search(
        r"\b(?:guidance(?:\s+scale)?|cfg(?:\s+scale)?)\s*(?:(?:=|:|of|to|at|as|be|being|set\s+to)\s*)?(\d+(?:\.\d+)?)",
        (text or "").lower(),
    )
    return float(match.group(1)) if match else None


_SEED_PATTERNS = (
    r"\bseed\s*(?:(?:number|value)\s*)?(?:(?:=|:|of|to|is|as|at|be|being|set\s+to)\s*)?(\d+)\b",
    r"\b(\d+)\s*(?:as\s+(?:the\s+|my\s+)?|for\s+(?:the\s+)?)?seed\b",
)


def infer_seed(text):
    """Seed stated as 'seed 42', 'seed=42' or '42 as seed', else None. 0 is a valid seed."""
    lowered = (text or "").lower()
    for pattern in _SEED_PATTERNS:
        match = re.search(pattern, lowered)
        if match:
            return int(match.group(1))
    return None


_SIZE = r"\b(\d{3,4})\s*(?:x|×|by)\s*(\d{3,4})\b(?:\s*(?:pixels|px))?"
_SIZE_PHRASE = r"(?:\b(?:(?:image\s+)?size|resolution)\s*(?:(?:=|:|of|to|at|as)\s*)?)?" + _SIZE


def infer_size(text):
    """(width, height) stated as '1024x768', '1024 x 768' or '1024 by 768', else None."""
    match = re.search(_SIZE, (text or "").lower())
    return (int(match.group(1)), int(match.group(2))) if match else None


def infer_width(text):
    return (infer_size(text) or (None, None))[0]


def infer_height(text):
    return (infer_size(text) or (None, None))[1]


def infer_num_images(text):
    """Image count stated as '3 images' or 'four variations', else None. One image is the default."""
    match = re.search(
        r"\b(\d+|" + "|".join(_NUMBER_WORDS) + r")\s+(?:images|pictures|variations|versions)\b"
        r"|\bnumber of images\s*(?:=|:|of|to)?\s*(\d+)\b",
        (text or "").lower(),
    )
    if not match:
        return None
    token = next(g for g in match.groups() if g)
    return int(token) if token.isdigit() else _NUMBER_WORDS[token]


_NUMBER_WORD_ALTS = "|".join(_NUMBER_WORDS)
_SETTING_PHRASES = (
    *(spec["aliases"] + r"(?:\s+model)?" for spec in SD_MODELS.values()),
    *_SEED_PATTERNS,
    _SIZE_PHRASE,
    r"\b\d+\s*(?:inference\s+)?steps?\b",
    r"\bsteps?\s*(?:(?:=|:|of|to|as|at|be|being|set\s+to)\s*)?\d+\b",
    r"\b(?:guidance(?:\s+scale)?|cfg(?:\s+scale)?)\s*(?:(?:=|:|of|to|at|as|be|being|set\s+to)\s*)?\d+(?:\.\d+)?",
    rf"\b(?:\d+|{_NUMBER_WORD_ALTS})\s+(?:images|pictures|variations|versions)\b(?:\s+of\b)?",
    r"\bnumber of images\s*(?:=|:|of|to)?\s*\d+\b",
    r"\b(?:best\s+)?power[\s-]*(?:effi|sav)\w*(?:\s+(?:mode|setting))?",
    r"\blow[\s-]*power(?:\s+mode)?\b",
    r"\benergy[\s-]*(?:effi|sav)\w*",
    r"\bbattery(?:\s+mode)?\b",
    r"\bbalanced(?:\s+mode)?\b",
    r"\b(?:best|max(?:imum)?|high|top)[\s-]*performance(?:\s+(?:mode|setting))?\b",
    r"\bfastest\b",
)
_CONNECTORS = r"(?:and|to|with|use|using|in|at|on|then|also|but)"
_LEADING_JUNK = re.compile(rf"^[\s,;:.]*(?:\b{_CONNECTORS}\b[\s,;:.]*)*", re.I)
_TRAILING_JUNK = re.compile(rf"[\s,;:.]*(?:\b{_CONNECTORS}\b[\s,;:.]*)*$", re.I)
_COMMAND_LEAD = re.compile(
    r"^(?:(?:please|can you|could you|i want you to|i'd like you to|i would like you to)\s+)?"
    r"(?:generate|create|make|draw|paint|render|produce)\s+(?:me\s+)?"
    r"(?!(?:it|this|that|them|these|those)\b)"
    r"(?:(?:(?:a|an|one)\s+)?(?:new\s+)?(?:image|picture|photo|photograph|render(?:ing)?)\s+of\s+)?",
    re.I,
)


def user_prompt(text):
    """The user's own prompt for a new image: their words minus the command and any settings
    phrases. None when the message isn't a fresh 'generate ...' request (e.g. 'make it red')."""
    stripped = text or ""
    for pattern in (*(spec["pattern"] for spec in _LOCAL_SD_MODELS.values() if spec["pattern"]), *_SETTING_PHRASES):
        stripped = re.sub(pattern, " ", stripped, flags=re.I)
    changed = stripped != (text or "")
    stripped = re.sub(r"\s{2,}", " ", stripped)
    if changed:
        stripped = _LEADING_JUNK.sub("", stripped)
    lead = _COMMAND_LEAD.match(stripped.strip())
    if not lead:
        return None
    rest = stripped.strip()[lead.end():]
    if changed:
        rest = _TRAILING_JUNK.sub("", rest)
    return rest.strip() or None


# Settings chat can't change; mentioning one gets a note instead of silence.
_UNSUPPORTED_SETTINGS = (
    (
        "Note: chat can't pick the device; the power mode decides which devices Stable Diffusion uses.",
        r"\b(on|using|with)\s+(the\s+)?(gpu|npu|cpu)\b",
    ),
    (
        "Note: chat can't use ControlNet (it needs a control image), so this is a plain text-to-image request. "
        "Use Layer > OpenVINO-AI-Plugins > Image Generation for that.",
        r"\bcontrol[\s-]*nets?\b",
    ),
)


def inpaint_model_note(action, text):
    """A note when a normal image request names an inpainting model, which can't draw a new image."""
    model = infer_inpaint_model(text) if action in ("generate_image", "img2img") else None
    if model is None:
        return None
    return (
        f"Note: {sd_model_name(model)} is an inpainting model, so it can't draw a new image. "
        "To use it, select an area first and say 'inpaint the selection with ...'."
    )


def unsupported_setting_notes(text):
    lowered = (text or "").lower()
    return [note for note, pattern in _UNSUPPORTED_SETTINGS if re.search(pattern, lowered)]


def fill_defaults(action_name, params):
    """Fill in any missing optional params with their declared defaults."""
    spec = ACTIONS.get(action_name)
    if not spec:
        return dict(params or {})
    filled = dict(params or {})
    for pname, pspec in spec["params"].items():
        if pname not in filled or filled[pname] in (None, ""):
            if "default" in pspec:
                filled[pname] = pspec["default"]
    return filled


def validate_action(action_name, params):
    """
    Check an LLM-proposed action against ACTIONS. LLM output is untrusted.
    Returns (True, cleaned_params) or (False, error_message).
    """
    spec = ACTIONS.get(action_name)
    if spec is None:
        return False, f"Unknown action '{action_name}'."
    if not isinstance(params, dict):
        return False, "Action parameters must be an object."

    params = fill_defaults(action_name, params)
    cleaned = {}
    for pname, pspec in spec["params"].items():
        value = params.get(pname)
        if value in (None, ""):
            if pspec.get("required"):
                return False, f"Missing required parameter '{pname}'."
            if "default" in pspec:
                cleaned[pname] = pspec["default"]
            continue

        ptype = pspec["type"]
        if ptype == "string":
            if not isinstance(value, str):
                return False, f"'{pname}' must be a string."
            value = value.strip()
            if len(value) > MAX_USER_PROMPT_CHARS:
                return False, f"'{pname}' is longer than {MAX_USER_PROMPT_CHARS} characters."
            if "enum" in pspec:
                value = value.lower()
        elif ptype == "integer":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
                return False, f"'{pname}' must be an integer."
            value = int(value)
        elif ptype == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False, f"'{pname}' must be a number."
            value = float(value)

        if "enum" in pspec and value not in pspec["enum"] and not (pname == "model" and value in _LOCAL_SD_MODELS):
            return False, f"'{pname}' must be one of {pspec['enum']}."
        if "minimum" in pspec and value < pspec["minimum"]:
            return False, f"'{pname}' must be >= {pspec['minimum']}."
        if "maximum" in pspec and value > pspec["maximum"]:
            return False, f"'{pname}' must be <= {pspec['maximum']}."
        cleaned[pname] = value
    return True, cleaned


def describe_repo_install(details):
    """Confirmation card text for a Hugging Face repo that was inspected before asking."""
    facts = [f"{details.get('class_name') or 'OpenVINO'} image model", details.get("size_text") or "unknown size"]
    facts.append(f"license {details['license']}" if details.get("license") else "license not stated")
    if details.get("free_text"):
        facts.append(f"{details['free_text']} free on disk")
    text = f"Download and install {details['repo']} from Hugging Face ({', '.join(facts)})"
    if details.get("large"):
        text += f". LARGE DOWNLOAD: about {details.get('size_text')}, so check your disk space and time before confirming"
    return text


def describe_action(action_name, params):
    """Human-readable summary built from validated params, not from LLM free text."""
    if action_name == "install_model":
        details = params.get("inspect")
        if isinstance(details, dict) and details.get("repo"):
            return describe_repo_install(details)
        if re.search(_GIGAGAN_ALIAS, str(params.get("model", "")).lower()):
            return f"Download and install {GIGAGAN_NAME} ({GIGAGAN_DOWNLOAD_TEXT}; needs the aura-sr package)"
        return f"Download and install the model \"{params.get('model', '')}\""
    if action_name == "generate_image":
        text = f"Generate a new image: \"{params.get('prompt', '')}\""
    elif action_name == "img2img":
        text = f"Transform the target layer (strength {params.get('strength')}): \"{params.get('prompt', '')}\""
    elif action_name == "inpaint":
        text = (
            f"Inpaint the selected area (the selection is the mask, strength "
            f"{params.get('strength', 1.0):g}): \"{params.get('prompt', '')}\""
        )
        if params.get("inpaint_model"):
            text += f" with {sd_model_name(params['inpaint_model'])}"
    elif action_name == "super_resolution":
        text = f"Super resolution x{params.get('scale')} with {params.get('sr_model', CHAT_SR_MODEL)}"
        if params.get("sr_model") == "gigagan" and params.get("scale") != 4:
            text += " (GigaGAN works at 4x, then the result is scaled to the size you asked for)"
        if params.get("device"):
            text += f" on {params['device'].upper()}"
    elif action_name == "segment":
        model = params.get("seg_model")
        text = "Segment the image" + (f" with {SEG_MODELS[model]['name']}" if model in SEG_MODELS else "")
        text += " (the selection or selected paths if there are any, otherwise everything)"
        if params.get("output") == "layer":
            text += " as a cutout layer"
        if params.get("device"):
            text += f" on {params['device'].upper()}"
    else:
        text = action_name
    if params.get("negative_prompt"):
        text += f", avoiding \"{params['negative_prompt']}\""
    settings = []
    if params.get("num_images", 1) > 1:
        settings.append(f"{params['num_images']} images")
    if params.get("steps") is not None:
        settings.append(f"{params['steps']} steps")
    if params.get("guidance") is not None:
        settings.append(f"guidance {params['guidance']:g}")
    if params.get("seed") is not None:
        settings.append(f"seed {params['seed']}")
    if params.get("width") and params.get("height"):
        settings.append(f"{params['width']}x{params['height']}")
    if settings:
        text += ", " + ", ".join(settings)
    if params.get("model"):
        text += f" with {sd_model_name(params['model'])}"
    if params.get("power_mode"):
        text += f" [{params['power_mode']}]"
    return text


def _json_schema_property(pspec):
    prop = {"type": pspec["type"]}
    for key in ("enum", "minimum", "maximum"):
        if key in pspec:
            prop[key] = pspec[key]
    if pspec["type"] == "string" and "enum" not in pspec:
        prop["maxLength"] = MAX_PROMPT_CHARS
    return prop


def build_local_json_schema():
    """JSON schema for openvino_genai structured output: one action object or a reply."""
    variants = []
    for name, spec in ACTIONS.items():
        properties = {pname: _json_schema_property(p) for pname, p in spec["params"].items()}
        required = [pname for pname, p in spec["params"].items() if p.get("required")]
        variants.append(
            {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": [name]},
                    "params": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": False,
                    },
                },
                "required": ["action", "params"],
                "additionalProperties": False,
            }
        )
    variants.append(
        {
            "type": "object",
            "properties": {"reply": {"type": "string"}},
            "required": ["reply"],
            "additionalProperties": False,
        }
    )
    return json.dumps({"anyOf": variants})
