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

POWER_MODES = ["best performance", "balanced", "best power efficiency"]
MAX_PROMPT_CHARS = 1000

# Text-to-image SD models chat can drive. Ids, names and install_subdir mirror
# g_supported_model_map in model_manager.py (kept in sync by a unit test), which
# can't be imported here because it pulls in openvino/huggingface_hub.
# "aliases" are checked in table order, so more specific patterns come first.
SD_MODELS = {
    "sdxl_turbo_square": {
        "name": "Stable Diffusion XL Turbo [Square] [FP16]",
        "subdir": ["stable-diffusion-ov", "stable-diffusion-xl", "square_turbo"],
        "family": "sdxl",
        "aliases": r"sdxl[\s_-]*turbo|\bxl[\s_-]*turbo",
    },
    "sdxl_base_1.0_square": {
        "name": "Stable Diffusion XL Base 1.0 [Square] [FP16]",
        "subdir": ["stable-diffusion-ov", "stable-diffusion-xl", "square_base"],
        "family": "sdxl",
        "aliases": r"\bsdxl\b|stable[\s-]*diffusion[\s_-]*xl\b",
        "specific": r"\bbase\b|1\.0",
    },
    "sd_3.5_med_turbo_square": {
        "name": "Stable Diffusion 3.5 Medium Turbo [Square]",
        "subdir": ["stable-diffusion-ov", "stable-diffusion-3.5-medium", "square_turbo"],
        "family": "sd3",
        "aliases": r"\b(sd|stable[\s-]*diffusion)[\s_-]*3\.5\b",
    },
    "sd_3.0_med_diffuser_square": {
        "name": "Stable Diffusion 3.0 Medium Diffusers [Square]",
        "subdir": ["stable-diffusion-ov", "stable-diffusion-3.0-medium", "square_diffusers"],
        "family": "sd3",
        "aliases": r"\b(sd|stable[\s-]*diffusion)[\s_-]*3(\.0)?\b",
    },
    "sd_1.5_square_lcm": {
        "name": "Stable Diffusion 1.5 LCM [Square] [FP16]",
        "subdir": ["stable-diffusion-ov", "stable-diffusion-1.5", "square_lcm"],
        "family": "sd15",
        "aliases": r"\blcm\b|latent[\s-]*consistency",
    },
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


def infer_sd_model(text):
    """SD model id the user explicitly named in `text`, or None."""
    lowered = (text or "").lower()
    for model_id, spec in SD_MODELS.items():
        if re.search(spec["aliases"], lowered):
            return model_id
    return None


def names_model_exactly(model_id, text):
    """False when `text` only used a generic alias (e.g. 'sdxl' for SDXL Base), so a fallback isn't a surprise."""
    specific = SD_MODELS.get(model_id, {}).get("specific")
    return specific is None or bool(re.search(specific, (text or "").lower()))


def installed_sd_models(weight_path):
    """Same rule as ModelManager.is_model_installed: install dir with install_info.json."""
    return [
        model_id
        for model_id, spec in SD_MODELS.items()
        if os.path.isfile(os.path.join(weight_path, *spec["subdir"], "install_info.json"))
    ]


def resolve_sd_model(requested, installed):
    """Returns (model_id, note) or (None, error) for a requested model given installed ids."""
    if requested in installed:
        return requested, ""
    wanted = SD_MODELS.get(requested, {}).get("name", requested)
    family = SD_MODELS.get(requested, {}).get("family")
    for model_id in installed:
        if family and SD_MODELS[model_id]["family"] == family:
            return model_id, f" ({wanted} isn't installed, so {SD_MODELS[model_id]['name']} was used.)"
    have = ", ".join(SD_MODELS[m]["name"] for m in installed) or "none"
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
CHAT_SEG_MODEL = "deeplabv3"
_SEG_MODEL_FILES = {
    CHAT_SEG_MODEL: "deeplabv3",
    "sseg-adas-0001": "semantic-segmentation-adas-0001",
}


def infer_seg_model(text):
    lowered = (text or "").lower()
    if re.search(r"\b(?:sseg-adas-0001|semantic-segmentation-adas-0001)\b", lowered):
        return "sseg-adas-0001"
    if re.search(r"\bdeeplab[\s_-]*v3\b", lowered):
        return CHAT_SEG_MODEL
    return None
# sr_1032 is not offered: superresolution_ov.py runs the 1033 weights for it.
CHAT_SR_MODELS = (CHAT_SR_MODEL, "esrgan")
_SR_MODEL_ALIASES = {"esrgan": r"\b(?:real[\s-]*)?esrgan\b", "sr_1033": r"\bsr[\s_-]*1033\b"}


def infer_sr_model(text):
    """Super Resolution model the user explicitly named, or None."""
    lowered = (text or "").lower()
    return next((m for m, alias in _SR_MODEL_ALIASES.items() if re.search(alias, lowered)), None)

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

SD_TURBO_MODELS = ("sdxl_turbo_square", "sd_3.5_med_turbo_square")


def sd_default_settings(model):
    """(steps, guidance) the Stable Diffusion plugin defaults to for `model`."""
    return {
        "sd_1.5_square_lcm": (4, 7.5),
        "sdxl_turbo_square": (2, 0.1),
        "sd_3.5_med_turbo_square": (6, 0.8),
    }.get(model, (20, 7.5))


def sd_ignores_negative_prompt(model):
    """Mirrors stable_diffusion_ov_server.py, which passes no negative prompt to these models."""
    return model == "sd_1.5_square_lcm" or "sdxl" in model or model == "sd_3.5_med_turbo_square"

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
        },
    },
    "segment": {
        "description": (
            "Run semantic segmentation on the currently active layer and "
            "overlay the detected regions."
        ),
        "params": {
            "seg_model": {
                "type": "string",
                "required": False,
                "default": CHAT_SEG_MODEL,
                "enum": list(_SEG_MODEL_FILES),
                "description": "Only set if the user names a semantic segmentation model.",
            },
            "object_hint": {
                "type": "string",
                "required": False,
                "default": "",
                "description": "Optional hint of what the user wants segmented.",
            },
        },
    },
}


def build_system_prompt(context=""):
    """System prompt used to constrain the *local* GenAI LLM to strict JSON output."""
    lines = [
        "You are an assistant embedded in a GIMP image-editing plugin.",
        "The user will describe, in natural language, something they want to do to "
        "their image. You must decide whether it maps to one of the following "
        "actions, and reply with ONLY a single JSON object (no prose, no markdown "
        "fences) describing your decision.",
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
_ACTION_WORDS = {
    "generate_image": r"\b(generate|draw|paint|render|imagine)\b|\bcreate\s+(an?\s+)?(new\s+)?(image|picture|photo|art|illustration)\b",
    "super_resolution": r"\bup[\s-]?scal|\bupsampl|super[\s-]*resolution|\benlarge\b|\bhigher[\s-]*res|\benhance\s+(the\s+)?(image\s+)?resolution",
    "segment": r"\bsegment",
}
_ACTION_FAMILY = {
    "generate_image": "generate_image",
    "img2img": "generate_image",
    "super_resolution": "super_resolution",
    "segment": "segment",
}


def detect_conflict(action, text):
    """Action the user's words clearly ask for when it differs from the proposed `action`, else None."""
    lowered = (text or "").lower()
    hits = [name for name, pattern in _ACTION_WORDS.items() if re.search(pattern, lowered)]
    if not hits or _ACTION_FAMILY.get(action) in hits:
        return None
    return hits[0]


_QUESTION = r"^\s*(what|which|how|who|why|when|where|can you|could you|do you|does|is|are)\b|\?\s*$"


def is_help_question(text):
    """A question that names no action (e.g. 'what can you do?'); it should get a reply, not an action."""
    lowered = (text or "").lower()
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


_MODELS_WORD = r"\bmodels?\b"
_MODELS_ASKING = r"\b(which|what|list|show|installed|available|have|loaded|using)\b"
_NOT_SD_MODELS = r"\b(llm|chat\s+model|qwen|phi)\b"
_SR_MODEL_TOPIC = r"\b(?:super[\s-]*resolution|up[\s-]?scaling)\b"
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


def installed_sr_models(weight_path):
    directory = os.path.join(weight_path, "superresolution-ov")
    return [
        model for model, stem in _SR_MODEL_FILES.items()
        if all(os.path.isfile(os.path.join(directory, stem + ext)) for ext in (".xml", ".bin"))
    ]


def _sr_choice_text(installed):
    usable = [m for m in CHAT_SR_MODELS if m in installed]
    if not usable:
        return f"AI Chat can't upscale until {' or '.join(CHAT_SR_MODELS)} is installed."
    names = ", ".join(f"{m} (default)" if m == CHAT_SR_MODEL else m for m in usable)
    text = f"AI Chat can upscale with: {names}."
    if len(usable) > 1:
        text += " Name one to switch, e.g. 'upscale 2x with esrgan'."
    return text


def installed_seg_models(weight_path):
    directory = os.path.join(weight_path, "semseg-ov")
    return [
        model for model, stem in _SEG_MODEL_FILES.items()
        if all(os.path.isfile(os.path.join(directory, stem + ext)) for ext in (".xml", ".bin"))
    ]


def installed_models_context(weight_path):
    """Installed-model facts for the chat model's system prompt; empty when the weights folder is unknown."""
    if not weight_path:
        return ""
    sd = ", ".join(SD_MODELS[m]["name"] for m in installed_sd_models(weight_path)) or "none"
    installed_sr = installed_sr_models(weight_path)
    sr = ", ".join(installed_sr) or "none"
    return (
        "Models installed on this computer (answer questions about installed models from this list only):\n"
        f"- Stable Diffusion: {sd}\n"
        f"- Super Resolution: {sr}. {_sr_choice_text(installed_sr)}\n"
        f"- Semantic Segmentation: {', '.join(installed_seg_models(weight_path)) or 'none'}. "
        f"Default: {CHAT_SEG_MODEL}. To choose another installed model, name it in a segmentation request."
    )


def format_super_resolution_models(weight_path):
    installed = installed_sr_models(weight_path)
    if not installed:
        return "No Super Resolution models are installed."
    lines = ["Installed Super Resolution models:"]
    lines.extend(f"- {model}" for model in installed)
    lines.append(_sr_choice_text(installed))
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


def format_installed_models(installed, loaded=None, power_mode_ids=()):
    """Plain-text answer listing the installed SD model ids (`loaded` and `power_mode_ids` are model ids)."""
    if not installed:
        return (
            "No Stable Diffusion models are installed yet. "
            "Install one from the Stable Diffusion plugin's Model button."
        )
    lines = ["Installed Stable Diffusion models:"]
    for model_id in installed:
        tags = []
        if model_id == loaded:
            tags.append("loaded")
        if model_id in power_mode_ids:
            tags.append("power modes")
        lines.append(f"- {SD_MODELS[model_id]['name']}" + (f" ({', '.join(tags)})" if tags else ""))
    if loaded not in installed:
        lines.append("None is loaded right now; one loads on your next image request.")
    lines.append("Name one in a request to use it, e.g. 'generate a castle with sdxl turbo'.")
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
    for pattern in _SETTING_PHRASES:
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
            if len(value) > MAX_PROMPT_CHARS:
                return False, f"'{pname}' is longer than {MAX_PROMPT_CHARS} characters."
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

        if "enum" in pspec and value not in pspec["enum"]:
            return False, f"'{pname}' must be one of {pspec['enum']}."
        if "minimum" in pspec and value < pspec["minimum"]:
            return False, f"'{pname}' must be >= {pspec['minimum']}."
        if "maximum" in pspec and value > pspec["maximum"]:
            return False, f"'{pname}' must be <= {pspec['maximum']}."
        cleaned[pname] = value
    return True, cleaned


def describe_action(action_name, params):
    """Human-readable summary built from validated params, not from LLM free text."""
    if action_name == "generate_image":
        text = f"Generate a new image: \"{params.get('prompt', '')}\""
    elif action_name == "img2img":
        text = f"Transform the target layer (strength {params.get('strength')}): \"{params.get('prompt', '')}\""
    elif action_name == "super_resolution":
        text = f"Super resolution x{params.get('scale')} with {params.get('sr_model', CHAT_SR_MODEL)}"
    elif action_name == "segment":
        text = f"Semantic segmentation with {params.get('seg_model', CHAT_SEG_MODEL)}"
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
    if settings:
        text += ", " + ", ".join(settings)
    if params.get("model"):
        text += f" with {SD_MODELS.get(params['model'], {}).get('name', params['model'])}"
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
