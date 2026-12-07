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

# Each action maps to one of the existing plugins/pipelines in this repo.
# "params" describes the JSON object the LLM should emit for that action.
ACTIONS = {
    "generate_image": {
        "description": (
            "Generate a brand new image from a text prompt using the "
            "currently loaded Stable Diffusion model."
        ),
        "params": {
            "prompt": {
                "type": "string",
                "required": True,
                "description": "What to draw/generate, e.g. 'a blue car'.",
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
        },
    },
    "img2img": {
        "description": (
            "Transform the currently active layer using Stable Diffusion "
            "img2img, guided by a text prompt."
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
        },
    },
    "segment": {
        "description": (
            "Run semantic segmentation on the currently active layer and "
            "overlay the detected regions."
        ),
        "params": {
            "object_hint": {
                "type": "string",
                "required": False,
                "default": "",
                "description": "Optional hint of what the user wants segmented.",
            },
        },
    },
}


def build_system_prompt():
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
    ("best power efficiency", r"power[\s-]*(efficien|sav)|low[\s-]*power|energy[\s-]*(efficien|sav)|battery|\beco\b|\befficien"),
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


def infer_scale(text):
    """Upscale factor 1-4 stated as '2x', 'x4' or '3 times', else None."""
    match = re.search(r"\b([1-4])\s*x\b|\bx\s*([1-4])\b|\b([1-4])\s*times\b", (text or "").lower())
    return int(next(g for g in match.groups() if g)) if match else None


# Settings the plugins have but chat can't set yet; mentioning one gets a note instead of silence.
_UNSUPPORTED_SETTINGS = (
    ("inference steps", r"\b\d+\s*(inference\s+)?steps?\b|\binference\s+steps?\b|\bsteps?\s*(=|:|of|to)?\s*\d+\b"),
    ("guidance scale", r"\bguidance\b|\bcfg\b"),
    ("seed", r"\bseed\b"),
    ("number of images", r"\b(\d+|two|three|four|five)\s+(images|pictures|variations|versions)\b|\bnumber of images\b"),
    ("device", r"\b(on|using|with)\s+(the\s+)?(gpu|npu|cpu)\b"),
)


def unsupported_setting_notes(text):
    lowered = (text or "").lower()
    return [
        f"Note: chat can't set {label} yet, so the default is used."
        for label, pattern in _UNSUPPORTED_SETTINGS
        if re.search(pattern, lowered)
    ]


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
        text = f"Super resolution x{params.get('scale')}"
    elif action_name == "segment":
        text = "Semantic segmentation"
    else:
        text = action_name
    if params.get("negative_prompt"):
        text += f", avoiding \"{params['negative_prompt']}\""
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
