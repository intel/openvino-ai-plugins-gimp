#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Which models suit this computer: AI Chat answers "which models will run well on my PC?" from here.

The advice matches a table of each model's needs (estimated peak memory, the devices it can use, how it
does on a CPU) against this computer's hardware. The table is an estimate, not a measurement.

The GIMP side imports this module for the table and the advice text. Reading the hardware needs
OpenVINO, which only the plug-ins' Python environment has, so the GIMP side runs this file as a script:

    <gimpenv3 python> model_advice.py      prints this computer's hardware as JSON
"""
import json
import re
import sys

# Memory left for the operating system, GIMP and the image when a model runs from system memory.
RESERVED_GB = 4.0
# A model that needs more than this share of the memory it runs from leaves little for anything else.
TIGHT_SHARE = 0.75

# CPU speed, for models that end up on the CPU.
CPU_OK = "ok"  # fine on a CPU
CPU_SLOW = "slow"  # works, but takes a while
CPU_VERY_SLOW = "very slow"  # minutes per image; not worth it

KINDS = ("image", "inpainting", "super_resolution", "segmentation", "chat")
KIND_TITLES = {
    "image": "Image generation",
    "inpainting": "Inpainting",
    "super_resolution": "Super resolution",
    "segmentation": "Image segmentation",
    "chat": "Chat models (for AI Chat itself)",
}

# Estimated peak memory in GB while running, from the size of the converted weights plus working memory.
# "npu": the oldest NPU generation ("3720", "4000", "5000") whose power modes can run the image model, or None.
# It follows the Image Generation plugin's rules (genai_models.json and model_manager.py); the advice only uses
# the NPU for image models. "npu_only": the model runs only on an NPU. "names" are extra ways people refer to it.
REQUIREMENTS = {
    # -- image generation (ids as in chat_actions_schema.SD_MODELS)
    "sd_1.5_square": dict(kind="image", name="Stable Diffusion 1.5 [FP16]", memory_gb=4, cpu=CPU_SLOW, npu="3720"),
    "sd_1.5_square_int8": dict(kind="image", name="Stable Diffusion 1.5 [INT8]", memory_gb=3.5, cpu=CPU_SLOW, npu="3720"),
    "sd_1.5_square_fp8": dict(
        kind="image", name="Stable Diffusion 1.5 [FP8]", memory_gb=3.5, cpu=CPU_SLOW, npu="5000", npu_only=True
    ),
    "sd_1.5_square_lcm": dict(kind="image", name="Stable Diffusion 1.5 LCM", memory_gb=4, cpu=CPU_OK, npu="3720"),
    "sdxl_turbo_square": dict(kind="image", name="Stable Diffusion XL Turbo", memory_gb=10, cpu=CPU_SLOW, npu="4000"),
    "sdxl_base_1.0_square": dict(
        kind="image", name="Stable Diffusion XL Base 1.0", memory_gb=10, cpu=CPU_VERY_SLOW, npu="4000"
    ),
    "sd_3.5_med_turbo_square": dict(
        kind="image", name="Stable Diffusion 3.5 Medium Turbo", memory_gb=12, cpu=CPU_SLOW, npu="4000"
    ),
    "sd_3.0_med_diffuser_square": dict(
        kind="image", name="Stable Diffusion 3.0 Medium", memory_gb=14, cpu=CPU_VERY_SLOW, npu="4000"
    ),
    "flux_1_schnell_int4": dict(kind="image", name="FLUX.1 Schnell [INT4]", memory_gb=12, cpu=CPU_VERY_SLOW, npu=None),
    "flux_2_klein_4b": dict(kind="image", name="FLUX.2 Klein 4B", memory_gb=18, cpu=CPU_VERY_SLOW, npu="5000"),
    "qwen_image": dict(kind="image", name="Qwen-Image [INT4]", memory_gb=18, cpu=CPU_VERY_SLOW, npu=None),
    "qwen_image_2_1": dict(kind="image", name="Qwen-Image-2.1 [INT4]", memory_gb=17, cpu=CPU_VERY_SLOW, npu=None),
    "z_image_turbo": dict(kind="image", name="Z-Image-Turbo", memory_gb=22, cpu=CPU_VERY_SLOW, npu=None),
    # -- inpainting
    "sd_1.5_inpainting": dict(kind="inpainting", name="Stable Diffusion 1.5 Inpainting", memory_gb=4, cpu=CPU_SLOW, npu=None),
    "sdxl_inpainting": dict(kind="inpainting", name="Stable Diffusion XL Inpainting", memory_gb=10, cpu=CPU_VERY_SLOW, npu=None),
    "flux_1_fill_dev": dict(kind="inpainting", name="FLUX.1 Fill [INT4]", memory_gb=13, cpu=CPU_VERY_SLOW, npu=None),
    # -- super resolution (ids as in superresolution_ov)
    "sr_1033": dict(kind="super_resolution", name="sr_1033", memory_gb=0.5, cpu=CPU_OK, npu=None),
    "sr_1032": dict(kind="super_resolution", name="sr_1032", memory_gb=0.5, cpu=CPU_OK, npu=None),
    "esrgan": dict(kind="super_resolution", name="ESRGAN", memory_gb=1, cpu=CPU_OK, npu=None),
    "gigagan": dict(kind="super_resolution", name="GigaGAN (AuraSR-v2)", memory_gb=3, cpu=CPU_SLOW, npu=None),
    # -- segmentation (ids as in sam_models.json)
    "slimsam-77": dict(kind="segmentation", name="SlimSAM-77", memory_gb=0.5, cpu=CPU_OK, npu=None),
    "sam2.1-hiera-tiny": dict(kind="segmentation", name="SAM 2.1 Hiera-Tiny", memory_gb=0.5, cpu=CPU_OK, npu=None),
    "sam2.1-hiera-small": dict(kind="segmentation", name="SAM 2.1 Hiera-Small", memory_gb=0.7, cpu=CPU_OK, npu=None),
    "sam2.1-hiera-base-plus": dict(kind="segmentation", name="SAM 2.1 Hiera-Base+", memory_gb=1.2, cpu=CPU_OK, npu=None),
    "sam-vit-base": dict(kind="segmentation", name="SAM ViT-Base", memory_gb=1.5, cpu=CPU_OK, npu=None),
    "sam2.1-hiera-large": dict(kind="segmentation", name="SAM 2.1 Hiera-Large", memory_gb=2.5, cpu=CPU_SLOW, npu=None),
    "sam-vit-large": dict(kind="segmentation", name="SAM ViT-Large", memory_gb=2.5, cpu=CPU_SLOW, npu=None),
    "sam-vit-huge": dict(kind="segmentation", name="SAM ViT-Huge", memory_gb=4, cpu=CPU_SLOW, npu=None),
    # -- chat models (ids as in llm_model_manager.LLM_PRESETS)
    "qwen2.5-1.5b-instruct-int4": dict(kind="chat", name="Qwen2.5 1.5B Instruct", memory_gb=2, cpu=CPU_OK, npu=None),
}

# How people name a model in a question, beyond its id and name. The longest match wins.
_ALIASES = {
    "sd_1.5_square": r"\b(?:sd|stable[\s-]*diffusion)[\s_-]*1\.?5\b",
    "sd_1.5_square_lcm": r"\blcm\b",
    "sdxl_turbo_square": r"\bsdxl[\s_-]*turbo\b",
    "sdxl_base_1.0_square": r"\bsdxl(?:[\s_-]*base)?\b",
    "sd_3.5_med_turbo_square": r"\b(?:sd|stable[\s-]*diffusion)[\s_-]*3\.5\b",
    "sd_3.0_med_diffuser_square": r"\b(?:sd|stable[\s-]*diffusion)[\s_-]*3(?:\.0)?\b(?!\.5)",
    "flux_1_schnell_int4": r"\bflux(?:\.?1)?(?:[\s_-]*schnell)?\b",
    "flux_2_klein_4b": r"\bflux[\s_.-]*2\b|\bklein\b",
    "qwen_image": r"\bqwen[\s_-]*image\b",
    "qwen_image_2_1": r"\bqwen[\s_-]*image[\s_-]*2(?:\.1)?\b",
    "z_image_turbo": r"\bz[\s_-]*image\b",
    "sd_1.5_inpainting": r"\b(?:sd|stable[\s-]*diffusion)[\s_-]*1\.?5[\s_-]*inpaint",
    "sdxl_inpainting": r"\bsdxl[\s_-]*inpaint",
    "flux_1_fill_dev": r"\bflux(?:\.?1)?[\s_-]*fill\b",
    "esrgan": r"\besrgan\b",
    "gigagan": r"\bgiga[\s_-]*gan\b|\baura[\s_-]*sr\b",
    "slimsam-77": r"\bslim[\s_-]*sam\b",
    "sam-vit-base": r"\b(?:sam[\s_-]*)?vit[\s_-]*base\b",
    "sam-vit-large": r"\b(?:sam[\s_-]*)?vit[\s_-]*large\b",
    "sam-vit-huge": r"\b(?:sam[\s_-]*)?vit[\s_-]*huge\b",
    "sam2.1-hiera-tiny": r"\b(?:sam[\s_-]*2(?:\.1)?[\s_-]*)?hiera[\s_-]*tiny\b",
    "sam2.1-hiera-small": r"\b(?:sam[\s_-]*2(?:\.1)?[\s_-]*)?hiera[\s_-]*small\b",
    "sam2.1-hiera-base-plus": r"\b(?:sam[\s_-]*2(?:\.1)?[\s_-]*)?hiera[\s_-]*base[\s_-]*(?:\+|plus)",
    "sam2.1-hiera-large": r"\b(?:sam[\s_-]*2(?:\.1)?[\s_-]*)?hiera[\s_-]*large\b",
    "qwen2.5-1.5b-instruct-int4": r"\bqwen[\s_-]*2\.5\b",
}

# -- recognising the question --------------------------------------------------------------------------
_MACHINE = r"(?:machine|computer|pc|laptop|desktop|hardware|system|device|setup|rig|cpu|gpu|npu|graphics(?:\s+card)?)"
_THIS_MACHINE = rf"\b(?:my|this|our|the)\s+(?:\w+\s+)?{_MACHINE}\b|\b(?:here|locally)\b"
_SUITS = r"\b(?:run|runs|running|suit|suits|suited|work|works|handle|fit|fits|best|good|fast|recommend|recommended|support|supports|capable)\b"
_YES_NO = r"^\s*(?:will|would|can|could|does|do|is|are|should)\b"
_HARDWARE_QUESTIONS = (
    # "which models suit my PC?", "what models will run well on this laptop?", "what can my computer run?"
    rf"^\s*(?:please\s+)?(?:which|what)\b.*(?:(?:{_SUITS}).*(?:{_THIS_MACHINE})|(?:{_THIS_MACHINE}).*(?:{_SUITS}))",
    # "will flux run on my machine?", "can my laptop handle sdxl?", "is my pc good enough for qwen image?"
    rf"{_YES_NO}.*(?:(?:{_SUITS}).*(?:{_THIS_MACHINE})|(?:{_THIS_MACHINE}).*(?:{_SUITS}))",
    # "recommend models for my hardware", "suggest a model for this pc"
    rf"\b(?:recommend|suggest)\w*\b.*(?:\bmodels?\b.*(?:{_THIS_MACHINE})|(?:{_THIS_MACHINE}).*\bmodels?\b)",
    # "what hardware do I have?", "what are my specs?"
    r"^\s*what(?:'s|\s+is|\s+are)?\s+(?:my|this)\s+(?:hardware|specs?|machine|computer|pc|system)\b",
    r"^\s*what\s+hardware\b",
)
# A request with a device in it ("can you upscale this on my GPU?") asks for an action, not for advice.
_REQUEST = r"^\s*(?:please\s+)?(?:can|could|would|will)\s+you\b"
_DOING = (
    r"\b(?:generate|draw|paint|create|make|render|upscale|enlarge|segment|select|cut|inpaint|redraw|restyle|"
    r"install|download|remove|delete|switch|set|change)\b"
)


def is_hardware_question(text):
    """Whether `text` asks which models suit this computer, or what its hardware is."""
    lowered = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if re.search(_REQUEST, lowered) or not any(re.search(p, lowered) for p in _HARDWARE_QUESTIONS):
        return False
    # "can I upscale on my gpu?" is a request too; "which upscaling models run well on my gpu?" is a question.
    return not re.search(_DOING, lowered) or bool(re.search(r"^\s*(?:which|what)\b|\b(?:recommend|suggest)", lowered))


def models_named(text):
    """The models `text` names, in table order. The longest match wins where names overlap ('flux fill')."""
    lowered = (text or "").lower()
    spans = []
    for model_id, req in REQUIREMENTS.items():
        patterns = [re.escape(model_id), re.escape(req["name"].lower())]
        if model_id in _ALIASES:
            patterns.append(_ALIASES[model_id])
        for pattern in patterns:
            for found in re.finditer(pattern, lowered):
                spans.append((found.start(), found.end(), model_id))
    named = set()
    for start, end, model_id in spans:
        # Skip a match inside a longer match of another model ("flux" inside "flux fill").
        if not any(s <= start and end <= e and (e - s) > (end - start) and m != model_id for s, e, m in spans):
            named.add(model_id)
    return [model_id for model_id in REQUIREMENTS if model_id in named]


def kinds_asked(text):
    """Kinds of model the question is limited to ('which upscaling models suit my pc?'), or all kinds."""
    lowered = (text or "").lower()
    kinds = []
    if re.search(r"\binpaint", lowered):
        kinds.append("inpainting")
    if re.search(r"\b(?:image[\s-]*generation|generat\w*|stable[\s-]*diffusion|text[\s-]*to[\s-]*image|sd)\b", lowered):
        kinds.append("image")
    if re.search(r"\b(?:super[\s-]*resolution|upscal\w*)\b", lowered):
        kinds.append("super_resolution")
    if re.search(r"\b(?:segment\w*|sam)\b", lowered):
        kinds.append("segmentation")
    if re.search(r"\b(?:chat|llm|language)\b", lowered):
        kinds.append("chat")
    return kinds or list(KINDS)


# -- the hardware ----------------------------------------------------------------------------------------
def detect_hardware():
    """This computer's CPU, memory, GPUs and NPU, from OpenVINO. Needs the plug-ins' Python environment."""
    import openvino as ov
    import psutil

    core = ov.Core()
    info = {"ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "cpu": "", "gpus": [], "npu": None}
    for device in core.available_devices:
        try:
            name = core.get_property(device, "FULL_DEVICE_NAME")
        except Exception:
            name = device
        if device == "CPU":
            info["cpu"] = name
        elif device.startswith("GPU"):
            gpu = {"device": device, "name": name, "discrete": False, "memory_gb": None}
            try:
                gpu["discrete"] = str(core.get_property(device, "DEVICE_TYPE")).upper().endswith("DISCRETE")
            except Exception:
                pass
            try:
                gpu["memory_gb"] = round(core.get_property(device, "GPU_DEVICE_TOTAL_MEM_SIZE") / 2**30, 1)
            except Exception:
                pass
            info["gpus"].append(gpu)
        elif device == "NPU":
            npu = {"name": name, "arch": None}
            try:
                arch = str(core.get_property("NPU", "DEVICE_ARCHITECTURE"))
                found = re.search(r"\d{4}", arch)
                npu["arch"] = found.group() if found else None
            except Exception:
                pass
            info["npu"] = npu
    return info


def _arch_at_least(arch, minimum):
    try:
        return int(arch, 16) >= int(minimum, 16)
    except (TypeError, ValueError):
        return False


def can_use_npu(model_id, hardware):
    req = REQUIREMENTS[model_id]
    npu = hardware.get("npu")
    return bool(npu and req.get("npu") and _arch_at_least(npu.get("arch"), req["npu"]))


# -- the advice ------------------------------------------------------------------------------------------
GOOD, LIMITED, NO = "good", "limited", "no"
VERDICT_TITLES = {GOOD: "Good fit", LIMITED: "Will run, with limits", NO: "Not recommended"}


def assess(model_id, hardware):
    """(verdict, device, reason) for running `model_id` on `hardware`: where it runs best, and for a model that is
    not a good fit, why."""
    req = REQUIREMENTS[model_id]
    need = req["memory_gb"]
    ram = hardware.get("ram_gb") or 0
    usable = max(ram - RESERVED_GB, 0)
    gpus = sorted(hardware.get("gpus", []), key=lambda g: (not g["discrete"], -(g["memory_gb"] or 0)))
    npu_ok = can_use_npu(model_id, hardware)

    if req.get("npu_only"):
        if npu_ok:
            return GOOD, "NPU", ""
        if hardware.get("npu"):
            return NO, None, f"needs an NPU of generation {req['npu']} or newer; this one is {hardware['npu'].get('arch') or 'older'}"
        return NO, None, "runs only on an Intel NPU, which this computer doesn't have"
    if need > usable and not any(g["discrete"] and (g["memory_gb"] or 0) >= need for g in gpus):
        if need > ram:
            return NO, None, f"needs about {_gb(need)} of memory; this computer has {_gb(ram)}"
        return NO, None, f"needs about {_gb(need)} of memory, which leaves too little of the {_gb(ram)} for the system"
    if req["kind"] == "chat" and req["cpu"] == CPU_OK:
        # The chat model runs alongside the image models; on the CPU it leaves the GPU to them.
        return GOOD, "CPU", ""

    for gpu in gpus:
        if gpu["discrete"]:
            vram = gpu["memory_gb"] or 0
            if need <= vram * 0.9:
                return GOOD, gpu["device"], ""
            continue  # too big for this card; try an integrated GPU or the CPU
        # An integrated GPU shares system memory with everything else.
        shared = min(usable, gpu["memory_gb"] or usable)
        if need <= shared * TIGHT_SHARE:
            return GOOD, gpu["device"], ""
        return LIMITED, gpu["device"], f"uses most of the {_gb(ram)} of memory; close other programs while it runs"

    if npu_ok and req["kind"] == "image":
        return LIMITED, "NPU", "no GPU here; the NPU runs it, more slowly than a GPU would"
    if req["cpu"] == CPU_OK:
        return GOOD, "CPU", ""
    if req["cpu"] == CPU_SLOW:
        return LIMITED, "CPU", "no GPU here, and it is slow on the CPU"
    return NO, None, "no GPU here, and on the CPU it takes minutes per image"


def _gb(value):
    return f"{value:g} GB"


def device_label(device, hardware):
    """'the GPU', or with several GPUs the one meant: 'the Intel Arc A770M (GPU.1)'."""
    gpus = hardware.get("gpus", [])
    if device and device.startswith("GPU") and len(gpus) > 1:
        name = next((g["name"] for g in gpus if g["device"] == device), device)
        return f"the {name} ({device})"
    return f"the {device}"


def describe_hardware(hardware):
    parts = [f"{hardware.get('cpu') or 'CPU'} with {_gb(hardware.get('ram_gb') or 0)} of memory"]
    for gpu in hardware.get("gpus", []):
        if gpu["discrete"]:
            memory = f" with {_gb(gpu['memory_gb'])} of its own memory" if gpu["memory_gb"] else ""
            parts.append(f"{gpu['name']} (discrete GPU{memory})")
        else:
            parts.append(f"{gpu['name']} (integrated GPU, shares system memory)")
    if not hardware.get("gpus"):
        parts.append("no GPU that OpenVINO can use")
    npu = hardware.get("npu")
    if npu:
        parts.append(f"{npu['name']} (NPU" + (f" generation {npu['arch']})" if npu.get("arch") else ")"))
    return "; ".join(parts)


def format_advice(hardware, installed=(), model_ids=None, kinds=KINDS):
    """The chat's answer. `installed` marks models already installed; `model_ids` limits it to named models."""
    installed = set(installed)
    lines = [f"This computer: {describe_hardware(hardware)}.", ""]
    chosen = [m for m in REQUIREMENTS if (m in model_ids if model_ids else REQUIREMENTS[m]["kind"] in kinds)]

    def label(model_id):
        extra = ", installed" if model_id in installed else ""
        return f"{REQUIREMENTS[model_id]['name']} (~{_gb(REQUIREMENTS[model_id]['memory_gb'])}{extra})"

    for kind in KINDS:
        models = [m for m in chosen if REQUIREMENTS[m]["kind"] == kind]
        if not models:
            continue
        lines.append(f"{KIND_TITLES[kind]}:")
        results = {m: assess(m, hardware) for m in models}
        good_on = {}
        for model_id, (verdict, device, _reason) in results.items():
            if verdict == GOOD:
                good_on.setdefault(device, []).append(model_id)
        for device, ids in good_on.items():
            why = ", leaving the GPU to the image models" if kind == "chat" and device == "CPU" and hardware.get("gpus") else ""
            lines.append(f"- Good fit, on {device_label(device, hardware)}{why}: " + ", ".join(label(m) for m in ids) + ".")
        for verdict in (LIMITED, NO):
            for model_id, (found, device, reason) in results.items():
                if found == verdict:
                    where = f", on {device_label(device, hardware)}" if device else ""
                    lines.append(f"- {VERDICT_TITLES[verdict]}{where}: {label(model_id)}: {reason}.")
        npu = [m for m in models if kind == "image" and can_use_npu(m, hardware) and results[m][1] != "NPU"]
        if npu:
            lines.append(
                "- Can also use the NPU, in the Image Generation power modes (slower, but uses less power): "
                + ", ".join(REQUIREMENTS[m]["name"] for m in npu) + "."
            )
        lines.append("")
    lines.append(
        "Memory figures are estimates. Bigger images need more memory and time, and models running at the same "
        "time add up."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    try:
        print(json.dumps(detect_hardware()))
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        sys.exit(1)
