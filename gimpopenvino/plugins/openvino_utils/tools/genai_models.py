"""Registry for the Image Generation plug-in's OpenVINO GenAI image pipelines."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import logging
import os
from pathlib import Path


with Path(__file__).with_name("genai_models.json").open(encoding="utf-8") as f:
    CATALOG = json.load(f)

# Text-to-image pipelines that can generate at any size within these limits. Width and height
# must be multiples of 16 for all of them. Catalog "defaults" can override the limits.
SIZE_CONFIGURABLE_FAMILIES = ("Flux", "QwenImage", "ZImage")
MIN_SIZE, MAX_SIZE, SIZE_STEP = 256, 2048, 16


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    path: Path

    @property
    def entry(self):
        return CATALOG.get(self.id, {})

    def profiles(self, devices, npu_arch):
        gpus = sorted(d for d in devices if d == "GPU" or d.startswith("GPU."))
        fast = gpus[-1] if gpus else "CPU"
        modes = {"best performance": [fast] * 3}
        if (self.entry.get("split_devices") and gpus and "NPU" in devices
                and npu_arch not in ("0000", "3700", *self.entry.get("exclude_npu", []))):
            modes["balanced"] = [fast, "NPU", fast]
            modes["best power efficiency"] = ["NPU", "NPU", "GPU.0" if "GPU.0" in gpus else gpus[0]]
        config_path = self.path / "config.json"
        if config_path.is_file():
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                logging.warning("Ignoring unreadable power profiles in %s: %s", config_path, exc)
            else:
                # Only older plug-in installs use these keys. Do not interpret a
                # pipeline's own config.json as a device configuration.
                if isinstance(config, dict) and "power modes supported" in config:
                    if str(config["power modes supported"]).lower() != "yes":
                        modes = {"best performance": modes["best performance"]}
                    for mode, preset in modes.items():
                        slots = config.get(mode)
                        if isinstance(slots, list) and len(slots) == 3:
                            gpu = (gpus[0] if mode == "best power efficiency" else fast) if gpus else None
                            slots = [gpu if d == "GPU" else d for d in slots]
                            if all(d in devices for d in slots) and ("NPU" not in slots or "NPU" in preset):
                                modes[mode] = slots
        return modes


def catalog_model(weights, model_id):
    entry = CATALOG[model_id]
    root = Path(weights).resolve() / "stable-diffusion-ov"
    path = root / entry.get("path", model_id)
    if not path.is_relative_to(root) or path == root or ".." in path.parts:
        raise ValueError(f"Invalid catalog path for {model_id}: {path}")
    return Model(model_id, entry["name"], path)


def has_openvino_components(path):
    return next(path.glob("*/openvino_model.xml"), None) is not None


def discover(weights):
    """Find exported models, not raw Diffusers snapshots, caches or in-flight installs."""
    root = Path(weights).resolve()
    known = {m.path: m for m in (catalog_model(root, key) for key in CATALOG)}
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "cache")
        if "model_index.json" not in files:
            continue
        path = Path(folder)
        if not has_openvino_components(path):
            continue
        dirs.clear()
        if path in known:
            yield known[path]
        else:
            relative = path.relative_to(root).as_posix()
            key = hashlib.sha256(relative.encode()).hexdigest()[:20]
            yield Model("local-" + key, relative, path)


def find_model(weights, model_id):
    if model_id in CATALOG:
        return catalog_model(weights, model_id)
    if model_id.startswith("local-"):
        return next((m for m in discover(weights) if m.id == model_id), None)
    return None


def pipeline_kind(path, entry):
    with (path / "model_index.json").open(encoding="utf-8") as f:
        index = json.load(f)
    family = index.get("_class_name") if isinstance(index, dict) else None
    if not isinstance(family, str):
        raise ValueError(f"Invalid pipeline class in {path}/model_index.json")
    kind = entry.get("kind")
    if kind is None:
        kind = "inpainting" if ("Inpaint" in family or "Fill" in family) else "text-to-image"
    if kind not in ("inpainting", "text-to-image"):
        raise ValueError(f"Unsupported image pipeline kind: {kind}")
    return family, kind


def open_pipeline(model):
    import openvino_genai

    family, kind = pipeline_kind(model.path, model.entry)
    factory = (openvino_genai.InpaintingPipeline if kind == "inpainting"
               else openvino_genai.Text2ImagePipeline)
    pipe = factory(str(model.path))
    config = pipe.get_generation_config()
    spec = {
        "kind": kind, "width": config.width, "height": config.height,
        "steps": config.num_inference_steps, "guidance": config.guidance_scale,
        "max_guidance": max(20.0, config.guidance_scale),
        "negative_prompt": not family.startswith(("Flux", "LatentConsistencyModel")),
        "size_configurable": kind == "text-to-image" and family.startswith(SIZE_CONFIGURABLE_FAMILIES),
        "min_size": MIN_SIZE, "max_size": MAX_SIZE, "size_step": SIZE_STEP,
    }
    spec.update(model.entry.get("defaults", {}))
    return pipe, spec


def check_size(spec, width, height):
    """Validate a requested output size against a model's spec; returns the spec values."""
    if not spec.get("size_configurable"):
        raise ValueError("This model's output size cannot be changed")
    low, high, step = spec["min_size"], spec["max_size"], spec["size_step"]
    for name, value in (("Width", width), ("Height", height)):
        if not low <= value <= high or value % step:
            raise ValueError(f"{name} must be a multiple of {step} from {low} to {high}, not {value}")
    return {"width": int(width), "height": int(height)}


@lru_cache(maxsize=128)
def _probe(model, stamp):
    # Cache only the small spec, never a pipeline or its weights.
    return open_pipeline(model)[1]


def model_spec(model):
    # Component directories change when an incomplete export is finished/replaced.
    stamp = tuple((p.name, p.stat().st_mtime_ns) for p in sorted(model.path.iterdir())
                  if p.name != "cache")
    return _probe(model, stamp)


def installed_spec(model):
    try:
        return model_spec(model)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logging.warning("Ignoring unusable GenAI export %s: %s", model.path, exc)
        return None
