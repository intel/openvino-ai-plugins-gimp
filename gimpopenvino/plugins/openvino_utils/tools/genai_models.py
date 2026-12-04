"""Registry for the Image Generation plug-in's OpenVINO GenAI image pipelines."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib import metadata
import json
import logging
import math
import os
from pathlib import Path


with Path(__file__).with_name("genai_models.json").open(encoding="utf-8") as f:
    CATALOG = json.load(f)

# GenAI's own generation defaults for an export, saved next to it so the model list does not
# have to open every pipeline each time the model management server starts.
SPEC_CACHE = ".genai_spec.json"

# Text-to-image pipelines that can generate at any size within these limits. Width and height
# must be multiples of SIZE_STEP and of the pipeline's own requirement (see size_multiple).
# Catalog "defaults" can override the limits.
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

    def supports_npu(self, npu_arch):
        """Whether this model may run on an NPU of this architecture ("4000", "5000", ...)."""
        if npu_arch in ("0000", "3700", *self.entry.get("exclude_npu", [])):
            return False
        minimum = self.entry.get("min_npu")
        if minimum is None:
            return True
        try:
            return int(npu_arch, 16) >= int(minimum, 16)
        except (TypeError, ValueError):
            return False

    def profiles(self, devices, npu_arch):
        gpus = sorted(d for d in devices if d == "GPU" or d.startswith("GPU."))
        fast = gpus[-1] if gpus else "CPU"
        modes = {"best performance": [fast] * 3}
        if self.entry.get("split_devices") and gpus and "NPU" in devices and self.supports_npu(npu_arch):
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


def vae_scale_factor(path):
    """The VAE downscale factor, computed as OpenVINO GenAI does from the exported VAE config."""
    for component in ("vae_decoder", "vae_encoder"):
        config_path = path / component / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("temperal_downsample"):  # Qwen-Image VAEs (sic, as in diffusers)
                return 2 ** len(config["temperal_downsample"])
            if config.get("block_out_channels"):
                return 2 ** (len(config["block_out_channels"]) - 1)
    return 8


def size_multiple(path, family):
    """The value width and height must be multiples of, per GenAI's check_image_size:
    (height % multiple_of == 0 || height < 0) && (width % multiple_of == 0 || width < 0)."""
    scale = vae_scale_factor(path)
    # Flux and Qwen-Image pack 2x2 latent patches; Z-Image does not.
    multiple_of = scale * 2 if family.startswith(("Flux", "QwenImage")) else scale
    return math.lcm(SIZE_STEP, multiple_of)


def _build_spec(model, family, kind, defaults):
    size_configurable = kind == "text-to-image" and family.startswith(SIZE_CONFIGURABLE_FAMILIES)
    spec = {
        "kind": kind, "width": defaults["width"], "height": defaults["height"],
        "steps": defaults["steps"], "guidance": defaults["guidance"],
        "max_guidance": max(20.0, defaults["guidance"]),
        "negative_prompt": not family.startswith(("Flux", "LatentConsistencyModel")),
        "size_configurable": size_configurable,
        "min_size": MIN_SIZE, "max_size": MAX_SIZE,
        "size_step": size_multiple(model.path, family) if size_configurable else SIZE_STEP,
    }
    spec.update(model.entry.get("defaults", {}))
    return spec


def check_size(spec, width, height):
    """Validate a requested output size against a model's spec; returns the spec values."""
    if not spec.get("size_configurable"):
        raise ValueError("This model's output size cannot be changed")
    low, high, step = spec["min_size"], spec["max_size"], spec["size_step"]
    for name, value in (("Width", width), ("Height", height)):
        if not low <= value <= high or value % step:
            raise ValueError(f"{name} must be a multiple of {step} from {low} to {high}, not {value}")
    return {"width": int(width), "height": int(height)}


def _open(model):
    import openvino_genai

    family, kind = pipeline_kind(model.path, model.entry)
    factory = (openvino_genai.InpaintingPipeline if kind == "inpainting"
               else openvino_genai.Text2ImagePipeline)
    pipe = factory(str(model.path))
    config = pipe.get_generation_config()
    defaults = {"width": config.width, "height": config.height,
                "steps": config.num_inference_steps, "guidance": config.guidance_scale}
    return pipe, family, kind, defaults


def open_pipeline(model):
    pipe, family, kind, defaults = _open(model)
    return pipe, _build_spec(model, family, kind, defaults)


def _genai_version():
    try:
        return metadata.version("openvino-genai")
    except metadata.PackageNotFoundError:
        return None


def _load_saved_defaults(path, key):
    try:
        saved = json.loads((path / SPEC_CACHE).read_text(encoding="utf-8"))
        if saved["key"] == key:
            defaults = saved["defaults"]
            if all(isinstance(defaults[k], (int, float)) for k in ("width", "height", "steps", "guidance")):
                return defaults
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _save_defaults(path, key, defaults):
    # Write-then-rename so a concurrent reader never sees a partial file. A read-only
    # export just keeps being probed.
    tmp = path / f"{SPEC_CACHE}.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps({"key": key, "defaults": defaults}), encoding="utf-8")
        os.replace(tmp, path / SPEC_CACHE)
    except OSError as exc:
        logging.info("Could not save generation defaults for %s: %s", path, exc)
        try:
            tmp.unlink()
        except OSError:
            pass


@lru_cache(maxsize=128)
def _probe(model, stamp):
    # Cache only the small spec, never a pipeline or its weights.
    family, kind = pipeline_kind(model.path, model.entry)
    key = {"stamp": [list(item) for item in stamp], "kind": kind, "genai": _genai_version()}
    defaults = _load_saved_defaults(model.path, key)
    if defaults is None:
        pipe, family, kind, defaults = _open(model)
        del pipe  # only the defaults are kept
        _save_defaults(model.path, key, defaults)
    return _build_spec(model, family, kind, defaults)


def _stamp(path):
    """Names, sizes and times of an export's files and component folders, one level deep."""
    items = []
    for entry in sorted(path.iterdir()):
        if entry.name == "cache" or entry.name.startswith(SPEC_CACHE):
            continue
        st = entry.stat()
        items.append((entry.name, st.st_mtime_ns, st.st_size))
        if entry.is_dir():
            for child in sorted(entry.iterdir()):
                cst = child.stat()
                items.append((f"{entry.name}/{child.name}", cst.st_mtime_ns, cst.st_size))
    return tuple(items)


def model_spec(model):
    # The stamp changes when an incomplete export is finished or a component is replaced.
    return _probe(model, _stamp(model.path))


def installed_spec(model):
    try:
        return model_spec(model)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logging.warning("Ignoring unusable GenAI export %s: %s", model.path, exc)
        return None
