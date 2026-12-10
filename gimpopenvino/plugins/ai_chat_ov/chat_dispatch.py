#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
GIMP-side action dispatch for the AI Chat plugin.

Every action runs in three phases because GIMP/PDB calls are only safe on the
plug-in's main thread:
  prepare() - main thread: resolve inputs, export layers, write param files
  work()    - worker thread: sockets/subprocesses only, never Gimp.*
  finish()  - main thread: load results into GIMP
  abort()   - main thread: clean up if work() failed

Inference reuses the existing backends unchanged: stable_diffusion_ov_server.py
over its socket protocol (port 65432, handshake 65433) and the
superresolution_ov.py / sam_ov.py scripts with their
gimp_openvino_run.json + cache.png contract.
"""
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import time

from gi.repository import Gimp, Gio

from plugin_utils import save_image
from tools.chat_actions_schema import (
    default_seg_model,
    fit_sd_size,
    format_installed_models,
    installed_sd_models,
    installed_seg_models,
    installed_sr_models,
    refresh_local_sd_models,
    resolve_sd_model,
    sam_prompts,
    sd_default_settings,
    sd_ignores_negative_prompt,
    sd_max_guidance,
    sd_model_name,
    sd_power_modes_supported,
    sd_size_rules,
    sd_supports_img2img,
)
from tools.tools_utils import SDOptionCache, config_path_dir

SD_HOST = "127.0.0.1"
SD_PORT = 65432
SD_HANDSHAKE_PORT = 65433
SD_LOAD_TIMEOUT_S = 1800
SD_STEP_TIMEOUT_S = 600
TOOLS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils", "tools")
SD_KEYS_CHAT_OVERWRITES = (
    "prompt", "negative_prompt", "num_images", "seed", "initial_image", "strength", "inference_status",
    "num_infer_steps", "guidance_scale",
)
SD_RESULT_PREFIX = "chat_sd_result_"
SD_MAX_SEED = 4294967294
SD_SERVER_LOG = "chat_sd_server.log"
# transformers prints these on every import of the venv; they hide the real error.
_LOG_NOISE = ("is part of", "FutureWarning", "warnings.warn", "is deprecated", "Multiple distributions")

# The SD server this process launched, and the power mode it was launched with.
_chat_sd_server = {"proc": None, "model": None, "power_mode": None, "size": None}
_power_note_shown = set()


class ActionError(Exception):
    """A failure whose message is fit to show in the chat panel."""


class DispatchContext:
    def __init__(self, image, layers, config_path_output, chat_cache):
        self.image = image
        self.layers = layers
        self.config_path_output = config_path_output
        self.chat_cache = chat_cache
        self.work_dir = os.path.join(config_path_output["weight_path"], "..")

    def path(self, name):
        return os.path.join(self.work_dir, name)

    def require_layer(self, what):
        if self.image is None or not self.image.is_valid() or not self.layers:
            raise ActionError(f"Open an image and pick it as the target image first; {what} needs one.")

    def default_device(self):
        devices = self.config_path_output.get("supported_devices") or ["CPU"]
        return "CPU" if "CPU" in devices else devices[0]


def _creationflags():
    return subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _remove_files(ctx, prefixes):
    for name in os.listdir(ctx.work_dir):
        if name.startswith(prefixes):
            try:
                os.remove(ctx.path(name))
            except OSError:
                pass


def _load_png(path):
    loaded = Gimp.file_load(Gimp.RunMode.NONINTERACTIVE, Gio.File.new_for_path(path))
    return loaded, loaded.get_layers()[0]


def _add_layer(target_image, source_layer, name, opacity=None):
    copy = Gimp.Layer.new_from_drawable(source_layer, target_image)
    copy.set_name(name)
    copy.set_mode(Gimp.LayerMode.NORMAL_LEGACY)
    if opacity is not None:
        copy.set_opacity(opacity)
    target_image.insert_layer(copy, None, -1)


def _open_as_new_image(path, layer_name):
    loaded, layer = _load_png(path)
    image_new = Gimp.Image.new(layer.get_width(), layer.get_height(), Gimp.ImageBaseType.RGB)
    _add_layer(image_new, layer, layer_name)
    loaded.delete()
    Gimp.Display.new(image_new)
    Gimp.displays_flush()


def _add_png_as_layer(image, path, layer_name, opacity=None):
    loaded, layer = _load_png(path)
    image.undo_group_start()
    try:
        _add_layer(image, layer, layer_name, opacity)
    finally:
        image.undo_group_end()
    loaded.delete()
    Gimp.displays_flush()


def _select_from_png(image, path, layer_name):
    """Replace the selection with the PNG's opaque area and keep it as a hidden channel."""
    loaded, layer = _load_png(path)
    image.undo_group_start()
    try:
        copy = Gimp.Layer.new_from_drawable(layer, image)
        image.insert_layer(copy, None, -1)
        image.select_item(Gimp.ChannelOps.REPLACE, copy)
        image.remove_layer(copy)
        channel = Gimp.Selection.save(image)
        channel.set_name(layer_name)
        channel.set_visible(False)
    finally:
        image.undo_group_end()
    loaded.delete()
    Gimp.displays_flush()


def _selection_prompts(image):
    _ok, non_empty, x1, y1, x2, y2 = Gimp.Selection.bounds(image)
    paths = [
        (path.get_name(), [path.stroke_get_points(stroke)[1] for stroke in path.get_strokes()])
        for path in image.get_selected_paths() or []
    ]
    bounds = (x1, y1, x2, y2) if non_empty else None
    return sam_prompts(bounds, (image.get_width(), image.get_height()), paths)


# ---------------------------------------------------------------- Stable Diffusion

def _sd_query(command, timeout=1.0):
    try:
        with socket.create_connection((SD_HOST, SD_PORT), timeout=timeout) as s:
            s.sendall(command)
            return s.recv(1024).decode()
    except OSError:
        return None


def _fastsd_models():
    try:
        with open(os.path.join(config_path_dir, "fastsd_models.json"), "r") as f:
            return {m.lower() for m in json.load(f).get("models", [])}
    except (OSError, ValueError, AttributeError):
        return set()


def _sd_model_usable(model, img2img):
    # FastSD reads a different option file; inpainting/controlnet need masks/control images.
    if not model or model in _fastsd_models() or "inpainting" in model or "controlnet" in model:
        return False
    return sd_supports_img2img(model) if img2img else True


def _log_tail(path, lines=6):
    try:
        with open(path, "r", errors="replace") as f:
            kept = [l.rstrip() for l in f if l.strip() and not any(n in l for n in _LOG_NOISE)]
    except OSError:
        return ""
    return "\n".join(kept[-lines:])


def _sd_failure_message(ctx):
    log_path = ctx.path("error_log.txt")
    detail = _log_tail(log_path, 2)
    return "Stable Diffusion failed." + (f"\n{detail}" if detail else "") + f"\nFull log: {log_path}"


def _power_modes_supported(model, config_path_output):
    return sd_power_modes_supported(
        model,
        config_path_output["weight_path"],
        config_path_output.get("supported_devices"),
        config_path_output.get("npu_architecture_version", ""),
    )


def installed_models_reply(config_path_output):
    installed = installed_sd_models(config_path_output["weight_path"])
    loaded = (_sd_query(b"model_name", timeout=0.3) or "").strip().lower() or None
    power_ids = [m for m in installed if _power_modes_supported(m, config_path_output)]
    return format_installed_models(installed, loaded, power_ids)


def _launch_sd_server(ctx, model, power_mode, progress, size=None):
    _sd_query(b"kill")
    devices = [d for d in ctx.config_path_output.get("supported_devices", []) if "GNA" not in d]
    args = [
        ctx.config_path_output["python_path"],
        os.path.join(TOOLS_DIR, "stable_diffusion_ov_server.py"),
        model,
        str(devices),
        power_mode,
        *(str(side) for side in size or ()),
    ]
    log_path = ctx.path(SD_SERVER_LOG)
    shape = f" {size[0]}x{size[1]}" if size else ""
    progress(f"Loading Stable Diffusion '{model}' ({power_mode}{shape}) - this can take a few minutes...")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((SD_HOST, SD_HANDSHAKE_PORT))
        except OSError:
            raise ActionError("The Stable Diffusion plugin is loading a model right now. Try again when it's done.")
        listener.listen()
        listener.settimeout(2)
        # No console window, so the server's output would be lost; keep it in a log file instead.
        with open(log_path, "w") as log:
            proc = subprocess.Popen(
                args, creationflags=_creationflags(), close_fds=True, stdout=log, stderr=subprocess.STDOUT
            )
        started = time.monotonic()
        while True:
            try:
                conn, _addr = listener.accept()
                break
            except socket.timeout:
                elapsed = int(time.monotonic() - started)
                if proc.poll() is not None:
                    raise ActionError(
                        f"The Stable Diffusion server exited while loading '{model}' (exit code {proc.returncode}).\n"
                        f"{_log_tail(log_path)}\nFull log: {log_path}"
                    )
                if elapsed > SD_LOAD_TIMEOUT_S:
                    proc.kill()
                    raise ActionError(f"Timed out after {elapsed}s loading '{model}'.\nFull log: {log_path}")
                progress(f"Loading Stable Diffusion '{model}' ({power_mode}{shape})... {elapsed}s")
        with conn:
            conn.recv(16)

    _chat_sd_server.update(proc=proc, model=model, power_mode=power_mode, size=size)


class _SDJob:
    def __init__(self, ctx, params, img2img):
        self.ctx = ctx
        self.params = params
        self.img2img = img2img
        self.init_path = ctx.path("chat_init_image.png")

    def prepare(self):
        ctx = self.ctx
        if self.img2img:
            ctx.require_layer("img2img")

        self.sd_data = SDOptionCache(ctx.path("gimp_openvino_run_sd.json"))
        self.saved = {k: self.sd_data.get(k) for k in SD_KEYS_CHAT_OVERWRITES}

        self.loaded_model = (_sd_query(b"model_name", timeout=0.5) or "").lower() or None
        self.note = ""
        refresh_local_sd_models(ctx.config_path_output["weight_path"])
        requested = self.params.get("model")
        if requested:
            installed = installed_sd_models(ctx.config_path_output["weight_path"])
            self.model, self.note = resolve_sd_model(requested, installed)
            if self.model is None:
                raise ActionError(self.note)
            if not _sd_model_usable(self.model, self.img2img):
                raise ActionError(f"{sd_model_name(self.model)} can't be used for img2img from chat.")
        else:
            cached_model = str(self.sd_data.get("model_name") or "").lower()
            for candidate in (self.loaded_model, cached_model):
                if _sd_model_usable(candidate, self.img2img):
                    self.model = candidate
                    break
            else:
                kind = "img2img" if self.img2img else "text-to-image"
                raise ActionError(
                    f"No Stable Diffusion model usable for {kind} from chat. Name one (e.g. 'use SD 1.5') "
                    "or load one once in the Stable Diffusion plugin, then try again."
                )

        self.power_mode = self.params.get("power_mode")
        if self.power_mode and not _power_modes_supported(self.model, ctx.config_path_output):
            # The mode carries over between requests, so say this once per model and mode, not every time.
            if (self.model, self.power_mode) not in _power_note_shown:
                _power_note_shown.add((self.model, self.power_mode))
                self.note += (
                    f" ('{self.model}' has no power modes on this device, so '{self.power_mode}' was not applied.)"
                )
            self.power_mode = None
        self.size = None
        width, height = self.params.get("width"), self.params.get("height")
        if width is not None or height is not None:
            rules = sd_size_rules(ctx.config_path_output["weight_path"], self.model)
            name = sd_model_name(self.model)
            if rules is None:
                self.note += f" ({name} can't change its output size, so its default size was used.)"
            elif width is None or height is None:
                self.note += " (Give both width and height, for example 1024x768; the default size was used.)"
            else:
                self.size = fit_sd_size(width, height, rules)
                if self.size != (width, height):
                    low, high, step = rules
                    self.note += (
                        f" (Size changed to {self.size[0]}x{self.size[1]}: {name} needs multiples of {step} "
                        f"from {low} to {high}.)"
                    )
        if self.img2img:
            save_image(ctx.image, ctx.layers, self.init_path)

        default_steps, default_guidance = sd_default_settings(self.model)
        self.steps = self.params.get("steps") or default_steps
        self.guidance = self.params.get("guidance")
        max_guidance = sd_max_guidance(self.model)
        if self.guidance is None:
            self.guidance = default_guidance
        elif max_guidance is not None and self.guidance > max_guidance:
            self.guidance = max_guidance
            self.note += f" (Guidance was capped at {max_guidance}, the maximum for this model.)"
        if self.params.get("negative_prompt") and sd_ignores_negative_prompt(self.model, self.guidance):
            self.note += f" ({sd_model_name(self.model)} ignores negative prompts.)"
        self.sd_data.set("num_infer_steps", self.steps)
        self.sd_data.set("guidance_scale", self.guidance)

        # Seeds are chosen here so each image's seed is known and can be reported; only the first may be stated.
        self.count = self.params.get("num_images", 1)
        first_seed = self.params.get("seed")
        self.seeds = [random.randrange(SD_MAX_SEED) if first_seed is None else first_seed]
        self.seeds += [random.randrange(SD_MAX_SEED) for _ in range(self.count - 1)]
        self.results = []
        self.partial_error = ""

        self.sd_data.set("prompt", self.params["prompt"])
        self.sd_data.set("negative_prompt", self.params.get("negative_prompt", ""))
        self.sd_data.set("num_images", 1)
        self.sd_data.set("seed", self.seeds[0])
        self.sd_data.set("initial_image", self.init_path if self.img2img else None)
        self.sd_data.set("strength", float(self.params.get("strength", 0.8)) if self.img2img else 1.0)
        self.sd_data.set("inference_status", "started")
        self.sd_data.save()

    def _needs_launch(self):
        if self.loaded_model != self.model:
            return True
        if self.power_mode is None and self.size is None:
            return False
        # We only know the power mode and size of a server this process launched and that is still alive.
        proc = _chat_sd_server["proc"]
        return not (
            proc is not None
            and proc.poll() is None
            and _chat_sd_server["model"] == self.model
            and (self.power_mode is None or _chat_sd_server["power_mode"] == self.power_mode)
            and (self.size is None or _chat_sd_server["size"] == self.size)
        )

    def _generate_one(self, progress, label):
        progress(f"Generating{label}...")
        tail = ""
        with socket.create_connection((SD_HOST, SD_PORT), timeout=10) as s:
            s.settimeout(SD_STEP_TIMEOUT_S)
            s.sendall(b"go")
            while True:
                chunk = s.recv(1024)
                if not chunk:
                    raise ActionError("The Stable Diffusion server closed the connection.")
                text = chunk.decode()
                # "done" may arrive glued to a step number, so match on the accumulated tail.
                tail = (tail + text)[-8:]
                if tail.endswith("done"):
                    break
                if text.isdigit() and len(text) <= 3:
                    total = f" of {self.steps}" if self.steps is not None else ""
                    progress(f"Generating{label}... step {int(text) + 1}{total}")

    def work(self, progress):
        if self._needs_launch():
            _launch_sd_server(self.ctx, self.model, self.power_mode or "best performance", progress, self.size)

        for i, seed in enumerate(self.seeds):
            label = f" image {i + 1} of {self.count}" if self.count > 1 else ""
            try:
                self.sd_data.load()
                self.sd_data.set("seed", seed)
                self.sd_data.set("inference_status", "started")
                self.sd_data.save()
                self._generate_one(progress, label)
                self.sd_data.load()
                if self.sd_data.get("inference_status") != "success":
                    raise ActionError(_sd_failure_message(self.ctx))
                path = self.ctx.path(f"{SD_RESULT_PREFIX}{i}.png")
                shutil.copyfile(self.ctx.path("sd_cache.png"), path)
            except (ActionError, OSError) as e:
                if i == 0:
                    raise
                # Keep the images already made instead of discarding them.
                self.partial_error = str(e)
                break
            self.results.append((path, seed))

    def finish(self):
        try:
            if not self.results:
                raise ActionError(_sd_failure_message(self.ctx))
            for path, seed in self.results:
                _open_as_new_image(path, f"AI Chat - {seed}")
        finally:
            self._cleanup()
        mode = ""
        if _chat_sd_server["model"] == self.model and _power_modes_supported(self.model, self.ctx.config_path_output):
            mode = f" ({_chat_sd_server['power_mode']})"
        seeds = ", ".join(str(seed) for _path, seed in self.results)
        size = f" {self.size[0]}x{self.size[1]}," if self.size else ""
        steps = f" {self.steps} steps," if self.steps is not None else ""
        guidance = f" guidance {self.guidance:g}," if self.guidance is not None else ""
        head = f"{len(self.results)} images generated" if len(self.results) > 1 else "Image generated"
        message = (
            f"{head} with {self.model}{mode} -{size}{steps}{guidance} "
            f"seed{'s' if len(self.results) > 1 else ''} {seeds}."
        )
        if self.partial_error:
            message += f" Stopped after {len(self.results)} of {self.count}: {self.partial_error}"
        return message + self.note

    def abort(self):
        self._cleanup()

    def _cleanup(self):
        # Restore the SD plugin's own prompt/settings so its dialog isn't pre-filled with chat input.
        self.sd_data.load()
        for key, value in self.saved.items():
            self.sd_data.set(key, value)
        self.sd_data.save()
        _remove_files(self.ctx, ("sd_cache", "chat_init_image", SD_RESULT_PREFIX))


# ---------------------------------------------------------------- SuperRes / Segmentation

class _ScriptJob:
    """Runs one of the existing tools/*.py scripts via the gimp_openvino_run.json + cache.png contract."""

    script = None
    what = None

    def __init__(self, ctx, params):
        self.ctx = ctx
        self.params = params

    def run_params(self):
        raise NotImplementedError

    def prepare(self):
        self.ctx.require_layer(self.what)
        save_image(self.ctx.image, self.ctx.layers, self.ctx.path("cache.png"))
        with open(self.ctx.path("gimp_openvino_run.json"), "w") as f:
            json.dump(dict(self.run_params(), inference_status="started"), f)

    def work(self, progress):
        progress(f"Running {self.what}...")
        subprocess.run(
            [self.ctx.config_path_output["python_path"], os.path.join(TOOLS_DIR, self.script)],
            creationflags=_creationflags(),
            capture_output=True,
            text=True,
        )

    def finish(self):
        try:
            with open(self.ctx.path("gimp_openvino_run.json"), "r") as f:
                result = json.load(f)
            if result.get("inference_status") != "success":
                detail = result.get("error") or "See error_log.txt in the GIMP-OpenVINO folder."
                raise ActionError(f"{self.what.capitalize()} failed. {detail}")
            return self.load_result(self.ctx.path("cache.png"))
        finally:
            _remove_files(self.ctx, ("cache",))

    def abort(self):
        _remove_files(self.ctx, ("cache",))


class _SuperResolutionJob(_ScriptJob):
    script = "superresolution_ov.py"
    what = "super resolution"

    def prepare(self):
        installed = installed_sr_models(self.ctx.config_path_output["weight_path"])
        if self.params["sr_model"] not in installed:
            have = ", ".join(installed) or "none"
            raise ActionError(f"{self.params['sr_model']} isn't installed. Installed upscaling models: {have}.")
        super().prepare()

    def run_params(self):
        return {
            "device_name": self.ctx.default_device(),
            "scale": float(self.params["scale"]),
            "model_name": self.params["sr_model"],
        }

    def load_result(self, path):
        scale = self.params["scale"]
        if scale == 1 and self.ctx.image.is_valid():
            _add_png_as_layer(self.ctx.image, path, "Super Resolution")
            return "Super resolution applied as a new layer."
        _open_as_new_image(path, "Super Resolution")
        return f"Super resolution x{scale} opened as a new image."


class _SegmentJob(_ScriptJob):
    script = "sam_ov.py"
    what = "image segmentation"
    layer_name = "Image Segmentation"

    def prepare(self):
        installed = installed_seg_models(self.ctx.config_path_output["weight_path"])
        if not installed:
            raise ActionError(
                "No image segmentation model is installed. Open Layer > OpenVINO-AI-Plugins > "
                "Image Segmentation and click Model to install one."
            )
        self.model = self.params.get("seg_model") or default_seg_model(installed)
        if self.model not in installed:
            raise ActionError(f"{self.model} isn't installed. Installed segmentation models: {', '.join(installed)}.")
        self.ctx.require_layer(self.what)
        self.points, self.labels, self.box = _selection_prompts(self.ctx.image)
        self.mode = "prompt" if self.points or self.box else "everything"
        super().prepare()

    def run_params(self):
        request = {"device_name": self.ctx.default_device(), "model_name": self.model, "mode": self.mode}
        if self.mode == "prompt":
            request.update(points=self.points, labels=self.labels, box=self.box)
        return request

    def load_result(self, path):
        if not self.ctx.image.is_valid():
            _open_as_new_image(path, self.layer_name)
            return "Target image was closed; segmentation opened as a new image."
        if self.mode == "everything":
            _add_png_as_layer(self.ctx.image, path, self.layer_name, opacity=60)
            message = "Segmentation layer added with every object found."
            if self.params.get("object_hint"):
                message += " To isolate one object, select it or mark it with a path, then ask again."
            return message
        if self.params.get("output") == "layer":
            _add_png_as_layer(self.ctx.image, path, self.layer_name)
            return "Segmented object added as a cutout layer."
        _select_from_png(self.ctx.image, path, self.layer_name)
        return "Segmented object selected and saved as an Image Segmentation channel."


def create_job(action, params, ctx):
    """`params` must already be validated with chat_actions_schema.validate_action."""
    if action == "generate_image":
        return _SDJob(ctx, params, img2img=False)
    if action == "img2img":
        return _SDJob(ctx, params, img2img=True)
    if action == "super_resolution":
        return _SuperResolutionJob(ctx, params)
    if action == "segment":
        return _SegmentJob(ctx, params)
    raise ActionError(f"Unknown action: {action}")
