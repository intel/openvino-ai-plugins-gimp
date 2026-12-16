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
import uuid

from gi.repository import Gimp, Gio

from plugin_utils import save_image
from tools import model_install_client as install_client
from tools.chat_actions_schema import (
    INPAINT_MODELS,
    SEG_MODELS,
    default_seg_model,
    fit_sd_size,
    chat_inpaint_models,
    format_installed_models,
    installed_inpaint_models,
    installed_sd_models,
    installed_seg_models,
    installed_sr_models,
    resolve_device,
    plugin_only_sd_models,
    refresh_local_sd_models,
    resolve_install_target,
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

    def device_for(self, params):
        """The device the user asked for, or the default; refuses one this machine doesn't have."""
        if not params.get("device"):
            return self.default_device()
        supported = [d for d in self.config_path_output.get("supported_devices") or ["CPU"] if "GNA" not in d]
        device = resolve_device(params["device"], supported)
        if device is None:
            raise ActionError(f"{params['device'].upper()} isn't available here. Available devices: {', '.join(supported)}.")
        return device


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


def _add_layer(target_image, source_layer, name, opacity=None, position=-1):
    """position -1 puts the layer above the selected one; 0 puts it on top of the whole stack."""
    copy = Gimp.Layer.new_from_drawable(source_layer, target_image)
    copy.set_name(name)
    copy.set_mode(Gimp.LayerMode.NORMAL_LEGACY)
    if opacity is not None:
        copy.set_opacity(opacity)
    target_image.insert_layer(copy, None, position)


def _open_as_new_image(path, layer_name):
    loaded, layer = _load_png(path)
    image_new = Gimp.Image.new(layer.get_width(), layer.get_height(), Gimp.ImageBaseType.RGB)
    _add_layer(image_new, layer, layer_name)
    loaded.delete()
    Gimp.Display.new(image_new)
    Gimp.displays_flush()


def _add_png_as_layer(image, path, layer_name, opacity=None, position=-1):
    loaded, layer = _load_png(path)
    image.undo_group_start()
    try:
        _add_layer(image, layer, layer_name, opacity, position)
    finally:
        image.undo_group_end()
    loaded.delete()
    Gimp.displays_flush()


def _export_layer(image, layer, path):
    """Export the selected layer alone. save_image() writes the whole visible image, which would bring in the
    other visible layers and miss a hidden selected one."""
    layer_image = None
    try:
        layer_image = Gimp.Image.new(layer.get_width(), layer.get_height(), image.get_base_type())
        copy = Gimp.Layer.new_from_drawable(layer, layer_image)
        copy.set_visible(True)
        copy.set_mode(Gimp.LayerMode.NORMAL_LEGACY)
        copy.set_opacity(100)
        layer_image.insert_layer(copy, None, 0)
        save_image(layer_image, copy, path)
    finally:
        if layer_image is not None:
            layer_image.delete()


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


def _export_selection_mask(image, path):
    """Write the selection as a black and white PNG the size of the image (white = the area to redraw).
    The image, its layers and its selection are left as they are."""
    mask_image = Gimp.Image.new(image.get_width(), image.get_height(), Gimp.ImageBaseType.RGB)
    try:
        mask_layer = Gimp.Layer.new_from_drawable(image.get_selection(), mask_image)
        mask_image.insert_layer(mask_layer, None, 0)
        save_image(mask_image, mask_layer, path)
    finally:
        mask_image.delete()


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
    # FastSD reads a different option file; inpainting/controlnet need masks/control images. Inpainting models are
    # known by their catalog kind: 'flux_1_fill_dev' has no 'inpainting' in its name but is one.
    if not model or model in _fastsd_models() or model in INPAINT_MODELS or "inpainting" in model or "controlnet" in model:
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


def installed_models_reply(config_path_output, uninstalled_only=False):
    installed = installed_sd_models(config_path_output["weight_path"])
    loaded = (_sd_query(b"model_name", timeout=0.3) or "").strip().lower() or None
    power_ids = [m for m in installed if _power_modes_supported(m, config_path_output)]
    return format_installed_models(
        installed,
        loaded,
        power_ids,
        uninstalled_only,
        plugin_only_sd_models(config_path_output["weight_path"]),
        chat_inpaint_models(config_path_output["weight_path"]),
    )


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
    def __init__(self, ctx, params, img2img, inpaint=False):
        self.ctx = ctx
        self.params = params
        self.img2img = img2img
        self.inpaint = inpaint
        self.init_path = ctx.path("chat_init_image.png")
        # The SD server reads inpainting inputs from these fixed names, as the Image Generation dialog writes them.
        self.mask_path = ctx.path("cache0.png")
        self.image_path = ctx.path("cache1.png")

    def prepare(self):
        ctx = self.ctx
        if self.img2img:
            ctx.require_layer("img2img")
        if self.inpaint:
            ctx.require_layer("inpainting")
            if Gimp.Selection.is_empty(ctx.image):
                raise ActionError("Select the area you want to change first (any selection tool), then ask again.")

        self.sd_data = SDOptionCache(ctx.path("gimp_openvino_run_sd.json"))
        # An inpaint run must not leave an inpainting model as the plug-in's remembered image model.
        keys = SD_KEYS_CHAT_OVERWRITES + (("model_name",) if self.inpaint else ())
        self.saved = {k: self.sd_data.get(k) for k in keys}

        self.loaded_model = (_sd_query(b"model_name", timeout=0.5) or "").lower() or None
        self.note = ""
        refresh_local_sd_models(ctx.config_path_output["weight_path"])
        requested = self.params.get("model")
        if self.inpaint:
            self.model, self.note = self._inpaint_model()
        elif requested:
            installed = installed_sd_models(ctx.config_path_output["weight_path"])
            self.model, self.note = resolve_sd_model(requested, installed)
            if self.model is None:
                raise ActionError(self.note)
            if not _sd_model_usable(self.model, self.img2img):
                raise ActionError(f"{sd_model_name(self.model)} can't be used for img2img from chat.")
        else:
            cached_model = str(self.sd_data.get("model_name") or "").lower()
            installed = installed_sd_models(ctx.config_path_output["weight_path"])
            # A running server has its model loaded; a remembered one may have been removed since.
            for candidate in (self.loaded_model, cached_model if cached_model in installed else None):
                if _sd_model_usable(candidate, self.img2img):
                    self.model = candidate
                    break
            else:
                # Nothing usable is loaded or remembered: take the first installed model that fits, and say so.
                self.model = next((m for m in installed if _sd_model_usable(m, self.img2img)), None)
                if self.model is None:
                    kind = "img2img" if self.img2img else "text-to-image"
                    raise ActionError(
                        f"No installed Stable Diffusion model can be used for {kind} from chat. Say "
                        "'install sdxl turbo' (or another image model) first, then try again."
                    )
                self.note += (
                    f" (No image model was loaded, so {sd_model_name(self.model)} was used. "
                    "Name another, e.g. 'use SD 1.5', to choose it.)"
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
            _export_layer(ctx.image, ctx.layers[0], self.init_path)
        if self.inpaint:
            _export_selection_mask(ctx.image, self.mask_path)
            save_image(ctx.image, ctx.layers, self.image_path)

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
        default_strength = 1.0 if self.inpaint else 0.8
        self.sd_data.set(
            "strength", float(self.params.get("strength", default_strength)) if self.img2img or self.inpaint else 1.0
        )
        self.sd_data.set("inference_status", "started")
        self.sd_data.save()

    def _inpaint_model(self):
        """The inpainting model to use: the one the user named, else the first installed. Returns (id, note)."""
        installed = installed_inpaint_models(self.ctx.config_path_output["weight_path"])
        named = self.params.get("inpaint_model")
        if named:
            if named in installed:
                return named, ""
            have = ", ".join(sd_model_name(m) for m in installed) or "none"
            raise ActionError(
                f"{sd_model_name(named)} isn't installed. Installed inpainting models: {have}. "
                f"Say 'install' followed by its name to download it."
            )
        if not installed:
            raise ActionError(
                "No inpainting model is installed. Say 'install sd 1.5 inpainting' to download one "
                "(or 'install sdxl inpainting' or 'install flux fill')."
            )
        return installed[0], ""

    def _needs_launch(self):
        if self.loaded_model != self.model:
            return True
        # We only know the power mode and size of a server this process launched and that is still alive.
        proc = _chat_sd_server["proc"]
        ours = proc is not None and proc.poll() is None and _chat_sd_server["model"] == self.model
        if ours and self.size is None and _chat_sd_server["size"] is not None:
            return True  # compiled at a custom size by an earlier request; this one wants the default again
        if self.power_mode is None and self.size is None:
            return False
        return not (
            ours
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
                if self.inpaint and self.ctx.image.is_valid():
                    # A layer on the image, so the user keeps the original and can undo or compare. On top of the
                    # stack: above the selected layer it could sit under another opaque layer and look like nothing happened.
                    _add_png_as_layer(self.ctx.image, path, f"Inpaint - {seed}", position=0)
                else:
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
        if self.inpaint:
            head = "Selection inpainted (added as a new layer)"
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
        _remove_files(self.ctx, ("sd_cache", "chat_init_image", SD_RESULT_PREFIX, "cache0.png", "cache1.png"))


# ---------------------------------------------------------------- SuperRes / Segmentation

class _ScriptJob:
    """Runs one of the existing tools/*.py scripts via the gimp_openvino_run.json + cache.png contract."""

    script = None
    what = None
    export_selected_layer = False  # segmentation needs the whole image: its points and box are image coordinates

    def __init__(self, ctx, params):
        self.ctx = ctx
        self.params = params

    def run_params(self):
        raise NotImplementedError

    def prepare(self):
        self.ctx.require_layer(self.what)
        if self.export_selected_layer:
            _export_layer(self.ctx.image, self.ctx.layers[0], self.ctx.path("cache.png"))
        else:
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
    export_selected_layer = True

    def prepare(self):
        installed = installed_sr_models(self.ctx.config_path_output["weight_path"])
        if self.params["sr_model"] not in installed:
            have = ", ".join(installed) or "none"
            hint = " Say 'install gigagan' to download it." if self.params["sr_model"] == "gigagan" else ""
            raise ActionError(f"{self.params['sr_model']} isn't installed. Installed upscaling models: {have}.{hint}")
        self.ctx.device_for(self.params)
        super().prepare()

    def run_params(self):
        return {
            "device_name": self.ctx.device_for(self.params),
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
        self.ctx.device_for(self.params)
        self.points, self.labels, self.box = _selection_prompts(self.ctx.image)
        self.mode = "prompt" if self.points or self.box else "everything"
        super().prepare()

    def run_params(self):
        request = {"device_name": self.ctx.device_for(self.params), "model_name": self.model, "mode": self.mode}
        if self.params.get("output"):
            request["output"] = self.params["output"]  # sam_ov keeps a cutout's transparency only for 'layer'
        if self.mode == "prompt":
            request.update(points=self.points, labels=self.labels, box=self.box)
        return request

    def used(self):
        """' (SlimSAM-77 on CPU)': the model and device that did the work."""
        name = SEG_MODELS.get(self.model, {}).get("name", self.model)
        return f" ({name} on {self.ctx.device_for(self.params)})"

    def load_result(self, path):
        if not self.ctx.image.is_valid():
            _open_as_new_image(path, self.layer_name)
            return f"Target image was closed; segmentation opened as a new image{self.used()}."
        if self.mode == "everything":
            _add_png_as_layer(self.ctx.image, path, self.layer_name, opacity=60)
            message = f"Segmentation layer added with every object found{self.used()}."
            if self.params.get("object_hint"):
                message += " To isolate one object, select it or mark it with a path, then ask again."
            return message
        if self.params.get("output") == "layer":
            _add_png_as_layer(self.ctx.image, path, self.layer_name)
            return f"Segmented object added as a cutout layer{self.used()}."
        _select_from_png(self.ctx.image, path, self.layer_name)
        return f"Segmented object selected and saved as an Image Segmentation channel{self.used()}."


def _install_choices(entries, limit=8):
    names = [f"- {entry['name']}" for entry in entries[:limit]]
    if len(entries) > limit:
        names.append(f"- and {len(entries) - limit} more")
    return "\n".join(names)


def _ensure_model_manager(python_path):
    from model_management_window import ensure_model_management_server  # imports GTK, so only inside GIMP

    try:
        ensure_model_management_server(python_path)
    except RuntimeError as e:
        raise ActionError(f"The model manager did not start: {e}") from e


# ---------------------------------------------------------------- Model installs

INSTALL_POLL_S = 2
INSTALL_LOST_POLLS = 5
INSPECT_TIMEOUT_S = 120
_sam_installs = {}  # model or repo -> the installer process this plug-in started


def _stderr_tail(text, lines=4):
    kept = [line.rstrip() for line in (text or "").splitlines() if line.strip() and not any(n in line for n in _LOG_NOISE)]
    return "\n".join(kept[-lines:])


def inspect_repo(config_path_output, repo):
    """Ask hf_model_install.py what a Hugging Face repo is (size, licence, installable?). Blocks: call it off the main thread."""
    command = [
        config_path_output["python_path"], os.path.join(TOOLS_DIR, "hf_model_install.py"),
        "inspect", repo, "--weights", config_path_output["weight_path"],
    ]
    try:
        result = subprocess.run(
            command, creationflags=_creationflags(), capture_output=True, text=True, timeout=INSPECT_TIMEOUT_S
        )
    except subprocess.TimeoutExpired as e:
        raise ActionError(f"Hugging Face did not answer within {INSPECT_TIMEOUT_S} seconds.") from e
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError) as e:
        detail = _stderr_tail(result.stderr)
        raise ActionError(f"Could not check {repo} on Hugging Face." + (f"\n{detail}" if detail else "")) from e


def inspection_problem(info):
    """Why an inspected repo cannot be installed, or None when it can."""
    if info.get("error"):
        return info["error"]
    if not info.get("supported"):
        return info.get("reason") or "This repo cannot be installed."
    return None


class _InstallJob:
    """
    Starts a model download and returns at once; watch() then follows it on a thread of its own and posts
    progress into the chat, so a multi-gigabyte download does not lock the chat panel.
    Image models install through the model manager server, segmentation models through sam_ov.py --convert,
    and pre-exported OpenVINO repos through hf_model_install.py (inspected before the confirmation card).
    The id handed to the manager always comes from the manager's own installable list, never from the user's text.
    """

    def __init__(self, ctx, params):
        self.ctx = ctx
        self.query = params["model"]
        self.inspection = params.get("inspect")
        self.target = None
        self.message = ""
        self.watching = False
        self.proc = None

    def prepare(self):
        pass  # nothing to read from GIMP

    def _install_files(self, kind):
        """Status and log files of this install alone: two installs at once must not read or delete each other's."""
        install_id = uuid.uuid4().hex[:12]
        return (self.ctx.path(f"chat_{kind}_install_{install_id}_status.json"),
                self.ctx.path(f"chat_{kind}_install_{install_id}.log"))

    def work(self, progress):
        python_path = self.ctx.config_path_output["python_path"]
        kind, found = resolve_install_target(self.query, [])
        if kind == "match" and found["kind"] == "hf_repo":
            self.target = found
            self._start_repo(progress)
            return
        if kind == "unknown":
            progress("Contacting the model manager...")
            _ensure_model_manager(python_path)
            try:
                _installed, installable = install_client.fetch_model_details()
            except install_client.InstallClientError as e:
                raise ActionError(str(e)) from e
            kind, found = resolve_install_target(self.query, installable)
            if kind == "unknown":
                offered = [
                    {"name": item["name"]} for item in installable if item.get("install_status") != "installed"
                ]
                hint = f"\nModels you can install:\n{_install_choices(offered)}" if offered else ""
                raise ActionError(
                    f'I couldn\'t find a model matching "{self.query}" in the catalog. To install from Hugging Face, '
                    f"give the repo, for example 'install OpenVINO/some-model-ov'.{hint}"
                )
        if kind == "ambiguous":
            raise ActionError(
                f'"{self.query}" matches several models. Say which one:\n{_install_choices(found)}'
            )
        self.target = found
        if found["kind"] == "segmentation":
            self._start_segmentation(progress)
        elif found["kind"] == "super_resolution":
            self._start_gigagan(progress)
        else:
            self._start_image(progress)

    def _start_image(self, progress):
        name, model_id = self.target["name"], self.target["id"]
        if self.target["status"] == "installed":
            self.message = f"{name} is already installed."
            return
        progress(f"Starting the download of {name}...")
        try:
            started = install_client.start_install(model_id)
        except install_client.InstallClientError as e:
            raise ActionError(str(e)) from e
        self.watching = True
        if started:
            self.message = f"Started installing {name}. Progress will show here; you can keep chatting meanwhile."
        else:
            self.message = f"{name} is already being installed. Progress will show here."

    def _start_segmentation(self, progress):
        model, name = self.target["id"], self.target["name"]
        weight_path = self.ctx.config_path_output["weight_path"]
        if model in installed_seg_models(weight_path):
            self.message = f"{name} is already installed."
            return
        running = _sam_installs.get(model)
        if running is not None and running.poll() is None:
            self.message = f"{name} is already being installed; it will be ready when the download finishes."
            return
        progress(f"Starting the download of {name}...")
        self.status_path, self.log_path = self._install_files("sam")
        command = [
            self.ctx.config_path_output["python_path"],
            os.path.join(TOOLS_DIR, "sam_ov.py"),
            "--convert", model,
            "--status-file", self.status_path,
        ]
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen(
                command, creationflags=_creationflags(), stdout=log, stderr=subprocess.STDOUT
            )
        _sam_installs[model] = self.proc
        self.watching = True
        self.message = (
            f"Started installing {name}. It is downloaded and converted in the background; "
            "progress will show here and you can keep chatting meanwhile."
        )

    def _start_gigagan(self, progress):
        """GigaGAN is converted by gigagan_chat_install.py (which uses the plug-in's gigagan_run_ov.convert_model)."""
        name = self.target["name"]
        weight_path = self.ctx.config_path_output["weight_path"]
        python_path = self.ctx.config_path_output["python_path"]
        if "gigagan" in installed_sr_models(weight_path):
            self.message = f"{name} is already installed."
            return
        running = _sam_installs.get("gigagan")
        if running is not None and running.poll() is None:
            self.message = f"{name} is already being installed; it will be ready when the download finishes."
            return
        if not os.path.isfile(os.path.join(TOOLS_DIR, "openvino_common", "gigagan_run_ov.py")):
            raise ActionError(
                "This install of the plug-ins has no GigaGAN support (gigagan_run_ov.py is missing). "
                "Update the plug-ins to a version that includes GigaGAN, then try again."
            )
        # Converting needs the aura-sr package. Chat never installs packages itself, so say how to get it.
        have_aura = subprocess.run(
            [python_path, "-c", "import aura_sr"], creationflags=_creationflags(), capture_output=True
        ).returncode == 0
        if not have_aura:
            raise ActionError(
                "GigaGAN needs the aura-sr package in the plug-ins' Python environment, which is missing. "
                f'Install it with: "{python_path}" -m pip install aura-sr   then ask me again.'
            )
        progress(f"Starting the download of {name}...")
        self.status_path, self.log_path = self._install_files("gigagan")
        command = [
            python_path,
            os.path.join(TOOLS_DIR, "gigagan_chat_install.py"),
            "--weights", weight_path,
            "--status-file", self.status_path,
        ]
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen(command, creationflags=_creationflags(), stdout=log, stderr=subprocess.STDOUT)
        _sam_installs["gigagan"] = self.proc
        self.watching = True
        self.message = (
            f"Started installing {name} (about 2.4 GB). It is downloaded and converted in the background; "
            "progress will show here and you can keep chatting meanwhile."
        )

    def _start_repo(self, progress):
        repo = self.target["id"]
        info = self.inspection
        if not info or info.get("repo") != repo:
            progress(f"Checking {repo} on Hugging Face...")
            info = inspect_repo(self.ctx.config_path_output, repo)
        problem = inspection_problem(info)
        if problem:
            raise ActionError(problem)
        running = _sam_installs.get(repo)
        if running is not None and running.poll() is None:
            self.message = f"{repo} is already being installed."
            return
        progress(f"Starting the download of {repo}...")
        self.status_path, self.log_path = self._install_files("hf")
        command = [
            self.ctx.config_path_output["python_path"],
            os.path.join(TOOLS_DIR, "hf_model_install.py"),
            "install", repo,
            "--weights", self.ctx.config_path_output["weight_path"],
            "--revision", info["revision"],  # exactly the version that was shown on the card
            "--status-file", self.status_path,
        ]
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen(command, creationflags=_creationflags(), stdout=log, stderr=subprocess.STDOUT)
        _sam_installs[repo] = self.proc
        self.watching = True
        self.message = (
            f"Started installing {repo} ({info.get('size_text', 'unknown size')}). "
            "Progress will show here and you can keep chatting meanwhile."
        )

    def finish(self):
        return self.message

    def abort(self):
        pass

    def watch(self, post):
        """Runs on a worker thread until the install ends; `post(kind, text)` writes a chat line."""
        if self.target["kind"] == "segmentation":
            self._watch_process(post, self._segmentation_ready, "is installed and ready to use.")
        elif self.target["kind"] == "super_resolution":
            self._watch_process(post, self._gigagan_ready, "is installed. Use it with 'upscale this with gigagan'.")
        elif self.target["kind"] == "hf_repo":
            self._watch_process(post, self._repo_ready, self._repo_done_text)
        else:
            self._watch_image(post)

    def _gigagan_ready(self):
        return "gigagan" in installed_sr_models(self.ctx.config_path_output["weight_path"])

    def _segmentation_ready(self):
        return self.target["id"] in installed_seg_models(self.ctx.config_path_output["weight_path"])

    def _installed_folder(self):
        """The model folder named on the installer's last 'Installed <repo> as <folder>' line."""
        try:
            with open(self.log_path, "r", errors="replace") as f:
                lines = [line.strip() for line in f if line.startswith("Installed ")]
        except OSError:
            return None
        return lines[-1].rsplit("/", 1)[-1] if lines else None

    def _repo_ready(self):
        folder = self._installed_folder()
        weights = self.ctx.config_path_output["weight_path"]
        return bool(folder) and os.path.isfile(os.path.join(weights, "stable-diffusion-ov", folder, "model_index.json"))

    def _repo_done_text(self):
        folder = self._installed_folder()
        return f"is installed as {folder}. Use it by name, for example 'generate a castle with {folder}'."

    def _watch_image(self, post):
        name, model_id = self.target["name"], self.target["id"]
        last, lost = None, 0
        while True:
            time.sleep(INSTALL_POLL_S)
            try:
                status = install_client.install_status(model_id)
            except install_client.InstallClientError as e:
                lost += 1
                if lost >= INSTALL_LOST_POLLS:
                    post("error", f"Lost contact with the model manager while installing {name}: {e}")
                    return
                continue
            state = status["state"]
            if state == "unknown":
                lost += 1  # the manager has no record of it (yet)
                if lost >= INSTALL_LOST_POLLS:
                    post("error", f"The model manager has no record of the {name} install.")
                    return
                continue
            lost = 0
            if state == install_client.STATE_COMPLETED:
                post("result", f"{name} is installed and ready to use.")
                return
            if state == install_client.STATE_CANCELLED:
                post("system", f"The {name} install was cancelled.")
                return
            if state == install_client.STATE_FAILED:
                post("error", self._image_failure(name, model_id))
                return
            marker = (state, int(status["percent"] // 10))
            if marker != last:
                last = marker
                post("system", f"{name}: {status['status']} ({int(status['percent'])}%)")

    @staticmethod
    def _image_failure(name, model_id):
        try:
            summary, details = install_client.error_details(model_id)
        except install_client.InstallClientError:
            return f"Installing {name} failed."
        lines = [line for line in details.strip().splitlines() if line.strip()]
        return f"Installing {name} failed: {summary}\n" + "\n".join(lines[-4:])

    def _watch_process(self, post, is_ready, done_text):
        """Follow an installer subprocess through its status file; `done_text` is a str or a callable giving one."""
        name = self.target["name"]
        last = None
        while self.proc.poll() is None:
            time.sleep(INSTALL_POLL_S)
            try:
                with open(self.status_path, "r") as f:
                    status = json.load(f)
            except (OSError, ValueError):
                continue
            fraction = status.get("progress")
            marker = (status.get("message"), int(fraction * 10) if isinstance(fraction, (int, float)) else None)
            if marker != last and status.get("message"):
                last = marker
                percent = f" ({int(fraction * 100)}%)" if isinstance(fraction, (int, float)) else ""
                post("system", f"{name}: {status['message']}{percent}")
        if self.proc.returncode == 0 and is_ready():
            post("result", f"{name} {done_text() if callable(done_text) else done_text}")
            for path in (self.status_path, self.log_path):  # kept after a failure, for the log tail
                try:
                    os.remove(path)
                except OSError:
                    pass
        else:
            post("error", f"Installing {name} failed.\n{_log_tail(self.log_path)}")


def create_job(action, params, ctx):
    """`params` must already be validated with chat_actions_schema.validate_action."""
    if action == "install_model":
        return _InstallJob(ctx, params)
    if action == "generate_image":
        return _SDJob(ctx, params, img2img=False)
    if action == "img2img":
        return _SDJob(ctx, params, img2img=True)
    if action == "inpaint":
        return _SDJob(ctx, params, img2img=False, inpaint=True)
    if action == "super_resolution":
        return _SuperResolutionJob(ctx, params)
    if action == "segment":
        return _SegmentJob(ctx, params)
    raise ActionError(f"Unknown action: {action}")
