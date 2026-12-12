#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
GigaGAN 4x super resolution with OpenVINO.

Adobe has not released GigaGAN weights, so this uses AuraSR-v2 (fal/AuraSR-v2,
Apache-2.0), an open GigaGAN-based upsampler. Its Hugging Face checkpoint is
converted once to an OpenVINO IR model:
  * gigagan.xml - lowres_image (4 x 3 x 64 x 64, RGB in [0, 1])
    -> highres_image (4 x 3 x 256 x 256, RGB in [0, 1])

GigaGAN modulates its convolution weights with a style vector computed from
random noise. A fixed style is baked into the model, so all tiles match and the
modulated weights fold into ordinary convolutions (which the NPU also supports).

Images are upscaled in overlapping 64x64 tiles that are feather-blended together.
"""

import json
import os
import shutil
import threading
import warnings

import numpy as np
import openvino as ov

MODEL_REPO = "fal/AuraSR-v2"
DOWNLOAD_MB = 2356
MODEL_FILE = "gigagan.xml"
TILE = 64
SCALE = 4
STYLE_DIM = 128
STYLE_SEED = 0
TILE_OVERLAP = 16
BATCH = 4
INPUT_NOISE_SCALE = 0.001


def model_dir(weight_path):
    return os.path.join(weight_path, "superresolution-ov", "gigagan-aurasr-v2")


def model_path(weight_path):
    return os.path.join(model_dir(weight_path), MODEL_FILE)


def is_model_converted(weight_path):
    d = model_dir(weight_path)
    return all(os.path.isfile(os.path.join(d, f)) for f in ("gigagan.xml", "gigagan.bin"))


def _print_status(message, progress=None):
    print(message, flush=True)


def _folder_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def convert_model(weight_path, status=_print_status):
    """Download the AuraSR-v2 (GigaGAN) checkpoint from Hugging Face and convert it to OpenVINO IR."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    try:
        from aura_sr import AdaptiveConv2DMod, UnetUpsampler, get_same_padding
    except ImportError as e:
        raise ImportError("GigaGAN needs the aura-sr package to convert the model: pip install aura-sr") from e

    out_dir = model_dir(weight_path)
    # Each process builds the model in its own folder, so installs from GIMP and model_setup.py
    # at the same time cannot delete each other's files.
    tmp_dir = f"{out_dir}_tmp_{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    shutil.rmtree(out_dir + "_tmp", ignore_errors=True)  # left by earlier versions
    os.makedirs(tmp_dir)
    # The download is kept until the model is installed, so a failed install can be retried
    # without downloading the checkpoint again; Hugging Face also resumes partial downloads.
    # Its file locks let installs at the same time share it.
    cache_dir = out_dir + "_download"

    try:
        total = DOWNLOAD_MB * 2**20
        done = threading.Event()

        def report_download():
            # snapshot_download has no usable progress callback, so watch the cache grow.
            while not done.wait(0.5):
                size = _folder_size(cache_dir)
                status(f"Downloading... ({size / 2**20:.0f} / {total / 2**20:.0f} MB)", min(size / total, 0.99))

        status(f"Downloading {MODEL_REPO}...", 0.0)
        reporter = threading.Thread(target=report_download, daemon=True)
        reporter.start()
        try:
            src = snapshot_download(MODEL_REPO, allow_patterns=["config.json", "model.safetensors"], cache_dir=cache_dir)
        finally:
            done.set()
            reporter.join()

        status("Loading the downloaded model...")
        with open(os.path.join(src, "config.json"), "r") as f:
            config = json.load(f)
        # AuraSR.from_pretrained always places the model on CUDA, so build the generator directly.
        upsampler = UnetUpsampler(**config)
        upsampler.load_state_dict(load_file(os.path.join(src, "model.safetensors")), strict=True)
        upsampler.eval()

        class Generator(torch.nn.Module):
            def __init__(self, upsampler):
                super().__init__()
                self.upsampler = upsampler
                noise = np.random.default_rng(STYLE_SEED).standard_normal((1, STYLE_DIM), dtype=np.float32)
                self.register_buffer("noise", torch.from_numpy(noise))

            def forward(self, lowres_image):
                noise = self.noise.expand(lowres_image.shape[0], -1)
                return self.upsampler(lowres_image=lowres_image, noise=noise).clamp(0, 1)

        def shared_style_conv(self, fmap, mod=None, kernel_mod=None):
            # Same as AdaptiveConv2DMod.forward when every batch item has the same style, but it
            # modulates one set of weights instead of folding the batch into a grouped convolution.
            weights = self.weights
            if self.adaptive:
                kernel_attn = kernel_mod[:1].softmax(dim=-1).reshape(1, -1, 1, 1, 1, 1)
                weights = (weights.unsqueeze(0) * kernel_attn).sum(dim=1)
            weights = weights * (mod[:1].reshape(1, 1, -1, 1, 1) + 1)
            if self.demod:
                weights = weights * (weights ** 2).sum(dim=(2, 3, 4), keepdim=True).clamp(min=self.eps).rsqrt()
            padding = get_same_padding(fmap.shape[-2], self.kernel, self.dilation, self.stride)
            return torch.nn.functional.conv2d(fmap, weights[0], padding=padding)

        status("Converting GigaGAN to OpenVINO...")
        # The upsampler adds tiny random noise to its input. Random ops cannot be exported,
        # so it is disabled here and added to the input at inference time instead.
        randn_like = torch.randn_like
        conv_forward = AdaptiveConv2DMod.forward
        torch.randn_like = torch.zeros_like
        AdaptiveConv2DMod.forward = shared_style_conv
        try:
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore", torch.jit.TracerWarning)
                ov_model = ov.convert_model(
                    Generator(upsampler),
                    example_input=torch.rand(BATCH, 3, TILE, TILE),
                    input=[("lowres_image", ov.PartialShape([BATCH, 3, TILE, TILE]), ov.Type.f32)],
                )
        finally:
            torch.randn_like = randn_like
            AdaptiveConv2DMod.forward = conv_forward
        ov_model.outputs[0].get_tensor().set_names({"highres_image"})
        ov.save_model(ov_model, os.path.join(tmp_dir, MODEL_FILE), compress_to_fp16=True)
        del ov_model

        with open(os.path.join(tmp_dir, "gigagan_model.json"), "w") as f:
            json.dump({"repo": MODEL_REPO, "style_seed": STYLE_SEED, "config": config}, f)
        shutil.rmtree(out_dir, ignore_errors=True)
        try:
            os.replace(tmp_dir, out_dir)
        except OSError:
            # Another install finished in between; replace its copy.
            shutil.rmtree(out_dir, ignore_errors=True)
            os.replace(tmp_dir, out_dir)
        shutil.rmtree(cache_dir, ignore_errors=True)
        status("GigaGAN model installed.", 1.0)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _tile_starts(size, tile, stride):
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] != size - tile:
        starts.append(size - tile)
    return starts


def _blend_window(size, ramp):
    """Weights that fade out towards the tile borders, so overlapping tiles blend smoothly."""
    dist = np.minimum(np.arange(size), np.arange(size)[::-1]) + 0.5
    ramp_1d = np.clip(dist / ramp, 1e-3, 1.0).astype(np.float32)
    return np.outer(ramp_1d, ramp_1d)


class GigaGANOV:
    def __init__(self, weight_path, device="CPU", status=_print_status):
        if not is_model_converted(weight_path):
            convert_model(weight_path, status=status)
        status("Loading GigaGAN model...")
        core = ov.Core()
        if "GPU" not in device.upper():
            core.set_property({"CACHE_DIR": os.path.join(model_dir(weight_path), "cache")})
        model = core.read_model(model_path(weight_path))
        config = None
        if device == "NPU":
            config = {"NPU_USE_NPUW": "YES", "NPUW_FOLD": "YES", "NPUW_PARALLEL_COMPILE": "YES"}
        self.compiled = core.compile_model(model, device, config) if config else core.compile_model(model, device)
        self.request = self.compiled.create_infer_request()

    def upscale(self, image, seed=0, progress=None):
        """Upscale an RGB uint8 H x W x 3 image 4x. Returns an RGB uint8 4H x 4W x 3 image."""
        h, w = image.shape[:2]
        rng = np.random.default_rng(seed)
        x = image[:, :, :3].astype(np.float32) / 255.0

        # Images smaller than a tile are padded up to the tile size.
        pad_h, pad_w = max(TILE - h, 0), max(TILE - w, 0)
        if pad_h or pad_w:
            x = np.pad(x, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect" if min(h, w) > 1 else "edge")
        ph, pw = x.shape[:2]
        x = x.transpose(2, 0, 1)

        stride = TILE - TILE_OVERLAP
        positions = [(ty, tx) for ty in _tile_starts(ph, TILE, stride) for tx in _tile_starts(pw, TILE, stride)]
        out_tile = TILE * SCALE
        window = _blend_window(out_tile, TILE_OVERLAP * SCALE)
        out = np.zeros((3, ph * SCALE, pw * SCALE), dtype=np.float32)
        weights = np.zeros((ph * SCALE, pw * SCALE), dtype=np.float32)

        for i in range(0, len(positions), BATCH):
            batch_pos = positions[i:i + BATCH]
            tiles = np.zeros((BATCH, 3, TILE, TILE), dtype=np.float32)
            for b, (ty, tx) in enumerate(batch_pos):
                tiles[b] = x[:, ty:ty + TILE, tx:tx + TILE]
            tiles = np.clip(tiles + rng.standard_normal(tiles.shape, dtype=np.float32) * INPUT_NOISE_SCALE, 0, 1)
            result = self.request.infer({"lowres_image": tiles})[self.compiled.output(0)]
            for b, (ty, tx) in enumerate(batch_pos):
                oy, ox = ty * SCALE, tx * SCALE
                out[:, oy:oy + out_tile, ox:ox + out_tile] += result[b] * window
                weights[oy:oy + out_tile, ox:ox + out_tile] += window
            if progress:
                progress(min(i + BATCH, len(positions)) / len(positions))

        # In place: at 4x, each full-size float copy of a large image takes gigabytes.
        out /= weights
        del weights
        np.clip(out, 0, 1, out=out)
        out *= 255
        out += 0.5
        return out[:, :h * SCALE, :w * SCALE].transpose(1, 2, 0).astype(np.uint8)


def run(image, weight_path, device="CPU", status=_print_status):
    """Upscale an RGB uint8 image 4x with GigaGAN, converting the model first if needed."""
    return GigaGANOV(weight_path, device, status=status).upscale(image)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Install the GigaGAN (AuraSR-v2) super resolution model for OpenVINO")
    parser.add_argument("--weight-path", help="Plugin weights folder (default: from gimp_openvino_config.json, "
                                              "or the weights folder of the models folder)")
    parser.add_argument("--force", action="store_true", help="convert the model again even if it is installed")
    args = parser.parse_args()
    if args.weight_path is None:
        from gimpopenvino.plugins.openvino_utils.tools.tools_utils import base_model_dir, get_weight_path
        try:
            args.weight_path = get_weight_path()
        except FileNotFoundError:
            # Run from a source checkout, which has no gimp_openvino_config.json: use the
            # models folder the installer and model_setup.py use.
            args.weight_path = os.path.join(base_model_dir, "weights")
    if is_model_converted(args.weight_path) and not args.force:
        print(f"GigaGAN is already installed in {model_dir(args.weight_path)} (use --force to convert it again).")
    else:
        convert_model(args.weight_path)
