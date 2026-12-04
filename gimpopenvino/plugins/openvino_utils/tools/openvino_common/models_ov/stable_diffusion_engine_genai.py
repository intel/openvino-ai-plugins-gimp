# Copyright(C) 2022-2023 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import os
import re
import shutil

import numpy as np
import openvino as ov
from PIL import Image

from gimpopenvino.plugins.openvino_utils.tools.genai_models import check_size, open_pipeline

# Each output size of a size-configurable model is compiled separately, and a compiled
# Qwen-Image-2.1 size takes about 4 GB. Keep the compile caches of this many sizes.
MAX_CACHED_SIZES = 3


def size_cache_dir(cache_root, width, height):
    """Compile cache for one output size, pruning the least recently used other sizes."""
    current = cache_root / f"{width}x{height}"
    current.mkdir(parents=True, exist_ok=True)
    os.utime(current)  # most recently used
    try:
        sized = sorted((d for d in cache_root.iterdir() if d.is_dir() and re.fullmatch(r"\d+x\d+", d.name)),
                       key=lambda d: d.stat().st_mtime, reverse=True)
        for old in sized[MAX_CACHED_SIZES:]:
            shutil.rmtree(old, ignore_errors=True)
        for loose in cache_root.iterdir():
            if loose.is_file():  # compiled before caches were kept per size
                loose.unlink()
    except OSError:
        pass
    return current


class GenAIEngine:
    def __init__(self, model, devices, size=None):
        """size: (width, height) to compile a size-configurable model for, or None for its default."""
        self.model = model
        self.devices = devices
        self.pipe, self.spec = open_pipeline(model)
        if size is not None:
            self.spec = dict(self.spec, **check_size(self.spec, *size))
        self._compile(self.spec["guidance"])

    def _cache_dir(self):
        root = self.model.path / "cache"
        if not self.spec.get("size_configurable"):
            return root
        return size_cache_dir(root, self.spec["width"], self.spec["height"])

    def _compile(self, guidance):
        spec = self.spec
        self.static = spec["kind"] == "text-to-image" and min(spec["width"], spec["height"]) > 0
        if self.static:
            self.pipe.reshape(1, spec["height"], spec["width"], guidance)
        self.pipe.compile(*self.devices, CACHE_DIR=str(self._cache_dir()))
        self.with_cfg = guidance > 1

    def __call__(self, prompt, *, negative_prompt=None, num_inference_steps=None,
                 guidance_scale=None, seed=None, image_path=None, mask_path=None,
                 strength=1.0, callback=None, callback_userdata=None):
        spec = self.spec
        steps = spec["steps"] if num_inference_steps is None else num_inference_steps
        min_steps = spec.get("min_steps", 1)
        if steps < min_steps:
            raise ValueError(f"{self.model.name} requires at least {min_steps} inference steps")
        guidance = spec["guidance"] if guidance_scale is None else guidance_scale
        if not 0 <= guidance <= spec["max_guidance"]:
            raise ValueError(f"Guidance must be between 0 and {spec['max_guidance']}")
        if self.static and (guidance > 1) != self.with_cfg:
            # Classifier-free guidance changes the static denoiser batch size.
            self.pipe, _ = open_pipeline(self.model)
            self._compile(guidance)
        kwargs = {"num_inference_steps": steps, "guidance_scale": guidance}
        if seed is not None:
            kwargs["rng_seed"] = int(seed)
        negative_prompt = negative_prompt or spec.get("default_negative_prompt")
        if negative_prompt and spec["negative_prompt"] and guidance > 1:
            kwargs["negative_prompt"] = negative_prompt
        if callback:
            def on_step(step, total, latent):
                callback(step, callback_userdata)
                return False
            kwargs["callback"] = on_step

        inputs = []
        crop_box = None
        if spec["kind"] == "inpainting":
            if not image_path or not mask_path:
                raise ValueError("Inpainting requires both an image and a mask")
            with Image.open(image_path) as image, Image.open(mask_path) as mask:
                if image.size != mask.size:
                    raise ValueError("The mask must be the same size as the input image")
                width, height = image.size
                pad_width, pad_height = -width % 16, -height % 16
                image_pixels = np.asarray(image.convert("RGB"))
                mask_pixels = np.asarray(mask.convert("RGB"))
                if pad_width or pad_height:
                    padding = ((0, pad_height), (0, pad_width), (0, 0))
                    image_pixels = np.pad(image_pixels, padding, mode="edge")
                    mask_pixels = np.pad(mask_pixels, padding, mode="constant", constant_values=0)
                    crop_box = (0, 0, width, height)
                inputs = [ov.Tensor(pixels[None]) for pixels in (image_pixels, mask_pixels)]
                kwargs.update(strength=strength, width=width + pad_width, height=height + pad_height)
        elif self.static:
            kwargs.update(width=spec["width"], height=spec["height"])
        result = Image.fromarray(self.pipe.generate(prompt, *inputs, **kwargs).data[0])
        return result.crop(crop_box) if crop_box is not None else result
