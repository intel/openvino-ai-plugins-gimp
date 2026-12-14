#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Segment Anything (SAM and SAM 2) with OpenVINO.

The Hugging Face checkpoints are converted once to two OpenVINO IR models:
  * encoder.xml - image encoder, 1x3x1024x1024 -> 1x256x64x64 image embeddings
    (SAM 2 also outputs the high-resolution features feat_s0 and feat_s1)
  * decoder.xml - prompt encoder + mask decoder. Takes the encoder outputs,
    point coordinates (B x N x 2, in 1024-scale input space) and point labels
    (B x N: -1 padding, 0 background, 1 foreground, 2 box top-left,
    3 box bottom-right) and returns 4 low-res mask logits (B x 4 x 256 x 256)
    and their predicted IoU scores (B x 4). Mask 0 is the single-mask output,
    masks 1-3 are the multimask outputs.

SAM letterboxes the image into the 1024x1024 input (longest side scaled to 1024),
SAM 2 stretches it to 1024x1024.
"""

import hashlib
import json
import os
import shutil
import threading
import warnings

import cv2
import numpy as np
import openvino as ov

# The model catalog is shared with the GIMP-side plugin, which cannot import this module.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sam_models.json"), "r") as _f:
    SAM_MODELS = json.load(_f)
DEFAULT_SAM_MODEL = "slimsam-77"

INPUT_SIZE = 1024
LOWRES_SIZE = 256
PIXEL_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
PIXEL_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
# Everything mode keeps at most this many masks, the ones with the best predicted IoU. Duplicates are
# removed, and the limit applied, whenever twice as many candidates have built up, which bounds memory
# at about 2 x 1024 x 128 KB of low-res logits.
MAX_MASKS = 1024


def model_dir(weight_path, model_name):
    return os.path.join(weight_path, "sam-ov", model_name)


def staging_dir(weight_path, model_name, staging_id=None):
    """
    Where an install builds the model. Each install has its own, so installs of the same model from
    GIMP and from model_setup.py at the same time cannot delete each other's files. The model
    installer window passes its own ID, so it can remove the folder when an install is cancelled;
    the default is the process ID.
    """
    return f"{model_dir(weight_path, model_name)}_tmp_{os.getpid() if staging_id is None else staging_id}"


def is_model_converted(weight_path, model_name):
    d = model_dir(weight_path, model_name)
    return all(os.path.isfile(os.path.join(d, f)) for f in ("encoder.xml", "encoder.bin", "decoder.xml", "decoder.bin"))


def parse_model_list(models):
    """Parse a comma/space separated list of model names, or "all"."""
    names = [m for m in models.replace(",", " ").split() if m]
    if "all" in names:
        return list(SAM_MODELS)
    unknown = [m for m in names if m not in SAM_MODELS]
    if unknown:
        raise ValueError(f"Unknown image segmentation model(s): {', '.join(unknown)}. "
                         f"Choose from: {', '.join(SAM_MODELS)} or all")
    return names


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


def convert_model(weight_path, model_name, status=_print_status, staging_id=None):
    """Download a SAM / SAM 2 checkpoint from Hugging Face and convert it to OpenVINO IR."""
    import torch
    from huggingface_hub import snapshot_download

    if model_name not in SAM_MODELS:
        raise ValueError(f"Unknown image segmentation model: {model_name}")
    repo = SAM_MODELS[model_name]["repo"]
    sam2 = SAM_MODELS[model_name]["arch"] == "sam2"
    out_dir = model_dir(weight_path, model_name)
    tmp_dir = staging_dir(weight_path, model_name, staging_id)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    shutil.rmtree(out_dir + "_tmp", ignore_errors=True)  # left by earlier versions
    os.makedirs(tmp_dir)

    try:
        cache_dir = os.path.join(tmp_dir, "hf_cache")
        total = SAM_MODELS[model_name].get("download_mb", 0) * 2**20
        done = threading.Event()

        def report_download():
            # snapshot_download has no usable progress callback, so watch the cache grow.
            while not done.wait(0.5):
                size = _folder_size(cache_dir)
                status(f"Downloading... ({size / 2**20:.0f} / {total / 2**20:.0f} MB)",
                       min(size / total, 0.99) if total else None)

        status(f"Downloading {repo}...", 0.0 if total else None)
        reporter = threading.Thread(target=report_download, daemon=True)
        reporter.start()
        try:
            src = snapshot_download(
                repo,
                allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
                cache_dir=cache_dir,
            )
        finally:
            done.set()
            reporter.join()
        status("Loading the downloaded model...")
        if sam2:
            from transformers import Sam2Model as ModelClass
        else:
            from transformers import SamModel as ModelClass
        model = ModelClass.from_pretrained(src, attn_implementation="eager").eval()

        class Encoder(torch.nn.Module):
            def __init__(self, sam):
                super().__init__()
                self.sam = sam

            def forward(self, pixel_values):
                if sam2:
                    feat_s0, feat_s1, image_embeddings = self.sam.get_image_embeddings(pixel_values)
                    return image_embeddings, feat_s0, feat_s1
                return self.sam.vision_encoder(pixel_values)[0]

        class Decoder(torch.nn.Module):
            def __init__(self, sam):
                super().__init__()
                self.prompt_encoder = sam.prompt_encoder
                self.mask_decoder = sam.mask_decoder
                self.pe_matrix = (sam.shared_image_embedding if sam2 else sam.prompt_encoder.shared_embedding).positional_embedding
                self.register_buffer("image_pe", sam.get_image_wide_positional_embeddings())
                point_embed = self.prompt_encoder.point_embed
                self.register_buffer("point_embed_weights", (
                    point_embed.weight if sam2 else torch.cat([e.weight for e in point_embed])
                ).detach().clone())

            def embed_points(self, point_coords, point_labels):
                coords = (point_coords + 0.5) / INPUT_SIZE
                coords = (2 * coords - 1) @ self.pe_matrix
                coords = 2 * np.pi * coords
                emb = torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)
                labels = point_labels[..., None]
                emb = torch.where(labels == -1, self.prompt_encoder.not_a_point_embed.weight, emb)
                for i, weight in enumerate(self.point_embed_weights):
                    emb = emb + (labels == i).to(emb.dtype) * weight
                return emb

            def forward(self, image_embeddings, point_coords, point_labels, feat_s0=None, feat_s1=None):
                md = self.mask_decoder
                sparse = self.embed_points(point_coords, point_labels)  # B x N x C
                batch = sparse.shape[0]
                dense = self.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1)

                output_tokens = [md.iou_token.weight, md.mask_tokens.weight]
                if sam2:
                    output_tokens.insert(0, md.obj_score_token.weight)
                output_tokens = torch.cat(output_tokens, dim=0)
                tokens = torch.cat([output_tokens[None].expand(batch, -1, -1), sparse], dim=1)[None]

                src = (image_embeddings + dense).expand(batch, -1, -1, -1)
                pos = self.image_pe.expand(batch, -1, -1, -1)
                hs, src = md.transformer(
                    point_embeddings=tokens,
                    image_embeddings=src,
                    image_positional_embeddings=pos,
                    attention_similarity=None,
                )
                first = 1 if sam2 else 0
                iou_token_out = hs[:, :, first, :]
                mask_tokens_out = hs[:, :, first + 1:first + 1 + md.num_mask_tokens, :]

                _, c, h, w = image_embeddings.shape
                src = src.transpose(2, 3).reshape(batch, c, h, w)
                if sam2:
                    up = md.upscale_conv1(src) + feat_s1
                    up = md.activation(md.upscale_layer_norm(up))
                    up = md.activation(md.upscale_conv2(up) + feat_s0)
                else:
                    up = md.upscale_conv1(src)
                    up = md.activation(md.upscale_layer_norm(up))
                    up = md.activation(md.upscale_conv2(up))

                hyper_in = torch.stack(
                    [mlp(mask_tokens_out[:, :, i, :]) for i, mlp in enumerate(md.output_hypernetworks_mlps)], dim=2
                )
                _, uc, uh, uw = up.shape
                masks = (hyper_in @ up.reshape(1, batch, uc, uh * uw)).reshape(batch, -1, uh, uw)
                iou_pred = md.iou_prediction_head(iou_token_out).reshape(batch, -1)
                return masks, iou_pred

        with torch.no_grad(), warnings.catch_warnings():
            # Tracing warns about shape-dependent Python branches, which are fixed for a 1024x1024 input.
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            status("Converting image segmentation encoder to OpenVINO...")
            encoder = ov.convert_model(
                Encoder(model),
                example_input=torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE),
                input=[ov.PartialShape([1, 3, INPUT_SIZE, INPUT_SIZE])],
            )
            for output, name in zip(encoder.outputs, ("image_embeddings", "feat_s0", "feat_s1")):
                output.get_tensor().set_names({name})
            ov.save_model(encoder, os.path.join(tmp_dir, "encoder.xml"))
            del encoder

            status("Converting image segmentation decoder to OpenVINO...")
            dummy = Encoder(model)(torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE))
            dummy = dummy if sam2 else (dummy,)
            example_input = {
                "image_embeddings": dummy[0],
                "point_coords": torch.zeros(2, 3, 2),
                "point_labels": torch.ones(2, 3),
            }
            inputs = [
                ("image_embeddings", ov.PartialShape(list(dummy[0].shape)), ov.Type.f32),
                ("point_coords", ov.PartialShape([-1, -1, 2]), ov.Type.f32),
                ("point_labels", ov.PartialShape([-1, -1]), ov.Type.f32),
            ]
            if sam2:
                for name, tensor in zip(("feat_s0", "feat_s1"), dummy[1:]):
                    example_input[name] = tensor
                    inputs.append((name, ov.PartialShape(list(tensor.shape)), ov.Type.f32))
            decoder = ov.convert_model(Decoder(model), example_input=example_input, input=inputs)
            decoder.outputs[0].get_tensor().set_names({"masks"})
            decoder.outputs[1].get_tensor().set_names({"iou_predictions"})
            ov.save_model(decoder, os.path.join(tmp_dir, "decoder.xml"))
            del decoder

        info = {"model_name": model_name, "repo": repo, "arch": SAM_MODELS[model_name]["arch"]}
        if sam2:
            md_config = model.config.mask_decoder_config
            info["stability_delta"] = md_config.dynamic_multimask_stability_delta
            info["stability_thresh"] = md_config.dynamic_multimask_stability_thresh
        with open(os.path.join(tmp_dir, "sam_model.json"), "w") as f:
            json.dump(info, f)
        shutil.rmtree(os.path.join(tmp_dir, "hf_cache"), ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        try:
            os.replace(tmp_dir, out_dir)
        except OSError:
            # Another install of this model finished in between; replace its copy.
            shutil.rmtree(out_dir, ignore_errors=True)
            os.replace(tmp_dir, out_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class SamOV:
    def __init__(self, weight_path, model_name=DEFAULT_SAM_MODEL, device="CPU", status=_print_status):
        if not is_model_converted(weight_path, model_name):
            convert_model(weight_path, model_name, status=status)
        status("Loading image segmentation model...")
        d = model_dir(weight_path, model_name)
        info_file = os.path.join(d, "sam_model.json")
        self.info = {"arch": SAM_MODELS[model_name]["arch"]}
        if os.path.isfile(info_file):
            with open(info_file) as f:
                self.info.update(json.load(f))
        self.sam2 = self.info["arch"] == "sam2"
        self.model_name = model_name
        self.device = device
        self._core = ov.Core()
        self._encoder_path = os.path.join(d, "encoder.xml")
        self._encoder = None
        # The decoder has dynamic shapes, which the NPU does not support.
        decoder_device = "CPU" if "NPU" in device else device
        self.decoder = self._core.compile_model(os.path.join(d, "decoder.xml"), decoder_device)
        self.features = None
        self.original_size = None
        self.resized_size = None

    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = self._core.compile_model(self._encoder_path, self.device)
        return self._encoder

    def preprocess(self, image):
        """image: HxWx3 RGB uint8 -> 1x3x1024x1024 float32."""
        h, w = image.shape[:2]
        if self.sam2:
            nh, nw = INPUT_SIZE, INPUT_SIZE
        else:
            scale = INPUT_SIZE / max(h, w)
            # At least one pixel, so very narrow images (1 x 4096, say) still work.
            nh, nw = max(int(h * scale + 0.5), 1), max(int(w * scale + 0.5), 1)
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        resized = (resized - PIXEL_MEAN) / PIXEL_STD
        padded = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.float32)
        padded[:nh, :nw] = resized
        return padded.transpose(2, 0, 1)[None], (h, w), (nh, nw)

    def set_image(self, image, cache_file=None):
        """Compute (or load cached) image features for an RGB uint8 image."""
        pixel_values, self.original_size, self.resized_size = self.preprocess(image)
        # Images of different shapes can have the same bytes, so the shape is part of the key. The
        # encoder weights' size and time identify the installed model, so a reinstall invalidates it.
        weights = os.stat(os.path.splitext(self._encoder_path)[0] + ".bin")
        key = "{}:{}:{}:{}:{}".format(hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest(),
                                      "x".join(map(str, image.shape)), self.model_name,
                                      weights.st_size, weights.st_mtime_ns)
        names = [output.get_any_name() for output in self.decoder.inputs
                 if output.get_any_name() not in ("point_coords", "point_labels")]
        if cache_file and os.path.isfile(cache_file):
            try:
                with np.load(cache_file) as cached:
                    if str(cached["key"]) == key:
                        self.features = {name: cached[name] for name in names}
                        return
            except Exception:
                pass
        result = self.encoder(pixel_values)
        self.features = {name: result[name] for name in names}
        if cache_file:
            # Write to a temporary file first, so a reader never sees a half-written cache.
            tmp_file = f"{cache_file}.{os.getpid()}.tmp"
            try:
                with open(tmp_file, "wb") as f:
                    np.savez(f, key=np.array(key), **self.features)
                os.replace(tmp_file, cache_file)
            except OSError:
                # The cache only saves time, so failing to write it is not an error.
                if os.path.isfile(tmp_file):
                    os.remove(tmp_file)

    def _to_input_coords(self, coords):
        coords = np.asarray(coords, dtype=np.float32).copy()
        h, w = self.original_size
        nh, nw = self.resized_size
        coords[..., 0] *= nw / w
        coords[..., 1] *= nh / h
        return coords

    def decode(self, point_coords, point_labels):
        """point_coords: B x N x 2 in input space, point_labels: B x N -> (B x 4 x 256 x 256 logits, B x 4 iou)."""
        result = self.decoder({
            **self.features,
            "point_coords": np.ascontiguousarray(point_coords, dtype=np.float32),
            "point_labels": np.ascontiguousarray(point_labels, dtype=np.float32),
        })
        return result["masks"], result["iou_predictions"]

    def _lowres_valid_size(self):
        nh, nw = self.resized_size
        return int(np.ceil(nh * LOWRES_SIZE / INPUT_SIZE)), int(np.ceil(nw * LOWRES_SIZE / INPUT_SIZE))

    def upscale_logits(self, lowres):
        """256x256 low-res logits -> logits at the original image size."""
        h, w = self.original_size
        nh, nw = self.resized_size
        if (nh, nw) != (INPUT_SIZE, INPUT_SIZE):
            # Remove SAM's letterbox padding at the input resolution: the resized image rarely
            # ends on a low-res pixel boundary, and cropping there would stretch padding into it.
            lowres = cv2.resize(lowres, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)[:nh, :nw]
        return cv2.resize(lowres, (w, h), interpolation=cv2.INTER_LINEAR)

    def predict(self, points=None, labels=None, box=None):
        """
        Segment from prompts given in original image pixel coordinates.

        points: list of (x, y); labels: list of 1 (foreground) / 0 (background);
        box: (x1, y1, x2, y2). Returns (HxW bool mask, predicted IoU score).
        """
        points = list(points or [])
        labels = list(labels or [])
        if not points and box is None:
            raise ValueError("Image segmentation needs at least one point or a box prompt.")
        coords = [list(p) for p in points]
        if box is not None:
            coords += [[box[0], box[1]], [box[2], box[3]]]
            labels += [2, 3]
        # SAM pads point-only prompts with a "not a point"; SAM 2 always adds it.
        if box is None or self.sam2:
            coords.append([0.0, 0.0])
            labels.append(-1)
        coords = self._to_input_coords(coords)[None]
        masks, iou = self.decode(coords, np.array([labels], dtype=np.float32))
        masks, iou = masks[0], iou[0]

        # A single point is ambiguous, so pick the best of the multimask outputs.
        if len(points) == 1 and box is None:
            best = 1 + int(np.argmax(iou[1:]))
        elif self.sam2 and _stability(masks[0], self.info.get("stability_delta", 0.05)) < \
                self.info.get("stability_thresh", 0.98):
            # SAM 2 falls back to the best multimask output when the single mask is unstable.
            best = 1 + int(np.argmax(iou[1:]))
        else:
            best = 0
        return self.upscale_logits(masks[best]) > 0.0, float(iou[best])

    def generate_masks(self, points_per_side=16, points_per_batch=64, pred_iou_thresh=None,
                       stability_score_thresh=0.92, stability_score_offset=1.0, nms_thresh=0.7,
                       min_mask_area_fraction=0.0002, progress=None):
        """
        Automatic mask generation from a grid of foreground points.

        Returns a list of masks, largest first. Call to_mask() on each to get it as an HxW bool
        array: masks are kept at low resolution, as full-resolution masks of a large image
        would need gigabytes of memory.
        """
        if pred_iou_thresh is None:
            # SAM 2 predicts lower IoU scores than SAM for equally good masks.
            pred_iou_thresh = 0.8 if self.sam2 else 0.86
        h, w = self.original_size
        lh, lw = self._lowres_valid_size()

        offset = 1.0 / (2 * points_per_side)
        grid = np.linspace(offset, 1 - offset, points_per_side)
        xs, ys = np.meshgrid(grid * w, grid * h)
        grid_points = self._to_input_coords(np.stack([xs.ravel(), ys.ravel()], axis=-1))

        candidates, scores, boxes = [], [], []

        def remove_duplicates():
            # _box_nms returns the kept candidates best first.
            keep = _box_nms(np.array(boxes, dtype=np.float32), np.array(scores, dtype=np.float32),
                            nms_thresh)[:MAX_MASKS]
            candidates[:] = [candidates[i] for i in keep]
            scores[:] = [scores[i] for i in keep]
            boxes[:] = [boxes[i] for i in keep]

        n_batches = int(np.ceil(len(grid_points) / points_per_batch))
        for b in range(n_batches):
            batch = grid_points[b * points_per_batch:(b + 1) * points_per_batch]
            coords = np.stack([batch, np.zeros_like(batch)], axis=1)
            labels = np.tile(np.array([[1, -1]], dtype=np.float32), (len(batch), 1))
            masks, iou = self.decode(coords, labels)
            masks = masks[:, 1:].reshape(-1, LOWRES_SIZE, LOWRES_SIZE)
            iou = iou[:, 1:].reshape(-1)

            keep = iou > pred_iou_thresh
            masks, iou = masks[keep], iou[keep]
            if len(masks):
                # Stability and boxes only look at the image, not at SAM's letterbox padding.
                valid = masks[:, :lh, :lw]
                inter = (valid > stability_score_offset).sum(axis=(1, 2))
                union = (valid > -stability_score_offset).sum(axis=(1, 2))
                stability = inter / np.maximum(union, 1)
                keep = stability > stability_score_thresh
                for m, s in zip(masks[keep], iou[keep]):
                    binary = m[:lh, :lw] > 0.0
                    ys_, xs_ = np.nonzero(binary)
                    if len(xs_) == 0:
                        continue
                    # Half precision is plenty for logits that are only compared with 0.
                    candidates.append(m.astype(np.float16))
                    scores.append(s)
                    boxes.append([xs_.min(), ys_.min(), xs_.max(), ys_.max()])
                if len(candidates) > 2 * MAX_MASKS:
                    remove_duplicates()
            if progress:
                progress((b + 1) / n_batches)

        if not candidates:
            return []
        remove_duplicates()

        # Sort by the area at low resolution, and drop masks that are too small.
        lowres_area_fraction = [(c[:lh, :lw] > 0).sum() / (lh * lw) for c in candidates]
        order = sorted((i for i, a in enumerate(lowres_area_fraction) if a >= min_mask_area_fraction),
                       key=lambda i: -lowres_area_fraction[i])
        return [_LowResMask(self, candidates[i]) for i in order]


class _LowResMask:
    """A mask from generate_masks(), kept as low-res logits until it is needed."""

    def __init__(self, sam, logits):
        self._sam = sam
        self._logits = logits

    def to_mask(self):
        """The mask as an HxW bool array at the original image size."""
        return self._sam.upscale_logits(self._logits.astype(np.float32)) > 0.0


def _stability(logits, delta):
    union = (logits > -delta).sum()
    return (logits > delta).sum() / union if union else 1.0


def _box_nms(boxes, scores, iou_thresh):
    order = np.argsort(-scores)
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1 + 1, 0, None) * np.clip(y2 - y1 + 1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thresh]
    return keep


def render_masks(masks, image_shape, seed=0):
    """
    Paint masks from generate_masks() into an RGBA image, one at a time to save memory.
    They come largest first, so smaller ones painted later stay visible.
    """
    h, w = image_shape[:2]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for mask in masks:
        mask = mask.to_mask()
        color = rng.integers(40, 256, size=3, dtype=np.uint8)
        out[mask, :3] = color
        out[mask, 3] = 255
    return out
