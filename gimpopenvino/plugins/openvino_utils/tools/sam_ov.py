#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Runs image segmentation (SAM / SAM 2) for the GIMP Image Segmentation plugin.

Reads the request from gimp_openvino_run.json and the image from cache.png in the
work folder given with --work-dir (by default the GIMP-OpenVINO folder), writes the
result back to cache.png (RGBA) and reports progress in sam_status.json there. Run with --convert MODEL_NAMES (comma separated, or "all") to download and
convert models ahead of time, e.g. at installation; --list shows the available models.
"""
import argparse
import json
import os
import sys
import time
import traceback

sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)), "openvino_common")])
from gimpopenvino.plugins.openvino_utils.tools.tools_utils import get_weight_path

import cv2
import numpy as np

from sam_run_ov import SAM_MODELS, DEFAULT_SAM_MODEL, SamOV, convert_model, is_model_converted, parse_model_list, render_masks


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as file:
        json.dump(data, file)
    os.replace(tmp, path)


def write_status(path, data):
    """Progress reports are best effort: on Windows the file can be briefly locked by its reader."""
    try:
        write_json(path, data)
    except OSError:
        pass


def read_image(path):
    """
    Read the image GIMP exported. Returns (source, rgb): source is the image as exported, HxWx3 BGR
    or HxWx4 BGRA, 8 or 16 bits per channel; rgb is an HxWx3 RGB uint8 copy for the model.
    """
    source = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if source is None:
        raise RuntimeError("Could not read the input image cache.png")
    if source.dtype not in (np.uint8, np.uint16):
        raise RuntimeError(f"Unsupported image format: {source.dtype}")
    if source.ndim == 2:
        source = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
    rgb = source[:, :, 2::-1]
    if rgb.dtype == np.uint16:
        # GIMP exports high bit depth images as 16-bit PNG.
        rgb = (rgb.astype(np.float32) / 257.0 + 0.5).astype(np.uint8)
    return source, np.ascontiguousarray(rgb)


def run_request(request, work_dir, shared_dir, weight_path, status):
    model_name = request.get("model_name", DEFAULT_SAM_MODEL)
    device = request.get("device_name", "CPU")
    mode = request.get("mode", "prompt")

    sam = SamOV(weight_path, model_name, device, status=status)
    source, image = read_image(os.path.join(work_dir, "cache.png"))

    status("Encoding image...")
    # The embedding cache is shared by all runs, so refining prompts on the same image is fast.
    sam.set_image(image, cache_file=os.path.join(shared_dir, "sam_embedding_cache.npz"))

    if mode == "everything":
        status("Segmenting everything...", 0.0)
        masks = sam.generate_masks(
            points_per_side=int(request.get("points_per_side", 16)),
            progress=lambda p: status("Segmenting everything...", p),
        )
        if not masks:
            raise RuntimeError("No objects were found in the image")
        output = cv2.cvtColor(render_masks(masks, image.shape), cv2.COLOR_RGBA2BGRA)
        request["num_masks"] = len(masks)
    else:
        points = request.get("points") or []
        labels = request.get("labels") or []
        box = request.get("box")
        status("Segmenting...")
        mask, score = sam.predict(points=points, labels=labels, box=box)
        if not mask.any():
            raise RuntimeError("No object was found for the selection / path points")
        # The result keeps the source's colours and bit depth, so a cutout loses no precision.
        mask_alpha = mask.astype(source.dtype) * np.iinfo(source.dtype).max
        if request.get("output") == "layer" and source.shape[2] == 4:
            # A cutout keeps the image's own transparency inside the mask.
            mask_alpha = np.minimum(mask_alpha, source[:, :, 3])
        output = np.dstack([source[:, :, :3], mask_alpha])
        request["score"] = score

    if not cv2.imwrite(os.path.join(work_dir, "cache.png"), output):
        raise RuntimeError("Could not write the result image cache.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convert", metavar="MODELS",
                        help="download and convert these models (comma separated, or 'all'), then exit")
    parser.add_argument("--force", action="store_true", help="with --convert, convert models again even if present")
    parser.add_argument("--list", action="store_true", help="list the available models and exit")
    parser.add_argument("--status-file", metavar="PATH",
                        help="with --convert, write the progress as JSON to this file (used by the model installer UI)")
    parser.add_argument("--staging-id", metavar="ID",
                        help="with --convert, name the folder the model is built in with this ID (used by the model installer UI)")
    parser.add_argument("--work-dir", metavar="PATH",
                        help="folder with the request and image of this run (default: the GIMP-OpenVINO folder)")
    args = parser.parse_args()

    if args.list:
        for name, model in SAM_MODELS.items():
            print(f"{name:24} {model['name']} ({model['repo']})")
        return 0

    weight_path = get_weight_path()
    shared_dir = os.path.join(weight_path, "..")
    work_dir = args.work_dir or shared_dir

    if args.convert:
        try:
            names = parse_model_list(args.convert)
        except ValueError as error:
            parser.error(str(error))
        failed = []
        for name in names:
            if is_model_converted(weight_path, name) and not args.force:
                print(f"{SAM_MODELS[name]['name']} is already installed.")
                continue
            print(f"Installing {SAM_MODELS[name]['name']}...")
            try:
                if args.status_file:
                    convert_model(weight_path, name, status=lambda message, progress=None: write_status(
                        args.status_file, {"model_name": name, "message": message, "progress": progress}),
                        staging_id=args.staging_id)
                else:
                    convert_model(weight_path, name, staging_id=args.staging_id)
                print(f"Installed {SAM_MODELS[name]['name']}.")
            except Exception as error:
                traceback.print_exc()
                failed.append(name)
                if args.status_file:
                    # Lets the model installer show why the installation failed.
                    write_status(args.status_file, {"model_name": name, "message": "Failed",
                                                    "error": f"{type(error).__name__}: {error}"})
        if failed:
            print(f"Failed to install: {', '.join(failed)}", file=sys.stderr)
            return 1
        return 0

    run_file = os.path.join(work_dir, "gimp_openvino_run.json")
    status_file = os.path.join(work_dir, "sam_status.json")

    def status(message, progress=None):
        write_status(status_file, {"message": message, "progress": progress})

    with open(run_file, "r") as file:
        request = json.load(file)
    try:
        run_request(request, work_dir, shared_dir, weight_path, status)
        request["inference_status"] = "success"
        write_json(run_file, request)
        return 0
    except Exception as error:
        # Each failed run keeps its own log, so runs at the same time cannot overwrite or remove
        # each other's. The plugin shows its path with the error.
        error_log = os.path.join(shared_dir, f"sam_error_{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}.txt")
        try:
            with open(error_log, "w") as file:
                traceback.print_exc(file=file)
            request["error_log"] = os.path.normpath(error_log)
        except OSError:
            pass
        request["inference_status"] = "failed"
        request["error"] = str(error)
        write_json(run_file, request)
        return 1


if __name__ == "__main__":
    sys.exit(main())
