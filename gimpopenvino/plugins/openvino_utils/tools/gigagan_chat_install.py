#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Installs the GigaGAN (AuraSR-v2) super resolution model for AI Chat and reports its progress as JSON.

The download and conversion are gigagan_run_ov.convert_model; this only passes that function's progress on to
a status file the chat window follows, the way sam_ov.py --convert --status-file does for segmentation models.
"""
import argparse
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "openvino_common"))


def write_status(path, data):
    """Best effort: on Windows the file can be briefly locked by the chat window reading it."""
    if not path:
        return
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except OSError:
        pass


def main():
    parser = argparse.ArgumentParser(description="Install the GigaGAN (AuraSR-v2) model for AI Chat")
    parser.add_argument("--weights", required=True, help="the plug-in weights folder")
    parser.add_argument("--status-file", help="write the progress as JSON to this file")
    args = parser.parse_args()

    from gigagan_run_ov import convert_model, is_model_converted

    if is_model_converted(args.weights):
        print("GigaGAN is already installed.")
        return 0
    try:
        convert_model(
            args.weights,
            status=lambda message, progress=None: write_status(
                args.status_file, {"model_name": "gigagan", "message": message, "progress": progress}
            ),
        )
    except Exception as error:
        traceback.print_exc()
        write_status(args.status_file, {"model_name": "gigagan", "message": "Failed", "error": f"{type(error).__name__}: {error}"})
        return 1
    print("Installed GigaGAN (AuraSR-v2).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
