#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Minimal download helper for small instruction-tuned chat LLMs used by the
"local" AI Chat backend (openvino_genai.LLMPipeline).

Deliberately independent of model_manager.py's ModelManager: that class is
tightly coupled to the Stable Diffusion model catalogue (per-model
power-mode config.json, NPU .blob compilation, controlnet variants, etc.).
Chat LLMs are pulled pre-converted (OpenVINO IR, INT4) from the Hugging Face
`OpenVINO/` org, so no local optimum-cli conversion is needed.
"""
import os
import shutil
import sys

# NOTE: `huggingface_hub` is intentionally NOT imported at module scope.
# This module is imported both from the GIMP-side plugin process (which must
# never load heavy ML deps - see ARCHITECTURE.md section 1) for the
# dependency-free helpers below (LLM_PRESETS, get_installed_llms), and run as
# a standalone script inside the gimpenv3 venv (see `__main__` block) to do
# the actual download/convert work, where huggingface_hub is available.

# A short, curated list of small, ungated, pre-converted INT4 models that are
# practical to run locally. INT4_SYM (Qwen) is also the NPU-friendly format.
LLM_PRESETS = {
    "qwen2.5-1.5b-instruct-int4": {
        "name": "Qwen2.5 1.5B Instruct (INT4)",
        "repo_id": "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov",
    },
    "phi-3.5-mini-instruct-int4": {
        "name": "Phi-3.5 mini Instruct (INT4)",
        "repo_id": "OpenVINO/Phi-3.5-mini-instruct-int4-ov",
    },
}

LLM_SUBDIR = os.path.join("llm-ov")


def _llm_root(base_model_dir):
    return os.path.join(base_model_dir, LLM_SUBDIR)


def get_installed_llms(base_model_dir):
    """Return a list of {id, name, path} for LLMs already converted to OpenVINO IR."""
    root = _llm_root(base_model_dir)
    installed = []
    if not os.path.isdir(root):
        return installed
    for entry in sorted(os.scandir(root), key=lambda e: e.name):
        if not entry.is_dir():
            continue
        if os.path.isfile(os.path.join(entry.path, "openvino_model.xml")):
            preset = LLM_PRESETS.get(entry.name)
            installed.append(
                {
                    "id": entry.name,
                    "name": preset["name"] if preset else entry.name,
                    "path": entry.path,
                }
            )
    return installed


def install_llm(model_id, base_model_dir, progress_cb=None):
    """
    Download the pre-converted OpenVINO IR for `model_id` (a key in
    LLM_PRESETS). Blocking call. `progress_cb(str)` receives status lines.
    """
    from huggingface_hub import snapshot_download

    if model_id not in LLM_PRESETS:
        raise ValueError(f"Unknown LLM preset: {model_id}")

    def report(msg):
        if progress_cb:
            progress_cb(msg)

    repo_id = LLM_PRESETS[model_id]["repo_id"]
    install_dir = os.path.join(_llm_root(base_model_dir), model_id)
    # Download to a staging dir so a partial download never looks "installed".
    staging_dir = os.path.join(_llm_root(base_model_dir), "_download", model_id)
    os.makedirs(staging_dir, exist_ok=True)

    report(f"Downloading {repo_id} from Hugging Face...")
    try:
        snapshot_download(repo_id=repo_id, local_dir=staging_dir)
        if not os.path.isfile(os.path.join(staging_dir, "openvino_model.xml")):
            raise RuntimeError(f"{repo_id} does not contain openvino_model.xml")
        shutil.rmtree(install_dir, ignore_errors=True)
        shutil.move(staging_dir, install_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    report(f"{LLM_PRESETS[model_id]['name']} installed.")
    return install_dir


if __name__ == "__main__":
    # Invoked as: <gimpenv3 python> llm_model_manager.py <model_id> <base_model_dir>
    # by the GIMP-side AI Chat settings dialog, so the download work
    # (and its huggingface_hub dependency) runs in the venv.
    _model_id = sys.argv[1]
    _base_model_dir = sys.argv[2]
    try:
        install_llm(_model_id, _base_model_dir, progress_cb=lambda msg: print(msg, flush=True))
        print("INSTALL_OK", flush=True)
    except Exception as e:
        print(f"INSTALL_FAILED: {e}", flush=True)
        sys.exit(1)
