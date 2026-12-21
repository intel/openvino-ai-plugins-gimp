#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Installs a pre-exported OpenVINO image model from a Hugging Face repo, for the AI Chat plug-in.

  hf_model_install.py inspect REPO --weights PATH
      Prints one JSON object: what the repo is, its download size, licence, and whether it can be installed.
  hf_model_install.py install REPO --weights PATH --revision SHA --status-file PATH
      Downloads exactly that revision into weights/stable-diffusion-ov/<name> and reports progress as JSON.

Safety rules: the repo id must be a plain owner/name, files come only from huggingface.co through
huggingface_hub, no token is ever used (gated and private repos are refused), no Python files, pickles,
checkpoints or ONNX files are downloaded, nothing is converted, every path is checked to stay inside the
weights folder, and the model only appears in the model list once it is complete.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import uuid
from pathlib import Path, PurePosixPath

# Xet buffers a whole file before writing it, which would leave the progress at 0% for the big files.
for _name, _value in (
    ("HF_HUB_DISABLE_XET", "1"), ("HF_HUB_DISABLE_PROGRESS_BARS", "1"), ("HF_HUB_DISABLE_SYMLINKS_WARNING", "1"),
):
    os.environ.setdefault(_name, _value)

REPO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
LARGE_BYTES = 2 * 2**30
DISK_MARGIN = 1.15
MODELS_DIR = "stable-diffusion-ov"
STAGING_DIR = ".hf-chat-downloads"  # the model list skips dot folders, so a half-downloaded model never shows
INFO_FILE = "hf_install_info.json"
DENOISERS = ("unet", "transformer")
SKIP_SUFFIXES = (
    ".py", ".pyc", ".onnx", ".onnx_data", ".ckpt", ".pt", ".pth", ".pkl", ".pickle", ".msgpack", ".h5",
    ".safetensors", ".gguf", ".exe", ".dll", ".sh", ".bat", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".md",
)


class InstallError(Exception):
    """A failure whose message is fit to show to the user."""


def valid_repo(repo):
    return isinstance(repo, str) and REPO_PATTERN.fullmatch(repo) is not None


def should_download(path):
    """Only files an OpenVINO pipeline needs: no code, pickles, original weights or hidden files."""
    if not isinstance(path, str) or not path or path.startswith("/") or "\\" in path or "//" in path:
        return False
    parts = PurePosixPath(path).parts
    if any(part in ("", ".", "..") or part.startswith(".") for part in parts):
        return False
    name = parts[-1].lower()
    if name.endswith(SKIP_SUFFIXES):
        return False
    return not (name.endswith(".bin") and not name.startswith("openvino_"))


def plan_files(files):
    return {name: size for name, size in files.items() if should_download(name)}


OPTIONAL_COMPONENTS = ("safety_checker", "feature_extractor", "image_encoder")


def missing_components(names, index):
    """What the pipeline declared in model_index.json needs but the repo lacks (a list of readable names)."""
    missing = []
    for key, value in (index or {}).items():
        if key.startswith("_") or key in OPTIONAL_COMPONENTS or not (isinstance(value, list) and value and value[0]):
            continue
        folder = key + "/"
        if key == "scheduler" or key.startswith("tokenizer"):
            if not any(name.startswith(folder) for name in names):
                missing.append(f"the {key} files ({folder})")
        elif f"{key}/openvino_model.xml" not in names:
            missing.append(f"the {key} model ({key}/openvino_model.xml)")
    return missing


def classify(files, index):
    """(supported, kind, reason) for a repo's file listing and its model_index.json (or None)."""
    names = set(files)
    xml = sorted(name for name in names if name.endswith("/openvino_model.xml"))
    if "model_index.json" in names:
        family = index.get("_class_name") if isinstance(index, dict) else None
        if not isinstance(family, str):
            return False, "other", "model_index.json has no pipeline class, so this is not a pipeline I can use."
        if not xml:
            return False, "diffusers", (
                "This is an original Diffusers checkpoint, not an OpenVINO export. Converting models is not "
                "supported from the chat yet; look for a repo of the same model whose name ends in -ov."
            )
        unpaired = [name for name in xml if name[: -len(".xml")] + ".bin" not in names]
        if unpaired:
            return False, "openvino_image", f"The OpenVINO export is incomplete: {unpaired[0]} has no matching .bin file."
        if not any(f"{denoiser}/openvino_model.xml" in names for denoiser in DENOISERS):
            return False, "openvino_image", "The OpenVINO export is incomplete: it has no unet or transformer model."
        if re.search(r"inpaint|fill", family, re.I):
            return False, "openvino_image", (
                "This is an inpainting pipeline. Chat only offers the inpainting models in its own list "
                "(SD 1.5 Inpainting, SDXL Inpainting, FLUX.1 Fill), so a download from here could not be selected."
            )
        missing = missing_components(names, index)
        if missing:
            return False, "openvino_image", f"The OpenVINO export is incomplete: {missing[0]} is missing."
        return True, "openvino_image", ""
    if "openvino_model.xml" in names or ("config.json" in names and "openvino_tokenizer.xml" in names):
        return False, "llm", "This looks like a language model, not an image model. Installing chat models from a repo is not supported yet."
    return False, "other", "This is not an OpenVINO image pipeline: the repo has no model_index.json."


def catalog_entry_text(repo):
    """A ready-to-paste genai_models.json entry for a repo, with an id and a display name made from the repo name."""
    name = repo.split("/")[1]
    model_id = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "new_model"
    title = " ".join(word[:1].upper() + word[1:] for word in re.sub(r"[-_]+", " ", name).split())
    return f'"{model_id}": {{\n  "name": "{title} [FP16]",\n  "repo": "{repo}"\n}}'


def diffusers_advice(repo):
    return (
        "This is an original Diffusers checkpoint, not an OpenVINO export, and AI Chat does not convert models.\n"
        "To use it: add this entry to genai_models.json (add \"weight_format\": \"int4\" if it should be compressed), "
        "reinstall the plug-ins from your checkout and restart GIMP, then install it from the Model window or "
        "model_setup.py, which download and convert it. Or look for a pre-exported repo whose name ends in -ov.\n"
        + catalog_entry_text(repo)
    )


def human_size(size):
    return f"{size / 2**30:.1f} GB" if size >= 2**30 else f"{max(size, 1) / 2**20:.0f} MB"


def models_root(weights):
    return Path(weights).resolve() / MODELS_DIR


def find_installed(weights, repo):
    """Folder name of an earlier install of this repo, or None."""
    root = models_root(weights)
    for info_file in root.glob(f"*/{INFO_FILE}"):
        try:
            if json.loads(info_file.read_text(encoding="utf-8")).get("repo") == repo:
                return info_file.parent.name
        except (OSError, ValueError):
            continue
    return None


def folder_for(weights, repo):
    root = models_root(weights)
    owner, name = repo.split("/")
    for candidate in (name, f"{name}--{owner}"):
        if not (root / candidate).exists():
            return candidate
    raise InstallError(f"There is already a different model folder named {name} and {name}--{owner}.")


def error_message(error):
    kind = type(error).__name__
    if kind == "GatedRepoError":
        return "This repo is gated (it needs a Hugging Face login), and AI Chat does not handle tokens."
    if kind in ("RepositoryNotFoundError", "RevisionNotFoundError"):
        return "That repo was not found on Hugging Face. It may be misspelled or private."
    return f"Could not reach Hugging Face: {error}"


def inspect_repo(repo, weights, api, fetch_index, free_bytes=None):
    """Everything the confirmation card needs. `api` and `fetch_index` are injected so tests need no network."""
    if not valid_repo(repo):
        return {"repo": repo, "error": "That is not a valid Hugging Face repo id (it must look like owner/name)."}
    already = find_installed(weights, repo)
    try:
        info = api.model_info(repo, files_metadata=True, token=False)
    except Exception as error:  # noqa: BLE001 - mapped to a readable message
        return {"repo": repo, "error": error_message(error)}
    if getattr(info, "private", False) or getattr(info, "gated", False):
        return {"repo": repo, "error": "This repo is private or gated, and AI Chat does not handle Hugging Face logins."}
    files = {sibling.rfilename: sibling.size for sibling in info.siblings or [] if sibling.size is not None}
    sha = getattr(info, "sha", None)
    if not sha or not files:
        return {"repo": repo, "error": "Hugging Face returned no file list for this repo."}
    index = None
    if "model_index.json" in files:
        try:
            index = fetch_index(repo, sha)
        except Exception as error:  # noqa: BLE001
            return {"repo": repo, "error": error_message(error)}
    supported, kind, reason = classify(files, index)
    if kind == "diffusers":
        reason = diffusers_advice(repo)
    wanted = plan_files(files)
    size = sum(wanted.values())
    card = getattr(info, "card_data", None)
    license_name = getattr(card, "license", None) if card is not None else None
    result = {
        "repo": repo, "revision": sha, "kind": kind, "supported": supported, "reason": reason,
        "class_name": index.get("_class_name") if isinstance(index, dict) else None,
        "size_bytes": size, "size_text": human_size(size), "files": len(wanted),
        "license": license_name if isinstance(license_name, str) else None,
        "large": size > LARGE_BYTES,
    }
    if already:
        result.update(supported=False, reason=f"{repo} is already installed (in the folder {already}).", already_installed=already)
        return result
    if supported:
        root = models_root(weights)
        free = free_bytes if free_bytes is not None else shutil.disk_usage(root if root.exists() else Path(weights).resolve()).free
        needed = int(size * DISK_MARGIN)
        result.update(free_bytes=free, free_text=human_size(free))
        if free < needed:
            result.update(
                supported=False,
                reason=f"Not enough free disk space: the download needs about {human_size(needed)} and {human_size(free)} is free.",
            )
    return result


class Progress:
    """Writes {message, progress} to the status file the chat follows, and keeps it from ever failing the install."""

    def __init__(self, path):
        self.path = path

    def report(self, message, fraction=None):
        if not self.path:
            return
        temporary = self.path + ".tmp"
        try:
            with open(temporary, "w") as file:
                json.dump({"message": message, "progress": fraction}, file)
            os.replace(temporary, self.path)
        except OSError:
            pass  # the reader can briefly hold the file on Windows


def directory_size(path):
    total = 0
    for folder, _dirs, names in os.walk(path):
        for name in names:
            try:
                total += os.path.getsize(os.path.join(folder, name))
            except OSError:
                continue
    return total


def install_repo(repo, revision, weights, progress, api, fetch_index, download):
    """Download `revision` of `repo` and publish it as a model folder. `download(repo, filename, revision, directory)`."""
    result = inspect_repo(repo, weights, api, fetch_index)
    if result.get("error"):
        raise InstallError(result["error"])
    if not result["supported"]:
        raise InstallError(result["reason"])
    if revision and result["revision"] != revision:
        raise InstallError("The repo changed on Hugging Face after you were asked. Ask again to see the new version.")
    info = api.model_info(repo, revision=result["revision"], files_metadata=True, token=False)
    wanted = plan_files({s.rfilename: s.size for s in info.siblings if s.size is not None})
    total = sum(wanted.values())

    root = models_root(weights)
    folder = folder_for(weights, repo)
    final = root / folder
    stage = root / STAGING_DIR / f"{folder}-{uuid.uuid4().hex[:8]}"
    for path in (final, stage):
        if not path.resolve().is_relative_to(root):
            raise InstallError(f"Refusing to write outside the weights folder: {path}")
    stage.mkdir(parents=True)
    stop = threading.Event()

    def poll():
        while not stop.wait(1.0):
            done = min(directory_size(stage), total)
            progress.report(f"Downloading... ({done / 2**30:.2f} / {total / 2**30:.2f} GiB)", done / total if total else 1.0)

    watcher = threading.Thread(target=poll, daemon=True)
    watcher.start()
    try:
        progress.report("Downloading...", 0.0)
        for filename in wanted:
            download(repo, filename, result["revision"], stage)
        stop.set()
        watcher.join()
        shutil.rmtree(stage / ".cache", ignore_errors=True)
        for filename, size in wanted.items():
            written = stage / filename
            if not written.resolve().is_relative_to(stage.resolve()) or not written.is_file() or written.stat().st_size != size:
                raise InstallError(f"The download is incomplete: {filename} is missing or the wrong size.")
        (stage / INFO_FILE).write_text(
            json.dumps({"repo": repo, "revision": result["revision"], "license": result["license"]}), encoding="utf-8"
        )
        if final.exists():
            raise InstallError(f"The folder {folder} appeared while downloading; nothing was installed.")
        progress.report("Finishing...", 1.0)
        os.replace(stage, final)
    except BaseException:
        stop.set()
        shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        try:
            (root / STAGING_DIR).rmdir()  # only when empty
        except OSError:
            pass
    progress.report("Installed", 1.0)
    return folder


def _real_api():
    from huggingface_hub import HfApi

    return HfApi()


def _real_fetch_index(repo, revision):
    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory() as cache:
        path = hf_hub_download(repo, "model_index.json", revision=revision, cache_dir=cache, token=False)
        with open(path, encoding="utf-8") as file:
            return json.load(file)


def _real_download(repo, filename, revision, directory):
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo, filename, revision=revision, local_dir=str(directory), token=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect_parser = commands.add_parser("inspect")
    inspect_parser.add_argument("repo")
    inspect_parser.add_argument("--weights", required=True)
    install_parser = commands.add_parser("install")
    install_parser.add_argument("repo")
    install_parser.add_argument("--weights", required=True)
    install_parser.add_argument("--revision", default=None)
    install_parser.add_argument("--status-file", default=None)
    args = parser.parse_args(argv)

    if args.command == "inspect":
        print(json.dumps(inspect_repo(args.repo, args.weights, _real_api(), _real_fetch_index)))
        return 0
    try:
        if not valid_repo(args.repo):
            raise InstallError("That is not a valid Hugging Face repo id (it must look like owner/name).")
        folder = install_repo(
            args.repo, args.revision, args.weights, Progress(args.status_file), _real_api(), _real_fetch_index, _real_download
        )
    except InstallError as error:
        print(str(error), file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001
        print(error_message(error), file=sys.stderr)
        return 1
    print(f"Installed {args.repo} as {MODELS_DIR}/{folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
