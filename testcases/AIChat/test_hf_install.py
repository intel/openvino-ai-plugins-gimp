#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""Tests for hf_model_install.py: repo checks, file filtering, classification and the install flow.

A fake Hugging Face API and downloader stand in for the network. Needs no GIMP, OpenVINO or network.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "..", "gimpopenvino", "plugins", "openvino_utils", "tools"),
)

import hf_model_install as hf  # noqa: E402
from chat_actions_schema import describe_action, parse_hf_repo, resolve_install_target  # noqa: E402

OV_FILES = {
    "model_index.json": 600,
    "unet/openvino_model.xml": 100, "unet/openvino_model.bin": 5000,
    "text_encoder/openvino_model.xml": 100, "text_encoder/openvino_model.bin": 3000,
    "vae_decoder/openvino_model.xml": 100, "vae_decoder/openvino_model.bin": 2000,
    "tokenizer/vocab.json": 50, "tokenizer/merges.txt": 40,
    "README.md": 10,
    "unet/diffusion_pytorch_model.safetensors": 99_999_999,  # original weights: never downloaded
    "unet/pytorch_model.bin": 88_888_888,
    "custom_pipeline.py": 20,
}


class FakeApi:
    def __init__(self, files=None, sha="abc123", private=False, gated=False, error=None, license_name="apache-2.0"):
        self.files, self.sha, self.private, self.gated, self.error = files or OV_FILES, sha, private, gated, error
        self.license_name = license_name
        self.calls = []

    def model_info(self, repo, files_metadata=False, token=None, revision=None):
        self.calls.append((repo, token, revision))
        if self.error:
            raise self.error
        return SimpleNamespace(
            private=self.private, gated=self.gated, sha=self.sha,
            siblings=[SimpleNamespace(rfilename=n, size=s) for n, s in self.files.items()],
            card_data=SimpleNamespace(license=self.license_name),
        )


def fetch_index(_repo, _revision):
    return {"_class_name": "StableDiffusionPipeline"}


class RepositoryNotFoundError(Exception):
    pass


class GatedRepoError(Exception):
    pass


class RepoIdTests(unittest.TestCase):
    def test_valid_repo_ids(self):
        for repo in ("OpenVINO/foo-ov", "Intel/stable-diffusion-v1-5-int8-ov", "a/b", "user.name/model_1.5"):
            self.assertTrue(hf.valid_repo(repo), repo)
        for repo in ("../etc/passwd", "a/b/c", "a/..", "a b/c", "/a/b", "a/", "-a/b", "a/b;rm", "a\\b/c", "", None, "a/b\n"):
            self.assertFalse(hf.valid_repo(repo), repr(repo))

    def test_parse_repo_from_the_users_words(self):
        cases = {
            "install OpenVINO/foo-ov": "OpenVINO/foo-ov",
            "download https://huggingface.co/OpenVINO/foo-ov": "OpenVINO/foo-ov",
            "install https://huggingface.co/OpenVINO/foo-ov/tree/main please": "OpenVINO/foo-ov",
            "please install Intel/sd-v1-5.ov from hugging face": "Intel/sd-v1-5.ov",
        }
        for text, expected in cases.items():
            self.assertEqual(parse_hf_repo(text), expected, text)
        for text in ("install sdxl turbo", "install it and/or that", "download 24/7 models", "install a model from https://example.com/a/b",
                     "install ../../etc/passwd", "install owner/name/extra"):
            self.assertIsNone(parse_hf_repo(text), text)

    def test_repo_is_resolved_before_catalog_names(self):
        kind, found = resolve_install_target("OpenVINO/foo-ov", [{"id": "sdxl_turbo_square", "name": "Stable Diffusion XL Turbo"}])
        self.assertEqual((kind, found["kind"], found["id"]), ("match", "hf_repo", "OpenVINO/foo-ov"))


class FileFilterTests(unittest.TestCase):
    def test_only_pipeline_files_are_downloaded(self):
        for path in ("model_index.json", "unet/openvino_model.xml", "unet/openvino_model.bin", "tokenizer/vocab.json",
                     "scheduler/scheduler_config.json", "text_encoder/openvino_model.bin"):
            self.assertTrue(hf.should_download(path), path)
        for path in ("custom.py", "unet/model.safetensors", "unet/pytorch_model.bin", "model.ckpt", "x.pt", "m.onnx", "01.png", "README.md",
                     "../evil.json", "/abs/model_index.json", ".git/config", ".gitattributes", "a\\b.json", "a//b.json", "run.sh", ""):
            self.assertFalse(hf.should_download(path), path)

    def test_plan_counts_only_what_is_downloaded(self):
        plan = hf.plan_files(OV_FILES)
        self.assertNotIn("custom_pipeline.py", plan)
        self.assertNotIn("unet/pytorch_model.bin", plan)
        self.assertEqual(sum(plan.values()), 600 + 100 + 5000 + 100 + 3000 + 100 + 2000 + 50 + 40)
        self.assertNotIn("README.md", plan)


class ClassifyTests(unittest.TestCase):
    def test_complete_openvino_export(self):
        self.assertEqual(hf.classify(OV_FILES, {"_class_name": "StableDiffusionPipeline"})[:2], (True, "openvino_image"))
        flux = {"model_index.json": 1, "transformer/openvino_model.xml": 1, "transformer/openvino_model.bin": 1}
        self.assertTrue(hf.classify(flux, {"_class_name": "FluxPipeline"})[0])

    def test_diffusers_checkpoint_says_conversion_is_not_available(self):
        files = {"model_index.json": 1, "unet/diffusion_pytorch_model.safetensors": 1}
        supported, kind, reason = hf.classify(files, {"_class_name": "StableDiffusionPipeline"})
        self.assertEqual((supported, kind), (False, "diffusers"))
        self.assertIn("not an OpenVINO export", reason)

    def test_partial_export_names_what_is_missing(self):
        files = dict(OV_FILES)
        del files["unet/openvino_model.bin"]
        supported, _kind, reason = hf.classify(files, {"_class_name": "StableDiffusionPipeline"})
        self.assertFalse(supported)
        self.assertIn("unet/openvino_model.xml has no matching .bin", reason)
        no_unet = {k: v for k, v in OV_FILES.items() if not k.startswith("unet/")}
        self.assertIn("no unet or transformer", hf.classify(no_unet, {"_class_name": "X"})[2])

    def test_inpainting_pipelines_are_refused_because_chat_could_never_select_them(self):
        for family in ("StableDiffusionInpaintPipeline", "StableDiffusionXLInpaintPipeline", "FluxFillPipeline"):
            supported, kind, reason = hf.classify(OV_FILES, {"_class_name": family})
            self.assertEqual((supported, kind), (False, "openvino_image"), family)
            self.assertIn("inpainting", reason)

    def test_a_pipeline_missing_a_declared_component_is_refused_and_says_which(self):
        # Review finding: model_index.json plus one unet passed, then the install published an unusable model.
        index = {
            "_class_name": "StableDiffusionPipeline",
            "unet": ["diffusers", "UNet2DConditionModel"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "vae_decoder": ["diffusers", "AutoencoderKL"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
            "scheduler": ["diffusers", "PNDMScheduler"],
            "safety_checker": [None, None],
        }
        only_unet = {"model_index.json": 1, "unet/openvino_model.xml": 1, "unet/openvino_model.bin": 1}
        supported, _kind, reason = hf.classify(only_unet, index)
        self.assertFalse(supported)
        self.assertIn("text_encoder", reason)
        complete = dict(only_unet, **{
            "text_encoder/openvino_model.xml": 1, "text_encoder/openvino_model.bin": 1,
            "vae_decoder/openvino_model.xml": 1, "vae_decoder/openvino_model.bin": 1,
            "tokenizer/vocab.json": 1, "scheduler/scheduler_config.json": 1,
        })
        self.assertTrue(hf.classify(complete, index)[0])
        del complete["scheduler/scheduler_config.json"]
        self.assertIn("scheduler", hf.classify(complete, index)[2])

    def test_language_models_and_other_repos_are_not_image_models(self):
        llm = {"config.json": 1, "openvino_model.xml": 1, "openvino_model.bin": 1}
        self.assertEqual(hf.classify(llm, None)[:2], (False, "llm"))
        self.assertEqual(hf.classify({"README.md": 1}, None)[:2], (False, "other"))
        self.assertEqual(hf.classify({"model_index.json": 1}, {"no": "class"})[:2], (False, "other"))


class InspectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.weights = self.tmp.name

    def inspect(self, api, free=10 * 2**30):
        return hf.inspect_repo("OpenVINO/foo-ov", self.weights, api, fetch_index, free_bytes=free)

    def test_supported_repo_reports_size_licence_and_free_space(self):
        api = FakeApi()
        result = self.inspect(api)
        self.assertTrue(result["supported"], result)
        self.assertEqual((result["revision"], result["license"], result["class_name"]), ("abc123", "apache-2.0", "StableDiffusionPipeline"))
        self.assertEqual(result["size_bytes"], 10_990)
        self.assertFalse(result["large"])
        self.assertEqual(result["free_text"], "10.0 GB")
        self.assertEqual(api.calls[0][1], False)  # never sends a Hugging Face token

    def test_large_download_is_flagged_above_two_gb(self):
        files = dict(OV_FILES, **{"unet/openvino_model.bin": 3 * 2**30})
        result = self.inspect(FakeApi(files=files))
        self.assertTrue(result["large"])
        self.assertTrue(result["supported"])
        self.assertEqual(result["size_text"], "3.0 GB")

    def test_not_enough_disk_space_refuses(self):
        files = dict(OV_FILES, **{"unet/openvino_model.bin": 3 * 2**30})
        result = self.inspect(FakeApi(files=files), free=2**30)
        self.assertFalse(result["supported"])
        self.assertIn("Not enough free disk space", result["reason"])

    def test_gated_private_and_missing_repos_are_refused(self):
        self.assertIn("gated", self.inspect(FakeApi(gated="auto"))["error"])
        self.assertIn("private", self.inspect(FakeApi(private=True))["error"])
        self.assertIn("not found", self.inspect(FakeApi(error=RepositoryNotFoundError("404")))["error"])
        self.assertIn("gated", self.inspect(FakeApi(error=GatedRepoError("401")))["error"])
        self.assertIn("Could not reach", self.inspect(FakeApi(error=OSError("timed out")))["error"])

    def test_invalid_repo_id_never_reaches_the_api(self):
        api = FakeApi()
        result = hf.inspect_repo("../../x", self.weights, api, fetch_index)
        self.assertIn("not a valid", result["error"])
        self.assertEqual(api.calls, [])

    def test_unsupported_kinds_carry_a_reason(self):
        result = self.inspect(FakeApi(files={"model_index.json": 1, "unet/x.safetensors": 1}))
        self.assertEqual((result["supported"], result["kind"]), (False, "diffusers"))

    def test_diffusers_refusal_gives_the_catalog_route_and_an_entry(self):
        result = self.inspect(FakeApi(files={"model_index.json": 1, "unet/x.safetensors": 1}))
        reason = result["reason"]
        self.assertIn("does not convert models", reason)
        self.assertIn("genai_models.json", reason)
        self.assertIn("Model window", reason)
        self.assertIn("-ov", reason)
        self.assertIn('"foo_ov": {', reason)
        self.assertIn('"repo": "OpenVINO/foo-ov"', reason)

    def test_catalog_entry_is_valid_json_with_a_clean_id(self):
        for repo, expected_id in (("stabilityai/stable-diffusion-3.5-medium", "stable_diffusion_3_5_medium"), ("a/B_c.d", "b_c_d")):
            entry = json.loads("{" + hf.catalog_entry_text(repo) + "}")
            (model_id, details), = entry.items()
            self.assertEqual(model_id, expected_id)
            self.assertEqual(details["repo"], repo)
            self.assertTrue(details["name"].endswith("[FP16]"))

    def test_already_installed_repo_is_reported(self):
        folder = os.path.join(self.weights, "stable-diffusion-ov", "foo-ov")
        os.makedirs(folder)
        with open(os.path.join(folder, hf.INFO_FILE), "w") as f:
            json.dump({"repo": "OpenVINO/foo-ov"}, f)
        result = self.inspect(FakeApi())
        self.assertFalse(result["supported"])
        self.assertIn("already installed", result["reason"])


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.weights = self.tmp.name
        self.root = os.path.join(self.weights, "stable-diffusion-ov")
        self.progress = []
        self.reporter = SimpleNamespace(report=lambda message, fraction=None: self.progress.append((message, fraction)))

    def downloader(self, files=OV_FILES, fail_on=None, short=None):
        def download(repo, filename, revision, directory):
            self.assertEqual(revision, "abc123")
            if filename == fail_on:
                raise OSError("connection reset")
            target = os.path.join(directory, *filename.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as f:
                f.write(b"x" * (files[filename] - (1 if filename == short else 0)))
        return download

    def install(self, api=None, download=None, revision="abc123"):
        return hf.install_repo(
            "OpenVINO/foo-ov", revision, self.weights, self.reporter, api or FakeApi(), fetch_index, download or self.downloader()
        )

    def test_install_publishes_a_complete_folder_and_nothing_else(self):
        folder = self.install()
        self.assertEqual(folder, "foo-ov")
        final = os.path.join(self.root, "foo-ov")
        self.assertTrue(os.path.isfile(os.path.join(final, "model_index.json")))
        self.assertTrue(os.path.isfile(os.path.join(final, "unet", "openvino_model.bin")))
        self.assertFalse(os.path.exists(os.path.join(final, "custom_pipeline.py")))
        self.assertFalse(os.path.exists(os.path.join(final, "unet", "pytorch_model.bin")))
        info = json.load(open(os.path.join(final, hf.INFO_FILE)))
        self.assertEqual((info["repo"], info["revision"]), ("OpenVINO/foo-ov", "abc123"))
        self.assertFalse(os.path.exists(os.path.join(self.root, hf.STAGING_DIR)))  # staging is cleaned up
        self.assertEqual(self.progress[-1][0], "Installed")

    def test_installed_model_is_found_by_the_models_registry(self):
        import genai_models

        self.install()
        found = [model.name for model in genai_models.discover(self.weights)]
        self.assertEqual(found, ["stable-diffusion-ov/foo-ov"])

    def test_failed_download_leaves_nothing_behind(self):
        with self.assertRaises(OSError):
            self.install(download=self.downloader(fail_on="unet/openvino_model.bin"))
        self.assertFalse(os.path.exists(os.path.join(self.root, "foo-ov")))
        self.assertFalse(os.path.exists(os.path.join(self.root, hf.STAGING_DIR)))

    def test_a_truncated_file_is_not_published(self):
        with self.assertRaises(hf.InstallError) as caught:
            self.install(download=self.downloader(short="unet/openvino_model.bin"))
        self.assertIn("incomplete", str(caught.exception))
        self.assertFalse(os.path.exists(os.path.join(self.root, "foo-ov")))

    def test_a_changed_revision_is_refused(self):
        with self.assertRaises(hf.InstallError) as caught:
            self.install(api=FakeApi(sha="newer"), revision="abc123")
        self.assertIn("changed on Hugging Face", str(caught.exception))
        self.assertFalse(os.path.exists(self.root) and os.listdir(self.root))

    def test_unsupported_repo_is_refused_before_downloading_anything(self):
        called = []
        api = FakeApi(files={"model_index.json": 1, "unet/x.safetensors": 1})
        with self.assertRaises(hf.InstallError):
            self.install(api=api, download=lambda *a: called.append(a))
        self.assertEqual(called, [])

    def test_existing_folder_name_is_never_overwritten(self):
        os.makedirs(os.path.join(self.root, "foo-ov"))
        with open(os.path.join(self.root, "foo-ov", "mine.txt"), "w") as f:
            f.write("keep")
        self.assertEqual(self.install(), "foo-ov--OpenVINO")
        self.assertTrue(os.path.isfile(os.path.join(self.root, "foo-ov", "mine.txt")))

    def test_main_rejects_a_bad_repo_id_without_touching_the_network(self):
        code = hf.main(["install", "../../etc/passwd", "--weights", self.weights])
        self.assertEqual(code, 1)


class CardTextTests(unittest.TestCase):
    INFO = {"repo": "OpenVINO/foo-ov", "class_name": "StableDiffusionPipeline", "size_text": "1.2 GB", "license": "apache-2.0", "free_text": "40.0 GB"}

    def test_card_shows_what_will_be_downloaded(self):
        text = describe_action("install_model", {"model": "OpenVINO/foo-ov", "inspect": self.INFO})
        for part in ("OpenVINO/foo-ov", "Hugging Face", "1.2 GB", "apache-2.0", "40.0 GB free"):
            self.assertIn(part, text)
        self.assertNotIn("LARGE", text)

    def test_large_downloads_are_called_out(self):
        text = describe_action("install_model", {"model": "x", "inspect": dict(self.INFO, large=True, size_text="4.1 GB")})
        self.assertIn("LARGE DOWNLOAD", text)
        self.assertIn("4.1 GB", text)

    def test_missing_licence_is_said_plainly(self):
        text = describe_action("install_model", {"model": "x", "inspect": dict(self.INFO, license=None)})
        self.assertIn("license not stated", text)


if __name__ == "__main__":
    unittest.main()
