import io
import os
import json
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import requests
from PIL import Image

from gimpopenvino.install_utils import NPUArchitecture
from gimpopenvino.plugins.openvino_utils.tools import genai_models as registry
from gimpopenvino.plugins.openvino_utils.tools.model_management_server import run_connection_routine
from gimpopenvino.plugins.openvino_utils.tools.model_manager import ModelManager
from gimpopenvino.plugins.openvino_utils.tools.openvino_common.models_ov.stable_diffusion_engine_genai import GenAIEngine


def snapshot(path, family, exported, vae_config=None):
    path.mkdir(parents=True, exist_ok=True)
    (path / "model_index.json").write_text(json.dumps({"_class_name": family}))
    if exported:
        component = path / "vae_decoder"
        component.mkdir()
        (component / "openvino_model.xml").touch()
        (component / "openvino_model.bin").touch()
        if vae_config is not None:
            (component / "config.json").write_text(json.dumps(vae_config))


QWEN_IMAGE_VAE = {"temperal_downsample": [False, True, True]}
QWEN_IMAGE_21_VAE = {"temperal_downsample": [False, True, True, True]}
KL_VAE = {"block_out_channels": [128, 256, 512, 512]}


class GenAIModelsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.weights = Path(tmp.name)
        self.key = "an_unrecognizable_id"
        self.patch(mock.patch.dict(registry.CATALOG, {self.key: {
            "name": "New checkpoint", "repo": "example/checkpoint", "defaults": {"steps": 3},
        }}))
        core = self.patch(mock.patch("openvino.Core")).return_value
        core.available_devices = ["CPU"]
        core.get_available_devices.return_value = core.available_devices
        self.manager = ModelManager(self.weights, NPUArchitecture.ARCH_NONE, False)
        self.pipe = mock.Mock()
        self.pipe.get_generation_config.return_value = SimpleNamespace(
            height=64, width=128, num_inference_steps=18, guidance_scale=5.0)
        self.pipe.generate.return_value = SimpleNamespace(data=np.zeros((1, 64, 128, 3), dtype=np.uint8))
        self.text = self.patch(mock.patch("openvino_genai.Text2ImagePipeline", return_value=self.pipe))
        self.paint = self.patch(mock.patch("openvino_genai.InpaintingPipeline", return_value=self.pipe))

    def patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def download(self, family, exported):
        files = {"model_index.json": json.dumps({"_class_name": family}).encode()}
        if exported:
            files.update({"vae_decoder/openvino_model.xml": b"xml", "vae_decoder/openvino_model.bin": b"ir"})
        else:
            files["transformer/model.safetensors"] = b"checkpoint"
        info = SimpleNamespace(sha="test-revision", siblings=[
            SimpleNamespace(rfilename=name, size=len(data)) for name, data in files.items()])
        metadata = self.patch(mock.patch("huggingface_hub.HfApi.repo_info", return_value=info))

        def get(url, **kwargs):
            name = url.split("/resolve/test-revision/")[1]
            response = requests.Response()
            response.status_code = 200
            response.raw = io.BytesIO(files[name])
            return response
        return metadata, self.patch(mock.patch("requests.get", side_effect=get))

    def test_catalog_only_entry_installs_preexported_ir_lists_and_generates(self):
        self.download("StableDiffusionXLPipeline", True)
        with mock.patch("subprocess.run", side_effect=AssertionError("unexpected conversion")):
            self.assertTrue(self.manager.install_model(self.key))
        model = registry.find_model(self.weights, self.key)
        self.assertEqual(json.loads((model.path / "install_info.json").read_text())["hf_repo_id"], "example/checkpoint")
        installed, offers = self.manager.get_all_model_details()
        self.assertEqual([m["id"] for m in installed], [self.key])
        self.assertEqual(next(m for m in offers if m["id"] == self.key)["install_status"], "installed")
        spec = installed[0]["spec"]
        self.assertEqual((spec["steps"], spec["guidance"], spec["power_modes"]), (3, 5.0, ["best performance"]))
        engine = GenAIEngine(model, ["CPU"] * 3)
        output = engine("a tree", negative_prompt="fog", seed=17)
        self.assertEqual(output.size, (128, 64))
        self.pipe.generate.assert_called_with("a tree", negative_prompt="fog", rng_seed=17,
                                              num_inference_steps=3, guidance_scale=5.0, width=128, height=64)

    def test_qwen_image_keeps_cfg_active_without_a_user_negative_prompt(self):
        model = registry.catalog_model(self.weights, "qwen_image")
        snapshot(model.path, "QwenImagePipeline", True)
        engine = GenAIEngine(model, ["CPU"] * 3)
        engine("a tree")
        self.pipe.generate.assert_called_with("a tree", negative_prompt=" ", num_inference_steps=50,
                                              guidance_scale=4.0, width=1024, height=1024)
        engine("a tree", negative_prompt="fog")
        self.assertEqual(self.pipe.generate.call_args.kwargs["negative_prompt"], "fog")
        engine("a tree", guidance_scale=1.0)
        self.assertNotIn("negative_prompt", self.pipe.generate.call_args.kwargs)

    def test_text_to_image_export_uses_int4_only_for_qwen(self):
        run_child = subprocess.run
        for key, family, weight_format in (
            ("qwen_image", "QwenImagePipeline", "int4"),
            ("qwen_image_2_1", "QwenImage21Pipeline", "int4"),
            ("z_image_turbo", "ZImagePipeline", "fp16"),
        ):
            with self.subTest(model=key):
                self.download(family, False)
                if weight_format == "int4":
                    # A previous FP16 install must not satisfy the INT4 offer.
                    previous = self.weights / "stable-diffusion-ov" / key
                    snapshot(previous, family, True)

                def export(command, **kwargs):
                    source = Path(command[command.index("--model") + 1])
                    self.assertTrue((source / "transformer/model.safetensors").is_file())
                    scratch = run_child([sys.executable, "-c", "import tempfile; print(tempfile.gettempdir())"],
                                        env=kwargs["env"], check=True, capture_output=True, text=True)
                    stage = Path(command[-1]).parent
                    self.assertTrue(Path(scratch.stdout.strip()).is_relative_to(stage))
                    snapshot(Path(command[-1]), family, True)
                    return subprocess.CompletedProcess(command, 0)

                with mock.patch("subprocess.run", side_effect=export) as run:
                    self.assertTrue(self.manager.install_model(key))
                run.assert_called_once()
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("--weight-format") + 1], weight_format)
                self.assertEqual(command[command.index("--task") + 1], "text-to-image")
                if weight_format == "int4":
                    self.assertFalse((previous / "install_info.json").exists())
                    self.assertTrue((previous / "model_index.json").is_file())

    def test_qwen_image_2_1_preset_and_minimum_steps(self):
        model = registry.catalog_model(self.weights, "qwen_image_2_1")
        self.assertEqual(model.entry["repo"], "Qwen/Qwen-Image-2.1")
        snapshot(model.path, "QwenImage21Pipeline", True)
        engine = GenAIEngine(model, ["CPU"] * 3)
        with self.assertRaisesRegex(ValueError, "at least 2"):
            engine("a tree", num_inference_steps=1)
        self.pipe.generate.assert_not_called()
        engine("a tree", negative_prompt="fog")
        self.pipe.generate.assert_called_with("a tree", num_inference_steps=40, guidance_scale=1.0,
                                              width=1024, height=1024)
        engine("a tree", num_inference_steps=2, guidance_scale=4.0)
        self.assertEqual(self.pipe.generate.call_args.kwargs["negative_prompt"], " ")

    def test_flux_qwen_and_z_image_sizes_are_configurable(self):
        # Steps follow GenAI's check_image_size: Flux/Qwen need vae_scale_factor * 2, Z-Image
        # vae_scale_factor; the plug-in never goes below 16.
        for name, family, kind, vae, step in (
            ("flux", "FluxPipeline", "text-to-image", KL_VAE, 16),
            ("klein", "Flux2KleinPipeline", "text-to-image", KL_VAE, 16),
            ("qwen", "QwenImagePipeline", "text-to-image", QWEN_IMAGE_VAE, 16),
            ("qwen21", "QwenImage21Pipeline", "text-to-image", QWEN_IMAGE_21_VAE, 32),
            ("zimage", "ZImagePipeline", "text-to-image", KL_VAE, 16),
            ("fill", "FluxFillPipeline", "inpainting", KL_VAE, 16),
            ("sdxl", "StableDiffusionXLPipeline", "text-to-image", KL_VAE, 16),
        ):
            with self.subTest(family=family):
                snapshot(self.weights / name, family, True, vae)
                model = next(m for m in registry.discover(self.weights) if m.path.name == name)
                spec = registry.installed_spec(model)
                self.assertEqual(spec["kind"], kind)
                expected = family.startswith(("Flux", "QwenImage", "ZImage")) and kind == "text-to-image"
                self.assertEqual(spec["size_configurable"], expected)
                self.assertEqual((spec["min_size"], spec["max_size"], spec["size_step"]), (256, 2048, step))

    def test_qwen_image_2_1_sizes_must_be_multiples_of_32(self):
        model = registry.catalog_model(self.weights, "qwen_image_2_1")
        snapshot(model.path, "QwenImage21Pipeline", True, QWEN_IMAGE_21_VAE)
        GenAIEngine(model, ["CPU"] * 3, (1024, 768))
        self.pipe.reshape.assert_called_with(1, 768, 1024, 1.0)
        for size in ((1040, 768), (1024, 784)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "multiple of 32"):
                GenAIEngine(model, ["CPU"] * 3, size)

    def test_chosen_size_is_compiled_validated_and_cached_per_size(self):
        model = registry.catalog_model(self.weights, "qwen_image_2_1")
        snapshot(model.path, "QwenImage21Pipeline", True)
        engine = GenAIEngine(model, ["CPU"] * 3, (1024, 768))
        self.pipe.reshape.assert_called_with(1, 768, 1024, 1.0)
        self.assertEqual(self.pipe.compile.call_args.kwargs["CACHE_DIR"], str(model.path / "cache" / "1024x768"))
        engine("a tree")
        self.assertEqual((self.pipe.generate.call_args.kwargs["width"],
                          self.pipe.generate.call_args.kwargs["height"]), (1024, 768))
        for size in ((1000, 768), (128, 128), (4096, 1024)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "multiple of 16"):
                GenAIEngine(model, ["CPU"] * 3, size)
        sdxl = self.weights / "sdxl"
        snapshot(sdxl, "StableDiffusionXLPipeline", True)
        with self.assertRaisesRegex(ValueError, "cannot be changed"):
            GenAIEngine(next(m for m in registry.discover(self.weights) if m.path == sdxl), ["CPU"] * 3, (512, 512))

    def test_size_caches_keep_the_most_recent_sizes(self):
        model = registry.catalog_model(self.weights, "z_image_turbo")
        snapshot(model.path, "ZImagePipeline", True)
        cache = model.path / "cache"
        cache.mkdir()
        (cache / "flat-layout.blob").write_bytes(b"old")
        for i, size in enumerate(((512, 512), (768, 768), (1024, 1024), (1280, 1280))):
            GenAIEngine(model, ["CPU"] * 3, size)
            os.utime(cache / f"{size[0]}x{size[1]}", (1000 + i, 1000 + i))  # deterministic order
        GenAIEngine(model, ["CPU"] * 3, (768, 768))  # reuse makes 768 the most recent again
        self.assertEqual(sorted(d.name for d in cache.iterdir()), ["1024x1024", "1280x1280", "768x768"])
        sdxl = self.weights / "sdxl"
        snapshot(sdxl, "StableDiffusionXLPipeline", True)
        (sdxl / "cache").mkdir()
        (sdxl / "cache" / "kept.blob").write_bytes(b"fixed-size models keep the flat cache")
        GenAIEngine(next(m for m in registry.discover(self.weights) if m.path == sdxl), ["CPU"] * 3)
        self.assertEqual(self.pipe.compile.call_args.kwargs["CACHE_DIR"], str(sdxl / "cache"))
        self.assertTrue((sdxl / "cache" / "kept.blob").exists())

    def test_z_image_turbo_is_unguided(self):
        model = registry.catalog_model(self.weights, "z_image_turbo")
        snapshot(model.path, "ZImagePipeline", True)
        engine = GenAIEngine(model, ["CPU"] * 3)
        engine("a tree", negative_prompt="ignored")
        self.pipe.generate.assert_called_with("a tree", num_inference_steps=9, guidance_scale=0.0,
                                              width=1024, height=1024)
        with self.assertRaises(ValueError):
            engine("a tree", guidance_scale=0.5)

    def test_local_export_needs_no_marker_and_inpaint_uses_mask_and_strength(self):
        path = self.weights / "user" / "My Export"
        snapshot(path, "FluxFillPipeline", True)
        snapshot(self.weights / "raw", "StableDiffusionPipeline", False)
        snapshot(self.weights / ".genai-install-test" / "export", "FluxFillPipeline", True)
        installed, _ = self.manager.get_all_model_details()
        self.assertEqual(len(installed), 1)
        self.assertEqual(installed[0]["spec"]["kind"], "inpainting")
        model = registry.find_model(self.weights, installed[0]["id"])
        self.assertEqual(model.path, path)
        image = self.weights / "image.png"
        mask = self.weights / "mask.png"
        Image.new("RGB", (192, 96)).save(image)
        Image.new("L", (192, 96)).save(mask)
        engine = GenAIEngine(model, ["CPU"] * 3)
        engine("paint", image_path=image, mask_path=mask, seed=2, strength=0.6, negative_prompt="ignored")
        args, kwargs = self.pipe.generate.call_args
        self.assertEqual([tuple(t.shape) for t in args[1:]], [(1, 96, 192, 3)] * 2)
        self.assertEqual((kwargs["width"], kwargs["height"], kwargs["strength"], kwargs["rng_seed"]),
                         (192, 96, 0.6, 2))
        self.assertNotIn("negative_prompt", kwargs)
        self.text.assert_not_called()

    def test_inpainting_pads_inputs_and_crops_output(self):
        path = self.weights / "inpainting"
        snapshot(path, "FluxFillPipeline", True)
        model = next(registry.discover(self.weights))
        engine = GenAIEngine(model, ["CPU"] * 3)
        image = self.weights / "image.png"
        mask = self.weights / "mask.png"

        for size, padded_size in (((193, 95), (208, 96)), ((7, 5), (16, 16))):
            with self.subTest(size=size):
                width, height = size
                padded_width, padded_height = padded_size
                Image.new("RGB", size, (10, 20, 30)).save(image)
                mask_image = Image.new("L", size)
                mask_image.putpixel((width - 1, height - 1), 255)
                mask_image.save(mask)
                rendered = np.full((1, padded_height, padded_width, 3), 255, dtype=np.uint8)
                rendered[0, :height, :width] = (1, 2, 3)
                self.pipe.generate.return_value = SimpleNamespace(data=rendered)

                result = engine("paint", image_path=image, mask_path=mask)

                args, kwargs = self.pipe.generate.call_args
                input_image, input_mask = (tensor.data[0] for tensor in args[1:])
                self.assertEqual((kwargs["width"], kwargs["height"]), padded_size)
                self.assertEqual(input_image.shape, (padded_height, padded_width, 3))
                self.assertEqual(input_mask.shape, input_image.shape)
                self.assertEqual(tuple(input_image[-1, -1]), (10, 20, 30))
                self.assertEqual(tuple(input_mask[height - 1, width - 1]), (255, 255, 255))
                self.assertEqual(np.count_nonzero(input_mask), 3)
                self.assertEqual(result.size, size)
                np.testing.assert_array_equal(np.asarray(result), rendered[0, :height, :width])

    def test_failed_conversion_keeps_previous_folder_and_can_retry(self):
        model = registry.catalog_model(self.weights, self.key)
        model.path.mkdir(parents=True)
        previous = model.path / "previous"
        previous.touch()
        metadata, transfer = self.download("StableDiffusionXLInpaintPipeline", False)
        def fail(cmd, stdout, **kwargs):
            stdout.write("first diagnostic\n" + "more output\n" * 20 + "write failed\n")
            return subprocess.CompletedProcess(cmd, 3)

        with mock.patch("subprocess.run", side_effect=fail):
            self.assertFalse(self.manager.install_model(self.key))
        details = self.manager.get_error_details(self.key)[1]
        log = self.manager._download_cache(self.key) / "export_output.log"
        self.assertIn(str(log), details)
        self.assertIn("write failed", details)
        self.assertIn("first diagnostic", log.read_text())
        self.assertTrue(previous.exists())
        self.assertFalse(list(model.path.parent.glob(".genai-install-*")))

        # A new installer can retry conversion even with no connection to the Hub.
        self.manager = ModelManager(self.weights, NPUArchitecture.ARCH_NONE, False)
        metadata.side_effect = transfer.side_effect = AssertionError("unexpected network access")
        def export(cmd, **kwargs):
            self.assertEqual(cmd[cmd.index("--task") + 1], "image-to-image")
            checkpoint = Path(cmd[cmd.index("--model") + 1]) / "transformer/model.safetensors"
            self.assertEqual(checkpoint.read_bytes(), b"checkpoint")
            snapshot(Path(cmd[-1]), "StableDiffusionXLInpaintPipeline", True)
            return subprocess.CompletedProcess(cmd, 0)
        with mock.patch("subprocess.run", side_effect=export):
            self.assertTrue(self.manager.install_model(self.key))
        self.assertFalse(previous.exists())
        self.assertFalse(list(self.weights.rglob("model.safetensors")))
        self.paint.assert_called_once()

    def test_cancellation_after_compile_does_not_publish(self):
        _, transfer = self.download("StableDiffusionPipeline", True)
        self.pipe.compile.side_effect = lambda *a, **kw: self.manager.cancel_install(self.key)
        self.assertFalse(self.manager.install_model(self.key))
        self.assertEqual(self.manager.get_install_status(self.key)["state"], "cancelled")
        self.assertFalse(registry.catalog_model(self.weights, self.key).path.exists())
        self.assertFalse(list(registry.discover(self.weights)))

        self.pipe.compile.side_effect = None
        transfer.side_effect = AssertionError("unexpected download after cancellation")
        self.assertTrue(self.manager.install_model(self.key))
        self.assertFalse(self.manager._download_cache(self.key).exists())

    def test_bad_export_does_not_hide_other_models(self):
        broken = self.weights / "broken"
        snapshot(broken, "UnknownPipeline", True)
        snapshot(self.weights / "working", "StableDiffusionPipeline", True)
        self.text.side_effect = lambda path: self.pipe if Path(path) != broken else self.unsupported()
        with self.assertLogs(level="WARNING") as logs:
            installed, _ = self.manager.get_all_model_details()
        self.assertEqual([m["name"] for m in installed], ["working"])
        self.assertIn(str(broken), logs.output[0])

    @staticmethod
    def unsupported():
        raise RuntimeError("Unsupported pipeline")

    def test_flux_2_klein_offers_npu_power_modes(self):
        model = registry.catalog_model(self.weights, "flux_2_klein_4b")
        self.assertEqual(model.profiles(["CPU", "GPU", "NPU"], "5000"), {
            "best performance": ["GPU"] * 3,
            "balanced": ["GPU", "NPU", "GPU"],
            "best power efficiency": ["NPU", "NPU", "GPU"],
        })
        self.assertEqual(list(model.profiles(["CPU", "GPU", "NPU"], "FFFF")),
                         ["best performance", "balanced", "best power efficiency"])
        # Klein needs a Panther Lake (5000) or newer NPU, and a GPU for the other parts.
        for older in ("3720", "4000", "bogus"):
            self.assertEqual(list(model.profiles(["CPU", "GPU", "NPU"], older)), ["best performance"])
        self.assertEqual(list(model.profiles(["CPU", "NPU"], "5000")), ["best performance"])
        self.assertEqual(list(model.profiles(["CPU", "GPU"], "0000")), ["best performance"])

    def test_existing_power_profile_never_selects_an_unavailable_device(self):
        model = registry.catalog_model(self.weights, "sdxl_turbo_square")
        model.path.mkdir(parents=True)
        (model.path / "config.json").write_text(json.dumps({
            "power modes supported": "yes", "balanced": ["CPU", "NPU", "GPU"],
        }))
        devices = ["CPU", "GPU.0", "GPU.1", "NPU"]
        self.assertEqual(model.profiles(devices, "4000")["balanced"], ["CPU", "NPU", "GPU.1"])
        self.assertNotIn("balanced", model.profiles(devices, "3720"))
        self.assertEqual(model.profiles(["CPU"], "0000"), {"best performance": ["CPU"] * 3})

    def test_model_details_transport_carries_complete_spec(self):
        models = [[{"id": "local", "name": "model" * 1500, "spec": {"kind": "inpainting"}}], []]
        server, client = socket.socketpair()
        manager = mock.Mock()
        manager.get_all_model_details.return_value = models
        worker = threading.Thread(target=run_connection_routine, args=(manager, server))
        worker.start()
        with client, client.makefile("rb") as stream:
            client.sendall(b"get_all_model_details_v2")
            size = int.from_bytes(stream.read(4), "big")
            self.assertEqual(json.loads(stream.read(size)), models)
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
