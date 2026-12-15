#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""Tests for inpainting from the chat: the action's schema and the job that exports the selection as the mask.

The job runs with GIMP stubbed out. Needs no GIMP, OpenVINO or network.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import json
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock

PLUGINS = os.path.join(os.path.dirname(__file__), "..", "..", "gimpopenvino", "plugins")
sys.path[:0] = [
    os.path.join(PLUGINS, "ai_chat_ov"),
    os.path.join(PLUGINS, "openvino_utils"),
    os.path.join(PLUGINS, "openvino_utils", "tools"),
]

_gi = types.ModuleType("gi")
_repository = types.ModuleType("gi.repository")
_repository.Gimp = mock.MagicMock()
_repository.Gio = mock.MagicMock()
_gi.repository = _repository
sys.modules.setdefault("gi", _gi)
sys.modules.setdefault("gi.repository", _repository)
_plugin_utils = types.ModuleType("plugin_utils")
_plugin_utils.save_image = lambda *a, **k: None
sys.modules.setdefault("plugin_utils", _plugin_utils)

import ai_chat_ov_server as server  # noqa: E402
import chat_dispatch  # noqa: E402
from chat_actions_schema import (  # noqa: E402
    ACTIONS,
    CHAT_INPAINT_MODELS,
    chat_inpaint_models,
    format_installed_models,
    installed_models_context,
    describe_action,
    detect_conflict,
    INPAINT_MODELS,
    infer_inpaint_model,
    installed_inpaint_models,
    sd_default_settings,
    sd_max_guidance,
    plugin_only_sd_models,
    unsupported_setting_notes,
    validate_action,
)

MODEL = "sd_1.5_inpainting"
ORDER = "inpaint the selection with a red door"


def make_export(weights, model_id=MODEL):
    """A folder that looks like an OpenVINO export of a catalog model."""
    from tools import genai_models

    path = genai_models.catalog_model(weights, model_id).path
    for component in ("text_encoder", "unet", "vae_decoder", "vae_encoder"):
        os.makedirs(path / component, exist_ok=True)
        (path / component / "openvino_model.xml").write_text("<net/>")
        (path / component / "openvino_model.bin").write_text("x")
    (path / "model_index.json").write_text(json.dumps({"_class_name": "StableDiffusionInpaintPipeline"}))
    return path


class InpaintSchemaTests(unittest.TestCase):
    def test_action_needs_a_prompt_and_limits_strength(self):
        self.assertFalse(validate_action("inpaint", {})[0])
        ok, params = validate_action("inpaint", {"prompt": "a red door"})
        self.assertTrue(ok)
        self.assertEqual(params["strength"], 1.0)
        self.assertFalse(validate_action("inpaint", {"prompt": "x", "strength": 1.5})[0])
        self.assertTrue(validate_action("inpaint", {"prompt": "x", "steps": 30, "seed": 5, "guidance": 6})[0])

    def test_no_power_size_or_count_settings(self):
        # The mask fixes the size; one image per request; the inpainting model has its own setting.
        for name in ("model", "power_mode", "width", "height", "num_images"):
            self.assertNotIn(name, ACTIONS["inpaint"]["params"], name)
        self.assertEqual(ACTIONS["inpaint"]["params"]["inpaint_model"]["enum"], list(INPAINT_MODELS))

    def test_every_catalog_inpainting_model_is_usable(self):
        self.assertEqual(set(CHAT_INPAINT_MODELS), {"sd_1.5_inpainting", "sdxl_inpainting", "flux_1_fill_dev"})

    def test_the_user_can_name_an_inpainting_model(self):
        for text, expected in (
            ("inpaint the selection with a door using flux fill", "flux_1_fill_dev"),
            ("inpaint this with FLUX.1 Fill", "flux_1_fill_dev"),
            ("inpaint the selection with sdxl inpainting", "sdxl_inpainting"),
            ("inpaint with sd xl inpaint model", "sdxl_inpainting"),
            ("inpaint the selection using sd 1.5 inpainting", "sd_1.5_inpainting"),
            ("inpaint the selection with a red door", None),
            ("generate a cat with sdxl turbo", None),
        ):
            self.assertEqual(infer_inpaint_model(text), expected, text)

    def test_naming_an_inpainting_model_is_per_request_and_not_the_sticky_model(self):
        stated = server.stated_settings("inpaint the selection with a door using flux fill")
        self.assertEqual(stated["inpaint_model"], "flux_1_fill_dev")
        # The text-to-image extractor reads 'flux' as Schnell; it is ignored because inpaint takes no 'model', so it
        # is never remembered either (the server only remembers settings the chosen action accepts).
        self.assertNotIn("model", ACTIONS["inpaint"]["params"])
        self.assertNotIn("inpaint_model", server.STICKY_SETTINGS)
        self.assertTrue(validate_action("inpaint", {"prompt": "x", "inpaint_model": "flux_1_fill_dev"})[0])
        self.assertFalse(validate_action("inpaint", {"prompt": "x", "inpaint_model": "sdxl_turbo_square"})[0])

    def test_an_inpainting_model_is_not_mistaken_for_the_text_to_image_model_with_the_same_first_word(self):
        from chat_actions_schema import infer_sd_model

        for text in ("generate a cat with flux fill", "generate a cat with flux.1 fill", "draw a dog with sdxl inpainting",
                     "make a car using sd 1.5 inpainting"):
            self.assertIsNone(infer_sd_model(text), text)
        # The plain names still work.
        self.assertEqual(infer_sd_model("generate a cat with flux"), "flux_1_schnell_int4")
        self.assertEqual(infer_sd_model("generate a cat with flux schnell"), "flux_1_schnell_int4")
        self.assertEqual(infer_sd_model("a cat with sdxl turbo"), "sdxl_turbo_square")

    def test_a_new_image_request_naming_an_inpainting_model_gets_a_pointer_to_inpainting(self):
        text = "generate a cat with flux fill"
        result = server.attach_notes({"type": "action", "action": "generate_image", "params": {"prompt": text}}, text)
        self.assertEqual(len(result["notes"]), 1)
        self.assertIn("FLUX.1 Fill", result["notes"][0])
        self.assertIn("inpaint the selection", result["notes"][0])
        # No note when the user really is inpainting, or names no inpainting model.
        inpaint = "inpaint the selection with a door using flux fill"
        kept = server.attach_notes({"type": "action", "action": "inpaint", "params": {"prompt": "a door"}}, inpaint)
        self.assertNotIn("notes", kept)
        plain = "generate a cat with flux"
        self.assertNotIn("notes", server.attach_notes({"type": "action", "action": "generate_image", "params": {"prompt": plain}}, plain))

    def test_each_model_keeps_its_own_defaults(self):
        self.assertEqual(sd_default_settings("sd_1.5_inpainting"), (20, 7.5))
        self.assertEqual(sd_default_settings("flux_1_fill_dev"), (28, 30.0))
        self.assertEqual(sd_max_guidance("flux_1_fill_dev"), 50.0)
        self.assertTrue(validate_action("inpaint", {"prompt": "x", "guidance": 35})[0])  # FLUX Fill's range

    def test_inpaint_words_are_not_a_generate_request(self):
        self.assertEqual(detect_conflict("generate_image", ORDER), "inpaint")
        self.assertIsNone(detect_conflict("inpaint", ORDER))
        self.assertEqual(detect_conflict("inpaint", "generate a red door"), "generate_image")

    def test_ordered_inpaint_keeps_the_users_words(self):
        result = server.ordered_action("inpaint", ORDER)
        self.assertEqual(result["action"], "inpaint")
        self.assertTrue(validate_action("inpaint", result["params"])[0])

    def test_a_generate_action_for_an_inpaint_order_is_corrected(self):
        wrong = {"type": "action", "action": "generate_image", "params": {"prompt": ORDER}}
        fixed = server.resolve_conflict(wrong, ORDER)
        self.assertEqual(fixed["action"], "inpaint")

    def test_asking_what_an_action_is_gets_an_answer_not_the_action(self):
        # Regression: 'what is inpainting?' was proposed as an inpaint action because the word is an action word.
        ask = lambda text: {"type": "reply", "text": "Inpainting redraws part of an image."}  # noqa: E731
        for text in ("what is inpainting?", "What's inpainting", "what are upscaling and segmentation?",
                     "what is super resolution?", "how does inpainting work?", "tell me about segmentation"):
            wrong = {"type": "action", "action": "inpaint", "params": {"prompt": "inpainting"}}
            fixed = server.resolve_conflict(wrong, text, ask=ask)
            self.assertEqual(fixed["type"], "reply", text)
            # An empty reply must not be turned into the action either.
            empty = server.resolve_conflict({"type": "reply", "text": ""}, text, ask=ask)
            self.assertEqual(empty["type"], "reply", text)

    def test_real_orders_that_mention_the_action_are_still_orders(self):
        wrong = {"type": "action", "action": "generate_image", "params": {"prompt": ORDER}}
        for text in (ORDER, "can you inpaint the selection with a red door?", "please inpaint the selection with grass"):
            fixed = server.resolve_conflict(dict(wrong), text)
            self.assertEqual(fixed.get("action"), "inpaint", text)
        empty = server.resolve_conflict({"type": "reply", "text": ""}, ORDER)
        self.assertEqual(empty["action"], "inpaint")

    def test_help_text_mentions_inpainting(self):
        self.assertIn("inpaint the selection", server.HELP_TEXT)

    def test_card_says_the_selection_is_the_mask(self):
        _ok, params = validate_action("inpaint", {"prompt": "a red door", "steps": 25})
        text = describe_action("inpaint", params)
        self.assertIn("selection is the mask", text)
        self.assertIn("a red door", text)
        self.assertIn("25 steps", text)

    def test_inpainting_gets_no_unsupported_note(self):
        self.assertEqual(unsupported_setting_notes(ORDER), [])

    def test_inpainting_models_are_not_listed_as_plugin_only(self):
        with tempfile.TemporaryDirectory() as weights:
            names = [name for name, _present in plugin_only_sd_models(weights)]
            self.assertFalse(any("Inpainting" in name or "Fill" in name for name in names))
            self.assertTrue(any("Controlnet" in name for name in names))

    def test_installed_inpaint_models_follow_the_files_in_catalog_order(self):
        with tempfile.TemporaryDirectory() as weights:
            self.assertEqual(installed_inpaint_models(weights), [])
            make_export(weights, "flux_1_fill_dev")
            self.assertEqual(installed_inpaint_models(weights), ["flux_1_fill_dev"])
            make_export(weights)
            self.assertEqual(installed_inpaint_models(weights), [MODEL, "flux_1_fill_dev"])


class InpaintModelListTests(unittest.TestCase):
    def test_models_answer_says_how_to_inpaint_and_whether_the_model_is_there(self):
        with tempfile.TemporaryDirectory() as weights:
            before = format_installed_models([], inpaint=chat_inpaint_models(weights))
            self.assertIn("inpaint the selection with", before)
            for name in ("Stable Diffusion 1.5 [Inpainting] [FP16]", "Stable Diffusion XL [Inpainting] [FP16]", "FLUX.1 Fill [Inpainting] [INT4]"):
                self.assertIn(f"- {name} (not installed)", before)
            self.assertIn("To download one, say 'install'", before)
            make_export(weights)
            after = format_installed_models([], inpaint=chat_inpaint_models(weights))
            self.assertIn("- Stable Diffusion 1.5 [Inpainting] [FP16] (installed)", after)
            self.assertIn("- FLUX.1 Fill [Inpainting] [INT4] (not installed)", after)
            hidden = format_installed_models([], uninstalled_only=True, inpaint=chat_inpaint_models(weights))
            self.assertNotIn("inpaint the selection", hidden)

    def test_the_chat_model_is_told_inpainting_works(self):
        with tempfile.TemporaryDirectory() as weights:
            make_export(weights)
            context = installed_models_context(weights)
            self.assertIn("Inpainting from chat", context)
            self.assertIn("Stable Diffusion 1.5 [Inpainting] [FP16] (installed)", context)
            self.assertNotIn("Inpainting and ControlNet (not usable", context)


class InpaintJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.weights = os.path.join(self.tmp.name, "weights")
        os.makedirs(self.weights)
        self.image = mock.MagicMock()
        self.image.is_valid.return_value = True
        self.ctx = SimpleNamespace(
            image=self.image,
            layers=[mock.MagicMock()],
            config_path_output={"python_path": "python-venv", "weight_path": self.weights},
            path=lambda name: os.path.join(self.tmp.name, name),
            work_dir=self.tmp.name,
            require_layer=lambda what: None,
        )
        self.gimp = mock.MagicMock()
        self.gimp.Selection.is_empty.return_value = False
        self.saved = []
        self.masks = []
        for patcher in (
            mock.patch.object(chat_dispatch, "Gimp", self.gimp),
            mock.patch.object(chat_dispatch, "save_image", lambda image, layers, path: self.saved.append(path)),
            mock.patch.object(chat_dispatch, "_export_selection_mask", lambda image, path: self.masks.append(path)),
            mock.patch.object(chat_dispatch, "_sd_query", lambda *a, **k: None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_data(self):
        with open(os.path.join(self.tmp.name, "gimp_openvino_run_sd.json")) as f:
            return json.load(f)

    def job(self, **params):
        ok, cleaned = validate_action("inpaint", {"prompt": "a red door", **params})
        self.assertTrue(ok, cleaned)
        return chat_dispatch.create_job("inpaint", cleaned, self.ctx)

    def test_an_empty_selection_is_refused_before_anything_is_written(self):
        make_export(self.weights)
        self.gimp.Selection.is_empty.return_value = True
        with self.assertRaises(chat_dispatch.ActionError) as caught:
            self.job().prepare()
        self.assertIn("Select the area", str(caught.exception))
        self.assertEqual((self.saved, self.masks), ([], []))

    def test_a_missing_model_says_how_to_install_it(self):
        with self.assertRaises(chat_dispatch.ActionError) as caught:
            self.job().prepare()
        self.assertIn("install sd 1.5 inpainting", str(caught.exception))

    def test_the_first_installed_model_is_the_default(self):
        make_export(self.weights, "flux_1_fill_dev")
        make_export(self.weights, "sdxl_inpainting")
        job = self.job()
        job.prepare()
        self.assertEqual(job.model, "sdxl_inpainting")
        job.abort()

    def test_a_named_model_is_used_with_its_own_defaults(self):
        make_export(self.weights)
        make_export(self.weights, "flux_1_fill_dev")
        job = self.job(inpaint_model="flux_1_fill_dev")
        job.prepare()
        self.assertEqual(job.model, "flux_1_fill_dev")
        self.assertEqual((job.steps, job.guidance), (28, 30.0))
        job.abort()

    def test_a_named_model_that_is_not_installed_is_refused(self):
        make_export(self.weights)
        with self.assertRaises(chat_dispatch.ActionError) as caught:
            self.job(inpaint_model="flux_1_fill_dev").prepare()
        text = str(caught.exception)
        self.assertIn("FLUX.1 Fill", text)
        self.assertIn("isn't installed", text)
        self.assertIn("Stable Diffusion 1.5 [Inpainting]", text)  # what is installed

    def test_prepare_exports_mask_and_image_where_the_server_reads_them(self):
        make_export(self.weights)
        job = self.job(strength=0.6, steps=30, seed=7)
        job.prepare()
        self.assertEqual(job.model, MODEL)
        self.assertEqual(self.masks, [os.path.join(self.tmp.name, "cache0.png")])
        self.assertEqual(self.saved, [os.path.join(self.tmp.name, "cache1.png")])
        data = self.run_data()
        self.assertEqual(data["strength"], 0.6)
        self.assertEqual(data["num_infer_steps"], 30)
        self.assertEqual(data["seed"], 7)
        self.assertEqual(data["prompt"], "a red door")
        self.assertIsNone(data["initial_image"])
        job.abort()

    def test_a_loaded_inpainting_model_is_never_picked_for_a_new_image(self):
        # Regression: FLUX Fill was left loaded by an inpaint, 'generate a dog' reused it and failed on the missing mask.
        make_export(self.weights, "flux_1_fill_dev")
        with open(os.path.join(self.tmp.name, "gimp_openvino_run_sd.json"), "w") as f:
            json.dump({"model_name": "sdxl_turbo_square"}, f)
        for loaded in ("flux_1_fill_dev", "sd_1.5_inpainting", "sdxl_inpainting"):
            self.assertFalse(chat_dispatch._sd_model_usable(loaded, False), loaded)
            self.assertFalse(chat_dispatch._sd_model_usable(loaded, True), loaded)
            ok, params = validate_action("generate_image", {"prompt": "a dog"})
            job = chat_dispatch.create_job("generate_image", params, self.ctx)
            with mock.patch.object(chat_dispatch, "_sd_query", lambda *a, m=loaded, **k: m), mock.patch.object(
                chat_dispatch, "installed_sd_models", lambda _w: ["sdxl_turbo_square", "flux_1_fill_dev"]
            ):
                job.prepare()
            self.assertEqual(job.model, "sdxl_turbo_square", loaded)  # the SD plug-in's own model instead
            job.abort()
        self.assertTrue(chat_dispatch._sd_model_usable("sdxl_turbo_square", False))

    def _generate_job(self):
        ok, params = validate_action("generate_image", {"prompt": "a dog on a bench"})
        return chat_dispatch.create_job("generate_image", params, self.ctx)

    def _write_run_json(self, **values):
        with open(os.path.join(self.tmp.name, "gimp_openvino_run_sd.json"), "w") as f:
            json.dump(values, f)

    def test_with_only_an_inpainting_model_remembered_the_first_installed_image_model_is_used(self):
        # Regression: after an inpaint the SD plug-in remembered the inpainting model and chat had nothing usable.
        make_export(self.weights, "flux_1_fill_dev")
        self._write_run_json(model_name="sd_1.5_inpainting")
        job = self._generate_job()
        with mock.patch.object(chat_dispatch, "installed_sd_models", lambda _w: ["sdxl_turbo_square", "sd_1.5_square"]):
            job.prepare()
        self.assertEqual(job.model, "sdxl_turbo_square")
        self.assertIn("No image model was loaded", job.note)
        self.assertIn("use SD 1.5", job.note)
        job.abort()

    def test_the_fallback_skips_models_chat_cannot_use_and_errors_when_none_is_left(self):
        self._write_run_json(model_name="flux_1_fill_dev")
        job = self._generate_job()
        with mock.patch.object(chat_dispatch, "installed_sd_models", lambda _w: ["flux_1_fill_dev"]):
            with self.assertRaises(chat_dispatch.ActionError) as caught:
                job.prepare()
        self.assertIn("install sdxl turbo", str(caught.exception))

    def test_a_remembered_image_model_still_wins_over_the_fallback(self):
        self._write_run_json(model_name="sd_1.5_square_lcm")
        job = self._generate_job()
        with mock.patch.object(chat_dispatch, "installed_sd_models", lambda _w: ["sdxl_turbo_square", "sd_1.5_square_lcm"]):
            job.prepare()
        self.assertEqual(job.model, "sd_1.5_square_lcm")
        self.assertEqual(job.note, "")
        job.abort()

    def test_a_remembered_model_that_was_removed_falls_back_to_an_installed_one(self):
        # Review finding: the remembered model was used without checking that it is still installed.
        self._write_run_json(model_name="sd_1.5_square_lcm")
        job = self._generate_job()
        with mock.patch.object(chat_dispatch, "installed_sd_models", lambda _w: ["sdxl_turbo_square"]):
            job.prepare()
        self.assertEqual(job.model, "sdxl_turbo_square")
        self.assertIn("No image model was loaded", job.note)
        job.abort()

    def test_an_inpaint_run_restores_the_remembered_image_model(self):
        make_export(self.weights)
        self._write_run_json(model_name="sdxl_turbo_square")
        job = self.job()
        job.prepare()
        # The server records the model it ran, as stable_diffusion_ov_server.py does after a generation.
        job.sd_data.load()
        job.sd_data.set("model_name", MODEL)
        job.sd_data.save()
        job.abort()
        self.assertEqual(self.run_data()["model_name"], "sdxl_turbo_square")

    def test_default_strength_is_full(self):
        make_export(self.weights)
        job = self.job()
        job.prepare()
        data = self.run_data()
        self.assertEqual(data["strength"], 1.0)
        job.abort()

    def test_result_is_added_as_a_layer_and_files_are_removed(self):
        make_export(self.weights)
        job = self.job(seed=3)
        job.prepare()
        for name in ("cache0.png", "cache1.png"):
            open(os.path.join(self.tmp.name, name), "w").close()
        result = os.path.join(self.tmp.name, "chat_sd_result_0.png")
        open(result, "w").close()
        job.results = [(result, 3)]
        with mock.patch.object(chat_dispatch, "_add_png_as_layer") as add, mock.patch.object(
            chat_dispatch, "_open_as_new_image"
        ) as new_image:
            message = job.finish()
        add.assert_called_once_with(self.image, result, "Inpaint - 3", position=0)  # top of the stack, always visible
        new_image.assert_not_called()
        self.assertIn("new layer", message)
        left = os.listdir(self.tmp.name)
        self.assertNotIn("cache0.png", left)
        self.assertNotIn("cache1.png", left)

    def test_closed_target_image_opens_the_result_as_a_new_image(self):
        make_export(self.weights)
        job = self.job()
        job.prepare()
        result = os.path.join(self.tmp.name, "chat_sd_result_0.png")
        open(result, "w").close()
        job.results = [(result, 1)]
        self.image.is_valid.return_value = False
        with mock.patch.object(chat_dispatch, "_add_png_as_layer") as add, mock.patch.object(
            chat_dispatch, "_open_as_new_image"
        ) as new_image:
            job.finish()
        add.assert_not_called()
        new_image.assert_called_once()


if __name__ == "__main__":
    unittest.main()
