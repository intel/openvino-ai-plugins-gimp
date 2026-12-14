#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""Unit tests for the AI Chat schema and server logic. Needs no GIMP, OpenVINO or network.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "..", "gimpopenvino", "plugins", "openvino_utils", "tools"),
)

import ai_chat_ov_server as server  # noqa: E402
from chat_actions_schema import (  # noqa: E402
    MAX_PROMPT_CHARS,
    MAX_USER_PROMPT_CHARS,
    build_claude_tools,
    build_local_json_schema,
    build_system_prompt,
    describe_action,
    infer_power_mode,
    validate_action,
)
from chat_actions_schema import SD_MODELS, infer_sd_model, installed_sd_models, resolve_sd_model  # noqa: E402
from chat_actions_schema import sd_power_modes_supported  # noqa: E402
from chat_actions_schema import detect_conflict, infer_scale, is_help_question, unsupported_setting_notes  # noqa: E402
from chat_actions_schema import is_capability_question  # noqa: E402
from chat_actions_schema import names_model_exactly  # noqa: E402
from chat_actions_schema import format_installed_models, is_models_question  # noqa: E402
from chat_actions_schema import asks_for_uninstalled_models  # noqa: E402
from chat_actions_schema import format_super_resolution_models, is_super_resolution_models_question  # noqa: E402
from chat_actions_schema import build_system_prompt, installed_models_context  # noqa: E402
from chat_actions_schema import infer_guidance, infer_num_images, infer_seed, infer_steps  # noqa: E402
from chat_actions_schema import sd_default_settings, sd_ignores_negative_prompt  # noqa: E402
from chat_actions_schema import sd_max_guidance, sd_supports_img2img  # noqa: E402
from chat_actions_schema import fit_sd_size, infer_height, infer_size, infer_width, sd_size_rules  # noqa: E402
from chat_actions_schema import refresh_local_sd_models, sd_model_name  # noqa: E402
from chat_actions_schema import is_command_intent  # noqa: E402
from chat_actions_schema import install_target, resolve_install_target  # noqa: E402

TOOLS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "gimpopenvino", "plugins", "openvino_utils", "tools")


class IntentGuardTests(unittest.TestCase):
    def test_conflicts(self):
        self.assertEqual(detect_conflict("super_resolution", "generate green car but use only 5 steps"), "generate_image")
        self.assertEqual(detect_conflict("segment", "draw a blue car"), "generate_image")
        self.assertEqual(detect_conflict("generate_image", "upscale this 2x"), "super_resolution")
        self.assertEqual(detect_conflict("img2img", "segment the car"), "segment")

    def test_no_conflict(self):
        self.assertIsNone(detect_conflict("generate_image", "generate a blue car"))
        self.assertIsNone(detect_conflict("img2img", "generate it again in watercolor"))
        self.assertIsNone(detect_conflict("super_resolution", "upscale this 4x"))
        self.assertIsNone(detect_conflict("generate_image", "make it red"))  # no strong words either way
        self.assertIsNone(detect_conflict("generate_image", "generate an image then upscale it"))

    def test_scale(self):
        self.assertEqual(infer_scale("upscale 4x"), 4)
        self.assertEqual(infer_scale("x3 please"), 3)
        self.assertEqual(infer_scale("make it 2 times bigger"), 2)
        self.assertIsNone(infer_scale("upscale this"))
        self.assertIsNone(infer_scale("upscale 8x"))

    def test_unsupported_notes(self):
        joined = " ".join(unsupported_setting_notes("generate a car with 5 inference steps, seed 42 on GPU"))
        self.assertIn("device", joined)
        self.assertNotIn("steps", joined)
        self.assertEqual(unsupported_setting_notes("generate a blue car"), [])
        self.assertEqual(unsupported_setting_notes("take two steps back"), [])

    def test_resolve_conflict(self):
        wrong = {"type": "action", "action": "super_resolution", "params": {"scale": 2}}
        good_retry = lambda t: {"type": "action", "action": "generate_image", "params": {"prompt": "green car"}}
        fixed = server.resolve_conflict(dict(wrong), "generate green car but use only 5 steps", retry=good_retry)
        self.assertEqual(fixed["action"], "generate_image")
        self.assertEqual(server.resolve_conflict(dict(wrong), "generate green car", retry=None)["type"], "reply")
        bad_retry = lambda t: {"type": "action", "action": "segment", "params": {}}
        self.assertEqual(server.resolve_conflict(dict(wrong), "generate green car", retry=bad_retry)["type"], "reply")
        gen = {"type": "action", "action": "generate_image", "params": {"prompt": "x"}}
        up = server.resolve_conflict(dict(gen), "upscale this 4x")
        self.assertEqual((up["action"], up["params"]["scale"]), ("super_resolution", 4))
        self.assertEqual(server.resolve_conflict(dict(gen), "segment the car")["action"], "segment")
        self.assertEqual(server.resolve_conflict(dict(wrong), "upscale this 2x"), wrong)

    def test_help_questions(self):
        proposed = {"type": "action", "action": "generate_image", "params": {"prompt": ""}}
        for text in ("what can you do?", "which SD models do I have?"):
            self.assertEqual(server.resolve_conflict(dict(proposed), text)["type"], "reply", text)
        self.assertTrue(is_help_question("what can you do?"))
        self.assertTrue(is_help_question("which sd models do i have"))
        self.assertFalse(is_help_question("can you generate a green car?"))
        self.assertFalse(is_help_question("generate a blue car"))
        self.assertFalse(is_help_question("how do I upscale"))

    def test_capability_and_bare_action_reply(self):
        for text in ("what can you do", "What can you do?", "help", "what can I ask you"):
            self.assertTrue(is_capability_question(text), text)
            reply = server.resolve_conflict({"type": "reply", "text": "generate_image"}, text)
            self.assertEqual(reply, {"type": "reply", "text": server.HELP_TEXT}, text)
        for text in ("what do you think of my image", "generate a car", "which sd models do i have"):
            self.assertFalse(is_capability_question(text), text)
        self.assertEqual(
            server.resolve_conflict({"type": "reply", "text": "segment"}, "which sd models do i have")["text"],
            server.HELP_TEXT,
        )
        self.assertEqual(
            server.resolve_conflict({"type": "reply", "text": "super_resolution"}, "blah")["text"], server.CLARIFY_TEXT
        )
        keep = {"type": "reply", "text": "Yes."}
        self.assertEqual(server.resolve_conflict(dict(keep), "do you like cats"), keep)

    def test_attach_notes(self):
        action = {"type": "action", "action": "generate_image", "params": {"prompt": "x"}}
        self.assertIn("device", server.attach_notes(dict(action), "generate x on the GPU")["notes"][0])
        self.assertNotIn("notes", server.attach_notes(dict(action), "generate x with 5 steps"))
        self.assertNotIn("notes", server.attach_notes({"type": "reply", "text": "hi"}, "5 steps"))


class ModelsQuestionTests(unittest.TestCase):
    def test_super_resolution_inventory(self):
        for text in (
            "what models I have for super resolution",
            "list my upscaling models",
            "which super-resolution model is installed",
            "can we switch between models for upscaling",
            "what models are there for upscale",
            "what models are installed for upscale?",
            "which models can upscale",
        ):
            self.assertTrue(is_super_resolution_models_question(text), text)
        for text in (
            "use the super resolution model on this image",
            "upscale this using the best model",
            "use esrgan to upscale 2x",
            "use esrgan and upscale by 2",
            "what is the best way to upscale this?",
            "upscale this using the best model",
            "what Stable Diffusion models do I have",
        ):
            self.assertFalse(is_super_resolution_models_question(text), text)

        with tempfile.TemporaryDirectory() as weights:
            self.assertIn("No Super Resolution models", format_super_resolution_models(weights))
            directory = os.path.join(weights, "superresolution-ov")
            os.mkdir(directory)
            for filename in ("realesrgan-x4-fp16.xml", "realesrgan-x4-fp16.bin", "single-image-super-resolution-1033.xml"):
                with open(os.path.join(directory, filename), "w"):
                    pass
            reply = format_super_resolution_models(weights)
            self.assertIn("- esrgan", reply)
            self.assertNotIn("- sr_1033", reply)
            self.assertIn("AI Chat can upscale with: esrgan.", reply)
            with open(os.path.join(directory, "single-image-super-resolution-1033.bin"), "w"):
                pass
            reply = format_super_resolution_models(weights)
            self.assertIn("- sr_1033", reply)
            self.assertIn("sr_1033 (default), esrgan. Name one to switch", reply)

            context = installed_models_context(weights)
            self.assertIn("- Stable Diffusion: none", context)
            self.assertIn("- Super Resolution: esrgan, sr_1033.", context)
            self.assertIn(context, build_system_prompt(context))
        self.assertEqual(installed_models_context(""), "")
        self.assertNotIn("Models installed", build_system_prompt())

    def test_prompt_makes_reply_the_default_for_questions(self):
        # Measured on the local model: wording like this cut question->action mistakes the most.
        prompt = build_system_prompt()
        self.assertIn("A question is never an order", prompt)
        self.assertIn("ONLY when the user orders you", prompt)

    def test_generic_sdxl_is_not_the_base_model(self):
        self.assertEqual(infer_sd_model("generate a green car using sdxl model"), "sdxl_base_1.0_square")
        self.assertFalse(names_model_exactly("sdxl_base_1.0_square", "generate a green car using sdxl model"))
        self.assertTrue(names_model_exactly("sdxl_base_1.0_square", "use sdxl base"))
        self.assertTrue(names_model_exactly("sdxl_base_1.0_square", "use sdxl 1.0"))
        self.assertTrue(names_model_exactly("sdxl_turbo_square", "use sdxl turbo"))
        self.assertEqual(resolve_sd_model("sdxl_base_1.0_square", ["sdxl_turbo_square", "sd_1.5_square_lcm"])[0], "sdxl_turbo_square")

    def test_detection(self):
        for text in (
            "which sd models do i have",
            "What models are installed?",
            "list the available models",
            "which model is loaded",
            "show me my stable diffusion models",
        ):
            self.assertTrue(is_models_question(text), text)
        for text in (
            "generate a car with the sdxl turbo model",
            "upscale this using the best model",
            "which llm model are you using",
            "what can you do",
            "make a blue car",
        ):
            self.assertFalse(is_models_question(text), text)

    def test_format(self):
        none = format_installed_models([])
        self.assertIn("No Stable Diffusion models", none)
        both = format_installed_models(
            ["sdxl_turbo_square", "sd_1.5_square_lcm"], loaded="sd_1.5_square_lcm", power_mode_ids=["sd_1.5_square_lcm"]
        )
        self.assertIn("Stable Diffusion XL Turbo [Square] [FP16]\n", both + "\n")
        self.assertIn("Stable Diffusion 1.5 LCM [Square] [FP16] (loaded, power modes)", both)
        self.assertNotIn("None is loaded", both)
        unloaded = format_installed_models(["sd_1.5_square_lcm"], loaded=None)
        self.assertIn("None is loaded", unloaded)

    def test_not_installed_models_are_listed(self):
        reply = format_installed_models(["sdxl_turbo_square", "sd_1.5_square_lcm"])
        installed_part, _sep, missing_part = reply.partition("Not installed yet")
        self.assertTrue(missing_part, reply)
        self.assertIn("FLUX.1 Schnell", missing_part)
        self.assertNotIn("FLUX.1 Schnell", installed_part)
        self.assertNotIn("Stable Diffusion XL Turbo", missing_part)  # installed ones are not offered again
        self.assertIn("say 'install'", missing_part)

    def test_not_installed_only_answer(self):
        reply = format_installed_models(["sdxl_turbo_square"], uninstalled_only=True)
        self.assertNotIn("Installed Stable Diffusion models", reply)
        self.assertNotIn("Stable Diffusion XL Turbo", reply)
        self.assertIn("Not installed yet", reply)
        everything = format_installed_models(list(SD_MODELS), uninstalled_only=True)
        self.assertIn("already installed", everything)
        self.assertNotIn("Not installed yet", format_installed_models(list(SD_MODELS)))

    def test_questions_about_what_can_be_downloaded(self):
        for text in (
            "what models are available for image generation ?",
            "show list of models not installed",
            "which models can I download?",
            "what image models can i install",
            "list downloadable models",
        ):
            self.assertTrue(is_models_question(text), text)
        for text in ("show list of models not installed", "which models can I download?", "list downloadable models"):
            self.assertTrue(asks_for_uninstalled_models(text), text)
        for text in ("what models are available for image generation ?", "which sd models do i have"):
            self.assertFalse(asks_for_uninstalled_models(text), text)
        for text in ("download sdxl turbo", "install the flux model"):
            self.assertFalse(is_models_question(text), text)

    def test_llm_context_names_the_installable_models(self):
        with tempfile.TemporaryDirectory() as weights:
            self.assertIn("Not installed (say 'install <name>' to download):", installed_models_context(weights))


class SdSettingsTests(unittest.TestCase):
    def test_img2img_needs_a_reference_to_the_image(self):
        wrong = {"type": "action", "action": "img2img", "params": {"prompt": "red fox", "strength": 0.8, "num_images": 3}}
        fixed = server.resolve_conflict(dict(wrong, params=dict(wrong["params"])), "make 3 images of a red fox")
        self.assertEqual(fixed["action"], "generate_image")
        self.assertEqual(fixed["params"]["prompt"], "red fox")
        self.assertEqual(fixed["params"]["num_images"], 3)
        self.assertNotIn("strength", fixed["params"])
        for text in ("turn this into a watercolor", "make it look like a sketch", "transform the layer into a fox"):
            kept = server.resolve_conflict(dict(wrong, params=dict(wrong["params"])), text)
            self.assertEqual(kept["action"], "img2img", text)

    def test_extractors(self):
        self.assertEqual(infer_steps("generate a car in 8 steps"), 8)
        self.assertEqual(infer_steps("use 12 inference steps"), 12)
        self.assertEqual(infer_steps("steps: 6"), 6)
        self.assertIsNone(infer_steps("take two steps back"))
        self.assertEqual(infer_guidance("guidance 1.5"), 1.5)
        self.assertEqual(infer_guidance("with cfg scale 7"), 7.0)
        self.assertIsNone(infer_guidance("generate a car"))
        self.assertEqual(infer_seed("seed 42"), 42)
        self.assertEqual(infer_seed("seed=0"), 0)
        self.assertEqual(infer_seed("use 3 steps and 786 as seed"), 786)
        user_text = (
            "create a image of a castle with hge dragons sitting on top of it, make it look realistic "
            "with birds in the sky and lake. use 3 steps and seed as 865"
        )
        self.assertEqual((infer_steps(user_text), infer_seed(user_text)), (3, 865))
        self.assertEqual(infer_seed("seed set to 9"), 9)
        self.assertEqual(infer_steps("steps as 6"), 6)
        self.assertEqual(infer_guidance("guidance as 1.5"), 1.5)
        self.assertEqual(infer_seed("with 786 as the seed"), 786)
        self.assertEqual(infer_seed("seed number 12"), 12)
        self.assertEqual(infer_seed("use 3 steps and seed as 865"), 865)
        self.assertEqual(infer_seed("set the seed to 5"), 5)
        self.assertEqual(infer_seed("seed set to 9"), 9)
        self.assertIsNone(infer_seed("random seed, 3 images"))
        self.assertEqual(infer_seed("4 steps and seed 7"), 7)
        self.assertEqual(infer_steps("use 3 steps and 786 as seed"), 3)
        self.assertIsNone(infer_seed("make 3 images with a random seed"))
        self.assertIsNone(infer_seed("a random seed please"))
        self.assertEqual(infer_num_images("make 3 images of a cat"), 3)
        self.assertEqual(infer_num_images("give me four variations"), 4)
        self.assertIsNone(infer_num_images("generate an image"))

    def test_stated_settings_keep_zero(self):
        stated = server.stated_settings("generate a cat with seed 0, 8 steps, 2 images, guidance 1.5")
        self.assertEqual(stated, {"steps": 8, "guidance": 1.5, "seed": 0, "num_images": 2})

    def test_validation_limits(self):
        ok, cleaned = validate_action("generate_image", {"prompt": "x", "steps": 8, "seed": 0, "num_images": 2})
        self.assertTrue(ok)
        self.assertEqual((cleaned["steps"], cleaned["seed"], cleaned["num_images"]), (8, 0, 2))
        self.assertFalse(validate_action("generate_image", {"prompt": "x", "num_images": 20})[0])
        self.assertFalse(validate_action("generate_image", {"prompt": "x", "steps": 0})[0])
        self.assertNotIn("steps", validate_action("generate_image", {"prompt": "x"})[1])

    def test_describe_shows_stated_settings(self):
        params = {"prompt": "a cat", "num_images": 3, "steps": 8, "guidance": 1.5, "seed": 0}
        self.assertEqual(
            describe_action("generate_image", params),
            'Generate a new image: "a cat", 3 images, 8 steps, guidance 1.5, seed 0',
        )
        self.assertEqual(describe_action("generate_image", {"prompt": "a cat", "num_images": 1}), 'Generate a new image: "a cat"')

    def test_model_defaults(self):
        self.assertEqual(sd_default_settings("sd_1.5_square_lcm"), (4, 7.5))
        self.assertEqual(sd_default_settings("sdxl_turbo_square"), (2, 0.1))
        self.assertEqual(sd_default_settings("sd_3.5_med_turbo_square"), (6, 0.8))
        self.assertEqual(sd_default_settings("sd_1.5_square"), (20, 7.5))
        self.assertEqual(sd_default_settings("flux_1_schnell_int4"), (4, 0.0))
        self.assertEqual(sd_default_settings("qwen_image"), (50, 4.0))
        self.assertEqual(sd_default_settings("not_a_model"), (20, 7.5))
        self.assertEqual(sd_max_guidance("sdxl_turbo_square"), 1.0)
        self.assertEqual(sd_max_guidance("z_image_turbo"), 0.0)
        self.assertIsNone(sd_max_guidance("sdxl_base_1.0_square"))
        self.assertIsNone(sd_max_guidance("sd_1.5_square"))

    def test_negative_prompt_support_follows_catalog(self):
        for model in ("sdxl_turbo_square", "sd_1.5_square_lcm", "sd_3.5_med_turbo_square", "flux_1_schnell_int4"):
            self.assertTrue(sd_ignores_negative_prompt(model, 7.5), model)
        self.assertFalse(sd_ignores_negative_prompt("sdxl_base_1.0_square", 7.5))
        self.assertTrue(sd_ignores_negative_prompt("sdxl_base_1.0_square", 1.0))  # GenAI drops it at guidance <= 1
        self.assertFalse(sd_ignores_negative_prompt("sd_1.5_square", 1.0))
        self.assertFalse(sd_ignores_negative_prompt("not_a_model", 7.5))

    def test_img2img_only_for_legacy_models(self):
        for model in ("sd_1.5_square", "sd_1.5_square_int8", "sd_1.4"):
            self.assertTrue(sd_supports_img2img(model), model)
        for model in ("sdxl_turbo_square", "sd_1.5_square_lcm", "qwen_image", "flux_1_fill_dev", "local-0123abcd"):
            self.assertFalse(sd_supports_img2img(model), model)

    def test_output_size_is_read_from_the_message(self):
        for text, expected in {
            "generate a cat at 1024x768": (1024, 768),
            "a cat, 1024 x 768": (1024, 768),
            "512 by 512 please": (512, 512),
            "size 2048×1024": (2048, 1024),
        }.items():
            self.assertEqual(infer_size(text), expected, text)
            self.assertEqual((infer_width(text), infer_height(text)), expected, text)
        for text in ("upscale 2x", "make 4 images", "1.5x brighter", "a 3 by 3 grid", "generate a cat"):
            self.assertIsNone(infer_size(text), text)
            self.assertIsNone(infer_width(text), text)

    def test_output_size_is_removed_from_the_prompt_and_described(self):
        from chat_actions_schema import ACTIONS, user_prompt

        for text, expected in {
            "generate a cat at 1024x768": "a cat",
            "generate a red car 512 by 512 with qwen image": "a red car",
            "create a castle, size 1024 x 1024": "a castle",
        }.items():
            self.assertEqual(user_prompt(text), expected, text)
        params = {"prompt": "a cat", "num_images": 1, "width": 1024, "height": 768}
        self.assertEqual(describe_action("generate_image", params), 'Generate a new image: "a cat", 1024x768')
        self.assertTrue(validate_action("generate_image", params)[0])
        for bad in ({"width": 10, "height": 768}, {"width": 1024, "height": 9000}):
            self.assertFalse(validate_action("generate_image", {"prompt": "a cat", **bad})[0], bad)
        self.assertNotIn("width", ACTIONS["img2img"]["params"])

    def test_size_rules_follow_the_installed_export(self):
        import tempfile

        def export(weights, model_id, pipeline, downsample=None):
            path = os.path.join(weights, *SD_MODELS[model_id]["subdir"])
            os.makedirs(os.path.join(path, "vae_decoder"))
            with open(os.path.join(path, "model_index.json"), "w") as f:
                json.dump({"_class_name": pipeline}, f)
            if downsample:
                with open(os.path.join(path, "vae_decoder", "config.json"), "w") as f:
                    json.dump({"temperal_downsample": [True] * downsample}, f)

        with tempfile.TemporaryDirectory() as weights:
            self.assertIsNone(sd_size_rules(weights, "qwen_image_2_1"))  # not installed
            export(weights, "qwen_image_2_1", "QwenImagePipeline", downsample=4)
            export(weights, "z_image_turbo", "ZImagePipeline")
            export(weights, "sdxl_turbo_square", "StableDiffusionXLPipeline")
            self.assertEqual(sd_size_rules(weights, "qwen_image_2_1"), (256, 2048, 32))
            self.assertEqual(sd_size_rules(weights, "z_image_turbo"), (256, 2048, 16))
            self.assertIsNone(sd_size_rules(weights, "sdxl_turbo_square"))
            self.assertIsNone(sd_size_rules(weights, "sd_1.5_square"))
            self.assertIsNone(sd_size_rules(weights, "not_a_model"))

    def test_size_is_rounded_to_what_the_model_accepts(self):
        rules = (256, 2048, 32)
        self.assertEqual(fit_sd_size(1024, 768, rules), (1024, 768))
        self.assertEqual(fit_sd_size(1000, 700, rules), (992, 704))
        self.assertEqual(fit_sd_size(5000, 100, rules), (2048, 256))

    def test_users_own_exports(self):
        import tempfile
        from chat_actions_schema import user_prompt

        def export(weights, folder, pipeline, complete=True):
            path = os.path.join(weights, *folder.split("/"))
            os.makedirs(os.path.join(path, "unet"))
            with open(os.path.join(path, "model_index.json"), "w") as f:
                json.dump({"_class_name": pipeline}, f)
            if complete:
                open(os.path.join(path, "unet", "openvino_model.xml"), "w").close()

        self.addCleanup(refresh_local_sd_models, "", True)
        with tempfile.TemporaryDirectory() as weights:
            export(weights, "my-models/dreamshaper-xl", "StableDiffusionXLPipeline")
            export(weights, "my-models/big-flux", "FluxPipeline")
            export(weights, "my-models/fill-it", "StableDiffusionXLInpaintPipeline")  # needs a mask
            export(weights, "my-models/half-downloaded", "StableDiffusionXLPipeline", complete=False)
            refresh_local_sd_models(weights, force=True)

            own = [m for m in installed_sd_models(weights) if m.startswith("local-")]
            self.assertEqual({sd_model_name(m) for m in own}, {"my-models/dreamshaper-xl", "my-models/big-flux"})
            xl = next(m for m in own if sd_model_name(m).endswith("dreamshaper-xl"))
            flux = next(m for m in own if sd_model_name(m).endswith("big-flux"))

            for text in ("generate a cat with dreamshaper xl", "use my dreamshaper-xl", "the dreamshaper_xl model"):
                self.assertEqual(infer_sd_model(text), xl, text)
            for text in ("a cat in dreamshaper xl style", "generate a dreamshaper cat", "use the fill-it model"):
                self.assertNotEqual(infer_sd_model(text), xl, text)
            self.assertIsNone(infer_sd_model("use the fill-it model"))
            self.assertEqual(infer_sd_model("use sdxl turbo"), "sdxl_turbo_square")
            self.assertEqual(user_prompt("generate a cat with dreamshaper xl"), "a cat")

            self.assertTrue(validate_action("generate_image", {"prompt": "a cat", "model": xl})[0])
            self.assertFalse(validate_action("generate_image", {"prompt": "a cat", "model": "local-nope"})[0])
            self.assertIn("my-models/dreamshaper-xl", describe_action("generate_image", {"prompt": "a cat", "model": xl}))
            self.assertEqual(sd_default_settings(xl), (None, None))
            self.assertIsNone(sd_max_guidance(xl))
            self.assertFalse(sd_supports_img2img(xl))
            self.assertEqual(resolve_sd_model(xl, own), (xl, ""))
            model, error = resolve_sd_model("local-gone", own)
            self.assertIsNone(model)
            self.assertIn("my-models/dreamshaper-xl", error)
            self.assertIsNone(sd_size_rules(weights, xl))
            self.assertEqual(sd_size_rules(weights, flux), (256, 2048, 16))
            self.assertIn("my-models/big-flux", installed_models_context(weights))

            export(weights, "other/dreamshaper-xl", "StableDiffusionXLPipeline")  # same folder name
            refresh_local_sd_models(weights, force=True)
            ids = {sd_model_name(m): m for m in installed_sd_models(weights) if m.startswith("local-")}
            self.assertEqual(infer_sd_model("use my-models/dreamshaper-xl"), ids["my-models/dreamshaper-xl"])
            self.assertEqual(infer_sd_model("use other/dreamshaper-xl"), ids["other/dreamshaper-xl"])
        refresh_local_sd_models("", force=True)
        self.assertFalse(validate_action("generate_image", {"prompt": "a cat", "model": xl})[0])

    def test_server_applies_stated_settings_per_request(self):
        class Stub(server.LocalBackend):
            def __init__(self):
                self.sticky = {}

        def gen(stub, prompt, text):
            return stub._apply_user_settings(
                {"type": "action", "action": "generate_image", "params": {"prompt": prompt}}, text
            )["params"]

        stub = Stub()
        llm_guess = {"type": "action", "action": "generate_image", "params": {"prompt": "a cat", "steps": 50, "seed": 7}}
        result = stub._apply_user_settings(dict(llm_guess, params=dict(llm_guess["params"])), "a cat")
        self.assertNotIn("steps", result["params"])  # the LLM's guesses are dropped
        self.assertNotIn("seed", result["params"])

        first = gen(stub, "a cat", "a cat with seed 0, 3 images in power efficiency mode using sdxl turbo")
        self.assertEqual((first["seed"], first["num_images"]), (0, 3))
        self.assertEqual((first["model"], first["power_mode"]), ("sdxl_turbo_square", "best power efficiency"))

        again = gen(stub, "a dog", "a dog")
        for key in ("seed", "num_images", "steps", "guidance"):
            self.assertNotIn(key, again, key)  # these apply to one request only
        self.assertEqual((again["model"], again["power_mode"]), ("sdxl_turbo_square", "best power efficiency"))

        changed = gen(stub, "a fox", "a fox with sd 1.5 in balanced mode")
        self.assertEqual((changed["model"], changed["power_mode"]), ("sd_1.5_square", "balanced"))
        self.assertEqual(gen(stub, "a cow", "a cow")["model"], "sd_1.5_square")

        stub.sticky = {}  # what "New chat" does
        self.assertNotIn("model", gen(stub, "a hen", "a hen"))

    def test_user_prompt_is_kept_as_written(self):
        from chat_actions_schema import user_prompt

        self.assertEqual(user_prompt("generate a red car realistic"), "a red car realistic")
        self.assertEqual(user_prompt("create a realistic green car"), "a realistic green car")
        self.assertEqual(
            user_prompt(
                "use lcm to generate red car with dog sitting in it and use best power effieciency, "
                "seed as 9865 with 8 steps"
            ),
            "red car with dog sitting in it",
        )
        self.assertEqual(
            user_prompt(
                "create a image of a castle with hge dragons sitting on top of it, make it look realistic "
                "with birds in the sky and lake. use 3 steps and seed as 865"
            ),
            "a castle with hge dragons sitting on top of it, make it look realistic with birds in the sky and lake",
        )
        self.assertEqual(user_prompt("make 3 images of a red fox"), "a red fox")
        self.assertEqual(user_prompt("generate a powerful dragon"), "a powerful dragon")
        # Follow-ups and non-commands are left to the LLM, which has the chat history.
        self.assertIsNone(user_prompt("make it red"))
        self.assertIsNone(user_prompt("now make it blue"))
        self.assertIsNone(user_prompt("a red car"))

        class Stub(server.LocalBackend):
            def __init__(self):
                self.sticky = {}

        llm = {"type": "action", "action": "generate_image", "params": {"prompt": "a red car"}}
        result = Stub()._apply_user_settings(json.loads(json.dumps(llm)), "generate a red car realistic")
        self.assertEqual(result["params"]["prompt"], "a red car realistic")
        followup = Stub()._apply_user_settings(json.loads(json.dumps(llm)), "make it red")
        self.assertEqual(followup["params"]["prompt"], "a red car")

    def test_super_resolution_scale_handling(self):
        class Stub(server.LocalBackend):
            def __init__(self):
                self.sticky = {}

        def run(text, **params):
            result = {"type": "action", "action": "super_resolution", "params": dict(params)}
            return Stub()._apply_user_settings(result, text)

        # The LLM's unrequested scale is dropped, so validation fills the default.
        self.assertNotIn("scale", run("upsacle this image", scale=4)["params"])
        self.assertEqual(run("upscale this 3x", scale=2)["params"]["scale"], 3)
        # Out of range is clamped to 4 with a note.
        clamped = run("upscale this 8x", scale=4)
        self.assertEqual(clamped["params"]["scale"], 4)
        self.assertTrue(any("8x" in note for note in clamped["notes"]))
        self.assertNotIn("notes", run("upscale this 2x"))

    def test_explicit_upscale_recovers_from_invalid_model_output(self):
        reply = server.parse_model_text('Here are external instructions: {"action":"upscale_with_esrgan","params":{}}')
        self.assertEqual(reply["type"], "reply")

        backend = server.LocalBackend.__new__(server.LocalBackend)
        backend.sticky = {}
        result = backend._apply_user_settings(reply, "use esrgan to upscale 2x")
        self.assertEqual(result, {
            "type": "action", "action": "super_resolution", "params": {"scale": 2, "sr_model": "esrgan"},
        })
        self.assertEqual(server.resolve_conflict(reply, "can I use esrgan to upscale 2x?", None, lambda text: None)["text"], server.HELP_TEXT)

    def test_super_resolution_model_choice(self):
        from chat_actions_schema import describe_action, infer_sr_model

        self.assertEqual(infer_sr_model("upscale 2x with esrgan"), "esrgan")
        self.assertEqual(infer_sr_model("use Real-ESRGAN"), "esrgan")
        self.assertEqual(infer_sr_model("switch back to sr_1033"), "sr_1033")
        self.assertIsNone(infer_sr_model("upscale this, seed 1033"))

        class Stub(server.LocalBackend):
            def __init__(self):
                self.sticky = {}

        stub = Stub()

        def run(text, **params):
            result = {"type": "action", "action": "super_resolution", "params": dict(params)}
            return stub._apply_user_settings(result, text)["params"]

        # The LLM can't pick a model the user didn't name; a named one carries over.
        self.assertNotIn("sr_model", run("upscale this", sr_model="esrgan"))
        self.assertEqual(run("upscale 2x with esrgan")["sr_model"], "esrgan")
        self.assertEqual(run("upscale this 3x")["sr_model"], "esrgan")

        ok, params = validate_action("super_resolution", {})
        self.assertEqual(params["sr_model"], "sr_1033")
        self.assertFalse(validate_action("super_resolution", {"sr_model": "sr_1032"})[0])
        self.assertEqual(describe_action("super_resolution", {"scale": 2, "sr_model": "esrgan"}), "Super resolution x2 with esrgan")

    def test_misspelled_power_mode(self):
        from chat_actions_schema import infer_power_mode, mentions_power_topic

        text = "use lcm to generate red car with dog sitting in it and use best power effieciency, seed as 9865"
        self.assertEqual(infer_power_mode(text), "best power efficiency")
        self.assertTrue(mentions_power_topic("run it on the best perfomance setting"))
        self.assertFalse(mentions_power_topic("a red car with a dog sitting in it"))

        class Stub(server.LocalBackend):
            def __init__(self):
                self.sticky = {}

        llm = {"type": "action", "action": "generate_image", "params": {"prompt": "a car", "power_mode": "balanced"}}
        kept = Stub()._apply_user_settings(json.loads(json.dumps(llm)), "a car, use the ballanced thing")
        self.assertEqual(kept["params"]["power_mode"], "balanced")
        dropped = Stub()._apply_user_settings(json.loads(json.dumps(llm)), "a car")
        self.assertNotIn("power_mode", dropped["params"])

    def test_llm_numbers_used_only_when_written_by_user(self):
        class Stub(server.LocalBackend):
            def __init__(self):
                self.sticky = {}

        def run(text, **llm_params):
            params = dict(prompt="a cat", **llm_params)
            result = Stub()._apply_user_settings({"type": "action", "action": "generate_image", "params": params}, text)
            return result["params"]

        # A phrasing no regex covers: the LLM's value is kept because the user wrote it.
        kept = run("a cat, run it for 7 iterations of denoising, rng 99", steps=7, seed=99)
        self.assertEqual((kept.get("steps"), kept.get("seed")), (7, 99))
        # Invented, out-of-range, or fractional values are dropped.
        dropped = run("a cat with 12 whiskers", steps=50, seed=5000000000, guidance=3.5, num_images=1)
        for key in ("steps", "seed", "guidance", "num_images"):
            self.assertNotIn(key, dropped, key)
        # "3" is not a standalone number inside "33".
        self.assertNotIn("steps", run("a cat number 33", steps=3))
        self.assertEqual(run("a cat, cfg of 4.5 maybe", guidance=4.5).get("guidance"), 4.5)


class SegmentationModelTests(unittest.TestCase):
    def test_long_user_prompt_fails_validation_not_silently(self):
        text = "generate " + "a very detailed cat on a sofa, " * 40
        backend = server.attach_notes({"type": "action", "action": "generate_image", "params": {"prompt": "cat"}}, text)
        self.assertGreater(len(backend["params"]["prompt"]), MAX_PROMPT_CHARS)
        self.assertTrue(validate_action("generate_image", backend["params"])[0])
        huge = server.attach_notes(
            {"type": "action", "action": "generate_image", "params": {"prompt": "cat"}}, "generate " + "a cat, " * 2000
        )
        valid, error = validate_action("generate_image", huge["params"])
        self.assertFalse(valid)
        self.assertIn("'prompt' is longer than", error)

    def test_selection_and_confirmation(self):
        from chat_actions_schema import SEG_MODELS, describe_action

        backend = server.LocalBackend.__new__(server.LocalBackend)
        backend.sticky = {}
        cases = (
            ("segment this image", None),
            ("segment this with slimsam", "slimsam-77"),
            ("segment this image", "slimsam-77"),
            ("segment using SAM 2.1 Hiera Small", "sam2.1-hiera-small"),
            ("segment with sam2.1-hiera-base-plus", "sam2.1-hiera-base-plus"),
            ("segment this with sam vit huge", "sam-vit-huge"),
            ("segment with SAM ViT-Base", "sam-vit-base"),
        )
        for text, expected in cases:
            with self.subTest(text=text, expected=expected):
                proposal = {"type": "action", "action": "segment", "params": {}}
                result = backend._apply_user_settings(proposal, text)
                valid, params = validate_action("segment", result["params"])
                self.assertTrue(valid)
                self.assertEqual(params.get("seg_model"), expected)
                if expected:
                    self.assertIn(SEG_MODELS[expected]["name"], describe_action("segment", params))
        self.assertFalse(validate_action("segment", {"seg_model": "deeplabv3"})[0])
        self.assertFalse(validate_action("segment", {"output": "mask"})[0])

    def test_cutout_output(self):
        from chat_actions_schema import describe_action

        backend = server.LocalBackend.__new__(server.LocalBackend)
        backend.sticky = {}
        for text, output in (
            ("segment the dog as a cutout", "layer"),
            ("segment this and put it on a new layer", "layer"),
            ("segment this image", None),
        ):
            with self.subTest(text=text):
                result = backend._apply_user_settings({"type": "action", "action": "segment", "params": {}}, text)
                self.assertEqual(result["params"].get("output"), output)
                valid, params = validate_action("segment", result["params"])
                self.assertTrue(valid)
                self.assertEqual("cutout layer" in describe_action("segment", params), output == "layer")

    def test_installed_models_require_all_weight_files(self):
        from pathlib import Path
        from chat_actions_schema import default_seg_model, installed_seg_models

        with tempfile.TemporaryDirectory() as weights:
            self.assertIn("Image Segmentation: none", installed_models_context(weights))
            directory = Path(weights) / "sam-ov" / "sam2.1-hiera-small"
            directory.mkdir(parents=True)
            for name in ("encoder.xml", "encoder.bin", "decoder.xml"):
                (directory / name).touch()
            self.assertEqual(installed_seg_models(weights), [])
            (directory / "decoder.bin").touch()
            self.assertEqual(installed_seg_models(weights), ["sam2.1-hiera-small"])
            self.assertEqual(default_seg_model(["sam2.1-hiera-small"]), "sam2.1-hiera-small")
            self.assertIn("Image Segmentation: sam2.1-hiera-small. Default: sam2.1-hiera-small", installed_models_context(weights))
            fast = Path(weights) / "sam-ov" / "slimsam-77"
            fast.mkdir()
            for name in ("encoder.xml", "encoder.bin", "decoder.xml", "decoder.bin"):
                (fast / name).touch()
            self.assertEqual(default_seg_model(installed_seg_models(weights)), "slimsam-77")
        self.assertIsNone(default_seg_model([]))

    def test_model_questions_list_every_model(self):
        from chat_actions_schema import (
            SEG_MODELS, format_segmentation_models, is_models_question, is_segmentation_models_question,
        )
        from pathlib import Path

        for text in (
            "what models are available to download for image segmentation?",
            "Which segmentation models do I have?",
            "list the SAM models",
            "what models are there for segmenting images",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_segmentation_models_question(text), text)
        for text in (
            "segment this image",
            "segment this with the sam vit huge model",
            "what is segmentation?",
            "which sd models do i have",
            "what models are there for upscale",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_segmentation_models_question(text), text)
        self.assertFalse(is_models_question("what models are available to download for image segmentation?"))

        with tempfile.TemporaryDirectory() as weights:
            reply = format_segmentation_models(weights)
            for details in SEG_MODELS.values():
                self.assertIn(details["name"], reply)
            self.assertEqual(reply.count("not installed"), len(SEG_MODELS))
            self.assertIn("SlimSAM-77 (fast): 37 MB download, not installed", reply)
            self.assertIn("SAM ViT-Huge: 2.4 GB download", reply)
            directory = Path(weights) / "sam-ov" / "slimsam-77"
            directory.mkdir(parents=True)
            for name in ("encoder.xml", "encoder.bin", "decoder.xml", "decoder.bin"):
                (directory / name).touch()
            reply = format_segmentation_models(weights)
            self.assertIn("SlimSAM-77 (fast): 37 MB download, installed, default", reply)
            self.assertEqual(reply.count("not installed"), len(SEG_MODELS) - 1)
            context = installed_models_context(weights)
            self.assertIn("Available to download there: sam-vit-base", context)
            self.assertNotIn("download there: slimsam-77", context)

    def test_catalog_changes_are_picked_up(self):
        from unittest import mock
        import chat_actions_schema as schema
        from pathlib import Path

        new = {"sam-3-hiera-tiny": {"name": "SAM 3 Hiera-Tiny (new)", "repo": "x/y", "arch": "sam2", "download_mb": 100}}
        with mock.patch.dict(schema.SEG_MODELS, new), tempfile.TemporaryDirectory() as weights:
            self.assertEqual(schema.infer_seg_model("segment this with SAM 3 Hiera Tiny"), "sam-3-hiera-tiny")
            self.assertEqual(schema.infer_seg_model("segment with sam-3-hiera-tiny"), "sam-3-hiera-tiny")
            self.assertEqual(schema.infer_seg_model("segment with sam 2.1 hiera tiny"), "sam2.1-hiera-tiny")
            self.assertIn("SAM 3 Hiera-Tiny (new): 100 MB download, not installed", schema.format_segmentation_models(weights))
            directory = Path(weights) / "sam-ov" / "sam-3-hiera-tiny"
            directory.mkdir(parents=True)
            for name in ("encoder.xml", "encoder.bin", "decoder.xml", "decoder.bin"):
                (directory / name).touch()
            self.assertEqual(schema.installed_seg_models(weights), ["sam-3-hiera-tiny"])
        self.assertNotIn("sam-3-hiera-tiny", schema.SEG_MODELS)

    def test_prompts_from_selection_and_paths(self):
        from chat_actions_schema import sam_prompts

        # One stroke with two anchors, each a (handle, anchor, handle) triple of x, y pairs.
        stroke = [0, 0, 10, 20, 0, 0, 0, 0, 30, 40, 0, 0]
        self.assertEqual(sam_prompts(None, (100, 80), []), ([], [], None))
        self.assertEqual(sam_prompts((0, 0, 100, 80), (100, 80), [])[2], None)
        self.assertEqual(sam_prompts((10, 20, 60, 50), (100, 80), [])[2], [10, 20, 59, 49])
        points, labels, box = sam_prompts(None, (100, 80), [("keep", [stroke]), ("-exclude", [stroke])])
        self.assertEqual(points, [[10, 20], [30, 40], [10, 20], [30, 40]])
        self.assertEqual(labels, [1, 1, 0, 0])
        self.assertIsNone(box)


class ModelSelectionTests(unittest.TestCase):
    def test_aliases(self):
        cases = {
            "generate a blue car using sdxl turbo": "sdxl_turbo_square",
            "use SDXL-Turbo please": "sdxl_turbo_square",
            "use sdxl": "sdxl_base_1.0_square",
            "with lcm": "sd_1.5_square_lcm",
            "use sd 1.5": "sd_1.5_square",
            "stable diffusion 1.5 int8": "sd_1.5_square_int8",
            "try sd 3.5": "sd_3.5_med_turbo_square",
            "try sd3": "sd_3.0_med_diffuser_square",
            "use flux": "flux_1_schnell_int4",
            "generate a cat with FLUX.1 schnell": "flux_1_schnell_int4",
            "use flux 2 klein": "flux_2_klein_4b",
            "use qwen image": "qwen_image",
            "use Qwen-Image-2.1": "qwen_image_2_1",
            "try z-image turbo": "z_image_turbo",
        }
        for text, expected in cases.items():
            self.assertEqual(infer_sd_model(text), expected, text)

    def test_new_model_names_are_removed_from_the_prompt(self):
        from chat_actions_schema import user_prompt

        cases = {
            "generate a cat with FLUX.1 schnell": "a cat",
            "use qwen image 2.1 to draw a red fox": "a red fox",
            "draw a dog using z-image turbo": "a dog",
            "generate a flux capacitor poster": "a flux capacitor poster",
        }
        for text, expected in cases.items():
            self.assertEqual(user_prompt(text), expected, text)

    def test_no_model_mentioned(self):
        for text in ("generate a blue car", "a landscape with 3 cats", "make it 1.5 times brighter", "ask qwen a question",
                     "make a flux capacitor poster"):
            self.assertIsNone(infer_sd_model(text), text)

    def test_table_matches_image_model_catalogs(self):
        import ast

        with open(os.path.join(TOOLS_DIR, "model_manager.py"), "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        catalogue = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "g_supported_model_map"
        )
        with open(os.path.join(TOOLS_DIR, "genai_models.json"), encoding="utf-8") as f:
            genai_catalogue = json.load(f)
        for model_id, spec in SD_MODELS.items():
            if model_id in genai_catalogue:
                self.assertNotEqual(genai_catalogue[model_id].get("kind"), "inpainting", model_id)
                self.assertEqual(spec["name"], genai_catalogue[model_id]["name"], model_id)
            else:
                self.assertIn(model_id, catalogue)
                self.assertEqual(spec["subdir"], catalogue[model_id]["install_subdir"], model_id)
                self.assertEqual(spec["name"], catalogue[model_id]["name"], model_id)
        for model_id in ("flux_1_schnell_int4", "flux_2_klein_4b", "qwen_image", "qwen_image_2_1", "z_image_turbo"):
            self.assertIn(model_id, SD_MODELS)  # a renamed catalog id would otherwise drop the model silently
        from chat_actions_schema import _CONTROLNET_MODELS

        for model_id, (name, subdir) in _CONTROLNET_MODELS.items():
            self.assertEqual((name, subdir), (catalogue[model_id]["name"], catalogue[model_id]["install_subdir"]), model_id)
        self.assertEqual(
            sorted(k for k in catalogue if k.startswith("controlnet")), sorted(_CONTROLNET_MODELS)
        )  # a ControlNet model added to the Model Manager must be listed here too

    def test_requests_naming_controlnet_get_a_note(self):
        for text in ("use controlnet canny to draw a cat", "draw a cat with openpose control net"):
            self.assertEqual(len(unsupported_setting_notes(text)), 1, text)
            result = server.attach_notes({"type": "action", "action": "generate_image", "params": {"prompt": text}}, text)
            self.assertIn("can't use ControlNet", result["notes"][0], text)
        for text in ("draw a cat", "what is inpainting?", "inpaint the sky"):  # inpainting works from chat now
            self.assertEqual(server.attach_notes({"type": "reply", "text": "x"}, text), {"type": "reply", "text": "x"})
        self.assertEqual(unsupported_setting_notes("draw a cat"), [])

    def test_models_answer_mentions_inpainting_and_controlnet_models_chat_cannot_use(self):
        import tempfile

        from chat_actions_schema import _CONTROLNET_MODELS, PLUGIN_ONLY_NOTE, plugin_only_sd_models

        with tempfile.TemporaryDirectory() as weights:
            found = dict(plugin_only_sd_models(weights))
            for name, _subdir in _CONTROLNET_MODELS.values():
                self.assertFalse(found[name], name)
            self.assertFalse(any("Inpainting" in name for name in found))  # chat inpaints with those now
            self.assertTrue(any("Controlnet Canny" in name for name in found))
            subdir = _CONTROLNET_MODELS["controlnet_canny"][1]
            os.makedirs(os.path.join(weights, *subdir))
            open(os.path.join(weights, *subdir, "install_info.json"), "w").close()
            found = dict(plugin_only_sd_models(weights))
            self.assertTrue(found[_CONTROLNET_MODELS["controlnet_canny"][0]])
            answer = format_installed_models([], plugin_only=sorted(found.items()))
            self.assertIn(PLUGIN_ONLY_NOTE, answer)
            self.assertIn("Controlnet Canny] [FP16] (installed)", answer)
            self.assertIn("(not installed)", answer)
            self.assertNotIn(PLUGIN_ONLY_NOTE, format_installed_models([], uninstalled_only=True, plugin_only=sorted(found.items())))
            self.assertIn("Controlnet", installed_models_context(weights))

    def test_installed_and_resolve(self):
        import tempfile

        with tempfile.TemporaryDirectory() as weights:
            for model_id in ("sd_1.5_square_lcm", "sdxl_turbo_square"):
                path = os.path.join(weights, *SD_MODELS[model_id]["subdir"])
                os.makedirs(os.path.join(path, "unet"))
                open(os.path.join(path, "model_index.json"), "w").close()
                open(os.path.join(path, "unet", "openvino_model.xml"), "w").close()
            incomplete = os.path.join(weights, *SD_MODELS["sdxl_base_1.0_square"]["subdir"])
            os.makedirs(incomplete)
            open(os.path.join(incomplete, "model_index.json"), "w").close()  # no exported components
            legacy = os.path.join(weights, *SD_MODELS["sd_1.5_square"]["subdir"])
            os.makedirs(legacy)  # dir without install_info.json

            self.assertEqual(set(installed_sd_models(weights)), {"sd_1.5_square_lcm", "sdxl_turbo_square"})
            open(os.path.join(legacy, "install_info.json"), "w").close()
            self.assertIn("sd_1.5_square", installed_sd_models(weights))
            installed = [m for m in installed_sd_models(weights) if m != "sd_1.5_square"]
            self.assertEqual(resolve_sd_model("sdxl_turbo_square", installed), ("sdxl_turbo_square", ""))
            model, note = resolve_sd_model("sdxl_base_1.0_square", installed)
            self.assertEqual(model, "sdxl_turbo_square")
            self.assertIn("isn't installed", note)
            model, error = resolve_sd_model("sd_3.5_med_turbo_square", installed)
            self.assertIsNone(model)
            self.assertIn("Stable Diffusion XL Turbo", error)

    def test_power_modes_follow_catalog_and_devices(self):
        with tempfile.TemporaryDirectory() as weights:
            devices = ["CPU", "GPU", "NPU"]
            self.assertTrue(sd_power_modes_supported("sdxl_turbo_square", weights, devices, "4000"))
            self.assertTrue(sd_power_modes_supported("sd_1.5_square_lcm", weights, devices + ["GNA"], 4000))
            self.assertFalse(sd_power_modes_supported("sdxl_turbo_square", weights, devices, "3720"))
            self.assertFalse(sd_power_modes_supported("sdxl_turbo_square", weights, ["CPU", "GPU"], "4000"))
            self.assertFalse(sd_power_modes_supported("sdxl_turbo_square", weights, ["CPU", "NPU"], "4000"))
            self.assertTrue(sd_power_modes_supported("sd_1.5_square_int8", weights, devices, "3720"))
            self.assertFalse(sd_power_modes_supported("sd_1.5_square", weights, ["CPU", "GPU"], "4000"))

    def test_validate_model_param(self):
        ok, params = validate_action("generate_image", {"prompt": "car", "model": "sdxl_turbo_square"})
        self.assertTrue(ok)
        self.assertEqual(params["model"], "sdxl_turbo_square")
        self.assertFalse(validate_action("generate_image", {"prompt": "car", "model": "../../evil"})[0])


class PowerModeTests(unittest.TestCase):
    def test_efficiency_phrases(self):
        for text in (
            "generate a blue car and use power efficiency mode",
            "generate a blue car image at power efficient setting",
            "use low power please",
            "best power efficiency",
            "run on battery saver",
        ):
            self.assertEqual(infer_power_mode(text), "best power efficiency", text)

    def test_other_modes(self):
        self.assertEqual(infer_power_mode("use balanced mode"), "balanced")
        self.assertEqual(infer_power_mode("give me the best performance"), "best performance")

    def test_no_mode_mentioned(self):
        self.assertIsNone(infer_power_mode("generate a blue car"))
        self.assertIsNone(infer_power_mode(""))

    def test_prompt_lists_allowed_values(self):
        prompt = build_system_prompt()
        self.assertIn("best power efficiency", prompt)
        self.assertIn("Allowed values", prompt)


class ValidateActionTests(unittest.TestCase):
    def test_generate_image_minimal(self):
        ok, params = validate_action("generate_image", {"prompt": "  a blue car "})
        self.assertTrue(ok)
        self.assertEqual(params["prompt"], "a blue car")
        self.assertEqual(params["negative_prompt"], "")
        self.assertNotIn("power_mode", params)

    def test_power_mode_normalized(self):
        ok, params = validate_action("generate_image", {"prompt": "x", "power_mode": "Best Power Efficiency"})
        self.assertTrue(ok)
        self.assertEqual(params["power_mode"], "best power efficiency")

    def test_rejects_unknown_power_mode(self):
        ok, _ = validate_action("generate_image", {"prompt": "x", "power_mode": "turbo"})
        self.assertFalse(ok)

    def test_rejects_missing_prompt(self):
        self.assertFalse(validate_action("generate_image", {})[0])

    def test_rejects_long_prompt(self):
        self.assertTrue(validate_action("generate_image", {"prompt": "a" * (MAX_PROMPT_CHARS + 1)})[0])
        self.assertFalse(validate_action("generate_image", {"prompt": "a" * (MAX_USER_PROMPT_CHARS + 1)})[0])

    def test_rejects_unknown_action(self):
        self.assertFalse(validate_action("rm_rf", {})[0])

    def test_rejects_non_dict_params(self):
        self.assertFalse(validate_action("segment", ["x"])[0])

    def test_strength_range(self):
        self.assertTrue(validate_action("img2img", {"prompt": "x", "strength": 0.5})[0])
        self.assertFalse(validate_action("img2img", {"prompt": "x", "strength": 1.5})[0])
        self.assertFalse(validate_action("img2img", {"prompt": "x", "strength": True})[0])

    def test_scale(self):
        ok, params = validate_action("super_resolution", {})
        self.assertTrue(ok)
        self.assertEqual(params["scale"], 2)
        self.assertTrue(validate_action("super_resolution", {"scale": 4.0})[0])
        self.assertFalse(validate_action("super_resolution", {"scale": 8})[0])
        self.assertFalse(validate_action("super_resolution", {"scale": 2.5})[0])
        self.assertFalse(validate_action("super_resolution", {"scale": "2"})[0])

    def test_describe_uses_validated_params(self):
        _, params = validate_action("generate_image", {"prompt": "a cat", "power_mode": "balanced"})
        self.assertEqual(describe_action("generate_image", params), 'Generate a new image: "a cat" [balanced]')


class SchemaTests(unittest.TestCase):
    def test_local_json_schema(self):
        schema = json.loads(build_local_json_schema())
        self.assertEqual(len(schema["anyOf"]), 7)
        reply = schema["anyOf"][-1]
        self.assertEqual(reply["required"], ["reply"])

    def test_claude_tools(self):
        tools = {t["name"]: t for t in build_claude_tools()}
        self.assertEqual(set(tools), {"generate_image", "img2img", "inpaint", "super_resolution", "segment", "install_model"})
        self.assertEqual(tools["generate_image"]["input_schema"]["required"], ["prompt"])
        self.assertEqual(tools["install_model"]["input_schema"]["required"], ["model"])
        self.assertEqual(tools["img2img"]["input_schema"]["properties"]["strength"]["maximum"], 1.0)


class InstallModelTests(unittest.TestCase):
    INSTALLABLE = [
        {"id": "sd_1.5_square_lcm", "name": "Stable Diffusion 1.5 LCM [Square] [FP16]", "install_status": "not_installed"},
        {"id": "sd_1.5_inpainting", "name": "Stable Diffusion 1.5 [Inpainting] [FP16]", "install_status": "not_installed"},
        {"id": "sdxl_base_1.0_square", "name": "Stable Diffusion XL Base 1.0 [Square] [FP16]", "install_status": "installed"},
        {"id": "sdxl_turbo_square", "name": "Stable Diffusion XL Turbo [Square] [FP16]", "install_status": "not_installed"},
        {"id": "flux_1_schnell_int4", "name": "FLUX.1 Schnell [INT4]", "install_status": "not_installed"},
        {"id": "flux_1_fill_dev", "name": "FLUX.1 Fill [Inpainting] [INT4]", "install_status": "not_installed"},
        {"id": "qwen_image", "name": "Qwen-Image [INT4]", "install_status": "not_installed"},
        {"id": "qwen_image_2_1", "name": "Qwen-Image-2.1 [INT4]", "install_status": "not_installed"},
    ]

    def test_target_is_the_users_own_words(self):
        cases = {
            "install sdxl turbo": "sdxl turbo",
            "Please download the SDXL Turbo model": "SDXL Turbo",
            "can you install a new model called flux schnell?": "flux schnell",
            "download model qwen image for me": "qwen image",
            "I'd like to install SlimSAM.": "SlimSAM",
        }
        for text, expected in cases.items():
            self.assertEqual(install_target(text), expected, text)

    def test_only_an_order_that_starts_with_the_verb_counts(self):
        for text in (
            "draw a download button",
            "generate an image of a person who will install a model",
            "how do I install models?",
            "what models can I download?",
            "upscale this",
        ):
            self.assertIsNone(install_target(text), text)

    def test_conflict_reroutes_a_wrong_action_to_install(self):
        wrong = {"type": "action", "action": "generate_image", "params": {"prompt": "sdxl turbo"}}
        fixed = server.resolve_conflict(dict(wrong), "install sdxl turbo")
        self.assertEqual((fixed["action"], fixed["params"]), ("install_model", {"model": "sdxl turbo"}))
        self.assertEqual(server.resolve_conflict(dict(wrong), "draw a download button"), wrong)

    def test_install_without_an_order_is_refused(self):
        proposed = {"type": "action", "action": "install_model", "params": {"model": "flux"}}
        self.assertEqual(server.resolve_conflict(dict(proposed), "i like flux")["type"], "reply")
        self.assertEqual(server.resolve_conflict(dict(proposed), "install")["type"], "reply")
        self.assertEqual(server.resolve_conflict(dict(proposed), "install flux schnell")["type"], "action")

    def test_add_and_get_count_as_install_orders_only_when_the_model_proposed_installing(self):
        proposed = {"type": "action", "action": "install_model", "params": {"model": "sdxl_turbo_square"}}
        for text in ("add the sdxl turbo model", "get sdxl turbo", "could you grab sdxl turbo"):
            fixed = server.attach_notes(server.resolve_conflict(dict(proposed), text), text)
            self.assertEqual((fixed["action"], fixed["params"]["model"]), ("install_model", "sdxl turbo"), text)
        wrong = {"type": "action", "action": "generate_image", "params": {"prompt": "a castle"}}
        self.assertEqual(server.resolve_conflict(dict(wrong), "get a castle")["action"], "generate_image")

    def test_image_request_that_mentions_installing_is_not_an_install(self):
        proposed = {"type": "action", "action": "install_model", "params": {"model": "sam2.1-hiera-large"}}
        for text, prompt in (
            ("generate a logo with an install button", "a logo with an install button"),
            ("generate an install wizard screenshot", "an install wizard screenshot"),
        ):
            fixed = server.attach_notes(server.resolve_conflict(dict(proposed), text), text)
            self.assertEqual((fixed["action"], fixed["params"]["prompt"]), ("generate_image", prompt), text)

    def test_a_question_the_model_answers_with_an_action_is_answered_separately(self):
        proposed = {"type": "action", "action": "generate_image", "params": {"prompt": "sdxl turbo"}}
        answer = {"type": "reply", "text": "A fast one-step image model."}
        self.assertEqual(server.resolve_conflict(dict(proposed), "what is sdxl turbo?", None, lambda text: answer), answer)
        self.assertEqual(server.resolve_conflict(dict(proposed), "what is sdxl turbo?", None, lambda text: None)["text"], server.HELP_TEXT)
        self.assertEqual(server.resolve_conflict(dict(proposed), "what is sdxl turbo?")["text"], server.HELP_TEXT)

    def test_leaked_protocol_output_is_never_shown_to_the_user(self):
        leaked = {"type": "reply", "text": 'Yes, I can.\n```json\n{"action": "install_model", "model": "x"}\n```'}
        answer = {"type": "reply", "text": "Yes: say 'install sdxl turbo'."}
        self.assertEqual(server.resolve_conflict(dict(leaked), "can you install models?", None, lambda text: answer), answer)
        self.assertEqual(server.resolve_conflict(dict(leaked), "can you install models?")["text"], server.HELP_TEXT)
        for text in ("```json {}```", '{"reply": "broken', 'the "action": was'):
            self.assertTrue(server.leaks_protocol(text), text)
        for text in ("Sure, say install sdxl turbo.", "SDXL Turbo is a fast model."):
            self.assertFalse(server.leaks_protocol(text), text)

    def test_the_question_prompt_tells_the_model_what_the_chat_can_do(self):
        self.assertIn("never say it cannot", server.QUESTION_SYSTEM_PROMPT)
        self.assertIn("install", server.QUESTION_SYSTEM_PROMPT)

    def test_an_empty_model_reply_is_never_shown_as_a_blank_message(self):
        empty = {"type": "reply", "text": ""}
        text = "generate an install wizard screenshot"
        fixed = server.attach_notes(server.resolve_conflict(dict(empty), text), text)
        self.assertEqual((fixed["action"], fixed["params"]["prompt"]), ("generate_image", "an install wizard screenshot"))
        self.assertEqual(server.resolve_conflict(dict(empty), "upscale this 2x")["params"]["scale"], 2)
        self.assertEqual(server.resolve_conflict(dict(empty), "segment this image")["action"], "segment")
        self.assertEqual(server.resolve_conflict(dict(empty), "install")["text"], server.INSTALL_HINT_TEXT)
        self.assertEqual(server.resolve_conflict(dict({"type": "reply", "text": "  "}), "hmm")["text"], server.CLARIFY_TEXT)
        answer = {"type": "reply", "text": "A fast model."}
        self.assertEqual(server.resolve_conflict(dict(empty), "what is sdxl turbo?", None, lambda t: answer), answer)

    def test_install_without_naming_a_model_is_refused(self):
        proposed = {"type": "action", "action": "install_model", "params": {"model": "sd_1.5_square"}}
        for text in ("can you install models?", "install a model", "install it"):
            self.assertEqual(server.resolve_conflict(dict(proposed), text)["type"], "reply", text)

    def test_mentioning_a_model_while_installing_or_asking_does_not_change_the_image_model(self):
        backend = server.LocalBackend.__new__(server.LocalBackend)
        backend.sticky = {"model": "sd_1.5_square_lcm"}
        install = {"type": "action", "action": "install_model", "params": {"model": "stabilityai/sdxl-turbo"}}
        backend._apply_user_settings(install, "install stabilityai/sdxl-turbo")
        backend._apply_user_settings({"type": "reply", "text": "A fast model."}, "what is sdxl turbo?")
        self.assertEqual(backend.sticky, {"model": "sd_1.5_square_lcm"})
        draw = {"type": "action", "action": "generate_image", "params": {"prompt": "a download button"}}
        self.assertEqual(backend._apply_user_settings(draw, "draw a download button")["params"]["model"], "sd_1.5_square_lcm")

    def test_naming_a_model_in_an_image_request_is_still_remembered(self):
        backend = server.LocalBackend.__new__(server.LocalBackend)
        backend.sticky = {}
        first = {"type": "action", "action": "generate_image", "params": {"prompt": "a car"}}
        backend._apply_user_settings(first, "generate a car with sdxl turbo")
        self.assertEqual(backend.sticky, {"model": "sdxl_turbo_square"})
        again = {"type": "action", "action": "generate_image", "params": {"prompt": "a dog"}}
        self.assertEqual(backend._apply_user_settings(again, "now a dog")["params"]["model"], "sdxl_turbo_square")

    def test_notes_keep_the_users_words(self):
        result = {"type": "action", "action": "install_model", "params": {"model": "Stable Diffusion"}}
        self.assertEqual(server.attach_notes(result, "install sdxl turbo")["params"]["model"], "sdxl turbo")

    def test_validation_and_description(self):
        ok, params = validate_action("install_model", {"model": " sdxl turbo "})
        self.assertEqual((ok, params), (True, {"model": "sdxl turbo"}))
        self.assertFalse(validate_action("install_model", {})[0])
        self.assertEqual(describe_action("install_model", params), 'Download and install the model "sdxl turbo"')

    def test_matching_by_id_name_and_tokens(self):
        def pick(query):
            kind, found = resolve_install_target(query, self.INSTALLABLE)
            return kind, found["id"] if kind == "match" else sorted(item["id"] for item in found or [])

        self.assertEqual(pick("sdxl turbo"), ("match", "sdxl_turbo_square"))
        self.assertEqual(pick("SDXL Turbo"), ("match", "sdxl_turbo_square"))
        self.assertEqual(pick("flux schnell"), ("match", "flux_1_schnell_int4"))
        self.assertEqual(pick("qwen_image"), ("match", "qwen_image"))  # an exact id beats the longer 2.1 name
        self.assertEqual(pick("stable diffusion xl base"), ("match", "sdxl_base_1.0_square"))

    def test_different_spellings_of_the_same_model(self):
        def pick(query):
            kind, found = resolve_install_target(query, self.INSTALLABLE)
            return kind, found["id"] if kind == "match" else sorted(item["id"] for item in found or [])

        for query in ("sd xl base", "SD XL Base", "sd-xl base 1.0", "sdxl base", "stable diffusion xl base"):
            self.assertEqual(pick(query), ("match", "sdxl_base_1.0_square"), query)
        for query in ("sd xl turbo", "stable diffusion xl turbo", "sdxl turbo"):
            self.assertEqual(pick(query), ("match", "sdxl_turbo_square"), query)
        self.assertEqual(pick("xl base"), ("match", "sdxl_base_1.0_square"))
        kind, found = resolve_install_target("stable diffusion", self.INSTALLABLE)
        self.assertIn("sdxl_turbo_square", [item["id"] for item in found])
        self.assertIn("sd_1.5_square_lcm", [item["id"] for item in found])
        # A bare version names its decimal versions, so 'sd 1.5' and 'sd1.5' stay ambiguous rather than failing.
        self.assertEqual(pick("sd1.5"), ("ambiguous", ["sd_1.5_inpainting", "sd_1.5_square_lcm"]))
        kind, found = resolve_install_target("sd3", [{"id": "sd_3.0_med", "name": "Stable Diffusion 3.0 Medium"},
                                                     {"id": "sd_3.5_med", "name": "Stable Diffusion 3.5 Medium"}])
        self.assertEqual((kind, len(found)), ("ambiguous", 2))
        self.assertEqual(resolve_install_target("sd 3.5", [{"id": "sd_3.0_med", "name": "x 3.0"},
                                                           {"id": "sd_3.5_med", "name": "x 3.5"}])[1]["id"], "sd_3.5_med")

    def test_several_matches_are_ambiguous_and_unknowns_are_unknown(self):
        kind, found = resolve_install_target("flux", self.INSTALLABLE)
        self.assertEqual((kind, len(found)), ("ambiguous", 2))
        self.assertEqual(resolve_install_target("sd 1.5", self.INSTALLABLE)[0], "ambiguous")
        self.assertEqual(resolve_install_target("stable diffusion 1.5", self.INSTALLABLE)[0], "ambiguous")
        self.assertEqual(resolve_install_target("nonexistent thing", self.INSTALLABLE)[0], "unknown")
        self.assertEqual(resolve_install_target("the model", self.INSTALLABLE)[0], "unknown")

    def test_segmentation_models_resolve_without_the_manager(self):
        kind, found = resolve_install_target("SlimSAM", [])
        self.assertEqual((kind, found["kind"], found["id"]), ("match", "segmentation", "slimsam-77"))
        kind, found = resolve_install_target("sam 2.1 small", [])
        self.assertEqual((kind, found["id"]), ("match", "sam2.1-hiera-small"))
        kind, found = resolve_install_target("a segmentation model", [])
        self.assertEqual((kind, len(found) > 1), ("ambiguous", True))

    def test_ids_come_only_from_the_manager_list(self):
        kind, _found = resolve_install_target("../../etc/passwd; rm -rf", self.INSTALLABLE)
        self.assertEqual(kind, "unknown")
        kind, found = resolve_install_target("sdxl turbo", self.INSTALLABLE)
        self.assertIn(found["id"], {item["id"] for item in self.INSTALLABLE})


class CatalogAdditionTests(unittest.TestCase):
    """A model added to genai_models.json is usable in chat without touching the chat code."""

    ADDED = {
        "my_new_model": {"name": "My New Model [FP16]", "repo": "someone/my-new-model-ov", "defaults": {"steps": 6, "guidance": 2.0}},
        "sdxl_lightning": {"name": "SDXL Lightning [FP16]", "repo": "someone/sdxl-lightning-ov"},
        "my_inpaint": {"name": "My Inpaint [Inpainting]", "repo": "someone/my-inpaint-ov", "kind": "inpainting"},
        "local_only_model": {"name": "Local Only Model"},
    }

    def setUp(self):
        import genai_models
        import chat_actions_schema as schema

        self.genai_models, self.schema = genai_models, schema
        patcher = mock.patch.dict(genai_models.CATALOG, self.ADDED)
        patcher.start()
        self.addCleanup(patcher.stop)
        table = mock.patch.object(schema, "SD_MODELS", schema._build_sd_models())
        table.start()
        self.addCleanup(table.stop)
        # The action's model list is built at import, as it is after a restart with the edited catalog.
        enum = mock.patch.dict(schema._MODEL_PARAM, {"enum": list(schema.SD_MODELS)})
        enum.start()
        self.addCleanup(enum.stop)

    def install_export(self, weights, model_id):
        folder = os.path.join(weights, "stable-diffusion-ov", model_id)
        os.makedirs(os.path.join(folder, "unet"))
        with open(os.path.join(folder, "model_index.json"), "w") as f:
            json.dump({"_class_name": "StableDiffusionPipeline"}, f)
        for name in ("openvino_model.xml", "openvino_model.bin"):
            open(os.path.join(folder, "unet", name), "w").close()

    def test_new_text_to_image_entries_become_chat_models(self):
        table = self.schema.SD_MODELS
        self.assertIn("my_new_model", table)
        self.assertTrue(table["my_new_model"]["auto"])
        self.assertEqual((table["my_new_model"]["steps"], table["my_new_model"]["guidance"]), (6, 2.0))
        self.assertEqual(self.schema.sd_model_name("my_new_model"), "My New Model [FP16]")
        self.assertNotIn("my_inpaint", table)  # chat generates text-to-image only
        self.assertFalse(table["sdxl_turbo_square"].get("auto"))  # the hand-written aliases are untouched

    def test_users_can_name_a_new_model(self):
        infer = self.schema.infer_sd_model
        for text in ("generate a cat with my new model", "draw a cat using My-New-Model", "a cat with my_new_model"):
            self.assertEqual(infer(text), "my_new_model", text)
        self.assertIsNone(infer("generate a cat"))
        self.assertEqual(infer("generate a car with sdxl turbo"), "sdxl_turbo_square")

    def test_a_new_model_beats_the_family_word_in_older_aliases(self):
        infer = self.schema.infer_sd_model
        self.assertEqual(infer("generate a car with sdxl lightning"), "sdxl_lightning")
        self.assertEqual(infer("generate a car with sdxl"), "sdxl_base_1.0_square")

    def test_installed_new_model_is_listed_and_usable(self):
        with tempfile.TemporaryDirectory() as weights:
            self.assertNotIn("my_new_model", self.schema.installed_sd_models(weights))
            self.install_export(weights, "my_new_model")
            installed = self.schema.installed_sd_models(weights)
            self.assertIn("my_new_model", installed)
            self.assertIn("My New Model", self.schema.format_installed_models(installed))
            self.assertEqual(self.schema.resolve_sd_model("my_new_model", installed)[0], "my_new_model")
            self.assertIn("My New Model", self.schema.installed_models_context(weights))
            self.assertTrue(self.schema.validate_action("generate_image", {"prompt": "x", "model": "my_new_model"})[0])

    def test_not_installed_list_offers_only_what_can_be_downloaded(self):
        offered = self.schema.uninstalled_sd_models([])
        self.assertIn("my_new_model", offered)
        self.assertNotIn("local_only_model", offered)  # no repo: nothing to download
        self.assertNotIn("sd_3.5_med_turbo_square", offered)  # same for the shipped local-only entries
        self.assertNotIn("my_inpaint", offered)
        self.assertNotIn("My New Model", self.schema.format_installed_models(["my_new_model"], uninstalled_only=True))

    def test_new_model_not_installed_gets_a_clear_message(self):
        model, note = self.schema.resolve_sd_model("my_new_model", ["sdxl_turbo_square"])
        self.assertIsNone(model)
        self.assertIn("My New Model", note)

    def test_install_resolver_finds_the_new_catalog_model(self):
        installable = [{"id": "my_new_model", "name": "My New Model [FP16]", "install_status": "not_installed"}]
        kind, found = self.schema.resolve_install_target(self.schema.install_target("install my new model"), installable)
        self.assertEqual((kind, found["id"]), ("match", "my_new_model"))


class ParseModelTextTests(unittest.TestCase):
    def test_action_nested_in_reply_text_is_unwrapped(self):
        text = '{"reply":"{\\"action\\":\\"segment\\",\\"params\\":{}}"}'
        result = server.parse_model_text(text)
        self.assertEqual((result["type"], result["action"]), ("action", "segment"))

    def test_reply_mentioning_json_stays_a_reply(self):
        result = server.parse_model_text('{"reply": "Say {\\"action\\": \\"x\\"} to me"}')
        self.assertEqual(result["type"], "reply")

    def test_polite_requests_are_not_help_questions(self):
        for text in ("could you segment this image?", "would you make an image of a dog?", "can you make this bigger?"):
            self.assertFalse(is_help_question(text), text)
        for text in ("what can you do?", "can you tell me about the models?", "could you explain guidance?"):
            self.assertTrue(is_help_question(text), text)

    def test_restyling_the_users_image_is_img2img(self):
        generate = {"type": "action", "action": "generate_image", "params": {"prompt": "cartoon", "width": 512}}
        for text in ("give this photo a cartoon look", "make this photo look like a painting",
                     "restyle my layer as an oil painting"):
            result = server.resolve_conflict(dict(generate), text)
            self.assertEqual(result["action"], "img2img", text)
            self.assertNotIn("width", result["params"], text)  # img2img has no size setting
            self.assertIn("strength", result["params"], text)
        for text in ("draw a cat", "a picture of two cats playing", "generate a blue car"):
            self.assertEqual(server.resolve_conflict(dict(generate), text)["action"], "generate_image", text)

    def test_intent_answer_defaults_to_question(self):
        self.assertTrue(is_command_intent(" COMMAND"))
        for raw in ("QUESTION", "", "maybe", "I think so"):
            self.assertFalse(is_command_intent(raw), raw)

    def test_action(self):
        result = server.parse_model_text('{"action": "segment", "params": {}}')
        self.assertEqual(result["type"], "action")
        self.assertEqual(result["action"], "segment")

    def test_braces_inside_strings(self):
        text = 'Sure! {"action": "generate_image", "params": {"prompt": "a {blue} car"}} done'
        result = server.parse_model_text(text)
        self.assertEqual(result["params"]["prompt"], "a {blue} car")

    def test_reply(self):
        self.assertEqual(server.parse_model_text('{"reply": "hi"}'), {"type": "reply", "text": "hi"})

    def test_plain_text(self):
        self.assertEqual(server.parse_model_text("hello"), {"type": "reply", "text": "hello"})

    def test_unknown_action_is_reply(self):
        self.assertEqual(server.parse_model_text('{"action": "delete_all"}')["type"], "reply")


class FakeClaude(server.ClaudeBackend):
    """ClaudeBackend with the HTTP layer replaced by canned responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []
        super().__init__("test-key", "claude-test")

    def _request(self, method, path, **kwargs):
        if path == "/models":
            return {"data": [{"id": "claude-test"}]}
        self.sent.append(json.loads(json.dumps(kwargs["json"]["messages"])))
        return self.responses.pop(0)


TOOL_USE = {"content": [{"type": "tool_use", "id": "tu_1", "name": "segment", "input": {}}]}
TEXT = {"content": [{"type": "text", "text": "ok"}]}


class ClaudeHistoryTests(unittest.TestCase):
    def test_confirmed_action_result_is_sent(self):
        claude = FakeClaude([TOOL_USE, TEXT])
        self.assertEqual(claude.chat("segment this")["type"], "action")
        claude.record_action_result("Segmentation overlay added.", False)
        claude.chat("thanks")
        first_block = claude.sent[1][-1]["content"][0]
        self.assertEqual(first_block["type"], "tool_result")
        self.assertEqual(first_block["tool_use_id"], "tu_1")
        self.assertEqual(first_block["content"], "Segmentation overlay added.")

    def test_installing_a_model_does_not_change_the_image_model(self):
        install = {"content": [{"type": "tool_use", "id": "tu_9", "name": "install_model", "input": {"model": "sdxl turbo"}}]}
        claude = FakeClaude([install])
        claude.sticky = {"model": "sd_1.5_square_lcm"}
        result = claude.chat("install stabilityai/sdxl-turbo")
        self.assertEqual((result["action"], claude.sticky), ("install_model", {"model": "sd_1.5_square_lcm"}))

    def test_unanswered_tool_use_still_gets_result(self):
        claude = FakeClaude([TOOL_USE, TEXT])
        claude.chat("segment this")
        claude.chat("never mind")
        first_block = claude.sent[1][-1]["content"][0]
        self.assertEqual(first_block["type"], "tool_result")
        self.assertEqual(first_block["tool_use_id"], "tu_1")

    def test_failed_request_rolls_back_history(self):
        claude = FakeClaude([])

        def boom(*_a, **_k):
            raise server.ClaudeError("down")

        claude._request = boom
        with self.assertRaises(server.ClaudeError):
            claude.chat("hello")
        self.assertEqual(claude.history, [])

    def test_unknown_model_rejected(self):
        class BadModel(FakeClaude):
            def __init__(self):
                self.responses, self.sent = [], []
                server.ClaudeBackend.__init__(self, "k", "no-such-model")

        with self.assertRaises(server.ClaudeError):
            BadModel()

    def test_trim_keeps_history_starting_with_plain_user_turn(self):
        claude = FakeClaude([TOOL_USE, TEXT] * 30)
        for i in range(60):
            claude.chat(f"msg {i}")
        self.assertLessEqual(len(claude.history), server.MAX_CLAUDE_MESSAGES + 2)
        self.assertTrue(claude._is_plain_user_turn(claude.history[0]))


if __name__ == "__main__":
    unittest.main()
