#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""'Which models suit my PC?': the requirements table, the advice and recognising the question.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import os
import sys
import unittest

TOOLS = os.path.join(os.path.dirname(__file__), "..", "..", "gimpopenvino", "plugins", "openvino_utils", "tools")
sys.path[:0] = [TOOLS, os.path.join(TOOLS, "openvino_common")]

import model_advice as advice  # noqa: E402
import chat_actions_schema as schema  # noqa: E402
import genai_models  # noqa: E402
from llm_model_manager import LLM_PRESETS  # noqa: E402

LUNAR_LAKE = {
    "ram_gb": 32, "cpu": "Intel Core Ultra 9 288V",
    "gpus": [{"device": "GPU", "name": "Intel Arc Graphics", "discrete": False, "memory_gb": 28}],
    "npu": {"name": "Intel AI Boost", "arch": "4000"},
}
GAMING_LAPTOP = {
    "ram_gb": 16, "cpu": "Intel Core i7",
    "gpus": [
        {"device": "GPU.0", "name": "Intel UHD Graphics", "discrete": False, "memory_gb": 12},
        {"device": "GPU.1", "name": "Intel Arc A770M", "discrete": True, "memory_gb": 8},
    ],
    "npu": None,
}
SMALL_DESKTOP = {"ram_gb": 8, "cpu": "Intel Core i5", "gpus": [], "npu": None}
PANTHER_LAKE = dict(LUNAR_LAKE, npu={"name": "Intel AI Boost", "arch": "5000"})


class TableTests(unittest.TestCase):
    def test_every_model_the_chat_offers_has_an_entry(self):
        catalog = (
            list(schema.SD_MODELS) + list(schema.INPAINT_MODELS) + list(schema._SR_MODEL_FILES) + ["gigagan"]
            + list(schema.SEG_MODELS) + list(LLM_PRESETS)
        )
        missing = [m for m in catalog if m not in advice.REQUIREMENTS]
        self.assertEqual(missing, [], "add these models to model_advice.REQUIREMENTS")
        dropped = [m for m in advice.REQUIREMENTS if m not in catalog]
        self.assertEqual(dropped, [], "the chat no longer offers these; remove them from model_advice.REQUIREMENTS")

    def test_npu_rules_match_the_image_generation_catalog(self):
        for model_id, entry in genai_models.CATALOG.items():
            if model_id not in advice.REQUIREMENTS:
                continue
            model = genai_models.Model(model_id, entry.get("name", model_id), genai_models.Path("."))
            for arch in ("3720", "4000", "5000"):
                hardware = dict(LUNAR_LAKE, npu={"name": "NPU", "arch": arch})
                expected = bool(entry.get("split_devices")) and model.supports_npu(arch)
                self.assertEqual(advice.can_use_npu(model_id, hardware), expected, (model_id, arch))

    def test_entries_are_complete(self):
        for model_id, req in advice.REQUIREMENTS.items():
            self.assertIn(req["kind"], advice.KINDS, model_id)
            self.assertIn(req["cpu"], (advice.CPU_OK, advice.CPU_SLOW, advice.CPU_VERY_SLOW), model_id)
            self.assertGreater(req["memory_gb"], 0, model_id)

    def test_every_picture_model_has_a_quality_rating(self):
        for model_id, req in advice.REQUIREMENTS.items():
            rated = req["kind"] in ("image", "inpainting", "super_resolution")
            self.assertEqual(model_id in advice.QUALITY, rated, model_id)
        for model_id, (tier, looks) in advice.QUALITY.items():
            self.assertIn(tier, advice.QUALITY_TITLES, model_id)
            self.assertTrue(looks, model_id)


class AssessTests(unittest.TestCase):
    def test_integrated_gpu_with_plenty_of_memory(self):
        self.assertEqual(advice.assess("flux_1_schnell_int4", LUNAR_LAKE), (advice.GOOD, "GPU", ""))

    def test_a_model_that_needs_most_of_the_memory_is_limited(self):
        verdict, device, reason = advice.assess("z_image_turbo", LUNAR_LAKE)
        self.assertEqual((verdict, device), (advice.LIMITED, "GPU"))
        self.assertIn("close other programs", reason)

    def test_too_big_for_the_computer(self):
        verdict, device, reason = advice.assess("qwen_image", SMALL_DESKTOP)
        self.assertEqual((verdict, device), (advice.NO, None))
        self.assertIn("8 GB", reason)

    def test_discrete_gpu_first_then_integrated_when_it_does_not_fit(self):
        self.assertEqual(advice.assess("sd_1.5_square", GAMING_LAPTOP)[:2], (advice.GOOD, "GPU.1"))
        self.assertEqual(advice.assess("sdxl_turbo_square", GAMING_LAPTOP)[:2], (advice.LIMITED, "GPU.0"))

    def test_fp8_needs_a_new_npu(self):
        self.assertEqual(advice.assess("sd_1.5_square_fp8", LUNAR_LAKE)[0], advice.NO)
        self.assertEqual(advice.assess("sd_1.5_square_fp8", PANTHER_LAKE)[:2], (advice.GOOD, "NPU"))
        self.assertIn("doesn't have", advice.assess("sd_1.5_square_fp8", SMALL_DESKTOP)[2])

    def test_without_a_gpu(self):
        self.assertEqual(advice.assess("slimsam-77", SMALL_DESKTOP)[:2], (advice.GOOD, "CPU"))
        self.assertEqual(advice.assess("sd_1.5_square", SMALL_DESKTOP)[:2], (advice.LIMITED, "CPU"))
        npu_only = dict(SMALL_DESKTOP, npu={"name": "NPU", "arch": "3720"})
        self.assertEqual(advice.assess("sd_1.5_square_lcm", npu_only)[:2], (advice.LIMITED, "NPU"))

    def test_chat_models_stay_on_the_cpu(self):
        self.assertEqual(advice.assess("qwen2.5-1.5b-instruct-int4", LUNAR_LAKE)[:2], (advice.GOOD, "CPU"))


class FormatTests(unittest.TestCase):
    def test_whole_answer(self):
        text = advice.format_advice(LUNAR_LAKE, installed=["flux_1_schnell_int4"])
        self.assertIn("Intel Core Ultra 9 288V with 32 GB of memory", text)
        self.assertIn("FLUX.1 Schnell [INT4] (~12 GB, installed)", text)
        self.assertIn("Can also use the NPU", text)
        for title in advice.KIND_TITLES.values():
            self.assertIn(title, text)

    def test_only_the_models_asked_about(self):
        text = advice.format_advice(LUNAR_LAKE, model_ids=["z_image_turbo"])
        self.assertIn("Z-Image-Turbo", text)
        self.assertNotIn("FLUX", text)
        self.assertNotIn("Super resolution", text)

    def test_only_the_kind_asked_about(self):
        text = advice.format_advice(GAMING_LAPTOP, kinds=["super_resolution"])
        self.assertIn("Super resolution", text)
        self.assertNotIn("Image generation", text)

    def test_quality_best_first(self):
        text = advice.format_advice(LUNAR_LAKE, kinds=["super_resolution"])
        self.assertIn("Output quality, best first:", text)
        self.assertLess(text.index("Very high: GigaGAN"), text.index("Good: ESRGAN"))
        self.assertLess(text.index("Good: ESRGAN"), text.index("Basic: sr_1033"))
        self.assertIn("Best quality that runs well here: GigaGAN (AuraSR-v2), not installed yet.", text)
        self.assertIn("Quality ratings are a general guide", text)

    def test_no_quality_where_output_is_not_a_picture(self):
        text = advice.format_advice(LUNAR_LAKE, kinds=["segmentation", "chat"])
        self.assertNotIn("quality", text.lower())

    def test_best_quality_here_only_counts_good_fits(self):
        # Z-Image-Turbo is rated highest but is too big for 8 GB; nothing very high fits there.
        results = {m: advice.assess(m, SMALL_DESKTOP) for m in advice.REQUIREMENTS}
        images = [m for m, r in advice.REQUIREMENTS.items() if r["kind"] == "image"]
        best = advice.best_quality_here(images, results)
        self.assertIsNotNone(best)
        self.assertEqual(results[best][0], advice.GOOD)
        self.assertNotEqual(advice.QUALITY[best][0], advice.VERY_HIGH)

    def test_best_quality_here_prefers_an_installed_model_on_a_tie(self):
        results = {m: advice.assess(m, LUNAR_LAKE) for m in advice.REQUIREMENTS}
        images = [m for m, r in advice.REQUIREMENTS.items() if r["kind"] == "image"]
        self.assertEqual(advice.best_quality_here(images, results), "qwen_image")
        self.assertEqual(advice.best_quality_here(images, results, installed={"qwen_image_2_1"}), "qwen_image_2_1")

    def test_names_the_gpu_when_there_are_several(self):
        self.assertIn("Intel Arc A770M (GPU.1)", advice.format_advice(GAMING_LAPTOP, kinds=["image"]))


class QuestionTests(unittest.TestCase):
    QUESTIONS = (
        "which models suit my PC?",
        "What models will run well on this laptop?",
        "what can my computer run?",
        "will flux run on my machine?",
        "can my laptop handle sdxl?",
        "is my pc good enough for qwen image?",
        "recommend models for my hardware",
        "suggest a model for this pc",
        "what hardware do I have?",
        "Which upscaling models run best on my GPU?",
        "which model makes the best images?",
        "what is the best quality upscaler?",
        "compare the inpainting models",
        "how good is flux fill?",
        "is z image better than qwen image?",
        "what model should I use to upscale?",
    )
    NOT_QUESTIONS = (
        "upscale this on my GPU",
        "can you upscale this on my gpu?",
        "can I upscale on my gpu?",
        "use my gpu",
        "segment using npu",
        "what models do I have?",
        "is my gpu busy?",
        "install sdxl turbo",
        "which models can I download?",
        "generate a picture of my computer running",
        "generate the best image you can",
        "can you upscale with the best model?",
        "is my image good?",
        "how good is this picture?",
        "is it better to use the gpu?",
    )

    def test_questions(self):
        for text in self.QUESTIONS:
            self.assertTrue(advice.is_hardware_question(text), text)

    def test_not_questions(self):
        for text in self.NOT_QUESTIONS:
            self.assertFalse(advice.is_hardware_question(text), text)

    def test_models_named(self):
        self.assertEqual(advice.models_named("will flux fill run here?"), ["flux_1_fill_dev"])
        self.assertEqual(advice.models_named("sam vit huge or hiera large?"), ["sam2.1-hiera-large", "sam-vit-huge"])
        self.assertEqual(advice.models_named("which models suit my pc?"), [])

    def test_kinds_asked(self):
        self.assertEqual(advice.kinds_asked("which upscaling models suit my pc?"), ["super_resolution"])
        self.assertEqual(advice.kinds_asked("which models suit my pc?"), list(advice.KINDS))
        # A question about quality, naming no kind, is about the models that make pictures.
        self.assertEqual(
            advice.kinds_asked("which model makes the best images?"), ["image", "inpainting", "super_resolution"]
        )


if __name__ == "__main__":
    unittest.main()
