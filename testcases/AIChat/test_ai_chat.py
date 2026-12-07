#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""Unit tests for the AI Chat schema and server logic. Needs no GIMP, OpenVINO or network.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import json
import os
import sys
import unittest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "..", "gimpopenvino", "plugins", "openvino_utils", "tools"),
)

import ai_chat_ov_server as server  # noqa: E402
from chat_actions_schema import (  # noqa: E402
    MAX_PROMPT_CHARS,
    build_claude_tools,
    build_local_json_schema,
    build_system_prompt,
    describe_action,
    infer_power_mode,
    validate_action,
)
from chat_actions_schema import SD_MODELS, infer_sd_model, installed_sd_models, resolve_sd_model  # noqa: E402
from chat_actions_schema import detect_conflict, infer_scale, is_help_question, unsupported_setting_notes  # noqa: E402
from chat_actions_schema import is_capability_question  # noqa: E402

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
        for label in ("inference steps", "seed", "device"):
            self.assertIn(label, joined)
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
        self.assertIn("inference steps", server.attach_notes(action, "generate x with 5 steps")["notes"][0])
        self.assertNotIn("notes", server.attach_notes({"type": "reply", "text": "hi"}, "5 steps"))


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
        }
        for text, expected in cases.items():
            self.assertEqual(infer_sd_model(text), expected, text)

    def test_no_model_mentioned(self):
        for text in ("generate a blue car", "a landscape with 3 cats", "make it 1.5 times brighter"):
            self.assertIsNone(infer_sd_model(text), text)

    def test_table_matches_model_manager(self):
        import ast

        with open(os.path.join(TOOLS_DIR, "model_manager.py"), "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        catalogue = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "g_supported_model_map"
        )
        for model_id, spec in SD_MODELS.items():
            self.assertIn(model_id, catalogue)
            self.assertEqual(spec["subdir"], catalogue[model_id]["install_subdir"], model_id)
            self.assertEqual(spec["name"], catalogue[model_id]["name"], model_id)

    def test_installed_and_resolve(self):
        import tempfile

        with tempfile.TemporaryDirectory() as weights:
            for model_id in ("sd_1.5_square_lcm", "sdxl_turbo_square"):
                path = os.path.join(weights, *SD_MODELS[model_id]["subdir"])
                os.makedirs(path)
                open(os.path.join(path, "install_info.json"), "w").close()
            os.makedirs(os.path.join(weights, *SD_MODELS["sd_1.5_square"]["subdir"]))  # dir without marker

            installed = installed_sd_models(weights)
            self.assertEqual(set(installed), {"sd_1.5_square_lcm", "sdxl_turbo_square"})
            self.assertEqual(resolve_sd_model("sdxl_turbo_square", installed), ("sdxl_turbo_square", ""))
            model, note = resolve_sd_model("sdxl_base_1.0_square", installed)
            self.assertEqual(model, "sdxl_turbo_square")
            self.assertIn("isn't installed", note)
            model, error = resolve_sd_model("sd_3.5_med_turbo_square", installed)
            self.assertIsNone(model)
            self.assertIn("Stable Diffusion XL Turbo", error)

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
        self.assertFalse(validate_action("generate_image", {"prompt": "a" * (MAX_PROMPT_CHARS + 1)})[0])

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
        self.assertEqual(len(schema["anyOf"]), 5)
        reply = schema["anyOf"][-1]
        self.assertEqual(reply["required"], ["reply"])

    def test_claude_tools(self):
        tools = {t["name"]: t for t in build_claude_tools()}
        self.assertEqual(set(tools), {"generate_image", "img2img", "super_resolution", "segment"})
        self.assertEqual(tools["generate_image"]["input_schema"]["required"], ["prompt"])
        self.assertEqual(tools["img2img"]["input_schema"]["properties"]["strength"]["maximum"], 1.0)


class ParseModelTextTests(unittest.TestCase):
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
