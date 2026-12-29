#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""The local chat keeps the conversation in an openvino_genai.ChatHistory.

The intent and question steps have histories of their own, so a follow-up such as "make it red" still sees what
came before. Needs openvino_genai (the plug-ins' Python); the pipeline itself is replaced by a scripted one.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import unittest
from types import SimpleNamespace
from unittest import mock

import ai_chat_ov_server as server
from chat_actions_schema import INTENT_SYSTEM_PROMPT

try:
    import openvino_genai  # noqa: F401
except Exception:  # not the plug-ins' Python
    openvino_genai = None

REPLY = '{"reply": "ok"}'


class FakePipe:
    """Answers from a script and records the messages each call was given."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def generate(self, history, config=None):
        self.calls.append([dict(m) for m in history.get_messages()])
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(texts=[answer])

    def get_generation_config(self):
        return SimpleNamespace(max_new_tokens=0, do_sample=True)

    def start_chat(self, *_a):
        raise AssertionError("the deprecated start_chat() must not be used")

    finish_chat = start_chat


@unittest.skipIf(openvino_genai is None, "needs openvino_genai")
class ChatHistoryTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(server, "model_context", lambda: "Installed models: m1.")
        patcher.start()
        self.addCleanup(patcher.stop)

    def backend(self, answers, structured=True):
        backend = server.LocalBackend.__new__(server.LocalBackend)
        backend.pipe = FakePipe(answers)
        backend.sticky = {}
        backend.structured = structured
        backend.config = backend.plain_config = mock.Mock()
        backend._start_chat()
        return backend

    @staticmethod
    def roles(messages):
        return [m["role"] for m in messages]

    def test_a_follow_up_sees_the_earlier_exchange(self):
        backend = self.backend([REPLY, REPLY])
        backend.chat("tell me about foxes")
        backend.chat("and about red ones")
        second = backend.pipe.calls[1]
        self.assertEqual(self.roles(second), ["system", "user", "assistant", "user"])
        self.assertEqual((second[1]["content"], second[2]["content"]), ("tell me about foxes", REPLY))
        self.assertEqual(second[3]["content"], "and about red ones")

    def test_the_intent_step_has_its_own_history_and_the_conversation_survives_it(self):
        backend = self.backend(["COMMAND", REPLY, "COMMAND", REPLY], structured=False)
        backend.chat("tell me about foxes")
        backend.chat("and about red ones")
        intent_calls = [backend.pipe.calls[0], backend.pipe.calls[2]]
        for call in intent_calls:
            self.assertEqual(self.roles(call), ["system", "user"])
            self.assertEqual(call[0]["content"], INTENT_SYSTEM_PROMPT)
        action_call = backend.pipe.calls[3]
        self.assertEqual(self.roles(action_call), ["system", "user", "assistant", "user"])
        self.assertEqual(action_call[1]["content"], "tell me about foxes")

    def test_a_plain_question_leaves_the_conversation_alone(self):
        backend = self.backend(["Inpainting redraws part of a picture."])
        before = [dict(m) for m in backend.history.get_messages()]
        result = backend._ask_plain("what is inpainting?")
        self.assertEqual(result["type"], "reply")
        self.assertEqual(backend.history.get_messages(), before)

    def test_a_failed_message_is_not_kept(self):
        backend = self.backend([RuntimeError("device lost")], structured=False)
        with self.assertRaises(RuntimeError):
            backend._generate("hello")
        self.assertEqual(self.roles(backend.history.get_messages()), ["system"])

    def test_a_grammar_that_fails_falls_back_without_losing_the_conversation(self):
        backend = self.backend([REPLY, RuntimeError("no grammar"), REPLY])
        backend._reload_pipeline = mock.Mock()
        backend._generate("first")
        backend._generate("second")
        self.assertFalse(backend.structured)
        self.assertEqual(
            self.roles(backend.history.get_messages()), ["system", "user", "assistant", "user", "assistant"]
        )

    def test_rotation_keeps_the_last_exchanges_the_settings_and_a_fresh_system_prompt(self):
        backend = self.backend([REPLY] * 12)
        backend.sticky = {"model": "sdxl_turbo_square"}
        for i in range(server.MAX_LOCAL_TURNS):
            backend.chat(f"message {i}")
        with mock.patch.object(server, "model_context", lambda: "Installed models: m1, m2."):
            backend.chat("after the rotation")
        sent = backend.pipe.calls[-1]
        self.assertIn("m2", sent[0]["content"])  # the system prompt was rebuilt
        self.assertEqual(sent[1]["role"], "user")
        self.assertEqual(sent[1]["content"], "message 6")  # the last two exchanges of the earlier ones
        self.assertEqual(len(sent), 1 + server.KEEP_MESSAGES + 1)
        self.assertEqual(sent[-1]["content"], "after the rotation")
        self.assertEqual(backend.sticky, {"model": "sdxl_turbo_square"})

    def test_a_new_chat_forgets_the_conversation_and_the_settings(self):
        backend = self.backend([REPLY])
        backend.sticky = {"model": "x"}
        backend.chat("tell me about foxes")
        backend.reset()
        self.assertEqual(self.roles(backend.history.get_messages()), ["system"])
        self.assertEqual((backend.sticky, backend.turns), ({}, 0))


if __name__ == "__main__":
    unittest.main()
