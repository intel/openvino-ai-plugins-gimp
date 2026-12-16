#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""Input history for the chat entry: Up and Down recall earlier messages.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import json
import os
import stat
import sys
import tempfile
import unittest

PLUGINS = os.path.join(os.path.dirname(__file__), "..", "..", "gimpopenvino", "plugins")
sys.path.insert(0, os.path.join(PLUGINS, "ai_chat_ov"))

from chat_history import ChatHistory  # noqa: E402


class ChatHistoryTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "ai_chat_history.json")

    def history(self, *sent, **kwargs):
        h = ChatHistory(self.path, **kwargs)
        for text in sent:
            h.add(text)
        return h

    def test_up_goes_back_and_stops_at_the_oldest(self):
        h = self.history("one", "two", "three")
        self.assertEqual([h.previous(""), h.previous(""), h.previous("")], ["three", "two", "one"])
        self.assertIsNone(h.previous(""))

    def test_down_goes_forward_and_restores_the_draft(self):
        h = self.history("one", "two")
        h.previous("half typed")
        h.previous("")
        self.assertEqual(h.next(), "two")
        self.assertEqual(h.next(), "half typed")
        self.assertIsNone(h.next())  # no longer browsing

    def test_down_without_browsing_does_nothing(self):
        self.assertIsNone(self.history("one").next())

    def test_empty_history(self):
        self.assertIsNone(self.history().previous("draft"))

    def test_sending_starts_again_from_the_newest(self):
        h = self.history("one", "two")
        h.previous("")
        h.previous("")
        h.add("one again")
        self.assertEqual(h.previous(""), "one again")

    def test_reset_after_editing_starts_again_from_the_newest(self):
        h = self.history("one", "two")
        h.previous("")
        h.previous("")
        h.reset()
        self.assertEqual(h.previous("edited"), "two")
        self.assertEqual(h.next(), "edited")

    def test_repeating_the_newest_message_is_stored_once(self):
        h = self.history("upscale this", "upscale this", "segment this", "upscale this")
        self.assertEqual(h.entries, ["upscale this", "segment this", "upscale this"])

    def test_kept_between_sessions_and_limited(self):
        self.history(*[f"message {i}" for i in range(10)], max_entries=4)
        h = ChatHistory(self.path, max_entries=4)
        self.assertEqual(h.entries, ["message 6", "message 7", "message 8", "message 9"])
        self.assertEqual(h.previous(""), "message 9")

    def test_only_the_owner_can_read_the_file(self):
        self.history("private prompt")
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)

    def test_a_damaged_file_starts_an_empty_history(self):
        for content in ("not json", json.dumps({"a": 1}), json.dumps(["ok", 3, None, ""])):
            with open(self.path, "w") as f:
                f.write(content)
            self.assertEqual(ChatHistory(self.path).entries, ["ok"] if content.startswith("[") else [])

    def test_an_unwritable_location_keeps_the_history_in_memory(self):
        h = ChatHistory(os.path.join(self.dir.name, "missing", "ai_chat_history.json"))
        h.add("still works")
        self.assertEqual(h.previous(""), "still works")


if __name__ == "__main__":
    unittest.main()
