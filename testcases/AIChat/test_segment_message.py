#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""A segmentation says which model and device it used, and a model of the wrong kind is called out.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import unittest
from types import SimpleNamespace
from unittest import mock

import test_model_install as base
from chat_actions_schema import SEG_MODELS
import ai_chat_ov_server as server

chat_dispatch = base.chat_dispatch


class SegmentResultTests(unittest.TestCase):
    def job(self, mode="everything", output=None, valid=True, device="CPU"):
        job = chat_dispatch._SegmentJob.__new__(chat_dispatch._SegmentJob)
        job.ctx = SimpleNamespace(image=mock.Mock(is_valid=lambda: valid), device_for=lambda params: device)
        job.params = {"output": output} if output else {}
        job.model, job.mode = "slimsam-77", mode
        return job

    def finish(self, job):
        with mock.patch.object(chat_dispatch, "_add_png_as_layer"), mock.patch.object(
            chat_dispatch, "_select_from_png"
        ), mock.patch.object(chat_dispatch, "_open_as_new_image"):
            return job.load_result("result.png")

    def test_every_kind_of_result_names_the_model_and_device(self):
        name = SEG_MODELS["slimsam-77"]["name"]
        for job in (
            self.job("everything"),
            self.job("prompt"),
            self.job("prompt", output="layer"),
            self.job("everything", valid=False),
        ):
            message = self.finish(job)
            self.assertIn(f"({name} on CPU)", message)

    def test_the_device_that_ran_is_named(self):
        self.assertIn("on GPU)", self.finish(self.job(device="GPU")))


class WrongKindOfModelTests(unittest.TestCase):
    def notes(self, action, text):
        result = server.attach_notes({"type": "action", "action": action, "params": {}}, text)
        return result.get("notes", [])

    def test_an_upscaling_model_in_a_segmentation_request_is_called_out(self):
        notes = self.notes("segment", "segment this using gigagan")
        self.assertEqual(len(notes), 1)
        self.assertIn("gigagan is an upscaling model", notes[0])

    def test_a_segmentation_model_in_an_upscaling_request_is_called_out(self):
        notes = self.notes("super_resolution", "upscale this 2x using slimsam-77")
        self.assertEqual(len(notes), 1)
        self.assertIn("segmentation model", notes[0])

    def test_matching_models_get_no_note(self):
        self.assertEqual(self.notes("segment", "segment this with slimsam"), [])
        self.assertEqual(self.notes("super_resolution", "upscale this with gigagan"), [])


if __name__ == "__main__":
    unittest.main()
