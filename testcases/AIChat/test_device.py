#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""Choosing the device (CPU, GPU, NPU) for super resolution and segmentation from the chat.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import json
import os
import unittest
from unittest import mock

import test_model_install as base
from test_gigagan import bind_devices, make_gigagan
from chat_actions_schema import describe_action, infer_device, resolve_device, unsupported_setting_notes, validate_action
import ai_chat_ov_server as server

chat_dispatch = base.chat_dispatch


class DeviceSchemaTests(unittest.TestCase):
    def test_the_users_words(self):
        for text, device in (
            ("upscale this on the GPU", "gpu"),
            ("segment using npu", "npu"),
            ("upscale with the cpu please", "cpu"),
            ("use my gpu", "gpu"),
            ("run it via GPU", "gpu"),
        ):
            self.assertEqual(infer_device(text), device, text)
        for text in ("upscale this 2x", "the gpu driver is old", "gpu", ""):
            self.assertIsNone(infer_device(text), text)

    def test_resolve_matches_numbered_devices(self):
        self.assertEqual(resolve_device("gpu", ["CPU", "GPU.0", "GPU.1"]), "GPU")
        self.assertEqual(resolve_device("cpu", ["CPU"]), "CPU")
        self.assertIsNone(resolve_device("npu", ["CPU", "GPU"]))
        self.assertIsNone(resolve_device("gpu", ["CPU", "GPUX"]))

    def test_only_the_two_actions_take_a_device(self):
        for action in ("super_resolution", "segment"):
            ok, params = validate_action(action, {"device": "GPU"})
            self.assertTrue(ok, params)
        self.assertFalse(validate_action("super_resolution", {"device": "TPU"})[0])
        self.assertNotIn("device", validate_action("generate_image", {"prompt": "a cat", "device": "GPU"})[1])

    def test_cards_name_the_device(self):
        _ok, sr = validate_action("super_resolution", {"scale": 2, "device": "gpu"})
        self.assertIn("on GPU", describe_action("super_resolution", sr))
        _ok, seg = validate_action("segment", {"device": "npu"})
        self.assertIn("on NPU", describe_action("segment", seg))
        _ok, plain = validate_action("segment", {})
        self.assertNotIn(" on ", describe_action("segment", plain).split("(")[0])


class DeviceServerTests(unittest.TestCase):
    def test_the_note_is_kept_for_images_and_dropped_for_the_actions_that_take_a_device(self):
        text = "upscale this on the GPU"
        self.assertTrue(unsupported_setting_notes(text))
        sr = server.attach_notes({"type": "action", "action": "super_resolution", "params": {"scale": 2}}, text)
        self.assertNotIn("notes", sr)
        gen = server.attach_notes({"type": "action", "action": "generate_image", "params": {"prompt": "a cat"}}, "a cat on the GPU")
        self.assertIn("can't pick the device", " ".join(gen["notes"]))

    def test_the_extractor_reads_the_device(self):
        self.assertEqual(server.stated_settings("upscale 2x on the GPU")["device"], "gpu")
        self.assertNotIn("device", server.stated_settings("upscale 2x"))


class DeviceJobTests(base.JobTestBase):
    def setUp(self):
        super().setUp()
        bind_devices(self.ctx, ["CPU", "GPU", "NPU", "GNA_AUTO"])
        self.ctx.image = mock.MagicMock()
        self.ctx.layers = [mock.MagicMock()]
        self.ctx.require_layer = lambda what: None
        self.ctx.work_dir = self.tmp.name

    def sr_job(self, **params):
        ok, cleaned = validate_action("super_resolution", {"scale": 2, **params})
        self.assertTrue(ok, cleaned)
        return chat_dispatch.create_job("super_resolution", cleaned, self.ctx)

    def device_sent(self, job):
        with mock.patch.object(chat_dispatch, "save_image", lambda *a, **k: None):
            job.prepare()
        with open(os.path.join(self.tmp.name, "gimp_openvino_run.json")) as f:
            request = json.load(f)
        job.abort()
        return request["device_name"]

    def make_sr(self):
        folder = os.path.join(self.weights, "superresolution-ov")
        os.makedirs(folder, exist_ok=True)
        return folder

    def test_super_resolution_uses_the_requested_device(self):
        make_gigagan(self.weights)
        self.assertEqual(self.device_sent(self.sr_job(sr_model="gigagan", device="gpu")), "GPU")

    def test_no_request_keeps_the_cpu_default(self):
        make_gigagan(self.weights)
        self.assertEqual(self.device_sent(self.sr_job(sr_model="gigagan")), "CPU")

    def test_a_device_this_machine_lacks_is_refused_with_the_list(self):
        make_gigagan(self.weights)
        bind_devices(self.ctx, ["CPU"])
        with self.assertRaises(chat_dispatch.ActionError) as caught:
            self.sr_job(sr_model="gigagan", device="npu").prepare()
        self.assertIn("NPU isn't available", str(caught.exception))
        self.assertIn("CPU", str(caught.exception))

    def test_segmentation_uses_the_requested_device(self):
        ok, params = validate_action("segment", {"device": "gpu"})
        job = chat_dispatch.create_job("segment", params, self.ctx)
        job.model, job.mode = "slimsam", "everything"
        self.assertEqual(job.run_params()["device_name"], "GPU")
        ok, params = validate_action("segment", {})
        job = chat_dispatch.create_job("segment", params, self.ctx)
        job.model, job.mode = "slimsam", "everything"
        self.assertEqual(job.run_params()["device_name"], "CPU")


if __name__ == "__main__":
    unittest.main()
