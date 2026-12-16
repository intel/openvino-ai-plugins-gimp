#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""Regression tests for the Copilot review of PR #267.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import json
import os
import types
import unittest
from unittest import mock

import test_model_install as base
from chat_actions_schema import resolve_install_target, validate_action
import ai_chat_ov_server as server

chat_dispatch = base.chat_dispatch


class InstallFilesTests(base.JobTestBase):
    def test_two_installs_never_share_status_or_log_files(self):
        job_a, job_b = self.job("slimsam"), self.job("sam2.1-hiera-large")
        a, b = job_a._install_files("sam"), job_b._install_files("sam")
        self.assertEqual(len(set(a + b)), 4)
        for path in a + b:
            self.assertTrue(os.path.basename(path).startswith("chat_sam_install_"))
        self.assertNotEqual(job_a._install_files("hf"), job_a._install_files("hf"))

    def test_a_started_install_leaves_the_files_of_another_alone(self):
        other = os.path.join(self.tmp.name, "chat_sam_install_other_status.json")
        open(other, "w").write("{}")
        process = base.FakeProcess([None], 0)
        with mock.patch.object(chat_dispatch.subprocess, "Popen", return_value=process):
            job = self.run_work("slimsam")
        self.assertTrue(os.path.exists(other))
        self.assertIn(job.status_path.split("_status")[0].rsplit("_", 1)[-1], job.log_path)  # one id for both files

    def test_files_of_a_finished_install_are_removed_and_a_failure_keeps_its_log(self):
        job = self.job("slimsam")
        job.target = {"name": "SlimSAM"}
        job.status_path, job.log_path = job._install_files("sam")
        for path in (job.status_path, job.log_path):
            open(path, "w").write("x")
        job.proc = base.FakeProcess([], 0)
        job._watch_process(lambda *a: None, lambda: True, "done")
        self.assertFalse(os.path.exists(job.log_path) or os.path.exists(job.status_path))
        for path in (job.status_path, job.log_path):
            open(path, "w").write("x")
        job.proc = base.FakeProcess([], 1)
        job._watch_process(lambda *a: None, lambda: False, "done")
        self.assertTrue(os.path.exists(job.log_path))


class SegmentOutputTests(base.JobTestBase):
    def test_the_output_setting_reaches_the_segmentation_tool(self):
        self.ctx.device_for = lambda params: "CPU"
        ok, params = validate_action("segment", {"output": "layer"})
        job = chat_dispatch.create_job("segment", params, self.ctx)
        job.model, job.mode = "slimsam", "everything"
        self.assertEqual(job.run_params()["output"], "layer")
        ok, params = validate_action("segment", {})
        job = chat_dispatch.create_job("segment", params, self.ctx)
        job.model, job.mode = "slimsam", "everything"
        self.assertNotIn("output", job.run_params())


class LayerExportTests(unittest.TestCase):
    """Review finding: save_image() writes the visible composite, not the selected layer."""

    def test_the_selected_layer_alone_is_exported_even_if_it_is_hidden(self):
        gimp, saved = mock.MagicMock(), []
        image, layer = mock.MagicMock(), mock.MagicMock()
        layer.get_width.return_value, layer.get_height.return_value = 640, 480
        with mock.patch.object(chat_dispatch, "Gimp", gimp), mock.patch.object(
            chat_dispatch, "save_image", lambda *a: saved.append(a)
        ):
            chat_dispatch._export_layer(image, layer, "out.png")
        layer_image = gimp.Image.new.return_value
        gimp.Image.new.assert_called_once_with(640, 480, image.get_base_type())
        copy = gimp.Layer.new_from_drawable.return_value
        gimp.Layer.new_from_drawable.assert_called_once_with(layer, layer_image)
        copy.set_visible.assert_called_once_with(True)
        self.assertEqual(saved, [(layer_image, copy, "out.png")])
        layer_image.delete.assert_called_once()

    def test_the_temporary_image_is_deleted_when_the_export_fails(self):
        gimp = mock.MagicMock()
        with mock.patch.object(chat_dispatch, "Gimp", gimp), mock.patch.object(
            chat_dispatch, "save_image", mock.Mock(side_effect=RuntimeError("boom"))
        ):
            with self.assertRaises(RuntimeError):
                chat_dispatch._export_layer(mock.MagicMock(), mock.MagicMock(), "out.png")
        gimp.Image.new.return_value.delete.assert_called_once()

    def test_super_resolution_exports_the_layer_and_segmentation_the_whole_image(self):
        self.assertTrue(chat_dispatch._SuperResolutionJob.export_selected_layer)
        self.assertFalse(chat_dispatch._SegmentJob.export_selected_layer)


class ServerReuseTests(unittest.TestCase):
    def job(self, size):
        job = chat_dispatch._SDJob.__new__(chat_dispatch._SDJob)
        job.loaded_model, job.model, job.power_mode, job.size = "m", "m", None, size
        return job

    def test_a_custom_size_does_not_carry_over_to_a_request_without_one(self):
        proc = mock.Mock()
        proc.poll.return_value = None
        state = {"proc": proc, "model": "m", "power_mode": None, "size": (1024, 768)}
        with mock.patch.dict(chat_dispatch._chat_sd_server, state):
            self.assertTrue(self.job(None)._needs_launch())  # back to the default size
            self.assertFalse(self.job((1024, 768))._needs_launch())
            self.assertTrue(self.job((512, 512))._needs_launch())
        with mock.patch.dict(chat_dispatch._chat_sd_server, dict(state, size=None)):
            self.assertFalse(self.job(None)._needs_launch())


class StickySettingsTests(unittest.TestCase):
    def backend(self):
        backend = server.LocalBackend.__new__(server.LocalBackend)
        backend.pipe = mock.Mock()
        backend.sticky = {"model": "sdxl_turbo_square", "power_mode": "best power efficiency"}
        backend._start_chat = mock.Mock()
        return backend

    def test_automatic_context_rotation_keeps_the_chosen_settings(self):
        backend = self.backend()
        backend._restart(keep_settings=True)
        self.assertEqual(backend.sticky["model"], "sdxl_turbo_square")
        backend._start_chat.assert_called_once()

    def test_new_chat_forgets_them(self):
        backend = self.backend()
        backend.reset()
        self.assertEqual(backend.sticky, {})


class InstallTargetTests(unittest.TestCase):
    def test_auraSR_repo_is_gigagan_not_a_repo_to_inspect(self):
        kind, found = resolve_install_target("fal/AuraSR-v2", [])
        self.assertEqual((kind, found["kind"]), ("match", "super_resolution"))
        kind, found = resolve_install_target("OpenVINO/some-model-ov", [])
        self.assertEqual((kind, found["kind"]), ("match", "hf_repo"))


class LocalOnlyTests(unittest.TestCase):
    """The chat has no cloud backend: the model runs on this computer and nothing is sent anywhere."""

    def test_the_server_has_no_cloud_backend(self):
        self.assertFalse(hasattr(server, "ClaudeBackend"))
        with self.assertRaises(ValueError):
            server.make_backend("claude", [])

    def test_settings_of_an_earlier_version_are_dropped_so_a_stored_key_is_not_kept(self):
        import tempfile
        from tools_utils import ChatOptionCache

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ai_chat_config.json")
            with open(path, "w") as file:
                json.dump({"backend": "claude", "claude_api_key": "secret", "claude_model": "m", "llm_device": "GPU"}, file)
            cache = ChatOptionCache(path)
            cache.save()
            with open(path) as file:
                saved = json.load(file)
        self.assertEqual(saved.get("llm_device"), "GPU")
        self.assertFalse({"backend", "claude_api_key", "claude_model"} & set(saved))


if __name__ == "__main__":
    unittest.main()
