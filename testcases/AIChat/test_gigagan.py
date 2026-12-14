#!/usr/bin/env python3
# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""Tests for GigaGAN (AuraSR-v2) super resolution from the chat (the model itself comes with PR #265).

GIMP, OpenVINO and the network are not needed: the installer process and the converter are replaced.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import test_model_install as base  # sets up the GIMP stubs and the import paths
from chat_actions_schema import (
    CHAT_SR_MODELS,
    GIGAGAN_FOLDER,
    describe_action,
    format_super_resolution_models,
    infer_sr_model,
    installed_models_context,
    installed_sr_models,
    resolve_install_target,
    validate_action,
)

chat_dispatch = base.chat_dispatch
TOOLS = os.path.join(base.PLUGINS, "openvino_utils", "tools")
real_isfile = os.path.isfile


def bind_devices(ctx, devices):
    """The real DispatchContext device methods on the stand-in context."""
    ctx.config_path_output["supported_devices"] = devices
    ctx.default_device = types.MethodType(chat_dispatch.DispatchContext.default_device, ctx)
    ctx.device_for = types.MethodType(chat_dispatch.DispatchContext.device_for, ctx)


def make_gigagan(weights):
    folder = os.path.join(weights, *GIGAGAN_FOLDER)
    os.makedirs(folder, exist_ok=True)
    for name in ("gigagan.xml", "gigagan.bin"):
        open(os.path.join(folder, name), "w").close()


class GigaGANSchemaTests(unittest.TestCase):
    def test_the_user_can_name_it(self):
        for text in ("upscale this with gigagan", "use giga gan", "upscale with Giga-GAN 4x", "use aura sr", "AuraSR please"):
            self.assertEqual(infer_sr_model(text), "gigagan", text)
        self.assertEqual(infer_sr_model("upscale with esrgan"), "esrgan")
        self.assertIsNone(infer_sr_model("upscale this 2x"))

    def test_it_is_an_allowed_model_for_the_action(self):
        self.assertIn("gigagan", CHAT_SR_MODELS)
        ok, params = validate_action("super_resolution", {"scale": 4, "sr_model": "gigagan"})
        self.assertTrue(ok, params)
        self.assertEqual(params["sr_model"], "gigagan")
        self.assertFalse(validate_action("super_resolution", {"sr_model": "gigagan2"})[0])

    def test_installed_means_both_files_in_its_own_folder(self):
        with tempfile.TemporaryDirectory() as weights:
            self.assertNotIn("gigagan", installed_sr_models(weights))
            folder = os.path.join(weights, *GIGAGAN_FOLDER)
            os.makedirs(folder)
            open(os.path.join(folder, "gigagan.xml"), "w").close()
            self.assertNotIn("gigagan", installed_sr_models(weights))  # .bin missing: a failed conversion
            open(os.path.join(folder, "gigagan.bin"), "w").close()
            self.assertIn("gigagan", installed_sr_models(weights))

    def test_install_target(self):
        for text in ("gigagan", "giga gan", "install gigagan", "fal/AuraSR-v2", "aura sr"):
            kind, found = resolve_install_target(text, [])
            self.assertEqual(kind, "match", text)
            self.assertEqual((found["kind"], found["id"]), ("super_resolution", "gigagan"), text)
        # Not mistaken for an OpenVINO repo to download as is, and nothing else is claimed.
        self.assertNotEqual(resolve_install_target("OpenVINO/foo-ov", [])[1]["kind"], "super_resolution")
        self.assertEqual(resolve_install_target("giga", [])[0], "unknown")

    def test_cards(self):
        install = describe_action("install_model", {"model": "gigagan"})
        self.assertIn("GigaGAN", install)
        self.assertIn("2.4 GB", install)
        self.assertIn("aura-sr", install)
        _ok, four = validate_action("super_resolution", {"scale": 4, "sr_model": "gigagan"})
        _ok, two = validate_action("super_resolution", {"scale": 2, "sr_model": "gigagan"})
        self.assertNotIn("4x, then", describe_action("super_resolution", four))
        self.assertIn("works at 4x", describe_action("super_resolution", two))
        _ok, other = validate_action("super_resolution", {"scale": 2, "sr_model": "esrgan"})
        self.assertNotIn("GigaGAN", describe_action("super_resolution", other))

    def test_model_lists_offer_it_until_it_is_installed(self):
        with tempfile.TemporaryDirectory() as weights:
            self.assertIn("install gigagan", format_super_resolution_models(weights))
            self.assertIn("install gigagan", installed_models_context(weights))
            make_gigagan(weights)
            answer = format_super_resolution_models(weights)
            self.assertIn("- gigagan", answer)
            self.assertIn("always upscales 4x", answer)
            self.assertNotIn("install gigagan", answer)
            self.assertNotIn("install gigagan", installed_models_context(weights))


class GigaGANInstallTests(base.JobTestBase):
    def start(self, process=None, have_aura_sr=True, tool_present=True):
        process = process or base.FakeProcess([None], 0)
        isfile = lambda path: True if str(path).endswith("gigagan_run_ov.py") and tool_present else real_isfile(path)  # noqa: E731
        run = mock.Mock(return_value=types.SimpleNamespace(returncode=0 if have_aura_sr else 1))
        with mock.patch.object(chat_dispatch.os.path, "isfile", isfile), mock.patch.object(
            chat_dispatch.subprocess, "run", run
        ), mock.patch.object(chat_dispatch.subprocess, "Popen", return_value=process) as popen:
            job = self.job("gigagan")
            job.prepare()
            job.work(self.progress.append)
        return job, popen, run

    def test_runs_the_chat_installer_with_fixed_arguments_only(self):
        job, popen, run = self.start()
        command = popen.call_args.args[0]
        self.assertEqual(command[0], "python-venv")
        self.assertTrue(command[1].endswith("gigagan_chat_install.py"))
        self.assertEqual(command[2:4], ["--weights", self.weights])
        self.assertIn("--status-file", command)
        self.assertEqual(len(command), 6)  # nothing the user typed is on the command line
        self.assertEqual(run.call_args.args[0], ["python-venv", "-c", "import aura_sr"])
        self.assertTrue(job.watching)
        self.assertIn("2.4 GB", job.finish())
        self.ensure.assert_not_called()  # it does not go through the model manager

    def test_a_missing_aura_sr_package_is_explained_and_nothing_is_started(self):
        with self.assertRaises(chat_dispatch.ActionError) as caught:
            self.start(have_aura_sr=False)
        text = str(caught.exception)
        self.assertIn("pip install aura-sr", text)
        self.assertIn("python-venv", text)

    def test_a_plugin_without_gigagan_support_is_explained(self):
        with self.assertRaises(chat_dispatch.ActionError) as caught:
            self.start(tool_present=False)
        self.assertIn("no GigaGAN support", str(caught.exception))

    def test_an_installed_model_is_not_downloaded_again(self):
        make_gigagan(self.weights)
        with mock.patch.object(chat_dispatch.subprocess, "Popen") as popen:
            job = self.job("gigagan")
            job.prepare()
            job.work(self.progress.append)
        popen.assert_not_called()
        self.assertFalse(job.watching)
        self.assertIn("already installed", job.finish())

    def test_a_second_request_does_not_start_a_second_installer(self):
        chat_dispatch._sam_installs["gigagan"] = base.FakeProcess([None, None], 0)
        with mock.patch.object(chat_dispatch.subprocess, "Popen") as popen:
            job = self.job("gigagan")
            job.prepare()
            job.work(self.progress.append)
        popen.assert_not_called()
        self.assertIn("already being installed", job.finish())

    def test_watch_reports_progress_then_success_only_when_the_files_exist(self):
        job, _popen, _run = self.start(base.FakeProcess([None, None], 0))
        with open(job.status_path, "w") as f:
            json.dump({"message": "Downloading... (1178 / 2356 MB)", "progress": 0.5}, f)
        posts = []
        make_gigagan(self.weights)
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertIn("50%", posts[0][1])
        self.assertEqual(posts[-1][0], "result")
        self.assertIn("upscale this with gigagan", posts[-1][1])

    def test_exit_zero_without_the_model_files_is_a_failure(self):
        job, _popen, _run = self.start(base.FakeProcess([], 0))
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual(posts[-1][0], "error")

    def test_failure_shows_the_log_tail(self):
        job, _popen, _run = self.start(base.FakeProcess([None], 1))
        with open(job.log_path, "w") as f:
            f.write("Traceback\nOSError: network is unreachable\n")
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual(posts[-1][0], "error")
        self.assertIn("network is unreachable", posts[-1][1])


class GigaGANUpscaleTests(base.JobTestBase):
    def job_for(self, **params):
        ok, cleaned = validate_action("super_resolution", {"scale": 2, "sr_model": "gigagan", **params})
        self.assertTrue(ok, cleaned)
        return chat_dispatch.create_job("super_resolution", cleaned, self.ctx)

    def test_not_installed_means_refuse_and_offer_the_install_never_a_hidden_download(self):
        job = self.job_for()
        with self.assertRaises(chat_dispatch.ActionError) as caught:
            job.prepare()
        self.assertIn("isn't installed", str(caught.exception))
        self.assertIn("install gigagan", str(caught.exception))

    def test_an_installed_model_is_passed_to_the_tool_with_the_scale(self):
        make_gigagan(self.weights)
        job = self.job_for(scale=3)
        self.ctx.image = mock.MagicMock()
        self.ctx.layers = [mock.MagicMock()]
        self.ctx.require_layer = lambda what: None
        bind_devices(self.ctx, ["CPU"])
        with mock.patch.object(chat_dispatch, "save_image", lambda *a, **k: None):
            job.prepare()
        with open(os.path.join(self.tmp.name, "gimp_openvino_run.json")) as f:
            request = json.load(f)
        self.assertEqual((request["model_name"], request["scale"], request["device_name"]), ("gigagan", 3.0, "CPU"))
        self.ctx.work_dir = self.tmp.name
        self.ctx.path = lambda name: os.path.join(self.tmp.name, name)
        job.abort()


class InstallerScriptTests(unittest.TestCase):
    """tools/gigagan_chat_install.py forwards the converter's progress to the status file."""

    def run_script(self, converter, is_converted=False):
        fake = types.ModuleType("gigagan_run_ov")
        fake.convert_model = converter
        fake.is_model_converted = lambda weights: is_converted
        sys.path.insert(0, TOOLS)
        try:
            import gigagan_chat_install as script

            with tempfile.TemporaryDirectory() as tmp:
                status = os.path.join(tmp, "status.json")
                argv = ["gigagan_chat_install.py", "--weights", tmp, "--status-file", status]
                with mock.patch.dict(sys.modules, {"gigagan_run_ov": fake}), mock.patch.object(sys, "argv", argv):
                    code = script.main()
                data = json.load(open(status)) if os.path.exists(status) else None
                return code, data
        finally:
            sys.path.remove(TOOLS)

    def test_progress_is_written_as_json(self):
        seen = []

        def converter(weights, status):
            status("Downloading... (1 / 2 MB)", 0.5)
            seen.append(weights)

        code, data = self.run_script(converter)
        self.assertEqual(code, 0)
        self.assertEqual((data["message"], data["progress"], data["model_name"]), ("Downloading... (1 / 2 MB)", 0.5, "gigagan"))

    def test_a_failure_is_reported_with_its_reason_and_a_nonzero_exit(self):
        def converter(weights, status):
            raise ImportError("GigaGAN needs the aura-sr package")

        code, data = self.run_script(converter)
        self.assertEqual(code, 1)
        self.assertEqual(data["message"], "Failed")
        self.assertIn("aura-sr", data["error"])

    def test_an_installed_model_is_left_alone(self):
        def converter(weights, status):
            raise AssertionError("must not convert again")

        code, _data = self.run_script(converter, is_converted=True)
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
