#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""Tests for installing models from the chat: the socket client and the install job.

The client runs against a fake model manager that follows the real server's
protocol. The job runs with GIMP stubbed out. Needs no GIMP, OpenVINO or network.

Run: python -m unittest discover -s testcases/AIChat -v
"""
import json
import os
import socket
import sys
import tempfile
import threading
import types
import unittest
from types import SimpleNamespace
from unittest import mock

PLUGINS = os.path.join(os.path.dirname(__file__), "..", "..", "gimpopenvino", "plugins")
sys.path[:0] = [os.path.join(PLUGINS, "ai_chat_ov"), os.path.join(PLUGINS, "openvino_utils")]

# chat_dispatch imports GIMP; only the install job is exercised here.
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

import chat_dispatch  # noqa: E402
from tools import model_install_client as client  # noqa: E402

INSTALLABLE = [
    {"id": "sdxl_turbo_square", "name": "Stable Diffusion XL Turbo [Square] [FP16]", "description": "", "install_status": "not_installed"},
    {"id": "sdxl_base_1.0_square", "name": "Stable Diffusion XL Base 1.0 [Square] [FP16]", "description": "", "install_status": "installed"},
    {"id": "flux_1_schnell_int4", "name": "FLUX.1 Schnell [INT4]", "description": "", "install_status": "not_installed"},
    {"id": "flux_1_fill_dev", "name": "FLUX.1 Fill [Inpainting] [INT4]", "description": "", "install_status": "not_installed"},
]


class FakeManager:
    """Speaks the model management server's protocol (see model_management_server.py) on a free local port."""

    def __init__(self):
        self.installs = {}  # id -> (state, status, percent)
        self.started = []
        self.cancelled = []
        self.errors = {}  # id -> (summary, details)
        self.busy = set()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self):
        self.sock.close()

    def _accept(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        with conn:
            while True:
                data = conn.recv(1024)
                if not data:
                    return
                if data == b"ping":
                    conn.sendall(data)
                elif data == b"get_all_model_details_v2":
                    payload = json.dumps([[], INSTALLABLE]).encode()
                    conn.sendall(len(payload).to_bytes(4, "big") + payload)
                elif data == b"install_model":
                    conn.sendall(data)
                    model_id = conn.recv(1024).decode()
                    if model_id in self.busy:
                        conn.sendall(b"already_installing")
                    else:
                        self.started.append(model_id)
                        conn.sendall(b"started")
                elif data == b"install_status":
                    conn.sendall(data)
                    model_id = conn.recv(1024).decode()
                    state, status, percent = self.installs.get(model_id, ("unknown", "", 0))
                    for part in (state, status, str(percent)):
                        conn.sendall(part.encode())
                        conn.recv(1024)
                elif data == b"error_details":
                    conn.sendall(data)
                    model_id = conn.recv(1024).decode()
                    summary, details = self.errors.get(model_id, ("", ""))
                    conn.sendall(summary.encode())
                    conn.recv(1024)
                    raw = details.encode()
                    conn.sendall(str(len(raw)).encode())
                    conn.recv(1024)
                    conn.sendall(raw)
                    conn.recv(1024)
                elif data == b"install_cancel":
                    conn.sendall(data)
                    model_id = conn.recv(1024).decode()
                    conn.sendall(model_id.encode())
                    self.cancelled.append(model_id)


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.manager = FakeManager()
        patcher = mock.patch.object(client, "PORT", self.manager.port)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.manager.close)

    def test_ping_and_details(self):
        self.assertTrue(client.server_running())
        installed, installable = client.fetch_model_details()
        self.assertEqual(installed, [])
        self.assertEqual([item["id"] for item in installable], [item["id"] for item in INSTALLABLE])

    def test_start_install_and_already_installing(self):
        self.assertTrue(client.start_install("sdxl_turbo_square"))
        self.assertEqual(self.manager.started, ["sdxl_turbo_square"])
        self.manager.busy.add("sdxl_turbo_square")
        self.assertFalse(client.start_install("sdxl_turbo_square"))

    def test_status(self):
        self.manager.installs["m"] = ("downloading", "Downloading model", 42)
        self.assertEqual(client.install_status("m"), {"state": "downloading", "status": "Downloading model", "percent": 42.0})

    def test_error_details_longer_than_one_packet(self):
        self.manager.errors["m"] = ("Download Failed", "line\n" * 5000)
        summary, details = client.error_details("m")
        self.assertEqual(summary, "Download Failed")
        self.assertEqual(len(details), 5 * 5000)

    def test_cancel(self):
        client.cancel_install("m")
        self.assertEqual(self.manager.cancelled, ["m"])

    def test_unreachable_manager_is_a_client_error(self):
        self.manager.close()
        with self.assertRaises(client.InstallClientError):
            client.start_install("m")
        self.assertFalse(client.server_running())


class JobTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.weights = os.path.join(self.tmp.name, "weights")
        os.makedirs(self.weights)
        self.ctx = SimpleNamespace(
            config_path_output={"python_path": "python-venv", "weight_path": self.weights},
            path=lambda name: os.path.join(self.tmp.name, name),
        )
        self.client = mock.MagicMock()
        self.client.InstallClientError = client.InstallClientError
        self.client.STATE_COMPLETED, self.client.STATE_FAILED, self.client.STATE_CANCELLED = (
            client.STATE_COMPLETED, client.STATE_FAILED, client.STATE_CANCELLED,
        )
        self.client.fetch_model_details.return_value = ([], INSTALLABLE)
        self.client.start_install.return_value = True
        self.ensure = mock.MagicMock()
        stub = types.ModuleType("model_management_window")
        stub.ensure_model_management_server = self.ensure
        for patcher in (
            mock.patch.object(chat_dispatch, "install_client", self.client),
            mock.patch.dict(sys.modules, {"model_management_window": stub}),
            mock.patch.object(chat_dispatch.time, "sleep", lambda _s: None),
            mock.patch.dict(chat_dispatch._sam_installs, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.progress = []

    def job(self, text):
        return chat_dispatch.create_job("install_model", {"model": text}, self.ctx)

    def run_work(self, text):
        job = self.job(text)
        job.prepare()
        job.work(self.progress.append)
        return job


class InstallJobTests(JobTestBase):
    def test_image_model_is_started_with_the_managers_own_id(self):
        job = self.run_work("sdxl turbo")
        self.client.start_install.assert_called_once_with("sdxl_turbo_square")
        self.ensure.assert_called_once_with("python-venv")
        self.assertTrue(job.watching)
        self.assertIn("Stable Diffusion XL Turbo", job.finish())

    def test_already_installed_model_is_not_downloaded_again(self):
        job = self.run_work("sdxl base")
        self.client.start_install.assert_not_called()
        self.assertFalse(job.watching)
        self.assertIn("already installed", job.finish())

    def test_already_installing_still_follows_progress(self):
        self.client.start_install.return_value = False
        job = self.run_work("flux schnell")
        self.assertTrue(job.watching)
        self.assertIn("already being installed", job.finish())

    def test_ambiguous_name_lists_the_choices(self):
        with self.assertRaises(chat_dispatch.ActionError) as caught:
            self.run_work("flux")
        text = str(caught.exception)
        self.assertIn("FLUX.1 Schnell", text)
        self.assertIn("FLUX.1 Fill", text)
        self.client.start_install.assert_not_called()

    def test_unknown_name_offers_the_catalog_and_installs_nothing(self):
        with self.assertRaises(chat_dispatch.ActionError) as caught:
            self.run_work("nonexistent thing")
        text = str(caught.exception)
        self.assertIn("couldn't find", text)
        self.assertIn("install OpenVINO/some-model-ov", text)
        self.assertIn("FLUX.1 Schnell", text)
        self.assertNotIn("Stable Diffusion XL Base", text)  # already installed, so not offered
        self.client.start_install.assert_not_called()

    def test_manager_that_will_not_start_is_reported(self):
        self.ensure.side_effect = RuntimeError("Error in Model Management Server startup...")
        with self.assertRaises(chat_dispatch.ActionError):
            self.run_work("sdxl turbo")

    def test_unreachable_manager_is_reported(self):
        self.client.fetch_model_details.side_effect = client.InstallClientError("Could not reach the model manager")
        with self.assertRaises(chat_dispatch.ActionError):
            self.run_work("sdxl turbo")

    def test_watch_reports_progress_in_steps_then_the_result(self):
        job = self.run_work("sdxl turbo")
        self.client.install_status.side_effect = [
            {"state": "downloading", "status": "Downloading", "percent": 3},
            {"state": "downloading", "status": "Downloading", "percent": 7},  # same 10% step: not repeated
            {"state": "downloading", "status": "Downloading", "percent": 55},
            {"state": "converting", "status": "Converting", "percent": 55},
            {"state": "completed", "status": "Done", "percent": 100},
        ]
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        kinds = [kind for kind, _ in posts]
        self.assertEqual(kinds, ["system", "system", "system", "result"])
        self.assertIn("55%", posts[1][1])
        self.assertIn("installed", posts[-1][1])

    def test_watch_reports_a_failure_with_the_managers_details(self):
        job = self.run_work("sdxl turbo")
        self.client.install_status.return_value = {"state": "failed", "status": "", "percent": 10}
        self.client.error_details.return_value = ("Download Failed", "Traceback\n\nOSError: disk full\n")
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual(posts[0][0], "error")
        self.assertIn("Download Failed", posts[0][1])
        self.assertIn("disk full", posts[0][1])

    def test_watch_reports_a_cancel(self):
        job = self.run_work("sdxl turbo")
        self.client.install_status.return_value = {"state": "cancelled", "status": "", "percent": 10}
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual([kind for kind, _ in posts], ["system"])
        self.assertIn("cancelled", posts[0][1])

    def test_watch_gives_up_when_the_manager_disappears(self):
        job = self.run_work("sdxl turbo")
        self.client.install_status.side_effect = client.InstallClientError("gone")
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual([kind for kind, _ in posts], ["error"])
        self.assertEqual(self.client.install_status.call_count, chat_dispatch.INSTALL_LOST_POLLS)


class FakeProcess:
    def __init__(self, polls, returncode):
        self.polls = list(polls)
        self.returncode = returncode

    def poll(self):
        return self.polls.pop(0) if self.polls else self.returncode


class SegmentationInstallTests(JobTestBase):
    def start(self, process):
        with mock.patch.object(chat_dispatch.subprocess, "Popen", return_value=process) as popen:
            job = self.run_work("slimsam")
        return job, popen

    def test_segmentation_model_converts_without_the_manager(self):
        job, popen = self.start(FakeProcess([None], 0))
        self.ensure.assert_not_called()
        command = popen.call_args.args[0]
        self.assertEqual(command[0], "python-venv")
        self.assertTrue(command[1].endswith("sam_ov.py"))
        self.assertEqual(command[2:4], ["--convert", "slimsam-77"])
        self.assertIn("--status-file", command)
        self.assertTrue(job.watching)

    def test_installed_segmentation_model_is_not_converted_again(self):
        with mock.patch.object(chat_dispatch, "installed_seg_models", return_value=["slimsam-77"]), mock.patch.object(
            chat_dispatch.subprocess, "Popen"
        ) as popen:
            job = self.run_work("slimsam")
        popen.assert_not_called()
        self.assertFalse(job.watching)
        self.assertIn("already installed", job.finish())

    def test_a_second_request_does_not_start_a_second_converter(self):
        running = FakeProcess([None, None, None], 0)
        chat_dispatch._sam_installs["slimsam-77"] = running
        with mock.patch.object(chat_dispatch.subprocess, "Popen") as popen:
            job = self.run_work("slimsam")
        popen.assert_not_called()
        self.assertFalse(job.watching)
        self.assertIn("already being installed", job.finish())

    def test_watch_follows_the_status_file_then_checks_the_result(self):
        job, _popen = self.start(FakeProcess([None, None], 0))
        with open(job.status_path, "w") as f:
            json.dump({"message": "Downloading", "progress": 0.5}, f)
        posts = []
        with mock.patch.object(chat_dispatch, "installed_seg_models", return_value=["slimsam-77"]):
            job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertIn("50%", posts[0][1])
        self.assertEqual(posts[-1][0], "result")

    def test_watch_reports_a_failed_conversion_with_the_log_tail(self):
        job, _popen = self.start(FakeProcess([None], 1))
        with open(job.log_path, "w") as f:
            f.write("Traceback\nRuntimeError: no network\n")
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual(posts[-1][0], "error")
        self.assertIn("no network", posts[-1][1])

    def test_zero_exit_without_files_is_still_a_failure(self):
        job, _popen = self.start(FakeProcess([], 0))
        posts = []
        with mock.patch.object(chat_dispatch, "installed_seg_models", return_value=[]):
            job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual(posts[-1][0], "error")


REPO_INFO = {
    "repo": "OpenVINO/foo-ov", "revision": "abc123", "supported": True, "reason": "", "kind": "openvino_image",
    "class_name": "StableDiffusionPipeline", "size_bytes": 1_300_000_000, "size_text": "1.2 GB",
    "license": "apache-2.0", "large": False,
}


class RepoInstallTests(JobTestBase):
    def start(self, text="OpenVINO/foo-ov", inspection=REPO_INFO, process=None):
        process = process or FakeProcess([None], 0)
        job = chat_dispatch.create_job("install_model", {"model": text, "inspect": inspection} if inspection else {"model": text}, self.ctx)
        with mock.patch.object(chat_dispatch.subprocess, "Popen", return_value=process) as popen:
            job.prepare()
            job.work(self.progress.append)
        return job, popen

    def test_repo_installs_the_inspected_revision_without_the_model_manager(self):
        with mock.patch.object(chat_dispatch, "inspect_repo") as inspect:
            job, popen = self.start()
        inspect.assert_not_called()
        self.ensure.assert_not_called()
        command = popen.call_args.args[0]
        self.assertTrue(command[1].endswith("hf_model_install.py"))
        self.assertEqual(command[2:4], ["install", "OpenVINO/foo-ov"])
        self.assertEqual(command[command.index("--revision") + 1], "abc123")
        self.assertEqual(command[command.index("--weights") + 1], self.weights)
        self.assertTrue(job.watching)
        self.assertIn("1.2 GB", job.finish())

    def test_repo_without_an_earlier_inspection_is_inspected_first(self):
        with mock.patch.object(chat_dispatch, "inspect_repo", return_value=REPO_INFO) as inspect:
            job, _popen = self.start(inspection=None)
        inspect.assert_called_once_with(self.ctx.config_path_output, "OpenVINO/foo-ov")
        self.assertTrue(job.watching)

    def test_repo_that_cannot_be_installed_is_refused_with_the_reason(self):
        bad = dict(REPO_INFO, supported=False, reason="This is an original Diffusers checkpoint.")
        with mock.patch.object(chat_dispatch.subprocess, "Popen") as popen:
            with self.assertRaises(chat_dispatch.ActionError) as caught:
                self.start(inspection=bad)
        self.assertIn("Diffusers", str(caught.exception))
        popen.assert_not_called()

    def test_inspection_error_is_shown(self):
        self.assertEqual(chat_dispatch.inspection_problem({"error": "not found"}), "not found")
        self.assertIsNone(chat_dispatch.inspection_problem(REPO_INFO))
        self.assertIn("disk", chat_dispatch.inspection_problem(dict(REPO_INFO, supported=False, reason="Not enough free disk space")))

    def test_a_second_request_does_not_start_a_second_download(self):
        chat_dispatch._sam_installs["OpenVINO/foo-ov"] = FakeProcess([None, None], 0)
        with mock.patch.object(chat_dispatch.subprocess, "Popen") as popen:
            job = chat_dispatch.create_job("install_model", {"model": "OpenVINO/foo-ov", "inspect": REPO_INFO}, self.ctx)
            job.work(self.progress.append)
        popen.assert_not_called()
        self.assertFalse(job.watching)
        self.assertIn("already being installed", job.finish())

    def test_watch_reports_the_folder_it_was_installed_as(self):
        job, _popen = self.start(process=FakeProcess([None], 0))
        folder = os.path.join(self.weights, "stable-diffusion-ov", "foo-ov")
        os.makedirs(folder)
        open(os.path.join(folder, "model_index.json"), "w").close()
        with open(job.log_path, "w") as f:
            f.write("Installed OpenVINO/foo-ov as stable-diffusion-ov/foo-ov\n")
        with open(job.status_path, "w") as f:
            json.dump({"message": "Downloading... (0.50 / 1.00 GiB)", "progress": 0.5}, f)
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual(posts[0][0], "system")
        self.assertIn("50%", posts[0][1])
        self.assertEqual(posts[-1][0], "result")
        self.assertIn("generate a castle with foo-ov", posts[-1][1])

    def test_watch_reports_a_failed_download_with_the_log(self):
        job, _popen = self.start(process=FakeProcess([None], 1))
        with open(job.log_path, "w") as f:
            f.write("Could not reach Hugging Face: timed out\n")
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual(posts[-1][0], "error")
        self.assertIn("timed out", posts[-1][1])

    def test_exit_zero_without_the_model_folder_is_still_a_failure(self):
        job, _popen = self.start(process=FakeProcess([], 0))
        posts = []
        job.watch(lambda kind, text: posts.append((kind, text)))
        self.assertEqual(posts[-1][0], "error")


if __name__ == "__main__":
    unittest.main()
