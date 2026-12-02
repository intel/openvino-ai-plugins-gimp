import io
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import requests
from filelock import FileLock

from gimpopenvino.plugins.openvino_utils.tools.model_install_state import (
    ModelInstallState,
    is_terminal_install_state,
)
from gimpopenvino.plugins.openvino_utils.tools.model_manager import ModelManager
from gimpopenvino.plugins.openvino_utils.tools.optimum_cli_compat import (
    apply_python314_fix,
)
from gimpopenvino.plugins.openvino_utils.tools.model_management_server import (
    run_connection_routine,
)


class ModelInstallLifecycleTests(unittest.TestCase):
    def make_manager(self, weight_path):
        manager = ModelManager.__new__(ModelManager)
        manager.model_install_status = {}
        manager.model_install_status_lock = threading.Lock()
        manager.model_install_error_condition = {}
        manager.install_lock = threading.Lock()
        manager.installable_model_map = {
            "sd_15_portrait": {
                "name": "Stable Diffusion 1.5 Portrait",
                "supported_model_ids": ["sd_1.5_portrait"],
            },
        }
        manager._weight_path = weight_path
        manager._npu_arch = None
        manager.is_model_installed = mock.Mock(return_value=False)
        manager._download_model = mock.Mock(return_value=True)
        return manager

    def test_terminal_states_are_distinct_from_active_states(self):
        for state in (
            ModelInstallState.QUEUED,
            ModelInstallState.PREPARING,
            ModelInstallState.DOWNLOADING,
            ModelInstallState.CONVERTING,
            ModelInstallState.COMPILING,
        ):
            self.assertFalse(is_terminal_install_state(state))

        for state in (
            ModelInstallState.COMPLETED,
            ModelInstallState.FAILED,
            ModelInstallState.CANCELLED,
            ModelInstallState.UNKNOWN,
        ):
            self.assertTrue(is_terminal_install_state(state))

    def test_python314_optimum_fix_wraps_normalized_config_partial(self):
        import sys

        if sys.version_info < (3, 14):
            self.skipTest("The compatibility fix applies only to Python 3.14+")

        from optimum.utils.normalized_config import NormalizedConfig

        apply_python314_fix()

        self.assertIsInstance(NormalizedConfig.with_args(), staticmethod)

    def test_active_install_cannot_be_started_twice(self):
        with tempfile.TemporaryDirectory() as weight_path:
            manager = self.make_manager(weight_path)

            self.assertTrue(manager._begin_install("sd_15_portrait"))
            self.assertFalse(manager._begin_install("sd_15_portrait"))
            self.assertEqual(
                manager.get_install_status("sd_15_portrait")["state"],
                ModelInstallState.QUEUED.value,
            )

    def test_failure_is_exposed_to_model_list(self):
        with tempfile.TemporaryDirectory() as weight_path:
            manager = self.make_manager(weight_path)
            manager._begin_install("sd_15_portrait")
            manager._record_install_error("sd_15_portrait", "Failed", "Details")
            manager._finish_install(
                "sd_15_portrait",
                ModelInstallState.FAILED,
                "Installation failed",
            )

            _, installable_models = manager.get_all_model_details()
            self.assertEqual(installable_models[0]["install_status"], "install_error")

    def test_thread_start_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as weight_path:
            manager = self.make_manager(weight_path)

            with mock.patch(
                "threading.Thread.start",
                side_effect=RuntimeError("cannot start thread"),
            ):
                self.assertFalse(manager.start_install("sd_15_portrait"))

            self.assertEqual(
                manager.get_install_status("sd_15_portrait")["state"],
                ModelInstallState.FAILED.value,
            )
            self.assertIn(
                "cannot start thread",
                manager.get_error_details("sd_15_portrait")[1],
            )

    def test_successful_install_retains_completed_result(self):
        with tempfile.TemporaryDirectory() as weight_path:
            manager = self.make_manager(weight_path)

            self.assertTrue(manager.install_model("sd_15_portrait"))
            self.assertEqual(
                manager.get_install_status("sd_15_portrait"),
                {
                    "state": ModelInstallState.COMPLETED.value,
                    "status": "Installation complete",
                    "percent": 100.0,
                },
            )

    def test_failed_install_is_retryable_and_retains_error_details(self):
        with tempfile.TemporaryDirectory() as weight_path:
            manager = self.make_manager(weight_path)
            manager._download_model.return_value = False

            self.assertFalse(manager.install_model("sd_15_portrait"))
            self.assertEqual(
                manager.get_install_status("sd_15_portrait")["state"],
                ModelInstallState.FAILED.value,
            )
            expected_error = (
                "Model Installation Failed",
                "The model installation routine did not complete successfully.",
            )
            self.assertEqual(manager.get_error_details("sd_15_portrait"), expected_error)

            manager._download_model.return_value = True
            self.assertTrue(manager.install_model("sd_15_portrait"))
            self.assertEqual(
                manager.get_error_details("sd_15_portrait"),
                ("None", "None"),
            )

    def test_install_lock_contention_is_reported_and_retryable(self):
        with tempfile.TemporaryDirectory() as weight_path:
            manager = self.make_manager(weight_path)
            model_id = "sd_15_portrait"
            cache = manager._download_cache(model_id)
            cache.mkdir(parents=True)
            partial = cache / "partial-download"
            partial.touch()

            with FileLock(cache.parent / f"{model_id}.lock", timeout=0):
                self.assertFalse(manager.install_model(model_id))
                status = manager.get_install_status(model_id)
                self.assertEqual(status["state"], ModelInstallState.FAILED.value)
                self.assertEqual(status["status"], "Already installing in another process")
                self.assertEqual(manager.get_error_details(model_id)[0], status["status"])
                manager._download_model.assert_not_called()
                self.assertTrue(partial.is_file())

            self.assertTrue(manager.install_model(model_id))
            self.assertEqual(manager.get_error_details(model_id), ("None", "None"))

    def test_cancelled_install_does_not_start_download(self):
        with tempfile.TemporaryDirectory() as weight_path:
            manager = self.make_manager(weight_path)

            self.assertTrue(manager._begin_install("sd_15_portrait"))
            self.assertTrue(manager.cancel_install("sd_15_portrait"))
            self.assertFalse(manager._run_install("sd_15_portrait"))
            self.assertEqual(
                manager.get_install_status("sd_15_portrait")["state"],
                ModelInstallState.CANCELLED.value,
            )
            manager._download_model.assert_not_called()

    def test_interrupted_download_resumes_without_refetching_completed_files(self):
        install_id = "sd_15_portrait"
        for range_status in (206, 200, 416):
            with self.subTest(range_status=range_status), tempfile.TemporaryDirectory() as weights:
                manager = self.make_manager(weights)
                del manager._download_model  # exercise the actual legacy install
                manager.show_hf_download_tqdm = False
                manager.installable_model_map[install_id].update(repo_id="test/repo", download_exclude_filters=["*.blob"])
                manager.hf_api = mock.Mock()
                manager.hf_api.repo_info.return_value = SimpleNamespace(sha="pinned", siblings=[
                    SimpleNamespace(rfilename=name, size=size)
                    for name, size in (("config.json", 2), ("weights.bin", 7), ("unused.blob", 20))])
                requests_made = []
                offline = False
                retrying = False

                def get(url, headers, **kwargs):
                    nonlocal offline
                    name = url.split("/resolve/pinned/")[1]
                    requests_made.append((name, headers.get("Range")))
                    if offline:
                        raise requests.ConnectionError("interrupted")
                    response = requests.Response()
                    response.status_code = 200
                    if name == "config.json":
                        data = b"{}"
                    elif not retrying:
                        # Short body, followed by network failure on automatic retries.
                        data = b"abc"
                        offline = True
                    elif headers.get("Range") and range_status == 206:
                        response.status_code = range_status
                        response.headers["Content-Range"] = "bytes 3-6/7"
                        data = b"defg"
                    elif headers.get("Range") and range_status == 416:
                        response.status_code = range_status
                        data = b""
                    else:
                        data = b"abcdefg"
                    response.raw = io.BytesIO(data)
                    return response

                with mock.patch("requests.get", side_effect=get):
                    self.assertFalse(manager.install_model(install_id))
                    self.assertEqual(requests_made[:2], [("config.json", None), ("weights.bin", None)])
                    self.assertTrue(requests_made[2:])
                    self.assertEqual(set(requests_made[2:]), {("weights.bin", "bytes=3-")})
                    requests_made.clear()
                    offline = False
                    retrying = True
                    self.assertTrue(manager.install_model(install_id))
                expected = [("weights.bin", "bytes=3-")]
                if range_status == 416:
                    expected.append(("weights.bin", None))
                self.assertEqual(requests_made, expected)
                manager.hf_api.repo_info.assert_called_once()
                self.assertEqual([p.read_bytes() for p in Path(weights).rglob("weights.bin")], [b"abcdefg"])
                self.assertFalse(manager._download_cache(install_id).exists())

    def test_server_sends_complete_error_details(self):
        server_socket, client_socket = socket.socketpair()
        details = "traceback\n" * 1024

        manager = mock.Mock()
        manager.get_error_details.return_value = ("Failed", details)
        server_thread = threading.Thread(
            target=run_connection_routine,
            args=(manager, server_socket),
        )
        server_thread.start()

        with client_socket:
            client_socket.sendall(b"error_details")
            self.assertEqual(client_socket.recv(1024), b"error_details")
            client_socket.sendall(b"model")

            summary = client_socket.recv(1024)
            client_socket.sendall(summary)
            details_length = int(client_socket.recv(1024).decode())
            client_socket.sendall(b"ack")

            received = bytearray()
            while len(received) < details_length:
                received.extend(client_socket.recv(details_length - len(received)))
            client_socket.sendall(b"ack")

        server_thread.join(timeout=1)
        self.assertFalse(server_thread.is_alive())
        self.assertEqual(summary.decode(), "Failed")
        self.assertEqual(received.decode(), details)


if __name__ == "__main__":
    unittest.main()
