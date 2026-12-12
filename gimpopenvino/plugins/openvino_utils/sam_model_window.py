# Copyright(C) 2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Model installer window for the Image Segmentation (SAM) plugin.

Runs in GIMP's Python, which has neither OpenVINO nor OpenCV, so models are
downloaded and converted by tools/sam_ov.py --convert in the plug-ins' Python
environment. Installs run one at a time; the others wait in a queue.
"""
import json
import os
import shutil
import subprocess
import sys
import uuid

import gi
gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk

from model_management_window import ErrorWindow

TOOLS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")
MODEL_FILES = ("encoder.xml", "encoder.bin", "decoder.xml", "decoder.bin")


def load_sam_catalog():
    with open(os.path.join(TOOLS_DIR, "sam_models.json"), "r") as file:
        return json.load(file)


def sam_model_dir(weight_path, model_name):
    return os.path.join(weight_path, "sam-ov", model_name)


def is_sam_model_installed(weight_path, model_name):
    model_dir = sam_model_dir(weight_path, model_name)
    return all(os.path.isfile(os.path.join(model_dir, f)) for f in MODEL_FILES)


def installed_sam_models(weight_path):
    """Installed models as an ordered list of (model name, display name)."""
    return [(name, model["name"]) for name, model in load_sam_catalog().items()
            if is_sam_model_installed(weight_path, name)]


def _remove_file(path):
    """Remove a file if it is there; a leftover status or log file is not worth an error."""
    try:
        os.remove(path)
    except OSError:
        pass


def _format_size(megabytes):
    return f"{megabytes / 1024:.1f} GB" if megabytes >= 1024 else f"{megabytes} MB"


class SamModelDialog(Gtk.Dialog):
    """Non-modal model installer. on_change() is called after a model is installed or removed."""

    def __init__(self, parent, config_path_output, on_change=None, model_in_use=None):
        Gtk.Dialog.__init__(self, title="Image Segmentation Models", transient_for=parent,
                            destroy_with_parent=True)
        self.add_button("_Close", Gtk.ResponseType.CLOSE)
        self.set_default_size(620, -1)
        # The parent dialog runs modally (Gtk.Dialog.run), which would block input to every window
        # in its window group; a separate group keeps both windows usable at the same time.
        self._window_group = Gtk.WindowGroup()
        self._window_group.add_window(self)
        self._on_change = on_change or (lambda: None)

        self._python_path = config_path_output["python_path"]
        self._weight_path = config_path_output["weight_path"]
        self._work_dir = os.path.normpath(os.path.join(self._weight_path, ".."))
        self._catalog = load_sam_catalog()
        self._queue = []
        self._current = None
        self._poll_id = None
        self._model_in_use = model_in_use

        grid = Gtk.Grid(row_spacing=12, column_spacing=20)
        grid.set_border_width(20)
        self.get_content_area().add(grid)

        intro = Gtk.Label(label="Each model is downloaded from Hugging Face and converted to OpenVINO. "
                                "Conversion needs a few minutes and several GB of memory for the larger models.")
        intro.set_line_wrap(True)
        intro.set_max_width_chars(70)
        intro.set_xalign(0.0)
        grid.attach(intro, 0, 0, 3, 1)

        self._rows = {}
        for row, (name, model) in enumerate(self._catalog.items(), start=1):
            name_label = Gtk.Label()
            name_label.set_markup(f"<b>{GLib.markup_escape_text(model['name'])}</b>")
            name_label.set_xalign(0.0)
            size_label = Gtk.Label(label=_format_size(model.get("download_mb", 0)) + " download")
            size_label.set_xalign(0.0)
            size_label.get_style_context().add_class("dim-label")
            action_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            # Wide enough for a progress bar and Cancel button, so the dialog does not resize.
            action_box.set_size_request(400, -1)
            action_box.set_hexpand(True)
            grid.attach(name_label, 0, row, 1, 1)
            grid.attach(size_label, 1, row, 1, 1)
            grid.attach(action_box, 2, row, 1, 1)
            self._rows[name] = {"box": action_box}
            self._show_idle_row(name)

        self.connect("response", self._on_response)
        self.connect("delete-event", self._on_delete_event)
        self.connect("destroy", lambda _w: self._cancel_all())
        self.show_all()

    # Row states

    def _set_row(self, name, *widgets):
        box = self._rows[name]["box"]
        for child in box.get_children():
            box.remove(child)
        for widget in widgets:
            box.pack_end(widget, widget.get_hexpand(), True, 0)
        box.show_all()

    def _show_idle_row(self, name):
        if is_sam_model_installed(self._weight_path, name):
            remove = Gtk.Button(label="Remove")
            remove.connect("clicked", self._on_remove_clicked, name)
            if name == self._model_in_use:
                remove.set_sensitive(False)
                remove.set_tooltip_text("This model is segmenting an image.")
            self._set_row(name, remove, Gtk.Label(label="Installed"))
        else:
            install = Gtk.Button(label="Install")
            install.connect("clicked", self._on_install_clicked, name)
            self._set_row(name, install)

    def _show_progress_row(self, name, text):
        progress = Gtk.ProgressBar(show_text=True)
        progress.set_hexpand(True)
        progress.set_valign(Gtk.Align.CENTER)
        progress.set_text(text)
        cancel = Gtk.Button(label="Cancel")
        cancel.connect("clicked", self._on_cancel_clicked, name)
        self._rows[name]["progress"] = progress
        self._set_row(name, cancel, progress)

    # Installing

    def _on_install_clicked(self, _button, name):
        self._queue.append(name)
        self._show_progress_row(name, "Waiting for the current installation...")
        self._start_next()

    def _start_next(self):
        if self._current is not None or not self._queue:
            return
        name = self._queue.pop(0)
        # Each install's files are named with its own ID, so installs of the same model from two
        # Image Segmentation dialogs do not share them. The converter's process ID would not do:
        # on Windows a virtual environment's python.exe runs Python in a child process.
        install_id = uuid.uuid4().hex[:12]
        status_file = os.path.join(self._work_dir, f"sam_install_{name}_{install_id}.json")
        log_path = os.path.join(self._work_dir, f"sam_install_{name}_{install_id}.log")
        command = [self._python_path, os.path.join(TOOLS_DIR, "sam_ov.py"), "--convert", name, "--force",
                   "--status-file", status_file, "--staging-id", install_id]
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            with open(log_path, "w") as log_file:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log_file,
                                           stderr=subprocess.STDOUT, creationflags=creationflags)
        except OSError as error:
            self._show_idle_row(name)
            self._show_error(name, str(error), "")
            self._start_next()
            return
        self._current = {"name": name, "process": process, "status_file": status_file, "log": log_path,
                         "install_id": install_id}
        self._rows[name]["progress"].set_text("Starting...")
        if self._poll_id is None:
            self._poll_id = GLib.timeout_add(250, self._poll)

    def _poll(self):
        current = self._current
        if current is None:
            self._poll_id = None
            return False
        progress = self._rows[current["name"]]["progress"]
        try:
            with open(current["status_file"], "r") as file:
                status = json.load(file)
        except (OSError, ValueError):
            status = None
        if status:
            progress.set_text(status.get("message") or "")
            if status.get("progress") is None:
                progress.pulse()
            else:
                progress.set_fraction(status["progress"])
        else:
            progress.pulse()

        if current["process"].poll() is None:
            return True

        self._finish(current)
        self._start_next()
        if self._current is None:
            self._poll_id = None
            return False
        return True

    def _finish(self, current):
        name = current["name"]
        self._current = None
        error = None
        try:
            with open(current["status_file"], "r") as file:
                error = json.load(file).get("error")
        except (OSError, ValueError):
            pass
        _remove_file(current["status_file"])
        self._show_idle_row(name)
        if current["process"].returncode == 0 and is_sam_model_installed(self._weight_path, name):
            _remove_file(current["log"])
            self._on_change()
            return
        try:
            with open(current["log"], "r", errors="replace") as file:
                lines = [line.rstrip() for line in file if line.strip()]
        except OSError:
            lines = []
        # Without an error from the converter (it crashed, for example), use the last log line
        # that is not one of its own progress or summary messages.
        messages = [line for line in lines
                    if not line.startswith(("Installing ", "Installed ", "Failed to install:"))]
        summary = error or (messages[-1] if messages else "The installer stopped unexpectedly.")
        self._show_error(name, summary, "\n".join(lines[-60:]) + f"\n\nFull log: {current['log']}")

    def _show_error(self, name, summary, details):
        title = f"Could not install {self._catalog[name]['name']}: {summary}"
        dialog = ErrorWindow(self, GLib.markup_escape_text(title), details)
        dialog.resize(800, 400)  # ErrorWindow is already shown at its own default size
        dialog.connect("response", lambda d, _r: d.destroy())

    def _on_cancel_clicked(self, _button, name):
        if name in self._queue:
            self._queue.remove(name)
        elif self._current and self._current["name"] == name:
            self._stop_current()
        self._show_idle_row(name)

    def _stop_current(self):
        current, self._current = self._current, None
        current["process"].terminate()
        try:
            current["process"].wait(timeout=10)
        except subprocess.TimeoutExpired:
            current["process"].kill()
            current["process"].wait()
        # The converter builds the model in a folder named with the install's ID (see sam_run_ov.staging_dir).
        staging = f"{sam_model_dir(self._weight_path, current['name'])}_tmp_{current['install_id']}"
        shutil.rmtree(staging, ignore_errors=True)
        _remove_file(current["status_file"])
        _remove_file(current["log"])
        self._start_next()

    def _cancel_all(self):
        self._queue.clear()
        if self._current is not None:
            self._stop_current()

    # Removing

    def set_model_in_use(self, name):
        """Prevent removing the model that is segmenting an image (None when segmentation ends)."""
        previous, self._model_in_use = self._model_in_use, name
        for row in {previous, name} - {None}:
            if row in self._rows and not self._is_queued_or_installing(row):
                self._show_idle_row(row)

    def _is_queued_or_installing(self, name):
        return name in self._queue or (self._current is not None and self._current["name"] == name)

    def _on_remove_clicked(self, _button, name):
        confirm = Gtk.MessageDialog(transient_for=self, modal=True, message_type=Gtk.MessageType.QUESTION,
                                    buttons=Gtk.ButtonsType.YES_NO,
                                    text=f"Remove {self._catalog[name]['name']}?")
        confirm.format_secondary_text("You can install it again later.")
        response = confirm.run()
        confirm.destroy()
        # Segmentation can start while the question is open.
        if response == Gtk.ResponseType.YES and name != self._model_in_use:
            shutil.rmtree(sam_model_dir(self._weight_path, name), ignore_errors=True)
            self._show_idle_row(name)
            self._on_change()

    # Closing

    @property
    def busy(self):
        return self._current is not None or bool(self._queue)

    def _on_response(self, _dialog, response):
        # The title-bar close button is handled in _on_delete_event.
        if response != Gtk.ResponseType.DELETE_EVENT:
            self.request_close()

    def _on_delete_event(self, _dialog, _event):
        # Gtk.Dialog destroys itself after a delete event unless the handler returns True,
        # which would stop the installation even if the user chose to keep it.
        self.request_close()
        return True

    def request_close(self):
        """Close the window, asking first if models are being installed. Returns True if it closed."""
        if self.busy:
            confirm = Gtk.MessageDialog(transient_for=self, modal=True, message_type=Gtk.MessageType.QUESTION,
                                        buttons=Gtk.ButtonsType.YES_NO,
                                        text="Cancel the model installation?")
            confirm.format_secondary_text("Installations stop when this window is closed.")
            response = confirm.run()
            confirm.destroy()
            if response != Gtk.ResponseType.YES:
                return False
        self.destroy()
        return True
