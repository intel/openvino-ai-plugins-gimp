#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Persistent chat panel for the AI Chat plugin.

Shaped after ModelManagementWindow (a plain Gtk.Window kept alive for the
duration of this plugin invocation, backed by a long-running subprocess it
talks to over a socket) rather than the modal GimpUi.Dialog used by the
Stable Diffusion / Super Resolution / Segmentation plugins - a chat panel
needs to stay open and responsive across many turns, not collect one batch
of parameters and close.
"""
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback

import gi

gi.require_version("Gimp", "3.0")
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, Gimp, GLib, Gtk, Pango

from tools.tools_utils import ChatOptionCache
from tools.llm_model_manager import LLM_PRESETS, get_installed_llms
from tools.model_advice import format_advice, is_hardware_question, kinds_asked, models_named
from tools.docs_help import docs_answer, is_docs_question
from tools.chat_actions_schema import (
    asks_for_uninstalled_models,
    describe_action,
    installed_inpaint_models,
    installed_sd_models,
    installed_seg_models,
    installed_sr_models,
    format_segmentation_models,
    format_super_resolution_models,
    is_models_question,
    is_segmentation_models_question,
    is_super_resolution_models_question,
    names_model_exactly,
    resolve_install_target,
    refresh_local_sd_models,
    resolve_sd_model,
    validate_action,
)
import chat_dispatch
from plugin_utils import open_url
from chat_history import ChatHistory

# A web address in a chat message, without the punctuation that ends a sentence after it.
_URL = re.compile(r"(https?://[^\s<>\"'()\[\]]+[^\s<>\"'()\[\].,;:!?])")

HOST = "127.0.0.1"
HANDSHAKE_PORT = 65441
REQUEST_PORT = 65440
BACKEND_START_TIMEOUT_S = 600
CHAT_TIMEOUT_S = 180
IMAGE_ACTIONS = ("img2img", "inpaint", "super_resolution", "segment")
MAX_MSG_BYTES = 1 << 20
BOTTOM_SLACK_PX = 16  # more than the log's 8px bottom margin, which keeps a pinned log slightly short of its end


def _send_msg(conn, obj):
    payload = json.dumps(obj).encode("utf-8")
    header = str(len(payload)).zfill(10).encode("ascii")
    conn.sendall(header + payload)


def _recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def _recv_msg(conn):
    header = _recv_exact(conn, 10)
    if header is None or not header.isdigit() or int(header) > MAX_MSG_BYTES:
        return None
    payload = _recv_exact(conn, int(header))
    if payload is None:
        return None
    return json.loads(payload.decode("utf-8"))


def chat_server_running():
    """True if an AI Chat server answers at all (without our token it replies 'unauthorized')."""
    try:
        with socket.create_connection((HOST, REQUEST_PORT), timeout=0.5) as s:
            _send_msg(s, {"type": "ping"})
            return _recv_msg(s) is not None
    except (OSError, ValueError):
        return False


class AIChatWindow(Gtk.Window):
    def __init__(self, image, config_path_output):
        Gtk.Window.__init__(self, title="AI Chat")
        self.set_default_size(480, 600)

        self.launch_image_id = image.get_id() if image is not None else None
        self.config_path_output = config_path_output
        self.chat_cache = ChatOptionCache(
            os.path.join(config_path_output["weight_path"], "..", "ai_chat_config.json")
        )
        self.history = ChatHistory(os.path.join(config_path_output["weight_path"], "..", "ai_chat_history.json"))
        self._showing_history = False
        self.server_process = None
        self.token = None
        self.attach_sock = None
        self.backend_ready = False
        self.busy = False
        self.pending_action = None
        self._action_marks = None
        self._action_text = ""
        self._model_notes_shown = set()
        self._last_user_text = ""
        self._seen_image_ids = None  # None until the first refresh, so the launch image is not 'new'

        self.connect("delete-event", self._on_close)
        self.connect("focus-in-event", lambda *_a: self._refresh_images())

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        root.set_border_width(8)
        self.add(root)

        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        title = Gtk.Label(label="<b>AI Chat</b>")
        title.set_use_markup(True)
        title.set_xalign(0)
        new_chat_button = Gtk.Button(label="New chat")
        new_chat_button.connect("clicked", self._on_new_chat_clicked)
        settings_button = Gtk.Button(label="Settings")
        settings_button.connect("clicked", self._on_settings_clicked)
        header.pack_start(title, True, True, 0)
        header.pack_end(settings_button, False, False, 0)
        header.pack_end(new_chat_button, False, False, 0)
        root.pack_start(header, False, False, 0)

        target_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        target_label = Gtk.Label(label="Target image")
        self.image_combo = Gtk.ComboBoxText()
        self.image_combo.connect("changed", self._on_target_changed)
        refresh_button = Gtk.Button(label="Refresh")
        refresh_button.connect("clicked", lambda *_a: self._refresh_images())
        target_row.pack_start(target_label, False, False, 0)
        target_row.pack_start(self.image_combo, True, True, 0)
        target_row.pack_start(refresh_button, False, False, 0)
        root.pack_start(target_row, False, False, 0)

        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        scroller.set_vexpand(True)
        self.log_view = Gtk.TextView()
        self.log_view.set_editable(False)
        self.log_view.set_wrap_mode(Gtk.WrapMode.WORD)
        self.log_view.set_cursor_visible(False)
        self.log_view.set_left_margin(8)
        self.log_view.set_right_margin(8)
        self.log_view.set_bottom_margin(8)
        self.log_buffer = self.log_view.get_buffer()
        self._create_log_tags()
        self.log_view.connect("button-release-event", self._on_log_clicked)
        self.log_view.connect("motion-notify-event", self._on_log_motion)
        self._over_link = False
        scroller.add(self.log_view)
        self._stick_to_bottom = True
        self._log_adjustment = scroller.get_vadjustment()
        self._log_adjustment.connect("value-changed", self._on_log_scrolled)
        self._log_adjustment.connect("changed", self._on_log_range_changed)
        root.pack_start(scroller, True, True, 0)

        self.pending_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.pending_label = Gtk.Label(label="Run this action?")
        self.pending_label.set_xalign(0)
        self.pending_label.set_line_wrap(True)
        confirm_button = Gtk.Button(label="Confirm")
        confirm_button.connect("clicked", self._on_confirm_clicked)
        cancel_button = Gtk.Button(label="Cancel")
        cancel_button.connect("clicked", self._on_cancel_clicked)
        self.pending_box.pack_start(self.pending_label, True, True, 0)
        self.pending_box.pack_start(confirm_button, False, False, 0)
        self.pending_box.pack_start(cancel_button, False, False, 0)
        root.pack_start(self.pending_box, False, False, 0)
        self.pending_box.set_no_show_all(True)
        self.pending_box.hide()

        self.status_label = Gtk.Label(label="")
        self.status_label.set_xalign(0)
        self.status_label.set_line_wrap(True)
        root.pack_start(self.status_label, False, False, 0)

        input_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.entry = Gtk.Entry()
        self.entry.set_placeholder_text("Ask for something, e.g. 'generate a blue car'...")
        self.entry.connect("activate", self._on_send_clicked)
        self.entry.connect("key-press-event", self._on_entry_key_press)
        self.entry.connect("changed", self._on_entry_changed)
        self.send_button = Gtk.Button(label="Send")
        self.send_button.connect("clicked", self._on_send_clicked)
        input_row.pack_start(self.entry, True, True, 0)
        input_row.pack_start(self.send_button, False, False, 0)
        root.pack_start(input_row, False, False, 0)

        self.show_all()
        self.pending_box.hide()
        self._refresh_images()

        self._log("system", "Welcome! Configure a backend in Settings, then start chatting.")
        self._maybe_autostart_backend()

    # ------------------------------------------------------------------ UI helpers
    def _create_log_tags(self):
        buf = self.log_buffer
        grey, red = "#8a8a8a", "#e5484d"
        buf.create_tag("head", weight=Pango.Weight.BOLD, pixels_above_lines=12)
        buf.create_tag("head_user", foreground="#3b82f6")
        buf.create_tag("head_assistant", foreground="#a371f7")
        buf.create_tag("time", foreground=grey, scale=0.8)
        buf.create_tag("body", left_margin=14, pixels_above_lines=2, pixels_inside_wrap=2)
        buf.create_tag("sys", foreground=grey, style=Pango.Style.ITALIC, scale=0.9, pixels_above_lines=8)
        buf.create_tag("note", foreground=grey, scale=0.9, left_margin=14, pixels_above_lines=2)
        buf.create_tag("err", foreground=red, pixels_above_lines=8)
        buf.create_tag("err_nested", foreground=red, left_margin=14, pixels_above_lines=2)
        buf.create_tag("detail", foreground=grey, scale=0.85, left_margin=14, pixels_above_lines=2)
        buf.create_tag("act", pixels_above_lines=10)
        buf.create_tag("link", foreground="#3b82f6", underline=Pango.Underline.SINGLE)
        for status, colour in (
            ("proposed", "#d29922"),
            ("running", "#17a2b8"),
            ("done", "#2ea043"),
            ("failed", red),
            ("cancelled", grey),
        ):
            buf.create_tag(f"st_{status}", foreground=colour, weight=Pango.Weight.BOLD)
        self._end_mark = buf.create_mark("end", buf.get_end_iter(), False)

    def _append(self, text, *tags):
        buf = self.log_buffer
        # Web addresses become links: the "link" tag marks them, and a click opens the text it covers.
        for i, part in enumerate(_URL.split(text)):
            if not part:
                continue
            part_tags = tags + ("link",) if i % 2 else tags
            if part_tags:
                buf.insert_with_tags_by_name(buf.get_end_iter(), part, *part_tags)
            else:
                buf.insert(buf.get_end_iter(), part)

    def _link_at(self, x, y):
        """The web address under window position (x, y) in the chat log, or None."""
        bx, by = self.log_view.window_to_buffer_coords(Gtk.TextWindowType.WIDGET, int(x), int(y))
        found = self.log_view.get_iter_at_location(bx, by)
        it = found[1] if isinstance(found, tuple) else found
        if not found or it is None:
            return None
        tag = self.log_buffer.get_tag_table().lookup("link")
        if not it.has_tag(tag):
            return None
        start, end = it.copy(), it.copy()
        if not start.starts_tag(tag):
            start.backward_to_tag_toggle(tag)
        if not end.ends_tag(tag):
            end.forward_to_tag_toggle(tag)
        return self.log_buffer.get_text(start, end, False)

    def _on_log_clicked(self, _view, event):
        if event.button != 1 or self.log_buffer.get_has_selection():
            return False  # a drag that selected text is not a click on the link
        url = self._link_at(event.x, event.y)
        if url:
            open_url(url, self)
            return True
        return False

    def _on_log_motion(self, view, event):
        over = self._link_at(event.x, event.y) is not None
        if over != self._over_link:
            self._over_link = over
            cursor = Gdk.Cursor.new_from_name(view.get_display(), "pointer" if over else "text")
            view.get_window(Gtk.TextWindowType.TEXT).set_cursor(cursor)
        return False

    def _scroll_to_end(self):
        # Text layout is validated lazily, so the range can still grow; staying pinned makes the next range change follow it.
        self._stick_to_bottom = True
        adjustment = self._log_adjustment
        adjustment.set_value(adjustment.get_upper() - adjustment.get_page_size())
        return False

    def _on_log_scrolled(self, adjustment):
        at_bottom = adjustment.get_value() >= adjustment.get_upper() - adjustment.get_page_size() - BOTTOM_SLACK_PX
        self._stick_to_bottom = at_bottom

    def _on_log_range_changed(self, adjustment):
        # The confirm card shrinks the log area without scrolling it, which would hide the last line.
        if self._stick_to_bottom:
            adjustment.set_value(adjustment.get_upper() - adjustment.get_page_size())

    def _log(self, role, text, nested=False):
        """Append an entry. Roles: user, assistant, system, note, result, error."""
        if role in ("user", "assistant"):
            self._append("You" if role == "user" else "Assistant", "head", f"head_{role}")
            self._append("  " + time.strftime("%H:%M"), "time")
            self._append("\n")
            self._append(text + "\n", "body")
        elif role == "error":
            first, _sep, rest = text.partition("\n")
            self._append(first + "\n", "err_nested" if nested else "err")
            if rest.strip():
                self._append(rest.strip() + "\n", "detail")
        elif role == "result":
            self._append(text + "\n", "body")
        elif role == "note":
            self._append(text + "\n", "note")
        else:
            self._append(text + "\n", "sys")
        GLib.idle_add(self._scroll_to_end)

    def _action_line(self, status, text=None):
        """Create or update the one log line that tracks the current action."""
        if text is not None:
            self._action_text = text
        buf = self.log_buffer
        segments = [
            (status.capitalize(), ("act", f"st_{status}")),
            ("  " + self._action_text, ("act",)),
        ]
        created = self._action_marks is None
        if created:
            start = buf.create_mark(None, buf.get_end_iter(), True)
            end = buf.create_mark(None, buf.get_end_iter(), True)
            self._action_marks = (start, end)
        else:
            start, end = self._action_marks
            buf.delete(buf.get_iter_at_mark(start), buf.get_iter_at_mark(end))
        offset = buf.get_iter_at_mark(start).get_offset()
        for chunk, tags in segments:
            buf.insert_with_tags_by_name(buf.get_iter_at_offset(offset), chunk, *tags)
            offset += len(chunk)
        buf.move_mark(end, buf.get_iter_at_offset(offset))
        if created:
            buf.insert(buf.get_end_iter(), "\n")
        GLib.idle_add(self._scroll_to_end)

    def _close_action(self):
        if self._action_marks is not None:
            for mark in self._action_marks:
                self.log_buffer.delete_mark(mark)
            self._action_marks = None

    def _set_status(self, text):
        self.status_label.set_text(text)

    def _set_busy(self, busy, status=""):
        self.busy = busy
        self.send_button.set_sensitive(not busy)
        self.pending_box.set_sensitive(not busy)
        self._set_status(status)

    def _set_pending(self, action, params):
        self.pending_action = {"action": action, "params": params}
        self._update_pending_label()
        self.pending_box.set_no_show_all(False)
        self.pending_box.show_all()

    def _card_text(self, action, params, image_name):
        text = describe_action(action, params)
        if action in IMAGE_ACTIONS:
            text += f" on {image_name}" if image_name else " - no target image selected"
        return text

    def _update_pending_label(self):
        if self.pending_action:
            text = self._card_text(
                self.pending_action["action"], self.pending_action["params"], self.image_combo.get_active_text()
            )
            self._action_line("proposed", text)

    def _on_target_changed(self, *_args):
        # The card names the target, so keep it current if the user picks another image.
        self._update_pending_label()

    def _clear_pending(self):
        self.pending_action = None
        self.pending_box.hide()

    # ------------------------------------------------------------------ target image
    def _refresh_images(self):
        current = self.image_combo.get_active_id()
        self.image_combo.remove_all()
        images = Gimp.get_images()
        for img in images:
            self.image_combo.append(str(img.get_id()), f"[{img.get_id()}] {img.get_name() or 'Untitled'}")
        # The newest image wins (a Chat result or one the user opened); picking another in the list overrides it.
        ids = {img.get_id() for img in images}
        appeared = ids - self._seen_image_ids if self._seen_image_ids is not None else set()
        self._seen_image_ids = ids
        if appeared:
            newest = max(appeared)
            if self.image_combo.set_active_id(str(newest)):
                name = next((img.get_name() for img in images if img.get_id() == newest), None)
                self._log("system", f"Target image is now [{newest}] {name or 'Untitled'}.")
                return False
        for candidate in (current, str(self.launch_image_id) if self.launch_image_id is not None else None):
            if candidate and self.image_combo.set_active_id(candidate):
                return False
        if images:
            self.image_combo.set_active(0)
        return False

    def _target_image(self):
        """Resolve the target at confirm time - the panel outlives any one image."""
        self._refresh_images()
        image_id = self.image_combo.get_active_id()
        if image_id is None:
            return None, []
        image = Gimp.Image.get_by_id(int(image_id))
        if image is None or not image.is_valid():
            return None, []
        layers = list(image.get_selected_layers()) or list(image.get_layers())[:1]
        return image, layers

    # ------------------------------------------------------------------ backend lifecycle
    def _claude_api_key(self):
        return self.chat_cache.get("claude_api_key") or os.environ.get("ANTHROPIC_API_KEY", "")

    def _maybe_autostart_backend(self):
        backend = self.chat_cache.get("backend")
        if backend == "local" and self.chat_cache.get("llm_model_dir"):
            self._start_backend()
        elif backend == "claude" and self._claude_api_key():
            self._start_backend()

    def _start_backend(self):
        self._stop_backend()
        backend = self.chat_cache.get("backend")
        python_path = self.config_path_output["python_path"]
        server_path = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils", "tools", "ai_chat_ov_server.py"
        )
        token = secrets.token_hex(32)
        env = dict(os.environ)
        env.pop("ANTHROPIC_API_KEY", None)
        env["GIMP_OV_CHAT_TOKEN"] = token
        env["GIMP_OV_WEIGHT_PATH"] = self.config_path_output["weight_path"]

        if backend == "local":
            model_dir = self.chat_cache.get("llm_model_dir")
            if not model_dir:
                self._log("system", "No local chat model installed yet. Open Settings to install one.")
                return
            args = [python_path, server_path, "local", model_dir, self.chat_cache.get("llm_device") or "CPU"]
        elif backend == "claude":
            api_key = self._claude_api_key()
            if not api_key:
                self._log("system", "No Claude API key set. Add one in Settings or set ANTHROPIC_API_KEY.")
                return
            env["ANTHROPIC_API_KEY"] = api_key
            args = [python_path, server_path, "claude"]
            if self.chat_cache.get("claude_model"):
                args.append(self.chat_cache.get("claude_model"))
        else:
            return

        # Listen before spawning, otherwise a fast server can report Ready to nobody.
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((HOST, HANDSHAKE_PORT))
            listener.listen()
            listener.settimeout(2)
            creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            proc = subprocess.Popen(args, env=env, creationflags=creationflags, close_fds=True)
        except OSError as e:
            listener.close()
            self._log("error", f"Could not start the chat backend: {e}")
            return

        self.server_process = proc
        self.token = token
        self._set_status(f"Starting {backend} chat backend...")
        threading.Thread(target=self._wait_for_backend, args=(listener, proc, token), daemon=True).start()

    def _wait_for_backend(self, listener, proc, token):
        deadline = time.monotonic() + BACKEND_START_TIMEOUT_S
        try:
            with listener:
                while True:
                    try:
                        conn, _addr = listener.accept()
                        break
                    except socket.timeout:
                        if proc.poll() is not None:
                            raise RuntimeError(f"the chat server exited (code {proc.returncode})")
                        if time.monotonic() > deadline:
                            proc.kill()
                            raise RuntimeError("timed out waiting for the chat server")
                with conn:
                    conn.recv(16)
            # The server exits when this connection closes, so it can't outlive this window.
            attach = socket.create_connection((HOST, REQUEST_PORT), timeout=10)
            _send_msg(attach, {"type": "attach", "token": token})
            reply = _recv_msg(attach) or {}
            attach.settimeout(None)
        except Exception as e:
            GLib.idle_add(self._on_backend_failed, token, f"Chat backend failed to start: {e}")
            return
        GLib.idle_add(self._on_backend_attached, token, attach, reply)

    def _on_backend_failed(self, token, message):
        if token == self.token:
            self._set_status("")
            self._log("error", message)
            self._stop_backend()
        return False

    def _on_backend_attached(self, token, attach, reply):
        if token != self.token:
            attach.close()
            return False
        self.attach_sock = attach
        self._set_status("")
        if reply.get("type") != "attached" or not reply.get("backend_ok"):
            self._log("error", reply.get("init_error") or reply.get("text") or "Chat backend failed to start.")
            self._stop_backend()
            return False
        self.backend_ready = True
        self._log("system", f"{self.chat_cache.get('backend').capitalize()} chat backend ready.")
        return False

    def _stop_backend(self):
        token, attach, proc = self.token, self.attach_sock, self.server_process
        self.token = self.attach_sock = self.server_process = None
        self.backend_ready = False
        if self.pending_action:
            self._action_line("cancelled")
            self._close_action()
        self._clear_pending()
        if token:
            try:
                with socket.create_connection((HOST, REQUEST_PORT), timeout=1) as s:
                    _send_msg(s, {"type": "kill", "token": token})
            except OSError:
                pass
        if attach is not None:
            attach.close()
        if proc is not None:
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _on_close(self, *_args):
        self._stop_backend()
        return False

    def _request(self, msg, timeout=CHAT_TIMEOUT_S):
        token = self.token
        if not token:
            raise RuntimeError("no chat backend is running")
        with socket.create_connection((HOST, REQUEST_PORT), timeout=timeout) as s:
            _send_msg(s, dict(msg, token=token))
            reply = _recv_msg(s)
        if reply is None:
            raise RuntimeError("no response from chat backend")
        return reply

    def _report_action_result(self, text, is_error):
        # Claude requires the outcome of each proposed tool call before the next user turn. The call's id is taken
        # now, so a later proposal can't be given this outcome; the next chat request waits for these to be sent.
        tool_use_id = getattr(self, "_tool_use_id", None)

        def worker():
            try:
                self._request(
                    {"type": "action_result", "text": text, "is_error": is_error, "tool_use_id": tool_use_id}, timeout=10
                )
            except Exception:
                pass

        thread = threading.Thread(target=worker, daemon=True)
        self._result_threads = [t for t in getattr(self, "_result_threads", []) if t.is_alive()] + [thread]
        thread.start()

    # ------------------------------------------------------------------ input history
    def _on_entry_key_press(self, _entry, event):
        """Up and Down step through earlier messages, as in a shell."""
        if event.state & (Gdk.ModifierType.CONTROL_MASK | Gdk.ModifierType.MOD1_MASK | Gdk.ModifierType.SHIFT_MASK):
            return False
        if event.keyval in (Gdk.KEY_Up, Gdk.KEY_KP_Up):
            text = self.history.previous(self.entry.get_text())
        elif event.keyval in (Gdk.KEY_Down, Gdk.KEY_KP_Down):
            text = self.history.next()
        else:
            return False
        if text is not None:
            self._showing_history = True
            self.entry.set_text(text)
            self._showing_history = False
            self.entry.set_position(-1)
        return True  # also keeps Up and Down from moving the focus out of the entry

    def _on_entry_changed(self, _entry):
        if not self._showing_history:
            # Editing a recalled message makes it a new draft; Up starts again from the newest message.
            self.history.reset()

    # ------------------------------------------------------------------ chat flow
    def _on_send_clicked(self, *_args):
        text = self.entry.get_text().strip()
        if not text or self.busy:
            return
        hardware_question = is_hardware_question(text)
        sr_models = not hardware_question and is_super_resolution_models_question(text)
        seg_models = not hardware_question and is_segmentation_models_question(text)
        models_question = is_models_question(text)
        # A how-to question is answered from the plug-ins' documentation when it covers it, else by the chat model.
        docs_reply = None
        if not (hardware_question or sr_models or seg_models or models_question) and is_docs_question(text):
            try:
                docs_reply = docs_answer(text)
            except Exception as e:
                print(f"AI Chat: could not search the documentation: {e}")
        answer_here = hardware_question or sr_models or seg_models or models_question or docs_reply
        if not answer_here and not self.backend_ready:
            self._log("system", "No chat backend is running yet. Configure one in Settings.")
            return
        if self.pending_action:
            self._action_line("cancelled")
            self._close_action()
            self._clear_pending()
            self._report_action_result("The user sent a new message instead of running this action.", False)
        self.history.add(text)
        self.entry.set_text("")
        self._log("user", text)
        self._last_user_text = text
        if hardware_question:
            self._answer_hardware_question(text)
            return
        if sr_models:
            self._log("assistant", format_super_resolution_models(self.config_path_output["weight_path"]))
            return
        if seg_models:
            self._log("assistant", format_segmentation_models(self.config_path_output["weight_path"]))
            return
        if docs_reply:
            self._log("assistant", docs_reply)
            return
        if answer_here:
            # Answered from the installed-model list; a small local LLM gets this wrong.
            self._log("assistant", chat_dispatch.installed_models_reply(
                self.config_path_output, uninstalled_only=asks_for_uninstalled_models(text)
            ))
            return
        self._set_busy(True, "Thinking...")

        def worker():
            for earlier in list(getattr(self, "_result_threads", [])):
                earlier.join(timeout=10)  # the previous action's outcome goes first
            try:
                result = self._request({"type": "chat", "text": text})
            except Exception as e:
                result = {"type": "error", "text": f"Error talking to chat backend: {e}"}
            GLib.idle_add(self._on_chat_result, result)

        threading.Thread(target=worker, daemon=True).start()

    def _answer_hardware_question(self, text):
        """'Which models suit my PC?': matches the models' needs against this computer, without the LLM."""
        self._set_busy(True, "Checking this computer's hardware...")
        weight_path = self.config_path_output["weight_path"]

        def worker():
            try:
                hardware = self._detect_hardware()
                installed = (
                    installed_sd_models(weight_path) + installed_inpaint_models(weight_path)
                    + installed_sr_models(weight_path) + installed_seg_models(weight_path)
                    + [m["id"] for m in get_installed_llms(weight_path)]
                )
                role, answer = "assistant", format_advice(
                    hardware, installed, model_ids=models_named(text), kinds=kinds_asked(text)
                )
            except Exception as e:
                role, answer = "error", f"Could not check this computer's hardware: {e}"

            def show():
                self._set_busy(False)
                self._log(role, answer)
                return False

            GLib.idle_add(show)

        threading.Thread(target=worker, daemon=True).start()

    def _detect_hardware(self):
        """This computer's hardware, read once per chat window. OpenVINO isn't available in GIMP's Python, so the
        plug-ins' own Python reads it."""
        if getattr(self, "_hardware", None) is None:
            script = os.path.join(
                os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils", "tools", "model_advice.py"
            )
            proc = subprocess.run(
                [self.config_path_output["python_path"], script],
                capture_output=True, text=True, timeout=120,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            try:
                hardware = json.loads(proc.stdout.strip().splitlines()[-1])
            except (IndexError, ValueError):
                raise RuntimeError((proc.stderr or proc.stdout).strip()[-500:] or f"exit code {proc.returncode}")
            if "error" in hardware:
                raise RuntimeError(hardware["error"])
            self._hardware = hardware
        return self._hardware

    def _on_chat_result(self, result):
        self._set_busy(False)
        rtype = result.get("type")
        self._tool_use_id = result.get("tool_use_id") if rtype == "action" else None
        if rtype == "reply":
            self._log("assistant", result.get("text", ""))
        elif rtype == "action":
            if result.get("text"):
                self._log("assistant", result["text"])
            action = result.get("action")
            refresh_local_sd_models(self.config_path_output["weight_path"])
            ok, cleaned = validate_action(action, result.get("params") or {})
            if not ok:
                if "'prompt'" in cleaned and "longer than" in cleaned:
                    self._log("error", f"Your prompt is too long: {cleaned} Shorten it and try again.")
                    self._report_action_result(f"Invalid action parameters: {cleaned}", True)
                    return False
                hint = " Tell me what to draw, e.g. 'generate a green car'." if "'prompt'" in cleaned else ""
                self._log("error", f"The assistant proposed an invalid action: {cleaned}{hint}")
                self._report_action_result(f"Invalid action parameters: {cleaned}", True)
                return False
            repo = None
            if action == "install_model":
                # The shared resolver decides: 'fal/AuraSR-v2' looks like a repo id but is GigaGAN's own install.
                kind, target = resolve_install_target(cleaned.get("model"), [])
                repo = target["id"] if kind == "match" and target["kind"] == "hf_repo" else None
            if repo:
                self._inspect_then_propose(action, cleaned, repo)
                return False
            error, model_note = (None, None) if action == "install_model" else self._resolve_requested_model(cleaned)
            if error:
                self._log("error", error)
                self._report_action_result(error, True)
                return False
            self._set_pending(action, cleaned)
            if model_note:
                self._log("note", model_note)
            for note in result.get("notes", []):
                self._log("note", note)
        else:
            self._log("error", result.get("text") or "Unknown response from chat backend.")
        return False

    def _inspect_then_propose(self, action, params, repo):
        """Look the Hugging Face repo up first, so the card shows its real size and licence (or why it can't be used)."""
        self._set_busy(True, f"Checking {repo} on Hugging Face...")

        def worker():
            info, error = None, None
            try:
                info = chat_dispatch.inspect_repo(self.config_path_output, repo)
            except chat_dispatch.ActionError as e:
                error = str(e)
            except Exception as e:
                traceback.print_exc()
                error = f"{type(e).__name__}: {e}"
            GLib.idle_add(self._on_repo_inspected, action, params, info, error)

        threading.Thread(target=worker, daemon=True).start()

    def _on_repo_inspected(self, action, params, info, error):
        self._set_busy(False)
        problem = error or chat_dispatch.inspection_problem(info)
        if problem:
            self._log("error", problem)
            self._report_action_result(problem, True)
            return False
        self._set_pending(action, dict(params, inspect=info))
        return False

    def _resolve_requested_model(self, params):
        """Swap a requested SD model for the installed one that will run; returns (error, note)."""
        requested = params.get("model")
        if not requested:
            return None, None
        installed = installed_sd_models(self.config_path_output["weight_path"])
        model, note = resolve_sd_model(requested, installed)
        if model is None:
            return note, None
        params["model"] = model
        if model != requested and (requested, model) not in self._model_notes_shown:
            # The requested model can carry over between requests; say this once, not every time.
            self._model_notes_shown.add((requested, model))
            if names_model_exactly(requested, self._last_user_text):
                return None, note.strip(" ()")
        return None, None

    def _on_confirm_clicked(self, *_args):
        if not self.pending_action or self.busy:
            return
        action = self.pending_action["action"]
        params = self.pending_action["params"]
        self._clear_pending()

        image, layers = self._target_image()
        ctx = chat_dispatch.DispatchContext(image, layers, self.config_path_output, self.chat_cache)
        try:
            job = chat_dispatch.create_job(action, params, ctx)
            job.prepare()
        except chat_dispatch.ActionError as e:
            self._finish_action(False, str(e))
            return
        except Exception as e:
            traceback.print_exc()
            self._finish_action(False, f"{type(e).__name__}: {e}")
            return

        name = f"[{image.get_id()}] {image.get_name() or 'Untitled'}" if image else None
        self._action_line("running", self._card_text(action, params, name))
        self._set_busy(True, "Working...")

        def worker():
            error = None
            try:
                job.work(lambda msg: GLib.idle_add(self._set_status, msg))
            except chat_dispatch.ActionError as e:
                error = str(e)
            except Exception as e:
                traceback.print_exc()
                error = f"{type(e).__name__}: {e}"
            GLib.idle_add(self._on_job_worked, job, error)

        threading.Thread(target=worker, daemon=True).start()

    def _on_job_worked(self, job, error):
        if error is None:
            try:
                ok, message = True, job.finish()
            except chat_dispatch.ActionError as e:
                ok, message = False, str(e)
            except Exception as e:
                traceback.print_exc()
                ok, message = False, f"{type(e).__name__}: {e}"
        else:
            job.abort()
            ok, message = False, error
        self._set_busy(False)
        self._finish_action(ok, message)
        self._refresh_images()  # a result opened as a new image becomes the target
        if ok and getattr(job, "watching", False):
            self._start_watch(job)
        return False

    def _start_watch(self, job):
        """Follow a long-running job (a model download) without keeping the chat busy."""
        def post(kind, text):
            GLib.idle_add(self._log, kind, text)

        def worker():
            try:
                job.watch(post)
            except Exception as e:
                traceback.print_exc()
                post("error", f"Lost track of the install: {type(e).__name__}: {e}")

        threading.Thread(target=worker, daemon=True).start()

    def _finish_action(self, ok, message):
        self._action_line("done" if ok else "failed")
        self._close_action()
        self._log("result" if ok else "error", message, nested=True)
        self._report_action_result(message, not ok)

    def _on_cancel_clicked(self, *_args):
        if self.busy:
            return
        self._clear_pending()
        self._action_line("cancelled")
        self._close_action()
        self._report_action_result("The user cancelled this action.", False)

    def _on_new_chat_clicked(self, *_args):
        if self.busy:
            return
        self._clear_pending()
        self.log_buffer.set_text("")
        self._close_action()
        self._model_notes_shown.clear()
        self._log("system", "Started a new conversation.")
        if self.backend_ready:
            def worker():
                try:
                    self._request({"type": "reset"}, timeout=10)
                except Exception as e:
                    GLib.idle_add(self._log, "error", f"Could not reset the conversation: {e}")

            threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------ settings
    def _on_settings_clicked(self, *_args):
        dialog = Gtk.Dialog(title="AI Chat Settings", transient_for=self, modal=True)
        dialog.add_button("_Cancel", Gtk.ResponseType.CANCEL)
        dialog.add_button("_Save", Gtk.ResponseType.OK)
        box = dialog.get_content_area()
        box.set_border_width(10)

        grid = Gtk.Grid(row_spacing=8, column_spacing=8)
        box.add(grid)

        backend_label = Gtk.Label(label="Backend")
        backend_combo = Gtk.ComboBoxText()
        backend_combo.append("local", "Local (OpenVINO GenAI)")
        backend_combo.append("claude", "Claude (API key)")
        backend_combo.set_active_id(self.chat_cache.get("backend", "local"))
        grid.attach(backend_label, 0, 0, 1, 1)
        grid.attach(backend_combo, 1, 0, 2, 1)

        # -- local backend widgets
        model_label = Gtk.Label(label="Local model")
        model_combo = Gtk.ComboBoxText()
        installed = get_installed_llms(self.config_path_output["weight_path"])
        installed_ids = {m["id"] for m in installed}
        for m in installed:
            model_combo.append(m["id"], m["name"])
        for preset_id, preset in LLM_PRESETS.items():
            if preset_id not in installed_ids:
                model_combo.append(preset_id, preset["name"] + " (not installed)")
        current_model = self.chat_cache.get("llm_model_dir")
        current_model_id = None
        for m in installed:
            if m["path"] == current_model:
                current_model_id = m["id"]
        if current_model_id:
            model_combo.set_active_id(current_model_id)
        elif installed:
            model_combo.set_active_id(installed[0]["id"])

        install_button = Gtk.Button(label="Install selected model")
        installing = {"id": None}  # the model being downloaded, if any

        def update_install_button(*_args):
            # The button only offers to install a model that isn't installed; installing again would download it again.
            model_id = model_combo.get_active_id()
            if installing["id"] is not None:
                install_button.set_label("Installing...")
                install_button.set_sensitive(False)
            elif model_id in installed_ids:
                install_button.set_label("Installed")
                install_button.set_sensitive(False)
            else:
                install_button.set_label("Install selected model")
                install_button.set_sensitive(model_id is not None)

        def mark_installed(model_id):
            installed_ids.add(model_id)
            # Drop '(not installed)' from the model's entry, keeping its place and the selection.
            active = model_combo.get_active_id()
            entries = [(m["id"], m["name"]) for m in installed] + [
                (pid, preset["name"] if pid in installed_ids else preset["name"] + " (not installed)")
                for pid, preset in LLM_PRESETS.items()
                if pid not in {m["id"] for m in installed}
            ]
            model_combo.remove_all()
            for entry_id, name in entries:
                model_combo.append(entry_id, name)
            model_combo.set_active_id(active)

        model_combo.connect("changed", update_install_button)
        device_label = Gtk.Label(label="Device")
        device_combo = Gtk.ComboBoxText()
        for dev in self.config_path_output.get("supported_devices") or ["CPU"]:
            device_combo.append(dev, dev)
        device_combo.set_active_id(self.chat_cache.get("llm_device", "CPU"))

        grid.attach(model_label, 0, 1, 1, 1)
        grid.attach(model_combo, 1, 1, 2, 1)
        grid.attach(install_button, 1, 2, 2, 1)
        grid.attach(device_label, 0, 3, 1, 1)
        grid.attach(device_combo, 1, 3, 2, 1)
        device_note = Gtk.Label(label="Stable Diffusion also uses the GPU; CPU is safest for the chat model.")
        device_note.set_xalign(0)
        grid.attach(device_note, 0, 7, 3, 1)

        # -- claude backend widgets
        key_label = Gtk.Label(label="Claude API key")
        key_entry = Gtk.Entry()
        key_entry.set_visibility(False)
        key_entry.set_text(self.chat_cache.get("claude_api_key", ""))
        key_entry.set_placeholder_text("Empty: use ANTHROPIC_API_KEY")
        claude_model_label = Gtk.Label(label="Claude model")
        claude_model_entry = Gtk.Entry()
        claude_model_entry.set_text(self.chat_cache.get("claude_model", ""))
        claude_model_entry.set_placeholder_text("Empty: newest available")
        key_note = Gtk.Label(label="A key saved here is stored in plain text (owner-only file).")
        key_note.set_xalign(0)

        grid.attach(key_label, 0, 4, 1, 1)
        grid.attach(key_entry, 1, 4, 2, 1)
        grid.attach(claude_model_label, 0, 5, 1, 1)
        grid.attach(claude_model_entry, 1, 5, 2, 1)
        grid.attach(key_note, 0, 6, 3, 1)

        def update_visibility(*_args):
            is_local = backend_combo.get_active_id() == "local"
            for w in (model_label, model_combo, install_button, device_label, device_combo, device_note):
                w.set_visible(is_local)
            for w in (key_label, key_entry, claude_model_label, claude_model_entry, key_note):
                w.set_visible(not is_local)

        backend_combo.connect("changed", update_visibility)
        update_visibility()

        def on_install_clicked(_widget):
            model_id = model_combo.get_active_id()
            if model_id is None or model_id in installed_ids or installing["id"] is not None:
                return
            installing["id"] = model_id
            update_install_button()

            def do_install():
                # Runs the actual download/convert in the gimpenv3 venv (it needs
                # huggingface_hub/optimum-cli, which this GIMP-side process does
                # not and must not depend on - see ARCHITECTURE.md section 1).
                python_path = self.config_path_output["python_path"]
                script_path = os.path.join(
                    os.path.dirname(os.path.realpath(__file__)), "..", "openvino_utils", "tools", "llm_model_manager.py"
                )
                try:
                    proc = subprocess.Popen(
                        [python_path, script_path, model_id, self.config_path_output["weight_path"]],
                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    ok = True
                    for line in proc.stdout:
                        line = line.rstrip()
                        if not line:
                            continue
                        if line == "INSTALL_OK":
                            continue
                        if line.startswith("INSTALL_FAILED"):
                            ok = False
                        GLib.idle_add(self._log, "system", line)
                    proc.wait()
                    ok = ok and proc.returncode == 0
                except Exception as e:
                    ok = False
                    GLib.idle_add(self._log, "system", f"LLM install failed: {e}")

                def finished():
                    installing["id"] = None
                    if ok:
                        mark_installed(model_id)
                    update_install_button()
                    return False

                GLib.idle_add(finished)

            threading.Thread(target=do_install, daemon=True).start()

        install_button.connect("clicked", on_install_clicked)

        box.show_all()
        update_visibility()
        update_install_button()

        response = dialog.run()
        if response == Gtk.ResponseType.OK:
            backend = backend_combo.get_active_id()
            self.chat_cache.set("backend", backend)
            if backend == "local":
                model_id = model_combo.get_active_id()
                installed_now = {m["id"]: m for m in get_installed_llms(self.config_path_output["weight_path"])}
                if model_id in installed_now:
                    self.chat_cache.set("llm_model_dir", installed_now[model_id]["path"])
                self.chat_cache.set("llm_device", device_combo.get_active_id() or "CPU")
            else:
                self.chat_cache.set("claude_api_key", key_entry.get_text().strip())
                self.chat_cache.set("claude_model", claude_model_entry.get_text().strip())
            self.chat_cache.save()

            self._start_backend()

        dialog.destroy()
