#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Input history for the AI Chat entry: Up and Down step through earlier messages, as in a shell.

Kept free of GTK so it can be tested on its own. The history is saved between GIMP sessions.
"""
import json
import os

MAX_ENTRIES = 200


class ChatHistory:
    def __init__(self, path, max_entries=MAX_ENTRIES):
        self.path = path
        self.max_entries = max_entries
        self.entries = self._load()
        self._index = None  # None: not browsing; otherwise the position in entries being shown
        self._draft = ""  # what was typed before browsing started, restored when stepping past the newest

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                entries = json.load(f)
        except (OSError, ValueError):
            return []
        if not isinstance(entries, list):
            return []
        return [e for e in entries if isinstance(e, str) and e][-self.max_entries:]

    def _save(self):
        tmp = f"{self.path}.{os.getpid()}.tmp"
        try:
            # Messages can be personal, so only the owner can read the file.
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.entries, f)
            os.replace(tmp, self.path)
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass

    def add(self, text):
        """Records a sent message and stops browsing. A repeat of the newest entry is not stored twice."""
        self._index = None
        self._draft = ""
        if not text:
            return
        if not self.entries or self.entries[-1] != text:
            self.entries.append(text)
            del self.entries[:-self.max_entries]
            self._save()

    def previous(self, current_text):
        """The older entry to show for Up, or None when there is none."""
        if not self.entries:
            return None
        if self._index is None:
            self._draft = current_text
            self._index = len(self.entries)
        if self._index == 0:
            return None
        self._index -= 1
        return self.entries[self._index]

    def next(self):
        """The newer entry to show for Down, the saved draft after the newest, or None when not browsing."""
        if self._index is None:
            return None
        self._index += 1
        if self._index >= len(self.entries):
            self._index = None
            return self._draft
        return self.entries[self._index]

    def reset(self):
        """Stops browsing, e.g. when the user edits the text, so Up starts again from the newest entry."""
        self._index = None
