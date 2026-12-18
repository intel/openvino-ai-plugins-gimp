#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Client for the model management server's install commands.

It speaks the same socket protocol as the Model Management window, but needs
no GTK, so the chat can start an install and follow it without the window.
Every call opens its own short connection (the server handles each one on its
own thread). The model id must come from the server's own installable list.
"""
import json
import socket

HOST = "127.0.0.1"
PORT = 65434
TIMEOUT_S = 30

# Terminal install states reported by the server.
STATE_COMPLETED = "completed"
STATE_FAILED = "failed"
STATE_CANCELLED = "cancelled"
FINAL_STATES = (STATE_COMPLETED, STATE_FAILED, STATE_CANCELLED)


class InstallClientError(Exception):
    pass


def _recv(conn, size=1024):
    data = conn.recv(size)
    if not data:
        raise InstallClientError("The model manager closed the connection.")
    return data


def _recv_exact(conn, size):
    buf = b""
    while len(buf) < size:
        chunk = conn.recv(size - len(buf))
        if not chunk:
            raise InstallClientError("The model manager closed the connection.")
        buf += chunk
    return buf


def _connect(address, timeout):
    try:
        return socket.create_connection(address or (HOST, PORT), timeout=timeout)
    except OSError as e:
        raise InstallClientError(f"Could not reach the model manager: {e}") from e


def server_running(address=None, timeout=2):
    try:
        with _connect(address, timeout) as conn:
            conn.sendall(b"ping")
            return _recv(conn) == b"ping"
    except (InstallClientError, OSError):
        return False


def fetch_model_details(address=None, timeout=TIMEOUT_S):
    """(installed, installable): lists of dicts; installable ones have name, description, id and install_status."""
    with _connect(address, timeout) as conn:
        conn.sendall(b"get_all_model_details_v2")
        size = int.from_bytes(_recv_exact(conn, 4), "big")
        installed, installable = json.loads(_recv_exact(conn, size).decode("utf-8"))
    return installed, installable


def start_install(model_id, address=None, timeout=TIMEOUT_S):
    """True when the install started, False when that model is already installing."""
    with _connect(address, timeout) as conn:
        conn.sendall(b"install_model")
        _recv(conn)  # ack
        conn.sendall(model_id.encode("utf-8"))
        answer = _recv(conn)
    if answer == b"started":
        return True
    if answer == b"already_installing":
        return False
    raise InstallClientError(f"Unexpected answer from the model manager: {answer!r}")


def install_status(model_id, address=None, timeout=TIMEOUT_S):
    """{state, status, percent} of an install."""
    with _connect(address, timeout) as conn:
        conn.sendall(b"install_status")
        _recv(conn)  # ack
        conn.sendall(model_id.encode("utf-8"))
        state = _recv(conn).decode("utf-8")
        conn.sendall(b"ack")
        status = _recv(conn).decode("utf-8")
        conn.sendall(b"ack")
        percent = _recv(conn).decode("utf-8")
        conn.sendall(b"ack")
    try:
        percent = float(percent)
    except ValueError:
        percent = 0.0
    return {"state": state, "status": status, "percent": percent}


def error_details(model_id, address=None, timeout=TIMEOUT_S):
    """(summary, details) of a failed install."""
    with _connect(address, timeout) as conn:
        conn.sendall(b"error_details")
        _recv(conn)  # ack
        conn.sendall(model_id.encode("utf-8"))
        summary = _recv(conn).decode("utf-8")
        conn.sendall(b"ack")
        length = int(_recv(conn).decode("utf-8"))
        conn.sendall(b"ack")
        details = _recv_exact(conn, length).decode("utf-8", errors="replace") if length else ""
        conn.sendall(b"ack")
    return summary, details


def cancel_install(model_id, address=None, timeout=TIMEOUT_S):
    with _connect(address, timeout) as conn:
        conn.sendall(b"install_cancel")
        _recv(conn)  # ack
        conn.sendall(model_id.encode("utf-8"))
        _recv(conn)  # ack
