#!/usr/bin/env python3
# Copyright(C) 2022-2026 Intel Corporation
# SPDX - License - Identifier: Apache - 2.0
"""
Long-running backend for the AI Chat plugin.

Mirrors the subprocess/socket conventions of stable_diffusion_ov_server.py:
spawned by the GIMP-side plugin from the gimpenv3 venv, signals readiness on
a handshake port, then services requests on a second port until it receives
"kill".

Usage: ai_chat_ov_server.py local <model_dir> <device>

Everything runs on this computer: the chat model is a local OpenVINO GenAI model and the server only
listens on 127.0.0.1. It never contacts the internet.

The token never travels on the command line (visible to every local user):
  GIMP_OV_CHAT_TOKEN  per-launch token required on every request (mandatory)
"""
import hmac
import os
import re
import sys
import json
import socket
import threading
import time
import traceback
import logging as log

sys.path.extend([os.path.join(os.path.dirname(os.path.realpath(__file__)))])
from chat_actions_schema import (
    ACTIONS,
    build_local_json_schema,
    build_system_prompt,
    detect_conflict,
    fill_defaults,
    infer_power_mode,
    infer_guidance,
    infer_height,
    infer_inpaint_model,
    inpaint_model_note,
    infer_num_images,
    infer_scale,
    requested_scale,
    infer_sd_model,
    infer_seed,
    infer_seg_model,
    infer_device,
    infer_seg_output,
    infer_sr_model,
    infer_steps,
    infer_width,
    install_target,
    installed_models_context,
    INTENT_SYSTEM_PROMPT,
    is_capability_question,
    is_command_intent,
    is_help_question,
    is_polite_request,
    mentions_power_topic,
    names_source_image,
    POWER_MODES,
    refresh_local_sd_models,
    refers_to_existing_image,
    unsupported_setting_notes,
    user_prompt,
)

# Settings read straight from the user's words; small local LLMs drop or invent these.
USER_SETTING_EXTRACTORS = (
    ("power_mode", infer_power_mode),
    ("model", infer_sd_model),
    ("inpaint_model", infer_inpaint_model),  # per request: the sticky 'model' only knows text-to-image models
    ("steps", infer_steps),
    ("guidance", infer_guidance),
    ("seed", infer_seed),
    ("num_images", infer_num_images),
    ("width", infer_width),
    ("height", infer_height),
    ("scale", infer_scale),
    ("sr_model", infer_sr_model),
    ("seg_model", infer_seg_model),
    ("output", infer_seg_output),
    ("device", infer_device),  # per request, only for the actions that take it
)


def stated_settings(text):
    refresh_local_sd_models(os.environ.get("GIMP_OV_WEIGHT_PATH", ""))
    return {key: value for key, extract in USER_SETTING_EXTRACTORS if (value := extract(text)) is not None}


# Everything else applies to one request only; these stay until the user asks for a different one.
STICKY_SETTINGS = ("model", "power_mode", "sr_model", "seg_model")


def model_context():
    return installed_models_context(os.environ.get("GIMP_OV_WEIGHT_PATH", ""))


def llm_number_if_stated(value, spec, text):
    # Accept the LLM's number only when it is in range and written in the user's message.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if spec.get("type") == "integer":
        if value != int(value):
            return None
        value = int(value)
    if "enum" in spec and value not in spec["enum"]:
        return None
    low, high = spec.get("minimum"), spec.get("maximum")
    if (low is not None and value < low) or (high is not None and value > high):
        return None
    written = rf"(?<![\d.]){re.escape(f'{value:g}' if isinstance(value, float) else str(value))}(?![\d]|\.\d)"
    return value if re.search(written, text or "") else None


CLARIFY_TEXT = (
    "I wasn't sure what you wanted. Try for example: 'generate a green car', "
    "'upscale this 2x' or 'segment this image'."
)
HELP_TEXT = (
    "I can generate images with Stable Diffusion, redraw a selected area (inpainting), upscale the target image, "
    "segment it, or install a model. For example: 'generate a green car', 'inpaint the selection with a red door' "
    "(select an area first), 'upscale this 2x', 'segment this image' or 'install sdxl turbo'."
)
INSTALL_HINT_TEXT = "Tell me which model to install, for example 'install sdxl turbo' or 'install SlimSAM'."


def without_missing_source(result, text):
    """img2img needs a source image; a plain 'make/draw ...' request is text-to-image whatever the model picked."""
    if result.get("action") != "img2img" or refers_to_existing_image(text):
        return result
    allowed = ACTIONS["generate_image"]["params"]
    params = {k: v for k, v in (result.get("params") or {}).items() if k in allowed}
    return dict(result, action="generate_image", params=fill_defaults("generate_image", params))


def with_source_image(result, text):
    """Asking to restyle 'this photo' is img2img on the user's image, not a new text-to-image render."""
    if result.get("action") != "generate_image" or not names_source_image(text):
        return result
    allowed = ACTIONS["img2img"]["params"]
    params = {k: v for k, v in (result.get("params") or {}).items() if k in allowed}
    return dict(result, action="img2img", params=fill_defaults("img2img", params))


QUESTION_HINT = "\n(This is a question, not a task. Answer it with a reply and do not choose an action.)"
QUESTION_SYSTEM_PROMPT = (
    "You answer short questions for a user of a GIMP plug-in that generates images with Stable Diffusion models. "
    "Answer in one or two plain sentences. If you do not know, say so. Do not output JSON or code.\n"
    "The plug-in's chat can do this, so never say it cannot: " + HELP_TEXT + " To install a model the user says "
    "'install <name>' with a model listed below or a Hugging Face repo id such as owner/name; it asks for "
    "confirmation before downloading.\n"
)
_PROTOCOL_LEAK = re.compile(r'```|"(?:action|reply|params)"\s*:')


def leaks_protocol(text):
    """True for output that is a failed attempt at the JSON protocol (code fences, JSON keys), not an answer."""
    return bool(_PROTOCOL_LEAK.search(text or ""))


def answer_as_question(text, ask=None):
    """A small model drifts into actions after a few turns; answer the question separately before falling back to canned help."""
    answer = ask(text) if ask else None
    return answer or {"type": "reply", "text": HELP_TEXT}


def ordered_action(expected, text):
    """The action the user's words clearly order, built from those words without the model."""
    if expected == "install_model":
        return {"type": "action", "action": expected, "params": {"model": install_target(text)}}
    if expected in ("generate_image", "inpaint"):
        return {"type": "action", "action": expected, "params": fill_defaults(expected, {"prompt": text})}
    scale = infer_scale(text) if expected == "super_resolution" else None
    params = {"scale": scale} if scale else {}
    return {"type": "action", "action": expected, "params": fill_defaults(expected, params)}


def resolve_conflict(result, text, retry=None, ask=None):
    return with_source_image(_resolve_conflict(result, text, retry, ask), text)


def _resolve_conflict(result, text, retry=None, ask=None):
    """Fix an action that contradicts the user's words (e.g. 'generate a car' proposed as super resolution)."""
    if is_capability_question(text):
        return {"type": "reply", "text": HELP_TEXT}
    if result.get("type") == "reply" and not text.rstrip().endswith("?") and re.match(
        r"\s*(?:please\s+)?(?:up[\s-]?scale\b|use\s+[^.!?,;]+?\s+to\s+up[\s-]?scale\b)", text, re.IGNORECASE
    ):
        model = infer_sr_model(text)
        if model:
            params = {"sr_model": model, "scale": infer_scale(text)}
            return {"type": "action", "action": "super_resolution", "params": fill_defaults("super_resolution", params)}
    if result.get("type") == "reply" and result.get("text", "").strip(" `'\".").lower() in ACTIONS:
        # The model answered with a bare action name, which is no answer at all.
        return {"type": "reply", "text": HELP_TEXT if is_help_question(text) else CLARIFY_TEXT}
    if result.get("type") == "reply" and leaks_protocol(result.get("text")):
        # The model broke the JSON protocol; the user must never see that, so answer the message again as plain text.
        return answer_as_question(text, ask)
    if result.get("type") == "reply" and not (result.get("text") or "").strip():
        # The model said nothing: do what the user's words clearly order, else answer or ask them to rephrase.
        ordered = None if is_help_question(text) else detect_conflict(None, text)
        if ordered and (ordered != "install_model" or install_target(text)):
            return ordered_action(ordered, text)
        if ordered:
            return {"type": "reply", "text": INSTALL_HINT_TEXT}
        return answer_as_question(text, ask) if text.rstrip().endswith("?") else {"type": "reply", "text": CLARIFY_TEXT}
    if result.get("type") != "action":
        return result
    if is_help_question(text):
        return answer_as_question(text, ask)
    if result["action"] == "install_model" and not install_target(text):
        if detect_conflict("install_model", text) == "generate_image":
            # 'generate a logo with an install button' is an image request that merely mentions installing.
            return {"type": "action", "action": "generate_image", "params": fill_defaults("generate_image", {"prompt": text})}
        # Installing downloads gigabytes, so it needs an explicit order such as 'install sdxl turbo'.
        return {"type": "reply", "text": INSTALL_HINT_TEXT}
    result = without_missing_source(result, text)
    expected = detect_conflict(result["action"], text)
    if expected is None:
        return result
    log.warning(f"Proposed '{result['action']}' contradicts the request; expected '{expected}'.")
    if expected == "install_model" and not install_target(text):
        return {"type": "reply", "text": INSTALL_HINT_TEXT}
    if expected != "generate_image":
        return ordered_action(expected, text)
    retried = retry(f"{text}\n(Use the generate_image action.)") if retry else None
    if retried and retried.get("type") == "action" and retried["action"] in ("generate_image", "img2img"):
        return without_missing_source(retried, text)
    return {"type": "reply", "text": CLARIFY_TEXT}


def attach_notes(result, text):
    if result.get("type") == "action":
        if result.get("action") == "generate_image":
            refresh_local_sd_models(os.environ.get("GIMP_OV_WEIGHT_PATH", ""))
            own = user_prompt(text)
            if own:
                result.setdefault("params", {})["prompt"] = own  # never paraphrase what the user wrote
        if result.get("action") == "install_model":
            wanted = install_target(text)
            if wanted:
                result.setdefault("params", {})["model"] = wanted  # the user's own words, not the LLM's paraphrase
        notes = unsupported_setting_notes(text)
        if result.get("action") in ("super_resolution", "segment"):
            notes = [n for n in notes if "pick the device" not in n]  # these two do take a device
        inpaint_note = inpaint_model_note(result.get("action"), text)
        if inpaint_note:
            notes.append(inpaint_note)
        asked = requested_scale(text) if result.get("action") == "super_resolution" else None
        if asked is not None and asked > 4:
            result.setdefault("params", {})["scale"] = 4
            notes.append(f"Note: super resolution supports 1x to 4x, so {asked}x was changed to 4x.")
        # A model of the other kind is no use for this action: say so, instead of silently using another one.
        if result.get("action") == "segment" and infer_sr_model(text):
            notes.append(f"Note: {infer_sr_model(text)} is an upscaling model, so it can't segment. The segmentation model below is used.")
        if result.get("action") == "super_resolution" and infer_seg_model(text):
            notes.append(f"Note: {infer_seg_model(text)} is a segmentation model, so it can't upscale. The upscaling model below is used.")
        if notes:
            result["notes"] = notes
    return result

HOST = "127.0.0.1"
HANDSHAKE_PORT = 65441
REQUEST_PORT = 65440
MAX_MSG_BYTES = 1 << 20
MAX_LOCAL_TURNS = 8
KEEP_MESSAGES = 4  # when the context is trimmed, the last two exchanges are kept
ATTACH_TIMEOUT_S = 60

log.basicConfig(format='[ %(levelname)s ] %(message)s', level=log.INFO, stream=sys.stdout)


class ProtocolError(Exception):
    pass


def send_msg(conn, obj):
    payload = json.dumps(obj).encode("utf-8")
    header = str(len(payload)).zfill(10).encode("ascii")
    conn.sendall(header + payload)


def recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def recv_msg(conn):
    header = recv_exact(conn, 10)
    if header is None:
        return None
    if not header.isdigit():
        raise ProtocolError("bad header")
    length = int(header)
    if length > MAX_MSG_BYTES:
        raise ProtocolError("message too large")
    payload = recv_exact(conn, length)
    if payload is None:
        return None
    try:
        msg = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProtocolError(str(e))
    if not isinstance(msg, dict):
        raise ProtocolError("message must be an object")
    return msg


def extract_json_object(text):
    """Return the first JSON object embedded in a model's raw text output, or None."""
    decoder = json.JSONDecoder()
    idx = text.find("{")
    while idx != -1:
        try:
            obj, _end = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = text.find("{", idx + 1)
    return None


def parse_model_text(text):
    parsed = extract_json_object(text)
    if parsed is None:
        return {"type": "reply", "text": text.strip()}

    if "action" in parsed and parsed["action"] in ACTIONS:
        action = parsed["action"]
        params = parsed.get("params")
        if not isinstance(params, dict):
            params = {}
        return {"type": "action", "action": action, "params": fill_defaults(action, params)}

    if "reply" in parsed:
        reply = str(parsed["reply"])
        nested = extract_json_object(reply)
        if nested is not None and nested.get("action") in ACTIONS and reply.lstrip().startswith("{"):
            return parse_model_text(reply)  # the model put its action inside the reply text
        return {"type": "reply", "text": reply}

    return {"type": "reply", "text": text.strip()}


class LocalBackend:
    def __init__(self, model_dir, device):
        import openvino_genai as ov_genai

        log.info(f"Loading local chat LLM from {model_dir} on {device}...")
        self.model_dir, self.device = model_dir, device
        self.pipe = ov_genai.LLMPipeline(model_dir, device)
        self.sticky = {}

        self.plain_config = self._make_plain_config()
        self.config = self.plain_config
        self.structured = False
        try:
            structured_config = self.pipe.get_generation_config()
            structured_config.max_new_tokens = 512
            structured_config.do_sample = False
            structured_config.structured_output_config = ov_genai.StructuredOutputConfig(
                json_schema=build_local_json_schema()
            )
            # Some tokenizers only fail when the grammar is applied, so try it once here.
            structured_config.max_new_tokens = 1
            self._complete(self._history_of(user="{"), structured_config)
            structured_config.max_new_tokens = 512
            self.config = structured_config
            self.structured = True
        except Exception:
            log.warning("Structured output unavailable; using prompt-only JSON.\n" + traceback.format_exc())
            self._reload_pipeline()

        self._start_chat()
        log.info(f"Local chat LLM ready (structured output: {self.structured}).")

    def _make_plain_config(self):
        config = self.pipe.get_generation_config()
        config.max_new_tokens = 512
        config.do_sample = False
        # Without a grammar nothing ends the answer, and models keep repeating JSON lines until the token limit.
        config.stop_strings = {"}\n{"}  # the start of a second object; the first is complete by then
        config.include_stop_str_in_output = True
        return config

    def _reload_pipeline(self):
        # A failed grammar attempt leaves the pipeline unable to generate at all, even without a grammar.
        import openvino_genai as ov_genai

        self.pipe = ov_genai.LLMPipeline(self.model_dir, self.device)
        self.plain_config = self._make_plain_config()
        self.config = self.plain_config

    @staticmethod
    def _history_of(system=None, user=None, messages=()):
        """A ChatHistory made of an optional system prompt, earlier messages and an optional last user message."""
        import openvino_genai as ov_genai

        items = ([{"role": "system", "content": system}] if system else []) + list(messages)
        if user is not None:
            items.append({"role": "user", "content": user})
        return ov_genai.ChatHistory(items)

    def _start_chat(self):
        # The conversation lives in this history, not in the pipeline, so the intent and question steps (which have
        # their own histories) never disturb it.
        self.turns = 0
        self.history = self._history_of(system=build_system_prompt(model_context()))

    def _complete(self, history, config):
        result = self.pipe.generate(history, config)
        texts = getattr(result, "texts", None)
        return str(texts[0] if texts else result)

    def _generate(self, text):
        self.history.append({"role": "user", "content": text})
        try:
            try:
                answer = self._complete(self.history, self.config)
            except Exception:
                if not self.structured:
                    raise
                # e.g. a device/plugin that can't apply the grammar - degrade instead of failing every turn.
                log.warning("Structured generation failed; falling back to prompt-only JSON.\n" + traceback.format_exc())
                self.structured = False
                self._reload_pipeline()  # also switches to the plain config
                answer = self._complete(self.history, self.config)
        except Exception:
            self.history.pop()  # the message that failed is not part of the conversation
            raise
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def _trim_history(self):
        """After MAX_LOCAL_TURNS: a fresh system prompt (the installed models may have changed) and the last exchanges."""
        recent = [m for m in self.history.get_messages() if m.get("role") != "system"][-KEEP_MESSAGES:]
        while recent and recent[0].get("role") != "user":
            recent.pop(0)
        self.history = self._history_of(system=build_system_prompt(model_context()), messages=recent)
        self.turns = 0

    def _is_command(self, text):
        # Models without a grammar read any mention of a task as an order, so ask for the intent alone first.
        # It has its own history, so the conversation is untouched.
        config = self.pipe.get_generation_config()
        config.max_new_tokens = 4
        config.do_sample = False
        try:
            return is_command_intent(self._complete(self._history_of(INTENT_SYSTEM_PROMPT, text), config))
        except Exception:
            log.warning("Intent step failed; treating the message as a command.\n" + traceback.format_exc())
            return True

    def chat(self, text):
        if not self.structured and not is_polite_request(text) and not self._is_command(text):
            return self._answer_question(text)
        if self.turns >= MAX_LOCAL_TURNS:
            self._trim_history()  # the chosen models and power mode stay, and so do the last exchanges
        raw = self._generate(text)
        self.turns += 1
        if not self.structured and extract_json_object(raw) is None:
            retry_raw = self._generate("Answer again using only the single JSON object described in the instructions.")
            self.turns += 1
            if extract_json_object(retry_raw) is not None:
                raw = retry_raw
        return self._apply_user_settings(parse_model_text(raw), text)

    def _answer_question(self, text):
        hint = QUESTION_HINT
        result = self._retry(text + hint)
        if result.get("type") != "reply":
            result = {"type": "reply", "text": HELP_TEXT if is_help_question(text) else CLARIFY_TEXT}
        return self._apply_user_settings(result, text)

    def _retry(self, hinted_text):
        self.turns += 1
        return parse_model_text(self._generate(hinted_text))

    def _ask_plain(self, text):
        # Own history: after a few action turns the conversation pulls every message towards an action.
        config = self.pipe.get_generation_config()
        config.max_new_tokens = 160
        config.do_sample = False
        try:
            answer = self._complete(self._history_of(QUESTION_SYSTEM_PROMPT + model_context(), text), config).strip()
        except Exception:
            log.warning("Answering the question failed.\n" + traceback.format_exc())
            return None
        return {"type": "reply", "text": answer} if answer and not leaks_protocol(answer) and extract_json_object(answer) is None else None

    def _apply_user_settings(self, result, text):
        # Stated settings win, then the LLM's number if the user wrote it; model and power mode carry over.
        result = resolve_conflict(result, text, self._retry, self._ask_plain)
        stated = stated_settings(text)
        llm_power = (result.get("params") or {}).get("power_mode")
        if "power_mode" not in stated and llm_power in POWER_MODES and mentions_power_topic(text):
            stated["power_mode"] = llm_power  # the user's wording was too unusual for the regex
        # Remembered only when the action takes the setting: 'install sdxl turbo' or a question about a model is no choice of model.
        takes_settings = result.get("type") == "action" and result["action"] != "install_model"  # its 'model' is the install target
        accepted = ACTIONS[result["action"]]["params"] if takes_settings else {}
        self.sticky.update({k: v for k, v in stated.items() if k in STICKY_SETTINGS and k in accepted})
        if result.get("type") == "action":
            action_params = ACTIONS[result["action"]]["params"]
            llm_params = result.get("params") or {}
            for key, _extract in USER_SETTING_EXTRACTORS:
                if key not in action_params:
                    continue
                value = stated.get(key)
                if value is None and key not in STICKY_SETTINGS:
                    value = llm_number_if_stated(llm_params.get(key), action_params[key], text)
                if value is None:
                    value = self.sticky.get(key)
                if value is not None:
                    result["params"][key] = value
                else:
                    result["params"].pop(key, None)
        return attach_notes(result, text)

    def reset(self):
        self.sticky = {}
        self._start_chat()

    def shutdown(self):
        pass


def make_backend(backend_kind, args):
    if backend_kind == "local":
        model_dir = args[0] if args else ""
        device = args[1] if len(args) > 1 else "CPU"
        return LocalBackend(model_dir, device)
    raise ValueError(f"Unknown chat backend: {backend_kind}")


def handle_connection(conn, token, backend, init_error, backend_lock, attach_state):
    with conn:
        while True:
            try:
                req = recv_msg(conn)
            except (ProtocolError, OSError):
                return
            if req is None:
                return

            if not hmac.compare_digest(str(req.get("token", "")).encode(), token.encode()):
                try:
                    send_msg(conn, {"type": "error", "text": "unauthorized"})
                except OSError:
                    pass
                return

            msg_type = req.get("type")
            if msg_type == "ping":
                send_msg(conn, {"type": "pong", "backend_ok": backend is not None, "init_error": init_error})
                continue

            if msg_type == "attach":
                # The GIMP window holds this connection open; when it closes (window closed or
                # GIMP crashed) the server exits, so it can never be orphaned.
                with backend_lock:
                    already = attach_state["attached"]
                    attach_state["attached"] = True
                if already:
                    send_msg(conn, {"type": "error", "text": "already attached"})
                    return
                send_msg(conn, {"type": "attached", "backend_ok": backend is not None, "init_error": init_error})
                try:
                    while conn.recv(1024):
                        pass
                except OSError:
                    pass
                log.info("GIMP side detached; shutting down.")
                if backend is not None:
                    backend.shutdown()
                os._exit(0)

            if msg_type == "kill":
                if backend is not None:
                    backend.shutdown()
                os._exit(0)

            if backend is None:
                send_msg(conn, {"type": "error", "text": init_error or "Chat backend not initialized."})
                continue

            with backend_lock:
                try:
                    if msg_type == "chat":
                        result = backend.chat(str(req.get("text", "")))
                    elif msg_type == "reset":
                        backend.reset()
                        result = {"type": "ok"}
                    else:
                        result = {"type": "error", "text": f"Unknown request type: {msg_type}"}
                except Exception as e:
                    log.error(traceback.format_exc())
                    result = {"type": "error", "text": f"{type(e).__name__}: {e}"}
            send_msg(conn, result)


def start(backend_kind, args):
    token = os.environ.pop("GIMP_OV_CHAT_TOKEN", "")
    if not token:
        log.error("GIMP_OV_CHAT_TOKEN is not set; refusing to start an unauthenticated server.")
        sys.exit(2)

    init_error = None
    try:
        backend = make_backend(backend_kind, args)
    except Exception as e:
        # Still signal Ready so the GIMP side doesn't hang; it reports init_error instead.
        backend = None
        init_error = f"Failed to start chat backend: {type(e).__name__}: {e}"
        log.error(traceback.format_exc())

    backend_lock = threading.Lock()
    attach_state = {"attached": False}

    def exit_if_never_attached():
        if not attach_state["attached"]:
            log.error("No GIMP window attached; exiting.")
            os._exit(1)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        retries = 15
        while retries > 0:
            try:
                s.bind((HOST, REQUEST_PORT))
                break
            except OSError:
                traceback.print_exc()
                retries -= 1
                if retries > 0:
                    time.sleep(2)
                else:
                    log.error("Out of retries binding AI Chat server socket.")
                    os._exit(1)

        s.listen()

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s2:
            s2.connect((HOST, HANDSHAKE_PORT))
            s2.sendall(b"Ready")

        watchdog = threading.Timer(ATTACH_TIMEOUT_S, exit_if_never_attached)
        watchdog.daemon = True
        watchdog.start()

        while True:
            conn, _addr = s.accept()
            threading.Thread(
                target=handle_connection,
                args=(conn, token, backend, init_error, backend_lock, attach_state),
                daemon=True,
            ).start()


if __name__ == "__main__":
    start(sys.argv[1], sys.argv[2:])
