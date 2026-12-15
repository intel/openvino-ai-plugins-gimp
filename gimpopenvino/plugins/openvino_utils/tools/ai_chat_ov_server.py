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
       ai_chat_ov_server.py claude [<claude_model>]

Secrets never travel on the command line (visible to every local user):
  GIMP_OV_CHAT_TOKEN  per-launch token required on every request (mandatory)
  ANTHROPIC_API_KEY   Claude API key (claude backend only)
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
    build_claude_tools,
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
        if notes:
            result["notes"] = notes
    return result

HOST = "127.0.0.1"
HANDSHAKE_PORT = 65441
REQUEST_PORT = 65440
MAX_MSG_BYTES = 1 << 20
MAX_LOCAL_TURNS = 8
MAX_CLAUDE_MESSAGES = 40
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
            # Some tokenizers (e.g. Phi-3.5) only fail when the grammar is applied, so try it once here.
            structured_config.max_new_tokens = 1
            self.pipe.generate("{", structured_config)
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

    def _start_chat(self):
        self.turns = 0
        self.pipe.start_chat(build_system_prompt(model_context()))

    def _generate(self, text):
        try:
            return str(self.pipe.generate(text, self.config))
        except Exception:
            if not self.structured:
                raise
            # e.g. a device/plugin that can't apply the grammar - degrade instead of failing every turn.
            log.warning("Structured generation failed; falling back to prompt-only JSON.\n" + traceback.format_exc())
            self.structured = False
            self.config = self.plain_config
            self._reload_pipeline()
            self._start_chat()
            return str(self.pipe.generate(text, self.config))

    def _is_command(self, text):
        # Models without a grammar read any mention of a task as an order, so ask for the intent alone first.
        # Runs in its own chat session, so the conversation restarts afterwards.
        config = self.pipe.get_generation_config()
        config.max_new_tokens = 4
        config.do_sample = False
        try:
            self.pipe.finish_chat()
        except Exception:
            pass
        self.pipe.start_chat(INTENT_SYSTEM_PROMPT)
        try:
            return is_command_intent(self.pipe.generate(text, config))
        except Exception:
            log.warning("Intent step failed; treating the message as a command.\n" + traceback.format_exc())
            return True
        finally:
            self.pipe.finish_chat()
            self._start_chat()

    def chat(self, text):
        if not self.structured and not is_polite_request(text) and not self._is_command(text):
            return self._answer_question(text)
        if self.turns >= MAX_LOCAL_TURNS:
            self._restart(keep_settings=True)  # only a fresh context: the chosen models and power mode stay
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
        # Own plain-text session: after a few action turns the conversation pulls every message towards an action.
        # Like the intent step, this restarts the conversation afterwards.
        config = self.pipe.get_generation_config()
        config.max_new_tokens = 160
        config.do_sample = False
        try:
            self.pipe.finish_chat()
        except Exception:
            pass
        self.pipe.start_chat(QUESTION_SYSTEM_PROMPT + model_context())
        try:
            answer = str(self.pipe.generate(text, config)).strip()
        except Exception:
            log.warning("Answering the question failed.\n" + traceback.format_exc())
            return None
        finally:
            self.pipe.finish_chat()
            self._start_chat()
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

    def record_action_result(self, text, is_error):
        pass

    def _restart(self, keep_settings=False):
        try:
            self.pipe.finish_chat()
        except Exception:
            pass
        if not keep_settings:
            self.sticky = {}
        self._start_chat()

    def reset(self):
        self._restart()

    def shutdown(self):
        try:
            self.pipe.finish_chat()
        except Exception:
            pass


class ClaudeError(Exception):
    """Errors whose message is safe and readable enough to show in the chat panel."""


class ClaudeBackend:
    API_BASE = "https://api.anthropic.com/v1"
    API_VERSION = "2023-06-01"
    SYSTEM_PROMPT = (
        "You are an assistant embedded in a GIMP image-editing plugin. "
        "Use the provided tools when the user's request maps to one of them; "
        "call at most one tool per turn. Otherwise reply conversationally, and "
        "ask a short clarifying question if the request is ambiguous."
    )

    def __init__(self, api_key, model):
        if not api_key:
            raise ClaudeError("No Claude API key. Add one in Settings or set ANTHROPIC_API_KEY.")
        self.api_key = api_key
        self.tools = build_claude_tools()
        self.history = []
        self.sticky = {}
        self.pending_tool_use_ids = []
        self.tool_results = {}
        self.model = self._resolve_model(model)
        log.info(f"Using Claude model {self.model}")

    def _request(self, method, path, **kwargs):
        import requests

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.API_VERSION,
            "content-type": "application/json",
        }
        try:
            resp = requests.request(method, self.API_BASE + path, headers=headers, timeout=60, **kwargs)
        except requests.RequestException as e:
            raise ClaudeError(f"Could not reach the Claude API ({type(e).__name__}). Check network/proxy settings.")

        if resp.status_code == 200:
            return resp.json()

        detail = ""
        try:
            detail = resp.json().get("error", {}).get("message", "")
        except ValueError:
            pass
        code = resp.status_code
        if code in (401, 403):
            raise ClaudeError(f"Claude rejected the API key (HTTP {code}). Check it in Settings.")
        if code == 429:
            raise ClaudeError("Claude rate or credit limit reached (HTTP 429). Try again later.")
        if code >= 500:
            raise ClaudeError(f"Claude API is temporarily unavailable (HTTP {code}). Try again shortly.")
        raise ClaudeError(f"Claude API error (HTTP {code}): {detail}")

    def _resolve_model(self, model):
        """Validates the key and picks a model; empty means the newest model the key can use."""
        data = self._request("GET", "/models", params={"limit": 100})
        ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
        if model:
            if ids and model not in ids:
                raise ClaudeError(
                    f"Claude model '{model}' is not available to this API key. "
                    f"Available: {', '.join(ids[:10])}"
                )
            return model
        if not ids:
            raise ClaudeError("No Claude models are available to this API key.")
        return ids[0]

    def record_action_result(self, text, is_error, tool_use_id=None):
        # An id names the call the outcome belongs to; without one, it is the call still waiting for its result.
        tool_use_id = tool_use_id or (self.pending_tool_use_ids[0] if self.pending_tool_use_ids else None)
        if tool_use_id in self.pending_tool_use_ids:
            self.tool_results[tool_use_id] = (text, is_error)

    def _tool_result_blocks(self):
        # The API rejects a turn that doesn't answer every tool_use from the previous assistant turn.
        blocks = []
        for tool_use_id in self.pending_tool_use_ids:
            text, is_error = self.tool_results.get(tool_use_id, ("The user did not run this action.", False))
            blocks.append(
                {"type": "tool_result", "tool_use_id": tool_use_id, "content": text, "is_error": bool(is_error)}
            )
        return blocks

    @staticmethod
    def _is_plain_user_turn(msg):
        if msg.get("role") != "user":
            return False
        content = msg.get("content")
        return not (isinstance(content, list) and any(b.get("type") == "tool_result" for b in content))

    def _trim_history(self):
        while len(self.history) > MAX_CLAUDE_MESSAGES:
            self.history.pop(0)
            while self.history and not self._is_plain_user_turn(self.history[0]):
                self.history.pop(0)

    def chat(self, text):
        self._trim_history()
        self.history.append({"role": "user", "content": self._tool_result_blocks() + [{"type": "text", "text": text}]})
        try:
            data = self._request(
                "POST",
                "/messages",
                json={
                    "model": self.model,
                    "max_tokens": 1024,
                    "system": "\n\n".join(filter(None, (self.SYSTEM_PROMPT, model_context()))),
                    "tools": self.tools,
                    "tool_choice": {"type": "auto"},
                    "messages": self.history,
                },
            )
        except Exception:
            self.history.pop()
            raise

        self.pending_tool_use_ids = []
        self.tool_results = {}
        content = data.get("content", [])
        self.history.append({"role": "assistant", "content": content})

        reply_text = "".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
        tool_uses = [b for b in content if b.get("type") == "tool_use"]
        if tool_uses:
            self.pending_tool_use_ids = [b["id"] for b in tool_uses]
            for extra in tool_uses[1:]:
                self.tool_results[extra["id"]] = ("Skipped: only one action can run at a time.", True)
            first = tool_uses[0]
            params = dict(first.get("input")) if isinstance(first.get("input"), dict) else {}
            # An install's 'model' is the install target, not a choice of image model, so nothing is remembered for it.
            action_params = {} if first.get("name") == "install_model" else ACTIONS.get(first.get("name"), {}).get("params", {})
            stated = stated_settings(text)
            for key, value in stated.items():
                if key in action_params:
                    params[key] = value
            if "device" not in stated:
                params.pop("device", None)  # the LLM invents devices; only the user's words count
            self.sticky.update({k: v for k, v in stated.items() if k in STICKY_SETTINGS and k in action_params})
            for key in STICKY_SETTINGS:
                if key in action_params:
                    if key == "seg_model" and key not in stated:
                        params.pop(key, None)
                        if key in self.sticky:
                            params[key] = self.sticky[key]
                    elif params.get(key):
                        self.sticky[key] = params[key]
                    elif key in self.sticky:
                        params[key] = self.sticky[key]
            result = attach_notes(
                resolve_conflict(
                    {"type": "action", "action": first.get("name"), "params": params, "text": reply_text}, text
                ),
                text,
            )
            if result.get("type") == "action":
                result["tool_use_id"] = first["id"]  # the outcome is reported against this call, whenever it arrives
            return result

        return {"type": "reply", "text": reply_text or "(no response)"}

    def reset(self):
        self.sticky = {}
        self.history = []
        self.pending_tool_use_ids = []
        self.tool_results = {}

    def shutdown(self):
        pass


def make_backend(backend_kind, args, api_key):
    if backend_kind == "local":
        model_dir = args[0] if args else ""
        device = args[1] if len(args) > 1 else "CPU"
        return LocalBackend(model_dir, device)
    if backend_kind == "claude":
        return ClaudeBackend(api_key, args[0] if args else "")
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
                    elif msg_type == "action_result":
                        backend.record_action_result(
                            str(req.get("text", "")), bool(req.get("is_error")), req.get("tool_use_id")
                        )
                        result = {"type": "ok"}
                    elif msg_type == "reset":
                        backend.reset()
                        result = {"type": "ok"}
                    else:
                        result = {"type": "error", "text": f"Unknown request type: {msg_type}"}
                except ClaudeError as e:
                    result = {"type": "error", "text": str(e)}
                except Exception as e:
                    log.error(traceback.format_exc())
                    result = {"type": "error", "text": f"{type(e).__name__}: {e}"}
            send_msg(conn, result)


def start(backend_kind, args):
    token = os.environ.pop("GIMP_OV_CHAT_TOKEN", "")
    if not token:
        log.error("GIMP_OV_CHAT_TOKEN is not set; refusing to start an unauthenticated server.")
        sys.exit(2)
    api_key = os.environ.pop("ANTHROPIC_API_KEY", "")

    init_error = None
    try:
        backend = make_backend(backend_kind, args, api_key)
    except ClaudeError as e:
        backend = None
        init_error = str(e)
        log.error(init_error)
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
