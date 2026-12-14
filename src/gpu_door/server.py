"""The door: an OpenAI-compatible endpoint in front of a local model server.

Ollama, llama-server and vLLM all speak /v1/chat/completions, and none of
them checks who is calling. This sits in front and does the parts a GPU on a
shared network needs: API keys, a per-key rate limit, a model allowlist,
models only some keys may use, a cap on requests in flight that answers 503
at once when the line is full, input and output limits, and a log that
records who used what without recording what they said.
"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple

from . import __version__
from .config import Config, Key, ModelRule
from .guard import RateLimiter, SlotGate, find_key

log = logging.getLogger("gpu_door")

# What we forward. Anything else a caller sends is dropped, so a parameter the
# upstream would honour but we never thought about (a huge `n`, a custom
# sampler, `keep_alive`) cannot reach it.
FORWARD_FIELDS = frozenset({
    "messages", "model", "max_tokens", "max_completion_tokens", "temperature",
    "top_p", "stop", "seed", "presence_penalty", "frequency_penalty",
    "response_format", "tools", "tool_choice", "parallel_tool_calls",
    "stream", "stream_options", "reasoning_effort", "user",
})


def message_chars(messages) -> int:
    """Characters of text across messages, counting text parts and tool calls."""
    total = 0
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"])
        for call in m.get("tool_calls") or []:
            fn = (call or {}).get("function") or {}
            total += len(str(fn.get("arguments") or ""))
    return total


def prepare(body: dict, rule: ModelRule, cfg: Config) -> dict:
    """The request to send upstream: allowed fields, our model name, limits."""
    out = {k: v for k, v in body.items() if k in FORWARD_FIELDS}
    out["model"] = rule.upstream_name or rule.name
    capped = False
    for f in ("max_tokens", "max_completion_tokens"):
        v = out.get(f)
        if isinstance(v, int) and not isinstance(v, bool):
            out[f] = max(1, min(v, cfg.max_tokens_ceiling))
            capped = True
        else:
            out.pop(f, None)
    if not capped:
        out["max_tokens"] = cfg.max_tokens_ceiling
    if rule.thinking_off and "reasoning_effort" not in out:
        out["reasoning_effort"] = "none"
    return out


class Door:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.rates = RateLimiter()
        self.gate = SlotGate(cfg.max_inflight, cfg.max_waiting, cfg.wait_seconds)
        self._log_lock = threading.Lock()

    # ---- the one place that writes the access log ------------------------
    def record(self, **fields) -> None:
        """One JSON line per request. Never the prompt or the answer."""
        fields = {"ts": round(time.time(), 3), **fields}
        line = json.dumps(fields, separators=(",", ":"))
        if self.cfg.log_file:
            with self._log_lock, open(self.cfg.log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        else:
            log.info(line)

    def resolve_model(self, name) -> Optional[ModelRule]:
        if name in (None, "", "auto"):
            return self.cfg.default_model()
        if not isinstance(name, str):
            return None
        return self.cfg.models.get(name)

    def visible_models(self, key: Key):
        return [m for m in self.cfg.models.values() if key.may_use(m)]


def _error(handler, status: int, message: str, etype: str, headers=None) -> None:
    body = json.dumps({"error": {"message": message, "type": etype}}).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    # An error can come before the request body is read. Closing the
    # connection keeps an unread body from being parsed as the next request.
    handler.send_header("Connection", "close")
    handler.close_connection = True
    for k, v in (headers or {}).items():
        handler.send_header(k, v)
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    door: Door  # set on the subclass by make_server
    server_version = f"gpu-door/{__version__}"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    # Seconds a client may stall while sending or receiving. Without it, a
    # client that opens a connection and sends nothing holds a thread for
    # ever, which matters once the door is reachable from the internet.
    timeout = 60

    def log_message(self, fmt, *args):  # the access log is Door.record
        pass

    # ---- helpers ----------------------------------------------------------
    def _bearer(self) -> Optional[str]:
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip() or None
        return None

    def _authed(self) -> Optional[Key]:
        key = find_key(self.door.cfg.keys, self._bearer())
        if key is None:
            _error(self, 401, "Missing or unknown API key. Send 'Authorization: Bearer <key>'.",
                   "authentication_error")
        return key

    def _json(self, status: int, obj) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ---- routes -----------------------------------------------------------
    def do_GET(self):
        if self.path == "/health":
            # Open on purpose so uptime checks need no key; says nothing about
            # models or keys.
            return self._json(200, {"ok": True, **self.door.gate.snapshot()})
        if self.path == "/v1/models":
            key = self._authed()
            if key is None:
                return
            return self._json(200, {"object": "list", "data": [
                {"id": m.name, "object": "model", "owned_by": "gpu-door"}
                for m in self.door.visible_models(key)]})
        _error(self, 404, "Not found.", "not_found")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return _error(self, 404, "Not found.", "not_found")
        started = time.monotonic()
        key = self._authed()
        if key is None:
            return
        door, cfg = self.door, self.door.cfg

        ok, retry = door.rates.allow(key)
        if not ok:
            door.record(key=key.name, status=429, reason="rate")
            return _error(self, 429, f"Rate limit: {key.per_minute} requests a minute.",
                          "rate_limit_error", {"Retry-After": str(retry)})

        body, err = self._read_body(cfg.max_body_bytes)
        if err:
            return _error(self, *err)
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            return _error(self, 400, "`messages` must be a non-empty array.", "invalid_request_error")

        rule = door.resolve_model(body.get("model"))
        if rule is None:
            door.record(key=key.name, status=404, reason="model")
            return _error(self, 404, f"Unknown model {body.get('model')!r}. See GET /v1/models.",
                          "model_not_found")
        if not key.may_use(rule):
            door.record(key=key.name, model=rule.name, status=403, reason="restricted")
            return _error(self, 403, f"This key may not use {rule.name!r}.", "permission_error")

        chars = message_chars(body["messages"])
        if chars > rule.max_input_chars:
            door.record(key=key.name, model=rule.name, status=413, reason="too_long", chars=chars)
            return _error(self, 413, f"The messages are {chars:,} characters; {rule.name} takes "
                          f"{rule.max_input_chars:,}.", "request_too_large")

        outgoing = prepare(body, rule, cfg)
        state = door.gate.enter()
        if state != "ok":
            door.record(key=key.name, model=rule.name, status=503, reason=state)
            return _error(self, 503, "The GPU is busy. Retry shortly or use another provider.",
                          "server_busy", {"Retry-After": "5"})
        try:
            status, usage = self._relay(outgoing)
        finally:
            door.gate.leave()
        door.record(key=key.name, model=rule.name, status=status,
                    stream=bool(outgoing.get("stream")),
                    ms=int((time.monotonic() - started) * 1000), **usage)

    # ---- body and relay ---------------------------------------------------
    def _read_body(self, limit: int) -> Tuple[dict, Optional[tuple]]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return {}, (400, "Bad Content-Length.", "invalid_request_error")
        if length <= 0:
            return {}, (400, "Send a JSON body.", "invalid_request_error")
        if length > limit:
            return {}, (413, f"The body is over {limit:,} bytes.", "request_too_large")
        try:
            body = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError):
            return {}, (400, "The body is not valid JSON.", "invalid_request_error")
        if not isinstance(body, dict):
            return {}, (400, "The body must be a JSON object.", "invalid_request_error")
        return body, None

    def _relay(self, outgoing: dict) -> Tuple[int, dict]:
        cfg = self.door.cfg
        req = urllib.request.Request(
            cfg.upstream + "/chat/completions", data=json.dumps(outgoing).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=cfg.upstream_timeout)
        except urllib.error.HTTPError as e:
            # Pass the upstream's status on, but not its body verbatim: it can
            # carry file paths and versions from the machine behind the door.
            detail = e.read()[:300].decode("utf-8", "replace")
            log.warning("upstream %s: %s", e.code, detail)
            status = e.code if 400 <= e.code < 600 else 502
            _error(self, status, f"The model server answered {e.code}.", "upstream_error")
            return status, {}
        except Exception as e:  # refused, reset, timed out
            log.warning("upstream unreachable: %s", e)
            _error(self, 502, "The model server did not answer.", "upstream_error")
            return 502, {}

        with resp:
            if outgoing.get("stream"):
                return self._relay_stream(resp), {}
            data = resp.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            try:
                u = json.loads(data).get("usage") or {}
                return 200, {"prompt_tokens": u.get("prompt_tokens"),
                             "completion_tokens": u.get("completion_tokens")}
            except ValueError:
                return 200, {}

    def _relay_stream(self, resp) -> int:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for line in resp:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            return 499  # the caller hung up
        return 200


def make_server(cfg: Config) -> ThreadingHTTPServer:
    door = Door(cfg)
    handler = type("BoundHandler", (Handler,), {"door": door})
    server = ThreadingHTTPServer((cfg.host, cfg.port), handler)
    server.daemon_threads = True
    server.door = door  # type: ignore[attr-defined]
    return server


def serve(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    if cfg.host in ("0.0.0.0", "::", ""):
        log.warning("listening on every interface. Bind to 127.0.0.1 or to your "
                    "VPN address unless you mean to expose the door to every network "
                    "this machine joins.")
    server = make_server(cfg)
    log.info("gpu-door %s on http://%s:%d -> %s (%d models, %d keys)", __version__,
             cfg.host, server.server_address[1], cfg.upstream, len(cfg.models), len(cfg.keys))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
