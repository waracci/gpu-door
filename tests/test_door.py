"""The door against a fake model server. No GPU, no network beyond localhost."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gpu_door import ConfigError, from_dict, hash_key, new_key
from gpu_door.server import make_server

APP_KEY = new_key()
TRUSTED_KEY = new_key()


class FakeUpstream(BaseHTTPRequestHandler):
    """Echoes the request it got as the answer, so tests can see what was sent."""
    delay = 0.0
    status = 200
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeUpstream.seen.append(body)
        time.sleep(FakeUpstream.delay)
        if FakeUpstream.status != 200:
            msg = b'{"error":"model failed at /home/someone/.ollama/models/blobs/x"}'
            self.send_response(FakeUpstream.status)
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for part in ("Hel", "lo"):
                chunk = {"choices": [{"delta": {"content": part}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        out = json.dumps({"choices": [{"message": {"role": "assistant",
                                                   "content": json.dumps(body)}}],
                          "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


@pytest.fixture
def door(tmp_path):
    FakeUpstream.delay, FakeUpstream.status, FakeUpstream.seen = 0.0, 200, []
    up = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    log = tmp_path / "access.log"
    cfg = from_dict({
        "listen": "127.0.0.1:0",
        "upstream": f"http://127.0.0.1:{up.server_address[1]}/v1",
        "max_inflight": 1, "max_waiting": 0, "wait_seconds": 1,
        "max_tokens_ceiling": 512, "log_file": str(log),
        "models": {
            "small": {"upstream_name": "small:q4", "thinking_off": True, "max_input_chars": 100},
            "open": {"restricted": True},
        },
        "keys": [
            {"name": "app", "sha256": hash_key(APP_KEY), "per_minute": 5},
            {"name": "trusted", "sha256": hash_key(TRUSTED_KEY), "per_minute": 100,
             "restricted_models": ["open"]},
        ],
    })
    srv = make_server(cfg)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield base, log
    srv.shutdown()
    up.shutdown()


def call(base, path="/v1/chat/completions", body=None, key=APP_KEY, method=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def chat(content="hi", **extra):
    return {"messages": [{"role": "user", "content": content}], **extra}


# ---- config -----------------------------------------------------------------

def test_config_refuses_to_run_open_or_with_raw_keys():
    base = {"models": {"m": {}}}
    with pytest.raises(ConfigError, match="does not run open"):
        from_dict(base)
    with pytest.raises(ConfigError, match="raw key"):
        from_dict({**base, "keys": [{"name": "x", "key": "gd-abc"}]})
    with pytest.raises(ConfigError, match="sha256"):
        from_dict({**base, "keys": [{"name": "x", "sha256": "short"}]})
    with pytest.raises(ConfigError, match="unknown config fields"):
        from_dict({**base, "keys": [{"name": "x", "sha256": "a" * 64}], "lisen": "x"})


# ---- the door ---------------------------------------------------------------

def test_health_is_open_and_everything_else_needs_a_key(door):
    base, _ = door
    assert call(base, "/health", key=None)[0] == 200
    assert call(base, "/v1/models", key=None)[0] == 401
    assert call(base, body=chat(), key=None)[0] == 401
    assert call(base, body=chat(), key="gd-wrong")[0] == 401
    assert FakeUpstream.seen == []


def test_the_request_sent_upstream_is_ours_not_the_callers(door):
    base, _ = door
    status, data, _ = call(base, body=chat(max_tokens=99999, n=50, keep_alive=-1))
    assert status == 200
    sent = FakeUpstream.seen[-1]
    assert sent["model"] == "small:q4"            # upstream name, from "auto"
    assert sent["max_tokens"] == 512              # capped
    assert sent["reasoning_effort"] == "none"     # thinking off by default
    assert "n" not in sent and "keep_alive" not in sent  # not on the allowlist


def test_a_caller_can_still_ask_for_thinking(door):
    base, _ = door
    call(base, body=chat(model="small", reasoning_effort="low"))
    assert FakeUpstream.seen[-1]["reasoning_effort"] == "low"


def test_restricted_models_only_for_keys_that_list_them(door):
    base, _ = door
    assert call(base, body=chat(model="open"))[0] == 403
    assert call(base, body=chat(model="open"), key=TRUSTED_KEY)[0] == 200
    listed = lambda k: [m["id"] for m in json.loads(call(base, "/v1/models", key=k)[1])["data"]]
    assert listed(APP_KEY) == ["small"]
    assert listed(TRUSTED_KEY) == ["small", "open"]


def test_unknown_model_and_too_long_input_never_reach_the_gpu(door):
    base, _ = door
    assert call(base, body=chat(model="nope"))[0] == 404
    assert call(base, body=chat("x" * 101))[0] == 413
    assert FakeUpstream.seen == []


def test_rate_limit_per_key(door):
    base, _ = door
    codes = [call(base, body=chat())[0] for _ in range(6)]
    assert codes[:5] == [200] * 5 and codes[5] == 429
    assert call(base, body=chat(), key=TRUSTED_KEY)[0] == 200  # other keys unaffected


def test_a_full_gpu_answers_503_at_once(door):
    base, _ = door
    FakeUpstream.delay = 1.0
    first = threading.Thread(target=call, args=(base,), kwargs={"body": chat()})
    first.start()
    time.sleep(0.2)
    t = time.monotonic()
    status, _, headers = call(base, body=chat(), key=TRUSTED_KEY)
    assert status == 503 and headers.get("Retry-After") == "5"
    assert time.monotonic() - t < 0.5
    first.join()


def test_upstream_errors_do_not_leak_its_paths(door):
    base, _ = door
    FakeUpstream.status = 500
    status, data, _ = call(base, body=chat())
    assert status == 500 and b"/home/" not in data


def test_streaming_passes_through(door):
    base, _ = door
    status, data, _ = call(base, body=chat(stream=True))
    assert status == 200
    assert b'"Hel"' in data and b"[DONE]" in data


def test_the_log_says_who_and_how_much_never_what(door):
    base, log = door
    call(base, body=chat("my secret plans"))
    call(base, body=chat(model="open"))
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert lines[0]["key"] == "app" and lines[0]["status"] == 200
    assert lines[0]["prompt_tokens"] == 7
    assert lines[1]["status"] == 403
    assert "secret" not in log.read_text() and APP_KEY not in log.read_text()
