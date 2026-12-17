"""Configuration: one JSON file, read once at start.

JSON rather than TOML so the package runs on Python 3.9 with nothing
installed. Every field has a default except `keys`: a door with no keys
refuses to start, because an open door is the thing this package exists to
prevent.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ConfigError(ValueError):
    pass


@dataclass
class ModelRule:
    name: str
    # The name to send upstream, when it differs from the public one.
    upstream_name: Optional[str] = None
    # Send reasoning_effort "none" unless the caller sets one. Qwen3.5 thinks
    # by default, and under a 400-token budget it spent all of it thinking and
    # returned an empty answer.
    thinking_off: bool = False
    # Refuse requests whose message text is longer than this, instead of
    # letting the upstream answer 400 after reading it. Set it from the
    # model's context length, leaving room for the answer.
    max_input_chars: int = 48000
    # Served only to keys that list it, or that set restricted_models true.
    restricted: bool = False


@dataclass
class Key:
    name: str
    sha256: str
    per_minute: int = 60
    # True: every restricted model. A list: only those models.
    restricted_models: object = False

    def may_use(self, rule: ModelRule) -> bool:
        if not rule.restricted:
            return True
        if self.restricted_models is True:
            return True
        return isinstance(self.restricted_models, list) and rule.name in self.restricted_models


@dataclass
class Config:
    upstream: str = "http://127.0.0.1:11434/v1"
    listen: str = "127.0.0.1:8090"
    # Requests sent to the GPU at the same time. 1 is the safe default: older
    # Ollama (before 0.40.15) runs hybrid and vision models one request at a
    # time whatever OLLAMA_NUM_PARALLEL says. Raise it to the server's slot
    # count after `gpu-door bench` shows a gain.
    max_inflight: int = 1
    # Requests allowed to wait for a free slot. Beyond this the door answers
    # 503 at once, so a caller with somewhere else to go goes there.
    max_waiting: int = 4
    wait_seconds: float = 20.0
    upstream_timeout: float = 120.0
    max_tokens_ceiling: int = 4096
    max_body_bytes: int = 2_000_000
    models: Dict[str, ModelRule] = field(default_factory=dict)
    keys: List[Key] = field(default_factory=list)
    log_file: Optional[str] = None

    @property
    def host(self) -> str:
        return self.listen.rsplit(":", 1)[0]

    @property
    def port(self) -> int:
        return int(self.listen.rsplit(":", 1)[1])

    def default_model(self) -> Optional[ModelRule]:
        return next((m for m in self.models.values() if not m.restricted), None)


def from_dict(raw: dict) -> Config:
    if not isinstance(raw, dict):
        raise ConfigError("the config must be a JSON object")
    known = set(Config.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"unknown config fields: {', '.join(sorted(unknown))}")

    models = {}
    for name, spec in (raw.get("models") or {}).items():
        spec = dict(spec or {})
        bad = set(spec) - (set(ModelRule.__dataclass_fields__) - {"name"})
        if bad:
            raise ConfigError(f"model {name!r}: unknown fields {', '.join(sorted(bad))}")
        models[name] = ModelRule(name=name, **spec)
    if not models:
        raise ConfigError("list at least one model under \"models\"")

    keys = []
    for i, spec in enumerate(raw.get("keys") or []):
        spec = dict(spec or {})
        if "key" in spec:
            raise ConfigError(f"key #{i + 1} holds a raw key; store only its sha256 "
                              "(run `gpu-door new-key`)")
        bad = set(spec) - set(Key.__dataclass_fields__)
        if bad:
            raise ConfigError(f"key #{i + 1}: unknown fields {', '.join(sorted(bad))}")
        k = Key(**spec)
        if not _SHA256_RE.match(k.sha256 or ""):
            raise ConfigError(f"key {k.name!r}: sha256 must be 64 lowercase hex characters")
        keys.append(k)
    if not keys:
        raise ConfigError("list at least one key under \"keys\"; the door does not run open")
    if len({k.sha256 for k in keys}) != len(keys):
        raise ConfigError("two keys share a sha256")

    rest = {k: v for k, v in raw.items() if k not in ("models", "keys")}
    cfg = Config(models=models, keys=keys, **rest)
    if cfg.max_inflight < 1 or cfg.max_waiting < 0:
        raise ConfigError("max_inflight must be 1 or more and max_waiting 0 or more")
    if not cfg.upstream.startswith(("http://", "https://")):
        raise ConfigError("upstream must be an http:// or https:// URL")
    cfg.upstream = cfg.upstream.rstrip("/")
    return cfg


def load(path: str) -> Config:
    with open(path, encoding="utf-8") as f:
        try:
            raw = json.load(f)
        except json.JSONDecodeError as e:
            raise ConfigError(f"{path}: {e}") from None
    return from_dict(raw)
