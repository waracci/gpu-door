"""gpu-door serve | new-key | bench | check"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__, bench
from .config import ConfigError, load
from .guard import hash_key, new_key


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gpu-door", description=(
        "A safe front door for serving LLM requests from your own GPU."))
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the door")
    s.add_argument("-c", "--config", required=True, help="path to door.json")

    c = sub.add_parser("check", help="validate a config and print what it allows")
    c.add_argument("-c", "--config", required=True)

    k = sub.add_parser("new-key", help="make an API key and the line to put in door.json")
    k.add_argument("--name", default="my-app")
    k.add_argument("--per-minute", type=int, default=60)

    b = sub.add_parser("bench", help="measure requests a minute at several concurrencies")
    b.add_argument("--url", default="http://127.0.0.1:8090/v1",
                   help="a /v1 base URL: the door, or the model server itself")
    b.add_argument("--model", required=True)
    b.add_argument("--key", help="API key, if the URL is a door")
    b.add_argument("--concurrency", default="1,2,4,8")
    b.add_argument("--prompt-words", type=int, default=600,
                   help="size of each request; 600 words is about 800 tokens")
    b.add_argument("--max-tokens", type=int, default=150)
    b.add_argument("--json", action="store_true")

    a = p.parse_args(argv)

    if a.cmd == "new-key":
        raw = new_key()
        print("API key (shown once, give it to the caller):\n  " + raw + "\n")
        print("Add to \"keys\" in door.json:")
        print("  " + json.dumps({"name": a.name, "sha256": hash_key(raw),
                                 "per_minute": a.per_minute}))
        return 0

    if a.cmd in ("serve", "check"):
        try:
            cfg = load(a.config)
        except (ConfigError, OSError) as e:
            print(f"gpu-door: {e}", file=sys.stderr)
            return 2
        if a.cmd == "check":
            print(f"listen {cfg.listen} -> {cfg.upstream}")
            print(f"{cfg.max_inflight} in flight, {cfg.max_waiting} waiting, "
                  f"max_tokens <= {cfg.max_tokens_ceiling}")
            for m in cfg.models.values():
                flags = [f for f, on in (("restricted", m.restricted),
                                         ("thinking off", m.thinking_off)) if on]
                print(f"model {m.name}: {m.max_input_chars:,} chars"
                      + (f" ({', '.join(flags)})" if flags else ""))
            for key in cfg.keys:
                allowed = [m.name for m in cfg.models.values() if key.may_use(m)]
                print(f"key {key.name}: {key.per_minute}/min, models {', '.join(allowed)}")
            return 0
        from .server import serve
        serve(cfg)
        return 0

    if a.cmd == "bench":
        levels = [int(x) for x in a.concurrency.split(",") if x.strip()]
        rows = bench.run(a.url, a.model, key=a.key, levels=levels,
                         prompt_words=a.prompt_words, max_tokens=a.max_tokens)
        if a.json:
            print(json.dumps(rows, indent=2))
        else:
            bench.print_table(rows)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
