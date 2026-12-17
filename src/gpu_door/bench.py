"""Measure what a GPU really serves: requests a minute at 1, 2, 4, 8 at once.

The number to trust is requests a minute at the concurrency you will run,
with requests the size your callers send. Tokens a second for one short
prompt says little: on a 6 GB card one model went from 15.5 to 15.5
requests a minute between 1 and 8 at once, because its server ran them one
at a time, and another went from 12 to 74.
"""
from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, List, Optional

FILLER = "The warehouse system tracks orders, stock levels, suppliers and deliveries. "


def _one(url: str, key: Optional[str], model: str, prompt_words: int,
         max_tokens: int, i: int, timeout: float) -> dict:
    text = FILLER * max(1, prompt_words // 10)
    body = {"model": model, "max_tokens": max_tokens, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": f"{text}\nQuestion {i}: summarise the "
                          "system above and suggest three improvements."}]}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    t = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        u = d.get("usage") or {}
        return {"ok": True, "s": time.monotonic() - t,
                "in": u.get("prompt_tokens") or 0, "out": u.get("completion_tokens") or 0}
    except Exception as e:
        return {"ok": False, "s": time.monotonic() - t, "error": str(e)[:120], "in": 0, "out": 0}


def run(url: str, model: str, key: Optional[str] = None,
        levels: Iterable[int] = (1, 2, 4, 8), rounds: int = 3,
        prompt_words: int = 600, max_tokens: int = 150, timeout: float = 300) -> List[dict]:
    """Run each concurrency level `rounds` times over; return one row per level."""
    _one(url, key, model, prompt_words, max_tokens, -1, timeout)  # load the model
    rows = []
    for c in levels:
        n = c * rounds
        t0 = time.monotonic()
        with ThreadPoolExecutor(c) as ex:
            res = list(ex.map(lambda i: _one(url, key, model, prompt_words, max_tokens, i,
                                             timeout), range(n)))
        wall = time.monotonic() - t0
        lat = sorted(r["s"] for r in res if r["ok"])
        ok = sum(r["ok"] for r in res)
        rows.append({
            "concurrency": c, "requests": n, "ok": ok,
            "per_minute": round(60 * ok / wall, 1),
            "p50_s": round(lat[len(lat) // 2], 1) if lat else None,
            "max_s": round(lat[-1], 1) if lat else None,
            "out_tokens_per_s": round(sum(r["out"] for r in res) / wall),
            "prompt_tokens": next((r["in"] for r in res if r["in"]), None),
            "first_error": next((r["error"] for r in res if not r["ok"]), None),
        })
    return rows


def print_table(rows: List[dict]) -> None:
    print(f"{'at once':>8} {'ok':>7} {'req/min':>8} {'p50 s':>6} {'max s':>6} {'out tok/s':>9}")
    for r in rows:
        print(f"{r['concurrency']:>8} {r['ok']:>3}/{r['requests']:<3} {r['per_minute']:>8} "
              f"{r['p50_s'] if r['p50_s'] is not None else '-':>6} "
              f"{r['max_s'] if r['max_s'] is not None else '-':>6} {r['out_tokens_per_s']:>9}")
    if rows and rows[0]["prompt_tokens"]:
        print(f"\n{rows[0]['prompt_tokens']} prompt tokens a request.")
    best = max(rows, key=lambda r: r["per_minute"]) if rows else None
    if best and rows[0]["per_minute"]:
        gain = best["per_minute"] / rows[0]["per_minute"]
        print(f"Best: {best['per_minute']} a minute at {best['concurrency']} at once "
              f"({gain:.1f}x one at a time), about {int(best['per_minute'] * 60 * 24):,} a day.")
        if gain < 1.3:
            print("Little gain from running requests together: the server is running them "
                  "one at a time. Keep max_inflight at 1. On Ollama, check the version: "
                  "before 0.40.15 it runs hybrid and vision models one at a time.")
        else:
            print(f"Set max_inflight to {best['concurrency']}, and set the server's own "
                  "slot count (OLLAMA_NUM_PARALLEL, llama-server -np) to the same number.")
    for r in rows:
        if r["first_error"]:
            print(f"At {r['concurrency']} at once, a request failed: {r['first_error']}")
            break
