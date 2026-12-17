# Changelog

## 0.1.1

- Ollama 0.40.15 and newer run hybrid models such as Qwen3.5 in parallel.
  The README, the Ollama drop-in and the config notes now say so, with new
  measurements: 4 slots of 8K gave 28.7 requests a minute against 12.0 for
  one slot on a 6 GB card.
- The Ollama drop-in now sets 4 slots and a queue of 8, and explains that
  each slot needs its own context in VRAM.
- `gpu-door bench` now tells you which `max_inflight` to set when running
  requests together helps, and to check the Ollama version when it does not.

## 0.1.0

- First release: API keys stored as SHA-256, per-key rate limits, model
  allowlist, restricted models, a slot gate that answers 503 at once when
  the line is full, input and output limits, thinking off by default, and a
  log without prompt text.
- `gpu-door bench` measures requests a minute at several concurrencies.
- Node files: an Ollama drop-in, a per-model context script, a hardened
  systemd unit, and a Tailscale policy example.
