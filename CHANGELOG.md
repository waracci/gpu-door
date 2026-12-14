# Changelog

## 0.1.0

- First release: API keys stored as SHA-256, per-key rate limits, model
  allowlist, restricted models, a slot gate that answers 503 at once when
  the line is full, input and output limits, thinking off by default, and a
  log without prompt text.
- `gpu-door bench` measures requests a minute at several concurrencies.
- Node files: an Ollama drop-in, a per-model context script, a hardened
  systemd unit, and a Tailscale policy example.
