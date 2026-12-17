# gpu-door

**A safe front door for serving LLM requests from your own GPU.**

You have a GPU that is idle most of the day. Ollama or llama.cpp can turn it into an OpenAI-compatible API in a few minutes. But neither of them checks who calls it:

- Anyone who can reach the port can run any model.
- A caller can send a 25,000-token prompt or ask for 50 answers.
- The server queues 512 requests before it refuses one, so callers can wait for minutes.

`gpu-door` sits in front of the model server and adds what a shared GPU needs:

| | |
|---|---|
| **API keys** | Every request needs a key. The config stores only the SHA-256 of each key. A config without keys does not start. |
| **Rate limits** | Each key has its own limit, in requests a minute. |
| **Model allowlist** | Only the models you list are served, under the names you choose. |
| **Restricted models** | Some models are served only to the keys that list them. |
| **Fast 503s** | A cap on requests in progress, plus a short waiting line. When the line is full, the next request gets a 503 at once, so a gateway can move it to another provider. |
| **Limits** | A maximum input size per model, a `max_tokens` ceiling, and an allowlist of request fields. Unknown fields are dropped. |
| **Thinking off by default** | Some models think before they answer and can spend the whole token budget on it. The door turns thinking off unless the caller asks for it. |
| **A private log** | One JSON line per request: which key, which model, the status, the time and the token counts. The log never records the prompt or the answer. |
| **No dependencies** | Standard library only, Python 3.10 or newer, about 600 lines that you can read in one sitting. |

It works in front of any server that speaks `/v1/chat/completions`: Ollama, llama-server, vLLM or LM Studio.

```bash
pip install git+https://github.com/waracci/gpu-door
```

---

## Ten minutes, start to finish

**1. Make a key.**

```console
$ gpu-door new-key --name my-gateway --per-minute 120
API key (shown once, give it to the caller):
  gd-3q9...

Add to "keys" in door.json:
  {"name": "my-gateway", "sha256": "5f1c...", "per_minute": 120}
```

**2. Write `door.json`.** Start from [`examples/door.example.json`](examples/door.example.json):

```json
{
  "listen": "100.64.0.7:8090",
  "upstream": "http://127.0.0.1:11434/v1",
  "max_inflight": 1,
  "max_waiting": 4,
  "models": {
    "qwen3.5-4b": {"thinking_off": true, "max_input_chars": 48000}
  },
  "keys": [
    {"name": "my-gateway", "sha256": "5f1c...", "per_minute": 120}
  ]
}
```

Set `listen` to the machine's VPN address, for example its Tailscale IP. Do not use `0.0.0.0` unless you mean it. Leave Ollama on `127.0.0.1`, so the door is the only way in.

**3. Check the config, then start the door.**

```console
$ gpu-door check -c door.json
listen 100.64.0.7:8090 -> http://127.0.0.1:11434/v1
1 in flight, 4 waiting, max_tokens <= 4096
model qwen3.5-4b: 48,000 chars (thinking off)
key my-gateway: 120/min, models qwen3.5-4b

$ gpu-door serve -c door.json
```

To keep it running across reboots, use [`node/gpu-door.service`](node/gpu-door.service). It is a systemd unit with a dynamic user and a read-only filesystem.

**4. Call it like OpenAI.**

```python
from openai import OpenAI
client = OpenAI(base_url="http://100.64.0.7:8090/v1", api_key="gd-3q9...")
client.chat.completions.create(model="qwen3.5-4b", messages=[{"role": "user", "content": "Hi"}])
```

`model: "auto"` (or no model) gets the first model in the list that is not restricted.

---

## Measure before you tune

```console
$ gpu-door bench --url http://127.0.0.1:11434/v1 --model qwen3.5-4b
 at once      ok  req/min  p50 s  max s out tok/s
       1   3/3       15.5    4.2    4.2        39
       2   6/6       15.4    7.7    8.0        39
       4  12/12      15.5   15.4   15.7        39
       8  24/24      15.5   30.9   31.2        39

818 prompt tokens a request.
Best: 15.5 a minute at 1 at once (1.0x one at a time), about 22,320 a day.
Little gain from running requests together: the server is running them one at a time. Keep max_inflight at 1.
```

The bench sends requests of realistic size, about 800 tokens in and 150 out. It reports requests a minute at each level of concurrency, which is the number that matters for capacity. Tokens a second for one short prompt does not tell you that.

---

## What we measured on a 6 GB card

These are real numbers from an RTX 3050 6 GB, with 818 tokens in and 150 out a request. They are the reason the defaults are what they are.

| Setup | Requests a minute |
|---|---|
| Ollama 0.40.2, Qwen3.5-4B, 1 at a time | 15.5 |
| Ollama 0.40.2, Qwen3.5-4B, 8 at once (`OLLAMA_NUM_PARALLEL=8`) | 15.5 |
| llama-server, Qwen3.5-4B, 4 slots | 20.8 |
| Ollama 0.40.23, Qwen3.5-4B, 1 slot (482 in, 250 out) | 12.0 |
| Ollama 0.40.23, Qwen3.5-4B, 2 slots of 16K (482 in, 250 out) | 20.1 |
| Ollama 0.40.23, Qwen3.5-4B, 4 slots of 8K (482 in, 250 out) | **28.7** |
| Ollama 0.40.23, Qwen3.5-4B, 2 slots of 32K (does not fit: 69% on the GPU) | 5.9 |
| Ollama, Qwen3-VL-2B, 1 at a time | 32.8 |
| llama-server, Qwen3-VL-2B, 4 slots, 8 at once | **74** |

What we learned:

1. **Update Ollama before you tune it.** Before 0.40.15, Ollama ignored `OLLAMA_NUM_PARALLEL` for hybrid models (Qwen3.5) and vision models, and ran them one request at a time. Its log showed `n_seq_max = 1`. Version 0.40.15 removed that limit ([ollama#19545](https://github.com/ollama/ollama/pull/19545)). On 0.40.23, 4 slots gave 2.4 times the requests a minute of 1 slot on the same card. Check the log for `n_seq_max` before you count on batching. `max_inflight` defaults to 1 because older servers still exist.
2. **Slots do not share context in Ollama.** Each slot gets the full `num_ctx`, so the memory for context is `num_ctx` times the slot count. Too much, and part of the model moves to the CPU: `ollama ps` shows less than 100% GPU, and speed falls by more than half. On a 6 GB card, 4 slots of 8K fit and 2 slots of 32K do not. Look at the lengths of your real requests before you choose. For us, 95% were under 7K tokens.
3. **Batching works when the server really batches.** llama-server with a plain transformer model went from 12 to 74 requests a minute. The hybrid model gained only 30% in that test (December 2026). See point 1 for Ollama 0.40.23, which gained 2.4 times.
4. **The default context is short.** Ollama uses 4,096 tokens on cards under 24 GB. On a gateway for coding agents, 15% of requests were longer than that. [`node/make-context-model.sh`](node/make-context-model.sh) gives one model a longer context and leaves the other models alone. 16K tokens cost Qwen3.5-4B only 0.4 GB more VRAM.
5. **Thinking models can return nothing.** Qwen3.5 thinks by default. With a 400-token budget it spent all 400 tokens thinking and returned an empty answer. With `reasoning_effort: "none"` it answered in 63 tokens. Set `thinking_off` for such models.
6. **Test tool calls. Do not assume they fail.** We marked the model as unable to call tools without a test, and it skipped 60% of the requests it could have served. It makes tool calls correctly.
7. **A long queue is worse than a fast no.** A gateway with other providers is better served by a 503 now than by an answer in two minutes. Keep `max_waiting` and `OLLAMA_MAX_QUEUE` short.

---

## Lock down the network too

The door checks keys, but it is better if the wrong machines cannot reach the port at all.

- **Ollama:** bind it to loopback. See [`node/ollama-dropin.conf`](node/ollama-dropin.conf).
- **Tailscale:** the default policy lets every device reach every other device on every port. If anyone else shares your tailnet, they can reach your GPU. [`node/tailscale-policy.example.hujson`](node/tailscale-policy.example.hujson) lets only your gateway reach the door.
- **Router:** do not forward Ollama's port. To reach the door from the internet, read the next section.

## Make it available over the internet

The door speaks plain HTTP and listens on `127.0.0.1`. To reach it from the internet, put something in front of it that adds HTTPS. Keep `listen` on `127.0.0.1` in all three ways below, so that only that front can reach the door.

| Way | You need | Open ports on your router | Good for |
|---|---|---|---|
| Cloudflare Tunnel | A free Cloudflare account and a domain on Cloudflare | None | Most people. Works behind CGNAT and a home router. |
| Tailscale Funnel | Tailscale on the GPU machine | None | A quick public URL with no domain. |
| Caddy | A public IP address and a domain | 443 (and 80 for the certificate) | A machine on a static IP, such as a rented server. |

### Cloudflare Tunnel

The machine makes an outgoing connection to Cloudflare. Nothing on your network listens to the internet.

```bash
# On the GPU machine
cloudflared tunnel login
cloudflared tunnel create gpu-door
cloudflared tunnel route dns gpu-door gpu.example.com
```

Write `~/.cloudflared/config.yml`:

```yaml
tunnel: gpu-door
credentials-file: /home/YOU/.cloudflared/TUNNEL-ID.json
ingress:
  - hostname: gpu.example.com
    service: http://127.0.0.1:8090
  - service: http_status:404
```

Then run it as a service: `sudo cloudflared service install`.

Cloudflare closes a request that gets no answer in 100 seconds, with error 524. A long answer that is not streamed can take longer than that on a small card. Ask clients to use `"stream": true`, or keep `max_tokens_ceiling` low. Streamed answers are not affected, because the first bytes arrive early.

### Tailscale Funnel

Funnel gives the machine a public HTTPS name, such as `https://gpu.your-tailnet.ts.net`.

1. In the Tailscale admin console, turn on HTTPS certificates, and give the machine the `funnel` attribute in the policy file.
2. On the GPU machine, run:

```bash
sudo tailscale funnel --bg 8090
tailscale funnel status
```

Funnel serves only on ports 443, 8443 and 10000. To stop it, run `sudo tailscale funnel --https=443 off`.

### Caddy

Use this only on a machine with a public IP address. Caddy gets the certificate for you.

```
gpu.example.com {
    reverse_proxy 127.0.0.1:8090
}
```

Forward only ports 443 and 80 to Caddy. Never forward 8090 or 11434.

### Before you share the URL

- **Every key is a door to your GPU.** Give each person their own key with `gpu-door new-key`, and a low `per_minute`. To shut one person out, remove their key and restart the door.
- **Keep restricted models off public keys.** A key gets a restricted model only when its `restricted_models` names it.
- **Check that Ollama is not public.** From another network, `curl https://gpu.example.com/api/tags` must fail, and `curl https://gpu.example.com/v1/models` must return 401 with no key.
- **Watch the log.** Each line has the key name, the model, the status and the time, and no prompt text. Many 401s mean that someone is guessing keys.
- **Know your electricity cost.** A busy card draws power all day. `max_inflight` and the keys' `per_minute` are your limits.

## Uncensored and other restricted models

`"restricted": true` serves a model only to the keys that list it. For example:

```json
"keys": [
  {"name": "my-gateway", "sha256": "...", "restricted_models": ["qwen3.5-4b-uncensored"]},
  {"name": "a-friend",   "sha256": "..."}
]
```

The gateway can use both models. The friend cannot see the restricted model in `/v1/models` and gets a 403 when they ask for it. `auto` never chooses a restricted model.

If your gateway has its own users, decide there which of them may use a restricted model. The door knows only keys.

You are responsible for what you serve. Check each model's license, and the rules where you live, before you serve it to anyone else.

## API

| Method | Path | Key | |
|---|---|---|---|
| `GET` | `/health` | no | `{"ok": true, "inflight": 0, "waiting": 0}` |
| `GET` | `/v1/models` | yes | the models this key may use |
| `POST` | `/v1/chat/completions` | yes | OpenAI format, streaming included |

| Status | Means |
|---|---|
| 401 | no key, or an unknown key |
| 403 | this key may not use this model |
| 404 | the model is not in the config |
| 413 | the body or the messages are too long |
| 429 | this key's rate limit (`Retry-After` is set) |
| 503 | the GPU is busy (`Retry-After: 5`); send the request somewhere else |
| 502, 5xx | the model server failed; the door does not pass on its error text |

## Config reference

| Field | Default | |
|---|---|---|
| `listen` | `127.0.0.1:8090` | address and port of the door |
| `upstream` | `http://127.0.0.1:11434/v1` | the model server's `/v1` URL |
| `max_inflight` | `1` | requests sent to the model server at once |
| `max_waiting` | `4` | requests that may wait for a slot; the next one gets a 503 |
| `wait_seconds` | `20` | the longest a request waits for a slot |
| `upstream_timeout` | `120` | seconds to wait for the model server |
| `max_tokens_ceiling` | `4096` | caps `max_tokens`; also the default when the caller sends none |
| `max_body_bytes` | `2000000` | the largest request body |
| `log_file` | `null` | a JSON-lines file; `null` writes to stderr |
| `models.<name>.upstream_name` | the name | the model name on the model server |
| `models.<name>.thinking_off` | `false` | send `reasoning_effort: "none"` unless the caller sets it |
| `models.<name>.max_input_chars` | `48000` | the longest message text, in characters |
| `models.<name>.restricted` | `false` | only for keys that list it |
| `keys[].name` | | a label for the log |
| `keys[].sha256` | | from `gpu-door new-key` |
| `keys[].per_minute` | `60` | requests a minute |
| `keys[].restricted_models` | `false` | `true` for all restricted models, or a list of names |

## Pairs with

[openai-shim](https://github.com/waracci/openai-shim) is the client side. It sends a request to your providers in order, and when the door answers 503, it moves the request to the next provider.

## License

MIT
