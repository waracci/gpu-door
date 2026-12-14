#!/bin/sh
# Give one model a longer context without changing Ollama's global default.
#
#   sh make-context-model.sh qwen3.5-4b hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M 16384
#
# Ollama's default is 4,096 tokens on cards under 24 GB. Requests longer than
# that fail with a 400, and agents often send 10k to 25k tokens. Per model,
# not OLLAMA_CONTEXT_LENGTH, so other models on the card keep their memory.
# Then set max_input_chars in door.json to about 3 characters per token of
# context, minus room for the answer (48000 for 16384).
set -eu
[ $# -eq 3 ] || { echo "usage: $0 <new-name> <existing-model> <context-tokens>"; exit 1; }
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
printf 'FROM %s\nPARAMETER num_ctx %s\n' "$2" "$3" > "$tmp"
ollama create "$1" -f "$tmp"
ollama show "$1" --parameters | grep num_ctx
