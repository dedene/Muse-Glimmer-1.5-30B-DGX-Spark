#!/usr/bin/env bash
# llama-server arguments for Muse Glimmer 1.5 30B. Sampling defaults follow the model card (temperature 1.0,
# top_p 0.95, top_k 64); a request can override them. Extra arguments from compose are appended.
set -euo pipefail

args=(
  --model /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
  --alias "${SERVED_NAME:-muse-glimmer}"
  --host "${HOST:-0.0.0.0}"
  --port "${PORT:-8888}"
  --jinja
  --reasoning-format deepseek
  --n-gpu-layers all
  --flash-attn on
  --ctx-size "${CONTEXT:-262144}"
  --parallel "${PARALLEL:-4}"
  --kv-unified
  --temp "${TEMP:-1.0}"
  --top-p "${TOP_P:-0.95}"
  --top-k "${TOP_K:-64}"
  --min-p "${MIN_P:-0}"
)
[[ -n ${UBATCH:-} ]] && args+=(--ubatch-size "${UBATCH}")
# Full-size cache for the 39 sliding-window layers (about 40 KB per token more): lets slots share a prompt prefix.
[[ ${SWA_FULL:-off} == on ]] && args+=(--swa-full)
# The chat template defaults to xhigh. Set low, medium, high or xhigh to change what a request without
# reasoning_effort gets.
[[ -n ${REASONING_EFFORT:-} ]] && args+=(--reasoning-effort "${REASONING_EFFORT}")
case ${VISION:-on} in
  on) args+=(--mmproj /models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf --image-max-tokens 4096) ;;
  off) ;;
  *) echo "VISION must be on or off (got ${VISION})" >&2; exit 1 ;;
esac
# Speculative decoding with Meta's DFlash-2 drafter (block diffusion, up to 15 tokens per step; 7 measured fastest). Lossless:
# the 30B checks every drafted token.
# p-min stops a draft once the drafter's confidence drops; ngram-mod also drafts text repeated from the context.
draft=(--model-draft /models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-ngl all
  --spec-draft-n-max "${SPEC_DRAFT_MAX:-7}" --spec-draft-p-min "${SPEC_DRAFT_P_MIN:-0}"
  --spec-draft-sampling "${SPEC_DRAFT_SAMPLING:-greedy}")
# shellcheck disable=SC2054 # --spec-type takes a comma-separated list
case ${SPEC:-dflash} in
  dflash) args+=("${draft[@]}" --spec-type draft-dflash) ;;
  dflash+ngram) args+=("${draft[@]}" --spec-type draft-dflash,ngram-mod) ;;
  none) ;;
  *) echo "SPEC must be dflash, dflash+ngram or none (got ${SPEC})" >&2; exit 1 ;;
esac
[[ -n ${API_KEY:-} ]] && args+=(--api-key "${API_KEY}")

exec /app/llama-server "${args[@]}" "$@"
