#!/usr/bin/env bash
# sglang.launch_server arguments for Muse Glimmer 1.5 30B: Meta's NVFP4 checkpoint with the NVFP4 DFlash-2 drafter,
# following Meta's GETTING_STARTED.md (BF16 KV, 16 draft tokens). Sampling comes from the checkpoint's
# generation_config.json (temperature 1.0, top_p 0.95, top_k 64). Extra arguments from compose are appended.
set -euo pipefail

parallel=${PARALLEL:-4}
[[ $parallel =~ ^[1-9][0-9]*$ ]] || { echo "PARALLEL must be a positive integer, got '$parallel'" >&2; exit 2; }
[[ -s /models/main/config.json ]] || { echo "checkpoint missing in /models (download service)" >&2; exit 3; }

args=(
  --model-path /models/main
  --served-model-name "${SERVED_NAME:-muse-glimmer}"
  --host "${HOST:-0.0.0.0}"
  --port "${PORT:-8888}"
  --tp-size 1
  --context-length "${CONTEXT:-262144}"
  --max-running-requests "$parallel"
  --cuda-graph-max-bs-decode "$parallel"
  --mem-fraction-static "${MEM_FRACTION:-0.5}"
  --chunked-prefill-size "${PREFILL_CHUNK:-8192}"
  --kv-cache-dtype bf16
  --reasoning-parser muse
  --tool-call-parser muse
  # SGLang picks Marlin (W4A16, no FP4 tensor cores) for Glimmer on SM120. cuDNN runs the FFN layers in NVFP4 on the
  # tensor cores, the W4A4 scheme Meta trained: twice the prefill.
  --fp4-gemm-backend "${FP4_BACKEND:-flashinfer_cudnn}"
  --enable-cache-report
  # The scheduler sleeps when idle instead of busy-polling one CPU core.
  --sleep-on-idle
)
# The chat template defaults to xhigh. Set low, medium, high or xhigh to change what a request without
# reasoning_effort gets.
[[ -n ${REASONING_EFFORT:-} ]] && args+=(--default-chat-template-kwargs "{\"reasoning_effort\": \"${REASONING_EFFORT}\"}")
# Speculative decoding with Meta's NVFP4 DFlash-2 drafter (block diffusion, 16 tokens per block). Lossless: the 30B
# checks every drafted token.
case ${SPEC:-dflash} in
  dflash) args+=(--speculative-algorithm DFLASH --speculative-draft-model-path /models/assistant
    --speculative-draft-model-quantization modelopt_fp4 --speculative-draft-kv-cache-dtype bf16
    --speculative-num-draft-tokens "${DRAFT_TOKENS:-16}") ;;
  none) ;;
  *) echo "SPEC must be dflash or none, got '$SPEC'" >&2; exit 2 ;;
esac
[[ -n ${API_KEY:-} ]] && args+=(--api-key "${API_KEY}")

echo "serve: ${SERVED_NAME:-muse-glimmer} on :${PORT:-8888}, context ${CONTEXT:-262144}, $parallel slots, spec ${SPEC:-dflash} (${DRAFT_TOKENS:-16} tokens), fp4 ${FP4_BACKEND:-flashinfer_cudnn}, mem ${MEM_FRACTION:-0.5}"
exec python3 -m sglang.launch_server "${args[@]}" "$@"
