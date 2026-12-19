# AGENTS.md

Serve Muse Glimmer 1.5 30B (Meta, dense, vision, first-party QAD INT4 GGUF 15.7 GB) on one DGX Spark with llama.cpp
b13502 built from source, via Docker Compose, with Meta's DFlash-2 drafter.

## Layout
- `compose.yaml`: `download` (curl of the pinned revision, sha256 checked) -> `muse-glimmer` (llama-server,
  healthcheck on `/health`). Both use the image built from `Dockerfile`. Knobs are `${VAR:-default}` plus
  `tools/serve.sh`. `.env.example` documents them.
- `tools/download.sh`, `tools/serve.sh`: fetch, launch. File names are repeated in both; keep them in step.
  `tools/check.py`: functional checks (+ `--needle N`).
- `Dockerfile`: ggml-org/llama.cpp `fc811bad2` (b13502), sm_121a, static, CUDA 13.0 base images pinned by digest.
  Goes when an official `server-cuda13` image at b13502 or later exists (b13449, 2026-12-18, predates #35153).

## Spark
- `ssh zenjoy@10.0.0.158`. Checkout at `~/Development/Muse-Glimmer-1.5-30B-DGX-Spark`. GGUFs in
  `~/.cache/muse-glimmer-1.5-30b`. Image `muse-glimmer-llama.cpp:b13502-r1`, built on the Spark.
- GB10, sm_121, aarch64, 128 GB unified, driver 580, CUDA 13, Compose v5.
- Port 8888. Hermes is not in use since 2026-12-17: nothing to restore after a bench.

## Verify
- `docker compose config --quiet`, `shellcheck tools/*.sh`, `python3 -m py_compile tools/*.py`
- `docker compose up -d --wait`, then `tools/check.py` (all ok).

## Pins
- llama.cpp `fc811bad2d1cf4ddc179b4671fb7a28e81b498ae` (b13502). `nvidia/cuda:13.0.0-{devel,runtime}-ubuntu24.04`
  by digest, the same as Kolibri-1.1.
- Weights `meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6737f6e99751310a7d4c569f21da516aa`: INT4-Q4_K, the
  DFlash-2 drafter and the mmproj. sha256 per file in `tools/download.sh`.

## Model facts
- 29.6B with a ~1.8B ViT-G/14 perception encoder. 52 layers, hidden 6656, 32 query / 2 KV heads, head dim 128,
  pattern 3 sliding (window 2048, RoPE) : 1 global (no RoPE), gated attention, final logit softcap 20, vocab 202,048.
- QAD INT4: asymmetric, group 256, FP16 scales; the GGUF repeats each group's scale across Q4_K sub-blocks, so the
  trained codes are kept. Trained with dynamic per-token INT8 activations; llama.cpp's MMQ uses q8_1 per 32.
- Chat template: recipients (`to=`), `<atem:function_calls>` tool calls, `<|eom|>`/`<|eot|>` terminators. llama.cpp
  has a dedicated parser (`common/parsers/muse-glimmer.cpp`). `reasoning_effort` low/medium/high/xhigh, default
  xhigh, no off. `enable_thinking` is ignored. The reasoning sometimes opens by repeating the user prompt.
- Card sampling: temperature 1.0, top_p 0.95, top_k 64.
- SGLang (#59492) and vLLM (#75696) support are draft PRs as of 2026-12-19, for the NVFP4 checkpoint.

## Findings (2026-12-19, bring-up)
- Native build in `~/engine-eval/llama.cpp-b13502` needed `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`
  (nvcc is not on PATH in a non-login shell).
- `tools/check.py` all ok: effort low ('42', 36 tokens), default xhigh (4 KB reasoning), tool call, round trip,
  streaming, Dutch (West Flanders' capital: Brugge, correct), image (red square: 'Red'). Needle at 100,714 tokens
  in 105 s.
- Kit speed suite, 4 slots x 262K unified, temperature 0 (weighted / code / tool call / Dutch, prefill 27K,
  4-stream aggregate, agent loop): none 12.8/12.8/12.9/12.8, 1,101 tok/s, 55.4, 2.4 steps/min; DFlash-2 n-max 15
  33.1/38.3/44.8/30.6, 1,080 tok/s, 90.1, 6.1 steps/min. DFlash acceptance varies a lot per request (0.16-0.83).
- Prompt cache: same 8K prompt 12.2 s cold, 0.22 s again, 0.40 s with a turn appended. Prefix sharing between
  slots is off with SWA (needs `--swa-full`).
- Memory: 23.9 GB on the GPU with 262K context, 4 slots, drafter and mmproj.

## Constraints
- Lossless only by default (f16 KV, Meta's trained INT4). q4_1 KV / NVFP4 KV only with Peter's OK.
- Never run `hf cache prune` on the Spark.
