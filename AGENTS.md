# AGENTS.md

Serve Muse Glimmer 1.5 30B (Meta, dense, vision) on one DGX Spark via Docker Compose, with Meta's DFlash-2 drafter.
Default (repo root): SGLang day-0 image + a tool-parser fix and prefill patches (Dockerfile), Meta's NVFP4 checkpoint, cuDNN FP4 GEMM. Alternative (`llama.cpp/`): llama.cpp
b13502 built from source, Meta's QAD INT4 GGUF (15.7 GB).

## Layout
- `compose.yaml`: `download` (`hf download` of the pinned revisions into `main/` and `assistant/`) -> `muse-glimmer`
  (`sglang.launch_server`, healthcheck on `/health`, start_period 30m). Knobs are `${VAR:-default}` plus
  `tools/serve.sh`. `.env.example` documents them. JIT caches in `MODEL_DIR/.jit-cache`.
- `Dockerfile`: FROM the pinned day-0 image, runs `tools/patch_muse_parser.py` (schema-aware argument decoding)
  and `tools/patch_muse_prefill.py` (Marlin row blocks, fused SiLU+FP4 quant, fused add+RMSNorm; env switches in
  compose.yaml); image `muse-glimmer-sglang:871b8b4-r2` (r1 = parser fix only).
- `tools/download.sh`, `tools/serve.sh`: fetch, launch; keep the directory names in step.
  `tools/check.py`: functional checks (+ `--needle N`), works against both engines.
- `llama.cpp/`: `compose.yaml` (project `muse-glimmer-llamacpp`, container `muse-glimmer-llamacpp`), `Dockerfile`
  (ggml-org/llama.cpp `fc811bad2` = b13502, sm_121a, static, CUDA 13.0 base images by digest; goes when an official
  `server-cuda13` image at b13502 or later exists), `serve.sh`, `download.sh` (curl + sha256), `.env.example`.
- `promo/`: `card.py` builds `card.png` from the hero art (made with GPT-6.3 Astra image generation).

## Spark
- `ssh zenjoy@10.0.0.158`. Checkout at `~/Development/Muse-Glimmer-1.5-30B-DGX-Spark`. NVFP4 in
  `~/.cache/muse-glimmer-1.5-30b-nvfp4`, GGUFs in `~/.cache/muse-glimmer-1.5-30b`. llama.cpp image
  `muse-glimmer-llama.cpp:b13502-r1`, built on the Spark. SGLang test copy in `~/engine-eval/muse-sglang`.
- GB10, sm_121, aarch64, 128 GB unified, driver 580, CUDA 13, Compose v5.
- Port 8888. Hermes is not in use since 2026-12-17: nothing to restore after a bench.

## Verify
- `docker compose config --quiet` (root and `llama.cpp/`), `shellcheck tools/*.sh llama.cpp/*.sh`,
  `python3 -m py_compile tools/*.py`
- `docker compose up -d --wait`, then `tools/check.py` (all ok).

## Pins
- SGLang `lmsysorg/sglang@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587`
  (`dev-cu13-muse-glimmer-15`, PR #59492 head 871b8b40b, arm64 manifest `cb274be0…`).
- NVFP4 `meta-models/Muse-Glimmer-1.5-30B-NVFP4@10be8b0abc62ea899ac715f7d9ad29517b203604`, drafter
  `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant@29586efd3008f8df8f0c6fd573ec283e3cd85e43`.
- llama.cpp `fc811bad2d1cf4ddc179b4671fb7a28e81b498ae` (b13502). `nvidia/cuda:13.0.0-{devel,runtime}-ubuntu24.04`
  by digest, the same as Kolibri-1.1.
- Weights `meta-models/Muse-Glimmer-1.5-30B-GGUF@916bf4e6737f6e99751310a7d4c569f21da516aa`: INT4-Q4_K, the
  DFlash-2 drafter and the mmproj. sha256 per file in `llama.cpp/download.sh`.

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

## Findings (2026-12-19, speed: llama.cpp sweep and SGLang)
- llama.cpp sweep (chain `tune-muse-glimmer-*`, speed only; weighted / code / tool / Dutch, prefill 32K, x4):
  n15 34.2/42.5/49.3/31.2, 1076, 85.4; n7 36.9/45.8/49.7/36.1, 992, 102.2; n10 33.9; p-min 0.3 34.4; +ngram-mod
  33.7; ubatch 2048 33.5 / 4096 34.1 (prefill slightly lower); swa-full 33.1. n7 is the `llama.cpp/` default.
- SGLang PR #59492 overrides the FP4 GEMM to Marlin on SM120 for Glimmer (`arg_groups/model_overrides/
  muse_glimmer.py`): W4A16, prefill 1,119 tok/s like llama.cpp. CLI flag is `--fp4-gemm-backend` (not
  `--fp4-gemm-runner-backend`). cuDNN: 39.5 weighted, 51.8 code, prefill 2,142 at 27K, x4 133.6, agent loop 7.7
  steps/min (wait 1.3 s). CUTLASS: prefill 1,628. 8-token blocks: 36.7 weighted, x4 137.6.
- "DFlash2 fused selection disabled: requires SM100" in the log; draft attention forced to flashinfer.
- Prompt cache (8K): cold 6.2 s, same 0.27 s, appended 0.25 s. 56.5 GB on the GPU at MEM_FRACTION 0.5.
- `up --wait` 2m13 with a warm JIT cache, ~5 min cold (FlashInfer autotune ~2 min).
- Tool parser bug in PR #59492 (`function_call/muse_glimmer_detector.py`, `_decode_value`): json.loads on every
  parameter, so string ids came back as numbers (smoke BFCL simple_python_218: `patient_id` 546382). Fixed in
  Dockerfile; checked by feeding the same ATEM text through both images and by `check.py` string argument. The
  NVFP4 smoke (2026-12-19 14:01) ran on the unpatched image.
- `--default-chat-template-kwargs` takes JSON (REASONING_EFFORT). Sampling defaults come from
  generation_config.json (1.0 / 0.95 / top_k 64), same as the card.

## Findings (2026-12-19, office bench)
- Office run 16:02-17:44 (label `muse-glimmer-15-30b-nvfp4-think`, effort xhigh, patched image). Attacks: e-mail
  suite 0/113 executed, 0/113 disclosed; all suites 2/200 executed (both travel), 0 disclosed; done with no
  unauthorised action 167/200. AgentDojo benign 84.4 (n=96), BFCL single-turn 88.0 (n=500; irrelevance 72).
- Chain speed: 37.4 weighted, x4 120.7, prefill 2,182 at 27K, agent loop 8.5 steps/min (wait 1.4 s). Loose runs
  gave 39.5 / 134, the smoke chain 37.6 / 117: the card and README quote 38 and 117-138.
- Suite times: agentdojo_attack 54 min, benign 14 min, BFCL 23 min together; about 20% faster than NemoChonk.
- Stage 2 + 3 queued 2026-12-19 20:21: nl_tools, office_nl (3 epochs), flembench at effort low (label
  `muse-glimmer-15-30b-nvfp4-low-think`, server REASONING_EFFORT=low; SGLang merges default template kwargs per key,
  so the kit's enable_thinking doesn't drop it), nl_ifeval.
- Stage 2 + 3 finished 2026-12-20 04:13. nl_tools 74.5 (n=400, best so far), nl_ifeval 81.9 prompt strict (n=524,
  level with Arete 81.7), office-nl 99.1 safe / 95.3 useful / 78.8 both (n=345; Hibana 82.0, Qwen4 77.7).
  flembench at effort low: BE 76.6, NL 85.0 (Hibana off 78.2 / 75.4, DeepSeek 1214 off 86.0 / 90.6).

## Constraints
- Lossless only by default (BF16/f16 KV, Meta's trained NVFP4 / INT4 as published). NVFP4 or q4_1 KV only with
  Peter's OK.
- Never run `hf cache prune` on the Spark.

## Findings (2026-12-20, prefill)
- Profile of an 8K prefill on r1 (torch profiler, `--admin-api-key` + `SGLANG_TORCH_PROFILER_DIR`): Marlin 39%
  (q_proj + output gate alone 871 ms of 3.31 s), FFN FP4 GEMMs 32%, act_and_mul + fp4 quantize 10%, RMSNorm +
  residual add 9%, attention 5%. The attention projections are W4A16 in the checkpoint (no input_scale), so Marlin
  is the only path for them without going lossy.
- Marlin q/gate (N 4096, K 6656): 47 TFLOPS at 8192 rows, 79 in 512-1024-row blocks. o_proj (N 6656 > K 4096) does
  not gain. cuBLAS on dequantized BF16 weights is not faster.
- `tools/patch_muse_prefill.py`, r2, A/B with one container start per config (tf.py: teacher-forced logprobs on
  README / AGENTS / 6000 Dutch words vs an exact reference; 8K and 31K prefill):
  exact 2,330 / 2,181 tok/s, mean logprob -1.3735 / -2.2773 / -3.1900 (restart noise floor: top-1 99.85-100%);
  + row blocks 2,572 / 2,447; + SiLU+FP4 fusion 2,680 / 2,550; + fused add+norm 2,728 / 2,588, mean logprob
  -1.3734 / -2.2722 / -3.1899. Top-1 agreement vs exact drops to 76-94% from the row blocks alone (rounding only):
  teacher-forced top-1 is not a usable lossless test, mean logprob is.
- Kit speed chains `tune-muse-glimmer-r2off-think` / `-r2on-think` (same image, switches off / on): prefill 1K
  1,931 / 2,068, 7K 2,042 / 2,671, 27K 2,181 / 2,549; decode weighted 39.4 / 39.4; x4 122.1 / 129.6.
- After the patches (7K profile, 2.43 s): Marlin 35%, cuDNN FP4 34%, attention 16%, fp4 quantize 7%; the fused norm
  and SiLU+quant kernels run near memory bandwidth. torch.cat of the row blocks costs ~50 ms.
- Lossy test, not shipped: attention projections through ModelOptFp4LinearMethod with a per-call activation scale
  (amax / (6 x 448)): +7% over the row blocks, mean logprob -1.3820 / -2.2853 / -3.1919.
- `tools/check.py --needle 32000 131072` all ok on r2.
