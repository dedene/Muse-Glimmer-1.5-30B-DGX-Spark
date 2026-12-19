# Muse Glimmer 1.5 30B on a single DGX Spark (SGLang + NVFP4 + DFlash-2, Docker Compose)

![Muse Glimmer 1.5 on one DGX Spark: 38 tok/s decode](promo/card.png)

Serve [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) on one NVIDIA DGX Spark with SGLang. One command builds on SGLang's day-0 Glimmer image (plus a tool-call fix), downloads Meta's own NVFP4 checkpoint and its DFlash-2 drafter, and starts an OpenAI-compatible API with reasoning, tool calls and image input.

Muse Glimmer 1.5 is a dense 30B model from Meta Superintelligence Labs for agentic and coding work, with image input and a 1M+ context window. Dense matters on the Spark: every token reads all the weights through about 273 GB/s of memory bandwidth, so plain decoding runs at about 13 tok/s. Meta's DFlash-2 drafter brings one request to 38 to 40 tok/s on average and four requests to 117 to 138 tok/s together (it varies between runs), without changing the output. Running the FFN layers on the GB10's FP4 tensor cores doubles prefill compared with llama.cpp.

**Hardware:** DGX Spark (GB10, sm_121, aarch64), driver 580, CUDA 13, Docker with the NVIDIA Container Toolkit and Compose v2. About 20 GB free disk for the weights plus the SGLang image. The server takes about 60 GB of the Spark's memory (`MEM_FRACTION=0.5`).

## Quickstart

```bash
git clone https://github.com/dedene/Muse-Glimmer-1.5-30B-DGX-Spark.git
cd Muse-Glimmer-1.5-30B-DGX-Spark
docker compose up -d --wait     # build the image, download 19.3 GB (first run only), load, compile, wait until healthy
tools/check.py                  # model id, reasoning effort, tool calls and round trip, streaming, Dutch, an image
docker compose down
```

`up --wait` returns once `/health` answers: about 5 minutes the first time (kernel autotuning and CUDA graphs), about 2 minutes after that, because the JIT caches are kept in `MODEL_DIR/.jit-cache`.

The API is at `http://<spark-ip>:8888/v1`, model `muse-glimmer`.

```bash
curl http://<spark-ip>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "muse-glimmer",
  "messages": [{"role": "user", "content": "Write a Python function that merges overlapping intervals."}],
  "reasoning_effort": "high"
}'
```

The model always reasons before it answers. The reasoning comes back in `message.reasoning_content`. `reasoning_effort` sets how much: `low`, `medium`, `high` or `xhigh`. The chat template defaults to `xhigh`; the card recommends `high` or `xhigh` for coding and agent work. There is no off switch: `low` is the shortest (a sum takes about 40 tokens). Sampling defaults come from the checkpoint (temperature 1.0, top_p 0.95, top_k 64).

## How it is put together

- **`compose.yaml`:** `download` fetches the pinned checkpoint and drafter, then `muse-glimmer` serves. A healthcheck hits `/health`.
- **`Dockerfile`:** `lmsysorg/sglang:dev-cu13-muse-glimmer-15`, SGLang's day-0 build of [PR #59492](https://github.com/sgl-project/sglang/pull/59492) for arm64 and CUDA 13, pinned by digest, plus one fix (`tools/patch_muse_parser.py`, see below). The image has Glimmer 1.5's model, vision, DFlash-2 drafter, and the `muse` reasoning and tool-call parsers.
- **`tools/download.sh`:** `hf download` of the pinned Hugging Face revisions, resumable, sha256 checked per file.
- **`tools/serve.sh`:** `sglang.launch_server` with BF16 KV cache, the NVFP4 drafter (16-token blocks), four requests at once, and the cuDNN FP4 matmul (see below).
- **`tools/check.py`:** functional checks, including a string argument that looks like a number, plus `--needle N` for a long-context recall test.
- **`llama.cpp/`:** the alternative on llama.cpp with Meta's INT4 GGUF. Starts in 20 seconds and needs less memory; 20% slower decode and half the prefill. Run `docker compose up -d --wait` from that folder.

### The weights, and the FP4 matmul

Meta trained Glimmer 1.5 for 4-bit inference (quantization-aware distillation from the BF16 model) in two schemes. This recipe uses the NVFP4 one, built for Blackwell: NVFP4 weights for the linear layers, with NVFP4 activations on the FFN layers; attention projections and the LM head stay BF16. Per Meta's card it stays a little closer to BF16 than the INT4 scheme (1.3% average accuracy loss against 2.0%). Nothing is re-quantized here, and the KV cache stays BF16 (the card's 4-bit KV option is lossy).

On SM120 GPUs, SGLang picks Marlin for Glimmer's FP4 layers on its own. Marlin unpacks the weights to BF16 (W4A16), so the FP4 tensor cores sit idle and prefill runs at llama.cpp's speed. `tools/serve.sh` sets `--fp4-gemm-backend flashinfer_cudnn`, which runs the FFN matmuls in NVFP4 on the tensor cores: the scheme Meta trained, and twice the prefill.

The DFlash-2 drafter (about 2.8B, 5 layers, NVFP4 weights) proposes a block of 16 tokens per step and the 30B checks every one, so answers are the same as without it.

### The tool-call fix

The day-0 `muse` tool parser decodes every argument as JSON, whatever the tool's schema says. A string parameter that looks like a number or a boolean, such as an order id `"546382"`, a postcode or `"true"`, reaches the client as `546382` or `true`. llama.cpp's parser follows the schema. `tools/patch_muse_parser.py` makes SGLang's do the same at image build time: when the schema allows a string, the value stays text. Numbers, booleans, arrays and objects are decoded as before. The build fails if the patched code has moved.

## Configuration

Copy `.env.example` to `.env` and uncomment what you want to change, then `docker compose up -d --wait` again.

| Variable | Default | |
|---|---|---|
| `FP4_BACKEND` | `flashinfer_cudnn` | `flashinfer_cutlass`, or `marlin` (W4A16, half the prefill). |
| `SPEC` | `dflash` | `none` turns the drafter off. Both lossless. |
| `DRAFT_TOKENS` | 16 | Tokens per draft block (Meta's value). |
| `REASONING_EFFORT` | empty | What a request without `reasoning_effort` gets. Empty keeps the template's `xhigh`. |
| `CONTEXT` | 262144 | Context per request (native: 1M+). |
| `PARALLEL` | 4 | Requests served at once. |
| `MEM_FRACTION` | 0.5 | Share of memory for weights, KV cache and CUDA graphs. |
| `PREFILL_CHUNK` | 8192 | Prefill chunk in tokens. |
| `PORT`, `HOST`, `SERVED_NAME` | 8888, 0.0.0.0, muse-glimmer | |
| `API_KEY` | empty | Bearer token, when set. |
| `RESTART` | `no` | `unless-stopped` to come back after a reboot. |
| `SGLANG_IMAGE`, `MODEL_REVISION`, `DRAFT_REVISION` | pinned | The image is built locally from `Dockerfile`. Re-run `tools/check.py` after a bump. |

## Speed

The kit's speed suite on the Spark, four requests at most, temperature 0, effort `xhigh`. Decode is weighted over code, prose, a tool call and a long prompt. The agent loop is a scripted tool-calling session that grows to about 20K tokens.

| Setup | Decode, tok/s | Code | Tool call | Dutch | Prefill at 27K tokens, tok/s | 4 requests at once, tok/s | Agent loop, steps/min (wait per step) |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp INT4, no drafting | 12.8 | 12.8 | 12.9 | 12.8 | 1,101 | 55 | 2.4 (2.7 s) |
| llama.cpp INT4, DFlash-2, 15 tokens | 34 | 40 | 48 | 31 | 1,080 | 88 | 6.1 (2.6 s) |
| llama.cpp INT4, DFlash-2, 7 tokens (`llama.cpp/` default) | 36.9 | 45.8 | 49.7 | 36.1 | 1,080 | 102 | |
| SGLang NVFP4, Marlin (SGLang's own pick) | 40.1 | 48.1 | 64.2 | 32.1 | 1,119 | 131 | 6.9 (2.6 s) |
| SGLang NVFP4, CUTLASS FP4 | 39.8 | 48.3 | 59.1 | 31.4 | 1,628 | 128 | 7.8 (1.5 s) |
| **SGLang NVFP4, cuDNN FP4** (default) | **39.5** | **51.8** | **61.2** | **29.4** | **2,142** | **134** | **7.7 (1.3 s)** |
| SGLang NVFP4, cuDNN FP4, 8-token blocks | 36.7 | 43.9 | 47.7 | 33.1 | 2,051 | 138 | 8.7 (1.4 s) |

Single runs; decode moves by about ±1 tok/s from run to run, and the agent loop by the number of tool calls the model makes. The prompt cache works in both engines: the same 8K prompt answers in 0.27 s the second time.

On llama.cpp the other lossless knobs didn't help: drafter p-min 0.3, n-gram drafting on top, a 2,048 or 4,096 micro-batch, or a full-size sliding-window cache.

## Notes

- **Memory.** 19.7 GB of weights with the vision encoder, 2.2 GB drafter, the rest of `MEM_FRACTION` goes to the KV pool and CUDA graphs: 56.5 GB on the GPU at 0.5. Only the 13 global-attention layers keep the whole context (2 KV heads); the other 39 use a 2,048-token sliding window.
- **Day-0 software.** The image is SGLang's build of a draft PR. Expect a pinned bump once Glimmer support lands in a release; check whether the tool-call fix is still needed then.
- **The API is open on the LAN** unless you set `API_KEY`.

## As an agent: benchmark results

Running. The same agent benchmark as the other models on this Spark, with the template's default `xhigh` effort, is in progress.

## Credits

- [Meta Superintelligence Labs](https://huggingface.co/meta-models) for Muse Glimmer 1.5, its NVFP4 and INT4 checkpoints and the DFlash-2 drafters (Apache 2.0). The weights are not in this repository.
- [SGLang](https://github.com/sgl-project/sglang) for the engine and the day-0 Glimmer image, [llama.cpp](https://github.com/ggml-org/llama.cpp) for the alternative.
- The shape of this repository follows [Qwen4-35B-A3B-DGX-Spark](https://github.com/dedene/Qwen4-35B-A3B-DGX-Spark) and [Nanbeige4.3-33B-DGX-Spark](https://github.com/dedene/Nanbeige4.3-33B-DGX-Spark).

## License

MIT, see [LICENSE](LICENSE). The model weights are Apache 2.0 by their authors.
