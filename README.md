# Muse Glimmer 1.5 30B on a single DGX Spark (llama.cpp + DFlash-2, Docker Compose)

Serve [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) on one NVIDIA DGX Spark with llama.cpp. One command builds llama.cpp for the GB10, downloads Meta's own 4-bit GGUF, its DFlash-2 drafter and the vision projector, and starts an OpenAI-compatible API with reasoning, tool calls and image input.

Muse Glimmer 1.5 is a dense 30B model from Meta Superintelligence Labs for agentic and coding work, with image input and a 1M+ context window. Dense matters on the Spark: every token reads the full 15.7 GB of weights through about 273 GB/s of memory bandwidth, so plain decoding runs at 12.8 tok/s. Meta's DFlash-2 drafter brings one request to 33 tok/s on average and four requests to 90 tok/s together, without changing the output.

**Hardware:** DGX Spark (GB10, sm_121, aarch64), driver 580, CUDA 13, Docker with the NVIDIA Container Toolkit and Compose v2. About 25 GB free disk for the weights, plus about 3 GB for the built image. With the default 262K context the server takes about 24 GB of the Spark's memory.

## Quickstart

```bash
git clone https://github.com/dedene/Muse-Glimmer-1.5-30B-DGX-Spark.git
cd Muse-Glimmer-1.5-30B-DGX-Spark
docker compose up -d --wait     # build llama.cpp (first run, ~10 min), download 19.2 GB, load, wait until healthy
tools/check.py                  # model id, reasoning effort, tool call and round trip, streaming, Dutch, an image
docker compose down
```

The downloads check their sha256; `up --wait` returns once `/health` answers. Once built and downloaded, a start takes about 20 seconds.

The API is at `http://<spark-ip>:8888/v1`, model `muse-glimmer`. llama-server answers whatever model id a client sends.

```bash
curl http://<spark-ip>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "muse-glimmer",
  "messages": [{"role": "user", "content": "Write a Python function that merges overlapping intervals."}],
  "reasoning_effort": "high"
}'
```

The model always reasons before it answers. The reasoning comes back in `message.reasoning_content`. `reasoning_effort` sets how much: `low`, `medium`, `high` or `xhigh`. The chat template defaults to `xhigh`; the card recommends `high` or `xhigh` for coding and agent work. There is no off switch: `low` is the shortest (a sum takes about 40 tokens). The server samples with the card's settings (temperature 1.0, top_p 0.95, top_k 64).

## How it is put together

- **`compose.yaml`:** `download` fetches the pinned GGUFs and checks them, then `muse-glimmer` serves. A healthcheck hits `/health`.
- **`Dockerfile`:** builds `llama-server` from ggml-org/llama.cpp b13502 (`fc811bad2`) for sm_121a, static, API only. Support for Glimmer 1.5's vision projector landed in llama.cpp on 18 December 2026 ([#35153](https://github.com/ggml-org/llama.cpp/pull/35153)), after the newest official CUDA 13 image (b13449). Once an official image at b13502 or later is out, this file goes and compose pins that image.
- **`tools/download.sh`:** curl of the pinned Hugging Face revision, resumable, sha256 checked.
- **`tools/serve.sh`:** `llama-server` with all layers on the GPU, flash attention, `--jinja` for the chat template and tool calls, the DFlash-2 drafter, the vision projector, and one KV pool shared by all slots (`--kv-unified`).
- **`tools/check.py`:** functional checks, plus `--needle N` for a long-context recall test.

### The weights

Meta trained Glimmer 1.5 for 4-bit inference (quantization-aware distillation from the BF16 model) and publishes the result in several formats. This recipe uses Meta's GGUF: per Meta, the trained INT4 codes (group size 256) sit losslessly in `Q4_K`, with each group's scale and offset repeated across sub-blocks. Nothing is re-quantized here. The KV cache stays f16; the card's 4-bit KV option is lossy and needs a custom build.

The DFlash-2 drafter (about 2.8B, 5 layers) proposes up to 15 tokens per step and the 30B checks every one, so answers are the same as without it.

## Configuration

Copy `.env.example` to `.env` and uncomment what you want to change, then `docker compose up -d --wait` again.

| Variable | Default | |
|---|---|---|
| `SPEC` | `dflash` | `none` turns the drafter off. Both lossless. |
| `SPEC_DRAFT_MAX` | 15 | Tokens drafted per step (the card's value). |
| `VISION` | `on` | `off` skips the 1.7 GB projector. No video: the image has no ffmpeg. |
| `REASONING_EFFORT` | empty | What a request without `reasoning_effort` gets. Empty keeps the template's `xhigh`. |
| `CONTEXT` | 262144 | Context llama-server allocates (native: 1M+). Slots share it. |
| `PARALLEL` | 4 | Server slots, for concurrent requests. |
| `UBATCH` | empty | Prefill micro-batch; empty keeps llama.cpp's default. |
| `TEMP`, `TOP_P`, `TOP_K`, `MIN_P` | 1.0, 0.95, 64, 0 | Server defaults; a request can override them. |
| `PORT`, `HOST`, `SERVED_NAME` | 8888, 0.0.0.0, muse-glimmer | |
| `API_KEY` | empty | Bearer token, when set. |
| `RESTART` | `no` | `unless-stopped` to come back after a reboot. |
| `LLAMA_CPP_IMAGE`, `MODEL_REVISION` | pinned | Re-run `tools/check.py` after a bump. |

## Speed

Four slots sharing 262K of context, the kit's speed suite, temperature 0. Decode is weighted over code, prose, a tool call and a long prompt. The agent loop is a scripted tool-calling session that grows to about 20K tokens.

| Setting | Decode, tok/s | Code | Tool call | Dutch | Prefill at 27K tokens, tok/s | 4 requests at once, tok/s | Agent loop, steps/min |
|---|---:|---:|---:|---:|---:|---:|---:|
| No drafting | 12.8 | 12.8 | 12.9 | 12.8 | **1,101** | 55.4 | 2.4 |
| **DFlash-2, 15 tokens** (default) | **33.1** | **38.3** | **44.8** | **30.6** | 1,080 | **90.1** | **6.1** |

The drafter makes one request 2.6 times as fast, and four requests 1.6 times. Prefill doesn't change. The prompt cache works: the same 8K prompt answers in 0.22 s the second time, against 12.2 s cold, so each agent step only pays for its new tokens (about 2.7 s per step here).

## Notes

- **Memory.** 15.7 GB of weights, 1.9 GB drafter, 1.7 GB vision projector. Only the 13 global-attention layers keep the whole context (2 KV heads, about 13 KB per token in f16); the other 39 use a 2,048-token sliding window. Measured with 262K context and 4 slots: 23.9 GB on the GPU.
- **Long context.** `tools/check.py --needle 120000` finds the key at 100,714 tokens (this tokenizer) in 105 s.
- **Prefix sharing between slots is off.** llama.cpp can't share a prompt between slots with a sliding window unless `--swa-full`; within one slot the cache works.
- **The API is open on the LAN** unless you set `API_KEY`.

## As an agent: benchmark results

Running. The same agent benchmark as the other models on this Spark, with the template's default `xhigh` effort, is in progress.

## Credits

- [Meta Superintelligence Labs](https://huggingface.co/meta-models) for Muse Glimmer 1.5, its GGUF and the DFlash-2 drafter (Apache 2.0). The weights are not in this repository.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for the engine, the Glimmer architecture, the DFlash drafting and the vision projector.
- The shape of this repository follows [Nanbeige4.3-33B-DGX-Spark](https://github.com/dedene/Nanbeige4.3-33B-DGX-Spark) and [Kolibri-1.1-DGX-Spark](https://github.com/dedene/Kolibri-1.1-DGX-Spark).

## License

MIT, see [LICENSE](LICENSE). The model weights are Apache 2.0 by their authors.
