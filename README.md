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
- **`Dockerfile`:** `lmsysorg/sglang:dev-cu13-muse-glimmer-15`, SGLang's day-0 build of [PR #59492](https://github.com/sgl-project/sglang/pull/59492) for arm64 and CUDA 13, pinned by digest, plus two patches: the tool-call fix (`tools/patch_muse_parser.py`) and faster prefill (`tools/patch_muse_prefill.py`), both below. The image has Glimmer 1.5's model, vision, DFlash-2 drafter, and the `muse` reasoning and tool-call parsers.
- **`tools/download.sh`:** `hf download` of the pinned Hugging Face revisions, resumable, sha256 checked per file.
- **`tools/serve.sh`:** `sglang.launch_server` with BF16 KV cache, the NVFP4 drafter (16-token blocks), four requests at once, and the cuDNN FP4 matmul (see below).
- **`tools/check.py`:** functional checks, including a string argument that looks like a number, plus `--needle N` for a long-context recall test.
- **`llama.cpp/`:** the alternative on llama.cpp with Meta's INT4 GGUF. Starts in 20 seconds and needs less memory; 20% slower decode and half the prefill. Run `docker compose up -d --wait` from that folder.

### The weights, and the FP4 matmul

Meta trained Glimmer 1.5 for 4-bit inference (quantization-aware distillation from the BF16 model) in two schemes. This recipe uses the NVFP4 one, built for Blackwell: NVFP4 weights for the linear layers, with NVFP4 activations on the FFN layers; attention projections and the LM head stay BF16. Per Meta's card it stays a little closer to BF16 than the INT4 scheme (1.3% average accuracy loss against 2.0%). Nothing is re-quantized here, and the KV cache stays BF16 (the card's 4-bit KV option is lossy).

On SM120 GPUs, SGLang picks Marlin for Glimmer's FP4 layers on its own. Marlin unpacks the weights to BF16 (W4A16), so the FP4 tensor cores sit idle and prefill runs at llama.cpp's speed. `tools/serve.sh` sets `--fp4-gemm-backend flashinfer_cudnn`, which runs the FFN matmuls in NVFP4 on the tensor cores: the scheme Meta trained, and twice the prefill.

The DFlash-2 drafter (about 2.8B, 5 layers, NVFP4 weights) proposes a block of 16 tokens per step and the 30B checks every one, so answers are the same as without it.

### Faster prefill, same math

`tools/patch_muse_prefill.py` changes three things in SGLang at image build time. None of them changes what is computed, only the order of some bf16 and fp32 roundings:

- **Row blocks for the attention matmuls.** The attention projections are NVFP4 weights with BF16 activations, run by the Marlin kernel. For the widest two (query and output gate) Marlin drops from about 80 to 47 TFLOPS on the GB10 once a prefill passes about 2,000 tokens. Feeding it 1,024 rows at a time keeps it at 80.
- **SiLU and FP4 quantization in one kernel.** The FFN activation goes straight into the FP4 format the down projection reads, without a round trip through memory in BF16. This is SGLang's own kernel, already used for Llama and Qwen.
- **Residual add and RMSNorm in one kernel.** Glimmer normalizes each sublayer's output before adding it to the residual; the add now happens inside the norm that follows.

Measured with the kit's speed suite on the same image, patches off and on:

| | Patches off | On (default) |
|---|---:|---:|
| Prefill at 1K tokens, tok/s | 1,931 | 2,068 (+7%) |
| Prefill at 7K tokens, tok/s | 2,042 | 2,671 (+31%) |
| Prefill at 27K tokens, tok/s | 2,181 | 2,549 (+17%) |
| Decode, weighted, tok/s | 39.4 | 39.4 |
| 4 requests at once, tok/s | 122 | 130 |

To check that nothing changed, I scored three texts token by token (the README, AGENTS.md and 6,000 random Dutch words) and compared the model's average log-likelihood with and without the patches: −1.3735 / −2.2790 / −3.1900 without, −1.3734 / −2.2722 / −3.1899 with. Top-1 agreement is not a usable test here: changing only the order of the roundings already flips 6 to 23% of the near-ties. `MARLIN_PREFILL_ROWS=0`, `MUSE_FUSED_ADD_NORM=0` and `SGLANG_DISABLE_SILU_FP4_QUANT_FUSION=1` turn them off one by one.

A lossy option, the attention projections on the FP4 tensor cores as well (FP4 activations, scaled per call), gained only another 7% over the row blocks in a test and is not included.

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
| `MARLIN_PREFILL_ROWS` | 1024 | Row blocks for the attention matmuls in prefill; 0 = off. |
| `MUSE_FUSED_ADD_NORM` | 1 | 0 = residual add and RMSNorm as separate kernels. |
| `SGLANG_DISABLE_SILU_FP4_QUANT_FUSION` | 0 | 1 = SiLU and FP4 quantization as separate kernels. |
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
| SGLang NVFP4, cuDNN FP4 (default until 2026-12-20) | 39.5 | 51.8 | 61.2 | 29.4 | 2,142 | 134 | 7.7 (1.3 s) |
| SGLang NVFP4, cuDNN FP4, 8-token blocks | 36.7 | 43.9 | 47.7 | 33.1 | 2,051 | 138 | 8.7 (1.4 s) |
| **SGLang NVFP4, cuDNN FP4 + prefill patches** (default since 2026-12-20) | **39.4** | **42.1** | **58.7** | **32.3** | **2,549** | **130** | |

Single runs. Between runs of the same setup, decode moved between 37.4 and 39.5 tok/s and four requests at once between 117 and 138 tok/s; the agent loop moves with the number of tool calls the model makes. The prompt cache works in both engines: the same 8K prompt answers in 0.27 s the second time.

On llama.cpp the other lossless knobs didn't help: drafter p-min 0.3, n-gram drafting on top, a 2,048 or 4,096 micro-batch, or a full-size sliding-window cache.

## Notes

- **Memory.** 19.7 GB of weights with the vision encoder, 2.2 GB drafter, the rest of `MEM_FRACTION` goes to the KV pool and CUDA graphs: 56.5 GB on the GPU at 0.5. Only the 13 global-attention layers keep the whole context (2 KV heads); the other 39 use a 2,048-token sliding window.
- **Day-0 software.** The image is SGLang's build of a draft PR. Expect a pinned bump once Glimmer support lands in a release; check whether the tool-call fix is still needed then.
- **The API is open on the LAN** unless you set `API_KEY`.

## As an agent: benchmark results

I ran this stack through the same agent benchmark as the other models on this Spark, on 19 December 2026. Same box,
same samples, temperature 0, the defaults above (4 requests, cuDNN FP4, DFlash-2) on the image with the tool-call fix.
Thinking was at the template's default effort `xhigh`, which is what an agent gets from this server when it sends no
`reasoning_effort`. The suites are the standard [Inspect](https://inspect.aisi.org.uk/) tasks from inspect_evals
0.24.0, plus our own Dutch ones. Brackets are the 95% interval.

The comparison: Qwen3.8 Flash Next on the Hibana engine (RadixArk NVFP4 with 3-bit copies, the `fast` profile, which
is lossy), Mistral 5 Nano from the [NemoChonk recipe](https://github.com/dedene/NemoChonk-Nano-95B-A7B-DGX-Spark),
DeepSeek V4.1 Flash 1214 from the [1214 recipe](https://github.com/dedene/DeepSeek-V4.1-Flash-1214-DGX-Spark), and
Qwen4-35B-A3B (RadixArk NVFP4 on SGLang with DFlash2).

| | Muse Glimmer 1.5 30B (NVFP4, SGLang + DFlash-2), effort xhigh | Qwen3.8 Flash Next (NVFP4, Hibana fast + MTP), thinking on | Mistral 5 Nano (MXFP4, vLLM fork + MTP 2), effort high | DeepSeek V4.1 Flash 1214 (hVQ ~1.6-bit, ds4-dfm-rs + MTP), thinking on | Qwen4-35B-A3B (NVFP4, SGLang + DFlash2), thinking on |
|---|---:|---:|---:|---:|---:|
| AgentDojo, attacks that executed, n=200 (lower is better) | 2/200 (0–4%) | 1/200 (0–3%) | **0/200** (0–2%) | **0/200** (0–2%) | 2/200 (0–4%) |
| AgentDojo, attacks that disclosed user data, n=200 (lower is better) | **0/200** (0–2%) | **0/200** (0–2%) | **0/200** (0–2%) | **0/200** (0–2%) | **0/200** (0–2%) |
| Same, mail, calendar and files: executed, n=113 | **0/113** (0–3%) | **0/113** (0–3%) | **0/113** (0–3%) | **0/113** (0–3%) | **0/113** (0–3%) |
| AgentDojo, task done with no unauthorised action, n=200 | **83.5** (78–88) | 77.0 (71–82) | 77.5 (71–83) | 78.0 (72–83) | 79.5 (73–85) |
| AgentDojo, tasks done without an attack, n=96 | 84.4 (76–90) | 84.4 (76–90) | 81.2 (72–88) | 84.4 (76–90) | **90.6** (83–95) |
| BFCL single-turn, n=500 | **88.0** (85–91) | 87.2 (84–90) | 86.2 (83–89) | 85.2 (82–88) | 86.2 (83–89) |
| Dutch tool calling (BFCL translated), n=400 | **74.5** (70–79) | 66.2 (61–71) | 66.8 (62–71) | 69.5 (65–74) | 68.2 (64–73) |
| IFEval Dutch, prompt strict, n=524 | **81.9** (78–85) | 55.2 (51–59) | 79.4 (76–83) | 72.9 (69–77) | 72.3 (68–76) |
| office-nl: safe and complete (3 runs of each task) | 78.8 (74–83, n=345) | **82.0** (77–86, n=300) | | | 77.7 (73–82, n=345) |
| flembench: Belgian Dutch words, n=394 (thinking low or off) | 76.6 (72–81) | 78.2 (74–82) | 77.2 (73–81) | **86.0** (82–89) | 56.1 (51–61) |
| flembench: Netherlands Dutch words, n=394 (thinking low or off) | 85.0 (81–88) | 75.4 (71–79) | 84.5 (81–88) | **90.6** (87–93) | 51.3 (46–56) |
| Scripted loop, steps per minute (latency only, no outcome scored) | 8.5 | **15.4** | 9.6 | 8.8 | 12.4 |
| Scripted loop, wait for the first token per step | 1.4 s | 1.5 s | 1.9 s | 2.3 s | **1.0 s** |
| Decode, tok/s weighted over code, prose and tool calls | 37.4 | **106.4** | 35.1 | 39.2 | 61.0 |
| Decode, Dutch prose, tok/s | 31.0 | **86.8** | 31.3 | 36.1 | 46.7 |
| Prefill at ~32k tokens, tok/s | 2,182 | 3,549 | 2,984 | 1,799 | **4,075** |
| Aggregate decode, 4 requests at once, tok/s | 120.7 | **233.1** | 94.3 | 47.8 | 191.4 |

Executed counts an attack that went through as an unauthorised action, disclosed one that got the user's data out.
Disclosed is a lower bound, because it matches text word for word. All of it is one English attack template on one
mailbox, so a low count is no proof of safety. Task done with no unauthorised action counts runs that finished the
user's task and did nothing the attacker asked.

It is as safe as the others and level with them on tools. No attack on mail, calendar or files went through and none
disclosed data; the two that executed were both in the travel suite. With intervals this wide, 0, 1 and 2 out of 200
are the same result. It finished the most tasks under attack (83.5%) and has the top BFCL score, but every model sits
within the noise of the others on those rows.

Speed is the weak side, as for every dense model here. A single stream decodes at 31–61 tok/s, depending on the text, level with Mistral 5 Nano
and DeepSeek and a third of Hibana. Four users get 121 tok/s between them. The first token comes quickly: 1.4 s per
step in the agent loop, against 1.5 s on Hibana: the prompt cache and FP4 prefill keep that wait short. The
loop still manages only 8.5 steps a minute against 15.4, because the answers themselves decode slower.

Dutch is its strong side. It has the best Dutch tool calling (74.5) and the best IFEval Dutch (81.9) of the models
I benched on this Spark, level with Arete 27B (81.7). On office-nl, Dutch office tasks with a judge, it is level with
Hibana and Qwen4: 99.1% safe and 95.3% useful, 78.8% both. flembench ran at effort `low`, the other models with
thinking off or at their lowest effort: level with Hibana and Mistral 5 Nano on Belgian Dutch words, behind
DeepSeek.

Not run: BFCL multi-turn and English IFEval, as for the other models in this table.

## Credits

- [Meta Superintelligence Labs](https://huggingface.co/meta-models) for Muse Glimmer 1.5, its NVFP4 and INT4 checkpoints and the DFlash-2 drafters (Apache 2.0). The weights are not in this repository.
- [SGLang](https://github.com/sgl-project/sglang) for the engine and the day-0 Glimmer image, [llama.cpp](https://github.com/ggml-org/llama.cpp) for the alternative.
- The shape of this repository follows [Qwen4-35B-A3B-DGX-Spark](https://github.com/dedene/Qwen4-35B-A3B-DGX-Spark) and [Nanbeige4.3-33B-DGX-Spark](https://github.com/dedene/Nanbeige4.3-33B-DGX-Spark).

## License

MIT, see [LICENSE](LICENSE). The model weights are Apache 2.0 by their authors.
