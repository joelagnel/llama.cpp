# Running clawma-0.1: recipes and comparisons

## Table of Contents

- [Build](#build)
- [Checkpoints](#checkpoints)
- [Recipe A: fastest prefill (NVFP4 + BF16), frozen for clawma-0.1](#recipe-a-fastest-prefill-nvfp4--bf16-frozen-for-clawma-01)
- [Recipe B: most accurate (Q4_K_XL), recommended](#recipe-b-most-accurate-q4_k_xl-recommended)
- [Flags explained](#flags-explained)
- [Configuration ledger](#configuration-ledger)
- [Comparison: upstream llama.cpp, clawma-0.1 and HyperFlare](#comparison-upstream-llamacpp-clawma-01-and-hyperflare)
  - [Decode and concurrency](#decode-and-concurrency)
  - [Cold prefill](#cold-prefill)
  - [Accuracy](#accuracy)
- [Caveats](#caveats)

## Build

```
git clone -b clawma-0.1 https://github.com/joelagnel/llama.cpp clawma.cpp && cd clawma.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=<arch>
cmake --build build -j --target llama-server llama-bench llama-perplexity
```

`<arch>` is `121a-real` on DGX Spark (GB10). Built and measured only on DGX Spark (Linux aarch64, CUDA 13.0). On Windows use the same CMake options with Visual Studio or Ninja.

## Checkpoints

| Role | File | Source |
|---|---|---|
| Target, accurate | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (2 shards, 33.8 GiB) | `hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*"` |
| Target, fast prefill | `Qwen4-35B-A3B-NVFP4-nvidia.gguf` (41.3 GiB) | `nvidia/Qwen4-35B-A3B-NVFP4`, converted (below) |
| Draft (MTP head) | `mtp-Qwen4-35B-A3B-Q4_K.gguf` (1.5 GiB) | `hf download unsloth/Qwen4-35B-A3B-GGUF "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"`, the exact file used for every measurement |
| Draft vocabulary | `clawma/vocab-65536.json` | in this tree |

Converting the NVIDIA NVFP4 checkpoint:

```
hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir nvfp4-hf
# the converter rejects mtp.* entries in "quantized_layers"; drop them (no-op if there are none)
python - <<'PY'
import json
for f, key in (("nvfp4-hf/config.json", "quantization_config"), ("nvfp4-hf/hf_quant_config.json", "quantization")):
    j = json.load(open(f))
    q = j.get(key, {}).get("quantized_layers")
    if isinstance(q, dict):
        j[key]["quantized_layers"] = {k: v for k, v in q.items() if not k.startswith("mtp.")}
    elif isinstance(q, list):
        j[key]["quantized_layers"] = [k for k in q if not str(k).startswith("mtp.")]
    json.dump(j, open(f, "w"), indent=2)
PY
pip install -r requirements/requirements-convert_hf_to_gguf.txt
python convert_hf_to_gguf.py nvfp4-hf --outfile Qwen4-35B-A3B-NVFP4-nvidia.gguf --outtype auto --no-mtp
```

The community NVFP4 checkpoint (the one HyperFlare serves) does not convert: its PLE n-gram tables are NVFP4 without `weight_scale_2`.

## Recipe A: fastest prefill (NVFP4 + BF16), frozen for clawma-0.1

```
M=/path/to/models
LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1 build/bin/llama-server \
  -m  $M/Qwen4-35B-A3B-NVFP4-nvidia.gguf \
  -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --spec-draft-vocab clawma/vocab-65536.json \
  --act-type bf16 -b 2048 -ub 2048 \
  -kvu -np 16 -c 262144 \
  --chat-template-kwargs '{"preserve_thinking": true}' \
  --host 127.0.0.1 --port 8080
```

For a single user use `-np 1 -c 65536`. Windows PowerShell: `$env:LLAMA_RAGGED=1; $env:LLAMA_RS_REPLAY=1` first, then `build\bin\llama-server.exe` with the same flags.

This recipe trades accuracy for prefill speed: NVFP4 weights are measurably less accurate than Q4_K_XL (see [Accuracy](#accuracy)).

## Recipe B: most accurate (Q4_K_XL), recommended

```
M=/path/to/models
LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1 build/bin/llama-server \
  -m  $M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --spec-draft-sampling probabilistic --backend-sampling \
  --temp 1 --top-p 0.95 --top-k 20 --min-p 0 \
  --spec-draft-vocab clawma/vocab-65536.json \
  --act-type bf16 -b 4096 -ub 4096 \
  -kvu -np 16 -c 262144 --load-mode none \
  --chat-template-kwargs '{"preserve_thinking": true}' \
  --host 127.0.0.1 --port 8080
```

- **Accuracy:** `--act-type bf16` costs a mean KLD of 1.09x the noise floor. Drop it and the batch flags for logits identical to upstream, at about 30% slower prefill.
- **Build:** `--backend-sampling` needs the branch tip, not the `clawma-0.1` tag. The tag crashes with it under concurrency ([PATCHES.md](PATCHES.md#6-fixes-for-backend-sampling-with-graph-arenas)).
- **Mostly code:** `--spec-draft-n-max 4` is 6% faster on code and 3% slower on prose.

The probabilistic drafts and sampling were measured only with Recipe B ([qwen4/RESULTS.md](qwen4/RESULTS.md#sampling-and-probabilistic-drafts)). Recipe A keeps the settings it was frozen with.

## Flags explained

| Flag | Why |
|---|---|
| `LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1` + `-kvu` | Ragged batching (PR #32337). All three together. The main concurrency win. |
| `--spec-type draft-mtp --spec-draft-n-max 3` | MTP speculative decoding, 3 drafts. With greedy drafts, 3 to 6 measure the same on code (SpeedBench C=1 107.3 to 107.8 per user) and 7 drops to 100.1. With probabilistic drafts, longer is faster on code but slower on prose, and 3 is the best balance. Fixed length, no adaptive length (adaptive measured -22% at C=16). |
| `--spec-draft-sampling probabilistic` | Rejection sampling of the drafts. It keeps the target distribution and accepts more drafts than the default greedy match: +5% on code, +4% on prose, +1.9% in AgentPerf. |
| `--backend-sampling` | Target sampling on the GPU. +4.6% end to end in AgentPerf; neutral on single-request code and prose. |
| `--spec-draft-vocab clawma/vocab-65536.json` | Reduced draft LM head (PR #31031). Draft only; target output unchanged. |
| `--act-type bf16 -b 2048 -ub 2048` | BF16 activations (PR #33975) with a larger physical batch for prefill. At the default `-ub 512` the gain is small. Recipe B uses `-b 4096 -ub 4096`: 4% faster prefill than 2048 and no measurable change elsewhere. |
| `--load-mode none` | Loads the GGUF without memory-mapping, so the 10.7 GiB PLE table stays in RAM ([qwen4/SERVING.md](qwen4/SERVING.md#ple-tables-and-load-mode)). `--no-mmap` is not accepted. |
| `-np 16 -c 262144` | 16 slots sharing one 262,144-token cache (`-kvu`). Each slot can use the whole context; the limit is the total across the active requests. |
| `--chat-template-kwargs '{"preserve_thinking": true}'` | From the NVIDIA DGX Spark recipe for MTP. |
| `--temp 1 --top-p 0.95 --top-k 20 --min-p 0` | Qwen4 model-card sampling; the GGUF defaults differ only in `min-p 0.05`. The comparison below used the defaults. |

## Configuration ledger

Every setting tried on Qwen4-35B-A3B (Q4_K_XL unless the row says otherwise), with the measurement behind the decision. DGX Spark GB10, single runs (noise 1 to 4%). Patches are in [PATCHES.md](PATCHES.md).

| Setting | Values tried | Measured effect | Decision |
|---|---|---|---|
| `LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1` + `-kvu` | on / off | SpeedBench C=4 aggregate +84%, C=16 +24% | on |
| `--spec-draft-vocab` | none, 65,536 ids, 106,000 ids | single slot +20% and +13% | 65,536 |
| Draft model | MTP Q4_K / Q8_0 / BF16, DFlash2 (RadixArk, incoai) | DFlash2 n=5: +13% single long output, -10% AgentPerf end to end; MTP precision does not change acceptance | MTP Q4_K ([qwen4/RESULTS.md](qwen4/RESULTS.md#draft-model-study)) |
| Adaptive draft length | on / off | SpeedBench C=16 -22% | off |
| `--spec-draft-sampling` | greedy, probabilistic | SpeedBench C=1 +5%, essays +4%, AgentPerf end to end +1.9% | probabilistic |
| `--spec-draft-n-max` (probabilistic) | 2, 3, 4, 5 | code 99.0 / 106.4 / 112.9 / 115.9, prose 75.4 / 75.3 / 72.7 / 64.7 tok/s; greedy drafts flat from 3 to 6, 7 is -7% | 3 |
| `--backend-sampling` | off, on | neutral on single-request code and prose, AgentPerf end to end +4.6% (decode +6.5%) | on |
| `--min-p` | 0.05 (GGUF default), 0 | AgentPerf -0.5% (noise) | 0, the model card |
| `--act-type` | f32, bf16 | 8k prefill +23% at `-ub 2048` (2,371 -> 2,907), +42% with the batch change from 512 (2,098 -> 2,969); AgentPerf end to end +8.1%; decode -2%; mean KLD 1.09x the noise floor | bf16 |
| `-ub` with BF16 (`llama-bench` 8k) | 1024, 2048, 4096 | 3,353 / 3,551 / 3,594 tok/s; server 8k cold prefill 2,969 at 2048, 3,091 at 4096; nothing else measurable | 4096 (`-b 4096`) |
| `--load-mode` | auto (mmap), none | keeps the 10.7 GiB PLE table in RAM under memory pressure; same speed (110 vs 107.8 tok/s) | none |
| `-np` (always-on server) | 1, 2 | with 1 slot a 329-token title request delayed an essay by 4.9 s; with 2 both ran at about 104 tok/s | 2 (benchmarks use as many slots as streams) |
| `-b` / `-ub` 8192 | 4096, 8192 | `llama-bench` 8k prefill 3,821 -> 3,757 (-1.7%), 16k 3,722 -> 3,670: twice the tokens per expert does not help the MoE matmuls | 4096 |
| `--cache-ram` / `--ctx-checkpoints` | 8192 / 32 (defaults), 0 / 0 | 0 / 0: AgentPerf single 80.4 to 28.2 end-to-end, TTFT p50 434 to 3,920 ms, no prefix reuse at all | defaults |
| Weights | UD-Q4_K_XL, NVFP4-HQ, NVIDIA NVFP4 (BF16 dense), NVFP4 experts + Q4_K / Q8_0 dense | NVFP4-HQ: server 8k prefill +5% (3,313 -> 3,477), `llama-bench` prefill +7%, decode +3%, mean KLD 0.036 -> 0.064; NVIDIA: decode 37 tok/s (BF16 dense); hybrids: prefill unchanged, KLD 0.083 to 0.101 | NVFP4-HQ ([qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2)) |
| `GGML_CUDA_MMQ_PREC` (NVFP4 activations) | FP4 (default), q8 | q8: KLD 0.064 -> 0.045 on NVFP4-HQ but 8k prefill 4,235 -> 3,863 (-9%) | FP4 |
| `GGML_CUDA_NVFP4_GROUPED` (build with `-DGGML_CUDA_NVFP4_GROUPED=ON`) | 0, 1 | server 8k prefill +1.8% (3,484 -> 3,547), `llama-bench` 8k +2.7%, decode unchanged, KLD 0.0645 -> 0.0636; about 6 GB more memory | 1 ([PATCHES.md](PATCHES.md#11-cutlass-grouped-gemm-for-the-nvfp4-experts)) |
| Client `maxTokens` (OpenClaw) | 8,192, 32,768 | at 8,192 an all-reasoning reply hit the limit and failed | 32,768 ([qwen4/SERVING.md](qwen4/SERVING.md#client-output-limit-maxtokens)) |

## Comparison: upstream llama.cpp, clawma-0.1 and HyperFlare

DGX Spark GB10, Qwen4-35B-A3B, single runs, default sampling. Upstream llama.cpp is master `6a72ead81` with the same MTP recipe (Q4_K_XL, 3 drafts). HyperFlare is `flare` 0.7.7 serving a core exported from the community NVFP4 checkpoint with its default MTP (up to 5 drafts) at max concurrency 16. Tools: AIPerf 0.12.0 SpeedBench coding split, agentperf-local 0.4.0 AA AgentPerf (`agentperf-default-v1`, 168 turns); see [TOOLS.md](TOOLS.md).

### Decode and concurrency

| Test | Upstream llama.cpp | clawma-0.1, Q4_K_XL | clawma-0.1, Q4_K_XL + BF16 | clawma-0.1, Recipe A (NVFP4 + BF16) | HyperFlare |
|---|---|---|---|---|---|
| SpeedBench C=1, per user tok/s | 91.3 | 107.8 | 105.6 | pending | 92.3 |
| SpeedBench C=4, aggregate tok/s | 91.4 | 179.0 | 172.0 | pending | 172.6 |
| SpeedBench C=16, aggregate tok/s | 218.1 | 275.0 | 278.7 | pending | 328.2 |
| AgentPerf single, output tok/s | 94.9 | 111.6 | 111.4 | pending | 96.0 |
| AgentPerf single, end-to-end tok/s | 67.2 | 75.4 | 76.2 | pending | 84.5 |
| AgentPerf single, TTFT p50 ms | 446 | 449 | 447 | pending | 190 |
| AgentPerf 4 parallel replays, aggregate tok/s | 94.8 | 100.5 | not run | pending | 127.6 |

The Q4_K_XL + BF16 column was measured at `-ub 512` with 4 drafts, except C=16 (278.7), which is at `-ub 2048` with 3 drafts.

Recipe B as written above, with probabilistic drafts and model-card sampling: SpeedBench C=1 111.2, C=4 193.2, C=16 306.0; AgentPerf single output 111.2, end to end 81.6, TTFT p50 411 ms; 4 parallel replays 114.5; cold 8k prefill 2,969. Those numbers are at `-b 2048 -ub 2048`; the 4096 batch above measured 107.0, 189.3, 308.8, 111.1, 81.9, 408 ms, 115.3 and 3,091. Where each gain comes from is in [qwen4/RESULTS.md](qwen4/RESULTS.md#where-the-gains-come-from).

With the CUDA fusions of [PATCHES.md](PATCHES.md#7-fused-hc_post-and-the-next-hc_mix-norm) sections 7 to 9 (build `clawma-0.1-hc`, same flags), measured back to back against the build without them:
- **Cold 8k prefill:** 3,075 → 3,193 tok/s (+3.8%).
- **AgentPerf single, end to end:** 82.4 for both.
- **SpeedBench C=1:** 107.0 → 107.8 per user.
- **SpeedBench C=4:** 195.5 → 193.0.
- **SpeedBench C=16:** 312.4 → 311.4.
- **AgentPerf, 4 parallel replays:** 116.6, against 115.3 earlier.

C=16 varies widely between runs: one run of the new build gave 259.5, and the back-to-back rerun gave 311.4. A `llama-bench` sweep of 16 to 256 tokens showed no slowdown at decode batch sizes.

Adding section 10 (dense cuBLAS, build `clawma-0.1-hc2`, deployed), measured back to back against `clawma-0.1-hc`:
- **Cold 8k prefill:** 3,170 → 3,313 tok/s (+4.5%).
- **AgentPerf single, end to end:** 80.9 → 82.9.
- **SpeedBench C=1:** 110.5 → 110.8 per user.

Against the build of the morning (3,075), 8k server prefill is up 7.7%.

NVFP4-HQ weights (sections 7 to 10, `clawma-0.1-hc2`) replaced Q4_K_XL in the service: cold 8k prefill 3,313 -> 3,477 (+5%), AgentPerf single 82.9 -> 81.0 end to end, 4 parallel replays 116.6 -> 118.9, SpeedBench C=1 109.1, C=4 192.0, C=16 305.5 (all within noise). Mean KLD against BF16 rises from 0.036 to 0.064 (accepted).

Adding section 11 (grouped NVFP4 expert GEMM, build `clawma-0.1-grp` with `GGML_CUDA_NVFP4_GROUPED=1`, deployed), measured back to back against `clawma-0.1-hc2` on NVFP4-HQ:
- **Cold 8k prefill:** 3,484 -> 3,547 tok/s (+1.8%).
- **AgentPerf single, end to end:** 80.7 -> 79.9 (noise).
- **SpeedBench C=1:** 108.5 -> 108.2 per user.

### Cold prefill

8,192-token prompt, concurrency 1, through the server (prompt length divided by TTFT p50):

| Configuration | tok/s | Share of HyperFlare 0.7.9 |
|---|---|---|
| Upstream llama.cpp, Q4_K_XL | 2,006 | 28% |
| clawma-0.1, Q4_K_XL, default batch | 2,098 | 29% |
| clawma-0.1, Q4_K_XL, `-ub 2048` | 2,371 | 33% |
| clawma-0.1, Q4_K_XL + BF16, `-ub 2048` | 2,907 | 40% |
| clawma-0.1, Q4_K_XL + BF16, `-ub 4096` | 3,097 | 43% |
| clawma-0.1-hc, Recipe B with the CUDA fusions (sections 7 to 9 of [PATCHES.md](PATCHES.md)) | 3,193 | 44% |
| clawma-0.1-hc2, Recipe B with sections 7 to 10 | 3,313 | 46% |
| clawma-0.1, NVFP4, `-ub 2048` | 1,776 | 25% |
| clawma-0.1, Recipe A (NVFP4 + BF16, `-ub 2048`) | 3,406 | 47% |
| clawma-0.1-hc2, Recipe B on NVFP4-HQ (back to back with the next row) | 3,484 | 48% |
| **clawma-0.1-grp, Recipe B on NVFP4-HQ with section 11 (deployed)** | **3,547** | **49%** |
| HyperFlare 0.7.7, core exported from the community NVFP4 checkpoint | 6,829 | 95% |
| HyperFlare 0.7.9, FP4-Local (TTFT p50 1,141 ms on 8,214 tokens) | 7,197 | 100% |

### Accuracy

wikitext-2 test, 12 x 2,048 tokens, KL divergence against a Q8_0 reference (noise floor 0.0195: same Q8_0 weights, only `-ub` changed):

| Weights / activations | Mean KLD | Same top token | Perplexity vs Q8_0 |
|---|---|---|---|
| UD-Q4_K_XL | 0.0384 | 92.4% | +0.05% +/- 0.31% |
| UD-Q4_K_M | 0.0400 | 92.4% | |
| UD-IQ4_XS | 0.0553 | 90.6% | |
| NVFP4 (NVIDIA, converted) | 0.0870 | 88.2% | +1.5% +/- 0.5% |
| NVFP4 + BF16 (Recipe A) | pending | pending | pending |

Against stock master on Q4_K_XL (20 x 2,048 tokens): the stack without BF16 gives PPL ratio 1.00069 +/- 0.00025 and mean KLD about 0; with `--act-type bf16`, PPL ratio 0.9987 +/- 0.0018 and mean KLD 0.0202 (1.09x the noise floor), heavier tails (99.9th percentile 0.73, max 4.55).

## Caveats

- Single runs; run-to-run noise is 1 to 4%. Treat differences under about 5% as noise.
- HyperFlare runs NVFP4 weights from the community checkpoint; the llama.cpp numbers use Q4_K_XL unless marked.
- HyperFlare's default MTP uses up to 5 drafts and llama.cpp uses 3; llama.cpp measured flat from 3 to 6.
- The draft vocabulary list was partly built from SpeedBench coding prompts, so the SpeedBench single-request gain is partly workload-specific. AgentPerf traffic was not in the corpus.
- Upstream numbers are from master `6a72ead81` (2026-12-20); clawma-0.1 is on `06a0bf671` (2026-12-22).
