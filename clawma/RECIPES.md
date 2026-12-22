# Running clawma-0.1: recipes and comparisons

## Table of Contents

- [Build](#build)
- [Checkpoints](#checkpoints)
- [Recipe A: fastest prefill (NVFP4 + BF16), frozen for clawma-0.1](#recipe-a-fastest-prefill-nvfp4--bf16-frozen-for-clawma-01)
- [Recipe B: most accurate (Q4_K_XL)](#recipe-b-most-accurate-q4_k_xl)
- [Flags explained](#flags-explained)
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
| Draft (MTP head) | `mtp-Qwen4-35B-A3B-Q4_K.gguf` (1.5 GiB) | quantized from `unsloth/Qwen4-35B-A3B-GGUF` `MTP/mtp-Qwen4-35B-A3B-BF16.gguf` with `llama-quantize ... Q4_K`; the public `MTP/mtp-Qwen4-35B-A3B-Q6_K.gguf` also works |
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

## Recipe B: most accurate (Q4_K_XL)

Same command with `-m $M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`. Keep `--act-type bf16 -b 2048 -ub 2048` for faster prefill (KLD cost 1.09x the noise floor), or drop all three for logits identical to upstream.

## Flags explained

| Flag | Why |
|---|---|
| `LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1` + `-kvu` | Ragged batching (PR #32337). All three together. The main concurrency win. |
| `--spec-type draft-mtp --spec-draft-n-max 3` | MTP speculative decoding, 3 drafts. 3 to 6 drafts measure the same (SpeedBench C=1 107.3 to 107.8 per user); 7 drops to 100.1. Fixed length, no adaptive length (adaptive measured -22% at C=16). |
| `--spec-draft-vocab clawma/vocab-65536.json` | Reduced draft LM head (PR #31031). Draft only; target output unchanged. |
| `--act-type bf16 -b 2048 -ub 2048` | BF16 activations (PR #33975) with a larger physical batch for prefill. At the default `-ub 512` the gain is small. |
| `-np 16 -c 262144` | 16 slots of 16k context each. |
| `--chat-template-kwargs '{"preserve_thinking": true}'` | From the NVIDIA DGX Spark recipe for MTP. |
| Sampling | Server defaults. Nothing forced in any measurement. |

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

### Cold prefill

8,192-token prompt, concurrency 1, through the server (prompt length divided by TTFT p50):

| Configuration | tok/s | Share of HyperFlare |
|---|---|---|
| Upstream llama.cpp, Q4_K_XL | 2,006 | 29% |
| clawma-0.1, Q4_K_XL, default batch | 2,098 | 31% |
| clawma-0.1, Q4_K_XL, `-ub 2048` | 2,371 | 35% |
| clawma-0.1, Q4_K_XL + BF16, `-ub 2048` | 2,907 | 43% |
| clawma-0.1, Q4_K_XL + BF16, `-ub 4096` | 3,097 | 45% |
| clawma-0.1, NVFP4, `-ub 2048` | 1,776 | 26% |
| **clawma-0.1, Recipe A (NVFP4 + BF16, `-ub 2048`)** | **3,406** | **50%** |
| HyperFlare (NVFP4, MTP) | 6,829 | 100% |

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
