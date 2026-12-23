# Release notes

## Table of Contents

- [Unreleased](#unreleased)
- [clawma-0.2 (2026-12-23)](#clawma-02-2026-12-23)
  - [Highlights](#highlights)
  - [Changes since clawma-0.1](#changes-since-clawma-01)
  - [Recommended configuration](#recommended-configuration)
  - [Performance](#performance)
  - [Accuracy](#accuracy)
  - [Hardware scope](#hardware-scope)
  - [Known issues and open items](#known-issues-and-open-items)
- [clawma-0.1 (2026-12-22)](#clawma-01-2026-12-22)

## Unreleased

On top of clawma-0.2, on the `clawma-0.1` branch:

- Overlapped loads in the fused hc_up matmul ([PATCHES.md 12](PATCHES.md#12-overlapped-loads-in-the-fused-hc_up-matmul)): the kernel is 14% faster.
- Optional cache of the converted dense weights of the cuBLAS path, `GGML_CUDA_DENSE_WEIGHT_CACHE=1` ([PATCHES.md 13](PATCHES.md#13-cache-of-the-converted-weights-of-the-cublas-path)), about 6 GB of memory.
- Together: cold 8k server prefill 3,524 -> 3,647 tok/s (+3.5%), 51% of HyperFlare 0.7.9; decode and accuracy unchanged.
- Single-pass hyper-connection step ([PATCHES.md 14](PATCHES.md#14-single-pass-hyper-connection-step)): the normed streams are never written. Cold 8k server prefill 3,655 -> 3,771 tok/s (+3.2%), 52% of HyperFlare 0.7.9; decode unchanged; mean KLD against BF16 0.0636 -> 0.0644, within its error.
- The section 13 cache keys entries by the converted type, so F16 and BF16 copies of one weight cannot collide.
- Opt-in MXFP8 dense matmuls, `GGML_CUDA_DENSE_MXFP8=1` ([PATCHES.md 15](PATCHES.md#15-mxfp8-dense-matmuls-opt-in)): cold 8k server prefill 3,759 -> 3,926 tok/s (+4.4%), 55% of HyperFlare 0.7.9; mean KLD against BF16 0.0644 -> 0.0755. Deployed on 2026-12-23; the AA battery is still to be run with it.
- Opt-in grouped MXFP8 GEMM for the Q8_0 and Q6_K experts, `GGML_CUDA_MXFP8_GROUPED=1`, with the MoE weighted reduction read straight from its rows ([PATCHES.md 16](PATCHES.md#16-grouped-mxfp8-gemm-for-the-other-expert-weights-opt-in) and [17](PATCHES.md#17-moe-weighted-reduction-fused-into-the-grouped-gemm)): cold 8k server prefill 3,913 -> 4,152 tok/s (+6.1%), 58% of HyperFlare 0.7.9; mean KLD against BF16 0.0755 -> 0.0781.

## clawma-0.2 (2026-12-23)

Base: llama.cpp master `06a0bf671` (2026-12-22), unchanged from clawma-0.1. Branch `clawma-0.1` on github.com/joelagnel/llama.cpp, tag `clawma-0.2`. DGX Spark (GB10), Qwen4-35B-A3B.

### Highlights

- Cold 8k prefill through the server: 3,097 tok/s (clawma-0.1, Q4_K_XL, BF16 activations, `-ub 4096`) -> **3,547 tok/s** (+15%), 49% of HyperFlare 0.7.9 (7,197). Upstream llama.cpp: 2,006.
- Five CUDA changes for prefill: two hyper-connection fusions, a coalesced concat, cuBLAS for large dense matmuls (marked TBD) and a CUTLASS grouped GEMM for the NVFP4 experts.
- Recipe B: the model-card sampling (`--temp 1 --top-p 0.95 --top-k 20 --min-p 0`) with probabilistic MTP drafts and backend sampling, now stable under concurrency.
- NVFP4-HQ weights are the recommended checkpoint for speed. Q4_K_XL stays the more accurate choice.

### Changes since clawma-0.1

| Commit | Change | Effect on the Spark | Details |
|---|---|---|---|
| `0094012df` | Rebuild a graph arena when the backend samplers hold another graph's inputs | `--backend-sampling` no longer crashes with two or more concurrent requests | [PATCHES.md 6](PATCHES.md#6-fixes-for-backend-sampling-with-graph-arenas) |
| `9e56533fd` | Set `kv_unified` before the ragged ubatch check reads it | ragged batching is applied as configured | [PATCHES.md 6](PATCHES.md#6-fixes-for-backend-sampling-with-graph-arenas) |
| `553be222e` | Fuse the hc_post combine with the next hc_mix norm | 8k prefill +1.5% to +3.3%, bit-identical | [PATCHES.md 7](PATCHES.md#7-fused-hc_post-and-the-next-hc_mix-norm) |
| `1d1d0a6f3` | Fuse the hc_up matmul into the gated HC_PRE (64+ tokens) | +1.2% to +1.6% on top of 7 | [PATCHES.md 8](PATCHES.md#8-fused-hc_up-matmul-and-gated-hc_pre) |
| `ae64849ad` | Coalesced concat along dim 0 of a transposed source | +1.2% to +2.2%; 7 to 9 together +6.0% (8k) | [PATCHES.md 9](PATCHES.md#9-coalesced-concat-of-a-transposed-source) |
| `bbb22d7a5` | **TBD:** cuBLAS for dense quantized matmuls of 2,048+ tokens on sm_12x | +4.8% to +5.8%; server +4.5% | [PATCHES.md 10](PATCHES.md#10-tbd-cublas-for-large-dense-quantized-matmuls) |
| `3c6052f17`, `fd6ba3059`, `abe3f6297`, `b0b5bde0a` | CUTLASS grouped GEMM for the NVFP4 expert gate/up matmuls (opt-in) | NVFP4-HQ: server +1.8%, `llama-bench` +2.7% | [PATCHES.md 11](PATCHES.md#11-cutlass-grouped-gemm-for-the-nvfp4-experts) |

Configuration changes, each with its measurement in the [configuration ledger](RECIPES.md#configuration-ledger):

- `-b 4096 -ub 4096` (was 2048): server 8k prefill +6.5%.
- `--spec-draft-sampling probabilistic --backend-sampling` with the model-card sampling: SpeedBench C=1 +5%, AgentPerf end to end +1.9% and +4.6%.
- NVFP4-HQ weights instead of UD-Q4_K_XL: server 8k prefill +5%, mean KLD 0.036 -> 0.064.
- `GGML_CUDA_NVFP4_GROUPED=1`: server 8k prefill +1.8%.

Rejected after measurement, recorded in [PATCHES.md](PATCHES.md#inventory) and the ledger: cuBLAS for the MoE experts (-46%), `-b/-ub 8192` (-1.7%), MoE MMQ tile widths 64 to 112, NVFP4 hybrid GGUFs, `-cram 0 -ctxcp 0` (AgentPerf -64%), 8-bit activations for NVFP4 (-9%).

### Recommended configuration

Build with the grouped GEMM (needs a CUTLASS checkout with sm_120 block-scaled support):

```
cmake -S . -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real \
  -DGGML_CUDA_NVFP4_GROUPED=ON -DGGML_CUDA_CUTLASS_DIR=/path/to/cutlass
cmake --build build -j6 --target llama-server llama-bench llama-perplexity
```

Run Recipe B on NVFP4-HQ with `LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1 GGML_CUDA_NVFP4_GROUPED=1`; the full command is in [qwen4/SERVING.md](qwen4/SERVING.md#server-settings). For the best accuracy, use UD-Q4_K_XL and leave `GGML_CUDA_NVFP4_GROUPED` unset (about 7% slower prefill).

### Performance

DGX Spark, single runs (noise 1 to 4%). Cold prefill is an 8,192-token prompt at concurrency 1, prompt length divided by TTFT p50.

| Test | Upstream llama.cpp | clawma-0.1 (Q4_K_XL) | clawma-0.2 (NVFP4-HQ, Recipe B) | HyperFlare FP4-Local |
|---|---|---|---|---|
| Cold 8k prefill, tok/s | 2,006 | 2,098 (3,097 with BF16, `-ub 4096`) | **3,547** | 7,197 (0.7.9) |
| SpeedBench C=1, per user | 91.3 | 107.8 | 108.2 | 151.2 |
| SpeedBench C=4, aggregate | 91.4 | 179.0 | 192.0 | 283.5 |
| SpeedBench C=16, aggregate | 218.1 | 275.0 | 305.5 | not run |
| AgentPerf single, end to end | 67.2 | 75.4 | 79.9 | 95.1 |
| AgentPerf 4 parallel replays, aggregate | 94.8 | 100.5 | 118.9 | 163.9 |

clawma-0.2 C=4, C=16 and the 4-replay run were measured with section 10 only (build `clawma-0.1-hc2`); section 11 changes prefill only. HyperFlare columns other than prefill are flare 0.7.8. Full tables: [RECIPES.md](RECIPES.md#comparison-upstream-llamacpp-clawma-01-and-hyperflare) and [qwen4/RESULTS.md](qwen4/RESULTS.md).

### Accuracy

| Configuration | Mean KLD vs BF16 (wikitext-2) | AA Stage 0 KL, net of the BF16 floor |
|---|---|---|
| clawma-0.2, Q4_K_XL | 0.036 | 0.023 (clawma-0.1), GREEN |
| clawma-0.2, NVFP4-HQ | 0.064 | 0.037, GREEN |
| HyperFlare FP4-Local | not measurable in llama.cpp | 0.039, GREEN |

The NVFP4-HQ loss is about two thirds weights and one third FP4 activations ([qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2)). The AA Stage 1 battery for NVFP4-HQ was running at release time; results go to [qwen4/RESULTS.md](qwen4/RESULTS.md#aa-deployment-accuracy-battery).

### Hardware scope

Measured on GB10 only.

- Sections 7 and 9 should help every CUDA GPU (they remove memory passes); 8 needs Ampere or newer. All three only fire for hyper-connection (7, 8) or GDN (9) models.
- Section 10 is gated to sm_12x (GB10, RTX 50, RTX PRO 6000 Blackwell), and its threshold is tuned on GB10.
- Section 11 uses a CUTLASS sm_120 kernel: sm_120/121 only.
- NVFP4 is only faster than Q4_K_XL on GPUs with FP4 tensor cores (Blackwell).

### Known issues and open items

- **TBD, section 10:** the 2,048-token threshold and the sm_12x gate are a heuristic tuned on one GPU and one model. It stays in the tree because it is faster on the deployed setup, and must be replaced by a cost-based rule before any upstream submission.
- The grouped GEMM keeps about 6 GB of repacked expert weights and needs CUTLASS at build time.
- `test-backend-ops -o MUL_MAT` aborts with "misaligned address" after 2,805 cases. It also happens on the commits before sections 7 to 11 and is not investigated yet.
- Prefill is at 49% of HyperFlare. The largest remaining costs are the hyper-connection chain, the memory-bound passes and the expert down projection ([PATCHES.md candidates](PATCHES.md#candidates-not-applied)).

## clawma-0.1 (2026-12-22)

llama.cpp master `06a0bf671` plus ragged batching ([#32337](https://github.com/ggml-org/llama.cpp/pull/32337)), graph arenas ([#31156](https://github.com/ggml-org/llama.cpp/pull/31156)), the reduced draft vocabulary ([#31031](https://github.com/ggml-org/llama.cpp/pull/31031)), NVTX ranges and BF16 activations ([#33975](https://github.com/ggml-org/llama.cpp/pull/33975)); PATCHES.md sections 1 to 5. Against upstream master on Q4_K_XL: SpeedBench C=1 per user 91.3 -> 107.8 tok/s, C=4 aggregate 91.4 -> 179.0, AgentPerf end to end 67.2 -> 75.4, cold 8k prefill 2,006 -> 2,098 (2,907 with BF16 activations). The tag crashes with `--backend-sampling` under concurrency; use clawma-0.2.
