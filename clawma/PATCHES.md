# Patches in clawma-0.4

## Table of Contents

- [Base](#base)
- [Changes in clawma-0.4](#changes-in-clawma-04)
  - [Benchmark changes by patch](#benchmark-changes-by-patch)
- [Inventory](#inventory)
- [Summary](#summary)
- [1. Ragged ubatches for GDN hybrid models](#1-ragged-ubatches-for-gdn-hybrid-models)
- [2. Graph arenas per topology](#2-graph-arenas-per-topology)
- [3. Reduced draft LM head (trimmed draft vocabulary)](#3-reduced-draft-lm-head-trimmed-draft-vocabulary)
- [4. NVTX ranges per graph node](#4-nvtx-ranges-per-graph-node)
- [5. BF16 activations](#5-bf16-activations)
- [6. Fixes for backend sampling with graph arenas](#6-fixes-for-backend-sampling-with-graph-arenas)
- [7. Fused hc_post and the next hc_mix norm](#7-fused-hc_post-and-the-next-hc_mix-norm)
- [8. Fused hc_up matmul and gated HC_PRE](#8-fused-hc_up-matmul-and-gated-hc_pre)
- [9. Coalesced concat of a transposed source](#9-coalesced-concat-of-a-transposed-source)
- [10. TBD: cuBLAS for large dense quantized matmuls](#10-tbd-cublas-for-large-dense-quantized-matmuls)
- [11. CUTLASS grouped GEMM for the NVFP4 experts](#11-cutlass-grouped-gemm-for-the-nvfp4-experts)
- [12. Overlapped loads in the fused hc_up matmul](#12-overlapped-loads-in-the-fused-hc_up-matmul)
- [13. Cache of the converted weights of the cuBLAS path](#13-cache-of-the-converted-weights-of-the-cublas-path)
- [14. Single-pass hyper-connection step](#14-single-pass-hyper-connection-step)
- [15. MXFP8 dense matmuls (opt-in)](#15-mxfp8-dense-matmuls-opt-in)
- [16. Grouped MXFP8 GEMM for the other expert weights (opt-in)](#16-grouped-mxfp8-gemm-for-the-other-expert-weights-opt-in)
- [17. MoE weighted reduction fused into the grouped GEMM](#17-moe-weighted-reduction-fused-into-the-grouped-gemm)
- [18. Loads of the fused MoE reduction in flight together](#18-loads-of-the-fused-moe-reduction-in-flight-together)
- [19. Conv state fused with BF16 activations](#19-conv-state-fused-with-bf16-activations)
- [Already in upstream master at the base](#already-in-upstream-master-at-the-base)
- [Candidates (not applied)](#candidates-not-applied)
  - [C1. Fused gate/up MMQ writes the quantized src1 of the down projection](#c1-fused-gateup-mmq-writes-the-quantized-src1-of-the-down-projection)
  - [C3. No host prompt cache and no context checkpoints](#c3-no-host-prompt-cache-and-no-context-checkpoints)
  - [C5. MoE expert matmuls: one weight pass per expert](#c5-moe-expert-matmuls-one-weight-pass-per-expert)
  - [Measured on Recipe B](#measured-on-recipe-b)
- [Tried and not carried](#tried-and-not-carried)
- [How the numbers were measured](#how-the-numbers-were-measured)

## Base

The branch `clawma-0.1` in [joelagnel/llama.cpp](https://github.com/joelagnel/llama.cpp) builds on ggml-org/llama.cpp master `06a0bf671` (2026-12-22). Tag `clawma-0.1` predates the sampler fixes. Tag `clawma-0.2` includes patches 1–11. Tag `clawma-0.3` includes 1–17 and 19. Patch 18 was dropped after testing. Tag `clawma-0.4` adds patches 20–29 in the [summary](#summary).

## Changes in clawma-0.4

The 0.4 tag adds the queue change and nine prefill optimizations to 0.3. All timings use Qwen4-35B-A3B NVFP4-HQ on a DGX Spark with Recipe B.

**20. Server queue.** Each MTP round yields to the queue three times. Waking a worker and waiting for it to report idle even when the queue was empty cost about 1.2 ms per round. The worker now wakes for queued work during a yield. The main thread waits only for an active callback. No flag is needed.

We interleaved single-slot runs with three probabilistic drafts, four coding prompts twice per run, thinking off and a 1,024-token cap. Parentheses give the sample relative standard deviation across runs.

| Build | Runs | Decode tok/s | Draft acceptance | Tokens/round | ms/round |
|---|---:|---:|---:|---:|---:|
| clawma-0.3 | 4 | 109.25 (3.17%) | 71.05% | 3.124 | 28.61 (1.83%) |
| Wake on work | 4 | 116.15 (1.38%) | 73.20% | 3.187 | 27.44 (0.10%) |
| Disable yields, diagnostic only | 3 | 114.60 (1.99%) | 71.58% | 3.138 | 27.38 (0.10%) |

Waking the worker on demand reduced time per round in all four pairs (-4.1%). Higher draft acceptance also contributed to the observed +6.3% in tokens/s. The diagnostic arm lacks a fourth sample. In a separate four-pair run, disabling yields cut 28.95 to 27.41 ms. We discarded that shortcut because it prevents queue processing during compute. On the RTX PRO 6000, all three 128-token greedy completions and the draft counts matched (254 accepted out of 375). All 521 server component assertions passed. With wake on work, three requests each to `/metrics` and `/slots` returned HTTP 200 within 2 ms while a generation streamed to completion.

**21–29. Prefill.** Each of the first four rows adds one CUDA change to the previous build. The next two rows check the combined gains. Subsequent rows add one optimization at a time until the final comparisons. The gated output norm builds on all four GDN changes. It fuses RMS normalization, weighting and the sigmoid gate while preserving intermediate rounding. Values are mean `llama-bench` tokens/s (sample relative standard deviation), with `-b 4096 -ub 4096 -at bf16 -fa 1 -r 2` per arm per round. RTX PRO 6000 backend tests passed 112/112 and the GDN output comparison was bit-exact.

| Change | Pairs | 4,096 tokens | 8,192 tokens |
|---|---:|---:|---:|
| Skip zero BF16 key residuals | 4 | 5,500.0 (0.38%) to 5,535.6 (0.19%), +0.65% | 5,334.2 (0.30%) to 5,391.9 (0.09%), +1.08% |
| Split GDN heads into three value slices when SMs would idle | 4 | 5,565.9 (0.15%) to 5,674.2 (0.22%), +1.95% | 5,393.4 (0.26%) to 5,511.6 (0.26%), +2.19% |
| Prefetch the next chunk | 4 | 5,671.8 (0.39%) to 5,702.4 (0.42%), +0.54% | 5,517.1 (0.19%) to 5,536.9 (0.36%), +0.36% |
| Invert the chunk matrix with half a warp per row | 4 | 5,676.7 (0.27%) to 5,699.1 (0.06%), +0.39% | 5,505.7 (0.11%) to 5,533.2 (0.27%), +0.50% |
| Last two together vs. the three-slice kernel | 6 | 5,669.6 (0.14%) to 5,702.0 (0.29%), +0.57% | 5,512.5 (0.16%) to 5,541.6 (0.10%), +0.53% |
| All four vs. clawma-0.3 | 6 | 5,488.6 (0.32%) to 5,724.6 (0.44%), +4.30% | 5,344.2 (0.25%) to 5,551.0 (0.20%), +3.87% |
| Fuse the GDN gated output norm | 4 | 5,714.1 (0.24%) to 5,919.7 (0.32%), +3.60% | 5,525.6 (0.31%) to 5,720.7 (0.16%), +3.53% |
| Fuse shared-expert sigmoid, multiply and add | 4 | 5,915.5 (0.32%) to 5,960.1 (0.24%), +0.75% | 5,713.4 (0.16%) to 5,758.3 (0.32%), +0.79% |
| Read the BF16 attention gate in place | 4 | 5,938.8 (0.18%) to 5,999.2 (0.56%), +1.02% | 5,762.4 (0.21%) to 5,814.8 (0.19%), +0.91% |
| Fuse BF16 RMS normalization and scaling | 4 | 5,992.3 (0.13%) to 6,038.8 (0.32%), +0.78% | 5,834.0 (0.14%) to 5,867.0 (0.37%), +0.56% |
| Move the QSA query pad next to the cast | 4 | 6,047.6 (0.30%) to 6,044.7 (0.39%), -0.05% | 5,881.0 (0.23%) to 5,881.5 (0.24%), +0.01% |
| Write the fused RoPE copy into the pad | 4 | 6,057.5 (0.47%) to 6,086.6 (0.28%), +0.48% | 5,856.4 (0.24%) to 5,884.8 (0.15%), +0.49% |
| QSA padding and fusion together | 4 | 6,051.1 (0.14%) to 6,088.1 (0.22%), +0.61% | 5,867.7 (0.25%) to 5,911.0 (0.25%), +0.74% |
| Full prefill stack vs. 0.3 | 6 | 5,497.4 (0.41%) to 6,088.3 (0.22%), +10.75% | 5,335.4 (0.18%) to 5,880.9 (1.39%), +10.22% |

**How the kernels work**

- The GDN kernel skips products with zero residuals when the keys already fit in BF16. On GB10 it splits each of 32 heads into 48, 40 and 40 value columns so 96 blocks can use all 48 SMs. Prefetching overlaps loads with computation. A half warp per row lets the triangular solve process two rows together.
- The gated output norm normalizes, weights and gates each row in one kernel. It rounds the norm and sigmoid at the same points as the original operations.

- The shared expert computes its sigmoid, product and sum with the routed experts in one kernel. The product rounds to the original type before addition.
- The attention gate reads the strided BF16 projection directly. This avoids a contiguous F32 copy.
- The GDN query and key norms now apply the scale in the same kernel, rounding to BF16 before scaling.
- Moving the QSA query pad next to its cast has no measurable effect alone. It lets the fused RoPE kernel write straight into the padded output. The two changes ship together. The table reports both steps and an independent comparison of the complete patch against the previous build.

**Accuracy.** On an RTX PRO 6000 with Recipe B, both 0.3 and 0.4 measured perplexity 6.202695, mean KLD 0.076114 and 89.386% top-token agreement against BF16 (12 chunks of 2,048 tokens, `-b 2048 -ub 2048`). Per-fusion checks at `-b 4096 -ub 4096` also kept mean KLD unchanged at 0.080131. Compare runs with matching batch settings. The combined CUDA build passed GDN (112/112), gated norm (15/15), shared expert (17/17), strided attention gate (3/3), RMS norm family (880/880, including gated norm and fused RoPE), RoPE (714/714) and padding (39/39) checks.

The two test commits cover [queue scheduling](https://github.com/joelagnel/llama.cpp/commit/efbf6116c729734cfdc3d07f89012791e6f07924) (`efbf6116c`, 521 assertions in the component suite) and [BF16 GDN prefill](https://github.com/joelagnel/llama.cpp/commit/9168e2339e592bd67fe2aef0c58f915df85808e9) (`9168e2339`, including a partial last chunk and two sequences). Neither changes inference.

### Benchmark changes by patch

The [summary](#summary) lists every patch, including the initial six. The early tests used different settings, so the [0.1 server comparison](RECIPES.md#earlier-comparison-upstream-llamacpp-clawma-01-and-hyperflare-077) groups that release. In those runs, ragged batching with unified KV raised aggregate SpeedBench throughput from 91.4 to 168.5 tok/s at C=4 and from 218.1 to 270.8 at C=16. The draft head test rose from 73.5 to 88.3 tok/s in one slot. BF16 raised cold prefill from 2,371 to 2,907 tok/s at `-ub 2048`.

Each cell compares throughput with the baseline run alongside that patch or group. A dash means there was no separate measurement. These percentages do not add up across rows. Server changes of a few percent can be sampling noise, especially in single comparisons. See [benchmark history](charts/history-0.4.png) for absolute rates, concurrency and first-token latency.

| Patch or group | Cold 8k | AgentPerf output | AgentPerf end to end | SpeedBench C=1 | Bench 4k | Bench 8k | Short decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| 7–9 · HC fusions + concat | +3.82% | +0.03% | +0.03% | +0.71% | — | — | — |
| 10 · Dense cuBLAS | +4.50% | +3.05% | +2.47% | +0.29% | — | — | — |
| 11 · Grouped NVFP4 | +1.80% | -1.45% | -0.95% | -0.24% | — | — | — |
| 12–13 · HC loads + dense cache | +3.48% | -0.42% | +0.15% | -0.02% | — | — | — |
| 14 · Single-pass HC | +3.19% | +3.13% | +2.43% | +0.46% | — | — | — |
| 15 · Dense MXFP8 | +4.45% | -1.09% | -0.69% | +2.70% | — | — | — |
| 16–17 · Grouped MXFP8 + reduction | +6.11% | +1.10% | +1.63% | +0.36% | — | — | — |
| 19 · BF16 conv¹ | +6.90% | +6.07% | +5.20% | +1.10% | — | — | — |
| 20 · Queue yield | — | — | — | — | — | — | +6.31% |
| 21 · Skip zero residuals | — | — | — | — | +0.65% | +1.08% | — |
| 22 · 3 value slices | — | — | — | — | +1.95% | +2.19% | — |
| 23 · GDN prefetch | — | — | — | — | +0.54% | +0.36% | — |
| 24 · Half-warp inverse | — | — | — | — | +0.39% | +0.50% | — |
| 25 · Gated norm | — | — | — | — | +3.60% | +3.53% | — |
| 26 · Shared expert | — | — | — | — | +0.75% | +0.79% | — |
| 27 · Attention gate | — | — | — | — | +1.02% | +0.91% | — |
| 28 · BF16 norm + scale | — | — | — | — | +0.78% | +0.56% | — |
| 29 · QSA pad + RoPE | — | — | — | — | +0.61% | +0.74% | — |
| 20–29 · 0.4 vs. 0.3 | +10.55% | +1.71% | +2.56% | +1.83% | +10.75% | +10.22% | — |

¹ The baseline for patch 19 ran unusually slowly. Use the [interleaved kernel results](#19-conv-state-fused-with-bf16-activations) to assess its prefill gain. The server rows for patches 7–19 come from historical runs. See [paired data](bench/paired-0.4.csv) and the [plot](charts/paired-0.4.png).

## Inventory

Every patch considered for the tree, whatever its status. Add a row whenever a patch is proposed, so nothing slips through.

| Patch | Upstream PR | Status | Details |
|---|---|---|---|
| Ragged ubatches for GDN hybrid models | [#32337](https://github.com/ggml-org/llama.cpp/pull/32337) | Applied | [1](#1-ragged-ubatches-for-gdn-hybrid-models) |
| Graph arenas per topology | [#31156](https://github.com/ggml-org/llama.cpp/pull/31156) | Applied | [2](#2-graph-arenas-per-topology) |
| Reduced draft LM head | [#31031](https://github.com/ggml-org/llama.cpp/pull/31031) | Applied | [3](#3-reduced-draft-lm-head-trimmed-draft-vocabulary) |
| NVTX ranges per graph node | none (Clawma) | Applied | [4](#4-nvtx-ranges-per-graph-node) |
| BF16 activations | [#33975](https://github.com/ggml-org/llama.cpp/pull/33975) | Applied | [5](#5-bf16-activations) |
| Backend samplers with graph arenas; ragged check order | none (Clawma) | Applied | [6](#6-fixes-for-backend-sampling-with-graph-arenas) |
| #32004, #32009, #33868, #30685, #31927, #32137, #33682, #33473, #34267, #33963, #33000, #33600, #33618, #34386 | see link | In upstream at the base | [list](#already-in-upstream-master-at-the-base) |
| Fused gate/up MMQ writes the quantized src1 of the down projection | [#34719](https://github.com/ggml-org/llama.cpp/pull/34719) | Candidate, not applied | [C1](#c1-fused-gateup-mmq-writes-the-quantized-src1-of-the-down-projection) |
| Prompt context checkpoints during prefill | [#34087](https://github.com/ggml-org/llama.cpp/pull/34087) | Candidate, not evaluated | +41% prompt tok/s and -25% TTFT in multi-turn SpeedBench on a Spark upstream; conflicts with ragged batching |
| Pipelined quantized MoE MMQ | [#34310](https://github.com/ggml-org/llama.cpp/pull/34310) | Measured, not applied | [Measured on Recipe B](#measured-on-recipe-b) |
| Fused gated RMS norm of the GDN layers | [#34808](https://github.com/ggml-org/llama.cpp/pull/34808) | Measured, not applied | [Measured on Recipe B](#measured-on-recipe-b) |
| Native tiling for NVIDIA MoE MMQ | [#33351](https://github.com/ggml-org/llama.cpp/pull/33351) | Measured, not applied | [Measured on Recipe B](#measured-on-recipe-b) |
| Skip the scheduler reserve when the backend sampler chain fits | [#35544](https://github.com/ggml-org/llama.cpp/pull/35544) | Candidate, not measured | about -27 ms per request with `--backend-sampling` upstream; must also clear the sampler binding of [6](#6-fixes-for-backend-sampling-with-graph-arenas) |
| Reused host blocks for context checkpoints | [#34252](https://github.com/ggml-org/llama.cpp/pull/34252) | Candidate, not measured | -21 to -27 ms per request upstream |
| FlashInfer kernels (attention, GDN prefill, sampling, fused MoE) | none | Dropped after study | [Tried and not carried](#tried-and-not-carried) |
| Fused hc_post + RMS_NORM -> MUL: the combine writes the new residual and the next hc_mix norm in one pass | none (Clawma) | Applied, always on | [7](#7-fused-hc_post-and-the-next-hc_mix-norm) |
| Fused hc_up matmul + gated HC_PRE: the stream gate is never written | none (Clawma) | Applied, always on | [8](#8-fused-hc_up-matmul-and-gated-hc_pre) |
| Coalesced concat along dim 0 of a transposed source (GDN conv input) | none (Clawma) | Applied, always on | [9](#9-coalesced-concat-of-a-transposed-source) |
| cuBLAS instead of MMQ for dense quantized matmuls of 2,048+ tokens on sm_12x | none (Clawma) | Applied, always on, **TBD**: heuristic threshold, revisit before upstreaming | [10](#10-tbd-cublas-for-large-dense-quantized-matmuls) |
| cuBLAS for the MoE experts as well | none (Clawma) | Rejected: prefill -46% | [10](#10-tbd-cublas-for-large-dense-quantized-matmuls) |
| NVFP4 experts with Q4_K / Q8_0 dense layers (hybrid GGUFs), with sections 7 to 9 | weights | Rejected: prefill unchanged, KLD 0.083 to 0.101 | [10](#10-tbd-cublas-for-large-dense-quantized-matmuls) |
| NVFP4-HQ weights (FP4 activations) instead of UD-Q4_K_XL | weights | Deployed: server 8k prefill +5%, `llama-bench` prefill +7%, decode +3%; KLD 0.036 -> 0.064 accepted; AA battery GREEN for the clawma-0.3 configuration (Stage 0 and 1) | [qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2) |
| Overlapped loads (register prefetch, ldmatrix, cp.async) in the fused hc_up matmul of section 8 | none (Clawma) | Applied, always on; A/B against its revert +0.8% | [12](#12-overlapped-loads-in-the-fused-hc_up-matmul) |
| Cache of the BF16 weights the cuBLAS path converts (`GGML_CUDA_DENSE_WEIGHT_CACHE=1`) | none (Clawma) | Applied, opt-in, deployed | [13](#13-cache-of-the-converted-weights-of-the-cublas-path) |
| Fused hc_up matmul reading the BF16 copy of W_up from the weight cache (two-stage `cp.async` pipeline, no dequantization) | none (experiment) | Rejected: `llama-bench` 8k 4,483 / 4,479 vs 4,512 / 4,478 tok/s, same perplexity; the q8_0 dequantization is not what limits the kernel in the model | [12](#12-overlapped-loads-in-the-fused-hc_up-matmul) |
| cuBLAS output padded to 16-byte rows (the 260-row hc down/inject matmul runs an `align2` kernel) | none (experiment) | Rejected: 418 vs 423 us, no change; that matmul already runs near its bandwidth floor in the model | [12](#12-overlapped-loads-in-the-fused-hc_up-matmul) |
| NVFP4 expert down weights on the grouped GEMM (`GGML_CUDA_NVFP4_GROUPED_MIN_K=512`) | weights | Rejected: the hybrid GGUF with NVFP4 down weights prefills no faster grouped (8k 4,314 / 4,385 vs 4,467 / 4,078 tok/s with the down projection on MMQ), and `llama-quantize` cannot write NVFP4 (it needs a per-tensor weight scale) | [13](#13-cache-of-the-converted-weights-of-the-cublas-path) |
| `-b 8192 -ub 8192` | server flags | Rejected: 8k prefill -1.7% | [RECIPES.md](RECIPES.md#configuration-ledger) |
| MoE MMQ tiles sized to each expert's tokens (one weight pass per expert) | none (Clawma) | Candidate, design | [C5](#c5-moe-expert-matmuls-one-weight-pass-per-expert) |
| MoE MMQ tile width 64, 96 or 112 instead of 128 | none (experiment) | Rejected: no change or slower | [C5](#c5-moe-expert-matmuls-one-weight-pass-per-expert) |
| Single-pass hyper-connection step: the combine, the norm statistics and the down/inject matmul in one pass, `xn` never written, section 8 rebuilds it from the residual (was candidate C4) | none (Clawma) | Applied, always on | [14](#14-single-pass-hyper-connection-step) |
| First version of 14: one block per 32 tokens and all four streams, no reduce kernel | none (experiment) | Rejected: `llama-bench` prefill -0.5% to -1.3%; the weights are re-read from L2 for every 32 tokens | [14](#14-single-pass-hyper-connection-step) |
| MXFP8 x MXFP8 cuBLASLt GEMMs for the dense matmuls (`GGML_CUDA_DENSE_MXFP8=1`) | none (Clawma) | Applied, opt-in, deployed 2026-12-23 (mean KLD 0.0644 -> 0.0755); AA battery GREEN with 16 and 17 | [15](#15-mxfp8-dense-matmuls-opt-in) |
| Grouped MXFP8 x MXFP8 CUTLASS GEMM for the Q8_0 and Q6_K experts (`GGML_CUDA_MXFP8_GROUPED=1`) | none (Clawma) | Applied, opt-in, deployed (with 17) | [16](#16-grouped-mxfp8-gemm-for-the-other-expert-weights-opt-in) |
| MoE weighted reduction read straight from the grouped GEMM rows | none (Clawma) | Applied, on with 16, deployed | [17](#17-moe-weighted-reduction-fused-into-the-grouped-gemm) |
| Grouped MXFP8 down projection with the scatter epilogue | none (experiment) | Superseded by 17: `llama-bench` 8k +0.1% to +0.7%, the scatter ate the GEMM gain | [16](#16-grouped-mxfp8-gemm-for-the-other-expert-weights-opt-in) |
| MXFP8 dense matmuls quantizing src1 for every matmul (no reuse) | none (experiment) | Superseded: `llama-bench` 8k +2.9% to +3.3%; the 616 quantize calls cost 56 ms per ubatch | [15](#15-mxfp8-dense-matmuls-opt-in) |
| Loads of up to 8 slots in flight together in the fused MoE reduction of 17 | none (Clawma) | Rejected after an A/B: `llama-bench` 4k -0.1%, 8k 0.0% (4 interleaved rounds); not in clawma-0.3 | [18](#18-loads-of-the-fused-moe-reduction-in-flight-together) |
| Conv-state fusion (cast, concat, store, `ssm_conv`, SILU) with BF16 activations, plain and replay graphs | none (Clawma) | Applied, always on | [19](#19-conv-state-fused-with-bf16-activations) |
| Grouped NVFP4 and MXFP8 GEMMs only for weights in a weights buffer (stale converted weights with `--cpu-moe`) | none (Clawma) | Applied, fix | [11](#11-cutlass-grouped-gemm-for-the-nvfp4-experts) |
| `-cram 0 -ctxcp 0` (no host prompt cache, no context checkpoints) | server flags | Rejected: AgentPerf -64% | [C3](#c3-no-host-prompt-cache-and-no-context-checkpoints) |
| Pinned host pool for prompt-cache saves | [#34886](https://github.com/ggml-org/llama.cpp/pull/34886) | Candidate, not measured | [DEADENDS.md](DEADENDS.md) |
| Scheduler context sizing | [#31274](https://github.com/ggml-org/llama.cpp/pull/31274) | Candidate, not measured | [DEADENDS.md](DEADENDS.md) |
| CUTLASS grouped GEMM for NVFP4 experts | none (Clawma) | Applied, opt-in (`GGML_CUDA_NVFP4_GROUPED=1`), deployed; dropped on 2026-12-21 for an accuracy gap that turned out to be the FP4 activations | [11](#11-cutlass-grouped-gemm-for-the-nvfp4-experts) |
| Hyper-connection norm alias / fused `hc_post` + norm (earlier attempt, F32 at `-ub 2048`) | none (Clawma) | Dropped; superseded by [7](#7-fused-hc_post-and-the-next-hc_mix-norm) | [Tried and not carried](#tried-and-not-carried) |
| Adaptive MTP draft length | upstream option | Dropped | [Tried and not carried](#tried-and-not-carried) |
| Host top-k sampling fast path | none (Clawma) | Dropped | [Tried and not carried](#tried-and-not-carried) |
| Wake the queue worker only for pending work | none (Clawma) | Included in 0.4, [`dfe0106ab`](https://github.com/joelagnel/llama.cpp/commit/dfe0106aba87d350687d2d7405517dfcf3bf403f) | [20](#changes-in-clawma-04) |
| Skip zero BF16 key residuals | none (Clawma) | Included in 0.4, [`bde3762df`](https://github.com/joelagnel/llama.cpp/commit/bde3762df1847061baca4b187b917cfc84f681fa) | [21](#changes-in-clawma-04) |
| Split GDN heads into three value slices | none (Clawma) | Included in 0.4, [`9d854642b`](https://github.com/joelagnel/llama.cpp/commit/9d854642b33ff3fcf2dd7f5e4181257d4fa4747b) | [22](#changes-in-clawma-04) |
| Prefetch the next GDN chunk | none (Clawma) | Included in 0.4, [`9d0c32ad6`](https://github.com/joelagnel/llama.cpp/commit/9d0c32ad6d2e3bb089a8952201a80457a968dcac) | [23](#changes-in-clawma-04) |
| Invert the GDN chunk matrix with half a warp per row | none (Clawma) | Included in 0.4, [`395afa011`](https://github.com/joelagnel/llama.cpp/commit/395afa01198d41e0b63935dcd768efe29f96a341) | [24](#changes-in-clawma-04) |
| Fuse the GDN gated output norm | none (Clawma) | Included in 0.4, [`e9c10c77c`](https://github.com/joelagnel/llama.cpp/commit/e9c10c77cbbb06ad73657a7ae7d61fc2ff76f750) | [25](#changes-in-clawma-04) |
| Fuse shared-expert sigmoid, multiply and add | none (Clawma) | Included in 0.4, [`01da0f368`](https://github.com/joelagnel/llama.cpp/commit/01da0f368f6d9448700912f3eb854adc3ccdab23) | [26](#changes-in-clawma-04) |
| Read the BF16 attention gate in place | none (Clawma) | Included in 0.4, [`e8f1d70b9`](https://github.com/joelagnel/llama.cpp/commit/e8f1d70b9c1f96c43dff2c96221b7a30e74c4881) | [27](#changes-in-clawma-04) |
| Fuse BF16 RMS normalization and scaling | none (Clawma) | Included in 0.4, [`7d64f8733`](https://github.com/joelagnel/llama.cpp/commit/7d64f873321beebc8e8afe4e7aedfcc1de61ea3c) | [28](#changes-in-clawma-04) |
| Combine QSA padding and the RoPE copy | none (Clawma) | Included in 0.4, [`61b30e9e1`](https://github.com/joelagnel/llama.cpp/commit/61b30e9e115e708a0d17efa17b5057f91dfc37c2) | [29](#changes-in-clawma-04) |
| Disable yields | none (experiment) | Diagnostic only | [Queue comparison](#changes-in-clawma-04) |
| Move the QSA pad alone | none (experiment) | Neutral, included only with the RoPE fusion | [29](#changes-in-clawma-04) |
| Avoid unnecessary speculative sampler snapshots | [#33379](https://github.com/ggml-org/llama.cpp/pull/33379) | Candidate | Profile the clone separately from the random number generator fix |
| BF16 GDN decode prologue | [#34787](https://github.com/ggml-org/llama.cpp/pull/34787) | Merged after the base | Check the prologue separately from [19](#19-conv-state-fused-with-bf16-activations) |
| Keep CUDA graph executables across topology changes | [#34631](https://github.com/ggml-org/llama.cpp/pull/34631) | Candidate | Count graph instantiations at C=4 and C=16 |
| Skip early checkpoints | [#35473](https://github.com/ggml-org/llama.cpp/pull/35473) | Candidate | Check prompt splits and cache reuse |

## Summary

For patches 20–29 the commit links point to individual A/B measurements. The [per-patch chart](charts/paired-0.4.png) includes earlier comparisons with paired baselines. A gap means there was no separate measurement. Patches 20–29 share one [server suite](RECIPES.md#comparison-clawma-04-and-hyperflare-079) for SpeedBench, AgentPerf and cold prefill. The short decode test on patch 20 uses different prompts from SpeedBench.

| # | Patch | Upstream PR | Original author | Switch | Measured effect (DGX Spark GB10, Qwen4-35B-A3B) | Accuracy |
|---|---|---|---|---|---|---|
| 1 | Ragged ubatches for GDN hybrid models | [#32337](https://github.com/ggml-org/llama.cpp/pull/32337) | Aman Gupta (am17an) | `LLAMA_RAGGED=1` + `-kvu` | SpeedBench C=4 aggregate 91.4 -> 168.5 tok/s (+84%), C=16 218.1 -> 270.8 (+24%) | logits unchanged |
| 2 | Graph arenas per topology | [#31156](https://github.com/ggml-org/llama.cpp/pull/31156) | Aman Gupta (am17an) | always on | single slot 77.5 -> 76.0 tok/s (noise); concurrency effect not isolated | logits unchanged |
| 3 | Reduced draft LM head | [#31031](https://github.com/ggml-org/llama.cpp/pull/31031) | Pranesh Gonegandla | `--spec-draft-vocab FILE` | single slot 73.5 -> 88.3 tok/s (+20%, indicative) | logits unchanged; draft acceptance unchanged |
| 4 | NVTX range per graph node | none (Clawma) | Joel Fernandes | `GGML_CUDA_NVTX=1` | off by default, no effect | no numerical change |
| 5 | BF16 activations | [#33975](https://github.com/ggml-org/llama.cpp/pull/33975) | Anuj Jalota (anujj) | `--act-type bf16` | cold 8k prefill 2,371 -> 2,907 tok/s at `-ub 2048` (+23%); 3,406 with NVFP4 weights | mean KLD 0.0202 (1.09x the noise floor) |
| 6 | Fixes for backend sampling with graph arenas | none (Clawma) | Joel Fernandes | always on | `--backend-sampling` no longer crashes under concurrency; no speed effect | sampling unchanged |
| 7 | Fused hc_post and the next hc_mix norm | none (Clawma) | Joel Fernandes | always on (CUDA) | 8k prefill +1.5% to +2.7%, decode unchanged | bit-identical |
| 8 | Fused hc_up matmul and gated HC_PRE | none (Clawma) | Joel Fernandes | always on (CUDA, 64+ tokens) | 8k prefill +1.2% to +1.6% on top of 7, decode unchanged | mean KLD 0.0384 -> 0.0368 |
| 9 | Coalesced concat of a transposed source | none (Clawma) | Joel Fernandes | always on (CUDA) | 8k prefill +1.2% to +2.2%; with 7 and 8, +6.0% (8k) and +6.7% (4k) | exact copy |
| 10 | cuBLAS for large dense quantized matmuls (**TBD**) | none (Clawma) | Joel Fernandes | always on (sm_12x, 2,048+ tokens) | 8k prefill +4.8% to +5.8% on top of 7 to 9, decode unchanged | mean KLD 0.0370 -> 0.0363 |
| 11 | CUTLASS grouped GEMM for the NVFP4 experts | none (Clawma) | Joel Fernandes | `GGML_CUDA_NVFP4_GROUPED=1`, build option (sm_120/121) | NVFP4-HQ: server 8k prefill +1.8%, `llama-bench` 8k +2.7%, 4k +3.0%, decode unchanged | mean KLD 0.0645 -> 0.0636 |
| 12 | Overlapped loads in the fused hc_up matmul | none (Clawma) | Joel Fernandes | always on (CUDA, 64+ tokens) | kernel 778 -> 671 us at 4,096 tokens (-14%); `llama-bench` 4k and 8k +0.8% against its revert | same arithmetic |
| 13 | Cache of the converted weights of the cuBLAS path | none (Clawma) | Joel Fernandes | `GGML_CUDA_DENSE_WEIGHT_CACHE=1` | with 12: server 8k prefill +3.5% (3,524 -> 3,647), `llama-bench` 8k +2.8% to +3.7%, decode unchanged | identical (same perplexity) |
| 14 | Single-pass hyper-connection step | none (Clawma) | Joel Fernandes | always on (CUDA, BF16 streams, 64+ tokens) | server 8k prefill +3.2% (3,655 -> 3,771), `llama-bench` 8k +2.1% to +2.8%, decode unchanged | mean KLD vs BF16 0.0636 -> 0.0644 (+/- 0.0017) |
| 15 | MXFP8 dense matmuls | none (Clawma) | Joel Fernandes | `GGML_CUDA_DENSE_MXFP8=1` (Blackwell, 512+ tokens) | server 8k prefill +4.4% (3,759 -> 3,926), `llama-bench` 8k +4.4% to +5.4%, 4k +5.5% to +6.0%, decode unchanged | mean KLD vs BF16 0.0644 -> 0.0755 |
| 16 | Grouped MXFP8 GEMM for the other expert weights | none (Clawma) | Joel Fernandes | `GGML_CUDA_MXFP8_GROUPED=1` (Blackwell, CUTLASS build) | with 17 | with 17 |
| 17 | MoE weighted reduction fused into the grouped GEMM | none (Clawma) | Joel Fernandes | with 16 | with 16: server 8k prefill +6.1% (3,913 -> 4,152), `llama-bench` 8k +6.6%, 4k +7.2%, decode unchanged | with 16: mean KLD vs BF16 0.0755 -> 0.0781 |
| 18 | Loads of the fused MoE reduction in flight together (**not carried**) | none (Clawma) | Joel Fernandes | with 16 | reduction 0.96 -> 0.68 ms per call; `llama-bench` 4k -0.1%, 8k 0.0% against its revert | unchanged (same order) |
| 19 | Conv state fused with BF16 activations | none (Clawma) | Joel Fernandes | always on (CUDA, BF16 activations) | server 8k prefill +6.9% (4,078 -> 4,359), `llama-bench` 4k and 8k +3.0% to +3.7%, SpeedBench C=1 107.2 -> 108.4 | bit-exact |
| 20 | Wake the queue worker only for pending work [`dfe0106ab`](https://github.com/joelagnel/llama.cpp/commit/dfe0106aba87d350687d2d7405517dfcf3bf403f) | none (Clawma) | Joel Fernandes | automatic (server) | short decode +6.3%, time per round -4.1% | 3/3 greedy outputs and draft counts matched |
| 21 | Skip zero BF16 key residuals [`bde3762df`](https://github.com/joelagnel/llama.cpp/commit/bde3762df1847061baca4b187b917cfc84f681fa) | none (Clawma) | Joel Fernandes | automatic (BF16 GDN) | 4k +0.65%, 8k +1.08% prefill | bit-exact, 112/112 GDN cases |
| 22 | Split GDN heads into three value slices [`9d854642b`](https://github.com/joelagnel/llama.cpp/commit/9d854642b33ff3fcf2dd7f5e4181257d4fa4747b) | none (Clawma) | Joel Fernandes | automatic (GDN with idle SMs) | 4k +1.95%, 8k +2.19% prefill | bit-exact, 112/112 GDN cases |
| 23 | Prefetch the next GDN chunk [`9d0c32ad6`](https://github.com/joelagnel/llama.cpp/commit/9d0c32ad6d2e3bb089a8952201a80457a968dcac) | none (Clawma) | Joel Fernandes | automatic (GDN slices) | 4k +0.54%, 8k +0.36% prefill | bit-exact, 112/112 GDN cases |
| 24 | Invert the GDN chunk matrix with half a warp per row [`395afa011`](https://github.com/joelagnel/llama.cpp/commit/395afa01198d41e0b63935dcd768efe29f96a341) | none (Clawma) | Joel Fernandes | automatic (GDN slices) | 4k +0.39%, 8k +0.50% prefill | bit-exact, 112/112 GDN cases |
| 25 | Fuse the GDN gated output norm [`e9c10c77c`](https://github.com/joelagnel/llama.cpp/commit/e9c10c77cbbb06ad73657a7ae7d61fc2ff76f750) | none (Clawma) | Joel Fernandes | automatic (GDN with a sigmoid gate) | 4k +3.60%, 8k +3.53% prefill | mean KLD unchanged |
| 26 | Fuse shared-expert sigmoid, multiply and add [`01da0f368`](https://github.com/joelagnel/llama.cpp/commit/01da0f368f6d9448700912f3eb854adc3ccdab23) | none (Clawma) | Joel Fernandes | automatic (shared experts) | 4k +0.75%, 8k +0.79% prefill | mean KLD unchanged |
| 27 | Read the BF16 attention gate in place [`e8f1d70b9`](https://github.com/joelagnel/llama.cpp/commit/e8f1d70b9c1f96c43dff2c96221b7a30e74c4881) | none (Clawma) | Joel Fernandes | automatic (BF16 attention gate) | 4k +1.02%, 8k +0.91% prefill | mean KLD unchanged |
| 28 | Fuse BF16 RMS normalization and scaling [`7d64f8733`](https://github.com/joelagnel/llama.cpp/commit/7d64f873321beebc8e8afe4e7aedfcc1de61ea3c) | none (Clawma) | Joel Fernandes | automatic (BF16 activations) | 4k +0.78%, 8k +0.56% prefill | mean KLD unchanged |
| 29 | Combine QSA padding and the RoPE copy [`61b30e9e1`](https://github.com/joelagnel/llama.cpp/commit/61b30e9e115e708a0d17efa17b5057f91dfc37c2) | none (Clawma) | Joel Fernandes | automatic (padded RoPE output) | 4k +0.61%, 8k +0.74% prefill | mean KLD unchanged for the combined build |

**Clawma 0.1 with BF16 disabled against upstream master.** SpeedBench C=1 per user 91.3 -> 107.8 tok/s, C=4 aggregate 91.4 -> 179.0, C=16 218.1 -> 275.0; AgentPerf single replay output 94.9 -> 111.6 tok/s, end-to-end 67.2 -> 75.4; four parallel replays 94.8 -> 100.5; cold 8k prefill 2,006 -> 2,098. Perplexity ratio against stock master 1.00069 +/- 0.00025, mean KLD about 0. Full tables in [RECIPES.md](RECIPES.md) and [BASELINE.md](BASELINE.md).

## 1. Ragged ubatches for GDN hybrid models

- PR: https://github.com/ggml-org/llama.cpp/pull/32337 (Aman Gupta).
- Commits: `603733bdd` (core, CPU and CUDA), `ecb8bed2e` (qwen4exp support), `1471d8ee9` (glm5-next call-site fix), `90bb4c514` (ragged q slice table of `flash_attn_ext` kept in `src[8]`), `f996a5024` (length-aware `kv_rows` CUDA flash-attention kernels), `8aab88fee` (op tests).
- What it does: with several sequences in flight, upstream splits a batch into per-sequence ubatches of equal length for gated-delta-net (GDN) hybrid models, so 16 slots cost 16 small graphs per step. Ragged batching packs sequences of different lengths into one ubatch and runs the recurrent layers per sequence inside it, so the matmuls see one large batch.
- Port notes: the PR predates `qwen4exp`; Clawma adds the qwen4exp hooks and fixes the glm5-next call site. The CUDA ragged flash-attention kernels pass `test-backend-ops` (90/90 ragged cases, full flash-attention suite 5,049/5,049) but the graph still uses the plain-mask path for ragged ubatches, so the measured gain comes from the GDN path.
- Enable: `LLAMA_RAGGED=1` in the environment and `-kvu` (unified KV cache). Keep both together. Docs before clawma-0.3 also set `LLAMA_RS_REPLAY=1`: nothing reads it (it appears only in a code comment). The recurrent-state replay that rollback needs is on whenever MTP drafting is, so `llama-bench` (no MTP) and the server build different conv-state graphs.
- Performance (alone, on the older base `6a72ead81`): SpeedBench coding C=4 aggregate 91.4 -> 168.5 tok/s (+84%), per user 24.8 -> 46.0; C=16 aggregate 218.1 -> 270.8 (+24%); AgentPerf four parallel replays 94.8 -> 96.3. Single request unchanged.
- Accuracy: does not change the target logits (stack check: PPL ratio 1.00069 +/- 0.00025, mean KLD about 0).

## 2. Graph arenas per topology

- PR: https://github.com/ggml-org/llama.cpp/pull/31156 (Aman Gupta).
- Commit: `11ee3872d`.
- What it does: keeps up to `clamp(8 * n_seq_max, 16, 64)` graphs keyed by ubatch topology, each with its own CUDA graphs and a child scheduler that allocates inside the main compute buffers. Alternating shapes (speculative decoding drafts and verification, several sequences with hybrid memory) reuse their graphs instead of re-planning and re-capturing them.
- Enable: always on.
- Performance: single slot 77.5 tok/s (plain master) vs 76.0 (arenas), 3 interleaved rounds: within noise. There is no switch, so the effect under concurrency is only in the stack-level numbers.
- Accuracy: target graph unchanged; greedy outputs identical on 6 of 6 prompts.

## 3. Reduced draft LM head (trimmed draft vocabulary)

- PR: https://github.com/ggml-org/llama.cpp/pull/31031 (Pranesh Gonegandla).
- Commits: `3884b5db7` (feature), `862fab115`, `996293f83`, `5894c82cb`, `4084ab1a2`, `8266e48d1` (review fixes, LoRA guard, tests, CI skip on OpenVINO).
- What it does: the MTP draft head computes logits over a list of token ids instead of the full 248,320-token vocabulary. The target still verifies every token, so output is unchanged; only the draft gets cheaper.
- Enable: `--spec-draft-vocab clawma/vocab-65536.json` (or `vocab-106000.json`). Lists are built with `scripts/build-draft-vocab.py`.
- Performance (single slot, 6 greedy prompts, interleaved rounds, indicative because other GPU jobs were running): no list 73.5 tok/s, 65,536-id list 88.3 (+20%), 106,000-id list 83.3 (+13%). Stack-level SpeedBench C=1 91.3 -> 107.8 per user; AgentPerf single output 94.9 -> 111.6.
- Caveat: the lists were partly built from SpeedBench coding prompts, so the SpeedBench gain is partly workload-specific. AgentPerf traffic was not in the corpus.
- Accuracy: target logits unchanged; draft acceptance identical with and without the list; held-out coverage 99.90% (65,536) and 100% (106,000).

## 4. NVTX ranges per graph node

- Commit: `c1debf343` (Clawma, not upstream yet).
- What it does: with `GGML_CUDA_NVTX=1`, wraps each ggml graph node in an NVTX range named after the op, the node and its first source, so Nsight Systems attributes kernels to ggml ops and weight tensors. This is how the per-op prefill attribution in [BASELINE.md](BASELINE.md) was made.
- Performance: off by default, no effect. With it on, profile with `GGML_CUDA_DISABLE_GRAPHS=1`.
- Accuracy: no numerical code touched.

## 5. BF16 activations

- PR: https://github.com/ggml-org/llama.cpp/pull/33975 (Anuj Jalota).
- Commits: `0602c77c0`, `fbffedcdd`, `4de40b4ae`, `15950e5b6`, `e9fdea036`, `d33fdbe56`, `6e08a104e`, `9e591c544`, `abc812110`, `1cfd465c8`, `4cf3bce8b`, `d49c6e3ad`, `65daea317` (the PR), then Clawma fixes `63337a877` (ragged recurrent path stays F32), `b3e62b9e2` and `d7f4036fc` (attention gate kept per head, 3D F32, for qwen4exp, qwen35 and qwen35moe; without it the server asserted in `ggml_can_repeat`).
- What it does: activations between layers are BF16 instead of F32 on devices that support it. The gated delta net, its gates and state, QSA selection, PLE and the MTP head stay F32.
- Enable: `--act-type bf16` (llama-bench: `-at bf16`). Use with `-b 2048 -ub 2048`; at the default `-ub 512` the gain is small.
- Performance (Q4_K_XL, cold 8k prefill through llama-server): default batch 2,098 -> 2,299 tok/s (+9.6%); `-ub 2048` 2,371 -> 2,907 (+23%); `-ub 4096` 3,097. With the NVFP4 GGUF: 1,776 (F32) -> 3,406 (BF16) at `-ub 2048`. Single-request decode flat (SpeedBench C=1 105.6 vs 107.8 per user). SpeedBench C=16 aggregate: 255.7 at `-ub 512`, 278.7 at `-ub 2048` (vs 275.0 without BF16).
- Accuracy (Q4_K_XL, against stock master): PPL ratio 0.9987 +/- 0.0018, mean KLD 0.0202 (1.09x the 0.0185 noise floor of a pure `-ub` change), 99.9th-percentile KLD 0.73, max 4.55, same top token 94.1%. `--act-type f32` gives the stack's result exactly.

## 6. Fixes for backend sampling with graph arenas

- Commits: `90a6e9c40` (graph arena reuse with backend samplers), `961acaf12` (ragged check order). Clawma, not upstream: both bugs come from combining patches 1 and 2 with upstream code.
- Bug 1: with `--backend-sampling` and more than one slot, the server crashed within a minute under agent load (an Xid 31 MMU fault, then SIGSEGV in `cudaGraphLaunch`). A backend sampler keeps the input tensors of the last graph that built its chain, such as the random uniforms of `dist`. With graph arenas (patch 2), a reused arena is not always that graph, so the uniforms were written at another graph's offsets in the shared compute buffer, over the reused graph's row indices. Upstream keeps one previous graph and is not affected: the same flags ran 160 AgentPerf requests without a crash.
- Fix 1: an arena is reused with backend samplers only if it is the graph that last built their chains; otherwise it is rebuilt. A reserve build or an invalidation clears the record.
- Bug 2: the `LLAMA_RAGGED` check read `cparams.kv_unified` before it was assigned. Fix 2 moves the check after the assignment.
- Verified with 4 parallel AgentPerf replays at `-np 4` with `--backend-sampling --spec-draft-sampling probabilistic`: before the fixes the server crashed after 12 requests; with them, 172 requests and no errors. Disabling graph reuse (`LLAMA_GRAPH_REUSE_DISABLE=1`) also avoided the crash, which confirmed the cause.
- Performance: no measurable cost. The extra rebuild happens only when the arena picked is not the one the samplers point to. It makes the sampling recipe in [qwen4/RESULTS.md](qwen4/RESULTS.md#sampling-and-probabilistic-drafts) usable.

## 7. Fused hc_post and the next hc_mix norm

- Commit: `f1e3d6b69` (Clawma).
- Why: the hyper-connection chain was about 22% of Recipe B prefill GPU time and its largest gap to HyperFlare ([qwen4/RESULTS.md](qwen4/RESULTS.md#where-prefill-time-goes-recipe-b)). Every pass over the 4-stream BF16 residual costs about 0.5 to 0.7 ms per 4,096-token ubatch at about 210 to 250 GB/s. The combine (`hc_post`) wrote the residual and the next norm read it straight back.
- What it does: the vec path of `rms_norm_f32` optionally computes `residual + block_out*2*sigmoid(inject)` itself, writes it as the new residual, and normalizes the rounded values; it still writes the q8_1 rows for the down/inject matmul. `graph_optimize` keeps the block output, the residual and the inject weights alive until the MUL, so the fused outputs cannot alias them. Rows that cannot take the vec path fall back to the unfused ops.
- Test: `test-backend-ops -o DSV4_HC_POST_NORM`, 18 cases (F32 and BF16, `n_embd` 96, 200 and 2048, 1 to 64 tokens). With the residual store removed, every case fails, so the fused path is the one tested.
- Performance (Recipe B weights, BF16, `-ub 4096`, `llama-bench`, interleaved rounds against the tip, median): two kernels of 0.72 + 0.53 ms became one of 1.07 ms per call. Three A/B sessions gave 8k prefill +2.1%, +1.5% and +2.7% and 4k prefill +3.0%, +1.5% and +3.3%; decode unchanged (-0.2% to +0.3%).
- Accuracy: bit-identical to the tip (wikitext 12 x 2048 against the BF16 reference: mean KLD 0.038395 for both).

## 8. Fused hc_up matmul and gated HC_PRE

- Commit: `c9d48535c` (Clawma). The same fusion exists in an internal native Qwen4 engine, which computes the stream mix in the epilogue of its hc up-projection GEMM; this is an independent implementation in ggml.
- Why: `hc_mix` wrote the 4-stream gate `W_up @ lo` (as large as the residual) and the gated `HC_PRE` read it back together with the normed streams.
- What it does: one tensor-core kernel (BF16 `mma.sync`) computes the gate for all 4 streams of 16 embedding columns per warp from the Q8_0 weights and BF16 `lo`, applies the sigmoid in registers after rounding the gate to BF16 as the matmul would, and sums the gated streams in the order of `dsv4_hc_pre`. The normed streams and the output go through shared memory with 16-byte accesses. It runs for batches of 64 tokens or more; decode keeps the matrix-vector kernels (a first version without that limit cost 6% of decode).
- Test: `test-backend-ops -o DSV4_HC_UP_PRE`, 15 cases (`n_embd` 32, 64, 2048; 1, 7, 64, 65, 130 tokens). With the output doubled, the 9 fused cases fail and the 6 unfused ones pass.
- Performance: 0.83 ms per call against about 1.25 ms for the hc_up MMQ, `HC_PRE` and the q8_1 quantize it replaces (the bandwidth floor is about 0.36 ms, so there is room left). On top of section 7: 8k prefill +1.6%, 4k +1.2% in the same session; decode unchanged. The first version, which reduced the streams through shared memory and read `xn` in the fragment layout, gave only +0.3% to +0.9%.
- Accuracy: the fused path multiplies BF16 `lo` directly instead of its q8_1 copy: mean KLD against the BF16 reference 0.0384 -> 0.0368, same top token 92.34% -> 92.35%.

## 9. Coalesced concat of a transposed source

- Commit: `5800fa40d` (Clawma; generic, a candidate for upstream).
- Why: Gated DeltaNet layers build the conv input as `concat(state, transpose(x), 0)`. With BF16 activations it took the generic non-contiguous kernel, which reads `x` one element at a time with a stride of a whole row. It took 1.35 to 3.7 ms per call on identical work depending on the run (up to 9% of prefill); the existing fused conv-state kernel only handles F32.
- What it does: a 32x32 tile goes through shared memory, so the reads of `x` and the writes of the conv input are both coalesced.
- Test: `test-backend-ops -o CONCAT`, 6 new cases (F32 and BF16, 32 to 4,096 tokens, partial tiles); 260/260 pass. With a wrong tile index every transposed case fails.
- Performance: 0.69 ms per call (floor about 0.58 ms). Alone: 8k prefill +1.2%, 4k +2.2%, decode unchanged. With sections 7 and 8: 8k prefill 3,598 -> 3,812 tok/s (+6.0%), 4k 3,637 -> 3,880 (+6.7%), decode +0.6%.
- Accuracy: an exact copy; KLD of 7 + 8 + 9 together 0.0370 (same top token 92.46%).
- Server (sections 7 to 9 together, Recipe B, back to back against the build without them): cold 8k prefill 3,075 -> 3,193 tok/s (+3.8%); AgentPerf, SpeedBench C=1, C=4 and C=16 unchanged within noise ([RECIPES.md](RECIPES.md#decode-and-concurrency)).

## 10. TBD: cuBLAS for large dense quantized matmuls

- Status: **TBD**, kept in the tree and to be revisited before any upstream submission. The 2,048-token threshold and the sm_12x gate are a heuristic tuned on one GPU (GB10) and one model, not derived from a cost model. A rule fit for upstream would weigh, per device and shape, the weight dequantization, the activation quantization that MMQ needs, and the GEMM throughput of each path. It stays because it is measured faster on the deployed setup.
- Commit: `69bfdbe96` (Clawma), titled with a `TBD:` prefix.
- Why: on any GPU with tensor cores, `ggml_cuda_should_use_mmq` chose MMQ for every quantized matmul at every batch size. The cuBLAS path (dequantize the weights to BF16/F16, then a tensor-core GEMM) was therefore never used for quantized weights. After sections 7 to 9, the dense Q8_0 MMQ was 13% of Recipe B prefill. The NVIDIA NVFP4 GGUF, whose dense layers are BF16 and run on cuBLAS, prefilled 9% faster than Q4_K_XL with the same build. Hybrids with NVFP4 experts but quantized dense layers did not prefill faster, so the gain came from the dense path.
- What it does: on sm_12x (RTX 50, GB10), dense matmuls (`MUL_MAT`, not `MUL_MAT_ID`) with 2,048 or more tokens take the cuBLAS path; everything else keeps MMQ/MMVQ.
- Threshold (interleaved `llama-bench`, Recipe B):

| Batch (tokens) | MMQ (tok/s) | cuBLAS (tok/s) |
|---|---|---|
| 256 | 2,084 | 1,846 to 1,867 |
| 1,024 | 3,530 | 3,424 to 3,443 |
| 2,048 | 3,866 | 3,955 |
| 3,072 | 3,883 | 4,067 |
| 4,096 | 3,886 | 4,043 to 4,070 |

- Experts stay on MMQ. Sending them to cuBLAS as well gave 2,052 tok/s against 3,822 (-46%), for two reasons:
  - Each expert sees about 128 of the 4,096 tokens, so dequantizing 1.6 GB of BF16 expert weights per layer costs about as much as the whole MoE.
  - The `MUL_MAT_ID` fallback synchronizes the stream to read the routing on the host, then loops over the 256 experts.
- Narrow weights stay on cuBLAS as well. With the rule limited to weights of 1,024 rows or more, the hc down/inject matmul (8,192 -> 260) went back to MMQ, and prefill dropped 4% (8k 3,985 -> 3,825 tok/s) for two reasons:
  - The cuBLAS GEMM picked for it is slow (a `cutlass_80 ... align2` kernel at 0.53 ms against 0.33 ms for MMQ).
  - MMQ first quantizes the 8,192-wide BF16 input to q8_1 on every call (230 quantize passes, 59 ms per ubatch). cuBLAS reads the BF16 input as it is and dequantizes only the small weight.
- Test: `test-backend-ops -o MUL_MAT -p type_a=q8_0,` 136/136, `q4_K` 159/159, `q6_K` 81/81. The full `-o MUL_MAT` run aborts with "misaligned address" after 2,805 cases on this build, on the tip before sections 7 to 10, and on `b8a06d043`. The abort predates these changes and has not been investigated yet.
- Performance: 8k prefill +4.8% (3,822 to 4,007, two rounds each); an earlier session gave +5.8% and +5.0% in its two rounds; 4k +5.2%; decode unchanged.
- Server (Recipe B, back to back against sections 7 to 9 only): cold 8k prefill 3,170 -> 3,313 tok/s (+4.5%), AgentPerf single 80.9 -> 82.9 end to end, SpeedBench C=1 unchanged.
- Accuracy: the activations stay BF16 instead of q8_1, so mean KLD against the BF16 reference is 0.0363 (0.0370 without this change), same top token 92.37%.

## 11. CUTLASS grouped GEMM for the NVFP4 experts

- Commits (Clawma): `44dd01b61` (quantize the NVFP4 activations into linear rows), `4f60e250e` (the grouped GEMM, opt-in), `07bd1d3b2` (quantize broadcast activations once, skip negative expert ids, gates), `2a2f8bcaf` (BF16 intermediate).
- Why: with NVFP4-HQ the expert gate/up matmuls (NVFP4) run on MMQ at about 23 TFLOPS. Its tiles are about half empty (about 128 tokens per expert at 4,096 tokens) and it unpacks each expert's weights once per tile; see [C5](#c5-moe-expert-matmuls-one-weight-pass-per-expert). A grouped GEMM processes all experts in one launch with one weight pass per expert.
- What it does: for `MUL_MAT_ID` with NVFP4 weights, it builds the expert groups on the GPU (histogram, scan, row assignment), gathers the FP4-quantized activation rows in expert order and runs a CUTLASS sm_120 block-scaled grouped GEMM (`nv_float4_t` x `nv_float4_t`, 128x128x128 tiles, BF16 output). An epilogue applies the scales and the GLU of the fused gate/up and scatters the rows to `dst`. The weights are repacked once into CUTLASS layout and cached by data pointer (about 6 GB for Qwen4-35B-A3B).
- Switches: build with `-DGGML_CUDA_NVFP4_GROUPED=ON -DGGML_CUDA_CUTLASS_DIR=<cutlass root>`, run with `GGML_CUDA_NVFP4_GROUPED=1`. Used from K >= 1,024 and 32 rows per expert on average (`GGML_CUDA_NVFP4_GROUPED_MIN_K`, `GGML_CUDA_NVFP4_GROUPED_MIN_ROWS_PER_EXPERT`), so decode and the expert down projection (K=512, slower grouped) stay on MMQ. `GGML_CUDA_NVFP4_GROUPED_NOCACHE=1` repacks on every call, for tests that reuse tensor addresses. Without it the grouped path (this section and section 16) is only used for weights in a weights buffer: weights the scheduler copies into a compute buffer, as with `--cpu-moe`, reuse addresses for other weights, and the cache keyed by address served stale weights (perplexity nan) until clawma-0.3 (`ggml-cuda : fix stale expert weights in the grouped GEMMs with --cpu-moe`; `test-backend-ops -o MUL_MAT_ID_BLOCK_SCALES` covers it with `weights=0`). During CUDA graph capture it is only used once the weights are repacked.
- Hardware: sm_120/121 only (RTX 50, RTX PRO 6000 Blackwell, GB10); it uses the CUTLASS `Sm120` kernel. Datacenter Blackwell (sm_100) would need a different CUTLASS kernel, and older GPUs have no FP4 tensor cores.
- Test: `test-backend-ops -o MUL_MAT_ID` NVFP4 cases 103/103 with the path enabled.
- Performance on NVFP4-HQ: `llama-bench` 8k prefill 4,254 -> 4,367 (+2.7%), 4k +3.0%, decode unchanged. Server, back to back against section 10 only: cold 8k prefill 3,484 -> 3,547 (+1.8%), AgentPerf single 80.7 -> 79.9 and SpeedBench C=1 108.5 -> 108.2 (noise). Profile per 4,096-token ubatch: grouped gate/up 66 ms plus 18 ms of epilogue; the expert down projection (Q8_0 MMQ, 124 ms) is now the largest expert cost.
- Accuracy: mean KLD against BF16 0.0636, against 0.0645 for the MMQ NVFP4 path; both quantize the activations to FP4. The 0.073 that got the first version dropped (2026-12-21) was judged against the noise floor, not against the MMQ NVFP4 path, which also quantizes the activations to FP4; side by side the two match, so it is the FP4-activation loss, not a kernel defect ([qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2)).
- [Retest with all 0.4 patches](RECIPES.md#grouped-nvfp4-retest-on-04) on the same binary, three interleaved pairs. Enabling the flag raised cold prefill from 4,579 to 4,690 tok/s (+2.42%, 3/3). SpeedBench C=1 changed by +0.67%, AgentPerf output by -0.72% and end to end by -0.37%, all within observed variability. Keep it for prefill. The earlier row for patch 11 in the chart uses the original comparison.
- Next: fold the GLU into the GEMM epilogue (about 2% of prefill). The faster expert down projection is sections 16 and 17.

## 12. Overlapped loads in the fused hc_up matmul

- Commit: the `ggml-cuda : overlap the loads of the fused hc_up matmul with its mma` commit (Clawma).
- Why: per-op attribution of the deployed configuration (NVTX, 8k prefill on NVFP4-HQ) put the hyper-connection chain at 0.043 ms per token (19% of prefill): section 7's fused norm 0.0173, this kernel 0.0151 and the down/inject matmul 0.0104. The fused norm and the down/inject matmul run near their bandwidth floors; this kernel took about 0.78 ms per call against a floor of about 0.34 ms. Nsight Compute: latency bound, 13% of issue slots busy, 50% memory throughput, stalls on the MIO queue, global loads and L1/TEX throttling, 6-way bank conflicts on the shared stores.
- What it does: the next K block's weights and `lo` rows are loaded into registers before the mma of the current one; the dequantized weights are stored with 16-byte stores; the A and B fragments are loaded with `ldmatrix`; the normed streams, read only by the epilogue, are copied with `cp.async` so the copy overlaps the matmul.
- Performance (nsys, n_embd 2,048, 4,096 tokens): 778 -> 715 (prefetch) -> 697 (`ldmatrix`, packed stores) -> 671 us (`cp.async`), -14%. The kernel is still about twice its floor.
- Measurement note: `test-backend-ops perf` times only the last op of a test graph, which for the fused-op test cases is the unfused op, so it cannot time these kernels; nsys over the correctness run can.
- Rejected in the same round: padding the cuBLAS output rows to 16 bytes for the 260-row down/inject matmul (`align2` kernel) changed nothing (418 vs 423 us per call).
- End to end, against the same tree with this commit reverted, 4 interleaved `llama-bench` rounds (NVFP4-HQ, Recipe B environment): 4k 5,451 -> 5,495 tok/s, 8k 5,314 -> 5,355 (+0.8% each), ahead in all 8 pairs. Small but consistent, so it stays.
- Test: `test-backend-ops -o DSV4_HC_UP_PRE` 15/15.

## 13. Cache of the converted weights of the cuBLAS path

- Commit: the `ggml-cuda : optional cache of the converted weights of the cuBLAS matmul path` commit (Clawma).
- Why: with section 10, dense matmuls of 2,048+ tokens convert their Q8_0 weights to BF16 on every call: 348 conversion kernels and about 6 GB of writes per 4,096-token ubatch for Qwen4-35B-A3B, about 24 ms (2.5% of prefill).
- What it does: with `GGML_CUDA_DENSE_WEIGHT_CACHE=1`, a weight-buffer tensor that the cuBLAS path converts is converted once and kept, keyed by device, address, type and size. Nothing is cached while a CUDA graph is captured. It costs 2 bytes of device memory per cached weight (about 6 GB here), and the weights must not change while the process runs.
- Test: `llama-perplexity` (4 x 4,096 tokens, NVFP4-HQ) gives the same result with and without the cache (5.6653 +/- 0.15726). `test-backend-ops` does not reach the cache: its weights are not in weight buffers.
- Key: entries are keyed by the converted type, not its size, so an F16 and a BF16 copy of one weight cannot collide (fixed when section 14 started reading BF16 copies directly).
- Performance with section 12, NVFP4-HQ, `llama-bench` two interleaved rounds: 8k prefill 4,302 / 4,324 -> 4,459 / 4,443 tok/s (+2.8% to +3.7%), 4k +1.8% to +2.9%, decode unchanged. Server, back to back against section 11: cold 8k prefill 3,524 -> 3,647 tok/s (+3.5%), AgentPerf single 81.2 -> 81.3, SpeedBench C=1 109.9 -> 109.9 per user.

## 14. Single-pass hyper-connection step

- Commit: the `ggml-cuda : single-pass hyper-connection step for qwen4exp prefill` commit (Clawma). This was candidate C4.
- Why: after sections 7, 8, 12 and 13, a hyper-connection step still ran three kernels (nsys, 4,096 tokens, per call): section 7's fused norm (999 us), the cuBLAS down/inject matmul (549 us) and section 8's kernel (737 us). The norm wrote the normed streams `xn` (16 KB per token) only for the two kernels after it to read back. An earlier probe that added one extra 67 MB write per norm call cost 2.9% of prefill, so dropping that write and the matmul's read of it was worth a few percent.
- What it does: the 14 graph nodes from the combine's SIGMOID to the gated HC_PRE run as three kernels, and `xn` is never written.
  - Kernel 1 takes 128 tokens of one stream per block. It combines, writes the new residual and the stream's rstd, and multiplies gamma*residual (rounded to BF16) by that stream's columns of the BF16 down/inject weights with `mma`. It writes the F32 partial product scaled by the rstd, so the normalization happens after the product. The weights come from the section 13 cache when it is on, else they are converted per call.
  - Kernel 2 sums the four partial products in a fixed order and writes the scaled lo and inject rows and the SILU of the lo rows, each rounded to BF16 as the unfused ops round it.
  - Section 8's kernel reads the new residual instead of `xn` and normalizes it in its epilogue, rounded as section 7 rounds it.
  - It runs for BF16 streams and 64 or more tokens; otherwise sections 7 and 8 run. `graph_optimize` keeps the block output, the residual and the inject weights alive until the HC_PRE.
- Test: `test-backend-ops -o DSV4_HC_MIX`, 12 cases (`n_embd` 32, 64, 2048; 7, 64, 65, 130 tokens), and up to 4,096 tokens in a scratch run. With the rstd scaling of section 8's epilogue removed, or one stream left out of the reduce, the 9 fused cases fail and the 7-token cases (old path) pass. The NMSE against the CPU is the same as for sections 7 and 8 (about 7e-5 at `n_embd` 2048).
- Performance, NVFP4-HQ, against the deployed build (sections 7 to 13):
  - `llama-bench`, two interleaved rounds: 8k prefill 4,488 / 4,539 -> 4,614 / 4,636 tok/s (+2.1% to +2.8%), 4k 4,626 / 4,597 -> 4,713 / 4,688 (+1.9% to +2.0%), decode unchanged.
  - Server, back to back: cold 8k prefill 3,655 -> 3,771 tok/s (+3.2%), AgentPerf single end to end 81.8 -> 83.8 tok/s, SpeedBench C=1 107.6 -> 108.1 per user.
- Accuracy: not bit-identical, because the matmul input is gamma*residual rounded to BF16 instead of the normed value rounded to BF16. wikitext-2, 12 x 2,048 tokens against the BF16 reference: mean KLD 0.0636 -> 0.0644 (+/- 0.0017), same top token 90.20% -> 90.32%, PPL ratio 1.0048 -> 1.0039. Against the deployed build itself the mean KLD is 0.053: MoE routing flips move the logits sideways, not further from BF16. Perplexity, 4 x 4,096 tokens: 5.6653 -> 5.6938 (+/- 0.158).
- Rejected first version: one block per 32 tokens with all four streams, the rstd scaling done in registers and no reduce kernel. It was 0.5% to 1.3% slower than the deployed build (perplexity 5.6672). Its kernel took 1,688 us per call against 1,548 us for the norm and matmul it replaced: its 128 blocks re-read the 4.3 MB weight matrix from L2 for every 32 tokens (545 MB per call) and ran 256 synchronized steps each, in 1.33 waves. Splitting by stream reads the weights once per 128 tokens and needs 64 steps per block.
- Hardware scope: BF16 `mma.sync`, so NVIDIA Ampere or newer; only hyper-connection (qwen4exp) models.

## 15. MXFP8 dense matmuls (opt-in)

- Commit: the `ggml-cuda : optional MXFP8 cuBLASLt path for dense matmuls of weights` commit (Clawma).
- Status: opt-in, deployed in clawma-0.3 (`GGML_CUDA_DENSE_MXFP8=1`).
- Why: with section 10, the dense matmuls of 2,048+ tokens (GDN and attention projections, the shared expert, the router) run as BF16 cuBLAS GEMMs, about 145 ms per 4,096-token ubatch. HyperFlare runs its dense layers in MXFP8. A cuBLASLt micro-benchmark on the Spark (4,096 tokens) gave the same shapes at 85 to 91 TFLOPS in BF16, 145 to 185 in MXFP8 and 175 to 310 in NVFP4; for example `[2048 -> 8192]` takes 1.62 ms in BF16 and 0.90 ms in MXFP8.
- What it does: with `GGML_CUDA_DENSE_MXFP8=1` on Blackwell, a matmul of a weight tensor with 512 or more src1 columns that would take cuBLAS runs as a block-scaled MXFP8 x MXFP8 cuBLASLt GEMM: E4M3 values with one power-of-two scale per 32 values along K (the OCP MX format), in the cuBLASLt `VEC32_UE8M0` scale layout.
  - The weights are converted once (through BF16 for quantized types) and kept: 1 byte per weight plus the scales, half of what the section 13 BF16 copies take.
  - src1 is quantized per call into a buffer per stream, and the next matmul that reads the same tensor in the same `graph_compute` call reuses it. Without that reuse the 616 quantize calls cost 56 ms per ubatch and the gain was +2.9% to +3.3%.
- Test: `test-backend-ops -o MUL_MAT_BLOCK_SCALES`, 8 cases (Q8_0 and BF16 weights, whole and partial 128-row scale tiles, one matmul or two). Each block of 32 values gets its own power-of-two magnitude, so a wrong scale layout fails every case (NMSE 1.49); with the reuse ignoring which tensor it holds, the two cases whose matmuls read different tensors fail.
- Performance, NVFP4-HQ, on top of section 14:
  - `llama-bench`, two interleaved rounds: 8k prefill 4,596 / 4,638 -> 4,846 / 4,844 tok/s (+4.4% to +5.4%), 4k 4,693 / 4,723 -> 4,974 / 4,983 (+5.5% to +6.0%), decode unchanged.
  - Server, back to back: cold 8k prefill 3,759 -> 3,926 tok/s (+4.4%), 55% of HyperFlare 0.7.9; AgentPerf single end to end 83.7 -> 83.1 tok/s; SpeedBench C=1 106.8 -> 109.7 per user.
  - nsys: the dense GEMMs take about 85 ms instead of 140 ms per ubatch; quantizing src1 costs the rest.
- Accuracy: wikitext-2, 12 x 2,048 tokens against the BF16 reference: mean KLD 0.0644 -> 0.0755, same top token 90.32% -> 89.47%, PPL ratio 1.0039 -> 1.0014. Deployed on 2026-12-23 ahead of the AA battery. The battery for the clawma-0.3 configuration (sections 15 to 17 on), run on an RTX PRO 6000, is GREEN overall: Stage 0 KL all, net of the BF16 floor, 0.037, same top token 92.7%; every Stage 1 part GREEN ([qwen4/RESULTS.md](qwen4/RESULTS.md#aa-deployment-accuracy-battery)). The live service then measured 4,276 to 4,279 tok/s on an 8k `/completion` probe after a first request of 3,268 (the weights are converted on first use); that probe is not the suite's method.
- Next: write the MXFP8 src1 in the producers (the fused norms), as section 7 does for q8_1, so that no matmul quantizes its input.
- Hardware scope: Blackwell only (block-scaled FP8 MMA); cuBLASLt 12.8 or newer.

## 16. Grouped MXFP8 GEMM for the other expert weights (opt-in)

- Commit: `ggml-cuda : grouped MXFP8 GEMM for the other expert weight types (opt-in)` (Clawma), together with section 17. It also moves the MXFP8 block quantizer of section 15 to `mxfp8.cuh`, so both paths share it.
- Status: opt-in, deployed in clawma-0.3 together with section 17 (`GGML_CUDA_MXFP8_GROUPED=1`).
- Why: the MoE down projection of NVFP4-HQ is Q8_0 (25 layers) or Q6_K (15 layers) and runs as MMQ: about 3.3 ms per layer at 4,096 tokens, 125 ms per ubatch. ncu shows it latency bound: 16.7% occupancy (255 registers, 58 KB shared memory), 78% of cycles with no eligible warp, and 53% excess sectors from the 16-bit loads of the 34-byte Q8_0 blocks.
- What it does: with `GGML_CUDA_MXFP8_GROUPED=1`, an unfused MUL_MAT_ID whose weight type converts to BF16 runs through the CUTLASS grouped GEMM of section 11 as MXFP8 x MXFP8 (E4M3, one power-of-two scale per 32 values along K). The grouped code is templated on the format. The weights are converted once through BF16, 16 experts at a time, and kept (about 10.7 GB for the down experts of this model); each activation row is quantized by one warp. K must be a multiple of 256.
- On its own it does not help: the GEMM takes 1.68 ms per layer, but scattering its rows to the MUL_MAT_ID result costs 1.33 ms. Section 17 removes the scatter.
- Test: `test-backend-ops -o MUL_MAT_ID_BLOCK_SCALES`, Q8_0 and Q6_K weights with a power-of-two magnitude per block and distinct experts per token. With the env set, a weight scale code off by one fails all 4 cases (NMSE 0.25).
- Hardware scope: Blackwell (SM120/SM121), built with `GGML_CUDA_NVFP4_GROUPED=ON`. Correctness and KLD were also checked on an RTX PRO 6000 (sm_120, built for `120a-real`; mean KLD 0.0761 with sections 15 to 17); performance only on GB10.

## 17. MoE weighted reduction fused into the grouped GEMM

- Commit: `ggml-cuda : grouped MXFP8 GEMM for the other expert weight types (opt-in)` (Clawma), one commit with section 16: the grouped GEMM alone did not help.
- Status: on whenever section 16 runs; deployed in clawma-0.3.
- Why: the grouped GEMM writes its rows in expert order. The epilogue scattered them to `[N, n_used, n_tokens]` (1.33 ms per down layer) and the weighted reduction read them back (0.73 ms), both bandwidth bound.
- What it does: when a MUL_MAT_ID on the grouped path is followed by the weighted reduction (`experts * weights`, or `(experts * expert_scale) * weights`, summed over the slots), one kernel reads the GEMM rows through the inverse of the row assignment and writes the token sums (0.73 ms). The MUL_MAT_ID result is never written. The output may share memory with the expert ids, which are only read before the GEMM; without that, the memory range check rejected 29 of the 39 down layers.
- Test: `MUL_MAT_ID_BLOCK_SCALES` with `reduce` 1 and 2. Doubling the sums without an expert scale and dropping the expert scale fails both (NMSE 0.25 and 185); `MOE_DOWN_SUM` (79) and `MOE_REDUCE` (8) pass with the grouped paths on.
- Performance, NVFP4-HQ, sections 16 and 17 on top of 15:
  - `llama-bench`, two interleaved rounds: 8k prefill 4,847 / 4,870 -> 5,177 / 5,180 tok/s (+6.6%), 4k 4,962 / 4,982 -> 5,349 / 5,313 (+7.2%), decode unchanged.
  - Server, back to back: cold 8k prefill 3,913 -> 4,152 tok/s (+6.1%), 58% of HyperFlare 0.7.9; AgentPerf single end to end 83.3 -> 84.7 tok/s; SpeedBench C=1 108.2 -> 108.6 per user.
  - nsys at 4,096 tokens: the down projection takes 1.68 ms (GEMM) + 0.73 ms (reduction) + 0.25 ms (activation quantize) per layer, against 3.3 ms (MMQ) + 0.73 ms before.
- Accuracy: wikitext-2, 12 x 2,048 tokens against the BF16 reference: mean KLD 0.0755 -> 0.0781, same top token 89.47% -> 89.13%, PPL ratio 1.0014 -> 1.0076.

## 18. Loads of the fused MoE reduction in flight together

- Commit: `ggml-cuda : load the expert rows of the fused MoE reduction together` (Clawma), kept on branch `rel03-with-kred` of the working tree, not in clawma-0.3.
- Status: not carried. Deployed for a few hours on 2026-12-23, then dropped after the A/B below showed no end-to-end gain.
- What it does: the reduction kernel of section 17 loads the GEMM rows of up to 8 slots before it sums them, instead of loading and adding one slot at a time. The sum keeps the same order, so the results do not change.
- Test: `MUL_MAT_ID_BLOCK_SCALES`, `MOE_DOWN_SUM` and `MOE_REDUCE` pass. Zeroing the last slot's rows fails the 4 reduce cases with 8 slots (NMSE 0.08 to 0.16).
- Performance, NVFP4-HQ with dense and grouped MXFP8:
  - ncu on GB10: 0.96 -> 0.68 ms per call.
  - `llama-bench`, two interleaved rounds: 4k prefill 5,313 / 5,320 -> 5,301 / 5,329 tok/s, 8k 5,176 / 5,172 -> 5,183 / 5,184 (within noise).
  - Against the clawma-0.3 code with only this commit reverted, 4 interleaved rounds: 4k 5,503 (reverted) vs 5,499 tok/s (with it), 8k 5,352 vs 5,352. About 11 ms per 4,096-token ubatch was expected; it does not show.
- Accuracy: unchanged (same summation order).

## 19. Conv state fused with BF16 activations

- Commits: `tests : cover the BF16 conv state + ssm_conv + silu graph` and `ggml-cuda : fuse the conv state with BF16 activations` (Clawma).
- Status: always on.
- Why: the conv-state fusion (cast, concat, the transposing CONT of the rollback graph, the state store, `ssm_conv` and SILU in one kernel) required every tensor to be F32, so with `--act-type bf16` it never fired.
- What it does: both graph builders fuse with BF16 activations, the plain one and the replay one that the server uses whenever MTP drafting is on. The fused result is bit-exact with the unfused graph.
- Test: `test-backend-ops -o SSM_CONV_STATE` 50/50, including BF16 cases for both builders and 10 exact-store cases. Reading a wrong channel in the BF16 kernel, or skipping the BF16 rounding of the window, fails the BF16 cases.
- Performance, NVFP4-HQ with dense and grouped MXFP8, against section 18:
  - `llama-bench`, two interleaved rounds: 4k prefill 5,314 / 5,340 -> 5,509 / 5,494 tok/s, 8k 5,192 / 5,179 -> 5,345 / 5,346 (+3.0% to +3.7%).
  - Server, back to back: cold 8k prefill 4,078 -> 4,359 tok/s (+6.9%), 61% of HyperFlare 0.7.9; SpeedBench C=1 107.2 -> 108.4 per user; AgentPerf single end to end 80.7 -> 84.9 (the baseline arm ran low; treat as noise).
  - The server gains more than `llama-bench` because, with MTP on, it uses the replay builder, whose unfused form also ran a transposing CONT ([1](#1-ragged-ubatches-for-gdn-hybrid-models)).
- Accuracy: unchanged (bit-exact).

## Already in upstream master at the base

Checked with `git log --grep` on `06a0bf671`, so not carried here: #32004, #32009, #33868, #30685, #31927, #32137, #33682, #33473, #34267, #33963, #33000, #33600, #33618, and #34386 (tiled `ssm_conv` state fusion, which we had also written independently).

## Candidates (not applied)

Patches proposed for the tree but not in it. Each stays here until it is applied (moved to the numbered sections) or dropped (moved to [Tried and not carried](#tried-and-not-carried)).

### C1. Fused gate/up MMQ writes the quantized src1 of the down projection

- PR: https://github.com/ggml-org/llama.cpp/pull/34719 (Aman Gupta), open. Four commits; depends on the convert scratch of #34122, which is in the base.
- What it does: the fused gate/up/GLU MMQ kernel also writes the GLU output already quantized in the down projection's MMQ src1 layout (q8_1, or NVFP4 with the checkpoint's static input scale), so the down projection skips its quantize, and for `MUL_MAT_ID` also its gather. When the down projection is the only reader, the F32/BF16 GLU write is skipped too.
- Upstream numbers: GB10, dense NVFP4 Qwen3.6-27B, pp2048 +5.3% (`-ub 512`) and +6.6% (`-ub 2048`). Qwen4-35B-A3B Q4_K_M (MoE) on the Spark only +0.9% / +0.5%, because a MoE down projection has a short K and its quantize is a small share.
- Accuracy: q8_1 path bit-identical to master (Q4_K and Q8_0 MoE checked upstream). The NVFP4 W4A4 path changes numerics: activations use the static `input_scale` for every column instead of each column's amax.
- Why not applied: about 900 lines across 15 core CUDA files (MMQ, fusion, quantize, graph-optimize scratch). It changes NVFP4 activation numerics, so Recipe A's accuracy would need re-measuring. The expected Qwen4 gain is within run-to-run noise. It cherry-picks onto `clawma-0.1` with one small conflict: `mmq_get_q8_1_ds_layout` gained a `cc` argument in #35103, so the moved copy and the two new call sites take `cc`. That port is on a local branch, `pr-34719-apply`; it has not been built or measured.
- To evaluate: build from that branch; measure 8k cold prefill (Q4_K_XL and NVFP4 + BF16) against the current tip in interleaved rounds; run perplexity/KLD against the BF16 reference. Apply only if it beats noise.

### C3. No host prompt cache and no context checkpoints

- Why: Recipe B uses the defaults `--cache-ram 8192` and `--ctx-checkpoints 32`. Between turns the server copies a slot's state into the host cache (entries up to about 2 GB were logged in AgentPerf), which may land on time to first token. Turning both off may also lose prefix reuse on this hybrid (recurrent) model.
- Measured: AgentPerf single, Recipe B, then `-cram 0 -ctxcp 0`, then Recipe B again (170 requests each, no deferrals or crashes).

| Run | End-to-end tok/s | Output tok/s | TTFT p50 / p95 ms | Cached / uncached prompt tokens |
|---|---|---|---|---|
| Recipe B | 80.4 | 109.7 | 434 / 1,529 | 2,344,230 / 187,279 |
| `-cram 0 -ctxcp 0` | 28.2 | 106.7 | 3,920 / 13,528 | 0 / 2,532,181 |
| Recipe B again | 77.4 | 104.4 | 429 / 1,519 | 2,344,562 / 187,283 |

- Result: without checkpoints the hybrid model cannot reuse any prefix, so every turn re-prefills its whole prompt: 13.5 times the prefill work, TTFT 9 times longer and end-to-end throughput down 64%. Decode is unaffected. The host cache copies cost nothing visible next to that.
- Decision: keep the defaults.

### C5. MoE expert matmuls: one weight pass per expert

The expert matmuls are about 30% of Recipe B prefill and the largest remaining gap to HyperFlare. The measurements below use `test-backend-ops perf`, with the prefill shapes added to the perf cases in a scratch tree: 4,096 tokens, 256 experts, top 8, BF16 activations, gate/up `[2048 -> 1024]`, down `[512 -> 2048]`.

| Case | Q4_K | Q5_K | Q6_K | Q8_0 |
|---|---|---|---|---|
| MoE gate/up, 256 experts (TFLOPS) | 23.9 | 21.5 | 19.5 | 18.9 |
| MoE down, 256 experts | 17.9 | 17.0 | 15.7 | 15.2 |
| MoE gate/up, 32 experts, 2,000 tokens | 32.4 | 28.1 | 26.1 | 26.9 |
| Dense MMQ `[2048 -> 8192]`, 2,000 tokens | 55.1 | 54.5 | 43.8 | 58.6 |
| Dense cuBLAS (section 10), 4,096 tokens | 61.7 | 62.4 | 59.6 | 61.2 |

- **The weight format is not the limit:** Q8_0 experts are no faster than Q4_K ones. Throughput falls with the number of tokens per expert: dense 55, about 500 per expert 32, about 128 per expert 24.
- **What Nsight Compute shows:**
  - The MoE and dense kernels are the same `mul_mat_q<Q4_K, J=128>`: 255 registers, 58 KB of shared memory, one block of 8 warps per SM (16.7% occupancy).
  - Each block takes about 61 µs in both. The MoE launch has 4,096 blocks for 137 GFLOP, the dense one 1,024 blocks for 67 GFLOP, so a MoE block does half the useful work of a dense one.
- **The tiles are half empty.** MMQ sizes the tile for the average token count per expert (`mmq.cu`, 128 here), and about half the experts get more than that, so they need a second, nearly empty tile.
- **Cost of a block:**
  - Forcing J=64 gives 6,144 blocks of about 41 µs and the same 5.2 ms.
  - So a block costs about 21 µs fixed (loading and unpacking the 128-row weight slice) plus about 0.32 µs per token column of the tile, used or not.
  - Narrower tiles trade wasted columns for more weight passes. J=64, 96 and 112 gave no gain or a loss.
- **Target:** one weight pass per expert with a tile as wide as that expert's tokens. The ideal of 2,048 full blocks would halve these matmuls (about 15% of prefill). Ways there:
  - A tile wider than 128 split across two blocks that share the unpacked weights through a cluster (sm_12x has thread block clusters).
  - A persistent kernel that keeps an expert's unpacked weight slice in shared memory and loops over its tokens.
  - Shrinking the per-block weight cost with weights stored ready for the kernel (a reordered layout, as decode-oriented engines do).
- **Not yet done:** none of these is written yet. Real routing is skewed (a few experts get many times the mean), which favors the persistent form. For NVFP4-HQ, sections 11 and 16 move the experts off MMQ to grouped GEMMs instead.

### Measured on Recipe B

Each PR applied alone on the `clawma-0.1` tip (`b8a06d043`) and built the same way. `llama-bench` 8k prefill (`-p 8192 -b 4096 -fa 1`), interleaved rounds against the tip (3 rounds for Recipe B, 2 for the others), Q4_K_XL.

| Configuration | Tip | #34310 | #34808 | #33351 |
|---|---|---|---|---|
| Recipe B: `-ub 4096`, BF16 | 3,594 tok/s | 0.0% | +0.1% | 0.0% |
| `-ub 2048`, BF16 | 3,551 | -0.3% | -0.1% | not run |
| `-ub 2048`, F32 | 2,739 | 0.0% | +2.3% | not run |
| `-ub 1024`, BF16 | 3,353 | +4.0% | +0.1% | not run |
| `-ub 1024`, F32 | 2,644 | +2.8% | +1.6% | not run |
| Decode `tg128`, Recipe B | 57.1 tok/s | -0.4% | -1.1% | -1.2% |

- #34310 pipelines the expert matmuls only up to 128 tokens per expert, so it helps at `-ub 1024` and does nothing at Recipe B's 4096, which is faster without it. It does not apply to NVFP4.
- #34808 fuses only F32 activations, so it does nothing with `--act-type bf16`. [Patch 25](#changes-in-clawma-04) handles the BF16 gate and gained 3.53% at 8k in the 0.4 series.
- #33351 changes nothing measurable on GB10. Its upstream diff no longer applies; the measured port is the same one-line change.

None is applied: no PR changes Recipe B by more than noise.

## Tried and not carried

Full list with numbers in [DEADENDS.md](DEADENDS.md). The main ones:

- CUTLASS grouped GEMM for the NVFP4 expert matmuls, first version (2026-12-21): 3.5x faster at kernel level, break-even end to end (the passes around it cost as much as it saves), and dropped for a mean KLD of 0.073. Brought back as [11](#11-cutlass-grouped-gemm-for-the-nvfp4-experts): with activations quantized once and the BF16 intermediate it gains 2.7%, and its KLD matches the MMQ NVFP4 path.
- Hyper-connection norm alias and making the fused `hc_post` + norm kernel fire (an earlier attempt on the F32, `-ub 2048` recipe): about 1 to 2%, within noise. Section 7 is the later version on Recipe B, measured in interleaved rounds.
- Adaptive draft length for MTP: lower at C=16 (218.1 -> 170.4 aggregate).
- Host top-k sampling fast path: +2 to 5% under concurrency, but it did not remove the CPU pauses it targeted, so the analysis behind it was mostly wrong.
- FlashInfer (a study, nothing built). Attention is about 4% of Recipe B prefill and llama.cpp's is already faster than HyperFlare's there. Qwen4's sparse attention does not fit FlashInfer's API. The tree already has a chunked GDN prefill kernel (at most +0.7%). Sampling only helps decode, which `--backend-sampling` already covers. The fused-MoE and FP4 paths are NVFP4-only and reached through Python. Expert matmuls need a W4A16 kernel (BF16 activations, 4-bit weights decoded in registers) rather than a library call; see [qwen4/RESULTS.md](qwen4/RESULTS.md#where-prefill-time-goes-recipe-b).

## How the numbers were measured

DGX Spark GB10 (sm_121a, 121 GB unified memory, CUDA 13.0), Qwen4-35B-A3B UD-Q4_K_XL target (NVFP4-HQ where a section says so, as for sections 11 to 19) with the MTP head (Q4_K) as draft, `--spec-draft-n-max 3`, default sampling, one GPU job at a time, single runs (run-to-run noise 1 to 4%). Tools and settings are in [TOOLS.md](TOOLS.md); accuracy is wikitext-2 perplexity and KL divergence (`clawma/bench/run_accuracy.sh`).
