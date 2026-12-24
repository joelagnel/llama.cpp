# Qwen4-35B-A3B results: clawma-0.1, upstream llama.cpp and HyperFlare

DGX Spark (GB10, sm_121a, 121 GB unified memory, CUDA 13.0). Measured 2026-12-21 to 2026-12-22. Single runs with default sampling, except [Sampling and probabilistic drafts](#sampling-and-probabilistic-drafts); run-to-run noise is 1 to 4%. The tables are for clawma-0.1 unless a row says otherwise. Later builds: the cold prefill of each step in [RECIPES.md](../RECIPES.md#cold-prefill), clawma-0.3 in [RELEASE.md](../RELEASE.md#clawma-03-2026-12-23) and [clawma-0.4 vs. HyperFlare 0.7.9](../RECIPES.md#comparison-clawma-04-and-hyperflare-079).

## Table of Contents

- [Configurations and checkpoints](#configurations-and-checkpoints)
- [Decode and concurrency](#decode-and-concurrency)
- [Cold prefill](#cold-prefill)
- [Speculative decoding statistics](#speculative-decoding-statistics)
- [Sampling and probabilistic drafts](#sampling-and-probabilistic-drafts)
  - [Screen](#screen)
  - [Full suite](#full-suite)
  - [Batch size](#batch-size)
  - [Where the gains come from](#where-the-gains-come-from)
- [Where prefill time goes (Recipe B)](#where-prefill-time-goes-recipe-b)
- [Accuracy against BF16 (wikitext-2)](#accuracy-against-bf16-wikitext-2)
- [AA Deployment Accuracy Battery](#aa-deployment-accuracy-battery)
- [Draft model study](#draft-model-study)
- [Benchmark settings](#benchmark-settings)

## Configurations and checkpoints

| Label | Engine | Target checkpoint | Draft and speculation |
|---|---|---|---|
| Upstream | llama.cpp master `6a72ead81` (2026-12-20) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-Q4_K_XL` (33.7 GiB, 2 shards) | MTP head `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` (1.5 GiB), `--spec-type draft-mtp --spec-draft-n-max 3` |
| Clawma Q4_K_XL | clawma-0.1: master `06a0bf671` + the patches in [PATCHES.md](../PATCHES.md) | same `UD-Q4_K_XL` | same MTP head, 3 drafts, `--spec-draft-vocab vocab-65536.json` |
| Clawma Q4_K_XL + BF16 | clawma-0.1 + `--act-type bf16 -b 2048 -ub 2048` | same `UD-Q4_K_XL` | same |
| Clawma Recipe A | clawma-0.1 + BF16 activations | [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) (ModelOpt post-training quantization) converted to GGUF (41.3 GiB) | same |
| HyperFlare FP4-Local | flare 0.7.8 | [nvidia/Qwen4-35B-A3B-FP4-Local](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local) branch `gb10` at `3f8e116fcb` (NVIDIA's signed core, deployment `gb10-tp1`, 34.3 GB) | built into the core: `dflash2` method on the checkpoint's own MTP weights (`mtp_only`), up to 7 drafts, adaptive, packed verification |
| HyperFlare, old core | flare 0.7.7 | [local-inference-lab/Qwen4-35B-A3B-NVFP4](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4) (32.0 GiB), core exported locally | MTP, up to 5 drafts |

FP4-Local was trained with quantization-aware distillation (QAD) by ModelOpt 0.49, producer "quatrain". Its routed experts are NVFP4 with BF16 activations (W4A16). Attention, GDN, shared experts and lm_head are MXFP8. Its manifest names Qwen source revision `849378c8` (2026-12-04), which predates Qwen's 2026-12-07 MTP weight update; the Unsloth MTP heads used by llama.cpp carry the updated weights. The FP4-Local core is the current head of the `gb10` branch, and no other NVIDIA Qwen4 core exists for GB10. flare 0.7.9 was released on 2026-12-22, after these runs; its release notes list no Qwen4 decode or prefill changes.

## Decode and concurrency

Output tokens per second; higher is better.

| Test | Upstream | Clawma Q4_K_XL | Clawma Q4_K_XL + BF16 | Clawma Recipe A | HyperFlare FP4-Local | HyperFlare, old core |
|---|---|---|---|---|---|---|
| SpeedBench C=1, per user | 91.3 | 107.8 | 105.6 | 77.2 | **151.2** | 92.3 |
| SpeedBench C=4, aggregate | 91.4 | 179.0 | 172.0 | 137.9 | **283.5** | 172.6 |
| SpeedBench C=16, aggregate | 218.1 | 275.0 | 278.7 | 238.2 | not run | 328.2 |
| AgentPerf single, output | 94.9 | **111.6** | 111.4 | 80.1 | 109.1 | 96.0 |
| AgentPerf single, end to end | 67.2 | 75.4 | 76.2 | 63.7 | **95.1** | 84.5 |
| AgentPerf single, TTFT p50 | 446 ms | 449 ms | 447 ms | | **175 ms** | 190 ms |
| AgentPerf single, TTFT p95 | | 2,282 ms | | | **659 ms** | |
| AgentPerf 4 parallel replays, aggregate | 94.8 | 100.5 | not run | 103.8 | **163.9** | 127.6 |

The Clawma Q4_K_XL + BF16 column ran at `-ub 512` with 4 drafts, except C=16 (`-ub 2048`, 3 drafts).

Clawma Q4_K_XL as a share of HyperFlare FP4-Local:

| Test | Share |
|---|---|
| SpeedBench C=1 | 71% |
| SpeedBench C=4 | 63% |
| AgentPerf single output | 102% |
| AgentPerf single end to end | 79% |
| AgentPerf 4 parallel replays | 61% |

In AgentPerf both engines process about the same uncached prompt tokens (191k for Clawma, 201k for HyperFlare), and about 93% of prompt tokens are served from the prompt cache. The end-to-end gap is therefore time to first token on the uncached part.

## Cold prefill

An 8,192-token prompt at concurrency 1, through the server: prompt length divided by TTFT p50.

| Configuration | tok/s | Share of HyperFlare FP4-Local |
|---|---|---|
| Upstream, Q4_K_XL | 2,006 | 28% |
| Clawma Q4_K_XL, default batch | 2,098 | 30% |
| Clawma Q4_K_XL, `-ub 2048` | 2,371 | 33% |
| Clawma Q4_K_XL + BF16, `-ub 2048` | 2,907 | 41% |
| Clawma Q4_K_XL + BF16, `-ub 4096` | 3,097 | 44% |
| Clawma Recipe A (NVFP4 + BF16, `-ub 2048`) | 3,406 | 48% |
| HyperFlare, old core | 6,829 | 96% |
| HyperFlare FP4-Local | **7,086** | 100% |

## Speculative decoding statistics

| Engine | Draft | Accepted drafts per round | Tokens per decode step (with the bonus token) |
|---|---|---|---|
| Clawma Q4_K_XL (all 680 suite requests) | MTP head Q4_K, 3 drafts | 2.37 of 3 (79.0% of drafted tokens) | about 3.37 |
| HyperFlare FP4-Local (SpeedBench C=1) | `dflash2` on its own MTP weights, up to 7 | 2.73 (`flare_accepted_draft_tokens` / `flare_draft_request_rounds`) | about 3.73 |

HyperFlare produces about 11% more tokens per decode step but decodes about 40% faster at SpeedBench C=1. Most of its decode lead therefore comes from cheaper steps, not from higher acceptance. The Clawma rounds are derived as drafted tokens divided by 3.

## Sampling and probabilistic drafts

Every other table on this page uses the server's default sampling and greedy drafts. This section measures the two speculative sampling switches of upstream [#27694](https://github.com/ggml-org/llama.cpp/pull/27694) and the sampling from the Qwen4 model card. Its runs use clawma-0.1 with the fixes for backend sampling with graph arenas ([PATCHES.md](../PATCHES.md#6-fixes-for-backend-sampling-with-graph-arenas)); without them, `--backend-sampling` crashed the server under concurrent load.

- `--spec-draft-sampling probabilistic`: drafts are sampled from the draft distribution and accepted with probability min(1, p/q) (rejection sampling), so the output keeps the target distribution. The default, `greedy`, accepts a draft only when the target sample equals the draft's top token. This draft path runs on the CPU.
- `--backend-sampling`: the target samples on the GPU instead of the CPU.
- Model-card sampling: `--temp 1 --top-p 0.95 --top-k 20 --min-p 0`. The GGUF defaults are the same except `min-p 0.05`.

### Screen

clawma-0.1 with the fixes, Q4_K_XL + BF16 (`--act-type bf16 -b 2048 -ub 2048`), MTP Q4_K head, `-kvu`, reduced draft vocabulary, model-card sampling set on the server, one slot. Per configuration: SpeedBench coding C=1 (10 requests after 3 warm-up) and three 1,000-word essays, which are prose rather than code. Acceptance is accepted drafts over drafted tokens, from the server log.

| Draft sampling | Target sampling | Drafts | SpeedBench C=1, per user | Essay, median tok/s | Acceptance, SpeedBench / essay |
|---|---|---|---|---|---|
| greedy | CPU | 3 | 103.1 | 71.0 | 58.6% / 33.8% |
| greedy | GPU | 3 | 100.9 | 72.2 | 60.9% / 34.5% |
| **probabilistic** | **GPU** | **3** | 106.4 | **75.3** | 67.4% / 39.2% |
| probabilistic | GPU | 2 | 99.0 | 75.4 | 73.8% / 46.8% |
| probabilistic | GPU | 4 | 112.9 | 72.7 | 57.9% / 30.4% |
| probabilistic | GPU | 5 | **115.9** | 64.7 | 53.5% / 23.2% |

- **Probabilistic drafts are the gain.** At 3 drafts they raise acceptance by about 7 points on code and 5 on prose, for +5% on SpeedBench and +4% on essays over greedy drafts.
- **GPU target sampling alone is neutral here** (-2% on code, +2% on prose, within noise), but it gains 4.6% in AgentPerf ([Where the gains come from](#where-the-gains-come-from)).
- **Draft length trades code against prose.** Code accepts long drafts, so it keeps gaining up to 5 drafts. Prose rejects them, and 5 drafts lose 14% on essays. 3 drafts is the best balance. 2 drafts, from the RTX Spark recipe, ties on prose but loses 7% on code.

### Full suite

The best balanced configuration (probabilistic, GPU sampling, 3 drafts, model-card sampling, BF16 with `-b 2048 -ub 2048`, `--load-mode none`) through the full suite, against the earlier Clawma Q4_K_XL run (default batch, greedy drafts, CPU sampling, GGUF default sampling):

| Test | Clawma Q4_K_XL | **Clawma, new recipe** | Change |
|---|---|---|---|
| SpeedBench C=1, per user | 107.8 | 111.2 | +3% |
| SpeedBench C=4, aggregate | 179.0 | 193.2 | +8% |
| SpeedBench C=16, aggregate | 275.0 | 306.0 | +11% |
| AgentPerf single, output | 111.6 | 111.2 | 0% |
| AgentPerf single, end to end | 75.4 | 81.6 | +8% |
| AgentPerf single, TTFT p50 / p95 | 449 / 2,282 ms | 411 / 1,529 ms | -9% / -33% |
| AgentPerf single, measured duration | 410 s | 379 s | -8% |
| AgentPerf 4 parallel replays, aggregate | 100.5 | 114.5 | +14% |
| Cold 8k prefill | 2,098 | 2,969 | +42% |

No request failed. The 4-parallel-replay phase is the load that crashed the server before the fixes.

### Batch size

The same configuration with only `-b 2048 -ub 2048` changed to `-b 4096 -ub 4096`:

| Test | 2048 | 4096 | Change |
|---|---|---|---|
| SpeedBench C=1, per user | 111.2 | 107.0 | -4% (noise; decode does not use the batch size) |
| SpeedBench C=4, aggregate | 193.2 | 189.3 | -2% |
| SpeedBench C=16, aggregate | 306.0 | 308.8 | +1% |
| AgentPerf single, end to end | 81.6 | 81.9 | 0% |
| AgentPerf single, TTFT p50 / p95 | 411 / 1,529 ms | 408 / 1,521 ms | 0% |
| AgentPerf 4 parallel replays, aggregate | 114.5 | 115.3 | +1% |
| Cold 8k prefill | 2,969 | 3,091 | +4% |

Only the long cold prompt gains measurably; AgentPerf serves about 93% of its prompt tokens from the prompt cache. Recipe B uses 4096 because it costs nothing measurable elsewhere.

Every phase of the 4096 run, and the 4-parallel-replay phase of the 2048 run, was checked against the server log for extra traffic: the server started exactly the requests the tools send, including AgentPerf's 2 calibration requests per replay, and no request waited for a free slot.

### Where the gains come from

AgentPerf single replay with Recipe B, then with one change reverted at a time. One slot, same build, run back to back; every run made exactly 170 requests (168 turns and 2 calibration requests) and none waited for a slot.

| Configuration | End to end tok/s | Output tok/s | TTFT p50 / p95 | Recipe B's gain from this change, end to end |
|---|---|---|---|---|
| Recipe B | 81.8 | 111.3 | 417 / 1,554 ms | |
| Greedy drafts | 80.3 | 108.5 | 420 / 1,520 ms | +1.9% |
| CPU target sampling | 78.2 | 104.5 | 416 / 1,540 ms | +4.6% |
| `min-p 0.05` (GGUF default) | 81.4 | 111.0 | 424 / 1,506 ms | +0.5% (noise) |
| F32 activations, default batch | 75.7 | 113.1 | 456 / 2,313 ms | +8.1% |

| Change | Effect |
|---|---|
| BF16 activations with `-b 4096 -ub 4096` | The largest gain: prefill 2,098 -> 3,091 tok/s on an 8k prompt and a third lower AgentPerf TTFT p95. It costs about 2% of decode (113.1 -> 111.3 output tok/s). |
| GPU target sampling | +4.6% end to end and +6.5% decode in AgentPerf, although it was neutral in the screen's single-request SpeedBench and essays. A likely cause: sampling on the CPU copies the full 248,320-token logits for every verified position. |
| Probabilistic drafts | +1.9% end to end in AgentPerf through higher acceptance (+2.6% decode); +5% on code and +4% on prose in the screen. |
| Model-card `min-p 0` | Noise either way. It is kept because it is the model card's setting and HyperFlare's default. |
| `-b 4096 -ub 4096` instead of 2048 | Cold prefill +4%; nothing else measurable ([Batch size](#batch-size)). |
| `--load-mode none` | Keeps the PLE table in RAM; no steady-state speed effect expected ([SERVING.md](SERVING.md#ple-tables-and-load-mode)). |
| Fixes for backend sampling | No speed effect; they make `--backend-sampling` usable under concurrency ([PATCHES.md](../PATCHES.md#6-fixes-for-backend-sampling-with-graph-arenas)). |

Single runs, with run-to-run noise of 1 to 4%. The leave-one-out gains add up to more than the measured total against the old Clawma Q4_K_XL run (75.4 -> 81.8, +8.5%), so the changes overlap: with F32 activations, the drafting and sampling changes alone measured 75.7, about the same as the old run. Treat the individual figures as rankings, not exact shares. The concurrency gains (+8% at C=4, +11% at C=16) were not separated.

## Where prefill time goes (Recipe B)

Nsight capture with NVTX per graph node (`GGML_CUDA_NVTX=1 GGML_CUDA_DISABLE_GRAPHS=1`), `llama-bench -p 8192 -b 4096 -ub 4096 -at bf16`, warm repetition: 0.276 ms of GPU time per prompt token (3,622 tok/s), GPU 100% busy. Q4_K_XL, clawma-0.1 build: the capture predates [PATCHES.md](../PATCHES.md) sections 7 to 19. HyperFlare is about 0.141 ms per token; its split below comes from an older capture by kernel-name patterns and is approximate.

| Area | Clawma, ms per token | Share | HyperFlare, ms per token |
|---|---|---|---|
| Hyper-connection chain: combine (`hc_post`), `HC_PRE`, the hc down/inject and up matmuls, the norms after `hc_combine` and `l_last` | about 0.062 | 22% | about 0.012 |
| MoE experts: fused gate/up 16.4%, down 11.3%, router-weighted multiply 2.4% | 0.083 | 30% | about 0.054 |
| Dense matmuls: GDN qkvz 7.0%, `ssm_out` 3.0%, attention q and output, shared experts | about 0.045 | 16% | about 0.036 |
| Other memory-bound passes: conv-state concat 3.1%, ssm conv, z gate | about 0.040 | 15% | small |
| GDN core, attention, indexer | about 0.033 | 12% | about 0.035 |

- The hyper-connection kernels already run at 210 to 250 GB/s; they are slow because the chain passes over the 4-stream residual (16 KB per token in BF16) about 7 times per block, where reading and writing it once would take about 0.012 ms per token, HyperFlare's time.
- Matching HyperFlare's expert time would save about 0.029 ms per token (about 10% of prefill); a dense BF16 matmul path would save about 3%.
- Compared with the F32 `-ub 2048` profile in [BASELINE.md](../BASELINE.md#where-prefill-time-goes-exact-per-op-attribution) (0.397 ms per token), BF16 activations and the larger batch cut most of the memory-bound passes.

## Accuracy against BF16 (wikitext-2)

wikitext-2 test, 12 x 2,048 tokens, `llama-perplexity` KL divergence against the unquantized [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) converted to a BF16 GGUF (104 GB, `--no-mtp`). BF16 perplexity is 6.138 +/- 0.142.

| Checkpoint | Mean KLD | 99.9th percentile KLD | Same top token | Perplexity vs BF16 |
|---|---|---|---|---|
| Q8_0 (Unsloth) | 0.0227 | | 94.0% | -0.1% |
| UD-Q4_K_XL, F32 activations | 0.0388 | 1.49 | 92.3% | -0.03% +/- 0.32% |
| UD-Q4_K_XL, BF16 activations | 0.0384 | 1.24 | 92.3% | -0.3% +/- 0.3% |
| NVFP4-HQ (michaelw9999, best community NVFP4 GGUF) | 0.0660 | 2.28 | 90.0% | +0.5% +/- 0.4% |
| NVIDIA NVFP4 converted, BF16 activations (Recipe A) | 0.0854 | 3.33 | 88.6% | +1.2% +/- 0.5% |

Weights and activation precision, measured on 2026-12-23 with the build of [PATCHES.md](../PATCHES.md) sections 7 to 10. llama.cpp's NVFP4 path on Blackwell also quantizes the activations to FP4 (W4A4) by default; `GGML_CUDA_MMQ_PREC=q8` keeps them at 8 bits (W4A8). Same wikitext reference; `llama-bench` 8k prefill and decode at `-b/-ub 4096`, BF16:

| Weights | Activations | Mean KLD | Same top token | 8k prefill tok/s | Decode tok/s |
|---|---|---|---|---|---|
| UD-Q4_K_XL | q8_1 | 0.0365 | 92.4% | 3,962 | 56.8 |
| NVFP4-HQ (NVFP4 expert gate/up; Q8_0 expert down and dense) | FP4 (default) | 0.0645 | 90.2% | 4,235 | 58.4 |
| NVFP4-HQ | 8-bit | 0.0451 | 91.8% | 3,863 | 58.3 |
| NVIDIA NVFP4 converted (NVFP4 experts, BF16 dense) | FP4 (default) | 0.0854 | 88.6% | 4,220 | 37.1 |
| NVIDIA NVFP4 converted | 8-bit | 0.0563 | 91.0% | 3,730 | 37.2 |
| NVIDIA NVFP4 experts + Q8_0 dense (hybrid) | FP4 (default) | 0.0854 | 88.6% | 4,151 | 57.5 |
| NVIDIA NVFP4 experts + Q8_0 dense (hybrid) | 8-bit | 0.0566 | 90.3% | 3,740 | 57.4 |

- **FP4 activations** cause about a third of the NVFP4 loss: KLD 0.085 -> 0.056 for the NVIDIA file, 0.064 -> 0.045 for HQ. The rest is the NVFP4 weights. The NVIDIA file's 0.085 is unchanged from Recipe A, so the build is not a factor.
- **Speed:** NVFP4 is only faster with FP4 activations (HQ +7% prefill against Q4_K_XL); with 8-bit activations it is slower than Q4_K_XL.
- **Decode:** the NVIDIA file decodes at 37 tok/s because its dense layers are BF16. HQ, whose dense layers are Q8_0, decodes at 58.
- **Earlier CUTLASS run:** the CUTLASS grouped NVFP4 GEMM's KLD of 0.073 ([DEADENDS.md](../DEADENDS.md)) matches the FP4 activations, not a kernel defect.

Later builds on NVFP4-HQ, same reference: 0.0636 for clawma-0.2, 0.0644 with the single-pass hyper-connection step, 0.0755 with MXFP8 dense matmuls and 0.0781 with the grouped MXFP8 experts, the clawma-0.3 configuration (0.0761 on an RTX PRO 6000). Details in [RELEASE.md](../RELEASE.md#accuracy).

The Q8_0 row was scored offline from saved logits (`score_topk.py`). That scorer reads the 16-bit quantized logits in the file, so only its ratios are used. HyperFlare FP4-Local cannot be scored this way: llama.cpp cannot load that checkpoint, and an export of its core with prompt log-probabilities failed in the recipe code. Its KL divergence against BF16 comes from AA Stage 0 below.

## AA Deployment Accuracy Battery

Artificial Analysis Deployment Accuracy Battery v3.2 (`agentperf-local accuracy`, draft PR [ArtificialAnalysis/aa-agentperf-local#63](https://github.com/ArtificialAnalysis/aa-agentperf-local/pull/63)), standard profile, scored against the bundled native BF16 reference for `qwen4-35b-a3b`. The judge is `gpt-6-luna` at medium reasoning effort instead of AA's canonical `gpt-5.6-luna`. Judge-graded results are therefore comparable between the configurations here, but not strictly with AA's published numbers. HLE is pending dataset access. Terminal-Bench images run under amd64 emulation (`--terminalbench-force-build`).

Stage 0 (KL divergence on 96 positions of real coding trajectories):

| Configuration | KL all, raw / net of BF16 repeat floor | KL p95, net | Same top token | Status |
|---|---|---|---|---|
| Clawma Q4_K_XL (MTP Q4_K, 3 drafts) | 0.0315 / 0.0234 | 0.101 | 90.6% (100% on 28 high-confidence positions) | GREEN |
| Clawma NVFP4-HQ, clawma-0.2 | not listed / 0.037 | | | GREEN |
| Clawma NVFP4-HQ, clawma-0.3 configuration (Recipe B as deployed, RTX PRO 6000) | 0.0453 / 0.0371 | 0.154 | 92.7% (100% on 28 high-confidence positions) | GREEN |
| HyperFlare FP4-Local | pending | | | |
| llama.cpp BF16 | pending | | | |

Stage 1 (standard profile, HLE pending), against the native BF16 reference:

| Part | Clawma Q4_K_XL | Clawma NVFP4-HQ, clawma-0.3 configuration | BF16 reference | Status (both) |
|---|---|---|---|---|
| IFBench (60 x 2) | 41.7% (50/120) | 45.8% (55/120) | 48.3% | GREEN (z = -1.62 and -0.59; yellow at -1.80) |
| BFCL single turn (25) | 96% (24/25) | 96% (24/25) | 98.5% | GREEN |
| AA-Omniscience Public (150) | accuracy 12.7%, hallucination 13.7%, attempt rate 27% | accuracy 13.3%, hallucination 11.5%, attempt rate 24% | hallucination 13.1% | GREEN |
| Terminal-Bench 2.1 (8) | 7/8, coding token ratio 1.00 | 8/8, coding token ratio 0.83 | | GREEN |
| Verbosity (output tokens vs BF16) | 0.86x | 0.82x | gates at 0.50x and 1.20x | GREEN |
| Validity (failed requests) | 0% | 0% (303/303 completed) | | GREEN |
| Overall | | | | **GREEN** |

The clawma-0.3 configuration (NVFP4-HQ, Recipe B with all five variables, same flags as the Spark service) was run on an RTX PRO 6000 (sm_120), whose wikitext-2 KLD (0.0761) matches the Spark's (0.0781). HyperFlare FP4-Local and llama.cpp BF16 are queued.

## Draft model study

Decision: clawma-0.1 keeps the MTP Q4_K head with 3 drafts. It is the best draft for agent traffic, ties under concurrency, and loses only on single-request long output.

Screen: clawma-0.1, Q4_K_XL target, one slot, SpeedBench coding C=1 (10 requests), acceptance from the server log. MTP heads come from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF); the Q8_0 + Q2_K output head follows the [DGX Spark Qwen4 recipe](https://github.com/MichaelS1011/Qwen4-35B-A3B-DGX-Spark-Recipe). The DFlash2 drafters [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) and [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) were reconverted with the current converter, so the GGUF records the `attn_input` feature tap they were trained on.

| Draft | n-max | p-min | tok/s per user | Acceptance |
|---|---|---|---|---|
| DFlash2 RadixArk Q8_0 | 5 | 0 | **120.6** | 52.4% |
| DFlash2 RadixArk Q8_0 | 7 | 0 | 120.6 | 39.0% |
| DFlash2 incoai Q8_0 | 7 | 0 | 117.4 | 39.0% |
| DFlash2 RadixArk Q8_0 | 4 | 0 | 117.0 | 54.2% |
| DFlash2 incoai Q8_0 | 4 | 0 | 115.2 | 57.8% |
| MTP Q4_K | 5 | 0.3 | 111.7 | 55.4% |
| MTP Q4_K (current) | 3 | 0 | 110.5 | 63.8% |
| MTP Q8_0 | 5 | 0 | 109.7 | 48.5% |
| DFlash2 RadixArk Q8_0 | 3 | 0 | 108.1 | 62.8% |
| MTP Q8_0 | 5 | 0.3 | 107.8 | 48.1% |
| MTP Q8_0 | 4 | 0 | 106.7 | 54.7% |
| MTP Q8_0, output Q2_K | 5 | 0.3 | 104.7 | 48.4% |
| MTP Q8_0 | 3 | 0 | 104.3 | 62.1% |
| MTP Q8_0, output Q2_K | 4 | 0 | 103.3 | 49.8% |
| MTP Q8_0, output Q2_K | 6 | 0.3 | 102.8 | 43.9% |
| MTP Q8_0, output Q2_K | 5 | 0 | 102.4 | 45.2% |
| MTP Q8_0, output Q2_K | 3 | 0 | 98.3 | 59.0% |
| MTP BF16 | 3 | 0 | 97.7 | 64.4% |
| MTP BF16 | 5 | 0.3 | 96.7 | 50.4% |

An earlier sweep of the MTP Q4_K head by draft length (`p-min 0`) gave 105.6 to 107.8 tok/s at n=3, 107.8 at n=4, 107.6 at n=5, 107.3 at n=6 and 100.1 at n=7.

The best screened draft, RadixArk DFlash2 at n=5, through the full suite (the 4-parallel-replay phase was stopped once the decision was made):

| Test | MTP Q4_K, 3 drafts | DFlash2 RadixArk, 5 drafts |
|---|---|---|
| SpeedBench C=1, per user | 107.8 | **121.9** |
| SpeedBench C=4, aggregate | 179.0 | 182.2 |
| SpeedBench C=16, aggregate | 275.0 | 274.6 |
| AgentPerf single, output | **111.6** | 93.7 |
| AgentPerf single, end to end | **75.4** | 67.7 |
| AgentPerf single, TTFT p50 / p95 | 449 / 2,282 ms | 428 / 2,176 ms |
| Cold 8k prefill (default batch) | 2,098 | 2,188 |
| Draft acceptance | 79% (all suite requests) | 49.6% SpeedBench, 43.6% AgentPerf |

Findings:

- The precision of the MTP head does not change acceptance: Q4_K, Q8_0 and BF16 all accept 62 to 64% at n=3. A larger head only adds cost per draft step, so Q4_K is the best MTP head. Longer MTP chains are flat up to n=6 and lose at n=7.
- DFlash2 drafts a block in one pass, so it gains from longer drafts up to n=5. It wins on long single-request output (+13%) but loses on agent traffic (-10% end to end), where contexts are long, turns are short and its acceptance falls to 44%.
- The earlier DFlash2 dead end in [DEADENDS.md](../DEADENDS.md) (25 to 31% acceptance) came from Unsloth's DFlash2 GGUF. It lacks the `dflash.target_feature_tap` key, so llama.cpp fed the drafter the wrong hidden state ([#33695](https://github.com/ggml-org/llama.cpp/pull/33695)).
- Against HyperFlare, the draft is not the gap: Clawma's MTP-3 yields about 3.37 tokens per step and HyperFlare about 3.73. HyperFlare's lead comes from cheaper decode steps and faster prefill.

## Benchmark settings

| Benchmark | Tool | Settings |
|---|---|---|
| SpeedBench | AIPerf 0.12.0, SpeedBench coding split | C=1: 10 requests after 3 warm-up; C=4 and C=16: 64 requests after 4 warm-up; `--osl 4096`, server token counts, streaming |
| AgentPerf | agentperf-local 0.4.0, `agentperf-default-v1` | 168 turns, `--output-token-policy exact`, `--tool-choice none --tool-mode none`; 4 parallel replays use separate cache namespaces, aggregate = 4 x output tokens / wall time |
| Cold prefill | AIPerf 0.12.0 | `--isl 8192 --osl 16`, concurrency 1, 12 requests after 2 warm-up |
| Servers | llama-server | one slot `-np 1 -c 65536` (C=1, AgentPerf single, prefill); `-np 16 -c 262144` (C=4, C=16); `-np 4 -c 262144` (AgentPerf 4 replays); `--chat-template-kwargs '{"preserve_thinking": true}'` |
| | flare | `--memory-limit 70G --kv-cache-limit 262144 --embedding-table-storage ram`, core defaults otherwise |
