# Qwen4-35B-A3B results: clawma-0.1, upstream llama.cpp and HyperFlare

DGX Spark (GB10, sm_121a, 121 GB unified memory, CUDA 13.0). Measured 2026-12-21 to 2026-12-22. Single runs with default sampling; run-to-run noise is 1 to 4%.

## Table of Contents

- [Configurations and checkpoints](#configurations-and-checkpoints)
- [Decode and concurrency](#decode-and-concurrency)
- [Cold prefill](#cold-prefill)
- [Speculative decoding statistics](#speculative-decoding-statistics)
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

## Accuracy against BF16 (wikitext-2)

wikitext-2 test, 12 x 2,048 tokens, `llama-perplexity` KL divergence against the unquantized [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) converted to a BF16 GGUF (104 GB, `--no-mtp`). BF16 perplexity is 6.138 +/- 0.142.

| Checkpoint | Mean KLD | 99.9th percentile KLD | Same top token | Perplexity vs BF16 |
|---|---|---|---|---|
| Q8_0 (Unsloth) | 0.0227 | | 94.0% | -0.1% |
| UD-Q4_K_XL, F32 activations | 0.0388 | 1.49 | 92.3% | -0.03% +/- 0.32% |
| UD-Q4_K_XL, BF16 activations | 0.0384 | 1.24 | 92.3% | -0.3% +/- 0.3% |
| NVFP4-HQ (michaelw9999, best community NVFP4 GGUF) | 0.0660 | 2.28 | 90.0% | +0.5% +/- 0.4% |
| NVIDIA NVFP4 converted, BF16 activations (Recipe A) | 0.0854 | 3.33 | 88.6% | +1.2% +/- 0.5% |

The Q8_0 row was scored offline from saved logits (`score_topk.py`). That scorer reads the 16-bit quantized logits in the file, so only its ratios are used. HyperFlare FP4-Local cannot be scored this way: llama.cpp cannot load that checkpoint, and an export of its core with prompt log-probabilities failed in the recipe code. Its KL divergence against BF16 comes from AA Stage 0 below.

## AA Deployment Accuracy Battery

Artificial Analysis Deployment Accuracy Battery v3.2 (`agentperf-local accuracy`, draft PR [ArtificialAnalysis/aa-agentperf-local#63](https://github.com/ArtificialAnalysis/aa-agentperf-local/pull/63)), standard profile, scored against the bundled native BF16 reference for `qwen4-35b-a3b`. The judge is `gpt-6-luna` at medium reasoning effort instead of AA's canonical `gpt-5.6-luna`. Judge-graded results are therefore comparable between the configurations here, but not strictly with AA's published numbers. HLE is pending dataset access. Terminal-Bench images run under amd64 emulation (`--terminalbench-force-build`).

Stage 0 (KL divergence on 96 positions of real coding trajectories):

| Configuration | KL all, raw / net of BF16 repeat floor | KL p95, net | Same top token | Status |
|---|---|---|---|---|
| Clawma Q4_K_XL (MTP Q4_K, 3 drafts) | 0.0315 / 0.0234 | 0.101 | 90.6% (100% on 28 high-confidence positions) | GREEN |
| HyperFlare FP4-Local | pending | | | |
| llama.cpp BF16 | pending | | | |

Stage 1 (standard profile, HLE pending), against the native BF16 reference:

| Part | Clawma Q4_K_XL | BF16 reference | Status |
|---|---|---|---|
| IFBench (60 x 2) | 41.7% (50/120) | 48.3% | GREEN (z = -1.62; yellow at -1.80) |
| BFCL single turn (25) | 96% (24/25) | 98.5% | GREEN |
| AA-Omniscience Public (150) | accuracy 12.7%, hallucination 13.7%, attempt rate 27% | hallucination 13.1% | GREEN |
| Terminal-Bench 2.1 (8) | 7/8, coding token ratio 1.00 | | GREEN |
| Verbosity (output tokens vs BF16) | 0.86x | gates at 0.50x and 1.20x | GREEN |
| Validity (failed requests) | 0% | | GREEN |
| Overall | | | **GREEN** |

HyperFlare FP4-Local and llama.cpp BF16 are queued.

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
