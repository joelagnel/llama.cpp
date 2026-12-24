# Release notes

## Table of Contents

- [clawma-0.4 (2026-12-23)](#clawma-04-2026-12-23)
  - [Server results on GB10](#server-results-on-gb10)
  - [Changes since clawma-0.3](#changes-since-clawma-03)
  - [Validation and scope](#validation-and-scope)
- [clawma-0.3 (2026-12-23)](#clawma-03-2026-12-23)
  - [Highlights](#highlights)
  - [Changes since clawma-0.2](#changes-since-clawma-02)
  - [Recommended configuration](#recommended-configuration)
  - [Performance](#performance)
  - [Accuracy](#accuracy)
  - [Hardware scope](#hardware-scope)
  - [Known issues and open items](#known-issues-and-open-items)
  - [Next](#next)
- [clawma-0.2 (2026-12-23)](#clawma-02-2026-12-23)
  - [Highlights](#highlights-1)
  - [Changes since clawma-0.1](#changes-since-clawma-01)
  - [Recommended configuration](#recommended-configuration-1)
  - [Performance](#performance-1)
  - [Accuracy](#accuracy-1)
  - [Hardware scope](#hardware-scope-1)
  - [Known issues and open items](#known-issues-and-open-items-1)
- [clawma-0.1 (2026-12-22)](#clawma-01-2026-12-22)

## clawma-0.4 (2026-12-23)

Qwen4-35B-A3B on DGX Spark. Use [Recipe B](RECIPES.md#recipe-b-nvfp4-hq-with-mxfp8-recommended) with the same model, draft and flags as 0.3. The base remains llama.cpp `06a0bf671`. The release tag is `clawma-0.4` on branch `clawma-0.1`.

### Server results on GB10

Single-user decode reached **113.0 tok/s** (+1.8% vs. 0.3). Cold prefill reached **4,774 tok/s** (+10.6%). That puts 0.4 at 76% of HyperFlare on single-user decode, 66% on cold prefill and 85% on AgentPerf end to end.

| Test | 0.3 | 0.4 | Change vs. 0.3 | HyperFlare 0.7.9 | 0.4 / HyperFlare |
|---|---:|---:|---:|---:|---:|
| SpeedBench C=1, per user | 110.9 | 113.0 | +1.8% | 148.7 | 76% |
| SpeedBench C=1, median TTFT (ms) | 255 | 245 | -3.9% | 77 | — |
| SpeedBench C=4, aggregate | — | 197.7 | — | 293.9 | 67% |
| SpeedBench C=16, aggregate | — | 306.5 | — | 528.8 | 58% |
| AgentPerf single, end to end | 84.5 | 86.7 | +2.6% | 102.0 | 85% |
| AgentPerf single, output | 111.4 | 113.3 | +1.7% | 118.4 | 96% |
| AgentPerf single, median TTFT (ms) | 415 | 401 | -3.2% | 176 | — |
| AgentPerf four replays, aggregate | — | 127.4 | — | 159.5 | 80% |
| Cold 8k prefill | 4,319 | 4,774 | +10.6% | 7,197 | 66% |

Rates are tokens/s unless marked. The 0.3 rerun covered single-slot tests only. These are single runs in one session, with 1–4% typical variation. The C=1 decode and single replay gains fall within that range. See [measurement settings](RECIPES.md#comparison-clawma-04-and-hyperflare-079) for the clients, workloads and server configurations.

![Annotated history of cold prefill, AgentPerf, SpeedBench and time to first token by change](charts/history-0.4.png)

Each column groups changes measured in one build. The history starts with the [day-zero upstream build](BASELINE.md#single-request). Blue columns mark previous releases, green marks 0.4 and orange marks HyperFlare. The starred 0.3 concurrency numbers come from the prior comparison. Earlier points span different sessions, sampling settings and weight formats.

### Changes since clawma-0.3

**20. Queue yield** ([`dfe0106ab`](https://github.com/joelagnel/llama.cpp/commit/dfe0106aba87d350687d2d7405517dfcf3bf403f)). The server now wakes its queue worker only for pending work during a yield. Across four interleaved pairs with three probabilistic drafts, decode time fell from 28.61 to 27.44 ms per round (-4.1%). The short coding workload rose from 109.25 to 116.15 tok/s (+6.3%), helped by higher draft acceptance. Both `/metrics` and `/slots` remained responsive during streaming.

Nine CUDA optimizations raised `llama-bench` prefill from 5,497 to 6,088 tok/s at 4k (+10.75%) and from 5,335 to 5,881 at 8k (+10.22%). The full stack won all 12 comparisons in six interleaved pairs. Each row below compares one patch with its predecessor over four interleaved pairs. The combined gain was measured separately.

| Patch | Commit | 4k prefill | 8k prefill |
|---|---|---:|---:|
| 21. Skip zero BF16 key residuals | [`bde3762df`](https://github.com/joelagnel/llama.cpp/commit/bde3762df1847061baca4b187b917cfc84f681fa) | +0.65% | +1.08% |
| 22. Split GDN heads into three value slices | [`9d854642b`](https://github.com/joelagnel/llama.cpp/commit/9d854642b33ff3fcf2dd7f5e4181257d4fa4747b) | +1.95% | +2.19% |
| 23. Prefetch the next GDN chunk | [`9d0c32ad6`](https://github.com/joelagnel/llama.cpp/commit/9d0c32ad6d2e3bb089a8952201a80457a968dcac) | +0.54% | +0.36% |
| 24. Invert the GDN chunk matrix with half a warp per row | [`395afa011`](https://github.com/joelagnel/llama.cpp/commit/395afa01198d41e0b63935dcd768efe29f96a341) | +0.39% | +0.50% |
| 25. Fuse the GDN gated output norm | [`e9c10c77c`](https://github.com/joelagnel/llama.cpp/commit/e9c10c77cbbb06ad73657a7ae7d61fc2ff76f750) | +3.60% | +3.53% |
| 26. Fuse shared-expert sigmoid, multiply and add | [`01da0f368`](https://github.com/joelagnel/llama.cpp/commit/01da0f368f6d9448700912f3eb854adc3ccdab23) | +0.75% | +0.79% |
| 27. Read the BF16 attention gate in place | [`e8f1d70b9`](https://github.com/joelagnel/llama.cpp/commit/e8f1d70b9c1f96c43dff2c96221b7a30e74c4881) | +1.02% | +0.91% |
| 28. Fuse BF16 RMS normalization and scaling | [`7d64f8733`](https://github.com/joelagnel/llama.cpp/commit/7d64f873321beebc8e8afe4e7aedfcc1de61ea3c) | +0.78% | +0.56% |
| 29. Combine QSA padding and the RoPE copy | [`61b30e9e1`](https://github.com/joelagnel/llama.cpp/commit/61b30e9e115e708a0d17efa17b5057f91dfc37c2) | +0.61% | +0.74% |

The [patch list](PATCHES.md#summary) records accuracy and the conditions for each change. The [benchmark table](PATCHES.md#benchmark-changes-by-patch) compares workloads side by side. The yield test measured short decode. The CUDA tests measured prompt processing. SpeedBench, cold server prefill and AgentPerf were measured on the combined build, so the single-patch rows only show the workloads tested individually.

Moving the QSA query pad alone was neutral. It ships with the RoPE fusion that uses it. [PATCHES.md](PATCHES.md#changes-in-clawma-04) gives the individual baselines, means, relative standard deviations and control runs.

Use the paired chart to prioritize patches. Each point uses the baseline measured alongside that change. For example, the hyper-connection load overlap and dense weight cache together gained 3.48% on server prefill and only 0.15% on AgentPerf end to end (81.16 to 81.28 tok/s). Small differences in a single pair can come from sampling variation.

![Percentage change in throughput against the corresponding baseline for each optimization](charts/paired-0.4.png)

**Grouped NVFP4 stays enabled in Recipe B.** In a [separate 0.4 retest](RECIPES.md#grouped-nvfp4-retest-on-04), cold prefill rose 2.42% across three interleaved pairs, winning all three. AgentPerf end to end varied by +1.28%, -4.19% and +1.89% (ratio of means -0.37%). The slower replay needed 553 extra decode rounds as draft acceptance fell. Time per round changed by less than 0.3% in each pair.

The queue yield fix and the GDN gated output norm are good first candidates for upstream review. Both have repeatable individual measurements and tests, and neither requires a new serving flag. See [how to reproduce the charts](TOOLS.md#benchmark-charts).

### Validation and scope

- On an RTX PRO 6000, 0.3 and 0.4 both measured mean KLD 0.076114 against BF16, perplexity 6.202695 and 89.386% top-token agreement. We used 12 chunks of 2,048 tokens and `-b 2048 -ub 2048`. The AA accuracy result below applies to 0.3.
- CUDA backend tests passed for the GDN and fusion paths. All 521 server component assertions passed. The queue fix preserved greedy outputs and draft counts on three prompts.
- The queue change applies to the server across backends. The CUDA gains were measured on GB10. Leave `GGML_CUDA_GDN_SM_COUNT` unset so the kernel uses the device's SM count.

## clawma-0.3 (2026-12-23)

Base: llama.cpp master `06a0bf671` (2026-12-22), unchanged from clawma-0.1. clawma-0.2 plus [PATCHES.md](PATCHES.md) sections 12 to 17 and 19, and a fix for `--cpu-moe` (section 18 was dropped after an A/B). Branch `clawma-0.1` on github.com/joelagnel/llama.cpp, tag `clawma-0.3`. DGX Spark (GB10), Qwen4-35B-A3B.

### Highlights

- Cold 8k prefill through the server: 3,547 tok/s (clawma-0.2) -> **4,359 tok/s** (+23%, across sessions; each step below was measured back to back). In one session with HyperFlare 0.7.9: 4,240 against 7,244 tok/s (59%).
- HyperFlare 0.7.9 is still ahead on every measure, by 4% (AgentPerf output rate) to 41% (prefill); see [Performance](#performance). Against upstream llama.cpp, clawma-0.3 prefills 2.1x faster and decodes 19% faster at C=1.
- Seven CUDA changes for prefill: overlapped loads in the fused hc_up matmul, a cache of the converted dense weights, a single-pass hyper-connection step, MXFP8 dense matmuls, a grouped MXFP8 GEMM for the Q8_0 and Q6_K experts with the MoE weighted reduction fused into it (one commit), and the conv-state fusion working with BF16 activations. Plus a fix for stale expert weights in the grouped GEMMs with `--cpu-moe`.
- Recipe B as served now runs NVFP4-HQ with every new switch on: `GGML_CUDA_DENSE_WEIGHT_CACHE=1 GGML_CUDA_DENSE_MXFP8=1 GGML_CUDA_MXFP8_GROUPED=1` next to `GGML_CUDA_NVFP4_GROUPED=1`.
- Decode unchanged. Mean KLD against BF16 0.0636 -> 0.0781. Q4_K_XL stays the most accurate option (0.036).

### Changes since clawma-0.2

| Commit | Change | Effect on the Spark | Details |
|---|---|---|---|
| `ggml-cuda : overlap the loads of the fused hc_up matmul with its mma` | Register prefetch, `ldmatrix` and `cp.async` in the fused hc_up matmul of section 8 | kernel 778 -> 671 us at 4,096 tokens (-14%), same arithmetic; against its revert, `llama-bench` 4k and 8k +0.8% (4 interleaved rounds, ahead in all 8 pairs) | [PATCHES.md 12](PATCHES.md#12-overlapped-loads-in-the-fused-hc_up-matmul) |
| `ggml-cuda : optional cache of the converted weights of the cuBLAS matmul path` | `GGML_CUDA_DENSE_WEIGHT_CACHE=1` keeps the BF16 copies the cuBLAS path converts (about 6 GB), keyed by the converted type | with 12: server 8k prefill +3.5% (3,524 -> 3,647), identical perplexity | [PATCHES.md 13](PATCHES.md#13-cache-of-the-converted-weights-of-the-cublas-path) |
| `ggml-cuda : single-pass hyper-connection step for qwen4exp prefill` | The combine, the norm statistics and the down/inject matmul in one pass; the normed streams are never written (always on) | server 8k prefill +3.2% (3,655 -> 3,771); mean KLD 0.0636 -> 0.0644, within its error | [PATCHES.md 14](PATCHES.md#14-single-pass-hyper-connection-step) |
| `ggml-cuda : optional MXFP8 cuBLASLt path for dense matmuls of weights` | `GGML_CUDA_DENSE_MXFP8=1`: block-scaled MXFP8 cuBLASLt GEMMs for the dense matmuls (Blackwell) | server 8k prefill +4.4% (3,759 -> 3,926); mean KLD 0.0644 -> 0.0755 | [PATCHES.md 15](PATCHES.md#15-mxfp8-dense-matmuls-opt-in) |
| `ggml-cuda : grouped MXFP8 GEMM for the other expert weight types (opt-in)` | `GGML_CUDA_MXFP8_GROUPED=1`: the Q8_0 and Q6_K experts on the CUTLASS grouped GEMM as MXFP8, with the MoE weighted reduction reading the GEMM rows directly (the MUL_MAT_ID result is never written); the MXFP8 block quantizer moves to `mxfp8.cuh` | server 8k prefill +6.1% (3,913 -> 4,152); mean KLD 0.0755 -> 0.0781 | [PATCHES.md 16](PATCHES.md#16-grouped-mxfp8-gemm-for-the-other-expert-weights-opt-in), [17](PATCHES.md#17-moe-weighted-reduction-fused-into-the-grouped-gemm) |
| `ggml-cuda : load the expert rows of the fused MoE reduction together` | The reduction of 17 loads the rows of up to 8 slots before summing them, in the same order | 0.96 -> 0.68 ms per call; `llama-bench` within noise; results unchanged | [PATCHES.md 18](PATCHES.md#18-loads-of-the-fused-moe-reduction-in-flight-together) |
| `tests : expert weights in a compute buffer for the grouped GEMMs`, `ggml-cuda : fix stale expert weights in the grouped GEMMs with --cpu-moe` | Fix: the grouped NVFP4 and MXFP8 GEMMs cached converted weights by address, so expert weights the scheduler copies into a compute buffer (`--cpu-moe`) were served stale and perplexity was nan. They now take the grouped path only for weights buffers | none with all weights on the GPU; `--cpu-moe` perplexity 5.87 instead of nan (RTX PRO 6000) | [PATCHES.md 11](PATCHES.md#11-cutlass-grouped-gemm-for-the-nvfp4-experts) |
| `tests : cover the BF16 conv state + ssm_conv + silu graph`, `ggml-cuda : fuse the conv state with BF16 activations` | The conv-state fusion (cast, concat, store, `ssm_conv`, SILU) now fires with `--act-type bf16`, in both the plain and the replay graph (always on) | server 8k prefill +6.9% (4,078 -> 4,359); bit-exact | [PATCHES.md 19](PATCHES.md#19-conv-state-fused-with-bf16-activations) |

Configuration changes, each with its measurement in the [configuration ledger](RECIPES.md#configuration-ledger):

- `GGML_CUDA_DENSE_WEIGHT_CACHE=1`, `GGML_CUDA_DENSE_MXFP8=1` and `GGML_CUDA_MXFP8_GROUPED=1` added to the environment of Recipe B.
- `LLAMA_RS_REPLAY=1` removed from every command. Correction to the clawma-0.1 and clawma-0.2 notes: nothing reads it (it appears only in a code comment), so it never had an effect. The recurrent-state replay that rollback needs is on whenever MTP drafting is on. As a result `llama-bench` (no MTP) and the server build different conv-state graphs, and a prefill change in the conv state can measure differently in the two: section 19 gains +6.9% in the server and +3.0% to +3.7% in `llama-bench`.

Rejected after measurement, recorded in [PATCHES.md](PATCHES.md#inventory): the fused hc_up matmul reading the cached BF16 weights, padded cuBLAS output rows for the hc down/inject matmul, NVFP4 expert down weights on the grouped GEMM, the first version of section 14 (-0.5% to -1.3%), the grouped MXFP8 down projection with a scatter epilogue (+0.1% to +0.7%, superseded by 17), MXFP8 dense matmuls without src1 reuse (superseded), and section 18, the reduction of 17 with its loads in flight together (0.96 -> 0.68 ms per call, but 0.0% and -0.1% end to end in 4 interleaved rounds). The quantizer move, the grouped MXFP8 GEMM and the fused reduction are squashed into one commit.

### Recommended configuration

Build with CUTLASS (a CUTLASS 3.x or 4.x source tree; it is needed for sections 11, 16 and 17):

```
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121a-real \
  -DGGML_CUDA_NVFP4_GROUPED=ON -DGGML_CUDA_CUTLASS_DIR=/path/to/cutlass
cmake --build build -j --target llama-server llama-bench llama-perplexity
```

Without CUTLASS the build works, the grouped switches are ignored and the experts run on MMQ. `GGML_CUDA_DENSE_MXFP8` needs Blackwell and cuBLASLt 12.8 or newer.

Run Recipe B on NVFP4-HQ (`hf download michaelw9999/Qwen4-35B-A3B-NVFP4-GGUF Qwen4-35B-A3B-NVFP4-HQ.gguf`) with `LLAMA_RAGGED=1 GGML_CUDA_NVFP4_GROUPED=1 GGML_CUDA_DENSE_WEIGHT_CACHE=1 GGML_CUDA_DENSE_MXFP8=1 GGML_CUDA_MXFP8_GROUPED=1`; the full command is in [RECIPES.md](RECIPES.md#recipe-b-nvfp4-hq-with-mxfp8-recommended) and, for an always-on provider, [qwen4/SERVING.md](qwen4/SERVING.md#server-settings). For the best accuracy, use UD-Q4_K_XL with only `LLAMA_RAGGED=1` (7% lower prefill than NVFP4-HQ at clawma-0.2; not re-measured with sections 15 to 19).

### Performance

DGX Spark, single runs (noise 1 to 4%). Cold prefill is an 8,192-token prompt at concurrency 1, prompt length divided by TTFT p50. Each step was measured back to back against the one before it.

| Build | Change | Cold 8k prefill, tok/s | Share of HyperFlare 0.7.9 (7,197) |
|---|---|---|---|
| clawma-0.2 | NVFP4-HQ, section 11 | 3,547 | 49% |
| hc3 | + sections 12 and 13 | 3,647 | 51% |
| hc5 | + section 14 | 3,771 | 52% |
| mx | + `GGML_CUDA_DENSE_MXFP8=1` (section 15) | 3,926 (rerun 3,913) | 55% |
| gmx | + `GGML_CUDA_MXFP8_GROUPED=1` (sections 16 and 17) | 4,152 | 58% |
| gmx + 18 | + section 18 (dropped from the release, see below), back to back with the next row | 4,078 | 57% |
| **clawma-0.3** | + section 19 (measured with 18) | **4,359** | **61%** |

- `llama-bench` 8k prefill (NVFP4-HQ, BF16, `-ub 4096`), two interleaved rounds: 5,177 / 5,180 tok/s after section 17, 5,345 / 5,346 after section 19.
- Decode and agent traffic: sections 16 and 17 back to back, AgentPerf single end to end 83.3 -> 84.7 tok/s and SpeedBench C=1 108.2 -> 108.6 per user; section 19 back to back, AgentPerf 80.7 -> 84.9 (the baseline arm ran low; treat as noise) and SpeedBench C=1 107.2 -> 108.4. Sections 12 to 15 and 18 left decode unchanged ([PATCHES.md](PATCHES.md#summary)).
- Section 18 against its revert, 4 interleaved `llama-bench` rounds: 4k 5,499 vs 5,503 tok/s (-0.1%), 8k 5,352 vs 5,352 (0.0%). The faster reduction kernel does not show end to end, so the release leaves it out. Section 12 against its revert in the same way: +0.8% at 4k and 8k, kept.

Same session, same clients, against HyperFlare 0.7.9 and the earlier upstream run ([RECIPES.md](RECIPES.md#comparison-clawma-03-and-hyperflare-079) has the setup):

| Test | Upstream llama.cpp `6a72ead81`, UD-Q4_K_XL (earlier session) | clawma-0.3, Recipe B | HyperFlare 0.7.9, FP4-Local `gb10` core | clawma-0.3 as a share of HyperFlare |
|---|---|---|---|---|
| SpeedBench C=1, per user tok/s | 91.3 | 109.0 | 150.9 | 72% |
| SpeedBench C=1, TTFT p50 | not recorded | 256 ms | 87 ms | |
| SpeedBench C=4, aggregate tok/s | 91.4 | 190.0 | 280.2 | 68% |
| SpeedBench C=16, aggregate tok/s | 218.1 | 302.7 | 503.6 | 60% |
| AgentPerf single, output tok/s | 94.9 | 106.6 | 110.8 | 96% |
| AgentPerf single, end-to-end tok/s | 67.2 | 81.0 | 95.7 | 85% |
| AgentPerf single, TTFT p50 | 446 ms | 420 ms | 244 ms | |
| AgentPerf 4 parallel replays, aggregate tok/s | 94.8 | 119.2 | 155.7 | 77% |
| Cold 8k prefill, tok/s | 2,006 | 4,240 | 7,244 | 59% |

The HyperFlare decode and agent numbers in the clawma-0.2 table below are from flare 0.7.7 with a core exported from the community checkpoint and do not compare with these: on the `gb10` core HyperFlare accepts about 1.6x more drafted tokens per verify round.

### Accuracy

wikitext-2 test, 12 x 2,048 tokens, KL divergence against the BF16 reference ([qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2)):

| Configuration | Mean KLD | Same top token | PPL ratio |
|---|---|---|---|
| clawma-0.2, NVFP4-HQ (sections 12 and 13 do not change it) | 0.0636 | 90.20% | 1.0048 |
| + section 14 | 0.0644 | 90.32% | 1.0039 |
| + `GGML_CUDA_DENSE_MXFP8=1` | 0.0755 | 89.47% | 1.0014 |
| + `GGML_CUDA_MXFP8_GROUPED=1` (clawma-0.3, deployed; section 19 does not change it) | 0.0781 | 89.13% | 1.0076 |
| clawma-0.3 deployed configuration on an RTX PRO 6000 | 0.0761 | | |
| UD-Q4_K_XL, clawma-0.2 build | 0.036 | | |

AA Deployment Accuracy Battery v3.2, standard profile, for the deployed configuration: overall GREEN, run on an RTX PRO 6000 with the Spark's flags. Stage 0: KL all, net of the BF16 floor, 0.037, same top token 92.7%. Stage 1: IFBench 45.8% (BF16 48.3%), BFCL 96% (98.5%), Omniscience, Terminal-Bench (8/8), verbosity (0.82x) and validity (303/303) all GREEN; HLE not run. Details in [qwen4/RESULTS.md](qwen4/RESULTS.md#aa-deployment-accuracy-battery).

NVIDIA's NVFP4 conversion (Recipe A) is frozen at its clawma-0.1 settings and was not re-measured.

### Hardware scope

All performance numbers are from GB10.

- sm_120 (RTX PRO 6000 Blackwell, RTX 5090) builds with `-DCMAKE_CUDA_ARCHITECTURES=120a-real` and takes the same paths. It was checked on an RTX PRO 6000 for correctness and KLD only.
- Sections 12 and 14 use BF16 `mma.sync` (Ampere or newer) and only fire for hyper-connection (qwen4exp) models.
- Section 13 caches what the cuBLAS path of section 10 converts, so it only acts where section 10 does (sm_12x).
- Section 15 needs Blackwell (block-scaled FP8 MMA) and cuBLASLt 12.8 or newer.
- Sections 16 to 18 use the CUTLASS sm_120 grouped GEMM of section 11: sm_120/121 only, CUTLASS build.
- Section 19 is a CUDA kernel for GDN models with BF16 activations.

### Known issues and open items

- **TBD, section 10:** the 2,048-token threshold of the dense cuBLAS path is still a heuristic tuned on GB10, to be replaced by a cost-based rule before any upstream submission.
- `test-backend-ops -o MUL_MAT` aborts with "misaligned address" after 2,805 cases. It predates sections 7 to 19 and is not investigated yet.
- The first request after a start is slower, because the converted weights are built on first use: a cold 8k probe measured 2,748 tok/s first, then about 4,510.
- Memory on GB10: the 35.4 GiB model, plus about 6 GB of repacked NVFP4 experts, about 6 GB of BF16 dense weights, about 3 GB of MXFP8 dense weights, about 10.7 GB of MXFP8 down experts, plus the KV cache.
- The performance of sections 15 to 19 was measured on GB10 only.
- `LLAMA_RS_REPLAY=1`, set in the clawma-0.1 and clawma-0.2 commands, has no effect ([Changes since clawma-0.2](#changes-since-clawma-02)).

### Next

Not in the tag: splitting the GDN value slices, tuning of the hyper-connection kernels, and more tile variants for the grouped GEMM. The larger remaining gap is decode: a HyperFlare verify round takes about 25 ms against about 32 ms for Clawma, and it drafts up to 7 tokens against 3, so a cheaper verify step (one CUDA graph per forward, a W4A16 expert path for decode) comes before deeper drafts.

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
| `90a6e9c40` | Rebuild a graph arena when the backend samplers hold another graph's inputs | `--backend-sampling` no longer crashes with two or more concurrent requests | [PATCHES.md 6](PATCHES.md#6-fixes-for-backend-sampling-with-graph-arenas) |
| `961acaf12` | Set `kv_unified` before the ragged ubatch check reads it | ragged batching is applied as configured | [PATCHES.md 6](PATCHES.md#6-fixes-for-backend-sampling-with-graph-arenas) |
| `f1e3d6b69` | Fuse the hc_post combine with the next hc_mix norm | 8k prefill +1.5% to +3.3%, bit-identical | [PATCHES.md 7](PATCHES.md#7-fused-hc_post-and-the-next-hc_mix-norm) |
| `c9d48535c` | Fuse the hc_up matmul into the gated HC_PRE (64+ tokens) | +1.2% to +1.6% on top of 7 | [PATCHES.md 8](PATCHES.md#8-fused-hc_up-matmul-and-gated-hc_pre) |
| `5800fa40d` | Coalesced concat along dim 0 of a transposed source | +1.2% to +2.2%; 7 to 9 together +6.0% (8k) | [PATCHES.md 9](PATCHES.md#9-coalesced-concat-of-a-transposed-source) |
| `69bfdbe96` | **TBD:** cuBLAS for dense quantized matmuls of 2,048+ tokens on sm_12x | +4.8% to +5.8%; server +4.5% | [PATCHES.md 10](PATCHES.md#10-tbd-cublas-for-large-dense-quantized-matmuls) |
| `44dd01b61`, `4f60e250e`, `07bd1d3b2`, `2a2f8bcaf` | CUTLASS grouped GEMM for the NVFP4 expert gate/up matmuls (opt-in) | NVFP4-HQ: server +1.8%, `llama-bench` +2.7% | [PATCHES.md 11](PATCHES.md#11-cutlass-grouped-gemm-for-the-nvfp4-experts) |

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

clawma-0.2 C=4, C=16 and the 4-replay run were measured with section 10 only (build `clawma-0.1-hc2`); section 11 changes prefill only. HyperFlare columns other than prefill are flare 0.7.8. Full tables: [RECIPES.md](RECIPES.md#earlier-comparison-upstream-llamacpp-clawma-01-and-hyperflare-077) and [qwen4/RESULTS.md](qwen4/RESULTS.md).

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
