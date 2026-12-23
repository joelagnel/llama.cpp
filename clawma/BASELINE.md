# Clawma.cpp baseline: what is measured, and where the time goes

The baseline measured before and at clawma-0.1, kept as history. For the current release (clawma-0.3) see [RELEASE.md](RELEASE.md).

## Table of Contents

- [Setup](#setup)
- [How to read the numbers](#how-to-read-the-numbers)
- [Reference results on the older base (6a72ead81)](#reference-results-on-the-older-base-6a72ead81)
  - [Single request](#single-request)
  - [Under concurrency](#under-concurrency)
  - [Cold prefill](#cold-prefill)
- [HyperFlare reference](#hyperflare-reference)
- [Where prefill time goes (exact per-op attribution)](#where-prefill-time-goes-exact-per-op-attribution)
- [Where decode time goes under concurrency](#where-decode-time-goes-under-concurrency)
- [Accuracy: the noise floor](#accuracy-the-noise-floor)
- [Profiles that exist and how to reproduce them](#profiles-that-exist-and-how-to-reproduce-them)
- [Candidates applied on latest master](#candidates-applied-on-latest-master)
- [Final suite numbers](#final-suite-numbers)

## Setup

- Hardware: DGX Spark, GB10 (sm_121), 121 GB unified memory, driver 580.159 (CUDA 13.0), CUDA toolkit 13.0.
- Model: Qwen4-35B-A3B `UD-Q4_K_XL` GGUF (33.7 GiB) with the MTP head `Q4_K` GGUF (1.6 GB) as draft, `--spec-type draft-mtp --spec-draft-n-max 3` (the NVIDIA DGX Spark llama.cpp playbook recipe).
- Sampling: server and model defaults, nothing forced.
- Tools: AIPerf 0.12.0 (SpeedBench coding split), agentperf-local 0.4.0 (AA AgentPerf, bundled `agentperf-default-v1` replay: 8 tasks, 168 turns, 30,883 output tokens). Details in [TOOLS.md](TOOLS.md).
- All numbers are single runs. Run-to-run noise was 1 to 4% on a quiet GPU (three repeats of one arm: 85.6 / 84.7 / 82.5 tok/s in an early study; the same binary re-run on the accuracy check gives KL divergence of about zero). Differences under about 5% should be treated as noise.

## How to read the numbers

- **Output tok/s** (AgentPerf): generated tokens divided by generation time only. **End-to-end tok/s**: the same tokens divided by the whole request time, including waiting for prompt processing before the first token. A prefill advantage shows up in end-to-end speed and TTFT, not in output tok/s.
- **Per user** (SpeedBench): the speed one request sees. **Aggregate**: total output tokens per second across all in-flight requests.
- **Concurrency N** keeps N requests in flight. AgentPerf has no concurrency setting, so "4 parallel replays" means four independent replay processes against one server.

## Reference results on the older base (6a72ead81)

These were measured on upstream commit `6a72ead81` (2026-12-20) before the latest-master tree was built. They are kept as history and as the comparison for changes measured on that base.

### Single request

SpeedBench coding at concurrency 1 (tok/s per user, TTFT p50 ms) and AgentPerf single replay (output tok/s, end-to-end tok/s, TTFT p50 ms, p95 turn ms). All 168 AgentPerf turns succeeded for every arm listed here.

| Arm | SpeedBench per user | SpeedBench TTFT | AgentPerf output | AgentPerf end-to-end | AgentPerf TTFT | AgentPerf p95 turn |
|---|---|---|---|---|---|---|
| upstream, MTP | 91.3 | 263 | 94.9 | 67.2 | 446 | 4,565 |
| upstream, DFlash2 | 84.9 | 256 | 49.1 | 40.6 | 456 | 6,192 |
| upstream, no speculation | 54.7 | 209 | 52.6 | 43.5 | 405 | 7,877 |
| PR fork (graph arenas, pinned pool), MTP | 93.0 | 247 | 93.9 | 66.8 | 450 | 5,078 |
| Tether branch (HC fusion), MTP | 81.4 | 247 | 82.0 | 61.5 | 389 | 4,794 |
| adaptive draft length port, MTP | 90.1 | 244 | 91.7 | 65.6 | 444 | 4,618 |
| fused hc_post + norm port, MTP | 89.0 | 259 | 92.4 | 66.0 | 440 | 4,570 |
| vLLM, NVFP4 checkpoint, MTP | 60.3 | 148 | 61.9 | 53.0 | 391 | 6,278 |
| day 0 (`74e7f4465`, 2026-12-03), MTP | 90.0 | 261 | 92.6 | 64.9 | 467 | 5,057 |
| day 0, DFlash2 | 83.7 | 248 | 47.4 | 39.3 | 456 | 7,383 |
| day 0, no speculation | 54.4 | 227 | 51.6 | 42.5 | 426 | 7,861 |
| buun-llama-cpp, DFlash (single slot) | 110.3 | 225 | 70.7 | 20.7 | 5,054 | 19,349 |
| buun-llama-cpp, adaptive MTP (single slot) | 109.1 | 221 | 101.8 | 20.5 | 5,740 | 21,684 |
| ik_llama.cpp, MTP (single slot, `--jinja`) | 66.6 | 347 | 61.9 | 42.9 | 1,250 | 6,666 |
| Strata | 63.6 | 310 | not runnable (ignores `ignore_eos`) | | | |

### Under concurrency

SpeedBench coding at concurrency 4 and 16 (aggregate tok/s, per user tok/s, TTFT p50 ms) and AgentPerf with 4 parallel replays (aggregate tok/s, wall seconds). Servers used `-np 16 -c 262144` (SpeedBench) and `-np 4 -c 262144` (AgentPerf).

| Arm | C=4 aggregate | C=4 per user | C=4 TTFT | C=16 aggregate | C=16 per user | C=16 TTFT | AgentPerf 4 replays | wall |
|---|---|---|---|---|---|---|---|---|
| upstream, MTP | 91.4 | 24.8 | 611 | 218.1 | 19.1 | 851 | 94.8 | 1,304 s |
| + ragged batching (needs `-kvu`) | 168.5 | 46.0 | 563 | 270.8 | 20.2 | 775 | 96.3 | 1,282 s |
| + host top-k sampling fast path | 93.6 | 25.5 | 616 | 228.9 | 20.0 | 858 | 96.0 | 1,287 s |
| + adaptive draft length (MTP) | 93.3 | 25.5 | 588 | 170.4 | 12.9 | 1,227 | 94.7 | 1,304 s |
| + fused hc_post + norm | 87.8 | 24.6 | 604 | 216.6 | 19.0 | 893 | 95.5 | 1,294 s |
| NVFP4 GGUF (NVIDIA checkpoint), MTP | not finished (hit its time cap) | | | 202.9 | 18.6 | 903 | 90.5 | 1,365 s |

The NVFP4 row ran before the GPU lock was in use for every job, so its numbers may be slightly low.

### Cold prefill

Cold 8,214-token prompts, concurrency 1 (TTFT p50 divided into the prompt length), through the server:

| Arm | TTFT p50 | Prefill tok/s |
|---|---|---|
| llama.cpp, Q4_K_XL | 4,094 ms | 2,006 |
| llama.cpp, NVFP4 GGUF | 3,694 ms | 2,223 |
| HyperFlare, MTP | 1,203 ms | 6,829 |

`llama-bench` pp8192 on the same Q4_K_XL file gives 2,520 tok/s at `-ub 2048` (profiled) and 2,653 un-profiled; the conv-state and concat fusions measured +7.9% (2,519 to 2,717) in an interleaved A/B.

## HyperFlare reference

HyperFlare is the comparison target. Numbers are from our own core exported from the community NVFP4 checkpoint, single runs, default sampling.

| Test | HyperFlare MTP (concurrency 16 export) | HyperFlare Tether recipe (concurrency 2 export) |
|---|---|---|
| SpeedBench C=1, per user (TTFT p50) | 92.3 (104 ms) | 111.6 (82 ms) |
| SpeedBench C=4, aggregate (per user, TTFT) | 172.6 (45.8, 196 ms) | |
| SpeedBench C=16, aggregate (per user, TTFT) | 328.2 (24.7, 398 ms) | |
| SpeedBench C=2, aggregate (per user, TTFT) | | 148.4 (83.5, 137 ms) |
| AgentPerf single: output, end-to-end, TTFT p50, replay | 96.0, 84.5, 190 ms, 366 s | 94.5, 76.0, 246 ms, 407 s |
| AgentPerf parallel replays: aggregate, wall | 127.6 (4 replays), 968 s | 80.8 (2 replays), 765 s |
| Cold 8k prefill | 6,829 tok/s (TTFT 1,203 ms) | |

Settings (exact):

- Software: `flare` 0.7.7 (prebuilt arm64), `ignition` 0.1.0, `hyperflare-inference` commit `6d336de6` and `hyperflare-recipes` commit `d89a0efe` (both 2026-12-20), community checkpoint `local-inference-lab/Qwen4-35B-A3B-NVFP4`, our own development signing key.
- Export (concurrency 16, default MTP with up to 5 drafts): `ignition export <checkpoint> --config config.toml --gpus 0 --max-concurrency 16 --language-model-only --verbose` (about 46 minutes with 16 slots; about 16 minutes at concurrency 1).
- Export (Tether recipe, from the HyperFlare docs): `--max-concurrency 2 --prefill-chunk-size 256 --speculative-method tether --draft-checkpoint <tether dir> --mtp-draft-tokens 7 --tether-ple --draft-head-quantization nvfp4 --autotune-effort off`; Tether checkpoint `Avifenesh/Qwen4-35B-A3B-Tether` revision `c394ae25...`.
- Serve: `flare run <core> --config config.toml --publisher-keys <dev publisher json> --trust-store trust.toml --dangerously-approve-key <fingerprint> --dangerously-accept-publisher local-development --host 127.0.0.1 --port <p> --served-model-name m --memory-limit 70G --kv-cache-limit 262144 --embedding-table-storage ram` (`--kv-cache-limit 131072` for the Tether core).
- Weights differ from llama.cpp's: HyperFlare runs NVFP4 (about 21.9 GiB on the device) and the Clawma baseline runs Q4_K_XL (33.7 GiB). Part of any gap may be the weight format, not the engine. See [DEADENDS.md](DEADENDS.md) for what NVFP4 weights do inside llama.cpp.

## Where prefill time goes (exact per-op attribution)

Method: `GGML_CUDA_NVTX=1` wraps every graph node in an NVTX range, `nsys profile --trace=cuda,nvtx` on `llama-bench -p 8192 -n 0 -b 4096 -ub 2048` with `GGML_CUDA_DISABLE_GRAPHS=1`, the GPU exclusive, warm repetition only (`results/prof-attrib-NOTES.md`). Q4_K_XL, `-ub 2048`: 0.397 ms of GPU time per prompt token (2,520 tok/s profiled, 2,653 un-profiled), GPU 99% busy, 2.05 kernels per token. HyperFlare: 0.146 ms per token, 99% busy, 2.05 kernels per token. At this batch size kernel count is not the difference; work per kernel is.

| Class (ms of GPU time per prompt token) | llama.cpp | HyperFlare | Share of the 0.251 gap |
|---|---|---|---|
| Memory-bound passes: elementwise, norms, copy/concat, ssm conv, misc | 0.144 | 0.009 | 54% |
| Hyper-connection (pre, post, inject and their matmuls) | 0.064 | 0.012 | 21% |
| MoE experts (gate, up, down) | 0.096 | 0.054 | 17% |
| Dense matmuls (GDN/SSM projections, attention projections, shared expert, router, lm head) | 0.065 | 0.036 | 11% |
| GDN core | 0.017 | 0.014 | 1% |
| Attention | 0.011 | 0.021 | llama.cpp is better |
| Total | 0.397 | 0.146 | 0.251 |

Biggest single ops (Q4_K_XL, `-ub 2048`): expert gate matmul 0.0545 ms/token (13.7%), expert down 0.0416 (10.5%), conv-state concat 0.0276 (6.9%, since fused), `hc_inject` 0.0262 (6.6%), GDN in-projection 0.0255 (6.4%), `DSV4_HC_PRE` 0.0253 (6.4%), GDN core 0.0170 (4.3%), weighted expert multiply 0.0132 (3.3%).

Corrections from the follow-up kernel work (`results/kern-*-NOTES.md`):

- The "memory-bound passes" class is mostly the hyper-connection chain's glue (`hc_inject` 0.0242, `DSV4_HC_PRE` 0.0237, the norms after `hc_combine` and `l_last` 0.0203, the four hc matmuls 0.0387). The whole chain is about 0.116 ms per prompt token (about 27% of 0.43 ms in that capture). It is bandwidth-bound at about 225 to 230 GB/s: each pass over the 4-stream FP32 residual (8,192 x 2,048 tokens, 67 MB) costs 0.6 to 0.7 ms. Only fewer bytes help; a BF16 residual end to end could remove roughly 25 to 30% of the chain's bytes (estimated at about 0.011 ms/token, 2.7% of prefill), not implemented.
- Outside that chain, what remains of the memory-bound class is about 10% of GPU time and mostly already fused.
- The HyperFlare split is by kernel-name patterns and a token count derived from the measured prefill rate, so its per-class numbers are approximate; its total is solid.
- An earlier set of per-kernel shares (for example 28% for a concat and 38% for elementwise passes) was taken while other GPU jobs were running and should not be used.

## Where decode time goes under concurrency

From the Nsight captures at concurrency 16 (30 seconds of steady state, node-level CUDA-graph traces; see the caveat in [AGENTS.md](AGENTS.md)):

| Measure | llama.cpp MTP | HyperFlare MTP |
|---|---|---|
| Kernels launched | 787,609 | 595,124 |
| GPU busy | 81.3% | 99.6% |
| GPU idle | 18.7% | 0.4% |
| Graph launches per second | 80.8 | 10.8 |
| Sync-type calls per second | 4,367 | 0 |
| Estimated kernels per token | about 120 | about 59 |
| Estimated GPU-busy time per token | about 3.7 ms | about 2.95 ms |

The 1.54 times gap in aggregate throughput at concurrency 16 splits into about 1.22 times from GPU idle time and about 1.25 times from GPU time per token. At concurrency 4 the llama.cpp captures show 2.0 million kernel launches in 30 seconds, no graph launches, 1,888 sync calls per second and 11.7% idle, against 942,380 kernels, 19 graph launches per second and 0.3% idle for HyperFlare. Ragged batching (merging the many small per-slot batches into one) took concurrency 4 from 91.4 to 168.5 aggregate tok/s; a re-profile of the ragged build was not completed.

## Accuracy: the noise floor

Reference: stock master `06a0bf67` on the Q4_K_XL GGUF, wikitext-2 test, 20 chunks of 2,048 tokens, `-b 2048 -ub 2048`: perplexity 6.5410 +/- 0.11816.

| Run | mean KLD | max KLD | RMS dp | same top token |
|---|---|---|---|---|
| same binary re-run (self-check) | 0.000000 | 0.000061 | 0.001% | 99.995% |
| hc post+norm fusion off (control) | 0.000000 | 0.000061 | 0.001% | 99.995% |
| numerically equivalent change: only `-ub 1024` | 0.018511 | 2.523431 | 3.768% | 94.580% |
| hc post+norm fusion on (changes evaluation order) | 0.018840 | 6.005226 | 3.794% | 94.599% |

So mean KL divergence of about 0.0185 is this model's **noise floor** for any change in arithmetic order: MoE routing and 8-bit activations amplify float reordering. Only bit-identical evaluation gives about zero. Judge a change by its mean KLD as a multiple of 0.0185. For the NVFP4 expert paths the same idea needs its own reference (hybrid NVFP4-expert GGUF: perplexity 6.5825 +/- 0.11810 on its own run; the grouped-GEMM path measured mean KLD 0.073164, 3.96 times the floor).

## Profiles that exist and how to reproduce them

Under `$CLAWMA_OUT` (the study kept them under `results/`):

| Directory | Contents |
|---|---|
| `prof/{llama-mtp,llama-nospec,hf-mtp16}` | SpeedBench coding at concurrency 4, 30 s steady state |
| `prof2/llama-mtp`, `prof2/hf-mtp16` | cold 8k prefill and SpeedBench concurrency 16 |
| `prof3/hf-mtp16` | HyperFlare prefill, redone with 100 requests (the first capture missed the run) |
| `attr/` | NVTX per-op prefill captures: `q4k-ub2048`, `q4k-ub512`, `nvfp4-ub2048`, `nvfp4-ub512` |

Reproduce a capture and its summary:

```
profile/run_profile.sh llama-c16 c16 -- env LD_LIBRARY_PATH=$BIN:$CLAWMA_CUDA_LIB $BIN/llama-server -m $CLAWMA_MODEL -md $CLAWMA_MTP \
    --spec-type draft-mtp --spec-draft-n-max 3 -np 16 -c 262144 --alias m --host 127.0.0.1 --port $CLAWMA_PORT
CLAWMA_PROF_DIR=$CLAWMA_OUT/profile python3 profile/prof_sum.py llama-c16        # GPU busy, gaps, kernel mix, API/OS time
GGML_CUDA_NVTX=1 GGML_CUDA_DISABLE_GRAPHS=1 nsys profile --trace=cuda,nvtx --sample=none -o attr/q4k-ub2048 \
    llama-bench -m $CLAWMA_MODEL -p 8192 -n 0 -b 4096 -ub 2048 -r 2 -fa 1
python3 profile/attr_analyze.py q4k-ub2048                                       # per-op class table (see profile/attr_ops.py for top ops)
```

Nsight CPU sampling is not supported on the Spark used for this study, so there is no CPU profile; the CPU side comes from OS-runtime and CUDA-API tracing.

## Candidates applied on latest master

Master `06a0bf67` (2026-12-22). Branch contents and measurements in `results/prs-NOTES.md`.

| Change | Status | Measured so far |
|---|---|---|
| Ragged batching for GDN hybrid models (ggml-org PR 32337), extended to Qwen4 (`qwen4exp`) with CUDA flash-attention ragged kernels | built; op tests pass (GDN 108/108, ragged FA 90/90, full FA 5,049/5,049); attention still uses the plain-mask fallback in the graph | concurrency 4: 91.4 to 168.5 on the older base (table above); not re-measured on latest master alone; the full stack is in the table below |
| Trimmed draft vocabulary (PR 31031) | applied; needs `--spec-draft-vocab FILE` | single slot, 6 greedy prompts, indicative: 77.5 tok/s (plain master) vs 88.3 (65,536-token list, +20%) vs 83.3 (106,000-token list, +13%); outputs and draft acceptance identical |
| Graph arenas per topology (PR 31156) | applied, always on | no effect at `-np 1` (76.0 vs 77.5, noise); concurrency unmeasured |
| Conv-state and concat fusions | built | +7.9% prefill at `llama-bench` pp8192 `-ub 2048` (2,519 to 2,717) |

The op-test counts for the ragged build (GDN 108/108, ragged FA 90/90, full flash-attention suite 5,049/5,049 against 4,959/4,959 on stock master) come from the latest-tree build report, not from a stored log in `results/`; re-run `test-backend-ops` to confirm. The 46-minute concurrency-16 HyperFlare export time comes from the run log.

## Final suite numbers

Single runs on a DGX Spark (GB10). SpeedBench cells are per-user tok/s (aggregate for C=4 and C=16). Stock master was not re-run through the whole suite; only the values listed were measured on it (SpeedBench C=1 91.3 per user), the rest are marked n/m.

| State | SpeedBench C=1 | SpeedBench C=4 | SpeedBench C=16 | AgentPerf single (out / e2e tok/s) | AgentPerf 4 parallel | Cold 8k prefill (tok/s) |
|---|---|---|---|---|---|---|
| latest master `06a0bf67`, stock | 91.3 | n/m | n/m | 94.9 / n/m | n/m | n/m |
| Clawma stack (`main`, 3 drafts) | 107.8 | 179.0 | 275.0 | 111.6 / 75.4 | 100.5 | 2,098 (2,489 at -ub 4096) |
| `bf16` branch, `--act-type bf16`, 4 drafts | 105.6 | 172.0 | 255.7 | 111.4 / 76.2 | n/m | 2,299 (2,907 at -b/-ub 2048, 3,097 at 4096) |

Draft-count sweep (SpeedBench C=1 per user): n=3 107.8 (105.6 on a repeat), 4 107.8, 5 107.6, 6 107.3, 7 100.1.

Weight-format accuracy study (reference Q8_0; candidates Q4_K_XL, Q4_K_M, IQ4_XS, NVIDIA NVFP4 GGUF, and the two NVFP4-expert hybrids; includes the Q8_0 noise-floor row):

| Weights | Size GiB | PPL | mean KLD vs Q8_0 | 99.9% KLD | same top token % | RMS dp % |
|---|---|---|---|---|---|---|
| ref-Q8_0 (reference) | 55.9 | 6.1342 +/- 0.14230 | - | - | - | - |
| noise-floor-Q8_0-ub1024 | 55.9 | n/a +/- n/a | 0.019478 | n/a | 94.428 | 3.742 |
| NVFP4exp-Q4Kdense | 38.0 | n/a +/- n/a | 0.101001 | n/a | 87.390 | 8.885 |
| NVFP4exp-Q8dense | 38.8 | n/a +/- n/a | 0.082709 | n/a | 88.889 | 7.938 |
| NVFP4-nvidia | 41.3 | n/a +/- n/a | 0.086976 | n/a | 88.180 | 8.147 |
| UD-IQ4_XS | 29.8 | n/a +/- n/a | 0.055328 | n/a | 90.583 | 6.520 |
| UD-Q4_K_M | 32.8 | n/a +/- n/a | 0.040032 | n/a | 92.441 | 5.682 |
| UD-Q4_K_XL | 33.8 | n/a +/- n/a | 0.038394 | n/a | 92.392 | 5.641 |

PPL and the other columns are measured on 12 x 2048 tokens of wikitext-2; only the reference row carries PPL. Noise floor for any reordering of the same weights is about 0.019 mean KLD, so Q4_K_XL (0.038) and Q4_K_M (0.040) are close, and the NVFP4 files (0.083-0.101) are clearly worse.
