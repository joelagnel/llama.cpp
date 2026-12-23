# Patches in clawma-0.1

## Table of Contents

- [Base](#base)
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
- [Already in upstream master at the base](#already-in-upstream-master-at-the-base)
- [Candidates (not applied)](#candidates-not-applied)
  - [C1. Fused gate/up MMQ writes the quantized src1 of the down projection](#c1-fused-gateup-mmq-writes-the-quantized-src1-of-the-down-projection)
  - [C3. No host prompt cache and no context checkpoints](#c3-no-host-prompt-cache-and-no-context-checkpoints)
  - [C4. hc_mix without the normed-stream write](#c4-hc_mix-without-the-normed-stream-write)
  - [C5. MoE expert matmuls: one weight pass per expert](#c5-moe-expert-matmuls-one-weight-pass-per-expert)
  - [Measured on Recipe B](#measured-on-recipe-b)
- [Tried and not carried](#tried-and-not-carried)
- [How the numbers were measured](#how-the-numbers-were-measured)

## Base

ggml-org/llama.cpp master `06a0bf671` (2026-12-22). Every patch below is on top of it, in this order. Branch `clawma-0.1` on github.com/joelagnel/llama.cpp is the `bf16` line (all five groups, the fixes of section 6, the CUDA changes of sections 7 to 11, and the `clawma/` directory). Tag `clawma-0.1` marks the release before the fixes.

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
| Fused hc_post + RMS_NORM -> MUL: the combine writes the new residual and the next hc_mix norm in one pass | none (Clawma) | Applied | [7](#7-fused-hc_post-and-the-next-hc_mix-norm) |
| Fused hc_up matmul + gated HC_PRE: the stream gate is never written | none (Clawma) | Applied | [8](#8-fused-hc_up-matmul-and-gated-hc_pre) |
| Coalesced concat along dim 0 of a transposed source (GDN conv input) | none (Clawma) | Applied | [9](#9-coalesced-concat-of-a-transposed-source) |
| cuBLAS instead of MMQ for dense quantized matmuls of 2,048+ tokens on sm_12x | none (Clawma) | Applied, **TBD**: heuristic threshold, revisit before upstreaming | [10](#10-tbd-cublas-for-large-dense-quantized-matmuls) |
| cuBLAS for the MoE experts as well | none (Clawma) | Rejected: prefill -46% | [10](#10-tbd-cublas-for-large-dense-quantized-matmuls) |
| NVFP4 experts with Q4_K / Q8_0 dense layers (hybrid GGUFs), with sections 7 to 9 | weights | Rejected: prefill unchanged, KLD 0.083 to 0.101 | [10](#10-tbd-cublas-for-large-dense-quantized-matmuls) |
| NVFP4-HQ weights (FP4 activations) instead of UD-Q4_K_XL | weights | Deployed: server 8k prefill +5%, `llama-bench` prefill +7%, decode +3%; KLD 0.036 -> 0.064 accepted; AA accuracy battery running | [qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2) |
| `-b 8192 -ub 8192` | server flags | Rejected: 8k prefill -1.7% | [RECIPES.md](RECIPES.md#configuration-ledger) |
| MoE MMQ tiles sized to each expert's tokens (one weight pass per expert) | none (Clawma) | Candidate, design | [C5](#c5-moe-expert-matmuls-one-weight-pass-per-expert) |
| MoE MMQ tile width 64, 96 or 112 instead of 128 | none (experiment) | Rejected: no change or slower | [C5](#c5-moe-expert-matmuls-one-weight-pass-per-expert) |
| hc_mix without the normed-stream write: section 7 writes the per-token rstd, section 8 rebuilds `xn` from the residual | none (Clawma) | Candidate, not written | [C4](#c4-hc_mix-without-the-normed-stream-write) |
| `-cram 0 -ctxcp 0` (no host prompt cache, no context checkpoints) | server flags | Rejected: AgentPerf -64% | [C3](#c3-no-host-prompt-cache-and-no-context-checkpoints) |
| Pinned host pool for prompt-cache saves | [#34886](https://github.com/ggml-org/llama.cpp/pull/34886) | Candidate, not measured | [DEADENDS.md](DEADENDS.md) |
| Scheduler context sizing | [#31274](https://github.com/ggml-org/llama.cpp/pull/31274) | Candidate, not measured | [DEADENDS.md](DEADENDS.md) |
| CUTLASS grouped GEMM for NVFP4 experts | none (Clawma) | Applied, opt-in (`GGML_CUDA_NVFP4_GROUPED=1`, deployed); dropped on 2026-12-21 for an accuracy gap that turned out to be the FP4 activations | [11](#11-cutlass-grouped-gemm-for-the-nvfp4-experts) |
| Hyper-connection norm alias / fused `hc_post` + norm (earlier attempt, F32 at `-ub 2048`) | none (Clawma) | Dropped; superseded by [7](#7-fused-hc_post-and-the-next-hc_mix-norm) | [Tried and not carried](#tried-and-not-carried) |
| Adaptive MTP draft length | upstream option | Dropped | [Tried and not carried](#tried-and-not-carried) |
| Host top-k sampling fast path | none (Clawma) | Dropped | [Tried and not carried](#tried-and-not-carried) |

## Summary

| # | Patch | Upstream PR | Original author | Switch | Measured effect (DGX Spark GB10, Qwen4-35B-A3B) | Accuracy |
|---|---|---|---|---|---|---|
| 1 | Ragged ubatches for GDN hybrid models | [#32337](https://github.com/ggml-org/llama.cpp/pull/32337) | Aman Gupta (am17an) | `LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1` + `-kvu` | SpeedBench C=4 aggregate 91.4 -> 168.5 tok/s (+84%), C=16 218.1 -> 270.8 (+24%) | logits unchanged |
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

All five together (no BF16), against upstream master: SpeedBench C=1 per user 91.3 -> 107.8 tok/s, C=4 aggregate 91.4 -> 179.0, C=16 218.1 -> 275.0; AgentPerf single replay output 94.9 -> 111.6 tok/s, end-to-end 67.2 -> 75.4; four parallel replays 94.8 -> 100.5; cold 8k prefill 2,006 -> 2,098. Perplexity ratio against stock master 1.00069 +/- 0.00025, mean KLD about 0. Full tables in [RECIPES.md](RECIPES.md) and [BASELINE.md](BASELINE.md).

## 1. Ragged ubatches for GDN hybrid models

- PR: https://github.com/ggml-org/llama.cpp/pull/32337 (Aman Gupta).
- Commits: `603733bdd` (core, CPU and CUDA), `ecb8bed2e` (qwen4exp support), `1471d8ee9` (glm5-next call-site fix), `90bb4c514` (ragged q slice table of `flash_attn_ext` kept in `src[8]`), `f996a5024` (length-aware `kv_rows` CUDA flash-attention kernels), `8aab88fee` (op tests).
- What it does: with several sequences in flight, upstream splits a batch into per-sequence ubatches of equal length for gated-delta-net (GDN) hybrid models, so 16 slots cost 16 small graphs per step. Ragged batching packs sequences of different lengths into one ubatch and runs the recurrent layers per sequence inside it, so the matmuls see one large batch.
- Port notes: the PR predates `qwen4exp`; Clawma adds the qwen4exp hooks and fixes the glm5-next call site. The CUDA ragged flash-attention kernels pass `test-backend-ops` (90/90 ragged cases, full flash-attention suite 5,049/5,049) but the graph still uses the plain-mask path for ragged ubatches, so the measured gain comes from the GDN path.
- Enable: `LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1` in the environment and `-kvu` (unified KV cache). Keep all three together.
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

- Commits: `0094012df` (graph arena reuse with backend samplers), `9e56533fd` (ragged check order). Clawma, not upstream: both bugs come from combining patches 1 and 2 with upstream code.
- Bug 1: with `--backend-sampling` and more than one slot, the server crashed within a minute under agent load (an Xid 31 MMU fault, then SIGSEGV in `cudaGraphLaunch`). A backend sampler keeps the input tensors of the last graph that built its chain, such as the random uniforms of `dist`. With graph arenas (patch 2), a reused arena is not always that graph, so the uniforms were written at another graph's offsets in the shared compute buffer, over the reused graph's row indices. Upstream keeps one previous graph and is not affected: the same flags ran 160 AgentPerf requests without a crash.
- Fix 1: an arena is reused with backend samplers only if it is the graph that last built their chains; otherwise it is rebuilt. A reserve build or an invalidation clears the record.
- Bug 2: the `LLAMA_RAGGED` check read `cparams.kv_unified` before it was assigned. Fix 2 moves the check after the assignment.
- Verified with 4 parallel AgentPerf replays at `-np 4` with `--backend-sampling --spec-draft-sampling probabilistic`: before the fixes the server crashed after 12 requests; with them, 172 requests and no errors. Disabling graph reuse (`LLAMA_GRAPH_REUSE_DISABLE=1`) also avoided the crash, which confirmed the cause.
- Performance: no measurable cost. The extra rebuild happens only when the arena picked is not the one the samplers point to. It makes the sampling recipe in [qwen4/RESULTS.md](qwen4/RESULTS.md#sampling-and-probabilistic-drafts) usable.

## 7. Fused hc_post and the next hc_mix norm

- Commit: `553be222e` (Clawma).
- Why: the hyper-connection chain was about 22% of Recipe B prefill GPU time and its largest gap to HyperFlare ([qwen4/RESULTS.md](qwen4/RESULTS.md#where-prefill-time-goes-recipe-b)). Every pass over the 4-stream BF16 residual costs about 0.5 to 0.7 ms per 4,096-token ubatch at about 210 to 250 GB/s. The combine (`hc_post`) wrote the residual and the next norm read it straight back.
- What it does: the vec path of `rms_norm_f32` optionally computes `residual + block_out*2*sigmoid(inject)` itself, writes it as the new residual, and normalizes the rounded values; it still writes the q8_1 rows for the down/inject matmul. `graph_optimize` keeps the block output, the residual and the inject weights alive until the MUL, so the fused outputs cannot alias them. Rows that cannot take the vec path fall back to the unfused ops.
- Test: `test-backend-ops -o DSV4_HC_POST_NORM`, 18 cases (F32 and BF16, `n_embd` 96, 200 and 2048, 1 to 64 tokens). With the residual store removed, every case fails, so the fused path is the one tested.
- Performance (Recipe B weights, BF16, `-ub 4096`, `llama-bench`, interleaved rounds against the tip, median): two kernels of 0.72 + 0.53 ms became one of 1.07 ms per call. Three A/B sessions gave 8k prefill +2.1%, +1.5% and +2.7% and 4k prefill +3.0%, +1.5% and +3.3%; decode unchanged (-0.2% to +0.3%).
- Accuracy: bit-identical to the tip (wikitext 12 x 2048 against the BF16 reference: mean KLD 0.038395 for both).

## 8. Fused hc_up matmul and gated HC_PRE

- Commit: `1d1d0a6f3` (Clawma). The same fusion exists in an internal native Qwen4 engine, which computes the stream mix in the epilogue of its hc up-projection GEMM; this is an independent implementation in ggml.
- Why: `hc_mix` wrote the 4-stream gate `W_up @ lo` (as large as the residual) and the gated `HC_PRE` read it back together with the normed streams.
- What it does: one tensor-core kernel (BF16 `mma.sync`) computes the gate for all 4 streams of 16 embedding columns per warp from the Q8_0 weights and BF16 `lo`, applies the sigmoid in registers after rounding the gate to BF16 as the matmul would, and sums the gated streams in the order of `dsv4_hc_pre`. The normed streams and the output go through shared memory with 16-byte accesses. It runs for batches of 64 tokens or more; decode keeps the matrix-vector kernels (a first version without that limit cost 6% of decode).
- Test: `test-backend-ops -o DSV4_HC_UP_PRE`, 15 cases (`n_embd` 32, 64, 2048; 1, 7, 64, 65, 130 tokens). With the output doubled, the 9 fused cases fail and the 6 unfused ones pass.
- Performance: 0.83 ms per call against about 1.25 ms for the hc_up MMQ, `HC_PRE` and the q8_1 quantize it replaces (the bandwidth floor is about 0.36 ms, so there is room left). On top of section 7: 8k prefill +1.6%, 4k +1.2% in the same session; decode unchanged. The first version, which reduced the streams through shared memory and read `xn` in the fragment layout, gave only +0.3% to +0.9%.
- Accuracy: the fused path multiplies BF16 `lo` directly instead of its q8_1 copy: mean KLD against the BF16 reference 0.0384 -> 0.0368, same top token 92.34% -> 92.35%.

## 9. Coalesced concat of a transposed source

- Commit: `ae64849ad` (Clawma; generic, a candidate for upstream).
- Why: Gated DeltaNet layers build the conv input as `concat(state, transpose(x), 0)`. With BF16 activations it took the generic non-contiguous kernel, which reads `x` one element at a time with a stride of a whole row. It took 1.35 to 3.7 ms per call on identical work depending on the run (up to 9% of prefill); the existing fused conv-state kernel only handles F32.
- What it does: a 32x32 tile goes through shared memory, so the reads of `x` and the writes of the conv input are both coalesced.
- Test: `test-backend-ops -o CONCAT`, 6 new cases (F32 and BF16, 32 to 4,096 tokens, partial tiles); 260/260 pass. With a wrong tile index every transposed case fails.
- Performance: 0.69 ms per call (floor about 0.58 ms). Alone: 8k prefill +1.2%, 4k +2.2%, decode unchanged. With sections 7 and 8: 8k prefill 3,598 -> 3,812 tok/s (+6.0%), 4k 3,637 -> 3,880 (+6.7%), decode +0.6%.
- Accuracy: an exact copy; KLD of 7 + 8 + 9 together 0.0370 (same top token 92.46%).
- Server (sections 7 to 9 together, Recipe B, back to back against the build without them): cold 8k prefill 3,075 -> 3,193 tok/s (+3.8%); AgentPerf, SpeedBench C=1, C=4 and C=16 unchanged within noise ([RECIPES.md](RECIPES.md#decode-and-concurrency)).

## 10. TBD: cuBLAS for large dense quantized matmuls

- Status: **TBD**, kept in the tree and to be revisited before any upstream submission. The 2,048-token threshold and the sm_12x gate are a heuristic tuned on one GPU (GB10) and one model, not derived from a cost model. A rule fit for upstream would weigh, per device and shape, the weight dequantization, the activation quantization that MMQ needs, and the GEMM throughput of each path. It stays because it is measured faster on the deployed setup.
- Commit: `bbb22d7a5` (Clawma), titled with a `TBD:` prefix.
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

- Commits (Clawma): `3c6052f17` (quantize the NVFP4 activations into linear rows), `fd6ba3059` (the grouped GEMM, opt-in), `abe3f6297` (quantize broadcast activations once, skip negative expert ids, gates), `b0b5bde0a` (BF16 intermediate).
- Why: with NVFP4-HQ the expert gate/up matmuls (NVFP4) run on MMQ at about 23 TFLOPS. Its tiles are about half empty (about 128 tokens per expert at 4,096 tokens) and it unpacks each expert's weights once per tile; see [C5](#c5-moe-expert-matmuls-one-weight-pass-per-expert). A grouped GEMM processes all experts in one launch with one weight pass per expert.
- What it does: for `MUL_MAT_ID` with NVFP4 weights, it builds the expert groups on the GPU (histogram, scan, row assignment), gathers the FP4-quantized activation rows in expert order and runs a CUTLASS sm_120 block-scaled grouped GEMM (`nv_float4_t` x `nv_float4_t`, 128x128x128 tiles, BF16 output). An epilogue applies the scales and the GLU of the fused gate/up and scatters the rows to `dst`. The weights are repacked once into CUTLASS layout and cached by data pointer (about 6 GB for Qwen4-35B-A3B).
- Switches: build with `-DGGML_CUDA_NVFP4_GROUPED=ON -DGGML_CUDA_CUTLASS_DIR=<cutlass root>`, run with `GGML_CUDA_NVFP4_GROUPED=1`. Used from K >= 1,024 and 32 rows per expert on average (`GGML_CUDA_NVFP4_GROUPED_MIN_K`, `GGML_CUDA_NVFP4_GROUPED_MIN_ROWS_PER_EXPERT`), so decode and the expert down projection (K=512, slower grouped) stay on MMQ. `GGML_CUDA_NVFP4_GROUPED_NOCACHE=1` repacks on every call, for tests that reuse tensor addresses. During CUDA graph capture it is only used once the weights are repacked.
- Hardware: sm_120/121 only (RTX 50, RTX PRO 6000 Blackwell, GB10); it uses the CUTLASS `Sm120` kernel. Datacenter Blackwell (sm_100) would need a different CUTLASS kernel, and older GPUs have no FP4 tensor cores.
- Test: `test-backend-ops -o MUL_MAT_ID` NVFP4 cases 103/103 with the path enabled.
- Performance on NVFP4-HQ: `llama-bench` 8k prefill 4,254 -> 4,367 (+2.7%), 4k +3.0%, decode unchanged. Server, back to back against section 10 only: cold 8k prefill 3,484 -> 3,547 (+1.8%), AgentPerf single 80.7 -> 79.9 and SpeedBench C=1 108.5 -> 108.2 (noise). Profile per 4,096-token ubatch: grouped gate/up 66 ms plus 18 ms of epilogue; the expert down projection (Q8_0 MMQ, 124 ms) is now the largest expert cost.
- Accuracy: mean KLD against BF16 0.0636, against 0.0645 for the MMQ NVFP4 path; both quantize the activations to FP4. The 0.073 that got the first version dropped (2026-12-21) was judged against the noise floor, not against the MMQ NVFP4 path, which also quantizes the activations to FP4; side by side the two match, so it is the FP4-activation loss, not a kernel defect ([qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2)).
- Next: fold the GLU into the GEMM epilogue (about 2% of prefill) and a faster expert down projection.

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

### C4. hc_mix without the normed-stream write

- Why: after sections 7 and 8 the fused norm still writes the normed streams `xn` (67 MB per 4,096-token ubatch, as large as the residual), and their only reader is the kernel of section 8; the down/inject matmul takes the q8_1 rows the norm writes. The fused norm runs at about 280 GB/s, so dropping that write would save about 0.25 ms per call, about 20 ms per ubatch (about 1.8% of prefill).
- How: the norm writes the per-token, per-stream rstd instead of `xn`, and the kernel of section 8 reads the residual, rstd and the norm weight. The internal native Qwen4 engine does the same (its rstd pass writes the normed input only for the GEMM that needs it).
- Risk: it links two fusion sites, so the norm may skip `xn` only when the section 8 kernel will run for every reader; any fallback path would read a stale `xn`.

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
- **Not yet done:** none of these is written yet. Real routing is skewed (a few experts get many times the mean), which favors the persistent form.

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
- #34808 fuses only F32 activations, so it does nothing with `--act-type bf16`. A BF16 port would be worth about 2%.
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

DGX Spark GB10 (sm_121a, 121 GB unified memory, CUDA 13.0), Qwen4-35B-A3B UD-Q4_K_XL target with the MTP head (Q4_K) as draft, `--spec-draft-n-max 3`, default sampling, one GPU job at a time, single runs (run-to-run noise 1 to 4%). Tools and settings are in [TOOLS.md](TOOLS.md); accuracy is wikitext-2 perplexity and KL divergence (`clawma/bench/run_accuracy.sh`).
