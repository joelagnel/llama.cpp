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
- [Already in upstream master at the base](#already-in-upstream-master-at-the-base)
- [Candidates (not applied)](#candidates-not-applied)
  - [C1. Fused gate/up MMQ writes the quantized src1 of the down projection](#c1-fused-gateup-mmq-writes-the-quantized-src1-of-the-down-projection)
- [Tried and not carried](#tried-and-not-carried)
- [How the numbers were measured](#how-the-numbers-were-measured)

## Base

ggml-org/llama.cpp master `06a0bf671` (2026-12-22). Every patch below is on top of it, in this order. Branch `clawma-0.1` on github.com/joelagnel/llama.cpp is the `bf16` line (all five groups plus the `clawma/` directory).

## Inventory

Every patch considered for the tree, whatever its status. Add a row whenever a patch is proposed, so nothing slips through.

| Patch | Upstream PR | Status | Details |
|---|---|---|---|
| Ragged ubatches for GDN hybrid models | [#32337](https://github.com/ggml-org/llama.cpp/pull/32337) | Applied | [1](#1-ragged-ubatches-for-gdn-hybrid-models) |
| Graph arenas per topology | [#31156](https://github.com/ggml-org/llama.cpp/pull/31156) | Applied | [2](#2-graph-arenas-per-topology) |
| Reduced draft LM head | [#31031](https://github.com/ggml-org/llama.cpp/pull/31031) | Applied | [3](#3-reduced-draft-lm-head-trimmed-draft-vocabulary) |
| NVTX ranges per graph node | none (Clawma) | Applied | [4](#4-nvtx-ranges-per-graph-node) |
| BF16 activations | [#33975](https://github.com/ggml-org/llama.cpp/pull/33975) | Applied | [5](#5-bf16-activations) |
| #32004, #32009, #33868, #30685, #31927, #32137, #33682, #33473, #34267, #33963, #33000, #33600, #33618, #34386 | see link | In upstream at the base | [list](#already-in-upstream-master-at-the-base) |
| Fused gate/up MMQ writes the quantized src1 of the down projection | [#34719](https://github.com/ggml-org/llama.cpp/pull/34719) | Candidate, not applied | [C1](#c1-fused-gateup-mmq-writes-the-quantized-src1-of-the-down-projection) |
| Prompt context checkpoints during prefill | [#34087](https://github.com/ggml-org/llama.cpp/pull/34087) | Candidate, not evaluated | +40% prefill claimed upstream; open |
| Pinned host pool for prompt-cache saves | [#34886](https://github.com/ggml-org/llama.cpp/pull/34886) | Candidate, not measured | [DEADENDS.md](DEADENDS.md) |
| Scheduler context sizing | [#31274](https://github.com/ggml-org/llama.cpp/pull/31274) | Candidate, not measured | [DEADENDS.md](DEADENDS.md) |
| CUTLASS grouped GEMM for NVFP4 experts | none (Clawma) | Dropped | [Tried and not carried](#tried-and-not-carried) |
| Hyper-connection norm alias / fused `hc_post` + norm | none (Clawma) | Dropped | [Tried and not carried](#tried-and-not-carried) |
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

## Tried and not carried

Full list with numbers in [DEADENDS.md](DEADENDS.md). The main ones:

- CUTLASS grouped GEMM for the NVFP4 expert matmuls: 3.5x faster at kernel level, break-even end to end (the passes around it cost as much as it saves), and it fails the accuracy gate (mean KLD 0.073, 3.96x the noise floor).
- Hyper-connection norm alias and making the fused `hc_post` + norm kernel fire: about 1 to 2%, within noise.
- Adaptive draft length for MTP: lower at C=16 (218.1 -> 170.4 aggregate).
- Host top-k sampling fast path: +2 to 5% under concurrency, but it did not remove the CPU pauses it targeted, so the analysis behind it was mostly wrong.

## How the numbers were measured

DGX Spark GB10 (sm_121a, 121 GB unified memory, CUDA 13.0), Qwen4-35B-A3B UD-Q4_K_XL target with the MTP head (Q4_K) as draft, `--spec-draft-n-max 3`, default sampling, one GPU job at a time, single runs (run-to-run noise 1 to 4%). Tools and settings are in [TOOLS.md](TOOLS.md); accuracy is wikitext-2 perplexity and KL divergence (`clawma/bench/run_accuracy.sh`).
