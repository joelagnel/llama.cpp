# Dead ends: ideas tried that did not pay off

Everything here was measured on the DGX Spark (GB10) with Qwen4-35B-A3B unless stated. Numbers are single runs; the source file in the study directory is given for each entry. Before spending time on one of these, read the reason and check whether the situation has changed (a new kernel, a different weight format, a newer upstream).

## Table of Contents

- [Other engines and forks](#other-engines-and-forks)
- [Speculative decoding variants](#speculative-decoding-variants)
- [Host-side and scheduling changes](#host-side-and-scheduling-changes)
- [Weight formats](#weight-formats)
- [Kernel work that did not move end-to-end speed](#kernel-work-that-did-not-move-end-to-end-speed)
- [Batch-size and tile tuning](#batch-size-and-tile-tuning)
- [Measurement artifacts that looked like findings](#measurement-artifacts-that-looked-like-findings)
- [Not dead, but unfinished](#not-dead-but-unfinished)

## Other engines and forks

| Idea | Result | Why |
|---|---|---|
| Port buun-llama-cpp's improvements (DFlash2 driver, adaptive draft length, fused `hc_post + rms_norm`) | buun decodes faster in isolation (SpeedBench single slot: 110.3 tok/s per user DFlash, 109.1 adaptive MTP, against 91.3 for upstream MTP) but loses end to end: AgentPerf end-to-end 20.7 and 20.5 tok/s against 67.2, TTFT p50 5,054 and 5,740 ms against 446 | Its hybrid-layer context checkpoint reuse fails ("checkpoint publication/accounting preparation failed"), so each turn re-processes the whole prompt (OpenClaw short turns 7.0 to 8.3 s against 1.3 to 1.6 s). Do not port its checkpoint handling. Its multi-slot servers were also killed by the out-of-memory handler at default settings, so only single-slot numbers exist. Source: `REPORT.md` |
| ik_llama.cpp | SpeedBench 66.6 tok/s per user, AgentPerf output 61.9 and end-to-end 42.9 against 91.3, 94.9 and 67.2; `llama-bench` pp512 1,490 against 2,324; MTP speedup 1.3 times against 1.7 times | Nothing GPU-side is worth porting: upstream already has the equivalent fusions (expert up/gate/GLU, weighted expert reduction, top-k router, norm fusions); its IQK quant types do not apply to this GGUF. Needs `--jinja` for tool requests; its speculative decoding is single-slot only. Source: `results/ik-port-survey.md` |
| Tether branch (`tetherto/qvac-fabric`, HC-fusion, 4,700 commits behind master at clone) | SpeedBench 81.4 tok/s per user, AgentPerf output 82.0 and end-to-end 61.5 | Older base, always-on fusions with no toggles. Its `--spec-draft-n-auto` option made things worse in the OpenClaw runs. Source: `results/tether-NOTES.md`, `REPORT.md` |
| Strata | SpeedBench 63.6 tok/s per user; cannot run AgentPerf (ignores `ignore_eos`, so the exact-output pre-flight fails) | Decodes about 17% slower than upstream in OpenClaw runs; fastest prefill of the llama.cpp-family set at about 2,400 tok/s there. Source: `REPORT.md` |
| vLLM with NVIDIA's NVFP4 checkpoint and MTP | single request: SpeedBench 60.3 per user, AgentPerf end-to-end 53.0; under load it is strong (OpenClaw sweep: 234 aggregate tok/s at 16 concurrent turns against 149 for upstream) | Not an equal-weights comparison (47 GB mixed-precision checkpoint). Its scheduling advantage under load is the reference for what ragged batching chases. Source: `REPORT.md` and the OpenClaw sweep logs |
| DFlash2 as the draft instead of MTP | SpeedBench 84.9 against 91.3; AgentPerf output 49.1 against 94.9 (end-to-end 40.6 against 67.2) | Acceptance is much lower (about 25 to 31% against about 67 to 74%) and the drafter proposes 7 tokens, so verification costs more; MTP is also the NVIDIA playbook recipe. A HyperFlare engineer said in a team discussion (not a stored file; unverified here) that DFlash2 drafters perform worse as input length grows. Source: `REPORT.md` and the suite runs |

## Speculative decoding variants

| Idea | Result | Why |
|---|---|---|
| Adaptive draft length, DFlash2 (ported Dinkelbach selector, `--spec-draft-adaptive`) | acceptance 31% to 56%, decode 85.1 against 86.9 tok/s, no change | Per-round cost, not draft length, is the bottleneck. Source: `results/fork-adaptive-NOTES.md`, `REPORT.md` |
| Adaptive draft length, MTP (same selector wired into `draft-mtp`) | single request: SpeedBench 90.1 against 91.3, AgentPerf output 91.7 against 94.9; concurrency 16: **170.4 against 218.1 aggregate tok/s (-22%)**, per user 12.9 against 19.1 | MTP acceptance is already high (per-position 0.83 to 0.98), so the mean draft length stays at 2.99 of 3 and there is nothing to trim. Under concurrency the round timings that drive the controller are noisy (shared batches), which probably misleads it (not verified). |
| 4 drafts instead of 3 | not measured here | An external write-up on a different GPU and setup found 4 drafts tie 3 at temperature 0 and lose at 0.7. We keep 3, the playbook value. |

## Host-side and scheduling changes

| Idea | Result | Why |
|---|---|---|
| Fast host path for top-k sampling in verification (pick top-k straight from the logits instead of building a 248,320-element candidate array per accepted row) | concurrency 4: 93.6 against 91.4 aggregate tok/s; concurrency 16: 228.9 against 218.1; AgentPerf 4 replays 96.0 against 94.8 (+2 to 5%) | The Nsight analysis suggested a recurring 16 ms CPU pause per verify step (69% of GPU idle at concurrency 16) caused by host sampling. The fix removed the cost it targeted but did not remove the pauses, so the hypothesis was mostly wrong (Nsight CPU sampling is unavailable, so it was never attributed). Output is identical for the default sampler chain. Source: `results/gap-sched-NOTES.md`, `results/prs-NOTES.md` |
| Graph arenas per topology (PR 31156) at one slot | 76.0 against 77.5 tok/s | No effect at `-np 1`; its target is alternating batch shapes. Concurrency effect not measured. |
| Packed-input upload, graph-compatibility-scan skip, scheduler-buffer reuse (PRs 30685, 32004, 32009) | n/a | Already merged upstream; nothing to apply. |

## Weight formats

| Idea | Result | Why |
|---|---|---|
| NVFP4 GGUF (NVIDIA checkpoint, converted) on llama.cpp's current kernels | SpeedBench single request 69.9 against 91.3 tok/s per user (-23%); AgentPerf output 74.1 against 94.9, end-to-end 56.6 against 67.2; concurrency 16 aggregate 202.9 against 218.1; four parallel replays 1,365 s against 1,304 s; cold 8k prefill 2,223 against 2,006 tok/s (+11%) | llama.cpp already uses the same FP4 tensor-core instruction as HyperFlare, so the format alone does not help. Likely cause of the decode loss (not verified): this GGUF keeps attention and dense layers in BF16 (5.2 GiB per the build notes), adding memory traffic every token. Source: `results/gap-kernels-NOTES.md`, suite runs |
| NVFP4 experts with quantized dense layers (hybrid GGUFs: Q8_0 dense 38.8 GiB, Q4_K dense 38.0 GiB) | built and loadable; perplexity of the Q4_K-dense hybrid 6.5825 +/- 0.11810 on its own run (stock Q4_K_XL: 6.5410 +/- 0.11816); end-to-end suite not run | These files lack the fused attention tensors of the Unsloth GGUF, which may cost decode speed. Both are still about 38 to 39 GiB because of a 19 GiB embedding lookup table. |
| Converting the community NVFP4 checkpoint (the one HyperFlare runs) | not possible | Its PLE n-gram tables are NVFP4 without `weight_scale_2`, which llama.cpp's converter rejects. NVIDIA's checkpoint converts after dropping the `mtp.*` entries from `quantized_layers` in its metadata. |

## Kernel work that did not move end-to-end speed

| Idea | Result | Why |
|---|---|---|
| CUTLASS grouped GEMM for NVFP4 expert matmuls (opt-in `GGML_CUDA_NVFP4_GROUPED=1`) | kernel level 82 TFLOPS against 23 for `mmq` at 8,192 tokens; end to end break-even at best: `llama-bench` pp8192, FP32 intermediate 1,438 against 2,293 tok/s (-37%, contended round), BF16 intermediate 2,633 / 2,586 against 2,560 / 2,605 (about +1%, noise). **Fails accuracy: mean KLD 0.073164 (3.96 times the 0.0185 noise floor), 88.9% same top token, max KLD 8.98** | The gate/up expert matmuls are only about 10 to 11% of prefill GPU time, so a free 3.5 times saves about 7%; the passes around the GEMM (activation quantize, gather/scatter, GLU, weighted reduction) cost about as much as it saves; the down projection (K=512) is slower grouped. The accuracy mismatch is only visible at model level (op tests pass 1,780 of 1,780) and was not root-caused. A real win needs the GLU and the weighted reduction folded into the epilogues. Source: `results/kern-C-NOTES.md`, `results/kern-M-NOTES.md` **Revived on 2026-12-23** as [PATCHES.md section 11](PATCHES.md#11-cutlass-grouped-gemm-for-the-nvfp4-experts): the KLD matches the default MMQ NVFP4 path, which also quantizes the activations to FP4 (0.0636 vs 0.0645 on NVFP4-HQ), and it gains 2.7% in `llama-bench` and 1.8% in server prefill. |
| Load/compute pipelining of the NVFP4 MMQ tile loads (cp.async variants) | kernel TFLOPS at n=512 / 8,192: baseline 7.8 to 8.1 / 23.6 to 23.7; v1 (double buffering) 6.4 / 21.5; v2 (x prefetch, fewer barriers) 6.7 / 22.1; v3 (B-fragment loads one step ahead) 8.0 / 23.7 | Nsight Compute: occupancy 16.7% (one block per SM, 234 registers), issue slots 5% busy, stalls mostly on shared-memory dependencies rather than global loads. Remaining lever: two blocks per SM (128 registers per thread) or 16 warps per block. Patches kept in `results/kA/`. Source: `results/kern-A-NOTES.md` |
| Forced MMQ tile width (`GGML_MMQ_FORCE_J` 32 / 64 / 128) | NVFP4: identical TFLOPS (21 at n=4096); Q4_K: J=32 is 8% slower, 64 and 128 equal | Tile width is not the limit. Compiling the NVFP4 tiles of 64 columns or fewer for two resident blocks per SM also changed nothing (reverted). Source: `results/impl-kernels-NOTES.md` |
| BF16 expert down projection (`LLAMA_QWEN4_MOE_BF16=1`) | pp8192 +3% (2,932), pp512 -15% (2,020) | The conversions cost more than they save unless the whole chain stays BF16. Off by default. Source: `results/kern-B-NOTES.md` |
| Fix so the fused `hc_post + rms_norm + mul` kernel actually fires (allow the output to lie exactly on the residual buffer; +19/-2 lines in `fusion.cu`) | pp8192 `-ub 2048`: 2,374 +/- 189 to 2,420 +/- 275 tok/s, paired difference +1.9% +/- 3.8% (not significant); the post+norm chain itself -9.4% (0.0468 to 0.0424 ms per prompt token, about 1.0% of prefill) | The fusion was written but rejected by a memory-overlap check in the real model. Correct (op tests 33/33 and 20/20; every fused call in a full prefill matched a CPU recomputation to about 3e-6) but worth about 1%: the chain is bandwidth-bound at about 230 GB/s, only fewer bytes help. Kept as `results/kH/hc-norm-alias.patch`, not committed. Source: `results/kern-H-NOTES.md` |
| Memory-bound pass fusion in the "elementwise" lane (weighted reduction, concat, GDN gating) beyond the conv-state fusion | n/a | What remains outside the hyper-connection chain is about 10% of GPU time and mostly already fused, so a 3 times cut of the class is not possible without the chain. The conv-state fusion landed (+7.9%). Source: `results/kern-E-NOTES.md` |
| Loads of the fused MoE reduction in flight together (PATCHES.md section 18) | kernel 0.96 -> 0.68 ms per call (ncu, GB10); `llama-bench` against its revert, 4 interleaved rounds: 4k 5,499 vs 5,503 tok/s, 8k 5,352 vs 5,352 | The saving is about 11 ms per 4,096-token ubatch, about 1% of prefill, and it does not show end to end. Dropped from clawma-0.3; kept on branch `rel03-with-kred`. Source: `results/ab-conv-nokred` |
| Fusing activation quantization into the producing kernel | not done | ggml-cuda has no interface for a pre-quantized `src1`; a larger change. Reusing Q8_1 activations across matmuls gained nothing in an external study once copies overlapped. |

## Batch-size and tile tuning

| Idea | Result | Why |
|---|---|---|
| Larger physical batch (`-ub`) for prefill | one clean sweep of `llama-bench` pp8192 (Q4_K_XL): `-ub 512 / 1024 / 2048 / 4096` = 2,367 / 2,430 / 2,523 / 2,368 tok/s; a separate quiet series gave 2,398 at 512 and 2,709 at 4,096 | The two series disagree on the large-batch end (+7% best case in one, +13% in the other, with noise of that size); batch size is not the lever and is not worth defaulting on its own. Source: `results/gap-kernels-NOTES.md`, `results/kern-A-NOTES.md` |
| CUDA graphs on or off for Q4_K_XL prefill | 2,653 against 2,655 tok/s at `-ub 2048` | Prefill with more than one token does not use graphs either way. Source: `results/prof-attrib-NOTES.md` |

## Measurement artifacts that looked like findings

- "The NVFP4 GGUF collapses from 1,889 to 1,036 tok/s at batch 4,096": did not reproduce; clean baseline 2,656 (batch 512) and 2,748 (batch 4,096). It came from concurrent GPU jobs.
- "+60% from the grouped GEMM": measured against a degraded baseline (an orphaned benchmark loop was running). Disregard.
- Per-kernel shares such as 28% for a concat and 38% for elementwise passes (an early Nsight capture): taken while other jobs ran. The exclusive per-op attribution replaced them.
- "buun decodes 32% faster (113 against 86 tok/s)": averaged server logs over sampled outputs of very different length; under identical greedy prompts the gap is 2 to 6%.
- "Decode slows with context depth": measured decline is about 3% (56.7 tok/s at 4k to 54.4 at 32k).
- "GPU-busy fractions from timeline profiles": invalid when CUDA-graph kernels were not traced.
- The NVFP4 profile under Nsight (1,319 tok/s) is not representative of the un-profiled warm run (2,807 tok/s): first-touch paging of the 44 GB file.

## Not dead, but unfinished

- **BF16 residual stream through the hyper-connection chain** (estimated 25 to 30% of the chain's bytes, about 0.011 ms per prompt token or 2.7% of prefill, about 5% with BF16 intermediates; roughly 1 to 2 days). Needs BF16 variants of the fused post-norm and pre-mix kernels, BF16 input to the matmul quantizer, casts at both graph ends and a perplexity check.
- **Folding the GLU, the weighted reduction and the shared-expert gate into the expert-FFN epilogues** (interleave gate and up weights at repack time; write the down result once and read it through the inverse permutation). The weighted reduction is done for the grouped down projection ([PATCHES.md 17](PATCHES.md#17-moe-weighted-reduction-fused-into-the-grouped-gemm)); the GLU and the shared-expert gate are not.
- **Ragged flash-attention in the graph.** The kernels exist and pass op tests, but the graph code never calls them, so ragged ubatches use the plain-mask fallback and Qwen4's sparse attention is not ragged-aware.
- **A re-profile of the ragged build at concurrency 16**, and the concurrency effect of graph arenas and of the trimmed draft vocabulary.
- **The trimmed draft vocabulary** (+13 to +20% single slot, indicative) is a win, not a dead end; it needs the full suite and a larger corpus for the token list.
