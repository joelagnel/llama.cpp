# Optimization methodology

## Table of Contents

- [What CLAWMA.cpp is for](#what-clawmacpp-is-for)
- [How the tree tracks upstream](#how-the-tree-tracks-upstream)
- [Sources of optimizations](#sources-of-optimizations)
- [The loop for one change](#the-loop-for-one-change)
- [Acceptance gates](#acceptance-gates)
- [What every commit carries](#what-every-commit-carries)
- [Getting changes upstream](#getting-changes-upstream)
- [Licensing of imported code](#licensing-of-imported-code)
- [Releases](#releases)

## What CLAWMA.cpp is for

CLAWMA.cpp (OpenCLAW Model Acceleration) is a playground for llama.cpp performance work. It closely tracks ggml-org/llama.cpp master and adds the optimizations that are not upstream yet: open pull requests, kernel work, and model-specific fixes. Each one is measured on the same benchmark suite and accuracy check. The tree is the baseline that people and agents start from when they try the next optimization. Anything that holds up is meant to land upstream; the fork should shrink as that happens.

It is not a product fork. When an optimization is merged upstream, the Clawma copy is dropped at the next rebase.

## How the tree tracks upstream

- The release branch (`clawma-0.1`, with tags `clawma-0.1`, `clawma-0.2` and `clawma-0.3`) is upstream master at a named commit plus a linear stack of patches, grouped one upstream PR or one Clawma change per group, so any group can be dropped or bisected.
- To move to a new master: rebase the stack, drop groups that upstream merged (check with `git log --grep "#<PR>"` on the new master), rerun the full suite and the accuracy check on the result, and record both in the release notes.
- The base commit is in [PATCHES.md](PATCHES.md). Numbers measured on an older base stay labelled with that base.

## Sources of optimizations

1. **Out-of-tree upstream PRs.** Open ggml-org/llama.cpp PRs that help the target models (so far: ragged batching #32337, graph arenas #31156, reduced draft LM head #31031, BF16 activations #33975). They are cherry-picked with the original author credited and ported to models the PR predates.
2. **Kernel work.** New or faster CUDA kernels, including ideas and code from FlashInfer (attention, sampling, MoE routing) and CUTLASS (grouped and block-scaled GEMM, NVFP4 and MXFP8 tensor-core paths). A kernel is only carried when it wins end to end; a faster kernel whose surrounding passes cost as much as it saves is a dead end (the first CUTLASS grouped GEMM in [DEADENDS.md](DEADENDS.md) is the example; it was carried once the passes around it shrank, [PATCHES.md 11](PATCHES.md#11-cutlass-grouped-gemm-for-the-nvfp4-experts)).
3. **Graph and scheduler changes.** Fusions, batching, CUDA-graph reuse, fewer host round trips.
4. **Recipes.** Checkpoint, quantization, draft and batch settings. These change no code but are measured the same way.

The current targets come from the profile, not from guesses: measured in one session, clawma-0.3 reaches 59% of HyperFlare 0.7.9's cold prefill (4,240 against 7,244 tok/s), 72% of its C=1 decode and 60% of its C=16 throughput ([RECIPES.md](RECIPES.md#comparison-clawma-03-and-hyperflare-079)). [BASELINE.md](BASELINE.md) breaks the prefill gap of the older base down by op class; [RELEASE.md](RELEASE.md#next) and the [PATCHES.md candidates](PATCHES.md#candidates-not-applied) name the next ones.

## The loop for one change

1. **Measure** the current tree with the suite (`clawma/bench/run_suite.sh`) and keep its summary.
2. **Profile** the gap: Nsight Systems with `GGML_CUDA_NVTX=1` for per-op attribution (prefill), and a concurrency capture for idle time (decode). Pick the class with the largest gap that [DEADENDS.md](DEADENDS.md) does not already rule out.
3. **Change** one thing, in its own commit group.
4. **Verify** correctness: `test-backend-ops` for the touched ops, greedy outputs on fixed prompts, then the accuracy check.
5. **Measure** again with the same suite, one GPU job at a time, interleaved A/B where the effect is small.
6. **Accept or record.** Accepted changes go in the stack with their numbers. Rejected ones go in [DEADENDS.md](DEADENDS.md) with the numbers and the reason, so nobody retries them blind.

[AGENTS.md](AGENTS.md) has the same loop with exact commands, written for an agent running it unattended.

## Acceptance gates

- **Accuracy.** Mean KL divergence against the reference within the noise floor of a numerically equivalent change (about 0.0185 to 0.0195 for Qwen4-35B-A3B; measured by changing only `-ub`). Larger divergence is allowed only for an opt-in switch, documented with its numbers (BF16 activations: 1.09x the floor). Changes that should not touch the target logits must give mean KLD about 0.
- **Performance.** A gain larger than run-to-run noise (about 5% for single runs; repeat or interleave for smaller effects) on at least one of SpeedBench, AgentPerf or cold prefill, with no regression beyond noise on the others.
- **Correctness.** Op tests pass, greedy outputs unchanged where the logits should be unchanged, no failed AgentPerf turns.

## What every commit carries

Each commit message has:

- the upstream PR link and original author, for ported work;
- a **Performance** block: SpeedBench (C=1, 4, 16), AA AgentPerf (single and 4 parallel replays), cold 8k prefill, with the hardware, model, recipe and whether the numbers are per commit or for the whole stack;
- an **Accuracy** block: perplexity ratio and mean, 99.9th-percentile and maximum KLD, same-top-token rate, against the named reference.

For clawma-0.1, full suites were run per stack, not per commit; the commit messages say so. From clawma-0.2 on, each CUDA change also has its own back-to-back server measurement (cold 8k prefill, AgentPerf single, SpeedBench C=1) in [PATCHES.md](PATCHES.md).

## Getting changes upstream

- Ported PRs: report the measured numbers and any port fixes (for example the attention-gate fix for BF16 on qwen35 and qwen4exp) on the original PR, so its author can pick them up.
- Clawma-only changes (the NVTX ranges, kernel work): open a PR against ggml-org/llama.cpp with the commit's performance and accuracy blocks, following upstream's contribution rules.
- Drop the Clawma copy at the first rebase after the merge.

## Licensing of imported code

llama.cpp is MIT. FlashInfer and CUTLASS are Apache-2.0 and BSD-3-Clause respectively; code adapted from them keeps its license header and notice next to the file, and each such commit names the source. Nothing from closed-source engines is imported; they are only measured as references.

## Releases

A release is a tag `clawma-X.Y` with: the base commit, [PATCHES.md](PATCHES.md) (every patch, its PR and its measured effect), [RECIPES.md](RECIPES.md) (frozen run commands and the comparison table) and the full-suite and accuracy results for its recipes.
