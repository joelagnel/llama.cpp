# Agent guide: the Clawma.cpp improvement loop

This is the procedure for improving the tree without breaking its measurements. Read [RELEASE.md](RELEASE.md) for the current state (clawma-0.3), [BASELINE.md](BASELINE.md) for the measured baseline and [DEADENDS.md](DEADENDS.md) before choosing a target.

## Table of Contents

- [The loop](#the-loop)
- [Measurement rules](#measurement-rules)
- [Accuracy gates](#accuracy-gates)
- [Commit message format](#commit-message-format)
- [Known pitfalls](#known-pitfalls)
- [Where to look first](#where-to-look-first)

## The loop

Each iteration is one change that either lands with numbers or is recorded as a dead end.

1. **Measure the current state.** Run the suite on the unmodified tree (or reuse a stored `summary.json` for the same commit): `bench/run_suite.sh LABEL BIN_DIR "ENVS" "FLAGS"`. Keep the `summary.md` and `summary.json`.
2. **Profile the target workload and find the largest remaining class.**
   - For prefill, capture the per-op attribution: build with the NVTX option (`GGML_CUDA_NVTX=1` wraps each graph node in an NVTX range), run `nsys profile --trace=cuda,nvtx --sample=none` on `llama-bench -p 8192 -n 0 -b 4096 -ub 2048 -r 2 -fa 1` with `GGML_CUDA_DISABLE_GRAPHS=1`, then run `profile/attr_analyze.py NAME`. It prints GPU ms per prompt token by op class. The table in [BASELINE.md](BASELINE.md) is the example.
   - For concurrency decode, capture a 30 s steady-state trace with `profile/run_profile.sh` and read `profile/prof_sum.py` (GPU busy, idle gaps, kernel mix, launches, sync calls).
   - Pick the class with the largest gap to the reference (HyperFlare numbers in [BASELINE.md](BASELINE.md)) that [DEADENDS.md](DEADENDS.md) does not already rule out.
3. **Implement the change** in the smallest form that could work. Put new paths behind an environment variable or flag until they pass every gate below.
4. **Verify the op against the CPU backend.** `test-backend-ops test -b CUDA0 -o <OP>` for every op you touched (build target `test-backend-ops`). Add cases for new kernels and fusions (use weight widths that are multiples of 32 for Q4_0 test weights).
5. **Run the accuracy check** (next section). Do not skip it for "obviously exact" changes: a reorder is not exact at the model level.
6. **Run the suite on the changed build and compare.** Use interleaved A/B repeats for anything within a few percent (see [Measurement rules](#measurement-rules)). Accept only if the gain is larger than the noise and no accuracy gate fails.
7. **Commit** with the performance block and the accuracy block in the message ([Commit message format](#commit-message-format)). If the change did not pay off, add it to [DEADENDS.md](DEADENDS.md) with the numbers and the reason, and do not commit it to the default stack (keep it as a patch).

## Measurement rules

These came from mistakes made during the study. Each one invalidated or nearly invalidated a result.

1. **One GPU job at a time while timing.** Stop every other GPU user first (set `CLAWMA_PAUSE_UNITS`), and wrap GPU jobs in the lock: `flock $CLAWMA_HOME/gpu.lock <command>`. When two processes ran kernels at once, kernel times inflated: one `llama-bench` series had a standard deviation of about 500 tok/s on a mean of 2,400, while the same run with the GPU free gave 2,751 +/- 4. Two published findings (an "NVFP4 collapse at batch 4096" and several nsys kernel shares) were artifacts of contended runs and had to be withdrawn.
2. **Interleave A/B runs.** Alternate the baseline and the changed build in the same session, at least 3 rounds, and report the mean and relative standard deviation. A single before/after pair can mislead: in one series the unmodified base alone swung between 2,086 and 2,625 tok/s across rounds (GPU clock state), and an external write-up (a different GPU) reports host gaps moving by 0.3 ms from unrelated activity on a shared box.
3. **Warm runs only.** The first run after loading a 44 GB mmapped GGUF includes first-touch paging (one default un-warmed run showed 1,841 +/- 556 tok/s where warm runs gave 2,807). Discard the first repetition or use `-r 3` and read the later ones.
4. **Accept a change only if the gain exceeds about twice the noise.** Noise on a quiet GPU was 1 to 4%; anything under about 5% needs repeated interleaved rounds. For memory-bound kernels, compare per-op GPU time (immune to clock drift) instead of end-to-end throughput.
5. **Default sampling.** Do not force temperature or other sampling settings. Speculative-decoding speed depends on how predictable the text is; a "+32%" claim during the study came from comparing sampled outputs of different length and predictability and was withdrawn.
6. **Do not read decode idle fractions from node-level CUDA-graph traces without a graph-level check.** With programmatic dependent launch, kernel spans overlap on one stream and node-level traces overstate copy and sync time. The prefill attribution is not affected because prefill does not use CUDA graphs. The decode idle figures in [BASELINE.md](BASELINE.md) were taken at node level.
7. **Nsight CPU sampling is unavailable on the GB10 machine used here.** Hypotheses about CPU hot spots need `perf` (needs elevated privileges there) or code reading; a hypothesis about host sampling stalls was acted on and turned out to be wrong ([DEADENDS.md](DEADENDS.md)).
8. **Check every run for failures.** AgentPerf reports failed turns; the suite prints them. A run with failed turns is not a result.

## Accuracy gates

Run `bench/run_accuracy.sh LABEL BIN_DIR "ENVS" ""`. It computes perplexity and KL divergence against a stock-master reference on wikitext-2 (20 chunks of 2,048 tokens, `-b 2048 -ub 2048`). Create the reference once per model: `bench/run_accuracy.sh base-master STOCK_BIN_DIR "" ""`.

1. **Know the noise floor.** The same binary re-run gives mean KLD of about zero. A numerically equivalent change (the same model run with `-ub 1024` instead of `2048`) already gives a mean KLD of 0.0185 and 94.6% same-top-token, because MoE routing and 8-bit activations amplify any change in float evaluation order. So only bit-identical evaluation gives about zero; any reorder, fusion or new kernel lands near the floor.
2. **Pass** when the mean KLD is within about 1.2 times the floor (0.0185 for the Q4_K_XL model) and perplexity is within its error bar. Report the ratio in the commit message.
3. **Fail or gate** anything above that. Keep it behind an environment variable and say so in the message. Example: the grouped NVFP4 expert GEMM measured mean KLD 0.073164 (3.96 times the floor, 88.9% same top token, max KLD 8.98) and stayed off by default. It came back as [PATCHES.md 11](PATCHES.md#11-cutlass-grouped-gemm-for-the-nvfp4-experts) once a reference from the same weights showed the loss was the FP4 activations, which the default NVFP4 path has too.
4. **Changes that touch only the draft head or scheduling** (trimmed draft vocabulary, graph arenas) cannot move the target model's perplexity. The accuracy check for them is unchanged greedy outputs and an unchanged draft acceptance rate on a few prompts; say so in the message.
5. **Paths that act only on certain weight formats** (NVFP4 experts) need their own reference built from the same weights with the path off. State which reference file you used.

## Commit message format

Every commit in the tree carries both blocks. The suite writes the first (`summary.md`) and the accuracy script writes the second (`accuracy/LABEL.md`). Micro-numbers for the specific change go in the body. If a full suite was not run for an intermediate commit, say which numbers are from `llama-bench` and which are from the suite.

```
cuda : <subject, one line>

<what the change does and why, two to six lines>

Performance (<hardware>, <model>, default sampling, single run, <label>):
| Test | Result |
|---|---|
| SpeedBench coding, concurrency 1 | <agg> tok/s aggregate, <per user> per user, TTFT p50 <ms> ms |
| SpeedBench coding, concurrency 4 | ... |
| SpeedBench coding, concurrency 16 | ... |
| AA AgentPerf, single replay | <out> output tok/s, <e2e> end-to-end tok/s, TTFT p50 <ms> ms, replay <s> s, failed turns <n> |
| AA AgentPerf, 4 parallel replays | <agg> tok/s aggregate, wall <s> s, failed turns <n> |
| Cold prefill, 8,192-token prompt | <tok/s> tok/s (TTFT p50 <ms> ms) |
Micro: llama-bench pp8192 -ub 2048, <n> interleaved rounds: <before> -> <after> tok/s (<+x%>, rel. sigma <y%>)

Accuracy (<reference>, wikitext-2 test, 20 x 2048 tokens, label <label>): PPL <p> +/- <e>; mean KLD <k> (<ratio> x the 0.0185 floor); max KLD <m>; same top token <t>%
```

Example of the micro line from the study (conv-state and concat fusions, Q4_K_XL, interleaved, 3 runs each): `2,519 tok/s (rel. sigma 0.1%) -> 2,717 tok/s (rel. sigma 1.4%), +7.9%`.

## Known pitfalls

- **Ragged batching** needs `LLAMA_RAGGED=1` and `-kvu` (a unified KV cache). Compare against a baseline run with the same `-kvu` flag when isolating its effect: the older-base numbers in [BASELINE.md](BASELINE.md) compare the ragged build (with `-kvu`) against upstream without it.
- **NVFP4 paths and file loading.** The NVFP4 GGUF is 44 GB; a profile of it under Nsight ran at 1,319 tok/s while the un-profiled warm run gave 2,807. Use warm, un-profiled timing for NVFP4.
- **`ik_llama.cpp` and some other servers need `--jinja`** for tool-using requests. AgentPerf sends tools; a server that rejects them fails every turn.
- **AgentPerf needs `ignore_eos` support.** The default `exact` output policy sends it. Strata ignores it and cannot run AgentPerf in exact mode; the `recorded` mode exists but its results are not comparable.
- **Memory.** The suite aborts a server start that cannot become healthy within 15 minutes. Several multi-slot configurations of other engines were killed by the kernel out-of-memory handler with default 16-slot settings; check free memory before starting.
- **Builds on a shared box.** Build under a memory cap and low priority (`systemd-run --user --wait --pipe -p MemoryMax=10G nice -n 19 cmake --build ...`) and hold a build lock so only one build runs at a time; builds were once refused for lack of free memory while a benchmark was running.
- **Shell scripts that are running.** Editing a running shell script in place can make it execute stray fragments. Replace its tail only before it reaches that point, or restart it.

## Where to look first

Ordered by remaining gap, skipping what [DEADENDS.md](DEADENDS.md) rules out. In one session with HyperFlare 0.7.9 ([RECIPES.md](RECIPES.md#comparison-clawma-03-and-hyperflare-079)), clawma-0.3 reaches 59% of its cold prefill (4,240 against 7,244 tok/s), 72% of its C=1 decode, 60% of its C=16 throughput and 85% of its AgentPerf end-to-end rate. Decode is the larger gap: a HyperFlare verify round takes about 25 ms against about 32 ms and accepts more drafted tokens. The attribution below is from [BASELINE.md](BASELINE.md), measured with F32 activations before PATCHES.md sections 7 to 19, so re-profile the current build first; the open items are in [RELEASE.md](RELEASE.md#next) and [PATCHES.md candidates](PATCHES.md#candidates-not-applied).

1. On the older base, cold prefill was about a third of HyperFlare's speed (2,006 vs 6,829 tok/s). Per-op attribution: memory-bound passes and the hyper-connection chain are about three quarters of the gap, but the byte accounting says the chain is bandwidth-limited at about 230 GB/s; a BF16 residual stream end to end is estimated at 2.7 to 5% of prefill. Expert and dense matmuls are the other 28%. Closing the gap probably needs a structural change (fused persistent kernels that keep the 4-stream residual on-chip), not tuning.
2. Concurrency 16 decode (ragged batching reached 270.8 against 328.2 aggregate tok/s on the older base): wire the ragged flash-attention kernels into the graph (they exist and pass op tests but are not called), re-profile the ragged build to see what idle time remains, and measure graph arenas under concurrency.
3. AgentPerf single-replay end-to-end speed (67.2 vs 84.5 tok/s on the older base) follows prefill and first-token time.
4. Weight format: see the weights study in [BASELINE.md](BASELINE.md) before choosing.
