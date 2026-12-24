# CLAWMA.cpp — OpenCLAW Model Acceleration

A llama.cpp fork: an optimized, well-understood llama.cpp tree and the harness around it. It closely tracks upstream master, carries out-of-tree PRs and kernel work until they land upstream, and measures every change. Current focus: **Qwen4-35B-A3B on a DGX Spark (GB10, sm_121a)**.

Start here: [RELEASE.md](RELEASE.md) for what the current release (clawma-0.4) contains, [RECIPES.md](RECIPES.md#recipe-b-nvfp4-hq-with-mxfp8-recommended) to build and run it, [PATCHES.md](PATCHES.md) for what is in the tree, [METHODOLOGY.md](METHODOLOGY.md) for how changes get in. Every documentation file is listed in the [documentation index](#documentation-index).

Two goals:

1. **A trustworthy baseline.** The 0.4 optimization commits report their individual interleaved measurements and correctness checks. The release notes compare the combined server builds.
2. **A starting point for agent self-improvement loops.** The harness, the per-op profiling method, the list of ideas already tried (and why they failed) and the acceptance rules are written down so an agent can enter a measure, profile, change, verify, accept loop without rediscovering them. See [AGENTS.md](AGENTS.md).

Later the same suite is meant to feed a dashboard of state-of-the-art models, to keep llama.cpp in good shape as new models land.

## Documentation index

### By task

| I want to | Read |
|---|---|
| See what changed in a release | [RELEASE.md](RELEASE.md) |
| Build and run the recommended configuration | [RECIPES.md, Recipe B](RECIPES.md#recipe-b-nvfp4-hq-with-mxfp8-recommended), then [qwen4/SERVING.md](qwen4/SERVING.md#server-settings) |
| Run it as an always-on provider | [qwen4/SERVING.md](qwen4/SERVING.md) |
| Pick a checkpoint | [CHECKPOINTS.md](CHECKPOINTS.md), accuracy in [qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2) |
| Know what is in the tree and why | [PATCHES.md](PATCHES.md) ([inventory](PATCHES.md#inventory), [summary](PATCHES.md#summary), [benchmarks by patch](PATCHES.md#benchmark-changes-by-patch)) |
| Know every setting tried and the measurement behind it | [RECIPES.md, configuration ledger](RECIPES.md#configuration-ledger) |
| Compare with upstream llama.cpp and HyperFlare | [qwen4/RESULTS.md](qwen4/RESULTS.md), [RECIPES.md](RECIPES.md#comparison-clawma-04-and-hyperflare-079) |
| See where prefill time goes | [qwen4/RESULTS.md](qwen4/RESULTS.md#where-prefill-time-goes-recipe-b), [BASELINE.md](BASELINE.md) |
| Pick the next optimization | [PATCHES.md candidates](PATCHES.md#candidates-not-applied), then [DEADENDS.md](DEADENDS.md) |
| Measure a change | [TOOLS.md](TOOLS.md), [AGENTS.md](AGENTS.md), [METHODOLOGY.md](METHODOLOGY.md) |

### All files

| File | What it is |
|---|---|
| [RELEASE.md](RELEASE.md) | Release notes: clawma-0.4, clawma-0.3, clawma-0.2 and clawma-0.1, with changes, recommended configuration, results, hardware scope and known issues |
| [RECIPES.md](RECIPES.md) | Build (with CUTLASS), checkpoints, the llama-server recipes (Recipe B for clawma-0.4, the most accurate one on Q4_K_XL, and the frozen Recipe A), the configuration ledger, and the comparisons with upstream llama.cpp and HyperFlare |
| [PATCHES.md](PATCHES.md) | Inventory of every patch considered (applied, already upstream, candidates not applied, dropped), and for each applied one: upstream PR link, author, what it does, how to enable it, its measured effect and accuracy |
| [qwen4/RESULTS.md](qwen4/RESULTS.md) | Qwen4-35B-A3B results: performance of Clawma, upstream llama.cpp and HyperFlare, speculative decoding statistics, where prefill time goes, accuracy against BF16, AA accuracy battery, draft model study |
| [qwen4/SERVING.md](qwen4/SERVING.md) | Running Qwen4-35B-A3B as an always-on provider: server flags, PLE table and `--load-mode` (vs HyperFlare's `--embedding-table-storage`), memory budget, client `maxTokens`, slots |
| [CHECKPOINTS.md](CHECKPOINTS.md) | Every Qwen4-35B-A3B checkpoint considered: original weights, ModelOpt and other NVFP4 releases, GGUFs, local conversions, measured accuracy |
| [BASELINE.md](BASELINE.md) | Measured numbers: where prefill and decode time goes, the gap to HyperFlare, reference results |
| [DEADENDS.md](DEADENDS.md) | What was tried that measured neutral, negative or inaccurate, with numbers |
| [METHODOLOGY.md](METHODOLOGY.md) | How the tree tracks upstream, where optimizations come from (OOT PRs, FlashInfer and CUTLASS kernels), the loop and acceptance gates, upstreaming |
| [AGENTS.md](AGENTS.md) | The improvement loop, commands, measurement rules and acceptance gates |
| [TOOLS.md](TOOLS.md) | Design of the benchmark suite, the accuracy check and the profiling scripts |
| [RUN.md](RUN.md) | Short run guide from before clawma-0.1 (superseded by RECIPES.md) |
| `bench/` | `run_suite.sh`, `summary.py`, `run_accuracy.sh`, `acc_weights_study.sh`, `env.sh` (described in [TOOLS.md](TOOLS.md)) |
| `profile/` | `run_profile.sh`, `prof_sum.py`, `attr_analyze.py`, `attr_ops.py`, `attr_hf.py` (described in [TOOLS.md](TOOLS.md)) |
| `vocab-65536.json`, `vocab-106000.json` | Reduced draft vocabularies for `--spec-draft-vocab` ([PATCHES.md 3](PATCHES.md#3-reduced-draft-lm-head-trimmed-draft-vocabulary)) |

## Build

Recipe flags from the NVIDIA DGX Spark llama.cpp playbook:

```
export CUDACXX=/usr/local/cuda/bin/nvcc
cmake -S . -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CURL=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real
cmake --build build -j6 --target llama-server llama-bench llama-perplexity test-backend-ops
```

For the grouped expert GEMMs ([PATCHES.md](PATCHES.md) sections 11, 16 and 17), add `-DGGML_CUDA_NVFP4_GROUPED=ON -DGGML_CUDA_CUTLASS_DIR=/path/to/cutlass` (a CUTLASS 3.x or 4.x source tree). The recommended configuration then runs with `GGML_CUDA_NVFP4_GROUPED=1 GGML_CUDA_DENSE_WEIGHT_CACHE=1 GGML_CUDA_DENSE_MXFP8=1 GGML_CUDA_MXFP8_GROUPED=1` ([RECIPES.md](RECIPES.md#build)).

`llama-perplexity` is needed for the accuracy check and is not part of the default targets used by the suite.

Ragged batching (the biggest concurrency win so far) is opt-in at run time: `LLAMA_RAGGED=1` and a unified KV cache (`-kvu`).

## Run the suite

```
source bench/env.sh        # sets the CLAWMA_* variables below (edit the defaults first)
bench/run_suite.sh LABEL /path/to/build/bin "LLAMA_RAGGED=1" "-kvu"
bench/run_accuracy.sh LABEL /path/to/build/bin "LLAMA_RAGGED=1" ""
```

The suite takes roughly one hour (about 55 to 75 minutes on the Spark). It writes `$CLAWMA_OUT/clawma/LABEL/summary.md` (a table ready for a commit message) and `summary.json` (machine readable). The accuracy script writes `$CLAWMA_OUT/accuracy/LABEL.md` (the accuracy block). A new reference for KL divergence must be generated once per target model with `LABEL=base-master` (see [TOOLS.md](TOOLS.md)).

## Environment variables

All scripts read these, with the defaults shown. Nothing else is hard-coded.

| Variable | Default | Meaning |
|---|---|---|
| `CLAWMA_HOME` | `$HOME/clawma` | Root for data, results and the GPU lock |
| `CLAWMA_OUT` | `$CLAWMA_HOME/results` | Results root |
| `CLAWMA_DATA` | `$CLAWMA_HOME/data` | Text corpus and KL-divergence reference files |
| `CLAWMA_MODEL` | `$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | Target model (first shard) |
| `CLAWMA_MTP` | `$HOME/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Q4_K.gguf` | MTP draft head used with `-md` |
| `CLAWMA_AIPERF` | `aiperf` | AIPerf 0.12.0 executable |
| `CLAWMA_AGENTPERF` | `agentperf-local` | agentperf-local 0.4.0 executable |
| `CLAWMA_SPEED_DATA` | `$CLAWMA_DATA/speed-coding-prepared/qualitative-coding.jsonl` | Prepared SpeedBench coding split |
| `CLAWMA_TOKENIZER` | `$CLAWMA_DATA/tokenizer-compat` | Tokenizer directory AIPerf uses |
| `CLAWMA_TEXT` | `$CLAWMA_DATA/wiki.test.raw` | wikitext-2 test text for perplexity |
| `CLAWMA_CUDA_LIB` | `/usr/local/cuda/lib64` | Added to `LD_LIBRARY_PATH` |
| `CLAWMA_PAUSE_UNITS` | empty | Space-separated systemd user units that hold GPU memory (stopped during a run, restarted after) |
| `CLAWMA_PORT` | `31100` | Server port used by the suite |

## Rules that matter most

1. One GPU job at a time while timing: take the lock (`flock $CLAWMA_HOME/gpu.lock <command>`), and stop other GPU users first. Contended runs inflated per-kernel times by large amounts and produced two wrong findings during the study ([AGENTS.md](AGENTS.md)).
2. Default sampling everywhere. Nothing is forced.
3. Every commit message carries the performance block and the accuracy block.
4. Read [DEADENDS.md](DEADENDS.md) before starting an optimization.
