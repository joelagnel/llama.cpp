# CLAWMA.cpp — OpenCLAW Model Acceleration

A llama.cpp fork: an optimized, well-understood llama.cpp tree and the harness around it. It closely tracks upstream master, carries out-of-tree PRs and kernel work until they land upstream, and measures every change. Current focus: **Qwen4-35B-A3B on a DGX Spark (GB10, sm_121a)**.

Start here: [RECIPES.md](RECIPES.md) to run it, [PATCHES.md](PATCHES.md) for what is in the tree, [METHODOLOGY.md](METHODOLOGY.md) for how changes get in.

Two goals:

1. **A trustworthy baseline.** Every change in the tree carries measured SpeedBench and AA AgentPerf numbers and a perplexity/KL-divergence accuracy block in its commit message, so any state of the tree can be compared with any other.
2. **A starting point for agent self-improvement loops.** The harness, the per-op profiling method, the list of ideas already tried (and why they failed) and the acceptance rules are written down so an agent can enter a measure, profile, change, verify, accept loop without rediscovering them. See [AGENTS.md](AGENTS.md).

Later the same suite is meant to feed a dashboard of state-of-the-art models, to keep llama.cpp in good shape as new models land.

## Contents of this directory

| File | What it is |
|---|---|
| [qwen4/RESULTS.md](qwen4/RESULTS.md) | Qwen4-35B-A3B results: performance of clawma-0.1, upstream llama.cpp and HyperFlare, speculative decoding statistics, accuracy against BF16, AA accuracy battery, draft model study |
| [CHECKPOINTS.md](CHECKPOINTS.md) | Every Qwen4-35B-A3B checkpoint considered: original weights, ModelOpt and other NVFP4 releases, GGUFs, local conversions, measured accuracy |
| [RECIPES.md](RECIPES.md) | Build, checkpoints, frozen llama-server recipes, and the comparison with upstream llama.cpp and HyperFlare |
| [PATCHES.md](PATCHES.md) | Inventory of every patch considered (applied, already upstream, candidates not applied, dropped), and for each applied one: upstream PR link, author, what it does, how to enable it, its measured effect and accuracy |
| [METHODOLOGY.md](METHODOLOGY.md) | How the tree tracks upstream, where optimizations come from (OOT PRs, FlashInfer and CUTLASS kernels), the loop and acceptance gates, upstreaming |
| [RUN.md](RUN.md) | Short run guide (superseded by RECIPES.md for clawma-0.1) |
| [BASELINE.md](BASELINE.md) | Measured numbers: where prefill and decode time goes, the gap to HyperFlare, reference results, slots marked `TBD` for the final suite |
| [AGENTS.md](AGENTS.md) | The improvement loop, commands, measurement rules and acceptance gates |
| [DEADENDS.md](DEADENDS.md) | What was tried that measured neutral, negative or inaccurate, with numbers |
| [TOOLS.md](TOOLS.md) | Design of the benchmark suite, the accuracy check and the profiling scripts |
| `bench/` | `run_suite.sh`, `summary.py`, `run_accuracy.sh`, `acc_weights_study.sh`, `env.sh` |
| `profile/` | `run_profile.sh`, `prof_sum.py`, `attr_analyze.py`, `attr_ops.py`, `attr_hf.py` |

## Build

Recipe flags from the NVIDIA DGX Spark llama.cpp playbook:

```
export CUDACXX=/usr/local/cuda/bin/nvcc
cmake -S . -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CURL=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real
cmake --build build -j6 --target llama-server llama-bench llama-perplexity test-backend-ops
```

`llama-perplexity` is needed for the accuracy check and is not part of the default targets used by the suite.

Ragged batching (the biggest concurrency win so far) is opt-in at run time: `LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1` and a unified KV cache (`-kvu`).

## Run the suite

```
source bench/env.sh        # sets the CLAWMA_* variables below (edit the defaults first)
bench/run_suite.sh LABEL /path/to/build/bin "LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1" "-kvu"
bench/run_accuracy.sh LABEL /path/to/build/bin "LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1" ""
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
