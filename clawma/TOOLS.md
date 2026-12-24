# Tools: benchmark suite, accuracy check and profiling scripts

## Table of Contents

- [Benchmark suite](#benchmark-suite)
- [Metrics and how they are computed](#metrics-and-how-they-are-computed)
- [Benchmark charts](#benchmark-charts)
- [Accuracy check](#accuracy-check)
- [Weight-format study](#weight-format-study)
- [Profiling scripts](#profiling-scripts)
- [Versions and provenance](#versions-and-provenance)

## Benchmark suite

`bench/run_suite.sh LABEL BIN_DIR "ENV=1 ..." "extra server flags"`. Default sampling throughout: nothing is forced anywhere (not the temperature, not the sampler chain). The model is `$CLAWMA_MODEL` (Q4_K_XL GGUF) with the MTP head `$CLAWMA_MTP` as the draft, `--spec-type draft-mtp --spec-draft-n-max 3` and `--chat-template-kwargs '{"preserve_thinking": true}'` (the NVIDIA DGX Spark llama.cpp playbook recipe). Systemd user units listed in `$CLAWMA_PAUSE_UNITS` are stopped for the run and restarted afterwards.

Three server phases, each a fresh server so slot counts match the workload:

| Phase | Server flags | Workload |
|---|---|---|
| P1 | `-np 1 -c 65536` (65,536 tokens is the AgentPerf minimum) | SpeedBench coding, concurrency 1: 10 requests after 3 warmups, `--osl 4096`, seed 42. AgentPerf single replay. Cold 8,192-token prefill. |
| P2 | `-np 16 -c 262144` | SpeedBench coding at concurrency 4 and 16: 64 requests after 4 warmups each |
| P3 | `-np 4 -c 262144` (65,536 tokens per slot) | AgentPerf, four replay processes in parallel, each with its own cache namespace |

Add `-kvu` (and `LLAMA_RAGGED=1` for ragged batching) through the flags and environment arguments. To measure Recipe B as deployed with clawma-0.3, point `$CLAWMA_MODEL` at the NVFP4-HQ GGUF and pass its environment and flags the same way ([RECIPES.md](RECIPES.md#recipe-b-nvfp4-hq-with-mxfp8-recommended)). A new baseline run for a different build uses the same phases, so results compare directly.

SpeedBench coding (AIPerf 0.12.0):

```
aiperf profile --model m --endpoint-type chat --streaming --use-server-token-count \
  --url http://127.0.0.1:$PORT --custom-dataset-type speed_bench_coding --input-file $CLAWMA_SPEED_DATA \
  --concurrency N --osl 4096 --request-count R --warmup-request-count W \
  --tokenizer-trust-remote-code --tokenizer $CLAWMA_TOKENIZER --random-seed 42
```

The input file is the "qualitative coding" subset of NVIDIA's SPEED-Bench prepared into AIPerf's `speed_bench_coding` JSONL form (the preparation script from the earlier study is `prepare-speed-coding-r1.py`; its provenance was not re-verified for this package). Input lengths are roughly 50 to 2,000 tokens, so this workload is decode-heavy and predictable.

AA AgentPerf (agentperf-local 0.4.0, bundled replay `agentperf-default-v1`: 8 recorded agent tasks, 168 turns, 30,883 output tokens; contexts up to about 58,000 tokens):

```
agentperf-local run --replay agentperf-default-v1 --base-url http://127.0.0.1:$PORT/v1 --model m \
  --output-dir DIR --output-token-policy exact --tool-choice none --tool-mode none \
  --cache-namespace NAME --timeout-seconds 300 --no-progress
```

`exact` sends `ignore_eos` so every turn generates its recorded length; the server must honor it (Strata does not; ik_llama.cpp needs `--jinja`). `--tool-choice none --tool-mode none` removes tool grammars and tool time, so the replay measures inference only. AgentPerf has no concurrency option; the suite runs four independent replays in parallel and reports total output tokens divided by wall time.

Cold prefill: `aiperf profile ... --isl 8192 --isl-stddev 0 --osl 16 --osl-stddev 0 --concurrency 1 --request-count 12 --warmup-request-count 2 --random-seed 7`. Synthetic prompts are random, so no prefix cache applies; prefill tok/s is the prompt length divided by TTFT p50.

## Metrics and how they are computed

| Metric | Source | Meaning |
|---|---|---|
| `agg_tok_s` | AIPerf `output_token_throughput.avg` | Total output tokens per second across all in-flight requests |
| `per_user_tok_s` | AIPerf `output_token_throughput_per_user.avg` | The speed one request sees |
| `ttft_p50_ms`, `ttft_p99_ms` | AIPerf `time_to_first_token` | Time to first token |
| AgentPerf `out_tok_s` | `output_tokens_per_second` in `summary.json` | Output tokens divided by generation time only |
| AgentPerf `e2e_tok_s` | `end_to_end_output_tokens_per_second` | The same tokens divided by whole-request time (includes prefill and waiting for the first token) |
| AgentPerf `replay_s` | `totals.total_agentic_replay_ms` / 1000 | Total replay time |
| `agentperf_n4.agg_tok_s` | sum of `total_server_output_tokens` over four replays / wall seconds | Aggregate throughput of parallel replays |
| `prefill_8k.tok_s` | prompt length / TTFT p50 | Cold prefill speed through the server |

`bench/summary.py LABEL` writes both `summary.md` (a table for commit messages) and `summary.json` (keys `speedbench_c1|c4|c16`, `agentperf_single`, `agentperf_n4`, `prefill_8k`) for automated comparison.

## Benchmark charts

Run these commands from `clawma/` with Python 3 and Matplotlib. Use Lato for the release typography. The script also accepts a PDF output path.

```sh
python3 bench/plot_history.py bench/history-0.4.csv charts/history-0.4.png
python3 bench/plot_history.py bench/paired-0.4.csv charts/paired-0.4.png --mode paired
```

Add one CSV row per measured build or patch. The `change` field uses `|` for a line break. Set `kind` to `release` for a blue milestone, `current` for the green candidate or `reference` for a separate orange comparison. Leave unmeasured cells empty. Keep historical data and paired gains separate.

- [History](bench/history-0.4.csv) uses absolute rates from the [baseline](BASELINE.md#single-request) and saved suite summaries. `pp` is cold 8k prefill. `out`, `agent` and `n4` are AgentPerf output, end-to-end and four-replay aggregate rates. `c1`, `c4` and `c16` are SpeedBench per-user (one slot) and aggregate (four and sixteen slots) rates. `attft` and `c1ttft` are median times to first token in ms. The asterisk marks the prior 0.3 comparison and the dagger marks the low HC run whose rerun reached 311.4 tok/s.
- [Paired results](bench/paired-0.4.csv) use `100 * (after / before - 1)` with unrounded means. Each change uses its own baseline. The first eight columns are the historical server comparisons in [RECIPES.md](RECIPES.md#decode-and-concurrency) and [the 0.3 release](RELEASE.md#clawma-03-2026-12-23). The remaining columns show the [0.4 experiments](PATCHES.md#changes-in-clawma-04). `pp4` and `pp8` are interleaved `llama-bench` rates and `short` is the short coding test. The full stack column uses the independently measured combined result.

## Accuracy check

`bench/run_accuracy.sh LABEL BIN_DIR "ENV=1 ..." "extra flags"` runs `llama-perplexity` on wikitext-2 test (`$CLAWMA_TEXT`), 20 chunks of 2,048 tokens, `-b 2048 -ub 2048 -ngl 99`, on `$CLAWMA_MODEL`. `LABEL=base-master` writes the reference (`$CLAWMA_DATA/base-master.kld`; the study's reference for 20 x 2,048 tokens was 161,581,940 bytes on disk); any other label is compared against it with `--kl-divergence`. Output (`accuracy/LABEL.md`): perplexity and its error, mean KL divergence, 99.9th-percentile KL divergence, maximum KL divergence, RMS change in probability, and the share of tokens with the same top choice.

Interpretation: [AGENTS.md](AGENTS.md#accuracy-gates). Noise floor for this model on Q4_K_XL: mean KLD 0.0185 for any change in float evaluation order.

## Weight-format study

`bench/acc_weights_study.sh BIN_DIR REF=/path/to/Q8_0-first-shard.gguf NAME=/path/to/candidate.gguf ...` compares candidate GGUFs against a Q8_0 reference of the same model (a near-lossless reference that fits next to other work; a full BF16 GGUF is about 105 GiB). It adds a noise-floor control (the reference model run with `-ub 1024`) and writes `accuracy/weights/weights-table.md`. Candidates in the study: UD-Q4_K_XL, UD-Q4_K_M, UD-IQ4_XS, NVIDIA's NVFP4 GGUF and the two NVFP4-expert hybrids. Results are in [BASELINE.md](BASELINE.md#final-suite-numbers) and [CHECKPOINTS.md](CHECKPOINTS.md#accuracy-of-the-formats-measured).

## Profiling scripts

| Script | What it does |
|---|---|
| `profile/run_profile.sh LABEL WORKLOAD -- <server command>` | Starts the server under `nsys launch`, runs the AIPerf workload (`prefill`, `c4` or `c16`) and captures 12 to 30 seconds of steady state with `nsys start`/`stop`. Needs Nsight Systems; sampling goes on `nsys start`, not `launch` (the launch command rejects `--sample`). Uses a separate Nsight session name per capture; reusing a name while the previous session shuts down fails. |
| `profile/prof_sum.py LABEL...` | Exports a capture to SQLite and prints kernel count and mean length, GPU busy and idle fractions (and idle gaps of 1 ms or more), graph launches and sync-type calls per second, top kernels by GPU time, CUDA API time and OS-runtime time. Reads `$CLAWMA_PROF_DIR/LABEL/LABEL.nsys-rep`. |
| `profile/attr_analyze.py NAME...` | Per-op class attribution from NVTX-labelled captures (`$CLAWMA_ATTR_DIR/NAME.nsys-rep`): GPU ms per prompt token by class (memory-bound passes, hyper-connection, MoE experts, dense matmuls, GDN, attention). |
| `profile/attr_ops.py NAME` | Top individual ops for one capture. |
| `profile/attr_hf.py` | The HyperFlare side of the attribution: classes by kernel-name pattern from a HyperFlare capture's SQLite (`$CLAWMA_HF_SQLITE`). Approximate: the token count is derived from the measured prefill rate. |

The NVTX option itself is a small patch to `ggml-cuda.cu` (`GGML_CUDA_NVTX=1` wraps each graph node in an NVTX range `"<OP> <node name> | <src0 name>"`); it lives in the tree's history as a commit titled for per-node NVTX ranges.

## Versions and provenance

- Hardware and software: DGX Spark (GB10, sm_121a), driver 580.159 (CUDA 13.0); AIPerf 0.12.0; agentperf-local 0.4.0 (replay `agentperf-default-v1`); Nsight Systems 2025.3.2.
- Recipe flags: NVIDIA DGX Spark llama.cpp playbook (`--spec-type draft-mtp --spec-draft-n-max 3`, `-DGGML_NATIVE=ON -DGGML_CUDA=ON -DGGML_CURL=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES=121a-real`).
- The scripts in this package were parameterized from the study's working scripts and were not run again when this package was written; the first run on a new machine should be a dry run of each script on a small input.
