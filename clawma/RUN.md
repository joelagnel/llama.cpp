# Running Clawma.cpp

Superseded: this guide predates clawma-0.1 and is kept as it was written, apart from the removal of `LLAMA_RS_REPLAY=1`, which has no effect. For the current release (clawma-0.3) use [RECIPES.md](RECIPES.md) and [RELEASE.md](RELEASE.md).

Clawma.cpp is llama.cpp (master `06a0bf671` plus the commits in this tree) tuned for Qwen4-35B-A3B with MTP speculative decoding on a DGX Spark (GB10, CUDA, aarch64). Numbers below were measured on that machine, not on N1X, and are single runs.

## Branches

- `main`: ragged batching, graph arenas, trimmed draft vocabulary, NVTX. Default.
- `bf16`: `main` plus BF16 activations (ggml-org PR 33975, credit Anuj Jalota) for prefill. Pass `--act-type bf16`.

## Checkpoint

Everything comes from the public `unsloth/Qwen4-35B-A3B-GGUF` repository:

```
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir $M
hf download unsloth/Qwen4-35B-A3B-GGUF "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf" --local-dir $M
```

- Target: `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (2 shards, 33.8 GiB). Pass the first shard to `-m`; the second is picked up from the same directory.
- Draft (MTP head): `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` (1.5 GiB), the exact file used for every measurement (sha256 `7f8c0bb4...`).
- NVFP4 GGUFs run but are less accurate than Q4_K_XL and Q4_K_M (mean KLD 0.083-0.101 vs 0.038-0.040 against Q8_0, see `BASELINE.md`), so the baseline uses Q4_K_XL.

## Build

```
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=<your GPU arch>
cmake --build build -j --target llama-server llama-perplexity llama-bench
```

`<your GPU arch>` is `121a-real` on DGX Spark (GB10). This tree was built and run only on DGX Spark (Linux aarch64, CUDA 13), not on Windows or N1X; on Windows use the same options with your usual generator (Visual Studio or Ninja) and architecture, and tell us what breaks.

## Run

```
M=/path/to/models
LLAMA_RAGGED=1 build/bin/llama-server \
  -m $M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --spec-draft-vocab clawma/vocab-65536.json \
  -kvu -np 16 -c 262144 \
  --chat-template-kwargs '{"preserve_thinking": true}' --host 127.0.0.1 --port 8080
```

- Windows PowerShell: set the variables first, `$env:LLAMA_RAGGED=1`, then run `build\bin\llama-server.exe` with the same flags; use `-m` and `-md` paths in your own model directory.
- `-np 1 -c 65536` for single-user use; `-np 16 -c 262144` for concurrency.
- `LLAMA_RAGGED=1` and `-kvu` turn on ragged batching. Keep both together.
- `--spec-draft-vocab` takes the trimmed draft vocabulary (`clawma/vocab-65536.json`; `vocab-106000.json` is the larger list). The lists were partly built from SpeedBench coding prompts, so the SpeedBench gain is workload-specific.
- Draft count: 3 to 6 plateau (SpeedBench C=1 107.3-107.8 per user), 7 is lower. Default sampling.
- Prefill: on `bf16` add `--act-type bf16 -b 2048 -ub 2048` (cold 8k prefill 2,371 -> 2,907 tok/s; 3,097 at 4096).

## Benchmarks and accuracy

`clawma/bench/run_suite.sh` runs SpeedBench (AIPerf) at C=1/4/16, AA AgentPerf single and 4 parallel replays, and a cold 8k prefill; see `clawma/bench/env.sh` for the paths it needs. `clawma/bench/run_accuracy.sh` runs wikitext-2 perplexity and KL divergence against a reference logits file (`--kl-divergence-base`). Commit messages carry the stack-level performance and accuracy numbers (per-commit suites were not run).

## Honest summary versus HyperFlare (Spark)

Decode and concurrency are at or above parity: SpeedBench C=1 107.8 vs 92.3, C=4 179.0 vs 172.6, C=16 275.0 vs 328.2 (84%). Cold prefill is not: 2,098 vs 6,829 tok/s (about 31%; about 45% with `bf16`). Weight formats differ (HyperFlare NVFP4, Clawma Q4_K_XL). AgentPerf end-to-end is 75.4 vs 84.5 and four replays 100.5 vs 127.6 because first-token latency is still behind. Profile and design notes: `clawma/README.md`, `clawma/DEADENDS.md`.
