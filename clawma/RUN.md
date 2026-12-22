# Running Clawma.cpp

Clawma.cpp is llama.cpp (master `06a0bf671` plus the commits in this tree) tuned for Qwen4-35B-A3B with MTP speculative decoding on a DGX Spark (GB10, CUDA, aarch64). Numbers below were measured on that machine, not on N1X, and are single runs.

## Branches

- `main`: ragged batching, graph arenas, trimmed draft vocabulary, NVTX. Default.
- `bf16`: `main` plus BF16 activations (ggml-org PR 33975, credit Anuj Jalota) for prefill. Pass `--act-type bf16`.

## Checkpoint

Target: unsloth `Qwen4-35B-A3B-UD-Q4_K_XL` (2 GGUF shards, 33.8 GiB). Draft: `mtp-Qwen4-35B-A3B-Q4_K.gguf`, the MTP head. Put both in one directory. NVFP4 GGUFs run but are less accurate than Q4_K_XL and Q4_K_M (mean KLD 0.083-0.101 vs 0.038-0.040 against Q8_0, see `BASELINE.md`), so the baseline uses Q4_K_XL.

## Build

```
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-perplexity llama-bench
```

## Run

```
M=/path/to/models
LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1 build/bin/llama-server \
  -m $M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --spec-draft-vocab clawma/vocab-65536.json \
  -kvu -np 16 -c 262144 \
  --chat-template-kwargs '{"preserve_thinking": true}' --host 127.0.0.1 --port 8080
```

- `-np 1 -c 65536` for single-user use; `-np 16 -c 262144` for concurrency.
- `LLAMA_RAGGED=1 LLAMA_RS_REPLAY=1 -kvu` turn on ragged batching. Keep all three together.
- `--spec-draft-vocab` takes the trimmed draft vocabulary (`clawma/vocab-65536.json`; `vocab-106000.json` is the larger list). The lists were partly built from SpeedBench coding prompts, so the SpeedBench gain is workload-specific.
- Draft count: 3 to 6 plateau (SpeedBench C=1 107.3-107.8 per user), 7 is lower. Default sampling.
- Prefill: on `bf16` add `--act-type bf16 -b 2048 -ub 2048` (cold 8k prefill 2,371 -> 2,907 tok/s; 3,097 at 4096).

## Benchmarks and accuracy

`clawma/bench/run_suite.sh` runs SpeedBench (AIPerf) at C=1/4/16, AA AgentPerf single and 4 parallel replays, and a cold 8k prefill; see `clawma/bench/env.sh` for the paths it needs. `clawma/bench/run_accuracy.sh` runs wikitext-2 perplexity and KL divergence against a reference logits file (`--kl-divergence-base`). Every commit message lists its performance and accuracy numbers.

## Honest summary versus HyperFlare (Spark)

Decode and concurrency are at or above parity: SpeedBench C=1 107.8 vs 92.3, C=4 179.0 vs 172.6, C=16 275.0 vs 328.2 (84%). Cold prefill is not: 2,098 vs 6,829 tok/s (about 31%; about 45% with `bf16`). Weight formats differ (HyperFlare NVFP4, Clawma Q4_K_XL). AgentPerf end-to-end is 75.4 vs 84.5 and four replays 100.5 vs 127.6 because first-token latency is still behind. Profile and design notes: `clawma/README.md`, `clawma/DEADENDS.md`.
