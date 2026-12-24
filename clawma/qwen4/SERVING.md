# Serving Qwen4-35B-A3B with clawma-0.3 as an always-on provider

How clawma-0.3 runs Qwen4-35B-A3B as a long-lived, OpenAI-compatible provider on a DGX Spark (GB10, 121 GB unified memory). HyperFlare runs next to it for comparison. It covers the server flags, where memory goes, and the client settings that broke long replies.

The same server settings work with [clawma-0.4](../RELEASE.md#clawma-04-2026-12-23). The examples below describe the 0.3 deployment.

## Table of Contents

- [Server settings](#server-settings)
  - [clawma-0.3](#clawma-03)
  - [HyperFlare for comparison](#hyperflare-for-comparison)
- [PLE tables and load mode](#ple-tables-and-load-mode)
  - [Where the table lives](#where-the-table-lives)
  - [Which mode to use](#which-mode-to-use)
  - [Benchmarks are not affected](#benchmarks-are-not-affected)
- [Memory budget](#memory-budget)
- [Client output limit (maxTokens)](#client-output-limit-maxtokens)
- [Slots](#slots)

## Server settings

### clawma-0.3

The settings are Recipe B from [RECIPES.md](../RECIPES.md#recipe-b-nvfp4-hq-with-mxfp8-recommended): NVFP4-HQ weights with the grouped NVFP4 expert GEMM, the dense weight cache, MXFP8 dense matmuls and the grouped MXFP8 expert GEMM, BF16 activations, probabilistic drafts and the model-card sampling. They are sized for a few interactive users:

```
M=/path/to/models
LLAMA_RAGGED=1 GGML_CUDA_NVFP4_GROUPED=1 GGML_CUDA_DENSE_WEIGHT_CACHE=1 \
GGML_CUDA_DENSE_MXFP8=1 GGML_CUDA_MXFP8_GROUPED=1 build/bin/llama-server \
  -m  $M/Qwen4-35B-A3B-NVFP4-HQ.gguf \
  -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --spec-draft-sampling probabilistic --backend-sampling \
  --temp 1 --top-p 0.95 --top-k 20 --min-p 0 \
  --spec-draft-vocab clawma/vocab-65536.json \
  --act-type bf16 -b 4096 -ub 4096 -kvu \
  --chat-template-kwargs '{"preserve_thinking": true}' \
  --load-mode none -fa on --jinja -c 131072 -np 2 \
  --host 127.0.0.1 --port 30010
```

All weights stay in GPU memory: the NVFP4-HQ GGUF is 35.4 GiB, and on top of it the grouped NVFP4 GEMM keeps about 6 GB of repacked expert weights, `GGML_CUDA_DENSE_WEIGHT_CACHE=1` about 6 GB of BF16 dense weights, `GGML_CUDA_DENSE_MXFP8=1` about 3 GB of MXFP8 dense weights and `GGML_CUDA_MXFP8_GROUPED=1` about 10.7 GB of MXFP8 down experts. No MoE expert offload is used or needed. With Q4_K_XL (`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, only `LLAMA_RAGGED=1`) the server prefills more slowly (7% slower than NVFP4-HQ at clawma-0.2; not re-measured with sections 15 to 19) and is more accurate: mean KLD against BF16 0.036, against 0.078 for NVFP4-HQ. With the clawma-0.1 settings it took 29 GB of GPU memory.

- **Build:** use the `clawma-0.3` tag (or the `clawma-0.1` branch tip), configured with `-DGGML_CUDA_NVFP4_GROUPED=ON -DGGML_CUDA_CUTLASS_DIR=<cutlass root>` ([RECIPES.md](../RECIPES.md#build)); CUTLASS is needed for [PATCHES.md](../PATCHES.md) sections 11, 16 and 17. Without it `GGML_CUDA_NVFP4_GROUPED` and `GGML_CUDA_MXFP8_GROUPED` are ignored and the experts run on MMQ.
- **First request:** the converted weights are built on first use, so the first request after a start is slower (a cold 8k probe measured 2,748 tok/s first, then about 4,510). Send one warm-up request after a restart. The `clawma-0.1` tag crashes with `--backend-sampling` once two requests run at once ([PATCHES.md](../PATCHES.md#6-fixes-for-backend-sampling-with-graph-arenas)).
- **Sampling:** the server applies the model-card sampling only to requests that don't set their own. OpenClaw sends no temperature for main turns, so they use it.

### HyperFlare for comparison

flare 0.7.9 serves NVIDIA's signed `gb10` core of [nvidia/Qwen4-35B-A3B-FP4-Local](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local):

```
flare run model.safetensors --publisher-keys publisher.json --deployment gb10-tp1 \
  --memory-limit 45G --kv-cache-limit 131072 --embedding-table-storage ram \
  --host 127.0.0.1 --port 30012
```

- **Concurrency:** the core accepts 32 simultaneous requests by default (`--max-concurrency`).
- **GPU memory:** 27 GB, all weights resident ("22.3 GiB GPU · 0.0 GiB host").

## PLE tables and load mode

### Where the table lives

Qwen4 has a per-layer embedding (PLE) n-gram table, the same data in both engines:

| Engine | Name | Size | Lives in |
|---|---|---|---|
| Clawma | `per_layer_token_embd.weight` in the GGUF | 10.73 GiB | CPU memory, looked up on the CPU every step, like `token_embd` |
| HyperFlare | PLE n-gram tables in the core | 10.7 GiB | RAM or disk, chosen with `--embedding-table-storage` |

This table, plus the ordinary token embeddings, is most of the 12 to 13 GB of CPU memory a Clawma server holds alongside its GPU memory.

### Which mode to use

The two engines have equivalent switches:

| | Table always in RAM | Kernel may drop it under memory pressure |
|---|---|---|
| Clawma | `--load-mode none` | default `--load-mode auto` (the GGUF is memory-mapped) |
| HyperFlare | `--embedding-table-storage ram` | `--embedding-table-storage disk` (the recipe default), with a 1 GiB row cache and lookahead prefetch |

**Keep the table in RAM in both engines for an always-on server, and leave enough memory free.** If the kernel drops or swaps the table, each token re-reads rows from disk and speed becomes unpredictable. Under memory pressure, the CPU memory of a memory-mapped clawma-0.1 server was seen to fall from 12.5 GB to 3.8 GB, meaning most of its table had been dropped.

`--no-mmap` is not accepted by this tree. Use `--load-mode none`.

### Benchmarks are not affected

Every benchmark in [RESULTS.md](RESULTS.md) ran one server alone on an otherwise idle Spark, so the table stayed fully in RAM in both engines:
- clawma-0.1 used the default load mode, with no memory pressure.
- HyperFlare used `--embedding-table-storage ram`.

With `--load-mode none`, a short single request decoded at 110 tok/s, in line with the 107.8 tok/s SpeedBench C=1 result measured with the default mode.

## Memory budget

DGX Spark unified memory is shared by the CPU and the GPU, so each server costs its GPU memory plus its PLE table:

| Server | GPU | CPU (mostly PLE) |
|---|---|---|
| clawma-0.1, Q4_K_XL, `-c 131072 -np 2` | 29 GB | 12.8 GB |
| HyperFlare, `--memory-limit 45G --kv-cache-limit 131072`, PLE in RAM | 27 GB | 13.0 GB |
| upstream llama.cpp, same flags as clawma-0.1 without its patches | 28 GB | 12.2 GB |

- **Two servers fit comfortably:** clawma-0.1 and HyperFlare together leave about 38 GB available.
- **Three servers don't:** running all three left 2 to 13 GB available. The box swapped up to 12 GB and pushed PLE pages out of RAM.

These were measured with the clawma-0.1 Q4_K_XL server. The clawma-0.3 configuration holds the NVFP4-HQ model and the converted copies listed under [Server settings](#server-settings) on the GPU, so check the free memory before running it next to another server.

## Client output limit (maxTokens)

Qwen4 thinks before it answers, and the hidden reasoning counts against the client's output limit.

What happened with an 8,192-token limit:
- A prompt asking for a three.js animation spent all 8,192 tokens on reasoning, in 89 s on HyperFlare, before any visible code.
- An agent client such as OpenClaw then reports "The model reached its output token limit before generating an answer".
- That is a hard error, not a truncated answer. OpenClaw delivers partial visible text, but a length stop with only reasoning has nothing to deliver, so it doesn't continue.

**Set the client limit to 32,768 tokens for both engines.** Neither server caps output below its context size, so the limit is purely a client setting.

## Slots

- **Clawma:** use `-np 2` or more, even for one user. Agent clients send small side requests, such as session titles, next to the main one. With `-np 1`, a 329-token title request delayed an essay reply by 4.9 s. With `-np 2`, two requests ran fully in parallel at about 104 tok/s each.
- **Context:** with `-kvu` the slots share the 131,072-token cache, and each slot can use all of it.
- **HyperFlare:** needs no change; its core already allows 32 concurrent requests.
