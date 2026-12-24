# Running clawma-0.4: recipes and comparisons

## Table of Contents

- [Build](#build)
- [Checkpoints](#checkpoints)
- [Recipe B: NVFP4-HQ with MXFP8, recommended](#recipe-b-nvfp4-hq-with-mxfp8-recommended)
- [Most accurate: Recipe B on Q4_K_XL](#most-accurate-recipe-b-on-q4_k_xl)
- [Recipe A: NVIDIA NVFP4 + BF16, frozen at clawma-0.1](#recipe-a-nvidia-nvfp4--bf16-frozen-at-clawma-01)
- [Flags explained](#flags-explained)
- [Configuration ledger](#configuration-ledger)
- [Comparison: clawma-0.4 and HyperFlare 0.7.9](#comparison-clawma-04-and-hyperflare-079)
  - [Grouped NVFP4 retest on 0.4](#grouped-nvfp4-retest-on-04)
- [Comparison: clawma-0.3 and HyperFlare 0.7.9](#comparison-clawma-03-and-hyperflare-079)
- [Earlier comparison: upstream llama.cpp, clawma-0.1 and HyperFlare 0.7.7](#earlier-comparison-upstream-llamacpp-clawma-01-and-hyperflare-077)
  - [Decode and concurrency](#decode-and-concurrency)
  - [Cold prefill](#cold-prefill)
  - [Accuracy](#accuracy)
- [Caveats](#caveats)

## Build

```
git clone -b clawma-0.4 https://github.com/joelagnel/llama.cpp clawma.cpp && cd clawma.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=<arch> \
  -DGGML_CUDA_NVFP4_GROUPED=ON -DGGML_CUDA_CUTLASS_DIR=/path/to/cutlass
cmake --build build -j --target llama-server llama-bench llama-perplexity
```

- `<arch>` is `121a-real` on DGX Spark (GB10) and `120a-real` on sm_120 (RTX PRO 6000 Blackwell, RTX 5090). Every performance number here is from GB10 (Linux aarch64, CUDA 13.0); sm_120 was checked for correctness and KLD only, on an RTX PRO 6000. On Windows use the same CMake options with Visual Studio or Ninja.
- `-DGGML_CUDA_CUTLASS_DIR` points at a CUTLASS 3.x or 4.x source tree. It is needed for the grouped expert GEMMs ([PATCHES.md](PATCHES.md) sections 11, 16 and 17). Without the two CUTLASS options the build works, `GGML_CUDA_NVFP4_GROUPED` and `GGML_CUDA_MXFP8_GROUPED` are ignored and the experts run on MMQ.
- `GGML_CUDA_DENSE_MXFP8` needs Blackwell and cuBLASLt 12.8 or newer.
- The `clawma-0.1` branch carries the tip; tags `clawma-0.1`, `clawma-0.2`, `clawma-0.3` and `clawma-0.4` mark the releases ([RELEASE.md](RELEASE.md)).

## Checkpoints

| Role | File | Source |
|---|---|---|
| Target, Recipe B (deployed) | `Qwen4-35B-A3B-NVFP4-HQ.gguf` (35.4 GiB, 37,962,053,024 bytes) | `hf download michaelw9999/Qwen4-35B-A3B-NVFP4-GGUF Qwen4-35B-A3B-NVFP4-HQ.gguf` |
| Target, most accurate | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (2 shards, 33.8 GiB) | `hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*"` |
| Target, Recipe A (frozen) | `Qwen4-35B-A3B-NVFP4-nvidia.gguf` (41.3 GiB) | `nvidia/Qwen4-35B-A3B-NVFP4`, converted (below) |
| Draft (MTP head) | `mtp-Qwen4-35B-A3B-Q4_K.gguf` (1.5 GiB) | `hf download unsloth/Qwen4-35B-A3B-GGUF "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"`, the exact file used for every measurement |
| Draft vocabulary | `clawma/vocab-65536.json` | in this tree |

NVFP4-HQ has NVFP4 expert gate/up weights and Q8_0 or Q6_K expert down and dense weights ([qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2)). More on every checkpoint in [CHECKPOINTS.md](CHECKPOINTS.md).

Converting the NVIDIA NVFP4 checkpoint (Recipe A only):

```
hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir nvfp4-hf
# the converter rejects mtp.* entries in "quantized_layers"; drop them (no-op if there are none)
python - <<'PY'
import json
for f, key in (("nvfp4-hf/config.json", "quantization_config"), ("nvfp4-hf/hf_quant_config.json", "quantization")):
    j = json.load(open(f))
    q = j.get(key, {}).get("quantized_layers")
    if isinstance(q, dict):
        j[key]["quantized_layers"] = {k: v for k, v in q.items() if not k.startswith("mtp.")}
    elif isinstance(q, list):
        j[key]["quantized_layers"] = [k for k in q if not str(k).startswith("mtp.")]
    json.dump(j, open(f, "w"), indent=2)
PY
pip install -r requirements/requirements-convert_hf_to_gguf.txt
python convert_hf_to_gguf.py nvfp4-hf --outfile Qwen4-35B-A3B-NVFP4-nvidia.gguf --outtype auto --no-mtp
```

The community NVFP4 checkpoint (the one HyperFlare 0.7.7 served) does not convert: its PLE n-gram tables are NVFP4 without `weight_scale_2`.

## Recipe B: NVFP4-HQ with MXFP8, recommended

The 0.4 recommendation uses the same weights and settings as the deployed 0.3 configuration.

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
  --load-mode none -fa on --jinja \
  -np 16 -c 262144 \
  --host 127.0.0.1 --port 8080
```

- **Slots:** `-np 16 -c 262144` for concurrency, `-np 2 -c 131072` for an always-on provider ([qwen4/SERVING.md](qwen4/SERVING.md#slots)), `-np 1 -c 65536` for a single user. Windows PowerShell: set each variable first (`$env:LLAMA_RAGGED=1`, and so on), then `build\bin\llama-server.exe` with the same flags.
- **Accuracy:** mean KLD against BF16 0.0781, same top token 89.13%, PPL ratio 1.0076 (wikitext-2, 12 x 2,048 tokens); 0.0761 on an RTX PRO 6000. AA battery v3.2 standard: GREEN (Stage 0 and Stage 1, run on an RTX PRO 6000) ([qwen4/RESULTS.md](qwen4/RESULTS.md#aa-deployment-accuracy-battery)).
- **Memory (GB10):** the 35.4 GiB model, plus about 6 GB of repacked NVFP4 experts, about 6 GB of BF16 dense weights, about 3 GB of MXFP8 dense weights and about 10.7 GB of MXFP8 down experts, plus the KV cache.
- **First request:** the converted weights are built on first use, so the first request after a start is slower (a cold 8k probe measured 2,748 tok/s first, then about 4,510).
- **Mostly code:** `--spec-draft-n-max 4` is 6% faster on code and 3% slower on prose.

The probabilistic drafts and sampling were measured with Recipe B on Q4_K_XL ([qwen4/RESULTS.md](qwen4/RESULTS.md#sampling-and-probabilistic-drafts)); they do not depend on the weights.

## Most accurate: Recipe B on Q4_K_XL

The same command with `-m $M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` and only `LLAMA_RAGGED=1` in the environment. Mean KLD against BF16 0.036 instead of 0.078, at lower prefill (7% below NVFP4-HQ at clawma-0.2; not re-measured with the clawma-0.3 changes). The four `GGML_CUDA_*` switches were not measured on Q4_K_XL; `GGML_CUDA_DENSE_WEIGHT_CACHE=1` gives identical results and can be added.

- **Accuracy:** `--act-type bf16` costs a mean KLD of 1.09x the noise floor. Drop it and the batch flags for logits identical to upstream, at about 30% slower prefill.

## Recipe A: NVIDIA NVFP4 + BF16, frozen at clawma-0.1

```
M=/path/to/models
LLAMA_RAGGED=1 build/bin/llama-server \
  -m  $M/Qwen4-35B-A3B-NVFP4-nvidia.gguf \
  -md $M/mtp-Qwen4-35B-A3B-Q4_K.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --spec-draft-vocab clawma/vocab-65536.json \
  --act-type bf16 -b 2048 -ub 2048 \
  -kvu -np 16 -c 262144 \
  --chat-template-kwargs '{"preserve_thinking": true}' \
  --host 127.0.0.1 --port 8080
```

For a single user use `-np 1 -c 65536`. Windows PowerShell: `$env:LLAMA_RAGGED=1` first, then `build\bin\llama-server.exe` with the same flags.

It keeps the settings it was frozen with and was not re-measured with later builds. Its weights are less accurate than both NVFP4-HQ and Q4_K_XL (mean KLD 0.0854 against BF16, see [Accuracy](#accuracy)), and its BF16 dense layers decode at 37 tok/s.

## Flags explained

| Flag or variable | Why |
|---|---|
| `LLAMA_RAGGED=1` + `-kvu` | Ragged batching (PR #32337). Both together. The main concurrency win. `LLAMA_RS_REPLAY=1`, in commands before clawma-0.3, is read by nothing and is not needed: the recurrent-state replay is on whenever MTP drafting is. |
| `GGML_CUDA_NVFP4_GROUPED=1` | CUTLASS grouped GEMM for the NVFP4 expert gate/up matmuls ([PATCHES.md 11](PATCHES.md#11-cutlass-grouped-gemm-for-the-nvfp4-experts)). Needs the CUTLASS build; about 6 GB of repacked weights. |
| `GGML_CUDA_DENSE_WEIGHT_CACHE=1` | Keeps the BF16 copies of the dense weights that the cuBLAS path converts instead of converting them on every call ([PATCHES.md 13](PATCHES.md#13-cache-of-the-converted-weights-of-the-cublas-path)). Identical results; about 6 GB. |
| `GGML_CUDA_DENSE_MXFP8=1` | Dense matmuls of 512+ tokens as block-scaled MXFP8 cuBLASLt GEMMs ([PATCHES.md 15](PATCHES.md#15-mxfp8-dense-matmuls-opt-in)). Blackwell, cuBLASLt 12.8+; about 3 GB; raises the mean KLD (0.0644 -> 0.0755). |
| `GGML_CUDA_MXFP8_GROUPED=1` | The Q8_0 and Q6_K experts (the down projection of NVFP4-HQ) on the grouped GEMM as MXFP8, with the weighted reduction fused in ([PATCHES.md 16](PATCHES.md#16-grouped-mxfp8-gemm-for-the-other-expert-weights-opt-in), [17](PATCHES.md#17-moe-weighted-reduction-fused-into-the-grouped-gemm)). Needs the CUTLASS build; about 10.7 GB; KLD 0.0755 -> 0.0781. |
| `--spec-type draft-mtp --spec-draft-n-max 3` | MTP speculative decoding, 3 drafts. With greedy drafts, 3 to 6 measure the same on code (SpeedBench C=1 107.3 to 107.8 per user) and 7 drops to 100.1. With probabilistic drafts, longer is faster on code but slower on prose, and 3 is the best balance. Fixed length, no adaptive length (adaptive measured -22% at C=16). |
| `--spec-draft-sampling probabilistic` | Rejection sampling of the drafts. It keeps the target distribution and accepts more drafts than the default greedy match: +5% on code, +4% on prose, +1.9% in AgentPerf. |
| `--backend-sampling` | Target sampling on the GPU. +4.6% end to end in AgentPerf; neutral on single-request code and prose. Needs a build with the fixes of [PATCHES.md 6](PATCHES.md#6-fixes-for-backend-sampling-with-graph-arenas) (clawma-0.2 or later); the `clawma-0.1` tag crashes with it under concurrency. |
| `--spec-draft-vocab clawma/vocab-65536.json` | Reduced draft LM head (PR #31031). Draft only; target output unchanged. |
| `--act-type bf16 -b 4096 -ub 4096` | BF16 activations (PR #33975) with a large physical batch for prefill. At the default `-ub 512` the gain is small; 4096 is 4% faster in prefill than 2048 and changes nothing else measurable. Recipe A keeps 2048. |
| `--load-mode none` | Loads the GGUF without memory-mapping, so the 10.7 GiB PLE table stays in RAM ([qwen4/SERVING.md](qwen4/SERVING.md#ple-tables-and-load-mode)). `--no-mmap` is not accepted. |
| `-fa on --jinja` | Flash attention on, and the GGUF's Jinja chat template for tool calls. The always-on service sets both; the benchmark suite ran with the server defaults for them. |
| `-np 16 -c 262144` | 16 slots sharing one 262,144-token cache (`-kvu`). Each slot can use the whole context; the limit is the total across the active requests. |
| `--chat-template-kwargs '{"preserve_thinking": true}'` | From the NVIDIA DGX Spark recipe for MTP. |
| `--temp 1 --top-p 0.95 --top-k 20 --min-p 0` | Qwen4 model-card sampling; the GGUF defaults differ only in `min-p 0.05`. The earlier comparison below used the defaults. |

## Configuration ledger

Every setting tried on Qwen4-35B-A3B (Q4_K_XL unless the row says otherwise), with the measurement behind the decision. DGX Spark GB10, single runs (noise 1 to 4%). Patches are in [PATCHES.md](PATCHES.md).

| Setting | Values tried | Measured effect | Decision |
|---|---|---|---|
| `LLAMA_RAGGED=1` + `-kvu` | on / off | SpeedBench C=4 aggregate +84%, C=16 +24% | on |
| `LLAMA_RS_REPLAY=1` | set, unset | nothing reads it (only a code comment names it); the recurrent-state replay is on whenever MTP drafting is | unset (set in commands before clawma-0.3, without effect) |
| `--spec-draft-vocab` | none, 65,536 ids, 106,000 ids | single slot +20% and +13% | 65,536 |
| Draft model | MTP Q4_K / Q8_0 / BF16, DFlash2 (RadixArk, incoai) | DFlash2 n=5: +13% single long output, -10% AgentPerf end to end; MTP precision does not change acceptance | MTP Q4_K ([qwen4/RESULTS.md](qwen4/RESULTS.md#draft-model-study)) |
| Adaptive draft length | on / off | SpeedBench C=16 -22% | off |
| `--spec-draft-sampling` | greedy, probabilistic | SpeedBench C=1 +5%, essays +4%, AgentPerf end to end +1.9% | probabilistic |
| `--spec-draft-n-max` (probabilistic) | 2, 3, 4, 5 | code 99.0 / 106.4 / 112.9 / 115.9, prose 75.4 / 75.3 / 72.7 / 64.7 tok/s; greedy drafts flat from 3 to 6, 7 is -7% | 3 |
| `--backend-sampling` | off, on | neutral on single-request code and prose, AgentPerf end to end +4.6% (decode +6.5%) | on |
| `--min-p` | 0.05 (GGUF default), 0 | AgentPerf -0.5% (noise) | 0, the model card |
| `--act-type` | f32, bf16 | 8k prefill +23% at `-ub 2048` (2,371 -> 2,907), +42% with the batch change from 512 (2,098 -> 2,969); AgentPerf end to end +8.1%; decode -2%; mean KLD 1.09x the noise floor | bf16 |
| `-ub` with BF16 (`llama-bench` 8k) | 1024, 2048, 4096 | 3,353 / 3,551 / 3,594 tok/s; server 8k cold prefill 2,969 at 2048, 3,091 at 4096; nothing else measurable | 4096 (`-b 4096`) |
| `--load-mode` | auto (mmap), none | keeps the 10.7 GiB PLE table in RAM under memory pressure; same speed (110 vs 107.8 tok/s) | none |
| `-np` (always-on server) | 1, 2 | with 1 slot a 329-token title request delayed an essay by 4.9 s; with 2 both ran at about 104 tok/s | 2 (benchmarks use as many slots as streams) |
| `-b` / `-ub` 8192 | 4096, 8192 | `llama-bench` 8k prefill 3,821 -> 3,757 (-1.7%), 16k 3,722 -> 3,670: twice the tokens per expert does not help the MoE matmuls | 4096 |
| `--cache-ram` / `--ctx-checkpoints` | 8192 / 32 (defaults), 0 / 0 | 0 / 0: AgentPerf single 80.4 to 28.2 end-to-end, TTFT p50 434 to 3,920 ms, no prefix reuse at all | defaults |
| Weights | UD-Q4_K_XL, NVFP4-HQ, NVIDIA NVFP4 (BF16 dense), NVFP4 experts + Q4_K / Q8_0 dense | NVFP4-HQ: server 8k prefill +5% (3,313 -> 3,477), `llama-bench` prefill +7%, decode +3%, mean KLD 0.036 -> 0.064; NVIDIA: decode 37 tok/s (BF16 dense); hybrids: prefill unchanged, KLD 0.083 to 0.101 | NVFP4-HQ ([qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2)) |
| `GGML_CUDA_MMQ_PREC` (NVFP4 activations) | FP4 (default), q8 | q8: KLD 0.064 -> 0.045 on NVFP4-HQ but 8k prefill 4,235 -> 3,863 (-9%) | FP4 |
| `GGML_CUDA_NVFP4_GROUPED` (build with `-DGGML_CUDA_NVFP4_GROUPED=ON`) | 0, 1 | server 8k prefill +1.8% (3,484 -> 3,547), `llama-bench` 8k +2.7%, decode unchanged, KLD 0.0645 -> 0.0636; about 6 GB more memory | 1 ([PATCHES.md](PATCHES.md#11-cutlass-grouped-gemm-for-the-nvfp4-experts)) |
| `GGML_CUDA_DENSE_WEIGHT_CACHE` | 0, 1 | NVFP4-HQ, with PATCHES.md section 12: server 8k prefill +3.5% (3,524 -> 3,647), `llama-bench` 8k +2.8% to +3.7%, decode unchanged, identical perplexity; about 6 GB more memory | 1 ([PATCHES.md](PATCHES.md#13-cache-of-the-converted-weights-of-the-cublas-path)) |
| `GGML_CUDA_DENSE_MXFP8` | 0, 1 | NVFP4-HQ: server 8k prefill +4.4% (3,759 -> 3,926), `llama-bench` 8k +4.4% to +5.4%, decode unchanged; mean KLD vs BF16 0.0644 -> 0.0755; about 3 GB of MXFP8 weights | 1, deployed 2026-12-23; AA battery v3.2 standard: GREEN (Stage 0 and Stage 1, run on an RTX PRO 6000) ([PATCHES.md](PATCHES.md#15-mxfp8-dense-matmuls-opt-in)) |
| `GGML_CUDA_MXFP8_GROUPED` (build with `-DGGML_CUDA_NVFP4_GROUPED=ON`) | 0, 1 | NVFP4-HQ, with `GGML_CUDA_DENSE_MXFP8=1`: server 8k prefill +6.1% (3,913 -> 4,152), `llama-bench` 8k +6.6%, 4k +7.2%, AgentPerf single end to end 83.3 -> 84.7, decode unchanged; mean KLD vs BF16 0.0755 -> 0.0781; about 10.7 GB of MXFP8 down experts. Without PATCHES.md section 17 it measured +0.1% to +0.7% | 1 ([PATCHES.md](PATCHES.md#17-moe-weighted-reduction-fused-into-the-grouped-gemm)) |
| Client `maxTokens` (OpenClaw) | 8,192, 32,768 | at 8,192 an all-reasoning reply hit the limit and failed | 32,768 ([qwen4/SERVING.md](qwen4/SERVING.md#client-output-limit-maxtokens)) |
| Queue during MTP decode | clawma-0.3, wake on work, experimental `LLAMA_SERVER_NO_YIELD=1` | 28.61 / 27.44 / 27.38 ms per round (4 / 4 / 3 runs). Wake on work cut time per round by 4.1% and raised decode from 109.25 to 116.15 tok/s (+6.3%) | Wake on work in 0.4. Discard the no-yield control. [Details](PATCHES.md#changes-in-clawma-04) |
| Skip zero BF16 key residuals | BF16 GDN prefill | 4k +0.65%, 8k +1.08% (4 pairs) | Included in 0.4 |
| Three value slices | BF16 GDN prefill | 4k +1.95%, 8k +2.19% (4 pairs) | Included in 0.4 |
| Prefetch the next GDN chunk | BF16 GDN prefill | 4k +0.54%, 8k +0.36% (4 pairs) | Included in 0.4 |
| Half-warp GDN inverse | BF16 GDN prefill | 4k +0.39%, 8k +0.50% (4 pairs) | Included in 0.4 |
| `GGML_CUDA_GDN_SM_COUNT` | Auto, 48 to exercise the Spark schedule on a larger GPU | 112/112 GDN cases passed on RTX PRO 6000 with the override | Leave unset for serving |
| BF16 GDN prefill | Skip zero key residuals, split values, prefetch, half-warp inverse | Cumulative 4k / 8k gains vs. 0.3 of 4.30% / 3.87% in six pairs | All four in 0.4, no new serving flags. [Per-patch measurements](PATCHES.md#changes-in-clawma-04) |
| Fuse the GDN gated output norm | On top of all four GDN changes | 4k +3.60%, 8k +3.53% (4 pairs) | Included in 0.4 |
| Fuse shared-expert sigmoid, multiply and add | After the gated output norm | 4k +0.75%, 8k +0.79% (4 pairs) | Included in 0.4 |
| Read the BF16 attention gate in place | After the shared-expert fusion | 4k +1.02%, 8k +0.91% (4 pairs) | Included in 0.4 |
| Fuse BF16 RMS normalization and scaling | After the attention gate | 4k +0.78%, 8k +0.56% (4 pairs) | Included in 0.4 |
| Move the QSA query pad next to the cast | After BF16 scaling | 4k -0.05%, 8k +0.01% (4 pairs) | Prerequisite only |
| Write the fused RoPE copy into the pad | After moving the pad | 4k +0.48%, 8k +0.49% (4 pairs) | Part of the QSA patch |
| QSA padding and fusion together | Against BF16 scaling | 4k +0.61%, 8k +0.74% (4 pairs) | Included in 0.4 |
| Full prefill stack vs. 0.3 | All nine CUDA optimizations | 4k +10.75%, 8k +10.22% (6 pairs) | Included in 0.4 |

## Comparison: clawma-0.4 and HyperFlare 0.7.9

One session on the DGX Spark (GB10), 2026-12-23. Each server ran alone. The order was clawma-0.3 (single slot), HyperFlare 0.7.9 (FP4-Local, signed `gb10` core), then clawma-0.4. Both Clawma builds used Recipe B with NVFP4-HQ and the same MTP draft. HyperFlare used 70G of memory, 262,144 KV tokens and the embedding table in RAM.

Rates are tokens/s. A dash means the comparison does not apply or the test was outside the 0.3 rerun. AIPerf 0.12 ran SpeedBench coding with 10 measured requests at C=1 and 64 each at C=4 and C=16. Cold prefill divides the mean input length by median time to first token over 12 fresh prompts targeting 8,192 tokens. AgentPerf 0.4 used the default replay with exact output lengths. All 168 turns per replay succeeded.

SpeedBench uses sampled responses. Mean output length at C=1 was 1,677 tokens on 0.3, 1,555 on 0.4 and 1,529 on HyperFlare. Across the ten measured requests the Clawma servers logged 11,362 accepted drafts out of 16,220 (70.0%) and 10,278 out of 15,811 (65.0%), respectively. Dividing total decode time by generated tokens minus accepted drafts gives 28.81 and 27.56 ms per round. Fewer accepted drafts reduced the benefit of faster rounds on this run.

These are single suite runs with typical variation of 1–4%. For individual patch effects, use the [interleaved comparisons](PATCHES.md#changes-in-clawma-04). Decode varies with draft acceptance. The prefill microbenchmark runs without the server's MTP replay graph.

| Test | 0.3 | 0.4 | Change vs. 0.3 | HyperFlare 0.7.9 | 0.4 / HyperFlare |
|---|---:|---:|---:|---:|---:|
| SpeedBench C=1, per user | 110.9 | 113.0 | +1.8% | 148.7 | 76% |
| SpeedBench C=1, median TTFT (ms) | 255 | 245 | -3.9% | 77 | — |
| SpeedBench C=4, aggregate | — | 197.7 | — | 293.9 | 67% |
| SpeedBench C=16, aggregate | — | 306.5 | — | 528.8 | 58% |
| AgentPerf single, end to end | 84.5 | 86.7 | +2.6% | 102.0 | 85% |
| AgentPerf single, output | 111.4 | 113.3 | +1.7% | 118.4 | 96% |
| AgentPerf single, median TTFT (ms) | 415 | 401 | -3.2% | 176 | — |
| AgentPerf four replays, aggregate | — | 127.4 | — | 159.5 | 80% |
| Cold 8k prefill | 4,319 | 4,774 | +10.6% | 7,197 | 66% |

### Grouped NVFP4 retest on 0.4

In a separate session we ran three interleaved pairs on the same 0.4 binary, grouped on then off in each pair. Only `GGML_CUDA_NVFP4_GROUPED` changed. Recipe B kept its overlapped hyper-connection loads, dense weight cache, dense MXFP8 and grouped MXFP8. Each run used 10 SpeedBench requests, 12 cold prompts and one AgentPerf replay. All 1,008 replay turns succeeded without short outputs. Each replay generated 30,883 tokens.

The table gives means with sample relative standard deviations in parentheses. Rates are tok/s. Latencies are in ms. The change is the ratio of the two means minus one. Lower latency is better.

| Metric | Off | On | Change |
|---|---:|---:|---:|
| Cold 8k prefill | 4,578.79 (0.30%) | 4,689.57 (0.58%) | +2.42% |
| SpeedBench C=1 | 113.75 (1.19%) | 114.51 (0.38%) | +0.67% |
| SpeedBench median TTFT | 254.54 (3.05%) | 249.42 (2.60%) | -2.01% |
| AgentPerf output | 115.28 (2.66%) | 114.46 (3.16%) | -0.72% |
| AgentPerf end to end | 87.40 (1.82%) | 87.07 (2.43%) | -0.37% |
| AgentPerf median TTFT | 406.44 (1.11%) | 408.54 (0.57%) | +0.52% |
| AgentPerf ms per decode round | 29.122 (0.33%) | 29.088 (0.24%) | -0.12% |

Grouped NVFP4 won all three cold prefill pairs (+3.26%, +2.29%, +1.71%). The mean end-to-end change was smaller than the run-to-run variation. It won two replays and lost one. In the slower replay, draft acceptance fell from 83.93% to 76.88% and the server took 9,524 rounds instead of 8,971. Each round was slightly faster with grouping enabled. Across all pairs the mean prompt evaluation time fell from 82.23 to 81.65 seconds per replay. The extra generation time varied with draft acceptance. These runs give no clear evidence of a sustained decode regression.

On RTX PRO 6000, turning the flag off changed mean KLD against BF16 from 0.076114 to 0.078614, perplexity from 6.202695 to 6.172635 and top-token agreement from 89.386% to 89.215%. Keep the flag enabled for the repeatable prefill gain.

## Comparison: clawma-0.3 and HyperFlare 0.7.9

The like-for-like comparison: Recipe B as deployed with clawma-0.3 and HyperFlare 0.7.9 serving FP4-Local, through the same suite on the same Spark in one session.

| Test | Upstream llama.cpp `6a72ead81`, UD-Q4_K_XL (earlier session) | clawma-0.3, Recipe B | HyperFlare 0.7.9, FP4-Local `gb10` core | clawma-0.3 as a share of HyperFlare |
|---|---|---|---|---|
| SpeedBench C=1, per user tok/s | 91.3 | 109.0 | 150.9 | 72% |
| SpeedBench C=1, TTFT p50 | not recorded | 256 ms | 87 ms | |
| SpeedBench C=4, aggregate tok/s | 91.4 | 190.0 | 280.2 | 68% |
| SpeedBench C=16, aggregate tok/s | 218.1 | 302.7 | 503.6 | 60% |
| AgentPerf single, output tok/s | 94.9 | 106.6 | 110.8 | 96% |
| AgentPerf single, end-to-end tok/s | 67.2 | 81.0 | 95.7 | 85% |
| AgentPerf single, TTFT p50 | 446 ms | 420 ms | 244 ms | |
| AgentPerf 4 parallel replays, aggregate tok/s | 94.8 | 119.2 | 155.7 | 77% |
| Cold 8k prefill, tok/s | 2,006 | 4,240 | 7,244 | 59% |

- Clawma and HyperFlare ran back to back on 2026-12-23 through the same clients (AIPerf 0.12 SpeedBench coding, agentperf-local 0.4.0 `agentperf-default-v1` with exact output lengths, an 8,192-token cold prompt), one server at a time, single runs. Clawma ran through `run_clawma_suite2.sh` with the Recipe B flags and environment; its build included section 18, which the release drops as neutral, and not the `--cpu-moe` fix, which does not touch a fully offloaded model. HyperFlare ran `flare` 0.7.9 with NVIDIA's signed `gb10` core, `--memory-limit 70G --kv-cache-limit 262144 --embedding-table-storage ram`.
- The upstream column is the earlier measurement of the [table below](#earlier-comparison-upstream-llamacpp-clawma-01-and-hyperflare-077) (UD-Q4_K_XL, 3 MTP drafts, default sampling), not re-run in this session.
- HyperFlare leads on every measure. The largest gaps are decode under concurrency and prefill. The decode lead comes from its speculation: the `gb10` core drafts up to 7 tokens (`--mtp-draft-tokens 7` in its export flags, with the checkpoint's own MTP head) and accepts about 3.7 tokens per verify round at C=1 (from its server counters), against about 3.4 for Clawma's 3 drafts, and each round takes about 25 ms against about 32 ms for Clawma. The HyperFlare 0.7.7 numbers below, from a core exported from the community NVFP4 checkpoint, accepted 2.3 tokens per round, which is most of the difference between the two HyperFlare columns; flare 0.7.8 and 0.7.9 measured the same on the `gb10` core.

## Earlier comparison: upstream llama.cpp, clawma-0.1 and HyperFlare 0.7.7

Kept as measured. DGX Spark GB10, Qwen4-35B-A3B, single runs, default sampling. Upstream llama.cpp is master `6a72ead81` with the same MTP recipe (Q4_K_XL, 3 drafts). HyperFlare is `flare` 0.7.7 serving a core exported from the community NVFP4 checkpoint with its default MTP (up to 5 drafts) at max concurrency 16. Tools: AIPerf 0.12.0 SpeedBench coding split, agentperf-local 0.4.0 AA AgentPerf (`agentperf-default-v1`, 168 turns); see [TOOLS.md](TOOLS.md).

### Decode and concurrency

| Test | Upstream llama.cpp | clawma-0.1, Q4_K_XL | clawma-0.1, Q4_K_XL + BF16 | clawma-0.1, Recipe A (NVFP4 + BF16) | HyperFlare 0.7.7 |
|---|---|---|---|---|---|
| SpeedBench C=1, per user tok/s | 91.3 | 107.8 | 105.6 | pending | 92.3 |
| SpeedBench C=4, aggregate tok/s | 91.4 | 179.0 | 172.0 | pending | 172.6 |
| SpeedBench C=16, aggregate tok/s | 218.1 | 275.0 | 278.7 | pending | 328.2 |
| AgentPerf single, output tok/s | 94.9 | 111.6 | 111.4 | pending | 96.0 |
| AgentPerf single, end-to-end tok/s | 67.2 | 75.4 | 76.2 | pending | 84.5 |
| AgentPerf single, TTFT p50 ms | 446 | 449 | 447 | pending | 190 |
| AgentPerf 4 parallel replays, aggregate tok/s | 94.8 | 100.5 | not run | pending | 127.6 |

The Q4_K_XL + BF16 column was measured at `-ub 512` with 4 drafts, except C=16 (278.7), which is at `-ub 2048` with 3 drafts.

Recipe B on Q4_K_XL (as it was before NVFP4-HQ), with probabilistic drafts and model-card sampling: SpeedBench C=1 111.2, C=4 193.2, C=16 306.0; AgentPerf single output 111.2, end to end 81.6, TTFT p50 411 ms; 4 parallel replays 114.5; cold 8k prefill 2,969. Those numbers are at `-b 2048 -ub 2048`; the 4096 batch measured 107.0, 189.3, 308.8, 111.1, 81.9, 408 ms, 115.3 and 3,091. Where each gain comes from is in [qwen4/RESULTS.md](qwen4/RESULTS.md#where-the-gains-come-from).

With the CUDA fusions of [PATCHES.md](PATCHES.md#7-fused-hc_post-and-the-next-hc_mix-norm) sections 7 to 9 (build `clawma-0.1-hc`, same flags), measured back to back against the build without them:
- **Cold 8k prefill:** 3,075 → 3,193 tok/s (+3.8%).
- **AgentPerf single, end to end:** 82.4 for both.
- **SpeedBench C=1:** 107.0 → 107.8 per user.
- **SpeedBench C=4:** 195.5 → 193.0.
- **SpeedBench C=16:** 312.4 → 311.4.
- **AgentPerf, 4 parallel replays:** 116.6, against 115.3 earlier.

C=16 varies widely between runs: one run of the new build gave 259.5, and the back-to-back rerun gave 311.4. A `llama-bench` sweep of 16 to 256 tokens showed no slowdown at decode batch sizes.

Adding section 10 (dense cuBLAS, build `clawma-0.1-hc2`, deployed), measured back to back against `clawma-0.1-hc`:
- **Cold 8k prefill:** 3,170 → 3,313 tok/s (+4.5%).
- **AgentPerf single, end to end:** 80.9 → 82.9.
- **SpeedBench C=1:** 110.5 → 110.8 per user.

Against the build of the morning (3,075), 8k server prefill is up 7.7%.

NVFP4-HQ weights (sections 7 to 10, `clawma-0.1-hc2`) replaced Q4_K_XL in the service: cold 8k prefill 3,313 -> 3,477 (+5%), AgentPerf single 82.9 -> 81.0 end to end, 4 parallel replays 116.6 -> 118.9, SpeedBench C=1 109.1, C=4 192.0, C=16 305.5 (all within noise). Mean KLD against BF16 rises from 0.036 to 0.064 (accepted).

Adding section 11 (grouped NVFP4 expert GEMM, build `clawma-0.1-grp` with `GGML_CUDA_NVFP4_GROUPED=1`, deployed), measured back to back against `clawma-0.1-hc2` on NVFP4-HQ:
- **Cold 8k prefill:** 3,484 -> 3,547 tok/s (+1.8%).
- **AgentPerf single, end to end:** 80.7 -> 79.9 (noise).
- **SpeedBench C=1:** 108.5 -> 108.2 per user.

Sections 12 to 19 were measured the same way (section 18 was then dropped after an interleaved A/B), each back to back against the build before it; the cold prefill steps are in the next table and the decode and agent numbers in [PATCHES.md](PATCHES.md#summary) and [RELEASE.md](RELEASE.md#performance).

### Cold prefill

8,192-token prompt, concurrency 1, through the server (prompt length divided by TTFT p50):

| Configuration | tok/s | Share of HyperFlare 0.7.9 |
|---|---|---|
| Upstream llama.cpp, Q4_K_XL | 2,006 | 28% |
| clawma-0.1, Q4_K_XL, default batch | 2,098 | 29% |
| clawma-0.1, Q4_K_XL, `-ub 2048` | 2,371 | 33% |
| clawma-0.1, Q4_K_XL + BF16, `-ub 2048` | 2,907 | 40% |
| clawma-0.1, Q4_K_XL + BF16, `-ub 4096` | 3,097 | 43% |
| clawma-0.1-hc, Recipe B with the CUDA fusions (sections 7 to 9 of [PATCHES.md](PATCHES.md)) | 3,193 | 44% |
| clawma-0.1-hc2, Recipe B with sections 7 to 10 | 3,313 | 46% |
| clawma-0.1, NVFP4, `-ub 2048` | 1,776 | 25% |
| clawma-0.1, Recipe A (NVFP4 + BF16, `-ub 2048`) | 3,406 | 47% |
| clawma-0.1-hc2, Recipe B on NVFP4-HQ (back to back with the next row) | 3,484 | 48% |
| clawma-0.1-grp, Recipe B on NVFP4-HQ with section 11 | 3,547 | 49% |
| clawma-0.1-grp, rerun back to back with the next row | 3,524 | 49% |
| clawma-0.2-hc3, sections 12 and 13 (`GGML_CUDA_DENSE_WEIGHT_CACHE=1`) | 3,647 | 51% |
| clawma-0.2-hc3, rerun back to back with the next row | 3,655 | 51% |
| clawma-0.2-hc5, section 14 | 3,771 | 52% |
| clawma-0.2-hc5, rerun back to back with the next row | 3,759 | 52% |
| clawma-0.2-hc5 + `GGML_CUDA_DENSE_MXFP8=1` (section 15) | 3,926 | 55% |
| clawma-0.2-mx, rerun back to back with the next row | 3,913 | 54% |
| clawma-0.2-gmx, sections 16 and 17 (`GGML_CUDA_MXFP8_GROUPED=1`) | 4,152 | 58% |
| clawma-0.2-gmx + section 18, back to back with the next row | 4,078 | 57% |
| **+ section 19 (clawma-0.3; measured with section 18, which the release drops as neutral)** | **4,359** | **61%** |
| clawma-0.3, matched session with HyperFlare 0.7.9 (7,244 that day) | 4,240 | 59% |
| HyperFlare 0.7.7, core exported from the community NVFP4 checkpoint | 6,829 | 95% |
| HyperFlare 0.7.9, FP4-Local (TTFT p50 1,141 ms on 8,214 tokens) | 7,197 | 100% |

### Accuracy

wikitext-2 test, 12 x 2,048 tokens, KL divergence against a Q8_0 reference (noise floor 0.0195: same Q8_0 weights, only `-ub` changed):

| Weights / activations | Mean KLD | Same top token | Perplexity vs Q8_0 |
|---|---|---|---|
| UD-Q4_K_XL | 0.0384 | 92.4% | +0.05% +/- 0.31% |
| UD-Q4_K_M | 0.0400 | 92.4% | |
| UD-IQ4_XS | 0.0553 | 90.6% | |
| NVFP4 (NVIDIA, converted) | 0.0870 | 88.2% | +1.5% +/- 0.5% |
| NVFP4 + BF16 (Recipe A) | pending | pending | pending |

Against the BF16 reference instead ([qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2)): UD-Q4_K_XL 0.0384, NVFP4-HQ 0.0660, Recipe A 0.0854; Recipe B as deployed with clawma-0.3 0.0781 ([RELEASE.md](RELEASE.md#accuracy)).

Against stock master on Q4_K_XL (20 x 2,048 tokens): the stack without BF16 gives PPL ratio 1.00069 +/- 0.00025 and mean KLD about 0; with `--act-type bf16`, PPL ratio 0.9987 +/- 0.0018 and mean KLD 0.0202 (1.09x the noise floor), heavier tails (99.9th percentile 0.73, max 4.55).

## Caveats

- Single runs; run-to-run noise is 1 to 4%. Treat differences under about 5% as noise.
- In the earlier comparison, HyperFlare runs NVFP4 weights from the community checkpoint and the llama.cpp numbers use Q4_K_XL unless marked.
- HyperFlare's default MTP uses up to 5 drafts and llama.cpp uses 3; llama.cpp measured flat from 3 to 6.
- The draft vocabulary list was partly built from SpeedBench coding prompts, so the SpeedBench single-request gain is partly workload-specific. AgentPerf traffic was not in the corpus.
- Upstream numbers are from master `6a72ead81` (2026-12-20); clawma-0.1 is on `06a0bf671` (2026-12-22).
