# Qwen4-35B-A3B checkpoints

Every Qwen4-35B-A3B checkpoint used, measured or considered for clawma-0.1 to clawma-0.4: the original safetensors, the ModelOpt and other NVFP4 releases, and the GGUFs. Sizes and dates are from the Hugging Face API on 2026-12-22. All repositories listed are Apache-2.0.

## Table of Contents

- [Original weights](#original-weights)
- [ModelOpt and other NVFP4 safetensors releases](#modelopt-and-other-nvfp4-safetensors-releases)
- [GGUF releases](#gguf-releases)
  - [Targets](#targets)
  - [Draft heads](#draft-heads)
  - [NVFP4 GGUFs](#nvfp4-ggufs)
- [Local conversions (not published)](#local-conversions-not-published)
- [Accuracy of the formats measured](#accuracy-of-the-formats-measured)
- [Which file each engine used](#which-file-each-engine-used)

## Original weights

| Repository | Format | Size | Updated | Use here |
|---|---|---|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | safetensors, BF16 | 105.8 GiB | 2026-12-08 | Source of every quantization below. Not run directly (too large next to the other services on the Spark). |

## ModelOpt and other NVFP4 safetensors releases

| Repository | Producer | Size | Updated | Use here |
|---|---|---|---|---|
| [nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) | NVIDIA ModelOpt (`hf_quant_config.json`: producer `modelopt`, `quant_algo` `MIXED_PRECISION`, no KV-cache quantization) | 43.7 GiB | 2026-12-17 | Converted to GGUF for llama.cpp (Recipe A in [RECIPES.md](RECIPES.md)). Attention and dense layers stay BF16. |
| [local-inference-lab/Qwen4-35B-A3B-NVFP4](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4) | community, ModelOpt-style `hf_quant_config.json` | 32.0 GiB | 2026-12-11 | The checkpoint HyperFlare's core was exported from. llama.cpp cannot convert it: its PLE n-gram tables are NVFP4 without `weight_scale_2`. |
| [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | ModelOpt-style `hf_quant_config.json` | 43.7 GiB | 2026-12-07 | Only its tokenizer files are used, as the tokenizer AIPerf counts tokens with. |
| [RedHatAI/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-NVFP4) | compressed-tensors (no `hf_quant_config.json`) | 41.6 GiB | 2026-12-22 | Not used yet. |
| [Avifenesh/Qwen4-35B-A3B-Tether](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether) | draft model for Tether speculation | 1.0 GiB | 2026-12-12 | Draft for the HyperFlare Tether recipe in [BASELINE.md](BASELINE.md). |

## GGUF releases

### Targets

From [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (updated 2026-12-09). Each target is two shards; pass the first to `-m`.

| File | Size | Use here |
|---|---|---|
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` | 33.7 GiB | Most accurate target (Recipe B on Q4_K_XL). The target of every benchmark number before NVFP4-HQ, unless marked. |
| `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` | 32.7 GiB | Accuracy comparison only. |
| `UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf` | 29.8 GiB | Accuracy comparison only. |
| `Q8_0/Qwen4-35B-A3B-Q8_0-0000{1,2}-of-00002.gguf` | 55.9 GiB | Reference for KL divergence. |

[ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (updated 2026-12-13) also publishes GGUFs of this model; not used here. Neither ggml-org nor Unsloth publishes an NVFP4 GGUF.

### Draft heads

From the `MTP/` folder of [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):

| File | Size | Use here |
|---|---|---|
| `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` | 1.5 GiB | MTP draft head for every llama.cpp number (`-md`, `--spec-type draft-mtp`). |
| `MTP/mtp-Qwen4-35B-A3B-{Q5_K,Q6_K,Q8_0,BF16}.gguf` | 1.6 to 3.5 GiB | Alternatives; not measured. |
| `MTP/dflash-Qwen4-35B-A3B-{Q4_K_M,Q8_0}.gguf` | 0.2 / 0.4 GiB | DFlash2 draft; the Q4_K_M file was measured and lost to MTP ([DEADENDS.md](DEADENDS.md)). |

[SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF](https://huggingface.co/SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF) is another DFlash2 draft release; not used.

### NVFP4 GGUFs

No official NVFP4 GGUF exists. The community GGUF that Recipe B runs since clawma-0.2:

| Repository | File | Size | Use here |
|---|---|---|---|
| [michaelw9999/Qwen4-35B-A3B-NVFP4-GGUF](https://huggingface.co/michaelw9999/Qwen4-35B-A3B-NVFP4-GGUF) | `Qwen4-35B-A3B-NVFP4-HQ.gguf` (`hf download michaelw9999/Qwen4-35B-A3B-NVFP4-GGUF Qwen4-35B-A3B-NVFP4-HQ.gguf`) | 35.4 GiB (37,962,053,024 bytes) | Recipe B target, deployed. NVFP4 expert gate/up weights, Q8_0 or Q6_K expert down and dense weights. Accuracy against BF16 in [qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2). |

Community conversions of NVIDIA's ModelOpt checkpoint (not downloaded or measured here):

| Repository | File | Size | Updated |
|---|---|---|---|
| [axiomofmind/Qwen4-35B-A3B-NVIDIA-NVFP4-GGUF](https://huggingface.co/axiomofmind/Qwen4-35B-A3B-NVIDIA-NVFP4-GGUF) | `Qwen4-35B-A3B-NVIDIA-NVFP4-W4A4.gguf` (+ `mtp-Qwen4-35B-A3B-Q8_0.gguf`) | 41.3 GiB | 2026-12-16 |
| [prithivMLmods/nvidia-Qwen4-35B-NVFP4-GGUF](https://huggingface.co/prithivMLmods/nvidia-Qwen4-35B-NVFP4-GGUF) | `nvidia-Qwen4-35B.NVFP4.gguf` | 42.9 GiB | 2026-12-16 |

The axiomofmind file is the same size as our own conversion (41.3 GiB) and is likely equivalent; that is not verified. About two dozen further NVFP4 GGUFs on Hugging Face come from other checkpoints (community quantizations, fine-tunes, abliterated models) and are out of scope.

## Local conversions (not published)

| File | Made from | Size | Notes |
|---|---|---|---|
| `Qwen4-35B-A3B-NVFP4-nvidia.gguf` | nvidia/Qwen4-35B-A3B-NVFP4, `convert_hf_to_gguf.py --outtype auto --no-mtp` | 41.3 GiB | NVFP4 experts, BF16 attention and dense layers. Steps in [RECIPES.md](RECIPES.md). |
| `Qwen4-35B-A3B-NVFP4exp-Q8dense.gguf` | NVFP4 experts + Q8_0 dense layers | 38.8 GiB | Hybrid experiment, accuracy only. |
| `Qwen4-35B-A3B-NVFP4exp-Q4Kdense.gguf` | NVFP4 experts + Q4_K dense layers | 38.0 GiB | Hybrid experiment, accuracy only. |

Both hybrids are still large because of a 19 GiB embedding lookup table, and they lack the fused attention tensors of the Unsloth GGUFs.

## Accuracy of the formats measured

wikitext-2 test, 12 x 2,048 tokens, against the Q8_0 reference, stock llama.cpp, F32 activations. Noise floor (Q8_0 with only `-ub` changed): mean KLD 0.0195.

| Weights | Size | Mean KLD | Same top token | Perplexity vs Q8_0 |
|---|---|---|---|---|
| UD-Q4_K_XL | 33.7 GiB | 0.0384 | 92.4% | +0.05% +/- 0.31% |
| UD-Q4_K_M | 32.7 GiB | 0.0400 | 92.4% | |
| UD-IQ4_XS | 29.8 GiB | 0.0553 | 90.6% | |
| NVFP4 experts + Q8_0 dense | 38.8 GiB | 0.0827 | 88.9% | |
| NVFP4 (nvidia, converted) | 41.3 GiB | 0.0870 | 88.2% | +1.5% +/- 0.5% |
| NVFP4 experts + Q4_K dense | 38.0 GiB | 0.1010 | 87.4% | |

The reference is Q8_0, not BF16, and the text is one English corpus; see [RECIPES.md](RECIPES.md#accuracy) for what this does and does not show. NVFP4-HQ was measured later, against BF16 only: mean KLD 0.0660 in the first weights comparison, 0.0781 with the clawma-0.3 configuration ([qwen4/RESULTS.md](qwen4/RESULTS.md#accuracy-against-bf16-wikitext-2), [RELEASE.md](RELEASE.md#accuracy)).

## Which file each engine used

| Engine | Target | Draft |
|---|---|---|
| llama.cpp (upstream, day 0, clawma-0.1) | `UD-Q4_K_XL` (Recipe B); `NVFP4-nvidia` GGUF (Recipe A) | `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` |
| clawma-0.2, clawma-0.3, clawma-0.4 | `Qwen4-35B-A3B-NVFP4-HQ.gguf` (Recipe B); `UD-Q4_K_XL` for the most accurate setup | `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` |
| HyperFlare | core exported from local-inference-lab/Qwen4-35B-A3B-NVFP4 | built-in MTP (up to 5 drafts); Tether recipe: Avifenesh/Qwen4-35B-A3B-Tether |
| vLLM (reference runs) | an NVFP4 safetensors checkpoint | MTP |
