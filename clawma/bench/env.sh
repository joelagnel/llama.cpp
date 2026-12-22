#!/bin/bash
# Defaults for every CLAWMA_* variable used by bench/ and profile/. Source this file, after editing, before running the scripts.
export CLAWMA_HOME=${CLAWMA_HOME:-$HOME/clawma}
export CLAWMA_OUT=${CLAWMA_OUT:-$CLAWMA_HOME/results}
export CLAWMA_DATA=${CLAWMA_DATA:-$CLAWMA_HOME/data}
export CLAWMA_MODEL=${CLAWMA_MODEL:-$HOME/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
export CLAWMA_MTP=${CLAWMA_MTP:-$HOME/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Q4_K.gguf}
export CLAWMA_AIPERF=${CLAWMA_AIPERF:-aiperf}
export CLAWMA_AGENTPERF=${CLAWMA_AGENTPERF:-agentperf-local}
export CLAWMA_SPEED_DATA=${CLAWMA_SPEED_DATA:-$CLAWMA_DATA/speed-coding-prepared/qualitative-coding.jsonl}
export CLAWMA_TOKENIZER=${CLAWMA_TOKENIZER:-$CLAWMA_DATA/tokenizer-compat}
export CLAWMA_TEXT=${CLAWMA_TEXT:-$CLAWMA_DATA/wiki.test.raw}
export CLAWMA_CUDA_LIB=${CLAWMA_CUDA_LIB:-/usr/local/cuda/lib64}
export CLAWMA_PAUSE_UNITS=${CLAWMA_PAUSE_UNITS:-}
export CLAWMA_PORT=${CLAWMA_PORT:-31100}
mkdir -p "$CLAWMA_OUT" "$CLAWMA_DATA"
