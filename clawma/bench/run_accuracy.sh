#!/bin/bash
# Clawma accuracy check for one build: perplexity + KL divergence against a reference run (usually stock master, same model).
# usage: run_accuracy.sh LABEL BIN_DIR "ENV=1 ..." "extra llama-perplexity flags"
# LABEL=base-master creates the reference ($CLAWMA_DATA/base-master.kld). Any other label is compared against it.
# Corpus: $CLAWMA_TEXT (wikitext-2 test), 20 chunks of 2048 tokens, -b 2048 -ub 2048 (exercises the large-ubatch prefill kernels).
# Output: $CLAWMA_OUT/accuracy/LABEL.txt (raw) and LABEL.md (a block for the commit message).
# Needs llama-perplexity in BIN_DIR (cmake --build build --target llama-perplexity).
# Disk note: the study's reference file for 20 x 2048 tokens was 161,581,940 bytes.
LABEL=$1; BIN=$2; ENVS=$3; FLAGS=$4
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
BASE=$CLAWMA_DATA/base-master.kld
OUT=$CLAWMA_OUT/accuracy; mkdir -p "$OUT"
[ -x "$BIN/llama-perplexity" ] || { echo "[acc/$LABEL] ABORT: no llama-perplexity in $BIN"; exit 2; }
if [ "$LABEL" = "base-master" ]; then MODE="--kl-divergence-base $BASE"; else
  [ -f "$BASE" ] || { echo "[acc/$LABEL] ABORT: reference $BASE missing (run with LABEL=base-master on stock master first)"; exit 3; }
  MODE="--kl-divergence-base $BASE --kl-divergence"
fi
env $ENVS LD_LIBRARY_PATH=$BIN:$CLAWMA_CUDA_LIB timeout 1500 "$BIN/llama-perplexity" -m "$CLAWMA_MODEL" -f "$CLAWMA_TEXT" \
  -c 2048 -b 2048 -ub 2048 --chunks 20 -ngl 99 $MODE $FLAGS > "$OUT/$LABEL.txt" 2>&1
echo "[acc/$LABEL] rc=$?"
python3 - "$OUT/$LABEL.txt" "$LABEL" <<'EOF'
import re, sys
txt = open(sys.argv[1]).read(); label = sys.argv[2]
def grab(pat):
    m = re.search(pat, txt)
    return m.group(1) if m else "n/a"
ppl = grab(r"Final estimate: PPL = ([0-9.]+)")
ppl_err = grab(r"Final estimate: PPL = [0-9.]+ \+/- ([0-9.]+)")
mean = grab(r"Mean\s+KLD:\s+([0-9.eE+-]+)")
mx = grab(r"Maximum KLD:\s+([0-9.eE+-]+)")
p999 = grab(r"99\.9% KLD:\s+([0-9.eE+-]+)")
rms = grab(r"RMS Δp\s*:\s+([0-9.]+)")
top = grab(r"Same top p:\s+([0-9.]+)")
blk = (f"Accuracy (vs the stock-master reference, wikitext-2 test, 20 x 2048 tokens, label {label}): "
       f"PPL {ppl} +/- {ppl_err}; mean KLD {mean}; 99.9th-percentile KLD {p999}; max KLD {mx}; RMS dp {rms}%; same top token {top}%")
open(sys.argv[1].replace(".txt", ".md"), "w").write(blk + "\n")
print(blk)
EOF
