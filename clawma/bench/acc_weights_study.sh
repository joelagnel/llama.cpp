#!/bin/bash
# Weight-format accuracy study: perplexity + KL divergence of several GGUFs against a Q8_0 reference of the same model,
# using one llama-perplexity build (wikitext-2 test, 20 x 2048 tokens, -b 2048 -ub 2048).
# usage: acc_weights_study.sh BIN_DIR NAME=PATH [NAME=PATH ...]
#   The first NAME=PATH must be the reference model (Q8_0, first shard); the rest are compared against it.
#   A noise-floor control (the reference model run with -ub 1024) is added automatically.
# Rows already computed are skipped unless FORCE=1. Output: $CLAWMA_OUT/accuracy/weights/ and weights-table.md
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
BIN=$1; shift
OUT=$CLAWMA_OUT/accuracy/weights; mkdir -p "$OUT"
REF=$CLAWMA_DATA/ref-q8.kld
CHUNKS=${CHUNKS:-20}
[ -x "$BIN/llama-perplexity" ] || { echo "[accw] ABORT: no llama-perplexity in $BIN"; exit 2; }
run() {  # NAME MODEL_FIRST_SHARD MODE(ref|cmp)
  local name=$1 model=$2 mode=$3
  [ -f "$model" ] || { echo "[accw/$name] skip: $model missing"; return; }
  [ -s "$OUT/$name.row" ] && [ -z "$FORCE" ] && { echo "[accw/$name] already done"; cat "$OUT/$name.row"; return; }
  local flags="--kl-divergence-base $REF"; [ $mode = cmp ] && flags="$flags --kl-divergence"
  [ $mode = cmp ] && [ ! -f "$REF" ] && { echo "[accw/$name] skip: reference missing"; return; }
  echo "[accw/$name] start $(date +%T)"
  LD_LIBRARY_PATH=$BIN:$CLAWMA_CUDA_LIB timeout 1500 "$BIN/llama-perplexity" -m "$model" -f "$CLAWMA_TEXT" -c 2048 -b 2048 -ub 2048 \
    --chunks $CHUNKS -ngl 99 $flags $EXTRA > "$OUT/$name.txt" 2>&1
  echo "[accw/$name] rc=$? $(date +%T)"
  python3 - "$OUT/$name.txt" "$name" "$model" <<'EOF'
import os, re, sys
txt = open(sys.argv[1]).read(); name = sys.argv[2]; model = sys.argv[3]
g = lambda p: (re.search(p, txt).group(1) if re.search(p, txt) else "n/a")
d = os.path.dirname(model); stem = os.path.basename(model).split("-0000")[0]
size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".gguf") and stem in f) / 2**30 if "-0000" in model else os.path.getsize(model) / 2**30
row = "| %s | %.1f | %s +/- %s | %s | %s | %s | %s |" % (name, size, g(r"Final estimate: PPL = ([0-9.]+)"), g(r"Final estimate: PPL = [0-9.]+ \+/- ([0-9.]+)"),
      g(r"Mean\s+KLD:\s+([0-9.eE+-]+)"), g(r"99\.9% KLD:\s+([0-9.eE+-]+)"), g(r"Same top p:\s+([0-9.]+)"), g(r"RMS Δp\s*:\s+([0-9.]+)"))
open(sys.argv[1].replace(".txt", ".row"), "w").write(row + "\n"); print(row)
EOF
}
first=1
for spec in "$@"; do
  name=${spec%%=*}; path=${spec#*=}
  if [ $first = 1 ]; then
    run "ref-$name" "$path" ref
    EXTRA="-ub 1024" run "noise-floor-$name-ub1024" "$path" cmp
    EXTRA=""
    first=0
  else
    run "$name" "$path" cmp
  fi
done
{ echo "| Weights | Size GiB | PPL | mean KLD vs reference | 99.9% KLD | same top token % | RMS dp % |"; echo "|---|---|---|---|---|---|---|"; cat "$OUT"/*.row; } > "$OUT/weights-table.md"
cat "$OUT/weights-table.md"
