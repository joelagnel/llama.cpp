#!/bin/bash
# Nsight Systems capture of a server under a fixed workload (30 s of steady state).
# usage: run_profile.sh LABEL WORKLOAD -- <server command...>
#   WORKLOAD = prefill  : cold 8192-token prompts, 16 output tokens, concurrency 1 (TTFT is about the prefill time)
#              c4 | c16 : SpeedBench coding at concurrency 4 / 16 (64 requests)
# Example (stock llama-server at concurrency 16):
#   run_profile.sh llama-c16 c16 -- env LD_LIBRARY_PATH=$BIN:$CLAWMA_CUDA_LIB $BIN/llama-server -m $CLAWMA_MODEL -md $CLAWMA_MTP \
#       --spec-type draft-mtp --spec-draft-n-max 3 -np 16 -c 262144 --alias m --host 127.0.0.1 --port $CLAWMA_PORT
# For per-op attribution of llama.cpp prefill add GGML_CUDA_NVTX=1 and GGML_CUDA_DISABLE_GRAPHS=1 to the server environment
# (the NVTX ranges label every graph node; graphs must be off so every kernel lies inside a range).
# Output: $CLAWMA_OUT/profile/LABEL/LABEL.nsys-rep. Stop other GPU users first and hold the GPU lock; do not time anything else meanwhile.
# Notes: Nsight CPU sampling is not supported on the GB10 machine used for this study. Node-level CUDA-graph traces can overstate gap and sync
# time when programmatic dependent launch is used; do not read decode idle fractions from them without a graph-level trace.
LABEL=$1; WORKLOAD=$2; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../bench/env.sh"
D=$CLAWMA_OUT/profile/$LABEL; mkdir -p "$D"
PORT=$CLAWMA_PORT
SESS=clawma-$LABEL
UNIT=clawma-profile-server
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
cleanup() { systemctl --user stop $UNIT.service 2>/dev/null; nsys shutdown --session=$SESS >/dev/null 2>&1; for u in $CLAWMA_PAUSE_UNITS; do systemctl --user start "$u"; done; }
trap cleanup EXIT
for u in $CLAWMA_PAUSE_UNITS; do systemctl --user stop "$u"; done
sleep 8
nsys shutdown --session=$SESS >/dev/null 2>&1
# nsys launch does not accept --sample; the sampling option belongs to "nsys start"
systemd-run --user --unit=$UNIT -p RuntimeMaxSec=3000 -p StandardOutput=append:$D/server.log -p StandardError=append:$D/server.log -- \
  nsys launch --session-new=$SESS --trace=cuda,nvtx,osrt --cuda-graph-trace=node -- "$@" >/dev/null 2>&1
t0=$(date +%s)
until curl -sf --max-time 3 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1; do
  [ $(( $(date +%s) - t0 )) -gt 1200 ] && { echo "[profile/$LABEL] server not healthy"; exit 4; }
  systemctl --user is-active --quiet $UNIT.service || { echo "[profile/$LABEL] server exited"; tail -8 "$D/server.log"; exit 5; }
  sleep 3
done
case $WORKLOAD in
  prefill) WL=(--isl 8192 --isl-stddev 0 --osl 16 --osl-stddev 0 --concurrency 1 --request-count 100 --warmup-request-count 2 --random-seed 7); DELAY=20; LEN=12 ;;
  c4)  WL=(--custom-dataset-type speed_bench_coding --input-file "$CLAWMA_SPEED_DATA" --concurrency 4 --osl 4096 --request-count 40 --warmup-request-count 4 --random-seed 42); DELAY=60; LEN=30 ;;
  c16) WL=(--custom-dataset-type speed_bench_coding --input-file "$CLAWMA_SPEED_DATA" --concurrency 16 --osl 4096 --request-count 64 --warmup-request-count 4 --random-seed 42); DELAY=90; LEN=30 ;;
  *) echo "unknown workload $WORKLOAD"; exit 1 ;;
esac
timeout 900 "$CLAWMA_AIPERF" profile --model m --endpoint-type chat --streaming --use-server-token-count --url http://127.0.0.1:$PORT \
  "${WL[@]}" --tokenizer-trust-remote-code --tokenizer "$CLAWMA_TOKENIZER" --output-artifact-dir "$D/aiperf" > "$D/client.log" 2>&1 &
cl=$!
sleep $DELAY
nsys start --session=$SESS --sample=process-tree --output="$D/$LABEL" --force-overwrite=true > "$D/start.log" 2>&1
sleep $LEN
nsys stop --session=$SESS > "$D/stop.log" 2>&1
wait $cl
ls -la "$D/$LABEL.nsys-rep"
echo "[profile/$LABEL] done; analyze with: prof_sum.py (kernel counts, GPU busy, gaps) or attr_analyze.py (per-op attribution with NVTX)"
