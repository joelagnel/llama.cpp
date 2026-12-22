#!/bin/bash
# Clawma.cpp benchmark suite for one build.
# usage: run_suite.sh LABEL BIN_DIR "ENV=1 ENV2=1" "extra server flags"
# Default sampling (nothing is forced). Model: $CLAWMA_MODEL with the MTP head $CLAWMA_MTP, --spec-type draft-mtp --spec-draft-n-max 3.
#   P1 server -np 1 -c 65536     : SpeedBench coding C=1 (10 requests, 3 warmups), AgentPerf single replay (exact output), cold 8192-token prefill
#   P2 server -np 16 -c 262144   : SpeedBench coding C=4 and C=16 (64 requests, 4 warmups each)
#   P3 server -np 4 -c 262144    : AgentPerf, 4 parallel replays (separate processes, own cache namespaces)
# Stops $CLAWMA_PAUSE_UNITS (systemd user units that hold GPU memory) and restarts them on exit.
# Output: $CLAWMA_OUT/clawma/LABEL/ (raw tool output, summary.md, summary.json). Takes roughly one hour.
LABEL=$1; BIN=$2; ENVS=$3; FLAGS=$4
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
CTK='{"preserve_thinking": true}'
R=$CLAWMA_OUT/clawma/$LABEL; mkdir -p "$R"
PORT=$CLAWMA_PORT
UNIT=clawma-bench-server
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
echo "[clawma/$LABEL] bin=$BIN envs='$ENVS' flags='$FLAGS'" | tee "$R/config.txt"
[ -x "$BIN/llama-server" ] || { echo "[clawma/$LABEL] ABORT: no llama-server in $BIN"; exit 2; }

restore() {
  systemctl --user stop $UNIT.service 2>/dev/null
  for u in $CLAWMA_PAUSE_UNITS; do systemctl --user start "$u"; done
  echo "[clawma/$LABEL] restored paused units $(date +%T)"
}
trap restore EXIT
trap "exit 1" TERM INT HUP
for u in $CLAWMA_PAUSE_UNITS; do systemctl --user stop "$u"; done
sleep 8
echo "[clawma/$LABEL] START $(date +%T)"

start_server() {  # slot flags
  : > "$R/server.log"
  systemctl --user reset-failed $UNIT.service 2>/dev/null
  systemd-run --user --unit=$UNIT -p RuntimeMaxSec=5400 -p StandardOutput=append:$R/server.log -p StandardError=append:$R/server.log -- \
    env $ENVS LD_LIBRARY_PATH=$BIN:$CLAWMA_CUDA_LIB $BIN/llama-server -m "$CLAWMA_MODEL" -md "$CLAWMA_MTP" --chat-template-kwargs "$CTK" \
    --spec-type draft-mtp --spec-draft-n-max 3 $1 $FLAGS --alias m --host 127.0.0.1 --port $PORT >/dev/null 2>&1
  local t0=$(date +%s)
  until curl -sf --max-time 3 http://127.0.0.1:$PORT/v1/models >/dev/null 2>&1; do
    [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "[clawma/$LABEL] server not healthy"; tail -5 "$R/server.log"; return 1; }
    systemctl --user is-active --quiet $UNIT.service || { echo "[clawma/$LABEL] server exited"; tail -12 "$R/server.log"; return 1; }
    sleep 3
  done
  echo "[clawma/$LABEL] server healthy after $(( $(date +%s) - t0 ))s ($1)"
}
stop_server() { systemctl --user stop $UNIT.service 2>/dev/null; systemctl --user reset-failed $UNIT.service 2>/dev/null; sleep 8; }
speed() {  # name concurrency requests warmups
  timeout --kill-after=15s 1800s "$CLAWMA_AIPERF" profile --model m --endpoint-type chat --streaming --use-server-token-count \
    --url http://127.0.0.1:$PORT --custom-dataset-type speed_bench_coding --input-file "$CLAWMA_SPEED_DATA" \
    --concurrency $2 --osl 4096 --request-count $3 --warmup-request-count $4 \
    --tokenizer-trust-remote-code --tokenizer "$CLAWMA_TOKENIZER" --random-seed 42 --output-artifact-dir "$R/$1" > "$R/$1.log" 2>&1
  echo "[clawma/$LABEL] $1 rc=$? $(date +%T)"
}

# P1
if start_server "-np 1 -c 65536"; then
  speed speedbench-c1 1 10 3
  timeout --kill-after=15s 3000s "$CLAWMA_AGENTPERF" run --replay agentperf-default-v1 --base-url http://127.0.0.1:$PORT/v1 --model m \
    --output-dir "$R/agentperf-single" --output-token-policy exact --tool-choice none --tool-mode none \
    --cache-namespace clawma-$LABEL-s --timeout-seconds 300 --no-progress > "$R/agentperf-single.log" 2>&1
  echo "[clawma/$LABEL] agentperf-single rc=$? $(date +%T)"
  timeout --kill-after=15s 600s "$CLAWMA_AIPERF" profile --model m --endpoint-type chat --streaming --use-server-token-count --url http://127.0.0.1:$PORT \
    --isl 8192 --isl-stddev 0 --osl 16 --osl-stddev 0 --concurrency 1 --request-count 12 --warmup-request-count 2 \
    --tokenizer-trust-remote-code --tokenizer "$CLAWMA_TOKENIZER" --random-seed 7 --output-artifact-dir "$R/prefill" > "$R/prefill.log" 2>&1
  echo "[clawma/$LABEL] prefill rc=$? $(date +%T)"
fi
stop_server
# P2
if start_server "-np 16 -c 262144"; then
  speed speedbench-c4 4 64 4
  speed speedbench-c16 16 64 4
fi
stop_server
# P3
if start_server "-np 4 -c 262144"; then
  s=$(date +%s.%N)
  for k in 1 2 3 4; do
    timeout --kill-after=15s 3300s "$CLAWMA_AGENTPERF" run --replay agentperf-default-v1 --base-url http://127.0.0.1:$PORT/v1 --model m \
      --output-dir "$R/agentperf-n4-$k" --output-token-policy exact --tool-choice none --tool-mode none \
      --cache-namespace clawma-$LABEL-n$k --timeout-seconds 600 --no-progress > "$R/agentperf-n4-$k.log" 2>&1 &
  done
  wait
  echo "$(echo "$(date +%s.%N) - $s" | bc)" > "$R/agentperf-n4-wall"
  echo "[clawma/$LABEL] agentperf-n4 wall=$(cat "$R/agentperf-n4-wall")s $(date +%T)"
fi
stop_server
python3 "$HERE/summary.py" "$LABEL" > "$R/summary.md" 2>&1
echo "[clawma/$LABEL] DONE $(date +%T)"; cat "$R/summary.md"
