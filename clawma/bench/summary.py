#!/usr/bin/env python3
"""Summarize a Clawma.cpp suite run ($CLAWMA_OUT/clawma/LABEL) as a markdown block (stdout) and summary.json (machine-readable)."""
import json
import os
import sys

label = sys.argv[1]
OUT = os.environ.get("CLAWMA_OUT", os.path.expanduser("~/clawma/results"))
R = f"{OUT}/clawma/{label}"
out = {"label": label}


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def speed(name):
    j = load(f"{R}/{name}/profile_export_aiperf.json")
    if not j:
        return None
    return {"agg_tok_s": j["output_token_throughput"]["avg"], "per_user_tok_s": j["output_token_throughput_per_user"]["avg"],
            "ttft_p50_ms": j["time_to_first_token"]["p50"], "ttft_p99_ms": j["time_to_first_token"]["p99"],
            "out_len": j["output_sequence_length"]["avg"]}


for c in ("c1", "c4", "c16"):
    out[f"speedbench_{c}"] = speed(f"speedbench-{c}")

j = load(f"{R}/agentperf-single/summary.json")
if j:
    L = j["latency_distributions_ms"]
    out["agentperf_single"] = {"out_tok_s": j["output_tokens_per_second"], "e2e_tok_s": j["end_to_end_output_tokens_per_second"],
                               "ttft_p50_ms": L["time_to_first_token"]["p50"], "e2e_p95_ms": L["e2e"]["p95"],
                               "replay_s": j["totals"]["total_agentic_replay_ms"] / 1000, "failed_turns": j["totals"]["failed_turns"]}
else:
    out["agentperf_single"] = None

try:
    wall = float(open(f"{R}/agentperf-n4-wall").read())
    tot = fails = 0
    for k in range(1, 5):
        s = json.load(open(f"{R}/agentperf-n4-{k}/summary.json"))
        tot += s["totals"]["total_server_output_tokens"]
        fails += s["totals"]["failed_turns"]
    out["agentperf_n4"] = {"agg_tok_s": tot / wall, "wall_s": wall, "failed_turns": fails}
except Exception:
    out["agentperf_n4"] = None

p = load(f"{R}/prefill/profile_export_aiperf.json")
if p:
    isl, t = p["input_sequence_length"]["avg"], p["time_to_first_token"]["p50"]
    out["prefill_8k"] = {"isl": isl, "ttft_p50_ms": t, "tok_s": isl / (t / 1000)}
else:
    out["prefill_8k"] = None

json.dump(out, open(f"{R}/summary.json", "w"), indent=1)

f = lambda d, k, fmt="%.1f": (fmt % d[k]) if d else "n/a"
print(f"Performance (label {label}; default sampling, single run; edit the hardware/model words for your setup)")
print()
print("| Test | Result |")
print("|---|---|")
for c, n in (("c1", 1), ("c4", 4), ("c16", 16)):
    d = out[f"speedbench_{c}"]
    print(f"| SpeedBench coding, concurrency {n} | {f(d,'agg_tok_s')} tok/s aggregate, {f(d,'per_user_tok_s')} per user, TTFT p50 {f(d,'ttft_p50_ms','%.0f')} ms |")
d = out["agentperf_single"]
print(f"| AA AgentPerf, single replay | {f(d,'out_tok_s')} output tok/s, {f(d,'e2e_tok_s')} end-to-end tok/s, TTFT p50 {f(d,'ttft_p50_ms','%.0f')} ms, replay {f(d,'replay_s','%.0f')} s, failed turns {f(d,'failed_turns','%d')} |")
d = out["agentperf_n4"]
print(f"| AA AgentPerf, 4 parallel replays | {f(d,'agg_tok_s')} tok/s aggregate, wall {f(d,'wall_s','%.0f')} s, failed turns {f(d,'failed_turns','%d')} |")
d = out["prefill_8k"]
print(f"| Cold prefill, 8,192-token prompt | {f(d,'tok_s','%.0f')} tok/s (TTFT p50 {f(d,'ttft_p50_ms','%.0f')} ms) |")
