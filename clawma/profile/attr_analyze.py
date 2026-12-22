#!/usr/bin/env python3
"""Per-op GPU time attribution of llama.cpp prefill from NVTX-annotated Nsight captures (see GGML_CUDA_NVTX)."""
import bisect
import os
import re
import sqlite3
import statistics
import subprocess
import sys

D = os.environ.get("CLAWMA_ATTR_DIR", os.path.join(os.environ.get("CLAWMA_OUT", os.path.expanduser("~/clawma/results")), "attr"))


def export(name):
    db = f"{D}/{name}.sqlite"
    if not os.path.exists(db):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", db, f"{D}/{name}.nsys-rep"],
                       check=True, capture_output=True)
    return db


def classify(text):
    m = re.match(r"(\S+) (.*?) \| (.*)$", text)
    if not m:
        return "other:" + text.split(" ")[0]
    op, node, src = m.group(1), m.group(2), m.group(3)
    s = src + " " + node
    if op in ("MUL_MAT_ID",):
        if "gate_up" in s or ("gate" in s and "up" in s):
            return "moe gate+up (fused)"
        if "gate" in s:
            return "moe gate"
        if "up" in s:
            return "moe up"
        if "down" in s:
            return "moe down"
        return "moe matmul other"
    if op == "MUL_MAT":
        if "shexp" in s:
            return "shared-expert matmul"
        if "ffn_gate_inp" in s:
            return "router matmul"
        if re.search(r"attn_(q|k|v|output|qkv)", s) and "gate" not in s:
            return "attention proj"
        if "attn_gate" in s or "ssm_" in s or "attn_qkv" in s:
            return "GDN/SSM proj"
        if "output" in s and "attn" not in s:
            return "lm_head"
        if "ple" in s or "embd" in s:
            return "PLE/embd matmul"
        if "hc" in s or "hyper" in s:
            return "hyper-connection matmul"
        if "indexer" in s or "idx" in s:
            return "indexer matmul"
        return "matmul other (" + (src[:28]) + ")"
    table = {
        "FLASH_ATTN_EXT": "flash-attn", "GATED_DELTA_NET": "GDN core", "SSM_CONV": "ssm conv", "SSM_CONV_STATE": "ssm conv",
        "RMS_NORM": "norms", "NORM": "norms", "L2_NORM": "norms", "GROUP_NORM": "norms",
        "ROPE": "rope", "SOFT_MAX": "router ops", "ARGSORT": "router ops", "TOP_K": "router ops",
        "DSV4_HC_PRE": "hc pre/post", "DSV4_HC_POST": "hc pre/post", "DSV4_HC_WEIGHTS": "hc pre/post", "DSV4_HC_EXPAND": "hc pre/post",
        "GET_ROWS": "get/set rows", "SET_ROWS": "get/set rows", "CPY": "copy/cont", "CONT": "copy/cont", "CONCAT": "copy/cont",
        "MUL": "elementwise", "ADD": "elementwise", "SCALE": "elementwise", "SILU": "elementwise", "SIGMOID": "elementwise",
        "UNARY": "elementwise", "GLU": "elementwise", "SWIGLU": "elementwise", "CLAMP": "elementwise", "ADD_ID": "elementwise",
        "REPEAT": "elementwise", "SUM_ROWS": "elementwise", "SQR": "elementwise", "SQRT": "elementwise",
    }
    if op.startswith("DSV4_HC"):
        return "hc pre/post"
    if op in table:
        return table[op]
    return "other:" + op


def run(name, ub):
    db = export(name)
    c = sqlite3.connect(db)
    names = dict(c.execute("select id,value from StringIds"))
    ranges = {}
    for s, e, t, tid in c.execute("select start,end,text,globalTid from NVTX_EVENTS where eventType=59 and text is not null order by start"):
        ranges.setdefault(tid, []).append((s, e, t))
    starts = {tid: [r[0] for r in v] for tid, v in ranges.items()}
    launch = {}
    for cid, s, tid in c.execute("select correlationId,start,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId is not null"):
        launch[cid] = (s, tid)
    per = {}
    pass_time = []
    cur = 0.0
    n_unattr = 0
    total = 0.0
    nk = 0
    pass_starts = sorted(r[0] for v in ranges.values() for r in v if r[2].startswith("REPEAT hc_init"))
    last_rep_start = pass_starts[-(8192 // ub)]
    kern = [k for k in c.execute("select correlationId,start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall() if k[1] >= last_rep_start]
    iv = sorted((k[1], k[2]) for k in kern)
    busy = 0
    cs, ce = iv[0]
    for a, b in iv[1:]:
        if a <= ce:
            ce = max(ce, b)
        else:
            busy += ce - cs
            cs, ce = a, b
    busy += ce - cs
    span = iv[-1][1] - iv[0][0]
    global LAST
    LAST = (busy / 1e6, span / 1e6)
    for cid, ks, ke, sn in kern:
        d = (ke - ks) / 1e6
        total += d
        nk += 1
        l = launch.get(cid)
        cls = None
        if l:
            s, tid = l
            arr = starts.get(tid)
            if arr:
                i = bisect.bisect_right(arr, s) - 1
                if i >= 0 and ranges[tid][i][0] <= s <= ranges[tid][i][1]:
                    cls = classify(ranges[tid][i][2])
        if cls is None:
            cls = "unattributed"
            n_unattr += 1
        a = per.setdefault(cls, [0.0, 0])
        a[0] += d
        a[1] += 1
    # passes: ranges named "REPEAT hc_init" start each forward pass
    npass = sum(1 for v in ranges.values() for r in v if r[2].startswith("REPEAT hc_init"))
    return per, total, nk, npass, n_unattr


def main():
    cap = sys.argv[1:] or ["q4k-ub2048", "q4k-ub512", "nvfp4-ub2048", "nvfp4-ub512"]
    for name in cap:
        ub = int(re.search(r"ub(\d+)", name).group(1))
        per, total, nk, npass, un = run(name, ub)
        # full passes = 8192/ub per rep, reps = 2 (llama-bench -r 2), plus a tiny warmup pass
        tokens = 8192
        busy, span = LAST
        print(f"\n== {name} (last warm repetition, {tokens} prompt tokens): wall {span:.0f} ms = {span / tokens:.3f} ms/token ({tokens / (span / 1000):.0f} tok/s), GPU busy {busy / tokens:.3f} ms/token ({100 * busy / span:.0f}%), summed kernel time {total / tokens:.3f} ms/token (overlap x{total / busy:.2f}), {nk / tokens:.2f} kernels/token")
        print(f"   class table = summed kernel ms per prompt token; share of summed time")
        for cls, (t, n) in sorted(per.items(), key=lambda kv: -kv[1][0])[:22]:
            print(f"   {cls:34s} {t / tokens:7.4f} ms/tok {100 * t / total:5.1f}%  {n / tokens:6.2f} kern/tok  mean {1000 * t / n:7.1f} us")


main()
