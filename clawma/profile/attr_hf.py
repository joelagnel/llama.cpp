#!/usr/bin/env python3
"""HyperFlare prefill GPU time per prompt token by kernel class (p-hf2 capture: cold 8,214-token prompts)."""
import os
import sqlite3

db = os.environ.get("CLAWMA_HF_SQLITE", os.path.join(os.environ.get("CLAWMA_OUT", os.path.expanduser("~/clawma/results")), "profile", "hf-prefill", "hf-prefill.sqlite"))
c = sqlite3.connect(db)
names = dict(c.execute("select id,value from StringIds"))
rows = c.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
iv = sorted((r[0], r[1]) for r in rows)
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
TOK_PER_S = 6829.0  # measured cold-prefill rate for this server (8,214-token prompts, TTFT p50 1,203 ms)
tokens = TOK_PER_S * busy / 1e9  # tokens processed while the GPU was busy (capture is ~99% busy)


def cls(n):
    l = n.lower()
    if "moe" in l and ("silu" in l or "nvfp4" in l or "fc1" in l or "fc2" in l):
        return "MoE expert GEMMs (nvfp4 silu/fc1/fc2)"
    if "combine_norm_down" in l:
        return "MoE combine+norm+down (fused)"
    if "densegemm" in l or "libdense" in l:
        return "dense GEMM (cutlass)"
    if "gemvmxfp8" in l or "mxfp8" in l:
        return "mxfp8 gemv/gemm"
    if "paged" in l or "attention" in l or "selected" in l:
        return "attention (selected-position paged)"
    if "delta" in l or "gdn" in l or "recurrence" in l or "preparekernel" in l:
        return "GDN delta prefill kernels"
    if "hyperconnection" in l or "_hc_" in l or "hc_gate" in l:
        return "hyper-connection kernels"
    if "norm" in l or "rms" in l:
        return "norms"
    if "_commit" in l:
        return "_commit (copy/commit)"
    return "other: " + n[:50]


per = {}
for s, e, sn in rows:
    k = cls(names.get(sn, str(sn)))
    a = per.setdefault(k, [0.0, 0])
    a[0] += (e - s) / 1e6
    a[1] += 1
total = sum(v[0] for v in per.values())
print(f"HyperFlare prefill: window {span / 1e6:.0f} ms, GPU busy {busy / 1e6:.0f} ms ({100 * busy / span:.0f}%), ~{tokens:.0f} prompt tokens -> {busy / 1e6 / tokens:.4f} ms/token, {len(rows) / tokens:.2f} kernels/token")
for k, (t, n) in sorted(per.items(), key=lambda kv: -kv[1][0])[:14]:
    print(f"   {k:40s} {t / tokens:7.4f} ms/tok {100 * t / total:5.1f}%  {n / tokens:6.3f} kern/tok  mean {1000 * t / n:7.1f} us")
