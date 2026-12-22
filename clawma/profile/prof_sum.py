#!/usr/bin/env python3
"""Compare Nsight Systems captures (llama-mtp, llama-nospec, hf-mtp16): GPU busy fraction, idle gaps, kernel mix, launches, syncs, OS waits."""
import os
import sqlite3
import subprocess
import sys

R = os.environ.get("CLAWMA_PROF_DIR", os.path.join(os.environ.get("CLAWMA_OUT", os.path.expanduser("~/clawma/results")), "profile"))
arms = sys.argv[1:] or ["llama-mtp", "llama-nospec", "hf-mtp16"]


def export(arm):
    rep, db = f"{R}/{arm}/{arm}.nsys-rep", f"{R}/{arm}/{arm}.sqlite"
    if not os.path.exists(db):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", db, rep], check=True, capture_output=True)
    return db


def tables(c):
    return {r[0] for r in c.execute("select name from sqlite_master where type='table'")}


def union_busy(iv):
    iv.sort()
    busy, gaps, cur_s, cur_e = 0, [], None, None
    for s, e in iv:
        if cur_e is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
    if cur_e is not None:
        busy += cur_e - cur_s
    return busy, gaps


def one(arm):
    c = sqlite3.connect(export(arm))
    t = tables(c)
    out = {"arm": arm}
    kern = c.execute("select start,end,streamId,shortName from CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    names = dict(c.execute("select id,value from StringIds").fetchall())
    iv = [(k[0], k[1]) for k in kern]
    span = max(e for _, e in iv) - min(s for s, _ in iv)
    busy, gaps = union_busy(iv)
    out["span_s"] = span / 1e9
    out["kernels"] = len(kern)
    out["kernels_per_s"] = len(kern) / (span / 1e9)
    out["gpu_busy_pct"] = 100 * busy / span
    out["sum_kernel_ms_per_s"] = sum(e - s for s, e in iv) / 1e6 / (span / 1e9)
    out["mean_kernel_us"] = sum(e - s for s, e in iv) / len(iv) / 1e3
    big = [g for g in gaps if g >= 1_000_000]
    mid = [g for g in gaps if 100_000 <= g < 1_000_000]
    out["idle_pct"] = 100 * sum(gaps) / span
    out["gaps_ge_1ms"] = len(big)
    out["idle_in_gaps_ge_1ms_pct"] = 100 * sum(big) / span
    out["gaps_100us_1ms"] = len(mid)
    out["idle_in_gaps_100us_1ms_pct"] = 100 * sum(mid) / span
    out["streams"] = len({k[2] for k in kern})
    byk = {}
    for s, e, _, n in kern:
        nm = names.get(n, str(n))
        a = byk.setdefault(nm, [0, 0])
        a[0] += e - s
        a[1] += 1
    tot = sum(v[0] for v in byk.values())
    out["top"] = sorted(((v[0] / tot * 100, v[1], k) for k, v in byk.items()), reverse=True)[:12]
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in t:
        rt = c.execute("select nameId,start,end from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
        agg = {}
        for n, s, e in rt:
            nm = names.get(n, str(n))
            a = agg.setdefault(nm, [0, 0])
            a[0] += e - s
            a[1] += 1
        out["api"] = sorted(((v[0] / 1e6, v[1], k) for k, v in agg.items()), reverse=True)[:8]
        g = [v for k, v in agg.items() if "GraphLaunch" in k]
        out["graph_launches_per_s"] = sum(v[1] for v in g) / (span / 1e9)
        sy = [v for k, v in agg.items() if "Synchronize" in k or k.startswith("cudaMemcpy") and "Async" not in k]
        out["sync_calls_per_s"] = sum(v[1] for v in sy) / (span / 1e9)
        out["sync_ms_per_s"] = sum(v[0] for v in sy) / 1e6 / (span / 1e9)
    if "OSRT_API" in t:
        rows = c.execute("select nameId,start,end,globalTid from OSRT_API").fetchall()
        agg = {}
        for n, s, e, tid in rows:
            nm = names.get(n, str(n))
            a = agg.setdefault(nm, [0, 0])
            a[0] += e - s
            a[1] += 1
        out["osrt"] = sorted(((v[0] / 1e6, v[1], k) for k, v in agg.items()), reverse=True)[:6]
        out["threads_with_osrt"] = len({r[3] for r in rows})
    if "NVTX_EVENTS" in t:
        out["nvtx_events"] = c.execute("select count(*) from NVTX_EVENTS").fetchone()[0]
    return out


for a in arms:
    try:
        r = one(a)
    except Exception as ex:
        print(f"== {a}: failed ({type(ex).__name__}: {ex})")
        continue
    print(f"== {a}: window {r['span_s']:.1f}s, {r['kernels']} kernels ({r['kernels_per_s']:.0f}/s, mean {r['mean_kernel_us']:.1f} us), streams {r['streams']}")
    print(f"   GPU busy {r['gpu_busy_pct']:.1f}%  idle {r['idle_pct']:.1f}% (gaps>=1ms: {r['gaps_ge_1ms']} = {r['idle_in_gaps_ge_1ms_pct']:.1f}%, gaps 0.1-1ms: {r['gaps_100us_1ms']} = {r['idle_in_gaps_100us_1ms_pct']:.1f}%)")
    if "graph_launches_per_s" in r:
        print(f"   graph launches/s {r['graph_launches_per_s']:.1f}  sync-type calls/s {r['sync_calls_per_s']:.1f} ({r['sync_ms_per_s']:.0f} ms/s)")
    for share, n, k in r["top"][:8]:
        print(f"   {share:5.1f}%  x{n:<7} {k[:90]}")
    for ms, n, k in r.get("api", [])[:5]:
        print(f"   CUDA API {ms:8.0f} ms  x{n:<7} {k}")
    for ms, n, k in r.get("osrt", [])[:4]:
        print(f"   OS rt   {ms:8.0f} ms  x{n:<7} {k}")
