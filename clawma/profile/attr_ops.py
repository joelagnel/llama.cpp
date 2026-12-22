#!/usr/bin/env python3
"""Top (op | normalized tensor name) entries by GPU time per prompt token in the warm repetition of a capture."""
import bisect, os, re, sqlite3, sys
sys.argv = sys.argv[:1] + sys.argv[1:]
name = sys.argv[1] if len(sys.argv) > 1 else "q4k-ub2048"
ub = int(re.search(r"ub(\d+)", name).group(1))
D = os.environ.get("CLAWMA_ATTR_DIR", os.path.join(os.environ.get("CLAWMA_OUT", os.path.expanduser("~/clawma/results")), "attr"))
c = sqlite3.connect(f"{D}/{name}.sqlite")
ranges = {}
for s, e, t, tid in c.execute("select start,end,text,globalTid from NVTX_EVENTS where eventType=59 and text is not null order by start"):
    ranges.setdefault(tid, []).append((s, e, t))
starts = {tid: [r[0] for r in v] for tid, v in ranges.items()}
launch = {cid: (s, tid) for cid, s, tid in c.execute("select correlationId,start,globalTid from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId is not null")}
ps = sorted(r[0] for v in ranges.values() for r in v if r[2].startswith("REPEAT hc_init"))
t0 = ps[-(8192 // ub)]
per = {}
nlayer = {}
for cid, ks, ke in c.execute("select correlationId,start,end from CUPTI_ACTIVITY_KIND_KERNEL"):
    if ks < t0:
        continue
    l = launch.get(cid)
    if not l:
        continue
    s, tid = l
    i = bisect.bisect_right(starts[tid], s) - 1
    txt = ranges[tid][i][2]
    key = re.sub(r"blk\.\d+\.", "blk.N.", re.sub(r"-\d+", "-N", re.sub(r"node_\d+", "node_X", txt)))
    a = per.setdefault(key, [0.0, 0])
    a[0] += (ke - ks) / 1e6
    a[1] += 1
tot = sum(v[0] for v in per.values())
print(f"{name}: top entries by summed GPU ms per prompt token (8192 tokens, total {tot / 8192:.3f} ms/token)")
for k, (t, n) in sorted(per.items(), key=lambda kv: -kv[1][0])[:26]:
    print(f"  {t / 8192:7.4f} ms/tok {100 * t / tot:5.1f}%  {n / 8192 * ub / 40:5.1f} kern/layer-pass  mean {1000 * t / n:7.1f} us  {k[:78]}")
