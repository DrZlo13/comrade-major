"""Speed summary per results file and ctx (phrases only, talks excluded)."""
import json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
for p in sys.argv[1:] or sorted((ROOT / "results").glob("*.jsonl")):
    d = defaultdict(list)
    for l in open(p):
        r = json.loads(l)
        if not r["seg"].startswith("talks"):
            d[r["ctx"]].append(r)
    for ctx, rs in sorted(d.items()):
        rtf = sum(r["sec"] for r in rs) / sum(r["dur"] for r in rs)
        extra = ""
        if "packet_p50" in rs[0]:
            extra = "packet p50/p95/max %.1f/%.1f/%.1f ms, flush p50 %.0f ms" % (
                sorted(r["packet_p50"] for r in rs)[len(rs) // 2],
                sorted(r["packet_p95"] for r in rs)[len(rs) // 2],
                max(r["packet_max"] for r in rs),
                sorted(r["flush_ms"] for r in rs)[len(rs) // 2])
        print(f"{Path(p).stem:24s} ctx={ctx:3d} rtf={rtf:.3f} {extra}")
