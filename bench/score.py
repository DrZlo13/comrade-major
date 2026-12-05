"""WER/CER per block for every results/*.jsonl, against bench/script.md."""
import json, re, sys
from collections import defaultdict
from pathlib import Path
import jiwer
from num2words import num2words

ROOT = Path(__file__).resolve().parent.parent
REFS = {m[0]: m[1] for m in re.findall(r"^([A-E]\d\d)\. (.+)$", (ROOT / "bench/script.md").read_text(), re.M)}
REFS.update(json.loads((ROOT / "bench/refs_override.json").read_text()) if (ROOT / "bench/refs_override.json").exists() else {})

def norm(s):
    s = s.lower().replace("ё", "е")
    s = re.sub(r"\d+", lambda m: " " + num2words(int(m[0]), lang="ru") + " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())

def score(path, head):
    rows = [json.loads(l) for l in open(path)]
    by = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for r in rows:
        if r["seg"] not in REFS:
            continue
        for key in (r["seg"][0], "all"):
            refs, hyps = by[r["ctx"]][key]
            refs.append(norm(REFS[r["seg"]])); hyps.append(norm(r[head]) or "<empty>")
    for ctx in sorted(by):
        cells = []
        for key in ["A", "B", "C", "D", "E", "all"]:
            refs, hyps = by[ctx][key]
            cells.append(f"{key}:{100 * jiwer.wer(refs, hyps):5.1f}")
        refs, hyps = by[ctx]["all"]
        cells.append(f"CER:{100 * jiwer.cer(refs, hyps):4.1f}")
        print(f"{Path(path).stem:24s} {head:3s} ctx={ctx:3d}  " + "  ".join(cells))

for p in sys.argv[1:] or sorted((ROOT / "results").glob("*.jsonl")):
    for head in ("e2e", "raw"):
        score(p, head)
