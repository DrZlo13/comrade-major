"""Transcribe all segments: full context and streaming, PyTorch on CPU.

Usage: run_quality.py MODEL [ctx ...]   (ctx in ms; 0 = full context)
Writes results/<model>.jsonl, one line per (segment, ctx).
"""
import json, sys, time
from pathlib import Path
import torch, gigaam

ROOT = Path(__file__).resolve().parent.parent
PACKET_MS = 40                      # client packet size, like a realtime client
torch.set_num_threads(4)

name = sys.argv[1]
ctxs = [int(x) for x in sys.argv[2:]] or [0, 160, 320, 640]
segs = sorted((ROOT / "data/seg").glob("*/*.wav")) + sorted((ROOT / "data/wav16").glob("talks_*.wav"))
out = ROOT / "results" / f"{name}.jsonl"
out.parent.mkdir(exist_ok=True)
full = gigaam.load_model(name, device="cpu") if 0 in ctxs else None
stream = None

with out.open("w") as fh:
    for ctx in ctxs:
        if ctx and stream is None:
            stream = gigaam.load_model(name, streaming=True, future_context_ms=ctx, device="cpu")
        elif ctx:
            stream.set_future_context_ms(ctx)
        for seg in segs:
            audio = gigaam.load_audio(str(seg))
            dur = audio.shape[-1] / 16000
            t0 = time.perf_counter()
            if ctx == 0:
                if dur > 25:
                    r = full.transcribe_longform(str(seg))
                    e2e = " ".join(s.text for s in r["e2e"].segments)
                    raw = " ".join(s.text for s in r["raw"].segments)
                else:
                    r = full.transcribe(str(seg))
                    e2e, raw = r["e2e"].text, r["raw"].text
                first = None
            else:
                stream.reset_state()
                e2e = raw = ""
                first = None
                step = 16000 * PACKET_MS // 1000
                for i in range(0, audio.shape[-1], step):
                    p = stream.transcribe_partial(audio[i:i + step])
                    e2e += p["e2e"].text
                    raw += p["raw"].text
                    if first is None and p["raw"].text.strip():
                        first = (i + step) / 16000
                t = stream.flush()
                e2e += t["e2e"].text
                raw += t["raw"].text
            dt = time.perf_counter() - t0
            rec = dict(seg=seg.stem, model=name, ctx=ctx, dur=round(dur, 2),
                       sec=round(dt, 3), rtf=round(dt / dur, 3), first_text_at=first,
                       e2e=e2e.strip(), raw=raw.strip())
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        print(name, ctx, "done", flush=True)
