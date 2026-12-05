"""ONNX streaming run over all segments.

Usage: run_onnx.py MODEL_DIR TAG THREADS CTX [CTX ...]
Writes results/<TAG>.jsonl with per-packet compute times.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, gigaam
from gigaam.onnx_utils import OnnxGigaAMStreaming, load_onnx

ROOT = Path(__file__).resolve().parent.parent
PACKET_MS = 40
mdir, tag, threads = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
ctxs = [int(x) for x in sys.argv[4:]]
prefix = json.loads((mdir / "streaming.json").read_text()).get("model_name")
sessions, cfg = load_onnx(str(mdir), prefix, num_threads=threads)
stream_ctxs = [c for c in ctxs if c]
runner = OnnxGigaAMStreaming(cfg, sessions, future_context_ms=stream_ctxs[0]) if stream_ctxs else None
full = OnnxGigaAMStreaming(cfg, sessions, streaming=False) if 0 in ctxs else None
segs = sorted((ROOT / "data/seg").glob("*/*.wav")) + ([] if os.environ.get("NO_TALKS") else sorted((ROOT / "data/wav16").glob("talks_*.wav")))
out = ROOT / "results" / f"{tag}.jsonl"
with out.open("w") as fh:
    for ctx in ctxs:
        if ctx:
            runner.set_future_context_ms(ctx)
        for seg in segs:
            audio = gigaam.load_audio(str(seg))
            dur = audio.shape[-1] / 16000
            if ctx == 0:      # full context: one call over the whole phrase
                full.reset_state()
                t0 = time.perf_counter()
                p = full.transcribe_partial(audio, final=True)
                dt = time.perf_counter() - t0
                fh.write(json.dumps(dict(seg=seg.stem, model=tag, ctx=0, threads=threads, dur=round(dur, 2),
                    sec=round(dt, 3), rtf=round(dt / dur, 3), first_text_at=None,
                    e2e=p["e2e"].text.strip(), raw=p["raw"].text.strip()), ensure_ascii=False) + "\n")
                continue
            runner.reset_state()
            e2e = raw = ""
            first, packet_ms = None, []
            step = 16000 * PACKET_MS // 1000
            t0 = time.perf_counter()
            for i in range(0, audio.shape[-1], step):
                tp = time.perf_counter()
                p = runner.transcribe_partial(audio[i:i + step])
                packet_ms.append(1000 * (time.perf_counter() - tp))
                e2e += p["e2e"].text; raw += p["raw"].text
                if first is None and p["raw"].text.strip():
                    first = (i + step) / 16000
            tf = time.perf_counter()
            t = runner.flush()
            flush_ms = 1000 * (time.perf_counter() - tf)
            e2e += t["e2e"].text; raw += t["raw"].text
            dt = time.perf_counter() - t0
            fh.write(json.dumps(dict(
                seg=seg.stem, model=tag, ctx=ctx, threads=threads, dur=round(dur, 2),
                sec=round(dt, 3), rtf=round(dt / dur, 3), first_text_at=first,
                packet_p50=round(float(np.percentile(packet_ms, 50)), 1),
                packet_p95=round(float(np.percentile(packet_ms, 95)), 1),
                packet_max=round(max(packet_ms), 1), flush_ms=round(flush_ms, 1),
                e2e=e2e.strip(), raw=raw.strip()), ensure_ascii=False) + "\n")
            fh.flush()
        print(tag, ctx, "done", flush=True)
