"""Per-word latency of the deltas: from the end of a word in the audio to the delta with it.

Usage: lag.py URL AUDIO [--key K] [--packet-ms 100]

Word end times come from a full-context GigaAM pass with word timestamps (local PyTorch).
The audio is streamed at real-time pace like the hqc client (100 ms packets); the k-th
streamed word is matched to the k-th reference word.
"""
import argparse, asyncio, base64, json, re, subprocess, time
import numpy as np, gigaam, websockets

RATE = 24000


_model = None


def ref_word_ends(path):
    global _model
    model = _model = _model or gigaam.load_model("v4_rnnt", device="cpu")
    subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000",
                              "-f", "wav", "/tmp/lag_ref.wav", "-y"], check=True)
    r = model.transcribe("/tmp/lag_ref.wav", word_timestamps=True)
    return [w.end for w in r["raw"].words]


async def stream(url, path, key, packet_ms):
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(RATE),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    hdr = {"Authorization": f"Bearer {key}"} if key else {}
    arrivals = []   # (time since start, cumulative word count)
    async with websockets.connect(url, additional_headers=hdr, max_size=2**24) as ws:
        await ws.recv()
        await ws.send(json.dumps({"type": "session.update", "session": {"type": "transcription", "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": RATE}, "turn_detection": None}}}}))
        text, committed, done = "", None, asyncio.Event()
        t0 = time.perf_counter()
        end_sent = None
        final_at = None

        async def reader():
            nonlocal text, committed, final_at
            async for m in ws:
                ev = json.loads(m)
                now = time.perf_counter() - t0
                if ev["type"].endswith(".delta"):
                    text += ev["delta"]
                    arrivals.append((now, len(re.findall(r"\w+", text))))
                elif ev["type"] == "input_audio_buffer.committed":
                    committed = ev["item_id"]
                elif ev["type"].endswith(".completed") and end_sent and ev["item_id"] == committed:
                    final_at = now
                    done.set(); return

        rd = asyncio.create_task(reader())
        step = RATE * 2 * packet_ms // 1000
        for i in range(0, len(pcm), step):
            target = (i + step) / (RATE * 2)          # a packet leaves when its audio has been "spoken"
            await asyncio.sleep(max(0, t0 + target - time.perf_counter()))
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(pcm[i:i + step]).decode()}))
        end_sent = time.perf_counter() - t0
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await asyncio.wait_for(done.wait(), 60)
        rd.cancel()
    return arrivals, final_at - end_sent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("url"); p.add_argument("audio", nargs="+"); p.add_argument("--key")
    p.add_argument("--packet-ms", type=int, default=100)
    a = p.parse_args()
    lags, finals = [], []
    for path in a.audio:
        ends = ref_word_ends(path)
        arrivals, final = asyncio.run(stream(a.url, path, a.key, a.packet_ms))
        finals.append(final)
        k = 0
        for t, n in arrivals:
            while k < min(n, len(ends)):
                lags.append(t - ends[k]); k += 1
    lags = np.array(lags)
    print(f"words {len(lags)}: lag median {np.median(lags):.2f} s, p90 {np.percentile(lags, 90):.2f} s, "
          f"max {lags.max():.2f} s; final after commit {np.mean(finals) * 1000:.0f} ms avg")


if __name__ == "__main__":
    main()
