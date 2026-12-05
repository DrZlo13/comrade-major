"""Test client: talks to the recognizer the way the hqc hub does (OpenAI dialect).

Usage: ws_client.py URL AUDIO_FILE [--rate 24000] [--key K] [--speed 1.0] [--packet-ms 100]
                    [--server-vad] [--beta] [--quiet]

Decodes the file with ffmpeg to PCM16 at --rate, streams it in packets (at real-time
pace times --speed; 0 = as fast as possible), commits, waits for the committed item's
`completed`, prints the items and latency numbers.
"""
import argparse, asyncio, base64, json, subprocess, sys, time

import websockets


async def main(a):
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", a.audio, "-ac", "1", "-ar", str(a.rate),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    headers = {"Authorization": f"Bearer {a.key}"} if a.key else {}
    t_conn = time.perf_counter()
    async with websockets.connect(a.url, additional_headers=headers, max_size=2**24) as ws:
        first = json.loads(await ws.recv())
        dialect = "vllm" if first.get("type") == "session.created" and not isinstance(first.get("session"), dict) else "openai"
        print(f"first event {first['type']} ({dialect}) after {1000 * (time.perf_counter() - t_conn):.0f} ms")
        td = {"type": "server_vad", "silence_duration_ms": 500} if a.server_vad else None
        if a.beta:
            upd = {"type": "transcription_session.update",
                   "session": {"input_audio_format": "pcm16", "turn_detection": td,
                               "input_audio_transcription": {"model": "gigaam-v4"}}}
        else:
            upd = {"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": a.rate}, "turn_detection": td,
                "transcription": {"model": "gigaam-v4"}}}}}
        await ws.send(json.dumps(upd))
        items, order, committed = {}, [], None
        t_audio_end = None
        first_delta = None
        t_start = time.perf_counter()
        done = asyncio.Event()

        async def reader():
            nonlocal committed, first_delta
            async for msg in ws:
                ev = json.loads(msg)
                t = ev["type"]
                now = time.perf_counter()
                if t.endswith(".delta"):
                    if first_delta is None:
                        first_delta = now - t_start
                    it = items.setdefault(ev["item_id"], {"delta": "", "final": None})
                    it["delta"] += ev["delta"]
                    if ev["item_id"] not in order:
                        order.append(ev["item_id"])
                elif t.endswith(".completed"):
                    it = items.setdefault(ev["item_id"], {"delta": "", "final": None})
                    it["final"], it["at"] = ev["transcript"], now
                    if ev["item_id"] not in order:
                        order.append(ev["item_id"])
                    if not a.quiet:
                        print(f"  completed @{now - t_start:6.2f}s: {ev['transcript']}")
                    if t_audio_end and ev["item_id"] == committed:   # the hub's rule
                        done.set()
                        return
                elif t == "input_audio_buffer.committed":
                    committed = ev["item_id"]     # the hub keeps the last one too
                elif t == "error":
                    print("  ERROR", ev["error"])
                    if t_audio_end:
                        done.set()
                        return
                elif t not in ("session.updated", "transcription_session.updated") and not a.quiet:
                    print("  event", t, {k: v for k, v in ev.items() if k not in ("type", "event_id")})

        rd = asyncio.create_task(reader())
        step = a.rate * 2 * a.packet_ms // 1000
        for i in range(0, len(pcm), step):
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(pcm[i:i + step]).decode()}))
            if a.speed:
                target = t_start + (i + step) / (a.rate * 2) / a.speed
                await asyncio.sleep(max(0, target - time.perf_counter()))
        t_audio_end = time.perf_counter()
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await asyncio.wait_for(done.wait(), 120)
        rd.cancel()
        dur = len(pcm) / 2 / a.rate
        print(f"audio {dur:.1f} s, sent in {t_audio_end - t_start:.1f} s; first delta at "
              f"{first_delta if first_delta is None else round(first_delta, 2)} s; "
              f"final completed {1000 * (items[committed]['at'] - t_audio_end):.0f} ms after the commit; "
              f"{len(order)} items")
        print("TEXT:", " ".join(items[i]["final"] or "" for i in order if items[i]["final"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("url"); p.add_argument("audio")
    p.add_argument("--rate", type=int, default=24000); p.add_argument("--key")
    p.add_argument("--speed", type=float, default=1.0); p.add_argument("--packet-ms", type=int, default=100)
    p.add_argument("--server-vad", action="store_true"); p.add_argument("--beta", action="store_true")
    p.add_argument("--quiet", action="store_true")
    asyncio.run(main(p.parse_args()))
