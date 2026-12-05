"""GigaAM-v4 speech recognizer speaking the OpenAI Realtime transcription protocol.

One WebSocket = one transcription session. The client sends `session.update`,
`input_audio_buffer.append` (base64 PCM16 LE mono at the session rate), `.commit`, `.clear`.
The server answers with `session.created/updated`, `input_audio_buffer.committed`,
`conversation.item.input_audio_transcription.delta/.completed`, `error`, and with
`turn_detection: server_vad` also `input_audio_buffer.speech_started/speech_stopped`.

Inside: audio -> 16 kHz -> Silero VAD. Speech goes to the streaming GigaAM (deltas);
when an item ends (a pause, a commit, or the length cap) the item's audio is decoded
once more with full context, and that text is the item's `completed` transcript.
Even with `turn_detection: null` long pauses split the audio into items, so that the
full-context pass stays short; a commit closes the current item.
"""
import asyncio
import base64
import hmac
import json
import logging
import os
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus

import numpy as np
import soxr
import torch
from gigaam.onnx_utils import OnnxGigaAMStreaming, _Model, load_onnx
from silero_vad import load_silero_vad
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

env = os.environ.get
MODEL_DIR = env("ASR_MODEL_DIR", "/models/v4_rnnt")
MODEL_NAME = env("ASR_MODEL_NAME", "gigaam-v4")
LANGUAGE = env("ASR_LANGUAGE", "ru")
KEY = env("ASR_KEY") or None
PORT = int(env("ASR_PORT", "8000"))
MAX_SESSIONS = int(env("ASR_MAX_SESSIONS", "3"))
CONTEXT_MS = int(env("ASR_CONTEXT_MS", "160"))          # 160, 320 or 640
HEAD = env("ASR_HEAD", "e2e")                           # e2e: punctuated; raw: plain words
IDLE_S = float(env("ASR_IDLE_S", "120"))                # close a session silent this long
VAD_THRESHOLD = float(env("ASR_VAD_THRESHOLD", "0.5"))
PREFIX_MS = int(env("ASR_PREFIX_MS", "300"))            # audio kept before speech starts
PAUSE_MS = int(env("ASR_PAUSE_MS", "700"))             # manual mode: a pause this long ends an item
SOFT_MAX_S = float(env("ASR_SOFT_MAX_S", "10"))         # past this, a short pause ends an item
SOFT_PAUSE_MS = int(env("ASR_SOFT_PAUSE_MS", "300"))
HARD_MAX_S = float(env("ASR_HARD_MAX_S", "30"))         # an item never grows longer
MIN_SPEECH_MS = int(env("ASR_MIN_SPEECH_MS", "250"))    # an item with less voiced audio is noise: empty text
FEED_MS = int(env("ASR_FEED_MS", "0"))                  # audio gathered per streaming-decoder call (0: every frame)
THREADS = int(env("ASR_THREADS", "1"))                  # ONNX threads per model call
PIECE_S = float(env("ASR_PIECE_S", "6"))                # a longer item's final pass is cut into pieces ...
FULL_WORKERS = int(env("ASR_FULL_WORKERS", "4"))        # ... decoded in parallel by this many threads
DEFAULT_RATE = 24000
RATES = range(8000, 48001)
SR = 16000
FRAME = 512                                             # Silero frame at 16 kHz, 32 ms
FRAME_MS = FRAME * 1000 // SR

log = logging.getLogger("asr")


def join_pieces(texts):
    """Join the texts of pieces cut mid-sentence: a piece after one that does not end a
    sentence starts lowercase (unless its first word looks like an acronym or a name in Latin)."""
    out = ""
    for t in texts:
        if out and out[-1] not in ".!?…" and t[:1].isupper() and not t[1:2].isupper() and not t[:1].isascii():
            t = t[0].lower() + t[1:]
        out = f"{out} {t}" if out else t
    return out


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


class Shared:
    """Weights loaded once; every session gets its own decoding state."""

    def __init__(self):
        torch.set_num_threads(1)
        prefix = json.load(open(os.path.join(MODEL_DIR, "streaming.json")))["model_name"]
        self.sessions, self.cfg = load_onnx(MODEL_DIR, prefix, num_threads=THREADS)
        self.stream_model = _Model(self.cfg, self.sessions, streaming=True)
        self.full_model = _Model(self.cfg, self.sessions, streaming=False)
        self.pool = ThreadPoolExecutor(FULL_WORKERS, thread_name_prefix="full")

    def stream_runner(self):
        return OnnxGigaAMStreaming(self.cfg, self.sessions, future_context_ms=CONTEXT_MS,
                                   _model=self.stream_model)

    def full_text(self, audio):
        """Full-context text of one piece of audio (any thread)."""
        runner = OnnxGigaAMStreaming(self.cfg, self.sessions, streaming=False, _model=self.full_model)
        return runner.transcribe_partial(torch.from_numpy(audio), final=True)[HEAD].text.strip()

    def full_text_parallel(self, frames, probs):
        """Full-context text of an item. A long item is cut at its quietest frames into pieces
        of about PIECE_S, decoded in parallel: the wait after the last commit then does not grow
        with the length of the last item."""
        n = len(frames)
        pieces = max(1, round(n * FRAME / SR / PIECE_S))
        cuts, window = [0], int(1.5 * SR / FRAME)
        for j in range(1, pieces):
            ideal = j * n // pieces
            lo, hi = max(cuts[-1] + 1, ideal - window), min(n - 1, ideal + window)
            if lo >= hi:
                continue
            cuts.append(lo + int(np.argmin(probs[lo:hi])))
        cuts.append(n)
        chunks = [np.concatenate(frames[a:b]) for a, b in zip(cuts, cuts[1:]) if b > a]
        texts = [t for t in self.pool.map(self.full_text, chunks) if t]
        return join_pieces(texts)


class Engine:
    """Synchronous per-session audio pipeline; runs in the session's own thread."""

    def __init__(self, shared):
        self.shared = shared
        self.stream = shared.stream_runner()
        self.vad = load_silero_vad(onnx=True)
        self.rate = DEFAULT_RATE
        self.resampler = None
        self.server_vad = None          # None = manual commits; else dict of VAD params
        self.pending = np.zeros(0, np.float32)
        self.prefix = deque(maxlen=max(1, PREFIX_MS // FRAME_MS))
        self.prefix_probs = deque(maxlen=self.prefix.maxlen)
        self.probs = []                 # VAD probability of each frame of the current item
        self.item = None                # current item id while speech is open
        self.seg = []
        self.feed_buf = []              # frames waiting for the streaming decoder
        self.silence_ms = 0
        self.voiced_ms = 0              # frames of the current item above the threshold
        self.last_item = None
        self.samples = 0                # 16 kHz samples consumed, for audio_*_ms
        self.audio_s = 0.0
        self.compute_s = 0.0
        self.items = 0

    # -- configuration -------------------------------------------------------------------
    def set_rate(self, rate):
        if rate != self.rate:
            self.rate, self.resampler = rate, None

    def _resample(self, x):
        if self.rate == SR:
            return x
        if self.resampler is None:
            self.resampler = soxr.ResampleStream(self.rate, SR, 1, dtype="float32")
        return self.resampler.resample_chunk(x)

    # -- audio -----------------------------------------------------------------------------
    def append(self, pcm: bytes):
        t0 = time.perf_counter()
        x = np.frombuffer(pcm[: len(pcm) // 2 * 2], "<i2").astype(np.float32) / 32768.0
        self.audio_s += len(x) / self.rate
        self.pending = np.concatenate([self.pending, self._resample(x)])
        out = []
        while len(self.pending) >= FRAME:
            frame, self.pending = self.pending[:FRAME], self.pending[FRAME:]
            out += self._frame(frame)
        self.compute_s += time.perf_counter() - t0
        return out

    def _frame(self, frame):
        self.samples += FRAME
        prob = float(self.vad(torch.from_numpy(frame), SR))
        threshold = self.server_vad["threshold"] if self.server_vad else VAD_THRESHOLD
        if self.item is None:
            self.prefix.append(frame)
            self.prefix_probs.append(prob)
            if prob < threshold:
                return []
            return self._open()
        self.seg.append(frame)
        self.probs.append(prob)
        self.feed_buf.append(frame)
        out = self._feed_buffered()
        if prob >= threshold:
            self.voiced_ms += FRAME_MS
        self.silence_ms = self.silence_ms + FRAME_MS if prob < threshold - 0.15 else 0
        dur = len(self.seg) * FRAME / SR
        if self.server_vad:
            ended = self.silence_ms >= self.server_vad["silence_ms"]
        else:
            ended = self.silence_ms >= PAUSE_MS or (dur >= SOFT_MAX_S and self.silence_ms >= SOFT_PAUSE_MS)
        if ended or dur >= HARD_MAX_S:
            out += self._close(vad_ended=True)
        return out

    def _open(self):
        self.item = new_id("item")
        self.seg, self.probs = list(self.prefix), list(self.prefix_probs)
        self.prefix.clear()
        self.prefix_probs.clear()
        self.silence_ms = 0
        self.voiced_ms = FRAME_MS       # the frame that opened the item
        self.stream.reset_state()
        out = []
        if self.server_vad:
            start_ms = max(0, (self.samples - len(self.seg) * FRAME) * 1000 // SR)
            out.append({"type": "input_audio_buffer.speech_started", "audio_start_ms": start_ms,
                        "item_id": self.item})
        out += self._feed(np.concatenate(self.seg))
        return out

    def _feed_buffered(self, force=False):
        if not self.feed_buf or (not force and len(self.feed_buf) * FRAME_MS < FEED_MS):
            return []
        audio, self.feed_buf = np.concatenate(self.feed_buf), []
        return self._feed(audio)

    def _feed(self, audio):
        piece = self.stream.transcribe_partial(torch.from_numpy(audio))[HEAD].text
        if not piece:
            return []
        return [{"type": "conversation.item.input_audio_transcription.delta", "item_id": self.item,
                 "content_index": 0, "delta": piece}]

    def _close(self, vad_ended=False):
        """End the current item (or an empty one) and return its events.

        `input_audio_buffer.committed` goes out only for a client's commit or, with
        server_vad, for a turn: an item split off by a pause in manual mode is not a commit,
        and a client (the hqc hub) ends the exchange at the `completed` of the last
        committed item."""
        out = []
        if self.item is None:
            item, audio = new_id("item"), None
        else:
            item, audio = self.item, np.concatenate(self.seg)
            out += self._feed_buffered(force=True)
            tail = self.stream.flush()[HEAD].text
            if tail:
                out += self._feed_text(item, tail)
        if self.server_vad and vad_ended:
            out.append({"type": "input_audio_buffer.speech_stopped",
                        "audio_end_ms": self.samples * 1000 // SR, "item_id": item})
        text, dur = "", 0.0
        if audio is not None and self.voiced_ms < MIN_SPEECH_MS:
            dur = len(audio) / SR       # a click or a breath: no text
        elif audio is not None:
            dur = len(audio) / SR
            text = self.shared.full_text_parallel(self.seg, np.array(self.probs + [0.0] * (len(self.seg) - len(self.probs))))
        if not vad_ended or self.server_vad:
            out.append({"type": "input_audio_buffer.committed", "previous_item_id": self.last_item,
                        "item_id": item})
        out.append({"type": "conversation.item.input_audio_transcription.completed", "item_id": item,
                    "content_index": 0, "transcript": text,
                    "usage": {"type": "duration", "seconds": round(dur, 2)}})
        self.last_item = item
        self.item, self.seg, self.probs, self.feed_buf, self.silence_ms = None, [], [], [], 0
        self.items += 1
        return out

    @staticmethod
    def _feed_text(item, text):
        return [{"type": "conversation.item.input_audio_transcription.delta", "item_id": item,
                 "content_index": 0, "delta": text}]

    def commit(self):
        t0 = time.perf_counter()
        out = []
        if len(self.pending) and self.item is not None:
            tail = np.concatenate([self.pending, np.zeros(FRAME - len(self.pending), np.float32)])
            self.seg.append(tail)
            self.feed_buf.append(tail)
        self.pending = np.zeros(0, np.float32)
        out += self._close()
        self.compute_s += time.perf_counter() - t0
        return out

    def clear(self):
        self.pending = np.zeros(0, np.float32)
        self.prefix.clear()
        self.item, self.seg, self.probs, self.feed_buf, self.silence_ms = None, [], [], [], 0
        self.prefix_probs.clear()
        self.stream.reset_state()
        self.vad.reset_states()


def session_object(sid, eng, model, language):
    td = None
    if eng.server_vad:
        td = {"type": "server_vad", "threshold": eng.server_vad["threshold"],
              "prefix_padding_ms": PREFIX_MS, "silence_duration_ms": eng.server_vad["silence_ms"]}
    return {"type": "transcription", "object": "realtime.transcription_session", "id": sid,
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": eng.rate},
                                "transcription": {"model": model, "language": language},
                                "turn_detection": td, "noise_reduction": None}},
            "include": []}


def parse_update(ev):
    """Pull rate, model, language and turn detection out of the GA or the beta shape.

    Returns (fields, error message or None); absent keys are left out of fields."""
    s = ev.get("session") if isinstance(ev.get("session"), dict) else {}
    f = {}
    inp = ((s.get("audio") or {}).get("input")) if isinstance(s.get("audio"), dict) else None
    if isinstance(inp, dict):
        fmt = inp.get("format")
        if isinstance(fmt, dict):
            if fmt.get("type") not in (None, "audio/pcm"):
                return f, f"unsupported audio format {fmt.get('type')!r}: only audio/pcm"
            if "rate" in fmt:
                f["rate"] = fmt["rate"]
        if isinstance(inp.get("transcription"), dict):
            f["transcription"] = inp["transcription"]
        if "turn_detection" in inp:
            f["turn_detection"] = inp["turn_detection"]
    # Beta (`transcription_session.update`) shape.
    if "input_audio_format" in s:
        if s["input_audio_format"] != "pcm16":
            return f, f"unsupported input_audio_format {s['input_audio_format']!r}: only pcm16"
        f.setdefault("rate", DEFAULT_RATE)
    if isinstance(s.get("input_audio_transcription"), dict):
        f.setdefault("transcription", s["input_audio_transcription"])
    if "turn_detection" in s:
        f.setdefault("turn_detection", s["turn_detection"])
    # vLLM-style top-level model.
    if isinstance(ev.get("model"), str):
        f.setdefault("transcription", {"model": ev["model"]})
    if "rate" in f and (not isinstance(f["rate"], int) or f["rate"] not in RATES):
        return f, f"audio rate {f['rate']!r}: expected a whole number from 8000 to 48000"
    td = f.get("turn_detection")
    if td is not None and (not isinstance(td, dict) or td.get("type") not in ("server_vad", None)):
        return f, "turn_detection: only null or server_vad is supported"
    return f, None


class Server:
    def __init__(self):
        self.shared = Shared()
        self.active = 0

    async def process_request(self, connection, request):
        path = request.path.split("?")[0]
        if path in ("/health", "/healthz"):
            return connection.respond(HTTPStatus.OK, f"ok sessions={self.active}/{MAX_SESSIONS}\n")
        if KEY:
            given = request.headers.get("Authorization", "")
            if not hmac.compare_digest(given.encode(), f"Bearer {KEY}".encode()):
                return connection.respond(HTTPStatus.UNAUTHORIZED, "unauthorized\n")
        return None

    async def handle(self, ws):
        send_lock = asyncio.Lock()

        async def send(ev):
            ev = {"event_id": new_id("event"), **ev}
            async with send_lock:
                await ws.send(json.dumps(ev, ensure_ascii=False))

        async def error(message, code="invalid_request_error", event_id=None):
            await send({"type": "error", "error": {"type": code, "code": code, "message": message,
                                                   "event_id": event_id}})

        if self.active >= MAX_SESSIONS:
            await error(f"the recognizer is busy ({MAX_SESSIONS} sessions)", "server_error")
            await ws.close(1013, "busy")
            return
        self.active += 1
        sid, started = new_id("sess"), time.time()
        pool = ThreadPoolExecutor(1, thread_name_prefix=sid)
        loop = asyncio.get_running_loop()
        model, language = MODEL_NAME, LANGUAGE
        eng = None
        try:
            eng = await loop.run_in_executor(pool, Engine, self.shared)
            await send({"type": "session.created", "session": session_object(sid, eng, model, language)})
            while True:
                try:
                    raw = await asyncio.wait_for(ws.recv(), IDLE_S)
                except TimeoutError:
                    await error(f"no events for {IDLE_S:.0f} s", "server_error")
                    break
                if isinstance(raw, bytes):     # raw PCM frames are accepted too
                    for ev in await loop.run_in_executor(pool, eng.append, raw):
                        await send(ev)
                    continue
                try:
                    ev = json.loads(raw)
                except ValueError:
                    await error("not JSON")
                    continue
                kind, eid = ev.get("type"), ev.get("event_id")
                if kind == "input_audio_buffer.append":
                    try:
                        pcm = base64.b64decode(ev.get("audio") or "", validate=True)
                    except ValueError:
                        await error("audio is not base64", event_id=eid)
                        continue
                    for out in await loop.run_in_executor(pool, eng.append, pcm):
                        await send(out)
                elif kind == "input_audio_buffer.commit":
                    for out in await loop.run_in_executor(pool, eng.commit):
                        await send(out)
                elif kind == "input_audio_buffer.clear":
                    await loop.run_in_executor(pool, eng.clear)
                    await send({"type": "input_audio_buffer.cleared"})
                elif kind in ("session.update", "transcription_session.update"):
                    fields, problem = parse_update(ev)
                    if problem:
                        await error(problem, event_id=eid)
                        continue
                    if "rate" in fields:
                        await loop.run_in_executor(pool, eng.set_rate, fields["rate"])
                    tr = fields.get("transcription") or {}
                    model = tr.get("model") or model
                    language = tr.get("language") or language
                    if "turn_detection" in fields:
                        td = fields["turn_detection"]
                        eng.server_vad = None if td is None else {
                            "threshold": float(td.get("threshold", VAD_THRESHOLD)),
                            "silence_ms": int(td.get("silence_duration_ms", 500))}
                    await send({"type": "session.updated" if kind == "session.update"
                                else "transcription_session.updated",
                                "session": session_object(sid, eng, model, language)})
                else:
                    await error(f"unsupported event type {kind!r}", event_id=eid)
        except ConnectionClosed:
            pass
        except Exception as e:  # keep the server up; tell the client
            log.exception("session %s failed", sid)
            try:
                await error(f"internal error: {type(e).__name__}", "server_error")
            except ConnectionClosed:
                pass
        finally:
            self.active -= 1
            pool.shutdown(wait=False)
            if eng is not None:
                log.info("session %s closed: %.1f s audio, %d items, compute %.2f s (rtf %.3f), %.0f s open",
                         sid, eng.audio_s, eng.items, eng.compute_s,
                         eng.compute_s / eng.audio_s if eng.audio_s else 0, time.time() - started)

    async def main(self):
        async with serve(self.handle, "0.0.0.0", PORT, process_request=self.process_request,
                         max_size=16 * 2**20, ping_interval=20, ping_timeout=60) as srv:
            log.info("listening on :%d, model %s, context %d ms, %d thread(s), max %d sessions, key %s",
                     PORT, MODEL_DIR, CONTEXT_MS, THREADS, MAX_SESSIONS, "on" if KEY else "off")
            await srv.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=env("ASR_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(Server().main())
