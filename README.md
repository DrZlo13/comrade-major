# comrade-major

A CPU speech recognizer for Russian (and English) built on [GigaAM-v4](https://github.com/salute-developers/GigaAM). It speaks the OpenAI Realtime transcription protocol over WebSocket.

It was made for the voice input of the [hqc](https://github.com/DrZlo13/HQC) hub (`HQC_ASR_URL`), and any client of OpenAI's `/v1/realtime?intent=transcription` should work with it too.

## How it works

```
PCM16 (8–48 kHz) -> resample to 16 kHz -> Silero VAD
   speech -> streaming GigaAM-v4 RNN-T (160 ms lookahead)    -> ...transcription.delta
   item end -> the item's audio once more, full context        -> ...transcription.completed
```

- Deltas come from the streaming decoder as the speech arrives.
- The `completed` transcript re-decodes the whole item with full context. On our test set this is 2–3 WER points better than the streamed text. The `e2e` head adds punctuation and capitalization.
- With `turn_detection: null` (manual commits, as the hqc hub sends), a pause of 0.7 s, or one of 0.3 s after 10 s of speech, splits the audio into items. This keeps the full-context pass short (30 s at most), so the final text after the last commit comes in 0.1–0.4 s instead of 1.5–2 s for a long item. An item with less than 250 ms of voiced audio (a click, a breath) gets an empty transcript. Continuous speech with no such pauses still makes long items, so the final pass of an item longer than about 6 s is cut at its quietest frames (by the VAD) into pieces, which are decoded in parallel and joined: 25 s of speech without pauses is finalized in about 0.9 s instead of 3 s on 4 cores. These internal splits send no `input_audio_buffer.committed`; only the client's `commit` does.
- With `turn_detection: {"type": "server_vad"}`, each turn becomes an item, with `speech_started`, `speech_stopped` and `committed`, like OpenAI.
- The weights are loaded once and shared. Each session keeps its own decoder state and runs its own thread with one ONNX thread.

## Protocol subset

Client → server:
- `session.update`, GA shape: `session.audio.input.{format: {type: "audio/pcm", rate}, transcription: {model, language}, turn_detection}`.
- `transcription_session.update`, beta shape: `input_audio_format: "pcm16"`, `input_audio_transcription`, `turn_detection`.
- A top-level `model` (vLLM style) is accepted too.
- `input_audio_buffer.append` (base64 PCM16 LE mono). Raw binary frames are also accepted.
- `input_audio_buffer.commit`, `input_audio_buffer.clear`.

Server → client:
- `session.created` (with a `session` object, so the hqc hub picks the OpenAI dialect).
- `session.updated`.
- `input_audio_buffer.committed`, `input_audio_buffer.cleared`.
- `input_audio_buffer.speech_started` and `input_audio_buffer.speech_stopped` (server_vad only).
- `conversation.item.input_audio_transcription.delta`, `conversation.item.input_audio_transcription.completed`.
- `error`.

A commit with no speech in the buffer answers an empty `completed` instead of an error.

`GET /health` returns `ok sessions=N/MAX`.

## Run

```sh
cd server
docker build -t comrade-major .      # exports the ONNX model during the build (~2.7 GB image)
docker run -p 8000:8000 -e ASR_KEY=secret comrade-major
python ws_client.py ws://localhost:8000/v1/realtime some.wav --key secret
```

| Variable | Default | Meaning |
|---|---|---|
| `ASR_KEY` | unset | if set, the handshake must carry `Authorization: Bearer <key>` (401 otherwise) |
| `ASR_PORT` | `8000` | |
| `ASR_MAX_SESSIONS` | `3` | further sessions get an `error` ("busy") and close 1013 |
| `ASR_CONTEXT_MS` | `160` | streaming lookahead: 160, 320 or 640; word latency (median / p90) 0.25/0.43 s, 0.36/0.61 s, 0.55/0.88 s; 160 costs about 1.3x the CPU of 320 |
| `ASR_HEAD` | `e2e` | `e2e`: punctuated text; `raw`: lowercase words, numbers as words |
| `ASR_THREADS` | `1` | ONNX threads per call; more is slower for the small streaming chunks |
| `ASR_VAD_THRESHOLD` | `0.5` | Silero speech probability |
| `ASR_PREFIX_MS` | `300` | audio kept before the detected start of speech |
| `ASR_PAUSE_MS` / `ASR_SOFT_MAX_S` / `ASR_SOFT_PAUSE_MS` / `ASR_HARD_MAX_S` | `700` / `10` / `300` / `30` | item splitting in manual mode |
| `ASR_MIN_SPEECH_MS` | `250` | items with less voiced audio get an empty transcript |
| `ASR_PIECE_S` / `ASR_FULL_WORKERS` | `6` / `4` | piece length and threads of the parallel full-context pass |
| `ASR_IDLE_S` | `120` | close a session with no events for this long |
| `ASR_MODEL_NAME` / `ASR_LANGUAGE` | `gigaam-v4` / `ru` | only echoed in the session object |

For the hqc hub, set:
- `HQC_ASR_URL=ws://<host>:8000/v1/realtime`
- `HQC_ASR_KEY=<key>`
- `HQC_ASR_MODEL=gigaam-v4` (optional)

The default rate of 24 kHz is fine.

## Numbers

All numbers come from 37 dictation phrases read into a MacBook microphone (`bench/script.md`). The WER uses the raw head, so punctuation is ignored. Speed was measured on 4 vCPUs of a Ryzen 9 7945HX (Zen 4).

| | full context | streaming 320 ms | memory |
|---|---|---|---|
| GigaAM-v4 FP32 | 12.2 | 14.8 | ~1.3 GB idle, ~1.7 GB with 3 sessions |
| GigaAM-v4 INT8 (MatMul only) | 14.8 | 16.0 | ~1 GB |
| GigaAM-Multilingual-v2 | 13.5 | 16.0 | about 2x slower |

Speed of the whole pipeline with FP32 and one ONNX thread:
- about 0.3 CPU-seconds per second of audio per session; three concurrent sessions keep up with real time;
- the first delta comes about 0.6 s after speech starts;
- the final `completed` comes 0.5–0.6 s after the commit.

English terms inside Russian speech are the weak spot: about 40% WER on that block, for example "Селера Вад" for Silero VAD.

`bench/` holds the scripts that produced these numbers. The recordings and the models are not in the repository.

## License

MIT. GigaAM (weights and code) is MIT as well; Silero VAD is MIT.
