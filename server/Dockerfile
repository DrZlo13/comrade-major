# GigaAM-v4 recognizer with the OpenAI Realtime transcription protocol (CPU).
FROM python:3.12-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.15.0 torchaudio --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir onnxruntime==1.23.2 soxr==1.2.0 websockets==17.4 silero-vad==6.3 \
    "gigaam @ https://github.com/salute-developers/GigaAM/archive/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d.zip"

FROM base AS export
COPY export_model.py /app/
RUN TQDM_DISABLE=1 python /app/export_model.py /models/v4_rnnt v4_rnnt && rm -rf /root/.cache

FROM base
RUN useradd -r -u 10002 asr
COPY --from=export /models /models
COPY asr_server.py /app/
USER asr
ENV ASR_MODEL_DIR=/models/v4_rnnt ASR_PORT=8000 PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["python", "/app/asr_server.py"]
