# Throwaway image for the ASR CPU bench on dmz-edge.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg time && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.15.0 torchaudio --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir onnxruntime==1.23.2 soundfile numpy jiwer num2words \
    "gigaam @ https://github.com/salute-developers/GigaAM/archive/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d.zip"
WORKDIR /bench
