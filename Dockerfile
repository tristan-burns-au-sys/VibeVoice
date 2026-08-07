FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY vibevoice ./vibevoice
COPY demo ./demo

RUN pip install --upgrade pip && pip install -e .

EXPOSE 7860

CMD ["python", "demo/streaming_gradio_demo.py", "--model_path", "microsoft/VibeVoice-Realtime-0.5B", "--device", "cpu", "--port", "7860"]
