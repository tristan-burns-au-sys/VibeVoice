FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=https://download.pytorch.org/whl/cpu \
    PIP_EXTRA_INDEX_URL=https://pypi.org/simple

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY vibevoice ./vibevoice
COPY demo ./demo

RUN pip install --upgrade pip \
    && pip install --prefer-binary "torch==2.2.2" \
    && pip install --prefer-binary \
        "numpy<2" \
        "accelerate==1.6.0" \
        "transformers==4.51.3" \
        "datasets==3.5.0" \
        "peft" \
        "llvmlite>=0.40.0" \
        "numba>=0.57.0" \
        "diffusers==0.33.1" \
        "tqdm" \
        "numpy" \
        "scipy" \
        "librosa" \
        "ml-collections" \
        "absl-py" \
        "gradio==5.50.0" \
        "av" \
        "aiortc" \
    && pip install -e . --no-deps

EXPOSE 7860

CMD ["python", "demo/streaming_gradio_demo.py", "--model_path", "microsoft/VibeVoice-Realtime-0.5B", "--device", "cpu", "--port", "7860"]
