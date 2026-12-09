FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    COQUI_TOS_AGREED=1 \
    HF_HOME=/app/models_cache \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu && \
    grep -vE "^(sounddevice|torch|torchaudio)" requirements.txt > req_cloud.txt && \
    pip install --no-cache-dir -r req_cloud.txt six torchcodec

COPY backend/ ./backend/
COPY voice_profiles/ ./voice_profiles/
RUN mkdir -p /app/outputs /app/models_cache

EXPOSE 7860
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
