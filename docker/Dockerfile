# 3.11, not 3.12: language-tool-python 2.8.1 imports distutils, removed in 3.12.
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Fetch the NLTK corpora at build time so the container never downloads at
# request time. The app falls back to regex processing if this ever fails.
RUN python -m scripts.setup_nltk || true
ENV NLTK_AUTO_DOWNLOAD=0

RUN mkdir -p uploads/resumes uploads/audio uploads/video uploads/reports instance

ENV FLASK_APP=run.py
ENV FLASK_ENV=production

EXPOSE 5000

# Hosts like Render set $PORT; fall back to 5000 for docker-compose. One worker
# so start-up seeding never races on the SQLite file.
CMD gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120 run:app
