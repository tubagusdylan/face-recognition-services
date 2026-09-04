# Use an official lightweight Python 3.12 image
FROM python:3.12-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODELS_ROOT=/app/models \
    API_KEY=secret-key-change-me \
    GALLERY_STORE_PATH=/app/data/face-galleries.json \
    DEFAULT_SITE_CODE=HOTEL-HADITH \
    GALLERY_MAX_AGE_SECONDS=900 \
    SIM_THRESHOLD=0.80

WORKDIR /app

# Install system dependencies required for OpenCV, ONNX Runtime, and package builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt /app/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . /app/

RUN mkdir -p /app/data && chmod 700 /app/data

# Pre-download and cache model weights (buffalo_l and MiniFASNetV2) into the docker image layer.
# This prevents downloading model files at container startup, ensuring instantaneous startup.
RUN python download_models.py

# Expose port 8000
EXPOSE 8000

# Run using Gunicorn with Uvicorn workers for production-grade concurrency
CMD ["gunicorn", "-w", "2", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8000", "main:app"]
