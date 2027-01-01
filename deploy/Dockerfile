# Build from repo root: docker build -f deploy/Dockerfile .
FROM python:3.11-slim

# System libraries required by MediaPipe, OpenCV, and MP4 decoding on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Non-root UID 1000 user required by Hugging Face Spaces Docker runtime
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    MPLCONFIGDIR=/home/user/.cache/matplotlib

WORKDIR $HOME/app

# Pre-install CPU-only PyTorch wheels (~200 MB vs ~2.5 GB CUDA) for 2-vCPU Spaces
RUN pip install --no-cache-dir "torch>=2.2.0" "torchvision>=0.17.0" --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements.txt $HOME/app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . $HOME/app

EXPOSE 8501

CMD ["streamlit", "run", "apps/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
