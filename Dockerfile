# SHARP - Monocular View Synthesis
# GPU-accelerated Docker image with UI + API + MCP support

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git wget curl ffmpeg libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN ffmpeg -hide_banner -encoders 2>/dev/null | grep -w h264_nvenc

# Ubuntu 22.04 ships a Python 3.11 release candidate that lacks APIs used by PyTorch.
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv venv --managed-python --python 3.11 --seed /opt/sharp-venv
ENV PATH="/opt/sharp-venv/bin:${PATH}"
RUN python -c "import sys; sys.get_int_max_str_digits()"

WORKDIR /app

# Copy requirements first for caching
COPY pyproject.toml README.md ./
COPY src ./src

# Install Python dependencies
RUN python -m pip install --no-cache-dir -e . \
    flask flask-cors flasgger gunicorn \
    fastmcp pillow-heif

# Download model checkpoint
RUN mkdir -p /root/.cache/torch/hub/checkpoints && \
    wget -q https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt \
    -O /root/.cache/torch/hub/checkpoints/sharp_2572gikvuh.pt

# Copy application files
COPY app.py gpu_manager.py mcp_server.py ./
COPY templates ./templates
COPY static ./static

# Create directories
RUN mkdir -p /tmp/sharp/input /tmp/sharp/output
RUN python -c "import app"

ENV PORT=8080
ENV GPU_IDLE_TIMEOUT=300
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
ENV MODEL_PATH=/root/.cache/torch/hub/checkpoints/sharp_2572gikvuh.pt

EXPOSE 8080

CMD ["python", "app.py"]
