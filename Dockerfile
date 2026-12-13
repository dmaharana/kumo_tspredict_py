FROM python:3.12-slim AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6.8 /uv /usr/local/bin/uv

WORKDIR /build
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# Build the project wheel
RUN uv build --wheel --out-dir /dist

# Install CPU-only PyTorch first so CUDA/nvidia wheels are not pulled,
# then install locked kumo-forecast and the built project wheel.
RUN uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python --no-cache \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.7.0" \
    && uv pip install --python /opt/venv/bin/python --no-cache \
        "kumo-forecast @ git+https://github.com/NVIDIA/Kumo-TS.git@ad459475d1302fc8365e7117e39837a8ecb6a7e3#subdirectory=Kumo-Forecast" \
        /dist/kumo_tspredict-*.whl

FROM python:3.12-slim

COPY --from=builder /opt/venv /opt/venv
COPY checkpoints/kumo-forecast-1.2.0 /app/models/kumo-forecast-1.2.0

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    KUMO_IMPUTE_CKPT=/app/models/kumo-forecast-1.2.0

WORKDIR /data
EXPOSE 8000
CMD ["uvicorn", "kumo_tspredict.api:app", "--host", "0.0.0.0", "--port", "8000"]
