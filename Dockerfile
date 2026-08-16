# Minimal, reproducible inference image. Only runtime deps (requirements.txt) are
# installed - no training/dev tooling - to keep the attack surface small.
FROM python:3.11-slim AS base

# Avoid running as root (least privilege).
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

# System deps needed by torch/pillow at runtime; curl for the container HEALTHCHECK.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.3.1 torchvision==0.18.1 \
    && pip install --no-cache-dir -r requirements.txt

# Copy only what the service needs at runtime.
COPY app ./app
COPY src ./src
COPY models ./models

ENV MODEL_PATH=/app/models/model.pt \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
