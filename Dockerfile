# syntax=docker/dockerfile:1.2
# Build for linux/amd64 architecture
FROM --platform=linux/amd64 python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

FROM --platform=linux/amd64 python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd -r challenge-user && \
    useradd -r -g challenge-user -u 1000 -d /app -s /sbin/nologin challenge-user

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

COPY --chown=challenge-user:challenge-user . .

RUN mkdir -p /app/artifacts && \
    chown -R challenge-user:challenge-user /app/artifacts

RUN python -c "from challenge.delay_detection_service import train_and_save_model; train_and_save_model('/app/data/data.csv')"

RUN chown -R challenge-user:challenge-user /app

USER challenge-user

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health', timeout=5)" || exit 1

CMD ["uvicorn", "challenge.api:app", "--host", "0.0.0.0", "--port", "8000"]
