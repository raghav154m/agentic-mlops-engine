# Image that runs LLM-generated pipeline code. Built automatically on first use,
# or by hand: docker build -t agentic-mlops-sandbox:latest -f docker/sandbox.Dockerfile docker/
FROM python:3.11-slim

COPY sandbox-requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin sandbox

USER sandbox
WORKDIR /work
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp
