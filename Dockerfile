FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    DASHBOARD_HOST=0.0.0.0 \
    DASHBOARD_PORT=8765 \
    ENABLE_OS_TOOLS=false \
    TRUST_PROXY_HEADERS=true \
    HIDE_DEV_VERIFICATION_CODE=true \
    ASSISTANT_DB_PATH=/app/data/assistant.db

# PortAudio + build tools for PyAudio (pipecat-ai[local]); Node.js for WhatsApp bridge.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    gnupg \
    portaudio19-dev \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for better Docker layer caching.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source and install project + WhatsApp Node bridge deps.
COPY src ./src
RUN uv sync --frozen --no-dev \
    && cd /app/src/assistant/bridges/whatsapp_node \
    && npm install --omit=dev

RUN mkdir -p /app/data /app/config/credentials

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8765}/api/auth/google/status" || exit 1

CMD ["sh", "-c", "uv run --no-sync assistant --web-only --no-os-tools --dashboard-host 0.0.0.0 --dashboard-port ${PORT:-8765}"]
