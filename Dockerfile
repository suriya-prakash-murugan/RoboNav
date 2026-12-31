FROM python:3.10-slim
RUN pip install --no-cache-dir uv==0.11.32
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app

# 1. The libraries: a slow step, repeated only when the lock file changes
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

# 2. Our code: a fast step
COPY src ./src
COPY scripts ./scripts
RUN uv sync --frozen --no-dev --no-cache

RUN useradd robot
USER robot
ENV PATH="/app/.venv/bin:$PATH"
STOPSIGNAL SIGINT
ENTRYPOINT ["python", "scripts/live.py", "--model", "models/champion.zip"]