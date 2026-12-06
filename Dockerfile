FROM ghcr.io/astral-sh/uv:0.12.19-python3.12-trixie-slim

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group rerank-local --no-install-project

COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group rerank-local

ENV PATH="/app/.venv/bin:$PATH"

RUN useradd --no-create-home appuser && mkdir -p /index && chown appuser /index
USER appuser

EXPOSE 8000
CMD ["uvicorn", "kant4.app.api:create_api_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
