FROM python:3.10-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    HOME=/home/app

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --group api \
    && uv cache clean

COPY app/ ./app/

RUN useradd --create-home --uid 1000 app \
    && chown app:app /app

USER app
EXPOSE 55000

ENTRYPOINT ["fastapi", "run", "app/api.py"]
CMD ["--host", "0.0.0.0", "--port", "55000"]