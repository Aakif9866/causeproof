FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project
COPY src src
RUN uv sync --locked --no-dev
RUN useradd -m app && chown app /app
USER app
EXPOSE 8000
CMD ["/app/.venv/bin/causeproof", "serve", "--demo", "--host", "0.0.0.0"]
