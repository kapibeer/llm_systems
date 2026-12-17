FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv/project
COPY project/pyproject.toml project/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project && useradd --create-home --uid 10001 bot
COPY project/ ./
COPY games_rules/ /srv/games_rules/
RUN mkdir -p .local && chown bot:bot .local
USER bot
ENTRYPOINT ["/srv/project/.venv/bin/python", "-m", "app.main"]
CMD ["bot"]
