FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY evals ./evals

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[gcp]" \
    && useradd --create-home --shell /bin/bash appuser

USER appuser

ENTRYPOINT ["dm-cli"]
CMD ["--help"]
