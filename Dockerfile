FROM python:3.12-slim

ARG EXTRAS="gcp,dashboard"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN groupadd --gid 10001 evaluator && \
    useradd --uid 10001 --gid evaluator --shell /bin/bash --create-home evaluator

COPY pyproject.toml README.md CHANGELOG.md ./
COPY src ./src
COPY config ./config
COPY data ./data

RUN pip install --no-cache-dir ".[${EXTRAS}]" && \
    mkdir -p /app/runs && \
    chown -R evaluator:evaluator /app

USER evaluator

EXPOSE 8080

ENTRYPOINT ["agent-name-eval"]
CMD ["demo", "--out", "/app/runs/demo"]
