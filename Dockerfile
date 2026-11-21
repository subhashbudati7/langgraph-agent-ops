# Containerized demo for the Nov 27 deploy: serves the offline stack
# (no key needed) or real LLM workers when LLM_API_KEY is set.
# Build and run on a Docker host — this VM has none, so the image
# build itself is unverified here; see DEPLOY.md section 2.
FROM python:3.12-slim

WORKDIR /app

# Install the package + API extra first, so this layer caches
# across source edits.
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir ".[api]"

COPY agent_ops ./agent_ops
COPY scripts ./scripts

ENV API_HOST=0.0.0.0 API_PORT=8000 PYTHONUNBUFFERED=1

EXPOSE 8000

# Readiness probe for the host: /ready 200 means the supervisor
# graph built and the workers are routable.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready').status == 200 else 1)"

CMD ["python", "scripts/serve_api.py"]
