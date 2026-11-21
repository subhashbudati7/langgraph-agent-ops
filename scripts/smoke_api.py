#!/usr/bin/env python3
"""API smoke test, run as a step of `scripts/check_release.py`.

Hits the offline demo stack over HTTP — `GET /health`, `GET /ready`,
`POST /run` — through FastAPI's in-process `TestClient`, so no
server or port is needed and the gate stays runnable on any machine
with the `api` extra installed. Exits non-zero on the first failed
check, printing which check failed and why. The live smoke against
a real server (`scripts/serve_api.py`) stays in DEPLOY.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from agent_ops.api import create_app

DEMO_TASK = "search and summarize: quarterly report"


def main() -> int:
    client = TestClient(create_app())

    response = client.get("/health")
    if response.status_code != 200 or response.json() != {"status": "ok"}:
        print(f"FAIL /health: {response.status_code} {response.text}")
        return 1
    print("ok /health 200")

    response = client.get("/ready")
    body = response.json()
    if response.status_code != 200 or body.get("status") != "ready" or not body.get("workers"):
        print(f"FAIL /ready: {response.status_code} {response.text}")
        return 1
    print(f"ok /ready 200, workers={body['workers']}")

    response = client.post("/run", json={"task": DEMO_TASK})
    body = response.json()
    if response.status_code != 200 or body.get("error") is not None:
        print(f"FAIL /run: {response.status_code} {response.text}")
        return 1
    workers = [r["worker"] for r in body.get("results", [])]
    if workers != ["researcher", "summarizer"]:
        print(f"FAIL /run: expected ['researcher', 'summarizer'], got {workers}")
        return 1
    print("ok /run 200, two worker results, no error")

    print("smoke_api: all checks PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
