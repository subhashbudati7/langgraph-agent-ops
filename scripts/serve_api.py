#!/usr/bin/env python3
"""Serve the supervisor graph over HTTP (uvicorn).

Without LLM_API_KEY, serves the offline stack: keyword router plus
fake workers, so the endpoint works with no key and no network. With
LLM_API_KEY set, serves the real LLM workers (researcher, summarizer,
planner, editor) under an LLM router wrapped in RetryingRouter, with
the same retry, budget, guardrail, and tracing ops as the demos.

All knobs come from `agent_ops.settings.Settings` (see that module
for the variable names and defaults).

Run:  python scripts/serve_api.py
Then: curl -X POST localhost:8000/run -d '{"task": "summarize: quarterly report"}'
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn

from agent_ops.api import create_app
from agent_ops.graph import LLMRouter, RetryingRouter
from agent_ops.llm import (
    LLMClient,
    editor_worker,
    planner_worker,
    researcher_worker,
    summarizer_worker,
)
from agent_ops.policies import CostBudget, RetryPolicy
from agent_ops.settings import Settings


def build_app(settings: Settings | None = None):
    settings = settings or Settings.from_env()
    if not settings.llm_api_key:
        print("LLM_API_KEY not set — serving the offline demo stack.")
        return create_app()
    client = LLMClient(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )
    workers = [
        planner_worker(client),
        researcher_worker(client),
        summarizer_worker(client),
        editor_worker(client),
    ]
    router = RetryingRouter(
        LLMRouter([w.name for w in workers], client.complete),
        max_attempts=settings.retry_max_attempts,
    )
    print(f"serving LLM workers {[w.name for w in workers]} with model {client.model}.")
    return create_app(
        router=router,
        workers=workers,
        retry=RetryPolicy(max_attempts=settings.retry_max_attempts),
        budget=CostBudget(
            max_tokens=settings.max_tokens, max_cost_usd=settings.max_cost_usd
        ),
        max_steps=settings.max_steps,
    )


def main() -> int:
    settings = Settings.from_env()
    uvicorn.run(build_app(settings), host=settings.api_host, port=settings.api_port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
