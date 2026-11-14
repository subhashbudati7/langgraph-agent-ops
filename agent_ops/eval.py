"""Scripted eval scenarios for the supervisor graph.

Runs a fixed set of tasks through a stack (router + workers) and
scores each scenario: did the expected workers run, in order, and
did the run succeed — or fail with the expected error? This is the
project's own regression suite for routing, guardrails, and budgets:
the offline-stack analogue of the RAG project's golden set, and a
step in the release check so a routing regression blocks a merge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from agent_ops.graph import Router
from agent_ops.guardrails import GuardrailViolation
from agent_ops.policies import CostBudget, RetryPolicy
from agent_ops.runner import run_task
from agent_ops.workers import Worker


@dataclass(frozen=True)
class EvalScenario:
    """One scripted run: task, expected worker order, expected outcome."""

    name: str
    task: str
    expected_workers: list[str]
    expect_error: str | None = None  # substring of the expected error; None = expect success

    @classmethod
    def from_dict(cls, data: dict) -> EvalScenario:
        return cls(
            name=data["name"],
            task=data["task"],
            expected_workers=list(data.get("expected_workers", [])),
            expect_error=data.get("expect_error"),
        )


def load_scenarios(path: str | Path) -> list[EvalScenario]:
    """Load scenarios from a JSON file holding a list of scenario objects."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise TypeError(f"eval scenarios file must hold a JSON list: {path}")
    return [EvalScenario.from_dict(item) for item in data]


def run_agent_eval(
    scenarios: list[EvalScenario],
    router: Router,
    workers: list[Worker],
    retry: RetryPolicy | None = None,
    budget: CostBudget | None = None,
) -> dict:
    """Run every scenario through the stack; return a score summary.

    Each result records the scenario name, whether it passed, the
    workers that actually ran (in order), and the error if any.
    Input-guardrail violations raise out of `run_task`, so they are
    caught here and treated as the run's error — a scenario that
    expects a blocked input can then pass on its error text.
    """
    results = []
    for scenario in scenarios:
        try:
            outcome = run_task(
                scenario.task, router, workers, retry=retry, budget=budget
            )
            actual = [r["worker"] for r in outcome.results]
            error = outcome.error
        except GuardrailViolation as exc:
            actual, error = [], str(exc)
        if scenario.expect_error is None:
            passed = error is None and actual == scenario.expected_workers
        else:
            passed = error is not None and scenario.expect_error in error
        results.append(
            {
                "name": scenario.name,
                "passed": passed,
                "expected_workers": scenario.expected_workers,
                "actual_workers": actual,
                "error": error,
            }
        )
    passed = sum(1 for r in results if r["passed"])
    return {
        "total": len(results),
        "passed": passed,
        "score": (passed / len(results)) if results else 0.0,
        "results": results,
    }
