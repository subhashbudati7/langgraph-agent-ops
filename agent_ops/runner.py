"""Run a task end to end: guardrails -> graph -> output guardrails."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from agent_ops.graph import Router, build_graph
from agent_ops.guardrails import GuardrailViolation, check_input, check_output
from agent_ops.policies import BudgetExceeded, CostBudget, RetryPolicy
from agent_ops.tracing import TraceRecorder
from agent_ops.workers import Worker, WorkerError


@dataclass
class RunOutcome:
    task: str
    results: list[dict] = field(default_factory=list)
    error: str | None = None
    trace_totals: dict | None = None
    run_id: str | None = None
    duration_ms: float | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def run_task(
    task: str,
    router: Router,
    workers: list[Worker],
    retry: RetryPolicy | None = None,
    budget: CostBudget | None = None,
    trace_path: str | None = None,
    max_steps: int | None = None,
) -> RunOutcome:
    """Run one task through the supervised graph.

    Input guardrail violations propagate (the caller supplied a bad
    task); worker failures, budget breaches, output-guardrail
    violations, and a supervisor step-limit breach are reported on
    the outcome instead, so the caller can log and continue. Output
    guardrails are enforced per worker node, so a violating result
    never enters the graph state or the trace as a success — the
    post-run check here is a belt-and-braces re-check of results
    handed back to the caller. A step-limit breach keeps the partial
    results run so far on the outcome, so the caller can see how far
    the run got before the loop guard fired.
    """
    check_input(task)
    start = time.perf_counter()

    def _finish(outcome: RunOutcome) -> RunOutcome:
        # Wall-clock for the whole run, including routing and retries;
        # trace span latencies sum to less than this when the graph
        # itself has overhead, and the API has no trace to sum from.
        outcome.duration_ms = round((time.perf_counter() - start) * 1000, 3)
        return outcome

    run_id = str(uuid.uuid4()) if trace_path else None
    recorder = TraceRecorder(trace_path, run_id=run_id) if trace_path else None
    app = build_graph(
        router, workers, retry=retry, budget=budget, recorder=recorder,
        max_steps=max_steps,
    )
    try:
        final = app.invoke(
            {"task": task, "route": "", "results": [], "error": None, "steps": 0}
        )
        results = final.get("results", [])
        if final.get("error"):
            return _finish(RunOutcome(
                task=task, results=results, error=final["error"],
                trace_totals=recorder.totals() if recorder else None,
                run_id=run_id,
            ))
        for result in results:
            check_output(result["output"])
    except (WorkerError, BudgetExceeded, GuardrailViolation) as exc:
        return _finish(RunOutcome(
            task=task, error=str(exc),
            trace_totals=recorder.totals() if recorder else None,
            run_id=run_id,
        ))
    return _finish(RunOutcome(
        task=task, results=results,
        trace_totals=recorder.totals() if recorder else None,
        run_id=run_id,
    ))
