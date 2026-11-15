#!/usr/bin/env python3
"""Run the scripted agent eval scenarios against the offline stack.

Loads a scenarios JSON file (default `evals/agent_golden.json`),
runs each scenario through the same deterministic demo stack as
`scripts/demo.py`, and prints PASS/FAIL per scenario plus the
overall score. Exits 1 when the score falls below `--min-score`
(default 1.0 — every scenario must pass), so the release check can
gate on it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_ops.eval import load_scenarios, run_agent_eval
from agent_ops.graph import KeywordRouter
from agent_ops.policies import CostBudget, RetryPolicy
from agent_ops.workers import FakeWorker


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default="evals/agent_golden.json")
    parser.add_argument("--min-score", type=float, default=1.0)
    args = parser.parse_args()

    scenarios = load_scenarios(args.scenarios)
    workers = [
        FakeWorker(name="researcher", output="research notes: revenue up 12%"),
        FakeWorker(name="summarizer", output="summary: revenue up 12% on strong demand"),
        FakeWorker(name="verifier", output="supported: revenue up 12% (research notes)"),
    ]
    summary = run_agent_eval(
        scenarios,
        KeywordRouter(
            {"search": "researcher", "summarize": "summarizer", "verify": "verifier"},
            default="summarizer",
        ),
        workers,
        retry=RetryPolicy(max_attempts=3),
        budget=CostBudget(max_tokens=1000, max_cost_usd=1.0),
    )
    for result in summary["results"]:
        status = "PASS" if result["passed"] else "FAIL"
        detail = f"ran {result['actual_workers']}"
        if result["error"]:
            detail += f", error: {result['error']}"
        print(f"{status} {result['name']} ({detail})")
    print(f"score: {summary['passed']}/{summary['total']} = {summary['score']:.2f}")
    return 0 if summary["score"] >= args.min_score else 1


if __name__ == "__main__":
    raise SystemExit(main())
