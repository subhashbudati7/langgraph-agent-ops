# Changelog — langgraph-agent-ops

## v0.1.0 — 2026-11-27 (draft)

First release: a supervisor/worker multi-agent graph with the ops
layer that makes it safe to run unattended — retry/backoff, cost
budgets, guardrails, JSONL tracing, and a scripted eval suite.

### Supervisor and workers

- Supervisor graph on real LangGraph (`StateGraph`, pluggable
  `Router`/`Worker` protocols) with a deterministic `KeywordRouter`
  for the offline stack; the default worker fires only for tasks
  with no matching keyword.
- `LLMClient` (stdlib-only, OpenAI-compatible chat completions)
  with usage/cost accounting and 429/5xx mapped to transient
  errors; `LLMWorker` plus researcher, summarizer, critic, planner,
  editor, and verifier presets. The verifier checks each claim in
  the prior findings against the evidence and flags unsupported ones
  instead of repeating them.
- `LLMRouter` asks an LLM for the next worker and ends the run on
  any unparseable reply; `RetryingRouter` retries transient router
  failures with backoff and falls back to a fallback router
  (default: done) when attempts run out.
- Supervisor loop guard (`max_steps`): past the cap the graph ends
  with a "supervisor step limit exceeded" error and `run_task`
  reports it while keeping partial results.

### Ops

- Retry/backoff (`RetryPolicy`) and per-run cost budgets
  (`CostBudget`, token and dollar caps) enforced per run;
  `CostBudget.precheck` fails fast on an over-budget estimate
  before a call ever bills.
- Input/output guardrails: blocked-pattern scan (prompt injection,
  SSN-shaped numbers), output length cap, plus OpenAI/AWS-style
  API-key shapes in the output scan. Violating outputs never enter
  graph state or the trace as a success. The HTTP API reports
  guardrail, budget, and step-limit failures as a 200 with an
  `error` field, never a 500 — including blocked inputs.
- JSONL tracing (one record per node invocation) with a trace
  summarizer, per-run JSON reports, and trace retention
  (`prune_traces`, `--keep-days` 30 default).
- Per-run wall-clock `duration_ms` on the outcome, the `/run`
  response, and the run report, so latency is visible without a
  trace file.
- HTTP API: `POST /run`, `GET /health` (liveness), `GET /ready`
  (readiness — lists the workers the supervisor graph can route
  to, so a deploy probe can tell a half-wired app from a serving
  one). Offline-first: the default stack needs no API key.
- `Dockerfile` + `.dockerignore` for the containerized demo
  (`python:3.12-slim`, `[api]` extra, binds `0.0.0.0:8000`,
  healthcheck hits `/ready`). Image build unverified — this VM
  has no Docker.

### Eval

- Scripted agent eval (`agent_ops/eval.py` +
  `evals/agent_golden.json`): 7 scenarios — research-only,
  summary-only, research-then-summary, unmatched-task default
  fallback, blocked-input rejection, verify-only,
  research-then-verify. 7/7 passing; wired into the release gate,
  so a routing regression blocks a merge.

### Verification

- 94 tests passing, ruff clean; release gate
  (`scripts/check_release.py`) 8 steps PASS: ruff, pytest,
  offline demo, trace summary, run report, API smoke, agent eval,
  trace-prune dry run.
- Live demo URL: pending Subhash's hosting choice (see
  `DEPLOY.md`).
