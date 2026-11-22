# langgraph-agent-ops

Multi-agent workflow with production ops: a supervisor routes tasks to
worker agents, and every worker call runs under retry/backoff, a cost
budget, input/output guardrails, and a JSONL trace.

## Problem

Multi-agent demos usually show the happy path: one supervisor, a few
workers, no failures. Production runs need the opposite — workers fail
transiently, costs run away, bad inputs slip through, and nobody can
reconstruct what happened after the fact. This project is the ops layer
that makes a supervisor/worker graph safe to run unattended.

## Architecture

```
task ──► guardrails (input) ──► supervisor ──► worker ──┐
                                        │               │
                                        └──── loop ─────┘
                                            │
                                   guardrails (output)
                                            │
                                   trace (JSONL) + budget
```

- **Supervisor** (`agent_ops/graph.py`): a LangGraph `StateGraph` that
  routes each task to a worker and decides, from the worker's result,
  whether to route again or finish. Routing is a pluggable `Router`
  protocol; the built-in `KeywordRouter` is deterministic and offline
  (its `default` worker fires only for tasks with no matching keyword).
  `build_graph(..., max_steps=N)` caps supervisor decisions: past the
  cap the graph ends with a "supervisor step limit exceeded" error
  instead of looping forever, and `run_task()` reports it while keeping
  the partial results run so far.
- **Workers** (`agent_ops/workers.py`): a `Worker` protocol returning a
  `WorkerResult` (output, tokens used, cost). `FakeWorker` stands in for
  real agents in tests and demos; it never calls an LLM.
- **LLM workers** (`agent_ops/llm.py`): `LLMClient` (stdlib-only,
  OpenAI-compatible chat completions with usage/cost accounting and
  429/5xx mapped to transient errors), `LLMWorker`, and
  researcher/summarizer/critic/planner/editor/verifier presets. The
  verifier checks each claim in the prior findings against the
  evidence and flags unsupported ones instead of repeating them.
  `LLMRouter` (`graph.py`) asks an LLM for the next worker and ends
  the run on any unparseable reply; `RetryingRouter` retries transient
  router failures with backoff and falls back to a fallback router
  (default: done) when attempts run out. `CostBudget.precheck` fails
  fast on an over-budget estimate before a call ever bills.
- **Policies** (`agent_ops/policies.py`): `RetryPolicy` (max attempts,
  exponential backoff) and `CostBudget` (token and dollar caps) enforced
  per run, with `BudgetExceeded` raised before a call that would blow
  the budget.
- **Guardrails** (`agent_ops/guardrails.py`): input/output checks —
  blocked-pattern scan, output length cap — raising
  `GuardrailViolation` instead of letting bad content through.
  Outputs are checked inside the graph node, so a violating result
  (SSN-shaped number, OpenAI/AWS-style key) never enters state or
  the trace as a success; `run_task()` reports the violation on the
  outcome. Input violations still propagate from `run_task()`, and
  the API catches them so a blocked task returns a 200 with an
  `error` field, never a 500.
- **HTTP API** (`agent_ops/api.py`): `POST /run` runs a task through
  the supervisor graph, `GET /health` is the liveness probe, and
  `GET /ready` is the readiness probe — it returns the workers the
  supervisor graph was built with, so a deploy probe can tell a
  half-wired app from a serving one. Offline-first — the default stack
  (guardrail, budget, step limit) are reported as a 200 with an
  `error` field, never a 500. `scripts/serve_api.py` serves the API,
  wiring real LLM workers when `LLM_API_KEY` is set.
  `create_app(..., max_steps=N)` passes the loop guard through to
  runs served over HTTP.
- **Agent eval** (`agent_ops/eval.py`, `evals/agent_golden.json`):
  scripted scenarios scored against a stack — expected worker order
  plus success or expected-error text — run by
  `scripts/run_agent_eval.py` (exit 1 below `--min-score`, default
  1.0). The golden set covers research-only, summary-only,
  research-then-summary, unmatched-task default fallback,
  blocked-input rejection, plus verify-only and
  research-then-verify. The eval is a step in
  `scripts/check_release.py`, so a routing regression blocks a merge.
- **Settings** (`agent_ops/settings.py`): one place reads every env
  var the scripts use — `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`,
  `API_HOST`, `API_PORT`, `MAX_COST_USD`, `MAX_TOKENS`,
  `RETRY_MAX_ATTEMPTS`, `MAX_STEPS` — with the old hardcoded values
  as defaults, clear errors naming the variable on bad values, and
  the key hidden from repr. `serve_api.py` and `demo_llm.py` build
  from `Settings.from_env()`.
- **Tracing** (`agent_ops/tracing.py`): one JSON record per node
  invocation (node, status, tokens, cost, latency) appended to a JSONL
  file, so any run can be replayed from its trace. `prune_traces()`
  (plus `scripts/prune_traces.py`, `--keep-days`, `--dry-run`)
  deletes `*.jsonl` trace files older than 30 days and leaves other
  files alone; the release gate dry-runs it on every check.
- **Runner** (`agent_ops/runner.py`): `run_task()` wires the pieces in
  order: input guardrails → graph → output guardrails → trace.

## Ops table (week 1, offline stack)

| Concern | Mechanism | Status |
| --- | --- | --- |
| Routing | Supervisor + `KeywordRouter` | Done |
| Retries | `RetryPolicy`, exponential backoff | Done |
| Cost caps | `CostBudget` per run | Done |
| Guardrails | Input/output checks | Done |
| Tracing | JSONL spans per node | Done |
| Trace summarizer | Per-run/node totals from JSONL (`scripts/summarize_trace.py`) | Done |
| Trace retention | Prune `*.jsonl` older than 30 days (`scripts/prune_traces.py`) | Done |
| Run report | JSON report per run (`scripts/run_report.py`) | Done |
| Real LLM workers | OpenAI-compatible client | Done |
| LLM routing | `LLMRouter` with fail-to-done | Done |
| Router retry | `RetryingRouter`, backoff + fallback | Done |
| Pre-call budget estimate | `CostBudget.precheck` | Done |
| Output guardrails in-graph | Checked per worker node, key scan | Done |
| HTTP API | `POST /run`, `GET /health`, `GET /ready` (offline stack) | Done |
| Containerized demo | `Dockerfile`, `HEALTHCHECK` on `/ready` (build unverified, no Docker host) | Done |
| API smoke in gate | `scripts/smoke_api.py`: `/health`, `/ready`, `/run` | Done |
| Loop guard | `max_steps` caps supervisor decisions, error + partial results | Done |
| Agent eval suite | 7 golden scenarios, gated in `check_release.py` | Done |
| Settings | Env-driven config, key hidden from repr | Done |
| Input guardrails on API | Blocked input returns 200 with `error`, never 500 | Done |
| Run duration | `duration_ms` on outcome, `/run` response, run report | Done |
| Live demo | Hosted API | Planned (Nov 27 deploy) |

## Run it

```bash
pip install -e ".[dev]"
python scripts/demo.py --task "summarize: quarterly report"
python scripts/summarize_trace.py --trace-path traces/demo.jsonl
python scripts/run_agent_eval.py  # 7 golden scenarios, all must pass
python -m pytest
ruff check .
```

Score the agent against its golden scenarios (routing, default
fallback, blocked input) — exit 1 if any scenario fails:

```bash
python scripts/run_agent_eval.py
# PASS research-only (ran ['researcher'])
# ...
# score: 7/7 = 1.00
```

Summarize any JSONL trace after a run — per run and per worker node,
with `--json` for machine-readable output and `--run-id` to filter to
one run:

```bash
python scripts/run_report.py
# run <id>: ok, 2 workers, 20 tokens, $0.002000, 0.093 ms
# report: reports/<id>.json
```

`run_report.py` runs the offline demo stack and writes a `RunReport`
JSON (outcome + per-node trace summary) to `reports/<run_id>.json`;
reports are git-ignored run artifacts.

Serve the same graph over HTTP (offline stack, no key needed):

```bash
pip install -e ".[api]"
python scripts/serve_api.py  # POST localhost:8000/run
curl -X POST localhost:8000/run -d '{"task": "summarize: quarterly report"}'
```

With an OpenAI-compatible key, the same ops layer runs real workers:

```bash
LLM_API_KEY=... LLM_MODEL=gpt-4o-mini python scripts/demo_llm.py
```

`demo_llm.py` refuses to run without `LLM_API_KEY` set, and never logs
the key. `serve_api.py` likewise serves the offline stack when the
key is unset, and real LLM workers (planner, researcher, summarizer,
editor, verifier) when it is.

## Status

Week 1 (Oct 31, 2026): scaffold, supervisor graph, policies,
guardrails, tracing, and offline demo runner. All tests pass on the
offline stack; no LLM calls are made anywhere in this release.

Week 2 (Nov 7, 2026): router retry with fallback, output guardrails
enforced per worker node (PII + leaked-key scan), planner/editor
worker presets, and a FastAPI `/run` endpoint with an offline-first
serve script. 45 tests passing, ruff clean; the API was verified
live against the offline stack.

Week 3 (Nov 8, 2026): observability — trace summarizer
(`agent_ops/summary.py` + `scripts/summarize_trace.py`, per-run and
per-node totals, skips malformed lines), JSON run reports
(`agent_ops/report.py` + `scripts/run_report.py`, one report per
run), `scripts/check_release.py` one-command pre-merge gate, and a
`DEPLOY.md` runbook for the Nov 27 deploy. 64 tests passing, ruff
clean; API smoke re-verified live (`/health` 200, `/run` 200 with
two worker results, no error).

Week 4 (Nov 14, 2026): supervisor loop guard (`max_steps` on
`build_graph`/`run_task`/`create_app`, error + partial results on
breach), scripted agent eval (`agent_ops/eval.py` +
`evals/agent_golden.json`, 5/5, now a step in the release gate),
and env-driven `Settings` (`agent_ops/settings.py`, key hidden from
repr) wired into `serve_api.py` and `demo_llm.py`. The eval exposed
a `KeywordRouter` bug — the default worker also fired after keyword
workers had run, so a search-only task ran the summarizer too — now
fixed: the default fires only for tasks with no matching keyword.
83 tests passing, ruff clean; release gate all 6 steps PASS.

Week 5 (Nov 15, 2026): verifier LLM worker preset (checks each claim
in the prior findings against the evidence, flags UNSUPPORTED ones),
golden set 5 → 7 with verify-only and research-then-verify scenarios,
and trace retention (`prune_traces()` + `scripts/prune_traces.py`,
`--keep-days` 30, `--dry-run`) dry-run by the release gate. 86 tests
passing, ruff clean; release gate all 7 steps PASS.

Week 6 (Nov 21, 2026): deploy prep — `GET /ready` readiness probe
distinct from `/health` (lists the workers the supervisor graph can
route to, so a deploy probe can tell a half-wired app from a serving
one), `Dockerfile` + `.dockerignore` for the containerized demo
(image build unverified: this VM has no Docker; the healthcheck hits
`/ready`), and an in-process API smoke (`scripts/smoke_api.py`,
`/health` + `/ready` + `/run`) as an 8th step in the release gate.
89 tests passing, ruff clean; release gate all 8 steps PASS.

Week 7 (Nov 22, 2026): pre-deploy fixes — blocked inputs (injection
or SSN-shaped number in the task) no longer 500 on `POST /run`; the
endpoint catches the input `GuardrailViolation` and returns a 200
with an `error` field, like every other guardrail failure (2 new
tests). Per-run wall-clock `duration_ms` on the outcome, the `/run`
response, and the run report, so latency is visible without a trace
file. `CHANGELOG.md` release-notes draft for v0.1.0. 94 tests
passing, ruff clean; release gate all 8 steps PASS. Deploy target
Nov 27; live demo hosting still his call.
