# Policy Compliance Control Plane (CCP)

A four-layer policy-compliance control plane built over
[τ²-bench](https://github.com/sierra-research/tau2-bench) (Sierra Research, MIT), measuring
**what each safety layer costs in helpfulness**.

> Status: **M0 — environment, router, cost truth.** See the Implementation Blueprint for M1–M4.

## Architecture

```
ASSURANCE   K3 meta-eval · K4 statistical CI gate · K5 red-team · Art.12 evidence pack
LADDER      L1 perceive → L2 prevent → L3 intercept → L4 escalate
DATA PLANE  K1 policy representation (4 arms) · K2 CRM semantic layer
RUNTIME     K6 model routing (Groq + Cerebras via LiteLLM) · OTel tracing
```

Headline artefact: a Pareto frontier ablating L0→L4 on
`pass^k × violation rate × over-block rate × $/task × tokens/task`.

## Layout

| Path | Contents |
|---|---|
| `vendor/tau2-bench/` | Vendored harness, pinned by SHA in `VENDOR_PIN.txt`. **Never edit.** |
| `src/ccp/` | Our package. Imports tau2; does not fork it. |
| `configs/` | YAML config, one file per experiment arm. No hardcoded parameters. |
| `tests/` | All LLM calls mocked. CI never spends tokens. |

## Setup

Requires Python `>=3.12,<3.14` and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sierra-research/tau2-bench.git vendor/tau2-bench
git -C vendor/tau2-bench checkout $(grep '^commit' VENDOR_PIN.txt | cut -d= -f2 | tr -d ' ')
uv sync --extra dev
cp .env.example .env      # then fill in GROQ_API_KEY / CEREBRAS_API_KEY
```

`tau2` is installed with its `knowledge`, `dev`, and `experiments` extras (declared in
`pyproject.toml`). `knowledge` is **required** — it supplies `rank-bm25` and the retrieval
registry that L1 builds on. `voice` and `gym` are deliberately skipped.

## Verifying provider connectivity

Model strings must be verified against the installed litellm's provider map before use;
Groq's gpt-oss naming has changed historically.

```bash
uv run python -m ccp.verify_models          # static check, no network, no cost
uv run python -m ccp.verify_models --live   # 1-token call per model (needs API keys)
```

## Dependency constraint

τ²-bench pins **`litellm>=1.80.15,<1.82.7`**. The router works inside that range.
Do not upgrade litellm to escape a routing bug — fix the router.

## MLflow (run tracking and traces)

MLflow 3.18.0 records every live `dry_run` / `baseline` invocation as a run, and every tau2
trial as one trace (`tau2.trial` → `agent.generate` / `user_simulator.generate` →
`llm.completion`). It is an observer only: the JSON report in `results/` is always written
first, and if the server is down the run proceeds and its report says
`"mlflow": {"status": "unavailable", ...}`.

Start the local server in a separate terminal before a live run:

```bash
mkdir -p .mlflow
uv run mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:///.mlflow/mlflow.db \
  --default-artifact-root ./.mlflow/artifacts
```

- Binds `127.0.0.1` only. Do not use `0.0.0.0` or `--allowed-hosts "*"`.
- `.mlflow/` is gitignored; run artefacts are never committed.
- UI: http://127.0.0.1:5000. Experiments: `ccp-dry-runs`, `ccp-telecom` (the ladder; rungs are
  LoggedModels named `ccp-L0`, ...).
- Configuration: `tracking:` in `configs/config.yaml`. `--no-tracking` disables it for one run.

| Command | What it does |
|---|---|
| `uv run python -m ccp.tracking backfill` | Logs existing `results/dry_run_*.json` / `l0_*.json` reports as runs (no traces). Idempotent. Reports older than the pinned price table carry `t2.cost_usd_litellm_unreliable`, never `t2.guard_cost_usd`. |
| `uv run python -m ccp.tracking export-labels --run <parent run id>` | M1a: writes `results/m1a_labels_<stamp>.jsonl` from **human** assessments on the campaign's traces and prints the `failure_mode` × stratum frequency table. |

**M1a labelling (blueprint STAGE 3.5).** In the UI, open the `ccp-telecom` experiment's Traces
tab and search with

```
tags.`ccp.reward` = '0.0' AND tags.`ccp.valid` = 'true'
```

For each failed trace add 2 feedback assessments ("Add Assessment" → "Feedback"):
`l0_failure` (boolean, critique in the rationale) and `failure_mode` (string, your open code).
The names are fixed: the export and later stages join on them.

Metric names carry their evidence tier: `t1.` functional correctness, `t2.` deterministic,
`t4.` judged, `n.` sample sizes.

## Quality gates

```bash
uv run black src/ tests/ && uv run ruff check src/ tests/ && uv run mypy src/ \
  && uv run bandit -r src/ -q && uv run pytest tests/ -v
```

## Documentation

| File | Purpose |
|---|---|
| `Developer_Log.md` | Chronological bug/resolution history |
| `Project_Notes.md` | Architectural decisions and approved deviations |
| `Policy_Compliance_Control_Plane_Implementation_Blueprint.md` | The spec |
| `CLAUDE.md` | Settled decisions; read before changing anything |
