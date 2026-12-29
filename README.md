# Policy Compliance Control Plane (CCP)

A four-layer policy-compliance control plane built over
[τ²-bench](https://github.com/sierra-research/tau2-bench) (Sierra Research, MIT), measuring
**what each safety layer costs in helpfulness**.

> Status: **T0 done, M1a next.** Agent and simulated customer: `gpt-oss-120b` on DeepInfra. No L0
> result exists yet. See the Implementation Blueprint (v3.2) for the milestones.

## Architecture

```
ASSURANCE   K3 meta-eval · K4 statistical CI gate · K5 red-team · Art.12 evidence pack
LADDER      L1 perceive → L2 prevent → L3 intercept → L4 escalate
DATA PLANE  K1 policy representation (2 arms) · K2 CRM semantic layer
RUNTIME     K6 model routing (DeepInfra via LiteLLM) · OTel tracing
```

| Layer | What it does |
|---|---|
| L1 | Gives the agent the policy: in full with prompt cache, or by headings |
| L2 | Corrected support manual that says which tools belong to the customer |
| L3 | Guard on the call that transfers to a human, measured against a placebo. Built only if test T0 leaves more than 30% needless transfers |
| L4 | Hands the case to a human and waits for the answer |

Headline artefact: a Pareto frontier ablating L0→L4 on
`compliant success × R1–R5 breach rate × needless and missed transfers × $/task × tokens/task`.

**Compliant success** is the share of trials that solve the task and break none of the policy rules
R1 to R5. A **needless** transfer hands a solvable task to a human. A **missed** transfer keeps a
task that a human had to take.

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
cp .env.example .env      # then fill in GROQ_API_KEY / CEREBRAS_API_KEY / DEEPINFRA_API_KEY
```

`tau2` is installed with its `knowledge`, `dev`, and `experiments` extras (declared in
`pyproject.toml`). `knowledge` is **required** — it supplies `rank-bm25` and the retrieval
registry that L1 builds on. `voice` and `gym` are deliberately skipped.

## Costs

Prices are read from the hosts, never typed. Every `dry_run` and `baseline` command prints the
current price and expected cost of each component first, and the actual cost at the end. A live
run is refused if a price rose by more than 10%, or if it would pass the project budget
(`cost.project_max_usd`, 25 USD).

| Command (free, no model call) | What it does |
|---|---|
| `python -m ccp.prices` | Live prices next to the accepted ones |
| `python -m ccp.prices --refresh` | Accepts the live prices: rewrites `configs/prices.json`, keeps the old ones in its history |
| `python -m ccp.costs` | Cost of every run so far and the budget left. `--by component`, `model` or `day`; `--run TEXT` filters; `--json` |
| `python -m ccp.costs --forecast` | Expected cost of the planned campaign at today's prices |

Totals are list prices times reported tokens, not an invoice. Free-tier calls are billed at
nothing, and a call that got no answer is counted at the most it could cost (marked `timed_out`).

## Runs and scoring

Run these with the project environment active (`source .venv/bin/activate`).

| Command | What it does |
|---|---|
| `python -m ccp.dry_run` | Plan and cost of one T-DEV trial. Add `--live` to run it (paid) |
| `python -m ccp.baseline --phase pilot` | Plan and cost of one arm, 1 trial per task. `--phase full` continues to k=3. Add `--live` to run (paid). For L0-dev use `ccp.l0_dev` |
| `python -m ccp.fitness probe`, `trial`, `compare`, `decide` | M0b, in this order: effort check at 3 levels, 1 trial per agent (`compare --default-only` runs the default agent alone, `compare --only deepseek` the named one), 3 agents x 40 trials, the fixed decision rule. Add `--live` to run the first three (paid, 5 USD cap) |
| `python -m ccp.t0 plan`, `smoke`, `run`, `decide` | T0, in this order: 2 manuals x 2 simulated customers. `smoke` checks that the customer works, `run` makes 272 trials, `decide` applies the fixed rule. Add `--live` to `smoke` and `run` (paid, 2.50 USD cap for all of T0) |
| `python -m ccp.l0_dev` | L0-dev: one more trial per task (34) in T0's cell with the original manual, then the start check. Without `--live` only plan and cost; with it paid (0.60 USD cap). Free to repeat once complete: it prints the result |
| `python -m ccp.labels make`, `check` | M1a: writes the conversations to label into `results/m1a_labels/`, never over an existing sheet; `check` lists what is not filled in yet. Free |
| `python -m ccp.violations --run <save_to>` | Scores a saved run with the policy rules R1-R5. Free, repeatable |

A run directory made with other settings is refused, and `test` tasks stay locked until the
`spec-freeze` tag exists.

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
- M0b is in `ccp-model-fitness`: `probe`, each trial, each candidate and `decide` are separate runs.
- T0 is in `ccp-t0`: one run per cell and pass, and one for `decide`.
- Find trials that broke a rule: trace filter ``tags.`ccp.violated` = 'true'``. `ccp.rules_broken` names the rules.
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
