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
