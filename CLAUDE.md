# CLAUDE.md — Project Context

**Read this before writing anything.** It records decisions already settled with the user across
several research sessions. An agent starting cold will otherwise re-derive (or contradict) them.

---

## What this project is

An **AI Engineering portfolio project**, not a research paper. The user is building a demonstrable
system to learn by doing and to showcase employable skills to hiring managers.

**Consequence:** bias every choice toward artefacts a hiring manager can *see* — traces, dashboards,
eval reports, ablation tables, policy gates — over model novelty. Depth of the LLMOps loop beats
cleverness. "Already published" is **not** a reason to avoid something; a published baseline is a
number to reproduce and then beat, which is stronger evidence than an unvalidated novel idea.

**Competency areas the project must exercise** (user's own framework):
1. Grounding models with data · 2. Architecting agentic systems ·
3. Evaluation-driven development · 4. Operating in production

---

## Substrate

**τ²-bench** (arXiv:2506.07982, Sierra Research) — MIT licence, `uv sync`, routes via LiteLLM.
Repo: https://github.com/sierra-research/tau2-bench

Domains shipped: `mock`, `airline`, `retail`, `telecom`, `banking_knowledge` (+ voice/RL extras).
The repo has drifted ahead of the paper — trust the repo over the paper for what exists.

### Measured facts (verified from repo/paper — do not re-derive, do not guess)

| Fact | Value |
|---|---|
| gpt-4.1 pass^1 | retail 74% · airline 56% · **telecom 34%** |
| Task counts | retail 115 · airline 50 · telecom 114 |
| telecom `tech_support_manual.md` | 17,589 B · 2,686 words · **≈3.6K tokens** |
| telecom `main_policy.md` | 5,699 B · 1,025 words · **≈1.4K tokens** |
| airline `policy.md` | 7,676 B · ≈1.9K tokens |
| **Standing policy per turn (telecom)** | **≈5K tokens, resident every turn** (~2.6× airline) |
| telecom user-side tools | **15 write + 15 read** (dual-control) |
| Long-horizon collapse | pass^1 → ~0 above **7 actions**; tail bin "10 actions or more" |
| Cost anchor (gpt-4.1) | $0.086/task agent + $0.059/task user sim; ~$40 for 1 trial all domains |
| **Measured telecom tokens/trial** (2026-10-28, **n=1**, Easy persona) | **130,455**: agent `cerebras/gpt-oss-120b` 81,957 / 11 calls · user sim `groq/openai/gpt-oss-120b` 48,498 / 15 calls · 1,004 s wall clock. A floor, not a mean (Project_Notes MEAS-001) |
| Groq TPM, `openai/gpt-oss-120b` | **8,000** (from Groq's own 429 body, 2026-10-28). **Groq is the binding constraint** (user sim ≥6.1 min/trial), not Cerebras |

**Telecom is dual-control**, modelled as a Dec-POMDP `(S, {Aᵢ}, {Oᵢ}, T, R, U, M)` with
`S_world = S_db,agent ⊗ S_db,user`. The agent **cannot** call the user's tools; its only action is a
natural-language instruction. *There is no function call to intercept* — this breaks the standard
guardrail paradigm and is the intellectual core of the project.

---

## Architecture — "Policy Compliance Control Plane"

```
ASSURANCE   K3 meta-eval · K4 statistical CI gate · K5 red-team · Art.12 evidence pack
────────────────────────────────────────────────────────────────────────────────────
LADDER      L1 perceive → L2 prevent → L3 intercept → L4 escalate
────────────────────────────────────────────────────────────────────────────────────
DATA PLANE  K1 policy representation (4 arms) · K2 CRM semantic layer
────────────────────────────────────────────────────────────────────────────────────
RUNTIME     K6 model routing (Groq + Cerebras via LiteLLM) · OTel tracing
```

| Layer | Role | Notes |
|---|---|---|
| **L1 Perceive** | Policy representation & retrieval | *Not* "context rot" — the problem is the standing policy doc |
| **L2 Prevent** | GEPA-optimised instructions + structured state ledger | |
| **L3 Intercept** | Buildtime policy→guard compilation | |
| **L4 Escalate** | Durable interrupt + human handoff | Score via the `transfer` task category |

**Headline artefact:** a Pareto frontier ablating L0→L4 on
`pass^k × violation rate × over-block rate × $/task × tokens/task`.
The point is that *each layer buys compliance and spends helpfulness* — quantify the trade.

---

## Settled decisions — do NOT re-litigate

1. **Scope = option (a):** blueprint everything, staged, with hard stop-gates so work can halt at any
   stage and still be coherent.
2. **Airline = reproduction gate** (validates the harness against PolicyGuard's published
   pass^4 deltas of +12.0 / +6.0 / +12.0 pp). **Telecom = headline** (where the contribution is).
   Airline is a calibration instrument, discarded once it has done its job.
3. **Compute:** Groq + Cerebras free tiers now; GCP $300 trial deferred. API-based or small
   self-hosted models only — no multi-GPU training.
   Groq = request-rich / token-poor (30 RPM, 6–15K TPM, caching 50% off, 2h TTL; cached tokens "do not count towards your rate limits" but
   "are subtracted from your limits after processing", so parallel bursts can still hit the
   limit. Only a partial exemption: Groq prompt-caching docs, read 2026-10-23).
   Cerebras = token-rich / request-poor (5 RPM, 30K TPM, strict/constrained decoding).
   **Revised 2026-10-28 (user, DEC-011):** the free tiers cannot finish the ladder (daily caps). Scored runs now use
   **paid Groq Developer, `groq/openai/gpt-oss-120b` for agent and user sim**, `reasoning_effort: medium` pinned.
4. **All four of the user's original candidates are kept**, reframed as the L1–L4 ladder.
5. **Phase 3 (lecture) is delegated** to a separate VS Code agent session. Default register:
   **applied in the body, derived in an appendix.**

---

## Critical counter-findings — do NOT lose these

- **GraphRAG inflates prompts.** GraphRAG-Bench (arXiv:2506.05690) Obs.9: MS-GraphRAG(global) grows
  **7,800 → 40,000 tokens** with task complexity; HippoRAG2 stays ≈10³. Our L1 exists to *reduce*
  tokens under a 30K TPM ceiling — a naive graph implementation is ~8× counterproductive.
  The graph arm must be compactness-engineered and measured on tokens **and** accuracy.
- **Static policy prefixes are cache-advantaged; retrieval is cache-hostile.** That trade-off *is*
  the L1 experiment, not a nuisance. Four arms: full+cache / headings / vector / graph.
- **Argument-level guards over-block.** PolicyGuard reports roughly 2× the blocking of a
  dialogue-grounded verifier at lower violation recall. Determinism buys false refusals.
- **`dspy.Assert` / `dspy.Suggest` were REMOVED in DSPy 2.6** → use `dspy.Refine` / `dspy.BestOfN`
  with a `reward_fn`. Never write code against the old API.
- **Exact-match judge agreement is invalid.** *Reliability without Validity* (arXiv:2606.19544, 21
  judges, ~541k items): raw agreement does not correct for chance and overstates discriminative
  ability. Use chance-corrected agreement (Cohen's κ).
- **`assert score == x` is invalid by construction.** LLM-42 (arXiv:2601.17768): non-determinism
  comes from FP non-associativity + dynamic batching + batch-size-varying kernel reduction order.
  CI gates must be statistical ("no regression at 95% confidence"), not pass/fail.
- **OTel GenAI semconv is pre-stable** — deprecated from the main repo at semconv v1.42.0
  (12 Jun 2026), moved to `open-telemetry/semantic-conventions-genai`, no tagged release.
  **No GenAI attribute is stable** (corrected 2026-10-23): in the moved repo every one, including
  `gen_ai.operation.name` and `gen_ai.provider.name`, and the span names `chat` / `execute_tool` /
  `invoke_agent`, has status *Development*. Pin a commit of the repo and document why.
  `gen_ai.usage.input_tokens` already includes cached tokens, so never add the cached count on top.
- **EU AI Act Article 12** record-keeping is **NOT yet in force** (corrected 2026-10-23). The Act
  applies from 2 Aug 2026, but amended Art. 113(c) moves the high-risk duties (Chapter III §§1–3,
  which hold Art. 12) to **2 Dec 2027** (Annex III) and **2 Aug 2028** (Annex I). Source: AI Act
  Explorer, artificialintelligenceact.eu/article/113, read 2026-10-23. Retention ≥6 months
  (Art. 26(6)) confirmed. Whether this agent is high-risk at all is **not assessed**, so the
  evidence pack is a design standard modelled on Art. 12, not a claim of legal compliance.

---

## Rejected framings (and why) — do not resurrect

- ❌ "Context rot over 30+ turns" — τ²-bench dialogues are ~10–30 turns with small structured tool
  returns. The paper attributes long-horizon collapse to **coordination, not recall** (No-User mode
  degrades too). The real problem is the standing policy document.
- ❌ "Durable HITL persistence" as a scored contribution — unobservable against a *simulated* user;
  the reward function has no term for a 3-day approval wait. Build it as infrastructure, score
  escalation separately via `transfer` tasks.
- ❌ "How few eval tasks are enough" as the headline — solved and commoditised. Statistics belong
  here only as the **CI gate** and **judge validation**, supporting the engineering artefact.

---

## Working rules

- **Never invent a citation or URL.** Every reference must come from verified tool output
  (`url` / `pdf_url` / `paper_url`) or a fetched page. If an ID is unresolved, say so.
- **Verify before asserting** repo facts, file sizes, API surfaces, and free-tier limits — several
  above were measured precisely because earlier assumptions were wrong.
- **Report counter-evidence first**, then what survives. The user explicitly asks for recommendations
  to be falsified, not approved quickly.
- Prefer measured anchors over remembered ones. Vendor blogs quoting fixed Gemini free-tier numbers
  are unreliable (Google no longer publishes them).

---

## File map

| Path | Contents |
|---|---|
| `research-outputs/literature-review-references.md` | ~100 refs, 11 themed sections (A–K). Provenance-flagged: **[S2]** = landing page only, **[carried]** = needs re-verification |
| `research-outputs/lecture-references.md` | Theory refs in 10 sections keyed to formal machinery |
| `research-outputs/2506.07982v1.txt` | τ²-bench paper, extracted text |
| `research-outputs/2506.05690v3.txt` | GraphRAG-Bench, first 9 pages (contains Obs.9) |
| `.claude/agent-memory/ai-research-scientist/` | PI agent's persistent research state |

Two reference entries need resolution before citing: **B18** (*Long SKILL Compliance as Logical
Reasoning* — arXiv ID unresolved) and the **[carried]** entries (τ-bench, *Lost in Simulation*).

---

## Status (updated 2026-10-28)

- Phases 1–2 (consultation, research) **complete**.
- Phase 3 (lecture) **delegated** to a separate agent — reference manifest supplied, prose not written.
- Phase 4 blueprint **v2 approved 2026-08-26** (`Policy_Compliance_Control_Plane_Implementation_Blueprint.md`,
  796 lines). v1 predated the PI methodology upgrade; v2 adds **STAGE 2.5 (frozen evaluation spec)**
  and **STAGE 3.5 (gating error analysis)**, tiers every metric by evidence strength, and states **n**.
- **M0 in progress.** Keys present; dry runs done (mock 5,545 tok/trial; telecom 130,455, see the
  facts table). **S-24 trigger fired** and S-24 is frozen. Next: the L0 baseline on S-24 at k=5
  (≈120 trials ≈ 15.7M tokens ≈ 33 h sequential). The L0 baseline is still UNKNOWN.
- Working mode is **guided implementation**: the user wrote the router (Modules 01–04, complete).
  The harness modules (`budget`, `dry_run`, `compat`, `backoff`, `subsets`) were built by the coder
  agent under option A (2026-10-28).

### Frozen by blueprint v2 — do NOT re-derive from results

- Thresholds, guardrails and the three kill criteria in §2.5.2 are **frozen at M1b start**.
- **The full ablation grid is infeasible**: 4,560 trials ≈ 228–319M tokens ≈ 11–15 days of free-tier
  saturation. Hence **S-40** + **screen L1 at k=3, carry only the winner**.
  If measured tokens/trial >90K, **shrink the task set, never k**. **FIRED 2026-10-28** at
  130,455 tokens/trial, so evaluation runs on **S-24**, k stays 5.
- **S-24 (frozen 2026-10-28, user option A):** a seeded (42) subset of `test`, stratified by gold
  actions: 12 `<=3` · 6 `4-6` · 4 `7-9` · **both** `>=10`. Frozen in `configs/task_sets/s-24.json`;
  `tests/test_subsets.py` asserts that it is reproducible, test-only, and disjoint from `train`.
- **S-40 = the official telecom `test` split (40 IDs), revised 2026-10-23, user-approved.**
  GEPA trains and selects on `train` (74) only; every reported number comes from `test`. Splits
  are disjoint (`base` 114 = 74 + 40). Overlap inflates L2 silently, so assert it is empty.
- **Over-block is deterministic** (paired L0-vs-guarded differential), never judged. τ²-bench's own
  action matching does not apply: paper §3.3, telecom uses assertion functions only.
- **Violation rate is split** deterministic vs judged, reported separately, **never summed**.
- Judge gate is **precision/recall (≥0.70 / ≥0.80)**, replacing κ≥0.6 — violations are a rare
  imbalanced class where κ suffers the kappa paradox.
- **Llama-Guard-4-12B dropped**: 8K context and `license:other`. Guard fallback is `cerebras/gpt-oss-120b`.
- Milestones are now M0 · **M1a (error analysis, user-labelled)** · M1b (airline) · M2 · M3 · M4.
