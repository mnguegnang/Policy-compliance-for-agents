# Project Notes — Architectural Decisions & Approved Deviations

Companion to `CLAUDE.md` (settled decisions) and the Implementation Blueprint (the spec).
This file records decisions taken **during implementation** and every deviation from the spec.

---

## M0 — Environment, Router, Cost Truth

### DEV-001 — Single root venv instead of a venv inside `vendor/` (deviation, pending approval)

- **Blueprint §1.3:** `cd vendor/tau2-bench && uv sync --extra knowledge --extra dev --extra experiments`
- **Blueprint §1.4:** `tau2 @ file://./vendor/tau2-bench` in *our* `pyproject.toml`
- **Tension:** followed literally, these produce two virtualenvs — one inside `vendor/` holding
  tau2 + extras, one at root holding `ccp`. Our package could not then import tau2.
- **What was done:** one root `uv` venv. `tau2` is declared in our `pyproject.toml` as
  `tau2[knowledge,dev,experiments]` with `[tool.uv.sources] tau2 = { path = "vendor/tau2-bench",
  editable = true }`. All three required extras are installed; `voice` and `gym` are skipped as
  specified.
- **Rationale:** satisfies the *substance* of both sections (all extras present, tau2 imported not
  forked) with one environment. Editable install means `vendor/` stays readable and debuggable.
- **Verified:** `import tau2` OK; `rank_bm25` present; all 6 domains register.

### DEV-002 — M3/M4 dependencies deferred (deviation, pending approval)

- **Blueprint §1.4** lists `dspy-ai`, `networkx`, `statsmodels`, `opentelemetry-*` as pins.
- **What was done:** not installed at M0. Recorded in §1.4 as deferred with their floors.
- **Rationale:** none is used by M0. The binding risk is the `litellm<1.82.7` ceiling with only
  **one patch release of headroom** (resolved 1.82.6). Every additional package is another chance
  to force a litellm bump, which §1.2 forbids.
- **Action required before M3:** resolver dry-run of `dspy-ai==3.0.*` against `litellm<1.82.7`.

### DEC-001 — Router does not delegate retry/fallback to `litellm.Router`

- **Decision:** drive retry (tenacity) and fallback ordering in our own code; call
  `litellm.completion` directly per deployment.
- **Rationale:** blueprint §4.5 requires the chain to *fail loudly* and to log the provider and
  model **actually used per call**. LiteLLM's built-in `num_retries`/`fallbacks` retry and fall
  back opaquely, which would hide exactly the events the ablation must not confound.
- **Status:** implemented in `src/ccp/router.py`; being reworked as a guided exercise (see below).

### DEC-002 — Working mode changed to guided/step-by-step (2026-08-23)

User's primary goal for this project is **learning by doing**. From this point, core logic is
implemented *by the user* with step-by-step guidance; the agent scaffolds boilerplate only.
Recorded in agent memory as `teach-dont-implement`.

**Instructional design** (sources cited from knowledge, not fetched — verify before quoting):

| Principle | Source | Applied as |
|---|---|---|
| Cognitive apprenticeship: model → scaffold → fade | Collins, Brown & Newman (1989) | Component 1 heavily scaffolded; later components spec-only |
| Worked-example effect | Sweller & Cooper (1985) | Reference router kept as an answer key |
| Expertise reversal effect | Kalyuga et al. (2003) | Scaffolding is *withdrawn* deliberately, not left in place |
| Completion problems | Van Merriënboer (1990), 4C/ID | `router.py` blanked at 3 decision points, structure retained |
| Testing effect | Roediger & Karpicke (2006) | Tests written per step, before advancing |
| Deliberate practice | Ericsson, Krampe & Tesch-Römer (1993) | One targeted weakness at a time, immediate feedback |
| Productive failure | Kapur (2008) | Attempt precedes exposure to the reference solution |

Reference implementation of the router is held **outside the repo** (session scratchpad) so it
cannot be consulted accidentally before an attempt is made.

**Component ladder for M0:**

| # | Component | Scaffolding level |
|---|---|---|
| 1 | `router.py` — taxonomy, retry, fallback | Completion problem; 18 tests supplied, 2 to write |
| 2 | Cost accounting / dry run | Completion problem; tests to write |
| 3 | `verify_models.py` | Spec only |
| 4 | Retail smoke harness | Spec only |

---

## THE M0 SPIKE — can `tau2.knowledge` attach to `telecom`?

**Question (blueprint §2.2, §9.1):** does the `src/tau2/knowledge/` retrieval subsystem attach to
the telecom domain's policy documents, or is it wired only to `banking_knowledge`?

**Answer: BOTH, and the distinction is the whole point.**
The retrieval *machinery* is domain-agnostic and reusable as-is. The *wiring* that connects it to
a domain is hard-coded to `banking_knowledge`. L1 therefore needs a **thin adapter, not a fork**.

### Evidence

**1. The machinery is domain-agnostic.** `RetrievalPipeline.index_documents()` accepts any
`list[dict]` with `id` / `text` / `title`. Executed against telecom's real policy files:

```
telecom docs: [('main_policy.md', 5699), ('tech_support_manual.md', 17544)]
BM25 over TELECOM docs -> [('main_policy.md', -0.495)]
```

`registry.py` (`@register_retriever` etc.) contains zero domain references. After
`_ensure_registered()`: `['bm25', 'cosine', 'grep']`. `config.py` validates YAML with no domain
coupling. **Nothing in `knowledge/` needs to change.**

**2. The wiring is banking-only.** Environment constructor signatures:

| Domain | Constructor parameters |
|---|---|
| `banking_knowledge` | `db, retrieval_variant, retrieval_kwargs, task, solo_mode, read_log_allowlist` |
| **`telecom`** | **`db, user_db, solo_mode, policy_type`** |
| `airline` / `retail` | `db, solo_mode` |

Only `banking_knowledge` accepts retrieval parameters.

**3. There is a latent harness bug here.** `tau2/runner/build.py::_build_env_kwargs` injects
`retrieval_variant` and `task` for **any** domain, while guarding `read_log_allowlist` behind
`domain == "banking_knowledge"`. `env_kwargs` is splatted into the constructor
(`runner/helpers.py:38`), so `--domain telecom --retrieval-config bm25` crashes:

```
TypeError: get_environment() got an unexpected keyword argument 'retrieval_variant'
```

Neither the CLI (`--retrieval-config` has no domain guard) nor `RunConfig` validation prevents
this. **Do not attempt to reach L1 through `--retrieval-config`.**

**4. The two domains deliver knowledge by different mechanisms.**
- `telecom`: `get_environment()` reads `main_policy.md` + `tech_support_manual.md`, concatenates
  them into a static string, and passes it as `Environment(policy=...)`. The agent's system
  prompt is templated with `{domain_policy}` (`agent/llm_agent.py:38-39`). **Static prefix.**
- `banking_knowledge`: `build_tools()` exposes retrieval as *agent-callable tools* (`kb_search`,
  grep, shell) plus `build_policy()` for a prompt describing them. **Tool-mediated.**

Our four L1 arms modulate the *standing policy prefix*, which is telecom's mechanism, not
banking's. So banking's variant system is the wrong shape to inherit even where it is reachable.

**5. The adapter path is clean and was executed.** `Environment.policy` is a plain mutable
attribute, and `registry.register_domain(get_environment, name)` is public. A sibling domain can
be registered from `src/ccp/` with **zero edits to `vendor/`**:

```
domains after registration: [..., 'banking_knowledge', 'telecom_l1']
policy now starts: '[L1 arm=heading_slice]\n<main_policy>\n# T'
=> ADAPTER WORKS: ~40 lines, zero edits to vendor/tau2-bench
```

### Consequence for M2

L1 is **not** a clean plug-in, but the adapter is small and low-risk:

1. Register a `telecom_l1` domain from `src/ccp/` wrapping `telecom.get_environment`.
2. Accept an `arm` parameter; build the policy string via the chosen arm.
3. Reuse `RetrievalPipeline` unchanged for arms C (vector) and B (heading slice, via a registered
   custom retriever); arm A is the untouched concatenation; arm D adds a `networkx` traversal.
4. **Open design question for M2:** arms B/C/D are *query-dependent*, but `Environment.policy` is
   built once at construction. Per-turn re-retrieval needs either a policy that is recomputed each
   turn or a retrieval tool. This is the real M2 design decision and it is not yet settled.

---

## Corrections to previously "measured" facts

`CLAUDE.md` records `telecom/tech_support_manual.md` as **17,589 B**. At pinned commit `a2c0247`
it measures **17,544 B** (−45 B). `main_policy.md` matches exactly at 5,699 B. The repo drifted;
the ≈3.6K token figure is unaffected. Re-measure token counts at the pinned SHA before quoting.

---

## 2026-10-17 — Teaching artefacts

### DEC-003 — Code lecture replaces the Markdown learning guide
- **Decision (user, 2026-10-17):** teaching material lives in a LaTeX lecture at
  `PDF_and_LaTeX_files/Code_Lecture/`, written one chapter per component, with footnote citations
  "Name et al. (year), locus, URL". `learning-guide/` modules archived.
- **Codebase rule unchanged:** source files carry professional docstrings and comments only.

### DEC-004 — Module 02 scaffold reduced to ~15 learner lines
- Added `_succeed(response)` helper in `_try_deployment` (success-record construction, usage
  read defensively, response stashed in `__dict__`). This is plumbing; the lesson is the retry
  policy and the exception funnel.
- **Verified:** a reference solution on top of the new scaffold passes `TestStep1bRetry` (now 8 tests, see LOG-018);
  blank restored; black/ruff/mypy clean.
- **Known trade-off logged for the learner:** `wait_exponential_jitter` is additive jitter;
  Brooker's "full jitter" is `tenacity.wait_random_exponential`. Kept additive to match
  `RetryConfig.jitter_s` and blueprint §4.5.

### DEC-005 — Every lab ships a persistent reference solution (user, 2026-10-22)
- **Problem:** DEC-002 kept the reference router in a session scratchpad. Scratchpads are
  wiped at session end, so the Module 02 solution was lost.
- **Decision:** solutions live in `learning-guide/solutions/` (gitignored, outside `src/`),
  one file per lab, consulted after the attempt. Written for Modules 02, 03 and the two
  learner-written tests.
- **Validation:** spliced into a copy of the repo: 21 passed; ruff, mypy, bandit clean;
  wrong funnel order → 1 failure; `call_log.append` removed → failure; redaction removed
  from both `_fail` and `to_dict` → failure (removing it from `to_dict` alone does not fail,
  because `_fail` already redacts).

### DEV-003 — Dependency CVEs: option A (user, 2026-10-23)
- **Finding:** LOG-019, pip-audit 90 vulnerabilities in 7 packages.
- **Decision A:** bump the six packages that have a fix inside current constraints, by lock
  upgrade (requirements.txt is a `uv export` artefact and is never edited by hand):
  urllib3 → ≥2.8.0, multidict → ≥6.9.1, virtualenv → ≥21.14.9, aiohttp → ≥3.14.4,
  certifi → ≥2026.10.19, pillow → ≥13.0.0 (major; matplotlib requires only `pillow>=9`).
- **Accepted risk:** litellm 1.82.6, 29 vulnerabilities, fixed in 1.96.2, blocked by
  `vendor/tau2-bench/pyproject.toml:25` (`litellm<1.82.7`). Overriding it is a blueprint §1.2
  deviation the user declined. Exposure while M0–M1 run: local CLI, no server, API keys in
  `.env`. **Revisit** when tau2 lifts the ceiling or before any served deployment (Step 6).
- **Consequence:** pip-audit gate stays red on litellm alone. No commit is proposed while it
  is red unless the user grants a recorded exception.
- **Status:** awaiting the user's lock upgrade run; then the agent re-audits.

### DEC-006 — Module 03 split: fallback loop (Module 03) and accounting tests (Module 04)
- Keeps each lab to 1 decision point (<20 lines). Lecture edition 2 (2026-10-23) adds ch. Module 03.
- **Lab validated** on a repo copy: reference 4 passed / 2 skipped; no final raise → 1 failed;
  break on first failure → 2 failed; `call_log.append` removed → **still passes** (by design:
  the lab's Modify step exposes it, Module 04's test closes it).
- No new citations: chapter reuses T1, T3, T7a, T7b from `research-outputs/code-lecture-references.md`
  plus blueprint §4.5. One unverified claim (failed requests count against Groq RPM) removed.

### DEC-007 — Teaching artefacts aligned with teaching-methodology.prompt.md (2026-10-23)
- **Trigger:** user flagged that the lecture mixed tutorial text ("Status: your turn…") with
  explanation, and that knowledge checks had no graded answers. The agent had not read the
  updated methodology. Supersedes the locations in DEC-003 and DEC-005.
- **Three artifacts, three jobs (§1):** all teaching material now lives outside the repo in
  `../Exploring_AI_Engineering-learning/`:
  `Policy_Compliance_Code_Lecture.tex` (explanation only; each section ends with a question),
  `Policy_Compliance_Build_Guide.tex` (recall, objective, parts, worked example with reused
  subgoal labels, PRIMM, task, exact expected output, failure-sign table, explain gate, MCQ
  knowledge check with every option explained in an appendix), `solutions/` (M0-01 to M0-04).
- **Code hygiene (§6):** `exercise` and `live` markers registered in `pyproject.toml` (pytest
  reads it before `setup.cfg`); Module 04 stubs now `@pytest.mark.exercise` +
  `NotImplementedError("exercise")`. `setup.cfg` created with `[mutmut] source_paths`.
- **Old copies still in the repo:** `learning-guide/` and `PDF_and_LaTeX_files/Code_Lecture/`.
  Deletion was refused by the permission classifier; the user removes them.
- **Lab 04 validated:** reference router + solution tests → 21 passed; user's current router →
  accounting test fails `assert 1 == 2` (appends to call_log on failure only), as the guide's
  failure-sign table predicts.

### DEC-008 — One combined lecture with a practice layer (user, 2026-10-23)
- **Deviation from teaching-methodology §1** (separate build guide and lecture, after Diátaxis),
  directed by the user for granularity: 1 document,
  `../Exploring_AI_Engineering-learning/Policy_Compliance_Code_Lecture.tex`, 24 pp. Per module:
  objectives (with time) → recall → parts → concepts (each section ends with a question) →
  worked example (4 reused subgoal labels) → challenge → your piece → verify (failure table) →
  explain gate → 4-option knowledge check; every option explained in the appendix.
  Build guide removed. Tutorial and explanation stay visually distinct through box types.
- **Practice layer (user request):** "Try it" boxes (9 snippets, typed at the REPL, outputs
  captured from real runs) and 1 self-checking challenge per module in `practice/`, answer keys
  in `solutions/practice/`. Validated: starters raise `NotImplementedError("exercise")`; keys
  print PASS; wrong variants print their specific FAIL (wrong except order, no reraise,
  retry-everything, log failures only); M04 BUGGY/LEAK switches each fail exactly 1 test.
- **Citations:** biblatex author–year footnotes with locator and URL (latex-conventions +
  user's 2026-10-17 format). 7 pedagogy sources verified by ai-research-scientist on
  2026-10-23; pages corrected for S1 (266/268, 277), MM1 (Table 3 p. 46–47), D1 (13–14),
  R1 (p. 1); F1 title corrected. Neo4j GraphAcademy (P10, verified 2026-10-17) cited for
  "you cannot pass by reading alone".

### DEC-009 — Lecture edition 5: answers, step-by-step scaffolds, chapters (user, 2026-10-23)
- Every concept question (17) is followed by its answer; every recall block points to the
  section that answers it (cross-referenced labels).
- Challenge and Your-piece sections are now numbered step boxes: instruction, fill-in-the-blank
  scaffold (`____`), hint, and the exact output after that step. Intermediate outputs were
  captured from real partial solutions (e.g. M01 step 1 → `FAIL AuthenticationError: got None`).
- Knowledge-check answers moved from the appendix to the end of each chapter.
- `report` class with titlesec: "Chapter N · Module 0N" headings. Deviates from
  latex-conventions (article class) at the user's request; still single column.
- Question fixed: "what total_tokens proves the failure was excluded" was unanswerable (failed
  records carry 0 tokens); now asks what 120 does and does not prove.
- 34 pp., 0 LaTeX errors, 0 overfull boxes > 10 pt, 0 em-dashes.

---

## 2026-10-23 — Corrections from the concept-lecture artifact check (PI, user-approved)

### DEC-009 — S-40 is the official telecom `test` split; GEPA trains on `train` only
- **Finding:** `split_tasks.json` at `a2c0247` ships `train` (74) and `test` (40), a disjoint
  partition of `base` (114). A seeded draw from all of `base` would overlap L2's (GEPA's)
  optimisation data and inflate its score without raising an error.
- **Decision (user, 2026-10-23):** S-40 := the 40 IDs of `test`. GEPA's train and selection sets
  come from `train` only. S-24, if the token trigger fires, is a seeded subset of `test` that keeps
  every `>=10`-action task. Blueprint §2.5.3, STAGE 3 step 5, and the EVALUATION SPEC are updated.
- **Test:** `assert not set(optimiser_ids) & set(eval_ids)` and `assert set(s40) <= set(split["test"])`.
- **Known limit:** the `test` strata are 21 / 10 / 7 / 2. The `>=10` stratum (2 tasks) is reported
  as an anecdote.

### DEV-004 — Token budget: the derived 50–70K/trial is below the policy's own cost
- Measured with tiktoken `o200k_base`: the policy is 1,306 + 3,836 = 5,142 tokens per agent call.
  At ~15 calls that is 77,130 tokens per trial before dialogue. §2.5.3 is annotated. Expect the
  pre-registered S-40 → S-24 rule to fire at M0.

### DEV-005 — Blueprint §2.5.4 text corrected: telecom tasks DO populate `actions`
- All 114 `base` tasks populate `evaluation_criteria.actions`. 20 use reward basis
  `ENV_ASSERTION + ACTION`: exactly the tasks whose gold actions include
  `transfer_to_human_agents` (12 of them in `test`). The paired over-block design is unchanged.
  L4 escalation is scored on these 20 tasks.

### DEV-006 — EU AI Act Article 12 date corrected
- Amended Art. 113(c): high-risk duties apply from 2 Dec 2027 (Annex III) / 2 Aug 2028 (Annex I),
  not 2 Aug 2026. `CLAUDE.md` and blueprint §6.3 are updated. The evidence pack is described as
  *modelled on* Art. 12, because high-risk status has not been assessed.

### Correction to the 2026-08 "Corrections to previously measured facts" entry
- `tech_support_manual.md` is **17,589 bytes = 17,544 characters** (UTF-8 multi-byte symbols).
  The earlier "−45 B" correction compared a character count with a byte count, and the original
  17,589 B figure stands.

### DEV-007 — CLAUDE.md wording corrected: OTel stability, Groq cache exemption (user-approved 2026-10-23)
- OTel GenAI: every attribute and span name is *Development* in `open-telemetry/semantic-conventions-genai`.
  The claim that "core chat attributes are safe" is withdrawn.
- Groq: cached tokens are excluded from rate limits but subtracted after processing, so the
  exemption is partial. Budget and schedule parallel runs accordingly.

---

## 2026-10-27 — Dependency-scan exception

### EXC-001 — pip-audit gate exception: litellm 1.82.6 (user-approved 2026-10-27)
- **Gate state:** pip-audit red on litellm 1.82.6 only: 31 rows, 19 unique advisories, fixed in
  ≥1.96.2 (LOG-029). All other dependencies clean after the DEV-003 lock upgrade.
- **Why not fixed:** `vendor/tau2-bench/pyproject.toml:25` pins `litellm<1.82.7`. Overriding it
  is a blueprint §1.2 deviation the user declined (DEV-003): 14 minor versions past the harness's
  tested version, risking silent harness drift and loss of comparability with published baselines.
- **Why acceptable now (LOG-030):** every advisory targets the LiteLLM **Proxy server** (HTTP
  endpoints, proxy auth, MCP gateway, SSO). This project uses the litellm **SDK** only
  (`completion`, `completion_cost`, `Cache`); nothing starts the proxy. Runs are a local CLI with
  keys in `.env`, no listening service.
- **Scope:** valid only while (1) litellm is used as an in-process SDK and (2) no LiteLLM Proxy,
  `litellm --config`, or proxy endpoint is started or exposed by this project.
- **Expires on the first of:** tau2 lifting the `<1.82.7` ceiling (then upgrade, no exception);
  Step 6 deployment planning (re-assess against any served surface); any change that starts
  the proxy; any new litellm advisory that is **not** proxy-only (re-triage at every audit).
- **Residual limit:** triage read the leading description of each advisory, not every full text.
- **Effect on commits (amended, LOG-032):** the agent proposes no commit message while pip-audit is red. The user may commit on their own authority; a commit is defensible only if the red set is
  exactly litellm and every advisory ID is in the triaged set of LOG-030. A new ID re-opens the gate.
- **Mechanism (2026-10-28, route A, user implemented the gate edit):** `.pip-audit-ignore` lists
  the 19 IDs (the triaged set of LOG-030), each with its fix version. The global gate passes one
  `--ignore-vuln` per ID, so any *new* advisory still turns the gate red. Evidence that the
  justification holds: `tests/test_supply_chain.py` asserts `litellm.proxy.proxy_server` is not
  loaded by the project's entry points. It is not `litellm.proxy`: 7 helper modules of that
  package are loaded by the SDK (LOG-038). VEX labels and sources are in the file header.
- **Correction to "Why not fixed":** the cap is also a supply-chain control. 1.82.7 and 1.82.8
  shipped malware (OSV PYSEC-2026-2). Any future override must exclude both explicitly.

## 2026-10-28 — Harness wire format

### DEC-010 — Tool calls sent in OpenAI standard form (`ccp.compat`)
- **Finding:** tau2's `to_litellm_messages` (pinned a2c0247, `llm_utils.py:179-189`) adds a
  top-level `name` to each tool call next to `function.name`. Cerebras rejects it with HTTP 400
  (LOG-040); every multi-turn trial with a tool call on Cerebras fails.
- **Decision:** an adapter on our hook point drops only that duplicate key before the request is
  sent. The vendor tree is not modified. Request semantics are unchanged: `function.name`
  carries the same value. This is not a blueprint deviation; it is recorded because it alters
  bytes tau2 sends, which matters for the M1b airline reproduction.

## 2026-10-28 — M0 measured cost (first valid telecom trial)

### MEAS-001 — tokens/trial = 130,455 (n = 1); the S-24 trigger fired
- **Source:** `results/dry_run_20261028T104836Z.json` + ledger (26 calls). Task
  `[mobile_data_issue]data_saver_mode_on|user_abroad_roaming_enabled_off[PERSONA:Easy]` (`test`).
  `user_stop`, reward 1.0 (basis `ENV_ASSERTION` only; DB match is not part of the telecom
  reward), 42 messages, **1,004 s wall clock**.
- **Split:** agent `cerebras/gpt-oss-120b`: 11 calls, 81,957 tokens (79,651 prompt, max
  8,275/call). User sim `groq/openai/gpt-oss-120b`: 15 calls, 48,498 tokens (max 3,943/call).
- **Limit of the evidence:** one trial, Easy persona, 2 write actions. Harder strata (≥7 actions)
  will cost more, so 130K is a floor for the mean, not an estimate of it.
- **§2.5.3 recomputed:**

  | Plan | Trials | Tokens | Wall clock, sequential at the measured 16.7 min/trial |
  |---|---|---|---|
  | S-40 × k=5 × 5 configs | 1,000 | 130.5M | 11.6 days |
  | **S-24 × k=5 × 5 configs** | **600** | **78.3M** | **7.0 days** |
  | L0 baseline only, S-24 × k=5 | 120 | 15.7M | 33 h |

- **Binding constraint is Groq, not Cerebras** (blueprint assumed Cerebras). The user sim needs
  48.5K tokens/trial against Groq's 8K TPM, so ≥6.1 min/trial even at 100% utilisation; the
  agent's 82K on Cerebras at 30K TPM needs ≥2.7 min. Groq daily caps not measured.
- **Pre-registered consequence (§2.5.3 step 4):** shrink S-40 → S-24, keep k = 5. Not a
  deviation. S-24 composition awaits user approval.

## 2026-10-28 — Paid inference

### DEC-011 — Option B: Groq Developer for agent and user simulator (user, 2026-10-28)
- **Decision:** both sides on `groq/openai/gpt-oss-120b`, Groq Developer tier (paid). Scored runs
  use the single-deployment chain `agent` (no fallback). `reasoning` is reordered to Groq first,
  matching blueprint §1.5 ("Agent (primary) … Groq"). This is a config change, not a deviation.
- **Why (PI survey, `research-outputs/paid-inference-options-2026-10-28.md`):** free tiers
  cannot finish the ladder (daily caps). B is the cheapest of the two verified fast options: the
  ladder costs ≈ $8–13 against ≈ $21–22 for A. Groq bills cached input at 50% with a 2 h TTL
  (IP2/IP3); Cerebras bills cached input at the full rate (IP7).
- **Cost of B:** one shared 250K TPM budget, so ≈ 2 parallel trials (ladder ≈ 5 h, not ≈ 2.5 h).
  Single-provider dependence (an outage pauses the run; resume covers it). MEAS-001 was taken on
  Cerebras, so it must be re-measured on Groq (the planned paid timing trial).
- **Pinned with it:** `generation.reasoning_effort: medium` for both sides (Groq's default;
  model card shows effort moves τ-bench retail 49.4 → 67.8, so unpinned it is a confound).
  Freeze it with the user simulator once the baseline starts.
- **Open:** judge `cerebras/qwen-3-32b` is no longer offered (IP7). A replacement is needed
  before M3; decision deferred. Flex processing (10× limits, same price, IP4) is untested.
