# Developer Log

Chronological bug and resolution history. Architectural decisions live in `Project_Notes.md`.

---

## 2026-08-23 — M0: Environment, Router, Cost Truth

### LOG-001 — `uv sync` failed: hatchling could not find README.md
- **Symptom:** `OSError: Readme file does not exist: README.md` during editable build of `ccp`.
- **Cause:** `pyproject.toml` declared `readme = "README.md"` before the file existed.
- **Fix:** authored `README.md` (setup, layout, quality gates, litellm constraint).
- **Status:** resolved.

### LOG-002 — `litellm.__version__` does not exist
- **Symptom:** `AttributeError: module 'litellm' has no attribute '__version__'` — litellm's
  module `__getattr__` raises for unknown names rather than returning a version.
- **Fix:** use `importlib.metadata.version("litellm")` instead. Resolved version **1.82.6**.
- **Status:** resolved. Worth remembering: litellm has no `__version__` attribute.

### LOG-003 — `litellm.provider_list` members are enums, not strings
- **Symptom:** `"groq" in litellm.provider_list` returned `False` despite groq being supported.
- **Cause:** entries are enum members; `str(p)` yields `LlmProviders.GROQ`, not `groq`.
- **Fix:** compare against `getattr(p, "value", str(p))`. Both `groq` and `cerebras` confirmed present.
- **Status:** resolved.

### LOG-004 — `pip check` unavailable in the uv venv
- **Symptom:** `No module named pip` — uv venvs ship without pip by default.
- **Fix:** substituted a direct import probe of every critical package plus
  `importlib.metadata.version` reporting. All critical imports OK; tau2 registers all 6 domains.
- **Status:** resolved (procedural substitute for the blueprint's `pip check` step).

### LOG-005 — Latent harness bug: `retrieval_variant` leaks to non-banking domains
- **Symptom:** `--domain telecom --retrieval-config bm25` raises
  `TypeError: get_environment() got an unexpected keyword argument 'retrieval_variant'`.
- **Cause:** `runner/build.py::_build_env_kwargs` guards `read_log_allowlist` behind
  `domain == "banking_knowledge"` but injects `retrieval_variant`/`task` unconditionally.
- **Fix:** none applied — this is upstream vendor code and we do not fork. Documented in
  `Project_Notes.md` (M0 spike, evidence #3). Our adapter avoids the path entirely.
- **Status:** open upstream / worked around by design.

---

## Open items

| # | Item | Blocks |
|---|---|---|
| 1 | `GROQ_API_KEY` / `CEREBRAS_API_KEY` absent — no live call made | M0 deliverables 4 (live), 5, 6 |
| 2 | Resolver dry-run of `dspy-ai==3.0.*` against `litellm<1.82.7` | M3 |
| 3 | Per-turn policy recomputation for L1 arms B/C/D | M2 design |

---

## 2026-08-23 — Working mode change: guided implementation

### LOG-006 — Ruff F401 on deliberately-unused scaffolding imports
- **Symptom:** blanking `router.py` for the exercise left the five `tenacity` imports unused;
  ruff failed the gate.
- **Options:** delete the imports (loses the hint) vs. `# noqa: F401` (keeps the gate green).
- **Fix:** kept the imports with `# noqa: F401` and a comment explaining they are STEP 1b's
  toolkit. Import block re-sorted by `ruff --fix` (rule I001).
- **Status:** resolved.

### LOG-007 — Black target-version warning
- **Symptom:** `Warning: Python 3.12 cannot parse code formatted for Python 3.13.`
  Black defaulted to a 3.13 target while the venv runs 3.12.3, so its AST-equivalence
  safety check could not verify its own output.
- **Fix:** pinned `target-version = ["py312"]` under `[tool.black]` in `pyproject.toml`.
- **Status:** resolved.

### LOG-008 — litellm exception constructors take arguments in inconsistent order
- **Symptom:** test helpers built with positional args bound the wrong fields.
- **Cause:** `RateLimitError(message, llm_provider, model)` but
  `BadRequestError(message, model, llm_provider)` — order is swapped.
- **Fix:** all exception construction in `tests/conftest.py` uses keyword arguments.
- **Status:** resolved. Generalises: never build litellm exceptions positionally.

---

## 2026-08-26 — Working mode rework; quality-gate environment faults

### LOG-009 — Exercise prose removed from `router.py` into `learning-guide/`
- **Symptom:** not a bug — a standards violation. `router.py` carried ~80 lines of tutorial
  commentary, which is not what a professional codebase looks like.
- **Fix:** stripped to working docstrings (341 → 260 lines); teaching material moved to
  `learning-guide/` (gitignored, not part of the deliverable). Gates and test outcomes unchanged.
- **Status:** resolved.

### LOG-010 — gitleaks reported 18 leaks, all inside `.venv/`
- **Symptom:** Stop-hook gate failed with `leaks found: 18`.
- **Cause:** the gate runs `gitleaks detect --no-git`, which walks the working tree directly and
  so does **not** consult `.gitignore`. Every finding was third-party: numpy test seeds, litellm's
  own `sensitive_data_masker` patterns, PIL, loguru metadata. Zero in our code.
- **Fix:** added `.gitleaks.toml` allowlisting `.venv/`, `vendor/`, and cache trees.
- **Trap:** the installed build uses the **singular** `[allowlist]` schema. With `[[allowlists]]`
  (plural, per current upstream docs) the config parses without error and is silently ignored —
  the scan still reported 18. Verified against a fixture: plural 6 leaks, singular 0.
- **Side benefit:** scan time 42.5s → 1.06s.
- **Status:** resolved.

### LOG-011 — Gate runner resolves tools from PATH, not from the project venv
- **Symptom:** hook `pytest` failed with `ModuleNotFoundError: No module named 'litellm'`, while
  `.venv/bin/python -m pytest` runs the suite fine.
- **Cause:** `~/.claude/scripts/quality_gates.py:91` resolves each tool with `shutil.which`, which
  finds `/home/nguegnang/anaconda3/bin` (Python **3.11.9**) ahead of `.venv/bin` (Python 3.12.3).
  The project's dependencies are installed only in `.venv`.
- **Fix:** none applied — the file is the user's global harness config, not ours to edit.
- **Status:** **open**, requires user decision.

### LOG-012 — pip-audit gate cannot run in this environment
- **Symptom:** gate reported SKIPPED (no `requirements.txt`). Generating one via
  `uv export --format requirements-txt --no-emit-project --no-hashes` (325 pinned lines) turned
  the skip into a hard failure.
- **Cause:** two independent faults, both environmental, neither in our dependency set.
  1. `pip-audit` on PATH is anaconda's, running Python 3.11.9; it builds a resolution venv with
     that interpreter and cannot satisfy `numpy==2.5.2` (requires >=3.12). `--no-deps` does not
     help — the venv is still constructed.
  2. Under `uvx --python 3.12`, venv creation fails: `ensurepip is not available`. System
     Python 3.12 is missing the `python3.12-venv` package.
- **Fix:** none applied. Fault 1 is the same PATH issue as LOG-011. Fault 2 needs
  `sudo apt install python3.12-venv`, which is the user's call.
- **Status:** **open**. No CVE statement can be made about our dependencies until this runs.
  Reporting this gate as passed would be false.

### LOG-013 — Gate re-run 2026-08-26 (post-`.gitleaks.toml`)
- **Confirmed resolved by independent re-run:** black, ruff, mypy, bandit, **gitleaks** (was 18
  leaks, now 0). No gate is SKIPPED any more.
- **LOG-011 still open:** `quality_gates.py:91` is unchanged (`shutil.which`); the venv-preference
  edit has not been applied, so `pytest` still resolves to anaconda 3.11.9 and fails on
  `import litellm`. Under `.venv/bin/python -m pytest`: 14 failed, 4 passed, 2 skipped — the 14
  are the unwritten learning modules, not defects.
- **LOG-012 still open, and fix A alone will not clear it.** There is no `.venv/bin/pip-audit`, so
  even a venv-preferring runner falls back to anaconda and hits the same `numpy==2.5.2` resolution
  error. Installing pip-audit into `.venv` does not help either: pip-audit builds its own temp venv
  via the `venv` module, which needs `ensurepip`, which system Python 3.12 lacks.
  **`sudo apt install python3.12-venv` is a hard prerequisite.**
- **Status:** both open, both blocked on user action. Out of scope for this session.

### LOG-014 — Supplied `_count` hook undercounted retries by one
- **Symptom:** `test_step1b_retries_transient_then_succeeds` asserts `record.retries == 2` after
  two 429s and a success, but the scaffolded helper computed `state.attempt_number - 1`.
- **Cause:** tenacity's `before_sleep` fires with the attempt number that just *failed*. Verified
  empirically: two failures then success yields `attempt_number` values `[1, 2]` over 3 calls, so
  `-1` gives 1. Three calls are one initial attempt plus two retries, so 2 is correct.
- **Fix:** `retries = max(retries, state.attempt_number)`. Defect was in supplied scaffolding, not
  in the learner's code; corrected before Module 02 was assigned.
- **Status:** resolved.

---

## 2026-10-17 — Stop-hook gate re-run; pip-audit now executes

### LOG-015 — pip-audit runs under Python 3.12 and reports 41 known vulnerabilities
- **Change since LOG-012:** `python3.12-venv` is now installed (`dpkg -s`: install ok installed).
  `uvx --python 3.12 pip-audit -r requirements.txt` completes. Fault 2 of LOG-012 is cleared.
- **Still failing in the hook:** the runner resolves `pip-audit` via `shutil.which`
  (`quality_gates.py:91`) and gets anaconda's 3.11.9 build, which cannot resolve `numpy==2.5.2`.
  Fault 1 of LOG-012 / LOG-011 is unchanged for pip-audit. (`pytest` now resolves to
  `.venv/bin/pytest` because `.venv/bin` leads PATH, so LOG-011 no longer affects pytest.)
- **Findings (real, not environmental):**

  | Package | Pinned | Vulns | Fixed in | Constraint |
  |---|---|---|---|---|
  | litellm | 1.82.6 | 29 | 1.96.2 | **blocked**: `vendor/tau2-bench/pyproject.toml:25` pins `<1.82.7` |
  | virtualenv | 21.7.4 | 8 (4 unique) | 21.7.13 | transitive dev dep, bump free |
  | urllib3 | 2.7.0 | 3 | 2.8.0 | transitive, bump free |
  | multidict | 6.7.1 | 1 | 6.9.1 | transitive, bump free |

  `tau2` 1.0.1 skipped: not on PyPI, cannot be audited.
- **Fix:** none applied. Bumping pins changes the dependency set (user approval required); the
  litellm fix additionally requires overriding the vendor's ceiling, a blueprint §1.2 deviation.
- **Status:** **open**, awaiting user decision.

### LOG-016 — pytest gate: 10 failures are unwritten exercise code
- `_try_deployment` (`router.py:246`, Module 02) and the fallback loop (`router.py:197`, Module
  03) raise `NotImplementedError` by design. 10 failed / 8 passed / 2 skipped.
- **Fix:** not mine to apply. Under the guided-implementation mode (DEC-002) the user writes these.
- **Status:** open, out of scope for the agent.

### LOG-017 — Correction to LOG-011/LOG-015: the runner was never at fault
- **Correction:** with `.venv` activated, `.venv/bin` leads PATH and `shutil.which` resolves
  correctly. pip-audit fell through to anaconda only because it was **not installed in `.venv`**.
  `quality_gates.py:91` needs no edit.
- **Fix:** `uv pip install pip-audit` into `.venv` (user-approved 2026-10-17) → pip-audit 2.10.1.
  `.venv/bin/pip-audit -r requirements.txt` now completes (exit 1 = findings, not an env error).
- **Not yet pinned:** `requirements.txt` is generated by `uv export` from `uv.lock`; pip-audit is
  a venv-only tool for now. Add it to the dev group (`uv add --dev`) when the lock is next touched.
- **Status:** LOG-011 and the environmental part of LOG-012 **resolved**. The vulnerabilities
  in LOG-015 remain **open** pending the A/B/C decision.

### LOG-018 — Funnel order taught in Module 02 was wrong; test gap closed
- **Symptom:** found during citation verification (LiteLLM exception-mapping docs). Module 02
  taught `except BadRequestError: raise` as clause 1.
- **Cause:** in litellm 1.82.6 `ContextWindowExceededError`, `ContentPolicyViolationError` and
  `UnsupportedParamsError` all subclass `BadRequestError` (verified with `issubclass`). Python
  takes the first matching `except`, so clause 1 swallowed context-window errors and aborted the
  run instead of advancing the chain, contradicting Module 01. No test covered the case: a
  reference solution with the wrong order passed 7/7.
- **Fix:** added `test_step1b_context_window_degrades_not_propagates`. Falsified: wrong order →
  1 failed / 7 passed; corrected order (groups → BadRequestError → Exception) → 8 passed. Lecture
  rewritten with the corrected order; archived Markdown module flagged as superseded.
- **Status:** resolved. Open design question for the user (lecture check 3):
  `ContentPolicyViolationError` currently propagates as "our bug".

---

## 2026-10-22 — Stop-hook re-run: pip-audit regression, pytest unchanged

### LOG-019 — pip-audit: 90 known vulnerabilities in 7 packages (was 41 in 4 on 2026-10-17)
- **Symptom:** Stop-hook gate failed. `.venv/bin/pip-audit -r requirements.txt` reproduces it.
- **Cause:** no dependency changed; new advisories were published against existing pins.

  | Package | Pinned | Vulns | Fixed in | Pulled in by | Bump |
  |---|---|---|---|---|---|
  | litellm | 1.82.6 | 29 | 1.96.2 | tau2 (pins `<1.82.7`) | **blocked**, §1.2 deviation |
  | pillow | 12.3.0 | 35 | 13.0.0 | matplotlib | major bump, check matplotlib compat |
  | virtualenv | 21.7.4 | 13 | 21.14.9 | pre-commit (dev) | free |
  | aiohttp | 3.14.3 | 8 | 3.14.4 | litellm | free (patch) |
  | urllib3 | 2.7.0 | 3 | 2.8.0 | transitive | free |
  | multidict | 6.7.1 | 1 | 6.9.1 | transitive | free |
  | certifi | 2026.7.22 | 1 | 2026.10.19 | httpx/httpcore | free |

- **Fix:** none applied. Changing pins changes the dependency set and needs user approval;
  installs are the user's to run. Supersedes the table in LOG-015.
- **Status:** **open**, awaiting user decision (options A/B/C, extended to include pillow).

### LOG-020 — pytest gate: 11 failed / 8 passed / 2 skipped (21 collected)
- **Cause:** unchanged from LOG-016. All 11 failures raise `NotImplementedError` at
  `router.py:269` (Module 02, `TestStep1bRetry`, 8 tests) and `router.py:197` (Module 03,
  `TestStep1cFallback`, 3 tests). These are the learner's exercises under DEC-002.
- **Fix:** none. Filling them in would violate the guided-implementation mode.
- **Status:** open, out of scope for the agent.

### LOG-021 — black / ruff / mypy / pytest now fail inside the learner's Module 02 draft
- **Symptom:** Stop-hook re-run: black (formatting), ruff F821 (`retryer` undefined,
  `router.py:276`), mypy exit 1, pytest 11 failed / 8 passed / 2 skipped (21 collected), with
  `AttributeError: 'RetryConfig' object has no attribute ...`.
- **Cause:** all four point at the user's in-progress `_try_deployment` (lines ~268–285):
  `Retrying(...)` never built; retry kwargs passed to `litellm.completion`; field names
  `initial_wait_s` / `max_wait_s` / `jitter` instead of `initial_backoff_s` / `max_backoff_s` /
  `jitter_s`. No agent-written code is involved.
- **Fix:** none by the agent. Correcting it would complete the exercise (DEC-002). Reference
  solution is available in `learning-guide/solutions/M0-02_try_deployment.py` (DEC-005).
- **Status:** open, out of scope for the agent. pip-audit remains open per LOG-019.
- **Update 2026-10-22:** learner draft now builds `Retrying` and the funnel correctly; ruff
  passes. Remaining: one wrong `RetryConfig` field name at `router.py:273` (hint given, not
  fixed by the agent) and black formatting. pytest 11 failed / 8 passed / 2 skipped.

### LOG-022 — Module 02 complete; `TestStep1bRetry` 8/8
- **Symptom:** user reported 8 failures after fixing the lab; a re-run on the saved file passed
  8/8. The reported run predated the `jitter_s` correction on disk.
- **Tidy-up (agent, at user request):** removed the stale `# noqa: F401` on the tenacity import,
  which then exposed an unused `stop` import (ruff F401) — removed; black applied.
- **Gates now:** black, ruff, mypy, bandit clean. pytest 3 failed / 16 passed / 2 skipped
  (21 collected); the 3 are Module 03 (`router.py:197`, not yet assigned). pip-audit per LOG-019.
- **Status:** LOG-021 resolved.

### LOG-023 — Module 03 done; exercise markers and mutmut config added
- `TestStep1cFallback` 4/4 on the user's `completion`. Full suite: 19 passed, 2 exercise
  deselected (`-m "not live and not exercise"`).
- **Latent defect, left for Module 04 to expose:** user's `completion` appends to `call_log`
  only on failure, so `totals()` reports 0 tokens. No current test catches it; the Module 04
  accounting test does. Not fixed by the agent (DEC-002).
- Registered `exercise` / `live` markers in `pyproject.toml`; added `setup.cfg` for mutmut.

---

## 2026-10-27 — Stop-hook re-run: pip-audit 102 vulnerabilities in 8 packages

### LOG-024 — New advisories since LOG-019; filelock added; DEV-003 upgrade still not run
- **Symptom:** Stop-hook gate failed on pip-audit only. black, ruff, mypy, bandit, gitleaks,
  pytest passed (pytest: 19 passed, 2 deselected `exercise`, Module 04 stubs).
- **Cause:** no dependency changed; DEV-003's lock upgrade has not been run, and new advisories
  were published against existing pins.

  | Package | Pinned | Vulns | Fixed in | Note |
  |---|---|---|---|---|
  | litellm | 1.82.6 | 29 | 1.96.2 | accepted risk (DEV-003), tau2 pins `<1.82.7` |
  | pillow | 12.3.0 | 37 | 13.0.0 | in DEV-003 |
  | virtualenv | 21.7.4 | 19 | 21.14.9 | in DEV-003 |
  | aiohttp | 3.14.3 | 8 | 3.14.4 | in DEV-003 |
  | filelock | 3.32.3 | 3 | 4.2.1 | **new**; virtualenv 21.7.4 caps `filelock<4` |
  | urllib3 | 2.7.0 | 3 | 2.8.0 | in DEV-003 |
  | certifi | 2026.7.22 | 2 | 2026.10.19 | in DEV-003 |
  | multidict | 6.7.1 | 1 | 6.9.1 | in DEV-003 |

- **filelock:** pulled by huggingface-hub (litellm → tokenizers), python-discovery and
  virtualenv. virtualenv 21.7.4 requires `filelock<4`; whether 21.14.9 lifts that cap is
  unverified until the resolver runs. If it does not, filelock is a second accepted-risk item.
- **Fix:** none by the agent; installs and lock changes are the user's to run (dep-guard).
- **Status:** **open**, awaiting the user's lock upgrade (DEV-003 + filelock).

### LOG-025 — Stop-hook re-run: ruff fails on the learner's Module 04 start; pip-audit 105 vulns
- **ruff:** I001 + F401 at `tests/test_router.py:13`. The user added `import json` (file mtime
  2026-10-27 17:36) as step 1 of the Module 04 lab; `json` is used only once
  `test_step1c_trace_is_redacted_and_serialisable` is written. I001 needs a blank line between
  `from __future__ import annotations` and `import json`.
- **Fix:** none by the agent. Removing the import would undo the learner's step (DEC-002).
  Both errors clear when the user separates the import and uses `json.dumps` in the test.
- **pip-audit:** 105 known vulnerabilities in 8 packages (was 102 in LOG-024); new advisories
  only, same pins. Still awaiting the user's DEV-003 lock upgrade (+ filelock).
- **Gates observed by the hook:** black, mypy, bandit, gitleaks, pytest PASS; ruff, pip-audit FAIL.
- **Status:** ruff/black resolved in LOG-026; pip-audit open.
- **Re-run 2026-10-27 (after lecture fix):** identical result; no repo file changed (only the external lecture). Still open.
- **Root cause of the I001 (2026-10-27):** lecture Module 04 step 1 told the learner to put `import json` directly under `from __future__` with no blank line. Lecture corrected; Step 2 split into 2a/2b/2c with exact commands. Router fix validated on a scratch copy: exercise 1 passed / 1 failed (redaction stub), full suite 19 passed.
- **Re-run 2026-10-27 17:48:** black now also fails: missing blank line after the learner's accounting test (`tests/test_router.py:285`). Not reformatted by the agent: the file is open in the learner's editor mid-lab, and a background rewrite would conflict with their buffer. ruff/pip-audit unchanged.
- **Re-run 2026-10-27 18:50:** F401 cleared (learner's redaction test now uses `json`). Remaining black (2 whitespace lines) and ruff I001 (blank line after `__future__`) are formatting in the learner's open file. pip-audit unchanged.

### LOG-026 — Module 04 complete; router accounting defect (LOG-023) fixed by the learner
- **Learner changes:** `completion` now appends every record to `call_log` before the `ok`
  check (closes LOG-023); 2 tests written (`call_log_records_every_attempt`,
  `trace_is_redacted_and_serialisable`). Test-key typo (`gsk` without `_`, not a key shape for
  `redaction.py:42`) corrected by the learner.
- **Agent tidy-up (post-lab):** removed both `@pytest.mark.exercise` markers; black + `ruff --fix`
  (whitespace and the `__future__` blank line only). No logic touched.
- **Falsification (scratch copy, gate 8 fallback; not a git repo so mutation-diff.sh cannot scope):**
  `call_log.append` → `pass`: accounting test 1 failed. Redaction removed from `_fail` only:
  still passes (`to_dict` re-redacts, as DEC-005 predicted). Removed from `_fail` and `to_dict`:
  redaction test 1 failed. Both tests are capable of failing.
- **Gates (agent-run 2026-10-27):** black, ruff, mypy, bandit, gitleaks PASS; pytest 21 passed
  / 21 collected (`-m "not live"`); pip-audit FAIL, 105 vulns in 8 packages (DEV-003 lock
  upgrade not run). No exercise stubs remain.
- **Status:** LOG-023, LOG-025 (ruff/black) resolved. pip-audit open → no commit proposed.

### LOG-027 — Correction: the DEV-003 upgrade command given to the user would have removed gate tools
- **Defect (agent advice, not code):** the proposed `uv lock --upgrade-package … && uv sync && uv export …`
  used plain `uv sync`, which is exact by default: it removes everything not in the lock's default
  set. black, mypy, bandit, pytest-cov come from the `dev` extra (pyproject.toml:24), and pip-audit
  is not in the lock (LOG-017). The command would have uninstalled gate tools.
- **Corrected command:** `uv sync --extra dev --inexact`. The `uv export` flags stay as in the
  header of the current requirements.txt (no dev extra), so the audited set is unchanged.
- **Status:** corrected before the user ran it.

### LOG-028 — DEV-003 upgrade: lock step succeeded, sync and export did not run
- **Observed 2026-10-27:** `uv.lock` rewritten at 20:07 with urllib3 2.8.0, multidict 7.2.1,
  virtualenv 21.15.0, aiohttp 3.14.5, certifi 2026.10.23, pillow 13.0.0, filelock 4.2.4. All at or
  above the fixed-in versions. filelock 4.x resolved, so virtualenv 21.15.0 lifted the `<4` cap
  (LOG-024 question answered: filelock is NOT an accepted-risk item).
- **Not applied:** `.venv` still holds the old versions; `requirements.txt` unchanged (15:43).
  The `&&` chain stopped after `uv lock`, so `uv sync` failed or was not reached. The cause was not
  observable by the agent: dep-guard blocks even `uv sync --dry-run`.
- **Gate effect:** pip-audit still 105 vulns (it scans requirements.txt, which is stale).
- **Status:** open; user to run `uv sync --extra dev --inexact` and share its output.

### LOG-029 — DEV-003 lock upgrade applied; pip-audit 105 → 31 (litellm only)
- **Applied by the user 2026-10-27:** `uv sync --extra dev --inexact` + `uv export` (20:34).
  Installed = requirements.txt for all 7: urllib3 2.8.0, multidict 7.2.1, virtualenv 21.15.0,
  aiohttp 3.14.5, certifi 2026.10.23, pillow 13.0.0, filelock 4.2.4. Gate tools retained.
- **pip-audit:** 31 known vulnerabilities in 1 package, litellm 1.82.6 (was 29 in LOG-024; new
  advisories). Remaining red is entirely the DEV-003 accepted risk (tau2 pins `<1.82.7`).
- **Regression checks:** pillow 12→13 major: matplotlib 3.11.1 renders a PNG (Agg) under
  PIL 13.0.0; tau2 registers all 6 domains; aiohttp/litellm import. black, ruff, mypy, bandit,
  gitleaks PASS; pytest 21 passed / 21 collected.
- **Status:** LOG-019, LOG-024, LOG-028 resolved. litellm exception awaits the user's recorded
  decision before any commit is proposed.

### LOG-030 — litellm 1.82.6 advisories triaged: all 19 unique target the LiteLLM Proxy server
- **Method:** `pip-audit --desc -f json`; 31 rows = 19 unique IDs (duplicates across aliases).
  Every description names a Proxy HTTP endpoint or proxy auth path: `/config/update`,
  `/prompts/test` (SSTI, x2), proxy API-key DB query, MCP `/mcp-rest/test/*` and MCP auth,
  `/guardrails/test_custom_code`, Host-header route auth, `/user/update`, key `allowed_routes`,
  Skills ZIP upload, `/health/test_connection`, provider-call redirect, `api_base` SSRF,
  JWT/OIDC cache key, SSO debug callback XSS, password hashing, `/utils/transform_request`.
- **Our usage:** SDK only. `src/` and tau2 core import `completion`, `completion_cost`,
  `Cache`, `ModelResponse`/`Usage`. No code starts the proxy server. The only `litellm_proxy`
  references (`vendor/.../experiments/agentify_tau_bench/`) are *clients* of a remote proxy, in
  an experiment we do not run. fastapi/uvicorn are installed (transitively), so the server
  *could* be started; nothing does.
- **Limit:** triage read the first ~230 chars of each description, not every full advisory.
- **Conclusion:** no advisory is reachable through the code paths this project executes today.
  Becomes material if a LiteLLM Proxy is ever deployed (Step 6). Supports DEV-003's acceptance.

### LOG-031 — EXC-001 recorded (user-approved): litellm pip-audit exception
- See `Project_Notes.md` EXC-001. Gate still red by design; commit proposal now permitted while
  the red set is exactly the 19 triaged litellm IDs of LOG-030.

### LOG-032 — Commit-message proposal retracted
- **Error (agent):** after EXC-001 the agent proposed a COMMIT MESSAGE with pip-audit red. The
  agent's operating rules forbid proposing a commit message unless all 8 gates pass; a recorded
  exception does not change that. The Stop hook re-ran pip-audit and blocked.
- **Mechanism gap:** `~/.claude/scripts/quality_gates.py:45` runs `pip-audit -r requirements.txt`
  with no ignore list, so EXC-001 is invisible to the gate.
- **Fix:** proposal withdrawn. EXC-001 stands as the user's risk decision; committing is the
  user's own call. Making the gate honour it needs a change to the user's global harness
  (e.g. per-project `--ignore-vuln <ID>` list), which is the user's to make.
- **Status:** open, user decision.

### LOG-033 — API keys written into `.env.example` instead of `.env`
- **Observed 2026-10-27 21:38:** no `.env` exists; `.env.example` modified 21:35 (432 → 540 B).
  `gitleaks --redact` reports 2 `generic-api-key` findings in `.env.example`. Values not read
  by the agent; `Secrets()` loads neither key (`False False`).
- **Risk:** `.env.example` is not gitignored. It would be committed and published with the keys.
  No git repo exists yet, so nothing has been committed.
- **Fix:** user to move the file to `.env` (gitignored) and restrict it; agent then restores the
  blank template from its known 432-byte content. Gitleaks gate will go red until then.
- **Status:** open, user action.
- **Resolved 2026-10-27 21:42:** `.env` created by the user; `Secrets()` loads both keys
  (`True True`); `.env.example` restored, 0 key lines with values.

### LOG-034 — gitleaks flags `.env` itself; allowlist edit needs user approval
- **Symptom:** gitleaks gate red, 2 `generic-api-key` findings in `.env`.
- **Cause:** same as LOG-010: `gitleaks detect --no-git` walks the working tree and ignores
  `.gitignore`. Correction: the agent had told the user `.env` would not be counted.
- **Proposed fix:** add `'''(^|/)\.env$'''` (exact name, not `.env.example`) to the
  `[allowlist] paths` of `.gitleaks.toml`, then falsify with a fake key in a scratch `.env.example`.
- **Not applied:** the edit was refused by the permission classifier as weakening a security
  control. User decision required.
- **Also:** `.env` mode is 664 (group-readable); `chmod 600` from the instructions did not apply.
- **Status:** open, user decision.

## 2026-10-28 — Stop-hook re-run: no code changed this session

### LOG-035 — Gates 1–5 pass; pip-audit and gitleaks red, both awaiting user decisions
- **pip-audit:** 31 rows / 19 unique IDs in litellm 1.82.6, the same set triaged in LOG-030 and
  accepted as EXC-001. No new advisory. The gate stays red until the harness honours EXC-001
  (LOG-032). Out of agent scope: needs a change to the user's global gate script.
- **gitleaks:** 2 `generic-api-key` findings in `.env`, the same as LOG-034. The fix (an
  exact-name `.env` allowlist entry in `.gitleaks.toml`) was proposed and has not been approved.
- **Status:** both open, user decision. No commit proposed.

### LOG-036 — M0 dry-run harness and enforced budget guard built (user chose option A)
- **Added:** `src/ccp/budget.py` (BudgetGuard: call/token/spend ceilings from `budget:` in
  config; `check()` before each call raises, `record()` after never raises; breach is sticky),
  `src/ccp/dry_run.py` (plan-only by default; `--live` runs 1 tau2 trial and writes
  `results/dry_run_<ts>.json` + a per-call ledger with counts only, no content).
- **Hook point:** every text-path tau2 LLM call goes through `tau2.utils.llm_utils.generate`,
  which calls the module-level name `completion`; the guard patches that name. Verified by
  grep across `src/tau2` and by a test that calls tau2's real `generate`.
- **Why sticky:** `tau2.runner.progress.run_with_retry` catches *any* exception and retries
  the trial, then returns a failed simulation. A raise alone would be swallowed; the stuck
  breach makes the retries free, and `main` exits 2 on breach. `max_retries: 0` for the dry run.
- **Config changes (not blueprint deviations; blueprint STAGE 3 names no dry-run domain):**
  `dry_run.domain` retail → telecom (the 90K shrink rule is telecom's); `max_steps` 30 → 200
  (tau2's default; 30 would truncate trials and understate tokens/trial).
- **Known limit:** tau2 calls LiteLLM directly, so the router's fallback chain is not used in
  the dry run; it uses the first deployment of `reasoning` and `user_simulator`.
- **Tests:** 21 new (42 total). Falsification: 17 hand mutants across both modules, 17 killed.
- **Gap:** no Hypothesis property test yet; `hypothesis` is not installed.
- **LOG-035 re-check 2026-10-28 08:59 (after LOG-036):** same 19 litellm IDs and same 2
  `.env` findings; nothing new from the dry-run code. Both still wait on the user.

### LOG-037 — Stale `guard` fallback replaced (user-approved 2026-10-28)
- **Symptom:** `configs/config.yaml` guard chain still listed `groq/meta-llama/llama-guard-4-12b`,
  dropped at M0 (blueprint 1.5: 8K context, `license:other`).
- **Fix:** fallback is now `cerebras/gpt-oss-120b` (cross-provider, per blueprint 1.5).
- **Test:** `tests/test_config.py` asserts no llama-guard and ≥2 providers in the chain.
  Falsified: restoring the old line makes it fail. Suite 43/43.
- **Also 2026-10-28:** user ran `chmod 600 .env .env.example`; verified `-rw-------`, owner
  only. LOG-034's permission note resolved; the gitleaks finding remains open.
- **LOG-035 re-check 2026-10-28 09:17 (after LOG-037):** unchanged, the same 19 litellm IDs and
  2 `.env` findings. gitleaks waits on the user's `.gitleaks.toml` edit; pip-audit waits on
  the global gate script.

### LOG-038 — Correction to LOG-030: `litellm.proxy` *is* imported; the HTTP server is not
- **Observed 2026-10-28:** importing `ccp.router`, `ccp.dry_run`, `tau2.utils.llm_utils` and
  `tau2.runner.batch` loads 7 `litellm.proxy.*` modules (`_types`, `proxy_cli`,
  `spend_tracking.*`, `types_utils.*`). `litellm.proxy.proxy_server`, which holds the HTTP
  endpoints the 19 advisories name, is not loaded.
- **Consequence:** an EXC-001 justification of "Proxy code never imported" would be false. The
  accurate claim is "the Proxy HTTP server module is never imported or started". Any test or
  VEX statement must assert on `litellm.proxy.proxy_server`, not on `litellm.proxy`.
- **Also (PI report, OSV PYSEC-2026-2):** tau2's `<1.82.7` cap (vendor commit e40aba6) blocks
  litellm 1.82.7/1.82.8, which shipped credential-harvesting malware. An upgrade to ≥1.83.10 that
  excludes those two versions is untested, not impossible.
- **Status:** open, user decision on the route (see chat 2026-10-28).

### LOG-039 — LOG-034 resolved: `.env` allowlisted by the user; falsified
- **Change (user, 2026-10-28):** `'''(^|/)\.env$'''` added to `[allowlist] paths` in
  `.gitleaks.toml`. The Stop hook's gitleaks gate now passes.
- **Falsification:** in a scratch dir, the same fake `gsk_` key was written to `.env` and
  `.env.example`, and gitleaks was run with the project config. Exit 1 and exactly 1 finding,
  in `.env.example`. The rule exempts only the exact filename `.env`; the publishable template
  is still scanned. The scratch dir was deleted afterwards.
- **Remaining red:** pip-audit only (the 19 litellm IDs, EXC-001/LOG-038). Waits on the user's
  route choice (A / B / A-then-B) and the edit to the global gate script.

## 2026-10-28 — First live dry runs (user-run)

### LOG-040 — Both dry runs failed: Cerebras rejects tau2's tool-call format
- **Symptom:** `results/dry_run_20261028T094915Z.json` (mock) and `...094946Z.json` (telecom):
  1 trial each, `termination_reason = infrastructure_error`, 0 messages, 2 LLM calls recorded.
  tau2's `results.json` → `litellm.BadRequestError: CerebrasException -
  messages.3.assistant.tool_calls.0.name: property ... is unsupported`.
- **Cause:** the 3rd call is the first to carry a tool call in its history. tau2 serialises tool
  calls with a non-standard top-level `name` (`llm_utils.py:182`). Calls 1–2 succeeded, so both
  providers and both keys work.
- **Fix:** `src/ccp/compat.py`, installed inside `guarded_tau2` (DEC-010). Regression test
  reproduces it through tau2's real `generate` with a tool-call history.
- **Measured anyway:** these numbers are NOT tokens/trial. Telecom: 8,762 prompt tokens over 2
  calls; the agent's first call alone sent 6,397 prompt tokens.

### LOG-041 — Agent defects found by the failed runs
- **Report presented a crashed trial as a measurement:** `summarise` extrapolated 9,013 tokens to
  1.8M for the full run from a trial that never ran. Fixed: trials ending in
  `infrastructure_error` / `unexpected_error` or with 0 messages are invalid; the estimate is
  `null` and `main` exits 4.
- **Report write could crash:** `results/` was created only by the first ledger write, so a run
  failing before call 1 could not write its report. Fixed with an explicit `mkdir`.
- **Test-isolation bug:** `test_compat.py` shared a module-level message dict, so a mutating
  implementation cleaned it and the no-mutation test passed. Found by a surviving mutant;
  fixed with a per-test factory.
- **Falsification:** 9 + 3 hand mutants over the new lines, all killed after the fixes.

### LOG-042 — pip-audit gate green via the accepted-risk list (route A)
- `.pip-audit-ignore` (19 IDs) + `tests/test_supply_chain.py` (falsified: an injected
  `import litellm.proxy.proxy_server` fails it). `pip-audit ... --ignore-vuln ×19` → exit 0,
  "No known vulnerabilities found, 31 ignored". tau2 is still unaudited (vendored, not on PyPI).
- **Defect in the user's gate edit:** `~/.claude/scripts/quality_gates.py:110` is indented with a
  tab; `py_compile` → `TabError`. The Stop hook cannot run until it is fixed. It is the user's
  global file, so the agent did not edit it.
- Gates (run by the agent 11:09): black, ruff, mypy, bandit, gitleaks, pytest 54/54 pass;
  pip-audit passes with the list.

### LOG-043 — Dry runs #2: mock valid; telecom halted by Groq TPM 429
- **mock** (`results/dry_run_20261028T101149Z.json`): valid. `user_stop`, reward 1.0, 10 messages,
  7 calls, **5,545 tokens/trial** (agent 2,682 / user 2,863). Confirms the LOG-040 fix on Cerebras.
- **telecom** (`...101236Z.json`): `infrastructure_error` on call 13: `litellm.RateLimitError`,
  Groq `openai/gpt-oss-120b` TPM **limit 8,000**, used 6,322, requested 3,481. Before it,
  12 calls / **69,576 tokens** with the trial unfinished, so a lower bound only. Agent prompts grew
  6,397 → 7,556 tokens/call; the user sim used ~2.4–3.2K/call.
- **Cause:** tau2 calls LiteLLM directly, so the router's backoff never ran (the limit noted in
  LOG-036); with `max_retries: 0`, tau2 ended the trial on the first 429.
- **Fix:** `src/ccp/backoff.py` retries `TRANSIENT_ERRORS` on the *same* deployment (no fallback,
  so the measured model is unchanged), waiting max(Retry-After, exponential) capped at
  `router.retry.max_backoff_s`, using `router.retry` from config. It sits inside the guard, so
  one logical call is counted once and rejected 429s are free.
- **Config:** `providers.groq.free_tpm` 15,000 → 8,000 (provider's 429 body; within the 6–15K
  range in CLAUDE.md, which is per model).
- **Tests:** 65/65. Falsification: 9 mutants over the new lines; one survivor (run_live not
  passing `router.retry`) killed by a new run_live test.
- **Expectation for re-run:** a lower bound of ~70K at call 12, with the prompt growing about
  150 tokens/call, makes the 90K shrink trigger likely to fire, as CLAUDE.md predicted. If the
  200K budget ceiling trips first, the report is still a lower bound (exit 2), not a measurement.

### LOG-044 — Telecom dry run #3 valid: 130,455 tokens/trial, shrink trigger fired
- `results/dry_run_20261028T104836Z.json`: exit 0, `valid_measurement: true`, reward 1.0, 26
  calls, 1,004 s. The retry fix (LOG-043) carried the trial through Groq's TPM limit.
- Ledger total equals the sum of the two sides (81,957 + 48,498 = 130,455). The 12th assistant
  message is tau2's fixed greeting, not an LLM call.
- Recomputed budget and its limits: `Project_Notes.md` MEAS-001.

### LOG-045 — S-24 frozen (option A); hypothesis pinned; CLAUDE.md updated (user-approved)
- **S-24 / S-40:** `src/ccp/subsets.py` → `configs/task_sets/s-40.json` (the official `test`
  split) and `s-24.json` (seed 42; strata 12/6/4/2). Strata of `test` reproduced exactly as the
  blueprint states (21/10/7/2); `test` ∩ `train` = ∅. sha256: s-24 `d1b1ccc7…`, s-40 `5e8d993f…`.
- **Tests:** `tests/test_subsets.py` checks reproducibility from the seed, test-only membership,
  disjointness from `train`, the allocation, that both ≥10 tasks are kept, the boundaries, and
  the overwrite refusal. Falsification: 7 mutants, 6 killed; the survivor (`sorted(chosen)` in
  place of test-split order) is equivalent, because the `test` split is already sorted.
- **Hazard found:** the first version of the overwrite test ran against the real frozen dir, so
  its mutant re-wrote the frozen files. Their content was unchanged (the builder was intact, and
  the reproducibility test passes). The test now runs in a temp dir.
- **hypothesis==6.170.12** added to `[project.optional-dependencies] dev`. Not installed: the user
  runs the lock, sync and export.
- **CLAUDE.md:** measured tokens/trial, Groq TPM 8,000, S-24 fired and frozen, status. The
  settled decisions are untouched.
- Suite 81/81.
- **LOG-042 TabError resolved (checked 2026-10-28):** line 110 is now 8 spaces and `py_compile` passes.

### LOG-046 — Guard property tests; L0 baseline runner (pilot/full, resumable)
- **hypothesis 6.170.12** installed by the user (import verified). It is not in
  `requirements.txt` (dev-only export), so pip-audit does not cover it.
- **`tests/test_budget_properties.py`:** a stateful machine (200 examples × ≤40 steps;
  invariants: counters never decrease, call ceiling hard, breach sticky and blocking, crossing
  a ceiling always breaches) + MR1 (splitting tokens preserves the breach outcome), MR2 (a higher
  ceiling never admits fewer calls), and an overshoot bound. Falsification: 6 mutants, 5 killed.
  The survivor re-evaluates the breach on every record: equivalent for safety (the breach stays
  set), so only the message text could differ.
- **Guard:** a `threading.Lock` (tau2 may run trials on threads); `halt(reason)`; `ts` per ledger
  line. **Backoff:** `on_exhausted` trips the guard once retries are spent (e.g. a daily cap), so
  the remaining trials fail free and fast; a resume re-runs them (tau2 re-runs
  infrastructure-error sims, `checkpoint.py:163-181`).
- **`src/ccp/baseline.py`:** phases `pilot` (1 trial/task = 24) and `full` (resume to k=5, 96
  more) in one tau2 run dir `ccp_l0_s24_k5` (`auto_resume=True`, trial-major order, seeds derived
  from `seed` 42 so trial 0 matches across phases: `batch.py:748-749,822-824`). Budget per
  invocation = remaining × per-trial × 2.0 (pilot uses MEAS-001; full uses the pilot mean). The
  full phase exits 5 if the pilot mean > 1.5 × 130,455 unless `--accept-cost` is given. Exit
  codes: 0 done · 2 halted (resume) · 3 keys · 4 trials to retry · 5 review · 6 pilot first.
  pass^k is computed only when every task has k valid trials, and cross-checked against tau2's
  `compute_metrics().pass_hat_ks`.
- **Tests:** 100/100. Falsification: 13 mutants, 12 killed first; the survivor (`>` vs `>=` at
  the review limit) is killed by an exact-limit test.
- **Gate script** (`~/.claude/scripts/quality_gates.py`) run by the agent: the first attempt
  failed on a PyPI read timeout (network); the second exited 0 (all gates pass).

### LOG-047 — PI paid-inference survey: counter-findings that change the plan
- Report: `research-outputs/paid-inference-options-2026-10-28.md` (19 sources, read 2026-10-28).
- **My 33 h estimate was wrong:** it ignored daily caps. Per the PI, Groq free gpt-oss-120b is
  200K tokens/day + 1K requests/day (about 4 trials/day of user-sim load), and Cerebras has no
  permanent free tier ($5 / 30-day credit, 1M tokens/day). A free-tier pilot would take days,
  and the full ladder is infeasible. Both claims need user confirmation in the consoles.
- **Spend ceiling unreliable (verified from the ledger):** litellm prices the Cerebras agent at
  $0.0070/trial against $0.0296 at list price ($0.35 / $0.75 per 1M), and Groq at $0.00.
  `max_spend_usd` must not be relied on for paid runs until the costs come from a pinned
  price table.
- **Config debt (PI, not re-verified by me):** the `judge` model `cerebras/qwen-3-32b` is no longer
  in the Cerebras catalog; the `guard` primary `gpt-oss-safeguard-20b` has a 2K TPM free limit,
  below one policy-sized prompt; `reasoning_effort` is unpinned (provider defaults differ).
- **Status:** awaiting the user's choice of provider.

### LOG-048 — Option B wired; spend accounting moved to a pinned price table
- **Root cause of the $0 Groq costs (reproduced offline):** `litellm.completion_cost` infers the
  provider from `response.model` (`openai/gpt-oss-120b`) and raises "This model isn't mapped yet
  … custom_llm_provider=openai"; `_cost_of` swallows it and returns 0.0. With
  `_hidden_params={"custom_llm_provider": "groq"}` it prices correctly. Cerebras cached tokens
  are priced at $0 by LiteLLM but billed at the full rate (IP7).
- **Fix:** `src/ccp/pricing.py` + `pricing:` in config (rates read 2026-10-28, IP3/IP5/IP7). The
  guard prices from the table; cached tokens come from `usage.prompt_tokens_details.cached_tokens`
  and are billed at the uncached rate when absent (conservative). `dry_run` and `baseline`
  refuse to start (exit 7) if a model in the run has no price.
- **Config:** chain `agent` = [groq/openai/gpt-oss-120b] for scored runs; `reasoning` Groq-first;
  `reasoning_effort: medium` sent to tau2 for both sides (LiteLLM lists it as supported for
  groq and cerebras, so `drop_params` will not strip it); baseline reference cost $0.0212/trial
  (Groq, no cache discount).
- **Tests:** 112/112. Falsification: 13 mutants; 2 survivors (price table not passed in `main`)
  killed by new assertions. Gate script exit 0.
