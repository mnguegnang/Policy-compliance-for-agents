# Review log

Written by code-review-improve only.

## [2026-12-24] An empty balance or a refused key was recorded as host failure, permanently
- **Severity / confidence:** High / Confirmed.
- **Evidence:** a local server answered 10 calls, then 402, during `fitness compare`. Result: 30, 40 and 40 failed first
  attempts, exit code 0, outcome `second_host`. After the account was repaired nothing ran again, and the outcome
  stayed. 401 and 403 gave the same result (LiteLLM maps 402 and 403 to a plain `APIError`).
- **Impact:** a balance that ran out would have rejected `gpt-oss-120b`. Only deleting files by hand could undo it.
- **Fix:** `ccp.backoff.with_account_stop` halts the run on 401, 402 and 403 and marks the error. A marked trial is no longer a
  failed first attempt. 400, 404, 429 and 5xx still count as before.
- **Failed first fix:** a new exception type. It broke `test_trace_redacts_key_in_exception`, which requires the original error.
- **After:** the same script records 0 failures, exits with 2, and reaches 40/40 in every arm after the repair.
- **Files:** `src/ccp/backoff.py`, `src/ccp/dry_run.py`, `src/ccp/baseline.py`, `tests/test_account_failures.py`.

## [2026-12-24] The evidence of which side failed was deleted on resume
- **Severity / confidence:** Medium / Confirmed.
- **Evidence:** tau2 deletes a failed trial when it resumes, and we kept only its name. The simulator is the same model in
  every arm, and its failures count against the agent under test.
- **Fix:** `ccp_failure_details.json` keeps the side, error type and message. `decide` prints and saves the counts per side.
  The rule is unchanged: all failures still count.
- **Files:** `src/ccp/baseline.py`, `src/ccp/fitness.py`, `tests/test_account_failures.py`, `tests/test_fitness.py`.

## [2026-12-24] Controls that no test protected
- **Severity / confidence:** Medium / Confirmed.
- **Evidence:** faults planted in copies outside the repo. Survivors: `compare` opened by an invalid trial; the project budget
  ignored by `_left`; the cap ignored by `trial` and `probe`; other arms' spending added to cost per trial; a refused arm
  skipped; the simulator's allow-list removed; the agent's own words taken as the customer's number (R1).
- **Fix:** tests added in `tests/test_fitness.py` and `tests/test_violations.py`. No existing assertion was changed.

## [2026-12-24] Open: proposals for the user, not applied
- 1 dead or unscored arm blocks the decision, even when the default agent is eligible.
- Only the default agent gets a trial before `compare`; the 2 new candidates get none with tools.
- Calls that time out never reach the ledger (5 requests, 0 ledger lines), and each may wait 600 seconds.
- 5 tries give up after about 17 seconds, and that costs the arm 1 of its 2 allowed failures.
- An arm keeps running after its 3rd failure within 1 command; it stops only at the next command.
- `refuel_data` gives a new draft bill a random ID. No shipped task reaches this, because C1001 already has a draft bill.
