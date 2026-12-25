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

## [2026-12-25] M0c: `decide` deleted answers that were not exactly "yes" or "no"
- **Severity / confidence:** High / Confirmed.
- **Evidence:** `t0.write_reading` looked for lines ending in `yes` or `no`. With `01,y`, `01,"yes"` or `01,Yes, wrong number` in
  `answers.csv`, the next `decide` wrote an empty form over the user's work. A file saved by a spreadsheet (byte-order mark or
  semicolons) raised `KeyError`, and `01` saved as `1` was never accepted. 5 new test cases failed before the fix.
- **Impact:** up to 20 conversations to read again. The second reading is no longer blind to the first result.
- **Fix:** anything filled in protects the file. The 3 spreadsheet changes are read. `decide` lists rows that are not yes or no.
- **Files:** `src/ccp/t0.py`, `tests/test_t0.py`.

## [2026-12-25] M0c: the budget of a resume left out trials that tau2 runs again
- **Severity / confidence:** Medium / Confirmed.
- **Evidence:** tau2 repeats every trial with an infrastructure error, also those the agent already failed. The ceiling counted
  only the trials still to score. With 5 agent failures, 2 trials left and a margin of 2, the resume halted at
  `max_llm_calls=20` and one trial stayed missing.
- **Impact:** a cell close to its end can halt again and again. With the T0 margin of 4 it needs several agent failures or
  very long trials, so it is possible but not likely.
- **Fix:** ceiling and estimate use `trials_to_pay`. `trials_remaining` and the T0 cap are unchanged.
- **Files:** `src/ccp/baseline.py`, `tests/test_t0.py`.

## [2026-12-25] M0c: the breach alarm looked silent when a trial could not be checked
- **Severity / confidence:** Medium / Confirmed (not used by T0).
- **Evidence:** `outcomes.compare` gave `fires: False` with an unscored trial in one arm. The new test failed before the fix.
- **Fix:** `fires` is `None` if any trial in either arm is unscored (blueprint 5.1b: never counted as clean).
- **Files:** `src/ccp/outcomes.py`, `tests/test_outcomes.py`.

## [2026-12-25] M0c: the test for parallel traces failed at random
- **Severity / confidence:** Low / Confirmed.
- **Evidence:** 1 failure in my first full run (`peak` was 1, 2 needed), then 4 passes alone. The overlap depended on timing.
- **Fix:** the first scripted calls wait until 3 are open (at most 10 s). The assertions are unchanged.
- **Files:** `tests/scripted.py`, `tests/test_parallel.py`.

## [2026-12-25] M0c, second review: a PARTIAL decision file still named a decision
- **Severity / confidence:** Medium / Confirmed.
- **Evidence:** on a PARTIAL run the terminal said "NOT A DECISION" and MLflow said `partial`, but `t0_decision_*.json` held
  `"outcome": "K-T0"`. That file is the evidence for gate T0. The extended test failed before the fix.
- **Fix:** the file says `"outcome": "partial"`, with the rule's result so far in `outcome_so_far`. The MLflow tag and the exit
  code are read from the same field.
- **Files:** `src/ccp/t0.py`, `tests/test_t0.py`.

## [2026-12-25] M0c, second review: an ignored repeat changed the count of bad tool arguments
- **Severity / confidence:** Low / Confirmed. No score was affected.
- **Evidence:** bad arguments first, then an empty message in tau2's repeat: the trial was counted as an empty message.
- **Fix:** the first failure of the agent names the kind.
- **Files:** `src/ccp/baseline.py`, `tests/test_outcomes.py`.

## [2026-12-25] M0c, second review: 2 controls that no test protected
- **Severity / confidence:** Medium / Confirmed. The code was right, only the tests were missing.
- **Correction:** my first review reported 24 of 24 planted faults caught. That run had no fault-free control. One test always
  fails in a copy without git history, which hid 2 survivors: each cell of `run` given the whole T0 cap instead of what is
  left, and a smoke trial that broke off counted as a working customer.
- **Fix:** 1 test for each. No existing assertion was changed.
- **Rerun with 2 fault-free controls:** 22 of 24 caught. 1 survivor changes nothing (a customer's empty message has another
  text). The other, an agent failure in trial 1 standing in for a missing trial 0, is caught by 1 new assertion.
- **Files:** `tests/test_t0.py`, `tests/test_outcomes.py`.
