# Decisions

Each entry: what was chosen, what else was possible, and why.

## 1. The budget is reserved before a call and settled after it
Alternative: add up the cost after each response. With parallel calls, many can start before any
cost is recorded, so the limit is passed. Reserving the worst case first makes the limit hold.

## 2. Replay re-runs the agent function and serves recorded replies
Alternative: snapshot and restore the agent's internal state. That needs an adapter per framework.
Serving recorded replies rebuilds the same state in any agent, as long as the agent's own code is
deterministic. If it is not, the request differs from the recording and the replay stops.

## 3. Recorded reads are served, recorded writes are redone in a sandbox
Reads are served because the result the agent saw may itself be the fault. Writes are redone so the
sandbox holds the right state when the replay goes live. A write tool without a sandbox stops the replay.

## 4. `@tool(writes=...)` has no default
A write mistaken for a read could change real data during a replay, so the author must say which it is.

## 5. Success is checked from the database, not by an LLM
An LLM judge would add its own errors to every measurement. An agent that only claims it paid a refund fails.

## 6. Each suspect is tested against a control group
Alternative: apply the correction, retry once, accept a pass. A flaky agent often passes on its own, so
that credits wrong corrections. The control replays the original step the same number of times.

## 7. Sixteen trials per group, stopping early only when the verdict is already certain
Stopping as soon as p looks good raises the false positive rate. Here a test stops only if no result of
the remaining trials could change the verdict, so the error rate is the same as running all of them.
The first version used 8 trials, which would miss most real improvements from a 50% to a 95% pass rate.

## 8. The earliest confirmed step is the root cause
Correcting a later step often rescues a run that went wrong earlier, so several steps can be confirmed.

## 9. Corrections cannot invent evidence or skip to the answer
A tool step can only be corrected by running the real tool again. A model step that was gathering
information cannot be corrected with an action that changes data. Without these rules almost any early
step can be "fixed".

## 10. Reads that no longer reproduce are added as suspects
Added after a development case (`refund_in_window`, corrupted lookup) where the LLM never named the bad
step. It suits the injected tool faults, so the benchmark is also scored without it, and that task is
excluded from the headline numbers.

## 11. A fix gets three attempts, each told why the last one failed
The first rule proposed for a real failure moved it from 0/16 to 1/16 and was rejected. Trying more rules
gives more chances to pass by luck, so the significance level is divided by the number of attempts.

## 12. Every model call has a total deadline
The SDK's timeout restarts whenever a byte arrives. During testing the API held connections open without
answering, and `diagnose` hung for minutes. A call is now abandoned after 90 seconds and retried.

## 13. An unknown model needs a price before it may be called
Guessing a price of zero would silently switch off the spend limit.

## 14. The public demo is static files
A hosted live version would let strangers spend the API key. `causeproof export` writes the viewer and
sample runs as plain files, so the demo has no server, no key and no cost.
