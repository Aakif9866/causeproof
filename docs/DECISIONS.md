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
