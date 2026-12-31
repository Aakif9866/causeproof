# Decisions

Each entry: what was chosen, what else was possible, and why.

## 1. The budget is reserved before a call and settled after it
Alternative: add up the cost after each response. With parallel calls, many can start before any
cost is recorded, so the limit is passed. Reserving the worst case first makes the limit hold.
