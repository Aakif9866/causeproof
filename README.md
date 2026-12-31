# causeproof

**Find out why an AI agent failed, and prove it.**

When an agent fails, the usual routine is to read a long log, guess which step went wrong, change the
prompt and run it again. If it passes, the change gets the credit. But agents are random, so a pass may be luck.

causeproof treats each guess as an experiment. It rewinds the failed run to the suspect step and replays it
many times in two groups: one with a correction, one unchanged. A step is called the cause only if the
corrected group clearly does better.

![A diagnosed run: the cause, both groups of replays, and three rejected fixes](docs/viewer.png)

## Try it without an API key

Needs [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Aakif9866/causeproof && cd causeproof
uv run causeproof serve --demo      # then open http://127.0.0.1:8000
```

Or with Docker: `docker build -t causeproof . && docker run -p 127.0.0.1:8000:8000 causeproof`

## How it works

1. **Record.** Every model and tool call is saved.
2. **Diagnose.** An LLM names up to three suspect steps with a correction for each. Every recorded read is
   also run again in a sandbox, for free; a result that changed becomes a suspect too.
3. **Prove.** Each suspect gets up to 16 corrected and 16 unchanged replays, compared with Fisher's exact
   test. The earliest confirmed step is the root cause. If nothing is confirmed, the answer is "inconclusive".
4. **Fix.** An LLM proposes a prompt rule. It is accepted only if the failed task improves and no other task breaks.
5. **Guard.** The case is saved, and `causeproof test` exits 1 if it fails again.

```mermaid
flowchart LR
  A[Failed run] --> B[Suspect steps]
  B --> C1[Replay with correction]
  B --> C2[Replay unchanged]
  C1 --> D{Clearly better?}
  C2 --> D
  D -- yes --> E[Proven cause] --> F[Fix, gate, regression case]
  D -- no --> G[Not the cause, or inconclusive]
```

Replays never touch real systems. Writes run only in a sandbox you provide, and a write tool without one
stops the replay.

## Results

All with `deepseek-flash` on the demo customer-support agent, except Who&When. Ranges are 95% confidence
intervals. Raw data is in [`benchmarks/results`](benchmarks/results); `uv run python -m benchmarks.report`
recomputes every number here.

**Does a useless change get the credit?** A tool returned bad data once, then an irrelevant step was reworded.

| Method | Useless change credited |
|---|---|
| Change it and retry once | 12 of 12 (76% to 100%) |
| causeproof | 0 of 12 (0% to 24%) |

This case is chosen to show the problem, and favours control groups by design.

**Does it find the right step?** 38 failures made by breaking one known step.

| Method | All | Bad tool results | Bad model decisions |
|---|---|---|---|
| LLM's first suspect | 31 of 38 | 5 of 12 | 26 of 26 |
| LLM + one retry | 31 of 38 | 5 of 12 | 26 of 26 |
| LLM + controlled trials | 31 of 38 | 5 of 12 | 26 of 26 |
| LLM + recheck of reads + controlled trials | 38 of 38 | 12 of 12 | 26 of 26 |

The gain here comes from rechecking reads, **not** from the controlled trials: with the recheck, one retry also
gets 38 of 38. These faults fail every time, so there is no luck to rule out. The recheck also suits
faults that vanish when the tool runs again; it cannot see a tool that is wrong every time.

**Natural failures.** 13 failures the agent made by itself. A cause was confirmed in all 13. For the 15 tested
suspects, the verdict matched 40 fresh replays 15 times, against 14 for one retry.

**Diagnosis alone, on public data.** On the 126 Algorithm-Generated logs of
[Who&When](https://github.com/ag2ai/Agents_Failure_Attribution), the first suspect is the exact step in 47%
(38% to 56%), and the step is among the three suspects in 76% (68% to 83%). A random guess gets 12%.
That gap is why causeproof tests several suspects.

**A real fix attempt.** For the run in the screenshot, three LLM-written rules were tried. Two fixed the failing
task but broke another one, and the third did not help. The gate rejected all three.

### Limits

- One agent, one model, small samples. All 13 natural failures are the same mistake: missing the rule that
  refunds above $500 need approval.
- The natural benchmark was planned for more failures and stopped at 13 to stay within budget.
- The injected-fault run used an earlier version with 8 trials per group and a slightly different diagnosis prompt.
- The recheck was added after a development case showed the need for it. That task is excluded from the scores.
- An LLM that never names the real cause leads to "inconclusive", or to a later step that also rescues the run.
- Streaming, async clients and agents that use their own threads are not supported.

## Use it on your agent

```python
from causeproof.record import client, tool   # client replaces OpenAI()

@tool(writes=True)                            # you must say whether a tool changes data
def refund(order_id: str, amount: float, env) -> dict:
    ...                                       # env is your sandbox during a replay
```

Then describe the agent in one module: how to build it, its tasks, a sandbox, and a success check.
[`examples/support_agent/target.py`](examples/support_agent/target.py) is a complete example.

```bash
echo "DEEPSEEK_API_KEY=..." > .env
uv run causeproof run high_value_damaged       # record a run
uv run causeproof diagnose <run id>            # find and prove the cause
uv run causeproof fix <run id> --apply         # or --rule "your own rule"
uv run causeproof test                         # exits 1 if a saved case fails
```

Spending stops at $0.80 in total by default. Set `CAUSEPROOF_LIMIT_USD` to change that.

## Related work

- [AgentRx](https://www.microsoft.com/en-us/research/blog/systematic-debugging-for-ai-agents-introducing-the-agentrx-framework) finds the failing step from the log, without running the agent again.
- [AgentDebugX](https://arxiv.org/abs/2607.18754) diagnoses, then reruns once from a checkpoint.
- [replayd](https://github.com/TaimoorKhan10/replayd) replays runs and tests them, without looking for a cause.
- [Mulligan](https://github.com/onyebuchidaniel60/mulligan) lets you rewind and edit one step of a Hermes agent by hand.

causeproof differs in testing each suspected cause with repeated replays against an unchanged control group.

## More

[How to learn this codebase](docs/LEARN.md) · [Design decisions](docs/DECISIONS.md) · Tests: `uv run pytest` (offline)
