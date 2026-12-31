"""Second benchmark: failures the agent makes by itself, where luck plays a part.

    uv run python -m benchmarks.natural

For each failure, every suspect is judged twice: by one retry, and by the controlled trials. The truth
comes from fresh replays that neither method sees. A placebo correction (same tool calls, reworded text)
is also tested; it cannot help, so confirming it is always an error.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from causeproof.diagnose import Suspect, diagnose
from causeproof.llm import DeepSeek
from causeproof.record import execute
from causeproof.replay import recheck, replay
from causeproof.verify import add_rechecked, fisher, verify
from examples.support_agent.agent import check, explain, make_agent, sandbox
from examples.support_agent.tasks import HARD_TASKS

OUT = Path(__file__).parent / "results" / "natural.jsonl"
AGENT = make_agent()
RUNS, KEEP = 12, 3  # runs per task, and failures used per task
TRUTH = 20  # fresh replays per group


def placebo(run) -> Suspect:
    m = run.steps[0].response["choices"][0]["message"]
    calls = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}
             for c in m.get("tool_calls") or []]
    return Suspect(step=0, why="placebo", content="One moment while I check this.", tool_calls=calls)


def truth(run, step: int, fix: dict | None, llm) -> int:
    with ThreadPoolExecutor(8) as pool:
        return sum(pool.map(lambda _: bool(replay(AGENT, run, step, llm, sandbox, check, fix).ok), range(TRUTH)))


def one_case(run) -> dict:
    llm = DeepSeek("natural")
    problem = explain(run)
    suspects, dropped = diagnose(run, problem, llm)
    rows = []
    for s in [*add_rechecked(run, suspects, recheck(AGENT, run, sandbox)), placebo(run)]:
        fix = s.correction(run)
        v = verify(AGENT, run, s, llm, sandbox, check)
        row = {"placebo": s.why == "placebo", **asdict(v)}
        if v.status != "invalid":
            row["retry_ok"] = bool(replay(AGENT, run, s.step, llm, sandbox, check, fix).ok)
            if not row["placebo"]:
                treated, control = truth(run, s.step, fix, llm), truth(run, s.step, None, llm)
                row |= {"truth_treated": treated, "truth_control": control, "real": fisher(treated, control, TRUTH) <= 0.01}
        rows.append(row)
    return {"task": run.task["name"], "problem": problem, "dropped": dropped, "failed_run": asdict(run), "suspects": rows}


def main():
    llm, lock = DeepSeek("natural"), threading.Lock()
    with ThreadPoolExecutor(12) as pool:
        runs = list(pool.map(lambda t: execute(AGENT, t, llm, sandbox(t), check), HARD_TASKS * RUNS))
    rates = {t["name"]: sum(r.ok for r in runs[i :: len(HARD_TASKS)]) for i, t in enumerate(HARD_TASKS)}
    failures = [r for i in range(len(HARD_TASKS)) for r in [x for x in runs[i :: len(HARD_TASKS)] if not x.ok][:KEEP]]
    OUT.write_text(json.dumps({"runs_per_task": RUNS, "passes": rates}) + "\n")

    def go(run):
        case = one_case(run)
        with lock, OUT.open("a") as f:
            f.write(json.dumps(case) + "\n")
        print(case["task"], [("P" if s["placebo"] else "S", s["step"], s["status"], f"{s['treated']}v{s['control']}/{s['trials']}",
                              s.get("retry_ok"), s.get("truth_treated"), s.get("truth_control"), s["note"][:40]) for s in case["suspects"]], flush=True)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(go, failures))
    print(rates, f"\ntotal spent ${llm.ledger.total():.4f}")


if __name__ == "__main__":
    main()
