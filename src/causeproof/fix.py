"""Turn a confirmed cause into a prompt rule, and accept it only if it helps and breaks nothing."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from .diagnose import transcript
from .record import Run, execute
from .verify import TRIALS, Verdict, fisher

GUARD_TRIALS = 3  # per other task
ATTEMPTS = 3  # rules tried per failure
MIN_PASS = 13  # of TRIALS, for a saved case. An agent that is right 95% of the time passes 99% of these.
PROMPT = """You improve the system prompt of an AI agent. You get a failed run, what went wrong, and the step
proven to be the cause. Write one short general rule to add to the system prompt so this kind of failure
stops. Describe how the agent should work, such as what to check or search for and when. Do not mention this
customer, order or item, and do not state the answer to this one case.
Reply with JSON only: {"rule": "..."}"""


class Rule(BaseModel):
    rule: str = Field(min_length=10, max_length=600)


def propose(run: Run, cause: Verdict, problem: str, llm, rejected: list[tuple[str, str]] = ()) -> str:
    text = (f"{transcript(run)}\n\nWHAT WENT WRONG: {problem}\nPROVEN CAUSE: step {cause.step}. {cause.why}\n"
            f"Correcting it with {json.dumps(cause.correction)[:1500]} fixed the run in {cause.treated} of "
            f"{cause.trials} replays, against {cause.control} of {cause.trials} without the correction.")
    for rule, reason in rejected:
        text += f"\nALREADY TRIED AND REJECTED: {rule!r} because {reason}. Propose a different approach."
    reply = llm(messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
                response_format={"type": "json_object"})
    return Rule.model_validate_json(reply["choices"][0]["message"]["content"]).rule


@dataclass
class Gate:
    accepted: bool
    reason: str
    before: int
    after: int
    broken: list[str] = field(default_factory=list)
    others: dict[str, list[int]] = field(default_factory=dict)  # task -> [passes before, passes after]


def passes(make_agent, prompt: str, tasks: list[dict], trials: int, llm, sandbox, check) -> list[int]:
    def one(task):
        # replaying=True makes an API outage raise instead of counting as a failed trial
        return bool(execute(make_agent(prompt), task, llm, sandbox(task), check, replaying=True).ok)

    with ThreadPoolExecutor(16) as pool:
        ok = list(pool.map(one, [t for t in tasks for _ in range(trials)]))
    return [sum(ok[i * trials : (i + 1) * trials]) for i in range(len(tasks))]


def gate(make_agent, old: str, new: str, task: dict, others: list[dict], llm, sandbox, check) -> Gate:
    def both(tasks, trials):  # old and new prompt side by side
        with ThreadPoolExecutor(2) as pool:
            return pool.map(lambda p: passes(make_agent, p, tasks, trials, llm, sandbox, check), (old, new))

    [before], [after] = both([task], TRIALS)
    g = Gate(False, "", before, after)
    if fisher(after, before, TRIALS) > 0.05 / ATTEMPTS or after < MIN_PASS:
        g.reason = f"the failed task did not clearly improve ({before}/{TRIALS} before, {after}/{TRIALS} after)"
        return g
    was, now = both(others, GUARD_TRIALS)
    g.others = {t["name"]: [a, b] for t, a, b in zip(others, was, now)}
    # ponytail: 3 trials only catch large drops; raise GUARD_TRIALS to catch smaller ones.
    g.broken = [n for n, (a, b) in g.others.items() if a == GUARD_TRIALS and b < GUARD_TRIALS - 1]
    g.accepted = not g.broken
    g.reason = f"it breaks {', '.join(g.broken)}" if g.broken else "the failed task improved and nothing else broke"
    return g


def save_case(folder: Path, run: Run, problem: str, cause: Verdict, rule: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run.task['name']}.json"
    path.write_text(json.dumps({"task": run.task, "problem": problem, "cause": asdict(cause), "rule": rule,
                                "min_pass": MIN_PASS, "trials": TRIALS}, indent=2) + "\n")
    return path


def run_cases(folder: Path, make_agent, prompt: str, llm, sandbox, check) -> list[tuple[str, int, int, bool]]:
    """(name, passes, trials, ok) for every saved case."""
    out = []
    for path in sorted(folder.glob("*.json")):
        c = json.loads(path.read_text())
        [n] = passes(make_agent, prompt, [c["task"]], c["trials"], llm, sandbox, check)
        out.append((path.stem, n, c["trials"], n >= c["min_pass"]))
    return out
