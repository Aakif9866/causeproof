"""Test each suspect step with a controlled experiment.

Both groups replay the run up to the suspect step and continue live. The control group keeps the
original step, the treated group gets the correction. Agents are random, so without the control a
lucky retry looks like a cure.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import comb

from .diagnose import MAX_SUSPECTS, Suspect
from .record import ReplayError, Run
from .replay import replay

TRIALS = 16  # per group; 8 rarely detects a rise from 50% to 95%
BATCH = 4
MAX_TESTED = MAX_SUSPECTS + 1  # the LLM's suspects, plus room for a read that no longer reproduces
ALPHA = 0.05 / MAX_TESTED  # Bonferroni: up to 4 suspects are tested per run


def fisher(treated: int, control: int, n: int) -> float:
    """One-sided p-value for `treated` passes out of n against `control` passes out of n."""
    total = treated + control
    return sum(comb(n, k) * comb(n, total - k) for k in range(treated, min(n, total) + 1)) / comb(2 * n, total)


def settled(treated: int, control: int, done: int) -> bool | None:
    """The final verdict if no remaining trial can change it, else None.

    Stopping only when the verdict is certain leaves the error rate the same as running every trial.
    """
    left = TRIALS - done
    if fisher(treated, control + left, TRIALS) <= ALPHA:
        return True
    if fisher(treated + left, control, TRIALS) > ALPHA:
        return False
    return None


@dataclass
class Verdict:
    step: int
    why: str
    status: str  # "confirmed", "not confirmed" or "invalid"
    treated: int = 0
    control: int = 0
    trials: int = 0
    note: str = ""
    correction: dict | None = None


def verify(agent, run: Run, suspect: Suspect, complete, sandbox, check, on_run: Callable[[Run], object] = lambda r: None) -> Verdict:
    fix = suspect.correction(run)
    v = Verdict(suspect.step, suspect.why, "invalid", correction=fix)

    def trial(correction) -> bool:
        r = replay(agent, run, suspect.step, complete, sandbox, check, correction)
        on_run(r)
        return bool(r.ok)

    try:
        with ThreadPoolExecutor(2 * BATCH) as pool:
            verdict = None
            while verdict is None:
                jobs = [(pool.submit(trial, fix), pool.submit(trial, None)) for _ in range(BATCH)]
                for t, c in jobs:
                    v.treated += t.result()
                    v.control += c.result()
                v.trials += BATCH
                verdict = settled(v.treated, v.control, v.trials)
    except ReplayError as e:
        v.note = str(e)
        return v
    v.status = "confirmed" if verdict else "not confirmed"
    return v


def add_rechecked(run: Run, suspects: list[Suspect], changed: list[int]) -> list[Suspect]:
    """Add reads that did not reproduce, unless the LLM already suspects that step."""
    known = {s.step for s in suspects}
    extra = [Suspect(step=i, why="re-running this tool gives a different result", args=run.steps[i].request)
             for i in changed if i not in known]
    return (suspects + extra)[:MAX_TESTED]


def root_cause(verdicts: list[Verdict]) -> Verdict | None:
    """The earliest confirmed step: correcting a later step can also rescue a run that went wrong before it."""
    return min((v for v in verdicts if v.status == "confirmed"), key=lambda v: v.step, default=None)
