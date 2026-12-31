"""Rewind a recorded run to one step, optionally correct that step, and continue live."""

from collections.abc import Callable
from typing import Any

from .record import ReplayError, Run, execute


def replay(agent, run: Run, step: int, complete, sandbox: Callable[[dict], Any] | None = None, check=None,
           correction: Any = None) -> Run:
    """Serve steps 0..step from the recording, then go live.

    With no correction the original step is kept: this is the control group.
    """
    if not 0 <= step < len(run.steps):
        raise ReplayError(f"run has no step {step}")
    env = sandbox(run.task) if sandbox else None
    new = execute(agent, run.task, complete, env, check, served=run.steps[: step + 1], correction=correction,
                  replaying=True)
    if len(new.steps) <= step:
        raise ReplayError("the agent stopped before reaching the chosen step")
    new.meta = {"parent": run.id, "step": step, "corrected": correction is not None}
    return new
