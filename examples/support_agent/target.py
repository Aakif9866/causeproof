"""What `causeproof --target` needs from an agent project."""

from pathlib import Path

from .agent import PROMPT_FILE, check, explain, make_agent, sandbox
from .tasks import TASKS

__all__ = ["PROMPT_FILE", "SAMPLE_RUNS", "TASKS", "check", "explain", "make_agent", "sandbox"]

SAMPLE_RUNS = Path(__file__).parent / "sample_runs.json"
