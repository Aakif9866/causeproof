"""Does the accepted rule help on tasks the gate never saw? uv run python -m benchmarks.heldout"""

import json

from benchmarks.faults import OUT as FAULTS
from causeproof.fix import passes
from causeproof.llm import Model
from examples.support_agent.agent import PROMPT, check, make_agent, sandbox
from examples.support_agent.tasks import HARD_TASKS

RULE = "Before issuing any refund, also search the policy documents for limits on the refund amount, and follow them."
TRIALS = 4


def main():
    llm = Model("heldout")
    after = passes(make_agent, f"{PROMPT}\n{RULE}", HARD_TASKS, TRIALS, llm, sandbox, check)
    result = {"rule": RULE, "trials": TRIALS, "passes": dict(zip([t["name"] for t in HARD_TASKS], after))}
    FAULTS.with_name("heldout.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result, f"total spent ${llm.ledger.total():.4f}")


if __name__ == "__main__":
    main()
