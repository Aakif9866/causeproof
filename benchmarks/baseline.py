"""Pass rate of the demo agent: uv run python -m benchmarks.baseline [trials]"""

import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from causeproof.llm import DeepSeek
from causeproof.record import Store, execute
from examples.support_agent.agent import check, make_agent, sandbox
from examples.support_agent.tasks import TASKS


def main(trials: int = 3):
    llm, store, passed = DeepSeek("dev"), Store(), defaultdict(list)
    before = llm.ledger.total()

    def one(task):
        return store.save(execute(make_agent(), task, llm, sandbox(task), check))

    with ThreadPoolExecutor(8) as pool:
        for run in pool.map(one, TASKS * trials):
            passed[run.task["name"]].append(run)
    for name, runs in passed.items():
        print(f"{name:26} {sum(r.ok for r in runs)}/{trials}  steps={[len(r.steps) for r in runs]}",
              *{r.error for r in runs if r.error})
    print(f"spent ${llm.ledger.total() - before:.4f}, total ${llm.ledger.total():.4f}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
