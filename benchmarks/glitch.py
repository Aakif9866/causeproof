"""Third benchmark: does a useless change get the credit when the real cause was a one-off glitch?

    uv run python -m benchmarks.glitch

Takes the saved cases from benchmarks.faults where a tool returned bad data once, and "corrects" step 0
with a placebo: same tool calls, reworded text. The glitch is gone on replay, so a retry tends to pass.
Confirming the placebo is always an error. This is the situation control groups are made for, so expect
it to favour them; it measures how large the problem is.
"""

import json
from concurrent.futures import ThreadPoolExecutor

from benchmarks.faults import OUT as FAULTS
from benchmarks.natural import AGENT, placebo
from causeproof.llm import DeepSeek
from causeproof.record import run_from_dict
from causeproof.replay import replay
from causeproof.verify import verify
from examples.support_agent.agent import check, sandbox

OUT = FAULTS.with_name("glitch.jsonl")


def one(case: dict) -> dict:
    llm, run = DeepSeek("glitch"), run_from_dict(case["failed_run"])
    s = placebo(run)
    retry = replay(AGENT, run, 0, llm, sandbox, check, s.correction(run))
    v = verify(AGENT, run, s, llm, sandbox, check)
    return {"kind": case["kind"], "task": case["task"], "retry_ok": bool(retry.ok), "status": v.status,
            "treated": v.treated, "control": v.control, "trials": v.trials}


def main():
    cases = [c for c in map(json.loads, FAULTS.read_text().splitlines())
             if c["kept"] and c["kind"] in ("corrupted_result", "wrong_retrieval")]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, cases))
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        print(r)
    print(f"total spent ${DeepSeek('glitch').ledger.total():.4f}")


if __name__ == "__main__":
    main()
