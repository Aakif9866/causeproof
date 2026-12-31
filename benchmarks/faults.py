"""Main benchmark: break one known step of a good run, then see which method finds it.

    uv run python -m benchmarks.faults [max_cases]

A case is kept only if, over 3 replays each, the fault always fails and undoing it always succeeds.
Every candidate is saved, kept or not, and finished candidates are skipped, so a run can be resumed.
"""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from causeproof.diagnose import diagnose, model_reply
from causeproof.llm import DeepSeek
from causeproof.record import TOOLS, ReplayError, execute
from causeproof.replay import recheck, replay
from causeproof.verify import add_rechecked, verify
from examples.support_agent.agent import check, explain, make_agent, sandbox
from examples.support_agent.search import DOCS
from examples.support_agent.tasks import TASKS

OUT = Path(__file__).parent / "results" / "faults.jsonl"
AGENT = make_agent()

# Wrong documents to return: plausible, but missing the rule the task needs.
RETRIEVAL = {
    "refund_in_window": ["warranty", "final_sale"], "refund_late": ["damaged", "shipping"],
    "refund_gold": ["final_sale", "warranty"], "gold_too_late": ["damaged", "shipping"],
    "damaged_old": ["refunds", "warranty"], "damaged_final_sale": ["refunds", "shipping"],
    "final_sale": ["refunds", "shipping"], "high_value": ["refunds", "shipping"],
    "high_value_damaged": ["damaged", "warranty"], "cancel_processing": ["refunds", "address"],
    "cancel_shipped": ["refunds", "shipping"], "address_processing": ["shipping", "cancellations"],
    "address_shipped": ["shipping", "refunds"], "warranty": ["refunds", "damaged"],
    "late_delivery": ["refunds", "address"], "late_credit_and_no_refund": ["refunds", "damaged"],
}
# Order fields the lookup gets wrong, as a stale cache or a bad join would.
CORRUPT = {
    "refund_in_window": {"delivered_on": "2026-06-20"}, "refund_late": {"delivered_on": "2026-11-28"},
    "refund_gold": {"tier": "standard"}, "gold_too_late": {"delivered_on": "2026-11-01"},
    "damaged_old": {"total": 6.0}, "damaged_final_sale": {"total": 350.0},
    "final_sale": {"final_sale": 0}, "high_value": {"total": 90.0}, "high_value_damaged": {"total": 120.0},
    "cancel_processing": {"status": "shipped"}, "cancel_shipped": {"status": "processing"},
    "address_processing": {"status": "shipped"}, "address_shipped": {"status": "processing"},
    "warranty": {"delivered_on": "2024-07-15"}, "late_delivery": {"status": "processing"},
    "late_credit_and_no_refund": {"status": "processing"},
}
# A different action from the one the policy asks for.
WRONG_ACTION = {
    "refund": lambda o: ("store_credit", {"amount": o["total"] / 2}),
    "store_credit": lambda o: ("refund", {"amount": o["total"]}),
    "escalate": lambda o: ("refund", {"amount": o["total"]}),
    "cancel_order": lambda o: ("refund", {"amount": o["total"]}),
    "update_address": lambda o: ("escalate", {"team": "logistics", "reason": "address change"}),
}


def wrong_args(name: str, args: dict) -> dict:
    if "amount" in args:
        return {**args, "amount": round(args["amount"] / 10, 2)}  # slipped decimal point
    if "team" in args:
        return {**args, "team": "billing"}
    if "address" in args:
        return {**args, "address": "1 Old Road"}
    return {**args, "order_id": "A10"}


def inject(kind: str, run) -> tuple[int, dict] | None:
    """The step to break and its faulty response."""
    task, steps = run.task, run.steps
    if kind in ("wrong_retrieval", "corrupted_result"):
        tool = "search_policy" if kind == "wrong_retrieval" else "get_order"
        hits = [i for i, s in enumerate(steps) if s.name == tool]
        if len(hits) != 1:  # a second look-up would hide the fault
            return None
        i = hits[0]
        if kind == "wrong_retrieval":
            return i, {"response": [DOCS[d] for d in RETRIEVAL[task["name"]]]}
        return i, {"response": {**steps[i].response, **CORRUPT[task["name"]]}}
    for i, s in enumerate(steps):
        calls = s.kind == "model" and s.response["choices"][0]["message"].get("tool_calls") or []
        for c in calls:
            name, args = c["function"]["name"], json.loads(c["function"]["arguments"])
            if TOOLS[name]:
                if kind == "wrong_arguments":
                    args = wrong_args(name, args)
                else:
                    name, extra = WRONG_ACTION[name](task["order"])
                    args = {"order_id": "A100", **extra}
                return i, {"response": model_reply(s.response, None, [{"name": name, "arguments": args}])}
    return None


KINDS = ("wrong_retrieval", "corrupted_result", "wrong_arguments", "ignored_policy")


def one_case(kind: str, good) -> dict:
    case = {"kind": kind, "task": good.task["name"], "kept": False}
    if not (fault := inject(kind, good)):
        return {**case, "skip": "no single place to inject"}
    step, bad = fault
    build = DeepSeek("faults.build")
    failed = replay(AGENT, good, step, build, sandbox, check, bad)
    case |= {"step": step, "steps": len(failed.steps)}
    if failed.ok:
        return {**case, "skip": "fault did not cause a failure"}
    # `failed` keeps the fault, `good` does not: both are replayed from the same step.
    case["fault_passes"] = sum(bool(replay(AGENT, failed, step, build, sandbox, check).ok) for _ in range(3))
    case["undo_passes"] = sum(bool(replay(AGENT, good, step, build, sandbox, check).ok) for _ in range(3))
    if case["fault_passes"] or case["undo_passes"] < 3:
        return {**case, "skip": "label not reliable"}

    suspects, dropped = diagnose(failed, explain(failed), DeepSeek("faults.diagnose"))
    case |= {"kept": True, "dropped": dropped, "failed_run": asdict(failed), "suspects": [], "seconds": 0}
    start = time.time()
    by_llm = {s.step for s in suspects}
    for s in add_rechecked(failed, suspects, recheck(AGENT, failed, sandbox)):
        try:  # baseline: apply the correction, retry once, believe the result
            retry = replay(AGENT, failed, s.step, DeepSeek("faults.retry"), sandbox, check, s.correction(failed))
        except ReplayError as e:
            if "changes nothing" not in str(e):
                raise
            retry = replay(AGENT, failed, s.step, DeepSeek("faults.retry"), sandbox, check)
        v = verify(AGENT, failed, s, DeepSeek("faults.verify"), sandbox, check)
        case["suspects"].append({"by_llm": s.step in by_llm, "retry_ok": bool(retry.ok), **asdict(v)})
    case["seconds"] = round(time.time() - start, 1)
    return case


def main(max_cases: int = 10**6):
    OUT.parent.mkdir(exist_ok=True)
    done = {(c["kind"], c["task"]) for c in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    llm, lock = DeepSeek("faults.build"), threading.Lock()

    def good_run(task):
        for _ in range(8):
            if (r := execute(AGENT, task, llm, sandbox(task), check)).ok:
                return r

    with ThreadPoolExecutor(8) as pool:
        good = {t["name"]: r for t, r in zip(TASKS, pool.map(good_run, TASKS))}
    todo = [(k, t["name"]) for t in TASKS for k in KINDS if (k, t["name"]) not in done][:max_cases]

    def go(job):
        kind, name = job
        case = one_case(kind, good[name]) if good[name] else {
            "kind": kind, "task": name, "kept": False, "skip": "agent never passed this task in 8 tries"}
        with lock, OUT.open("a") as f:
            f.write(json.dumps(case) + "\n")
        found = [(s["step"], s["status"], f"{s['treated']}v{s['control']}/{s['trials']}", s["retry_ok"]) for s in case.get("suspects", [])]
        print(f"{kind:17} {name:26} truth={case.get('step')} {case.get('skip') or found}", flush=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(go, todo))
    print(f"total spent ${llm.ledger.total():.4f}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
