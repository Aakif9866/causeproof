"""Every benchmark number in the README, computed from the raw results: uv run python -m benchmarks.report"""

import json
from collections import Counter
from math import sqrt
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (RESULTS / f"{name}.jsonl").read_text().splitlines()]


def rate(k: int, n: int) -> str:
    """k of n with a 95% Wilson interval."""
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo, hi = (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)
    return f"{k}/{n} ({k / n:.0%}, 95% CI {lo:.0%} to {hi:.0%})"


def faults():
    rows = load("faults")
    kept = [c for c in rows if c["kept"] and c["task"] != "refund_in_window"]  # that task was used in development
    print(f"INJECTED FAULTS: {len(rows)} candidates, {len(kept)} scored")
    print("  not kept:", dict(Counter(c["skip"] for c in rows if not c["kept"])))

    def earliest(c, ok, recheck):
        return min((s["step"] for s in c["suspects"] if (recheck or s["by_llm"]) and ok(s)), default=None)

    def confirmed(s):
        return s["status"] == "confirmed"

    methods = {
        "LLM's first suspect": lambda c: next((s["step"] for s in c["suspects"] if s["by_llm"]), None),
        "LLM + one retry": lambda c: earliest(c, lambda s: s["retry_ok"], False),
        "LLM + controlled trials": lambda c: earliest(c, confirmed, False),
        "LLM + recheck + one retry": lambda c: earliest(c, lambda s: s["retry_ok"], True),
        "LLM + recheck + controlled trials": lambda c: earliest(c, confirmed, True),
    }
    for label, group in (("all", kept), ("tool faults", [c for c in kept if c["kind"] in ("wrong_retrieval", "corrupted_result")]),
                         ("model faults", [c for c in kept if c["kind"] in ("wrong_arguments", "ignored_policy")])):
        print(f"  {label}:")
        for name, find in methods.items():
            print(f"    {name:34} right step {rate(sum(find(c) == c['step'] for c in group), len(group))},"
                  f" no answer {sum(find(c) is None for c in group)}")


def natural():
    head, *cases = load("natural")
    runs = head["runs_per_task"]
    print(f"NATURAL FAILURES: {len(cases)} from {len({c['task'] for c in cases})} tasks;",
          f"agent passed {sum(head['passes'].values())}/{runs * len(head['passes'])} runs")
    tested = [s for c in cases for s in c["suspects"] if not s["placebo"] and s["status"] != "invalid"]
    print("  cause confirmed in", rate(sum(any(s["status"] == "confirmed" and not s["placebo"] for s in c["suspects"]) for c in cases), len(cases)))
    print("  verdict agrees with fresh replays: trials", rate(sum((s["status"] == "confirmed") == s["real"] for s in tested), len(tested)),
          "| retry", rate(sum(s["retry_ok"] == s["real"] for s in tested), len(tested)))
    fake = [s for c in cases for s in c["suspects"] if s["placebo"]]
    print("  placebo credited: trials", rate(sum(s["status"] == "confirmed" for s in fake), len(fake)),
          "| retry", rate(sum(s["retry_ok"] for s in fake), len(fake)))


def glitch():
    rows = load("glitch")
    print("ONE-OFF GLITCHES, useless change credited: retry", rate(sum(r["retry_ok"] for r in rows), len(rows)),
          "| trials", rate(sum(r["status"] == "confirmed" for r in rows), len(rows)))


def whowhen():
    rows, n = load("whowhen"), len(load("whowhen"))
    print("WHO&WHEN: exact step", rate(sum(r["guess"][:1] == [r["truth"]] for r in rows), n),
          "| in top 3", rate(sum(r["truth"] in r["guess"] for r in rows), n),
          "| agent", rate(sum(r["agent_ok"] for r in rows), n),
          f"| random step {sum(1 / r['steps'] for r in rows) / n:.0%}")


def heldout():
    before, after = load("natural")[0], json.loads((RESULTS / "heldout.json").read_text())
    print("ACCEPTED RULE ON HELD-OUT TASKS")
    over = [t for t in after["passes"] if t in ("h_sofa", "h_laptop", "h_gold_watch", "h_fridge_dented", "h_mirror_old", "h_just_over")]
    for label, names in (("refunds over $500", over), ("other tasks", [t for t in after["passes"] if t not in over])):
        print(f"  {label}: before", rate(sum(before["passes"][t] for t in names), before["runs_per_task"] * len(names)),
              "| after", rate(sum(after["passes"][t] for t in names), after["trials"] * len(names)))


if __name__ == "__main__":
    for section in (faults, natural, glitch, whowhen, heldout):
        section()
