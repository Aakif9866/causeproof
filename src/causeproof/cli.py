"""causeproof run | runs | diagnose | fix | test | serve"""

import argparse
import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .budget import BudgetExceeded
from .diagnose import diagnose
from .fix import ATTEMPTS, gate, propose, run_cases, save_case
from .llm import DeepSeek
from .record import ReplayError, Store, execute, run_from_dict
from .replay import recheck
from .verify import TRIALS, Verdict, add_rechecked, root_cause, verify


def cmd_run(a, t):
    task = next((x for x in t.TASKS if x["name"] == a.task), None)
    if not task:
        sys.exit(f"no task {a.task}; choose from: {', '.join(x['name'] for x in t.TASKS)}")
    prompt, llm, store = t.PROMPT_FILE.read_text().strip(), DeepSeek("run"), Store()
    for _ in range(a.times):
        r = execute(t.make_agent(prompt), task, llm, t.sandbox(task), t.check)
        r.meta["prompt"] = prompt
        store.save(r)
        print(f"{r.id}  {'pass' if r.ok else 'FAIL'}  {task['name']}  {r.error or r.output}")


def cmd_runs(a, t):
    for r in Store().list():
        print(f"{r.id}  {'pass' if r.ok else 'FAIL'}  {r.task['name']}{'  diagnosed' if 'report' in r.meta else ''}")


def cmd_diagnose(a, t):
    store, llm = Store(), DeepSeek("diagnose")
    run = store.load(a.run)
    if run.ok:
        sys.exit("this run passed; there is nothing to diagnose")
    agent, problem = t.make_agent(run.meta["prompt"]), t.explain(run)
    print(problem)
    suspects, dropped = diagnose(run, problem, llm)
    suspects = add_rechecked(run, suspects, recheck(agent, run, t.sandbox))
    verdicts = []
    for s in suspects:
        v = verify(agent, run, s, llm, t.sandbox, t.check)
        verdicts.append(v)
        result = v.note or f"corrected {v.treated}/{v.trials} pass, unchanged {v.control}/{v.trials} pass"
        print(f"  step {v.step}: {v.status} ({result}). {v.why}")
    cause = root_cause(verdicts)
    run.meta["report"] = {"problem": problem, "verdicts": [asdict(v) for v in verdicts], "dropped": dropped,
                          "cause": cause.step if cause else None}
    store.save(run)
    print(f"Root cause: step {cause.step}" if cause else "Inconclusive: no suspect was confirmed")


def cmd_fix(a, t):
    store, llm = Store(), DeepSeek("fix")
    run = store.load(a.run)
    report = run.meta.get("report")
    if not report or report["cause"] is None:
        sys.exit("run `causeproof diagnose` first; a fix needs a confirmed cause")
    cause = next(Verdict(**v) for v in report["verdicts"] if v["step"] == report["cause"])
    if cause.correction.get("args") == run.steps[cause.step].request:
        sys.exit(f"step {cause.step}: the tool returned a wrong result. Fix {run.steps[cause.step].name}, not the prompt.")
    old = run.meta["prompt"]
    if old != t.PROMPT_FILE.read_text().strip():
        sys.exit("the prompt has changed since this run; record and diagnose a new run")
    others = [x for x in t.TASKS if x["name"] != run.task["name"]]
    rejected = []
    for _ in range(1 if a.rule else ATTEMPTS):
        rule = a.rule or propose(run, cause, report["problem"], llm, rejected)
        new = f"{old}\n{rule}"
        print(f"Proposed rule: {rule}")
        g = gate(t.make_agent, old, new, run.task, others, llm, t.sandbox, t.check)
        report["fix"] = {"rule": rule, "rejected": rejected, **asdict(g)}
        store.save(run)
        if g.accepted:
            break
        print(f"  Rejected: {g.reason}")
        rejected.append((rule, g.reason))
    else:
        sys.exit("No rule was accepted; the prompt is unchanged")
    print(f"  Accepted: {g.reason} ({g.before}/{TRIALS} before, {g.after}/{TRIALS} after)")
    if a.apply:
        t.PROMPT_FILE.write_text(new + "\n")
        print(f"Updated {t.PROMPT_FILE.name}; saved {save_case(a.cases, run, report['problem'], cause, rule)}")


def cmd_test(a, t):
    results = run_cases(a.cases, t.make_agent, t.PROMPT_FILE.read_text().strip(), DeepSeek("test"), t.sandbox, t.check)
    for name, n, trials, ok in results:
        print(f"{'pass' if ok else 'FAIL'}  {name}  {n}/{trials}")
    if not results:
        sys.exit(f"no cases in {a.cases}")  # an empty suite must not look like a pass
    sys.exit(0 if all(r[3] for r in results) else 1)


def cmd_serve(a, t):
    import uvicorn

    if a.demo:
        store = Store()
        for d in json.loads(t.SAMPLE_RUNS.read_text()):
            store.save(run_from_dict(d))
    uvicorn.run("causeproof.web:app", host=a.host, port=a.port)


def main():
    p = argparse.ArgumentParser(prog="causeproof", description="Find out why an AI agent failed, and prove it.")
    p.add_argument("--target", default="examples.support_agent.target", help="module describing the agent")
    p.add_argument("--cases", type=Path, default=Path("cases"), help="folder of regression cases")
    sub = p.add_subparsers(required=True)

    def add(name, fn, text):
        s = sub.add_parser(name, help=text)
        s.set_defaults(fn=fn)
        return s

    s = add("run", cmd_run, "run the agent on a task and record it")
    s.add_argument("task")
    s.add_argument("-n", "--times", type=int, default=1)
    add("runs", cmd_runs, "list recorded runs")
    add("diagnose", cmd_diagnose, "find and prove the cause of a failed run").add_argument("run")
    s = add("fix", cmd_fix, "propose a prompt rule and gate it")
    s.add_argument("run")
    s.add_argument("--rule", help="test your own rule instead of asking the LLM for one")
    s.add_argument("--apply", action="store_true", help="if accepted, edit the prompt and save a regression case")
    add("test", cmd_test, "run saved cases; exits 1 if any fails")
    s = add("serve", cmd_serve, "open the run viewer")
    s.add_argument("--demo", action="store_true", help="load sample diagnosed runs first; needs no API key")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    sys.path.insert(0, "")  # so --target can name a module in the current folder
    try:
        a.fn(a, importlib.import_module(a.target))
    except (BudgetExceeded, ReplayError, KeyError) as e:
        sys.exit(f"stopped: {e}")
