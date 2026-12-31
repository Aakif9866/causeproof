"""causeproof run | runs | diagnose | fix | test | serve"""

import argparse
import importlib.util
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import openai

from . import web
from .budget import BudgetExceeded
from .diagnose import diagnose
from .fix import ATTEMPTS, gate, propose, run_cases, save_case
from .llm import ConfigError, Model
from .record import ReplayError, Store, execute
from .replay import recheck
from .verify import TRIALS, Verdict, add_rechecked, root_cause, verify


def cmd_run(a, t):
    task = next((x for x in t.TASKS if x["name"] == a.task), None)
    if not task:
        sys.exit(f"no task {a.task}; choose from: {', '.join(x['name'] for x in t.TASKS)}")
    prompt, llm, store = t.PROMPT_FILE.read_text().strip(), Model("run"), Store()
    for _ in range(a.times):
        r = execute(t.make_agent(prompt), task, llm, t.sandbox(task), t.check)
        r.meta["prompt"] = prompt
        store.save(r)
        print(f"{r.id}  {'pass' if r.ok else 'FAIL'}  {task['name']}  {r.error or r.output}")


def cmd_runs(a, t):
    for r in Store().list():
        print(f"{r.id}  {'pass' if r.ok else 'FAIL'}  {r.task['name']}{'  diagnosed' if 'report' in r.meta else ''}")


def cmd_diagnose(a, t):
    store, llm = Store(), Model("diagnose")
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
    store, llm = Store(), Model("fix")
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
    rejected = (report.get("fix") or {}).get("rejected", [])  # rules from earlier `fix` runs count too
    for _ in range(1 if a.rule else ATTEMPTS):
        rule = a.rule or propose(run, cause, report["problem"], llm, rejected)
        new = f"{old}\n{rule}"
        print(f"Proposed rule: {rule}")
        g = gate(t.make_agent, old, new, run.task, others, llm, t.sandbox, t.check)
        if not g.accepted:
            rejected.append([rule, g.reason])
        report["fix"] = {"rule": rule, "rejected": rejected, **asdict(g)}
        store.save(run)
        if g.accepted:
            break
        print(f"  Rejected: {g.reason}")
    else:
        sys.exit("No rule was accepted; the prompt is unchanged")
    print(f"  Accepted: {g.reason} ({g.before}/{TRIALS} before, {g.after}/{TRIALS} after)")
    if a.apply:
        t.PROMPT_FILE.write_text(new + "\n")
        print(f"Updated {t.PROMPT_FILE.name}; saved {save_case(a.cases, run, report['problem'], cause, rule)}")


def cmd_test(a, t):
    results = run_cases(a.cases, t.make_agent, t.PROMPT_FILE.read_text().strip(), Model("test"), t.sandbox, t.check)
    for name, n, trials, ok in results:
        print(f"{'pass' if ok else 'FAIL'}  {name}  {n}/{trials}")
    if not results:
        sys.exit(f"no cases in {a.cases}")  # an empty suite must not look like a pass
    sys.exit(0 if all(r[3] for r in results) else 1)


def cmd_serve(a, t):
    import uvicorn

    if a.demo:
        web.load_samples(Store())
    print(f"Open http://127.0.0.1:{a.port}")
    uvicorn.run("causeproof.web:app", host=a.host, port=a.port)


def cmd_export(a, t):
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "runs.db") if a.demo else Store()
        if a.demo:
            web.load_samples(store)
        print(f"Wrote {web.export(store, a.folder)} runs to {a.folder}")


def cmd_init(a, t):
    files = {"causeproof_target.py": "template.py", "agent_prompt.txt": "template_prompt.txt"}
    if there := [f for f in files if Path(f).exists()]:
        sys.exit(f"{', '.join(there)} already exists; nothing was changed")
    for new, source in files.items():
        Path(new).write_text((web.HERE / source).read_text())
    print("Wrote causeproof_target.py, a small working agent to replace with yours, and agent_prompt.txt.")
    print("Put CAUSEPROOF_API_KEY=... in .env, then try: causeproof run late_parcel")


def load_target(name: str | None):
    sys.path.insert(0, "")  # so a module in the current folder can be found
    if not name:
        name = next((m for m in ("causeproof_target", "examples.support_agent.target") if importlib.util.find_spec(m.split(".")[0])), None)
    if not name:
        sys.exit("no agent found here: run `causeproof init`, or name a module with --target")
    t = importlib.import_module(name)
    if missing := [x for x in ("PROMPT_FILE", "TASKS", "check", "explain", "make_agent", "sandbox") if not hasattr(t, x)]:
        sys.exit(f"{name} is missing {', '.join(missing)}")
    return t


def main():
    p = argparse.ArgumentParser(prog="causeproof", description="Find out why an AI agent failed, and prove it.")
    p.add_argument("--target", help="module describing your agent (default: causeproof_target)")
    p.add_argument("--cases", type=Path, default=Path("cases"), help="folder of regression cases")
    sub = p.add_subparsers(required=True)

    def add(name, fn, text, agent=True):
        s = sub.add_parser(name, help=text)
        s.set_defaults(fn=fn, agent=agent)
        return s

    s = add("run", cmd_run, "run the agent on a task and record it")
    s.add_argument("task")
    s.add_argument("-n", "--times", type=int, default=1)
    add("runs", cmd_runs, "list recorded runs", agent=False)
    add("diagnose", cmd_diagnose, "find and prove the cause of a failed run").add_argument("run")
    s = add("fix", cmd_fix, "propose a prompt rule and gate it")
    s.add_argument("run")
    s.add_argument("--rule", help="test your own rule instead of asking the LLM for one")
    s.add_argument("--apply", action="store_true", help="if accepted, edit the prompt and save a regression case")
    add("test", cmd_test, "run saved cases; exits 1 if any fails")
    s = add("serve", cmd_serve, "open the run viewer", agent=False)
    s.add_argument("--demo", action="store_true", help="load sample diagnosed runs first; needs no API key")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s = add("export", cmd_export, "write the viewer as static files", agent=False)
    s.add_argument("folder", type=Path)
    s.add_argument("--demo", action="store_true", help="export the sample runs, not your own")
    add("init", cmd_init, "create a starter agent in this folder", agent=False)
    a = p.parse_args()
    try:
        a.fn(a, load_target(a.target) if a.agent else None)
    except (BudgetExceeded, ConfigError, ReplayError, KeyError, openai.APIError) as e:
        sys.exit(f"stopped: {e}")
