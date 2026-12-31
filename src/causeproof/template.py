"""A small working agent for causeproof. Replace each part with your own.

causeproof needs six names from this file: PROMPT_FILE, TASKS, make_agent, sandbox, check and explain.
"""

import json
from pathlib import Path

from causeproof.record import (  # `client` replaces OpenAI(); use `async_client` for AsyncOpenAI()
    client,
    tool,
)

# The system prompt lives in a file, because `causeproof fix --apply` edits it.
PROMPT_FILE = Path(__file__).parent / "agent_prompt.txt"

# Each task needs a "name". The rest is up to you: it is passed to your functions below.
TASKS = [
    {"name": "late_parcel", "message": "Parcel P1 is late!", "parcel": {"status": "late"}, "expect": [["voucher", 5]]},
    {"name": "lost_parcel", "message": "Where is parcel P1?", "parcel": {"status": "lost"}, "expect": [["report_lost", "P1"]]},
]


def sandbox(task: dict) -> dict:
    """A fresh, safe copy of whatever your tools change. Every replay gets its own. Tools receive it as `env`."""
    return {"parcels": {"P1": task["parcel"]}, "actions": []}


def check(task: dict, env: dict, output: str | None) -> bool:
    """Did the run succeed? Look at what changed, not at what the agent says."""
    return env["actions"] == task["expect"]


def explain(run) -> str:
    """Say how the outcome was wrong. Do not say which step you suspect."""
    done = [[s.name, s.request] for s in run.steps if s.writes]
    return f"Expected actions {run.task['expect']}, but the agent did {done or 'nothing'}. {run.error or ''}"


@tool(writes=False)
def get_parcel(parcel_id: str, env) -> dict:
    """Look up a parcel's status."""
    return env["parcels"].get(parcel_id, {"error": "no such parcel"})


@tool(writes=True)  # writes=True for anything that changes data, sends a message or spends money
def voucher(amount: float, env) -> dict:
    """Give the customer a voucher in dollars."""
    env["actions"].append(["voucher", amount])
    return {"ok": True}


@tool(writes=True)
def report_lost(parcel_id: str, env) -> dict:
    """Report a parcel as lost."""
    env["actions"].append(["report_lost", parcel_id])
    return {"ok": True}


FUNCTIONS = {"get_parcel": get_parcel, "voucher": voucher, "report_lost": report_lost}


def _schema(name: str, **params: str) -> dict:
    return {"type": "function", "function": {"name": name, "description": FUNCTIONS[name].__doc__, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in params.items()}, "required": list(params)}}}


SCHEMAS = [_schema("get_parcel", parcel_id="string"), _schema("voucher", amount="number"),
           _schema("report_lost", parcel_id="string")]


def make_agent(prompt: str):
    """Return a function that runs your agent on one task with this system prompt."""

    def agent(task: dict) -> str:
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": task["message"]}]
        for _ in range(8):
            msg = client.chat.completions.create(messages=messages, tools=SCHEMAS).choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                return msg.content or ""
            for call in msg.tool_calls:
                try:
                    result = FUNCTIONS[call.function.name](**json.loads(call.function.arguments))
                except (KeyError, TypeError, ValueError) as e:
                    result = {"error": repr(e)}
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        raise RuntimeError("agent ran out of turns")

    return agent
