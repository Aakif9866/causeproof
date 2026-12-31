"""A customer-support agent. It reads orders and policies, then acts on a SQLite store."""

import json
import sqlite3
from pathlib import Path

from causeproof.record import client, tool

from .search import search

PROMPT_FILE = Path(__file__).parent / "prompt.txt"  # `causeproof fix --apply` edits this file
PROMPT = PROMPT_FILE.read_text().strip()


def sandbox(task: dict) -> sqlite3.Connection:
    """A fresh in-memory store holding only this task's order."""
    db = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
    db.executescript(
        "CREATE TABLE orders(id TEXT PRIMARY KEY, email TEXT, tier TEXT, item TEXT, total REAL, status TEXT,"
        " delivered_on TEXT, final_sale INT, address TEXT);"
        "CREATE TABLE actions(kind TEXT, order_id TEXT, detail TEXT);"
    )
    o = {"email": "sam@example.com", "tier": "standard", "status": "delivered", "delivered_on": None,
         "final_sale": 0, "address": "1 Old Road", **task["order"]}
    db.execute("INSERT INTO orders VALUES(:id,:email,:tier,:item,:total,:status,:delivered_on,:final_sale,:address)", o)
    return db


def check(task: dict, env: sqlite3.Connection, output: str | None) -> bool:
    """Success means exactly the expected actions happened, in any order. No LLM involved."""
    done = sorted(env.execute("SELECT kind, detail FROM actions").fetchall())
    return done == sorted(tuple(a) for a in task["expect"])


def _act(env, kind: str, order_id: str, detail: str) -> dict:
    if not env.execute("SELECT 1 FROM orders WHERE id=?", (order_id,)).fetchone():
        return {"error": f"no order {order_id}"}
    env.execute("INSERT INTO actions VALUES(?,?,?)", (kind, order_id, detail))
    return {"ok": True}


@tool(writes=False)
def get_order(order_id: str, env) -> dict:
    """Look up an order: customer tier, item, total, status, delivery date and final sale flag."""
    cur = env.execute("SELECT * FROM orders WHERE id=?", (order_id,))
    row = cur.fetchone()
    return dict(zip([c[0] for c in cur.description], row)) if row else {"error": f"no order {order_id}"}


@tool(writes=False)
def search_policy(query: str) -> list[str]:
    """Search the shop's policy documents. Returns the two closest."""
    return search(query)


@tool(writes=True)
def refund(order_id: str, amount: float, env) -> dict:
    """Refund an amount in dollars to the customer's card."""
    return _act(env, "refund", order_id, f"{float(amount):.2f}")


@tool(writes=True)
def store_credit(order_id: str, amount: float, env) -> dict:
    """Give the customer store credit in dollars."""
    return _act(env, "store_credit", order_id, f"{float(amount):.2f}")


@tool(writes=True)
def cancel_order(order_id: str, env) -> dict:
    """Cancel an order."""
    return _act(env, "cancel", order_id, "")


@tool(writes=True)
def update_address(order_id: str, address: str, env) -> dict:
    """Change an order's delivery address."""
    return _act(env, "address", order_id, address)


@tool(writes=True)
def escalate(order_id: str, team: str, reason: str, env) -> dict:
    """Hand the request to a human team: logistics, retention, approvals or repairs."""
    return _act(env, "escalate", order_id, team.lower())


TOOLS = {f.__name__: f for f in (get_order, search_policy, refund, store_credit, cancel_order, update_address, escalate)}
_TYPES = {"amount": "number"}
SCHEMAS = [
    {"type": "function", "function": {"name": n, "description": f.__doc__, "parameters": {
        "type": "object",
        "properties": {p: {"type": _TYPES.get(p, "string")} for p in f.__annotations__ if p != "return"},
        "required": [p for p in f.__annotations__ if p != "return"]}}}
    for n, f in TOOLS.items()
]


def make_agent(prompt: str = PROMPT, max_turns: int = 10):
    def agent(task: dict) -> str:
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": task["message"]}]
        for _ in range(max_turns):
            msg = client.chat.completions.create(messages=messages, tools=SCHEMAS).choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                return msg.content or ""
            for call in msg.tool_calls:
                try:
                    result = TOOLS[call.function.name](**json.loads(call.function.arguments))
                except (KeyError, TypeError, ValueError) as e:  # bad call: tell the model, let it recover
                    result = {"error": f"invalid tool call: {e!r}"}
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        raise RuntimeError("agent ran out of turns")

    return agent


def explain(run) -> str:
    """What a customer complaint or an ops review would tell the engineer: the outcome, not the step."""
    done = [f"{s.name}({json.dumps(s.request)})" for s in run.steps if s.writes and "error" not in s.response]
    want = [f"{kind} {detail}".strip() for kind, detail in run.task["expect"]]
    return f"Expected exactly these actions: {want}. The agent did: {done or 'nothing'}." + (
        f" It crashed: {run.error}" if run.error else "")
