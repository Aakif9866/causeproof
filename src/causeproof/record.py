"""Record every model and tool call an agent makes, and serve them back during a replay.

An agent needs two changes: use `client` in place of its OpenAI client, and put `@tool` on its
tools. Everything else about the agent stays as it is.
"""

import contextvars
import functools
import inspect
import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import openai
from openai.types.chat import ChatCompletion

from .budget import BudgetExceeded


class ReplayError(RuntimeError):
    """The replay cannot be trusted, so it must not count as a pass or a fail."""


@dataclass
class Step:
    kind: str  # "model" or "tool"
    name: str
    request: Any
    response: Any
    writes: bool = False


@dataclass
class Run:
    task: dict
    steps: list[Step] = field(default_factory=list)
    output: str | None = None
    error: str | None = None
    ok: bool | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    meta: dict = field(default_factory=dict)


def _json(value: Any) -> Any:
    """What a value looks like after storage, so live and recorded values compare equal."""
    return json.loads(json.dumps(value, default=str))


@dataclass
class Session:
    run: Run
    complete: Callable[..., dict]
    env: Any = None
    served: list[Step] = field(default_factory=list)  # recorded steps to serve before going live
    # Applied at the last served step: {"response": x} replaces what it returned,
    # {"args": {...}} runs a read tool again for real with these arguments.
    correction: dict | None = None
    replaying: bool = False
    changed: list[int] | None = None  # if set, re-run served reads and note those that now differ
    stopped: Exception | None = None  # kept here because agents often swallow exceptions

    def step(self, *args, **kw) -> Any:
        if self.stopped:
            raise self.stopped
        try:
            return self._step(*args, **kw)
        except (ReplayError, BudgetExceeded) as e:
            self.stopped = e
            raise
        except openai.APIError as e:
            if not self.replaying:
                raise
            # An API outage says nothing about the agent, so it must not count as a failed trial.
            self.stopped = ReplayError(f"model API failed: {type(e).__name__}")
            raise self.stopped from e

    def _step(self, kind: str, name: str, request: Any, live: Callable[[Any], Any], writes=False, has_env=True) -> Any:
        i, request = len(self.run.steps), _json(request)
        response = None
        if i < len(self.served):
            old = self.served[i]
            if (old.kind, old.name, old.request) != (kind, name, request):
                raise ReplayError(f"step {i}: the agent asked for something different from the recording")
            response = old.response
            if self.correction is not None and i == len(self.served) - 1:
                if writes:
                    raise ReplayError(f"step {i}: cannot correct the result of a write; correct the model step before it")
                new = self.correction
                response = _json(live(new["args"]) if "args" in new else new["response"])
                if response == old.response:
                    raise ReplayError(f"step {i}: the correction changes nothing")
        if writes and self.replaying and (self.env is None or not has_env):
            raise ReplayError(f"step {i}: {name} changes state and has no sandbox")
        if response is None:
            response = _json(live(request))
        elif writes and _json(live(request)) != response:  # redo recorded writes so the sandbox state is right
            raise ReplayError(f"step {i}: {name} gave a different result in the sandbox")
        elif kind == "tool" and not writes and self.changed is not None and _json(live(request)) != response:
            self.changed.append(i)
        self.run.steps.append(Step(kind, name, request, response, writes))
        return response


TOOLS: dict[str, bool] = {}  # every @tool by name, and whether it writes
PARAMS: dict[str, set[str]] = {}  # the arguments each one takes

_current: contextvars.ContextVar[Session | None] = contextvars.ContextVar("causeproof", default=None)


def _session() -> Session:
    if (s := _current.get()) is None:
        raise RuntimeError("call the agent through causeproof.record.execute()")
    return s


class _Completions:
    def create(self, **kw) -> ChatCompletion:
        if kw.get("stream"):
            raise NotImplementedError("streaming is not recorded")
        s = _session()
        return ChatCompletion.model_validate(s.step("model", "chat", kw, lambda _: s.complete(**kw)))


class _Client:
    """Stands in for `openai.OpenAI()`; only chat.completions.create is supported."""

    class chat:
        completions = _Completions()


client = _Client()


class _AsyncCompletions:
    async def create(self, **kw) -> ChatCompletion:
        # Deliberately blocks: calls made with gather() then keep one order, which replay depends on.
        return client.chat.completions.create(**kw)


class _AsyncClient:
    """Stands in for `openai.AsyncOpenAI()`. Call the async agent with asyncio.run() inside `agent(task)`."""

    class chat:
        completions = _AsyncCompletions()


async_client = _AsyncClient()


def tool(*, writes: bool):
    """`writes` has no default: a tool wrongly treated as read-only could change real data in a replay."""

    def wrap(fn):
        TOOLS[fn.__name__] = writes
        if inspect.iscoroutinefunction(fn):
            raise TypeError(f"{fn.__name__}: @tool needs a normal function; wrap the async one with asyncio.run()")
        sig = inspect.signature(fn)
        has_env = "env" in sig.parameters
        sig = sig.replace(parameters=[p for n, p in sig.parameters.items() if n != "env"])
        PARAMS[fn.__name__] = set(sig.parameters)

        @functools.wraps(fn)
        def call(*pos, **kw):
            s = _session()
            args = dict(sig.bind(*pos, **kw).arguments)
            extra = {"env": s.env} if has_env else {}
            return s.step("tool", fn.__name__, args, lambda a: fn(**a, **extra), writes, has_env)

        return call

    return wrap


def execute(agent: Callable[[dict], str], task: dict, complete, env=None, check=None, **replay) -> Run:
    """Run the agent once. `check(task, env, output) -> bool` decides success in code."""
    run = Run(task=task)
    session = Session(run, complete, env, **replay)
    token = _current.set(session)
    try:
        run.output = agent(task)
    except Exception as e:  # noqa: BLE001 - any crash of the agent is a recorded failure
        run.error = f"{type(e).__name__}: {e}"
    finally:
        _current.reset(token)
    if session.stopped:
        raise session.stopped
    if check:
        run.ok = run.error is None and check(task, env, run.output)
    return run


class Store:
    def __init__(self, path: str | Path = ".causeproof/runs.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30, isolation_level=None)
        self._db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, ts REAL, ok INT, body TEXT)")

    def save(self, run: Run) -> Run:
        self._db.execute(
            "INSERT OR REPLACE INTO runs VALUES(?,?,?,?)", (run.id, time.time(), run.ok, json.dumps(asdict(run)))
        )
        return run

    def load(self, run_id: str) -> Run:
        row = self._db.execute("SELECT body FROM runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            raise KeyError(f"no run {run_id}")
        return run_from_dict(json.loads(row[0]))

    def list(self) -> list[Run]:
        return [run_from_dict(json.loads(b)) for (b,) in self._db.execute("SELECT body FROM runs ORDER BY ts DESC")]


def run_from_dict(d: dict) -> Run:
    return Run(**{**d, "steps": [Step(**s) for s in d["steps"]]})
