"""Ask an LLM which steps may have caused a failure. Its answers are suspects, not verdicts."""

import json

from pydantic import BaseModel, Field, ValidationError, model_validator

from .record import PARAMS, TOOLS, Run

MAX_SUSPECTS = 3
PROMPT = f"""You debug AI agents. You get a failed run as numbered steps, and how the outcome was wrong.
Name up to {MAX_SUSPECTS} different steps that may be the root cause, most likely first.

Blame a step only if it was wrong given what was known at that point. If the agent acted sensibly on a
bad or missing tool result, blame the tool step, not the action after it. If nothing the agent saw could have
led it to the expected action, information was missing: suspect the search step, with arguments that would find it.

Give one correction for each suspect:
- kind "tool": "args" for running that tool again. Use the same arguments if its result looks corrupted,
  or better arguments if it returned the wrong information. You cannot write the result yourself.
- kind "model": never "args", but the "content" and "tool_calls" the model should have produced at that step. Do not add an action
  that changes data to a step that was still gathering information.
Tools that change data cannot be suspects; blame the model step that called them.

Reply with JSON only:
{{"suspects": [
 {{"step": 2, "why": "short reason", "args": {{"query": "..."}}}},
 {{"step": 3, "why": "short reason", "content": null, "tool_calls": [{{"name": "...", "arguments": {{}}}}]}}
]}}"""


class Call(BaseModel):
    name: str
    arguments: dict


class Suspect(BaseModel):
    step: int = Field(ge=0)
    why: str
    args: dict | None = None
    content: str | None = None
    tool_calls: list[Call] = []

    @model_validator(mode="after")
    def _one_correction(self):
        if self.args is None and not self.tool_calls and not self.content:
            raise ValueError(f"step {self.step} has no correction")
        return self

    def correction(self, run: Run) -> dict:
        """What replay() needs. Raises ValueError if the correction is not allowed."""
        if self.step >= len(run.steps):
            raise ValueError(f"no step {self.step}")
        old = run.steps[self.step]
        if old.kind == "tool":
            if old.writes:
                raise ValueError(f"step {self.step} is a write; blame the model step that called it")
            if self.args is None:
                raise ValueError(f"step {self.step} is a tool step and needs args")
            if wrong := self.args.keys() - PARAMS.get(old.name, self.args.keys()):
                raise ValueError(f"step {self.step} is {old.name}, which takes no {sorted(wrong)}; check the step number")
            return {"args": self.args}
        if self.args is not None:
            raise ValueError(f"step {self.step} is a model step and needs content or tool_calls")
        if unknown := {c.name for c in self.tool_calls} - TOOLS.keys():
            raise ValueError(f"unknown tools {sorted(unknown)}")
        old_calls = old.response["choices"][0]["message"].get("tool_calls") or []
        was_gathering = old_calls and not any(TOOLS.get(c["function"]["name"]) for c in old_calls)
        if was_gathering and any(TOOLS[c.name] for c in self.tool_calls):
            # Otherwise any early step could be "fixed" by jumping straight to the right answer.
            raise ValueError(f"step {self.step} was gathering information; its correction cannot change data")
        return {"response": model_reply(old.response, self.content, [c.model_dump() for c in self.tool_calls])}


class Diagnosis(BaseModel):
    suspects: list[Suspect] = Field(min_length=1)


def model_reply(old: dict, content: str | None, calls: list[dict]) -> dict:
    """The recorded reply with its message replaced."""
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": f"fix_{i}", "type": "function",
             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
            for i, c in enumerate(calls)
        ]
    choice = {"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": message}
    return {**old, "choices": [choice]}


def transcript(run: Run) -> str:
    first = run.steps[0].request
    lines = [f"{m['role'].upper()}: {m['content']}" for m in first["messages"]]
    tools = [t["function"] for t in first.get("tools") or []]
    lines.append("TOOLS: " + json.dumps([{"name": t["name"], "does": t.get("description")} for t in tools]))
    for i, s in enumerate(run.steps):
        if s.kind == "model":
            m = s.response["choices"][0]["message"]
            calls = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                     for c in m.get("tool_calls") or []]
            lines.append(f"[{i}] model: {json.dumps({'content': m.get('content'), 'tool_calls': calls})}")
        else:
            kind = "tool, changes data" if s.writes else "tool"
            lines.append(f"[{i}] {kind}: {s.name}({json.dumps(s.request)}) -> {json.dumps(s.response)}")
    return "\n".join(lines)


def diagnose(run: Run, problem: str, llm) -> tuple[list[Suspect], list[str]]:
    """Return usable suspects, most likely first, and the reasons others were dropped."""
    messages = [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": f"{transcript(run)}\n\nWHAT WENT WRONG: {problem}"},
    ]
    dropped: list[str] = []
    good: dict[int, Suspect] = {}
    for _ in range(2):  # one chance to correct unusable suspects
        text = llm(messages=messages, response_format={"type": "json_object"})["choices"][0]["message"]["content"] or ""
        errors = []
        try:
            for s in Diagnosis.model_validate_json(text).suspects[:MAX_SUSPECTS]:
                try:
                    s.correction(run)
                    good.setdefault(s.step, s)
                except ValueError as e:
                    errors.append(str(e))
        except ValidationError as e:
            errors.append(str(e))
        dropped += errors
        if not errors:
            break
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Not usable: " + "; ".join(errors) + ". Reply again with corrected JSON."}]
    return list(good.values())[:MAX_SUSPECTS], dropped
