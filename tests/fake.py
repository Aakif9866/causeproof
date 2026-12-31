"""A scripted model, so tests are free and repeatable."""

import json


def reply(content=None, **call):
    msg = {"role": "assistant", "content": content}
    if call:
        [(name, args)] = call.items()
        msg["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "fake",
            "choices": [{"index": 0, "finish_reason": "stop", "message": msg}]}


class Script:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def __call__(self, **kw):
        self.calls += 1
        return self.replies.pop(0)
