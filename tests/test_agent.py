import numpy as np

from causeproof.record import execute
from examples.support_agent import search
from examples.support_agent.agent import check, make_agent, sandbox
from examples.support_agent.tasks import BY_NAME, TASKS

from .fake import Script, reply

TASK = BY_NAME["refund_in_window"]


def run(*replies, task=TASK):
    return execute(make_agent(), task, Script(*replies), sandbox(task), check)


def test_success_is_read_from_the_database():
    assert run(reply(refund={"order_id": "A100", "amount": 40}), reply("Done")).ok
    assert not run(reply("I refunded you!")).ok  # claiming it is not doing it
    assert not run(reply(refund={"order_id": "A100", "amount": 4}), reply("Done")).ok


def test_agent_survives_a_bad_tool_call():
    r = run(reply(refund={"nope": 1}), reply(refund={"order_id": "A100", "amount": 40}), reply("Done"))
    assert r.ok


def test_hybrid_search_uses_both_rankings():
    def fake(texts):  # every document is equally close except warranty
        return np.array([[2.0 if "Warranty" in t else 1.0] for t in texts])

    assert any("Final sale" in d for d in search.search("final sale", embed_fn=fake))
    assert any("Warranty" in d for d in search.search("final sale", embed_fn=fake))


def test_task_names_are_unique():
    assert len(BY_NAME) == len(TASKS)
