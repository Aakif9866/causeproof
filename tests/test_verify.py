import itertools
import json

import pytest

from causeproof.diagnose import Suspect, diagnose
from causeproof.record import execute
from causeproof.replay import recheck
from causeproof.verify import (
    ALPHA,
    TRIALS,
    add_rechecked,
    fisher,
    root_cause,
    settled,
    verify,
)
from examples.support_agent.agent import check, make_agent, sandbox
from examples.support_agent.tasks import BY_NAME

from .fake import Script, reply

TASK, AGENT = BY_NAME["refund_in_window"], make_agent()
RIGHT = [{"name": "refund", "arguments": {"order_id": "A100", "amount": 40}}]


@pytest.fixture
def failed():
    s = Script(reply(get_order={"order_id": "A100"}), reply(refund={"order_id": "A100", "amount": 4}), reply("Done"))
    return execute(AGENT, TASK, s, sandbox(TASK), check)


def test_fisher_matches_known_values():
    assert fisher(5, 0, 5) == pytest.approx(1 / 252)
    assert fisher(3, 1, 4) == pytest.approx(17 / 70)  # Fisher's lady tasting tea
    assert fisher(8, 8, 8) == 1


def test_early_stop_never_changes_the_verdict():
    for done in range(4, TRIALS + 1, 4):
        for t, c in itertools.product(range(done + 1), repeat=2):
            verdict, left = settled(t, c, done), TRIALS - done
            finals = {fisher(t + a, c + b, TRIALS) <= ALPHA for a in range(left + 1) for b in range(left + 1)}
            assert (verdict is None) == (len(finals) == 2)
            assert verdict is None or finals == {verdict}


def test_real_cause_is_confirmed(failed):
    v = verify(AGENT, failed, Suspect(step=2, why="", tool_calls=RIGHT), lambda **_: reply("Done"), sandbox, check)
    assert (v.status, v.treated, v.control) == ("confirmed", 12, 0)


def test_lucky_recovery_is_not_confirmed(failed):
    """From step 0 the model gets it right by itself, so the correction deserves no credit."""

    def good_model(messages, **_):
        return reply("Done") if '"ok": true' in messages[-1]["content"] else reply(refund=RIGHT[0]["arguments"])

    s = Suspect(step=0, why="", tool_calls=[{"name": "search_policy", "arguments": {"query": "refund"}},
                                            {"name": "get_order", "arguments": {"order_id": "A100"}}])
    v = verify(AGENT, failed, s, good_model, sandbox, check)
    assert (v.status, v.treated, v.control) == ("not confirmed", 12, 12)


def test_noop_correction_is_invalid(failed):
    v = verify(AGENT, failed, Suspect(step=1, why="", args={"order_id": "A100"}), None, sandbox, check)
    assert v.status == "invalid" and "changes nothing" in v.note and root_cause([v]) is None


def test_correction_cannot_jump_to_the_answer(failed):
    with pytest.raises(ValueError, match="gathering"):
        Suspect(step=0, why="", tool_calls=RIGHT).correction(failed)


def test_arguments_for_another_tool_are_sent_back(failed):
    wrong = json.dumps({"suspects": [{"step": 1, "why": "x", "args": {"query": "refund"}}]})
    right = json.dumps({"suspects": [{"step": 1, "why": "x", "args": {"order_id": "A100"}}]})
    suspects, dropped = diagnose(failed, "wrong amount", Script(reply(wrong), reply(right)))
    assert suspects[0].args == {"order_id": "A100"} and "takes no ['query']" in dropped[0]


def test_unusable_diagnosis_gets_one_retry(failed):
    bad = json.dumps({"suspects": [{"step": 99, "why": "x", "args": {}}]})
    good = json.dumps({"suspects": [{"step": 2, "why": "x", "tool_calls": RIGHT}]})
    suspects, dropped = diagnose(failed, "wrong amount", Script(reply(bad), reply(good)))
    assert [s.step for s in suspects] == [2] and dropped == ["no step 99"]
    assert diagnose(failed, "wrong amount", Script(reply("junk"), reply("junk")))[0] == []


def test_recheck_finds_a_corrupted_read(failed):
    assert recheck(AGENT, failed, sandbox) == []
    failed.steps[1].response["total"] = 4.0
    failed.steps[2].request["messages"][-1]["content"] = json.dumps(failed.steps[1].response)
    for s in failed.steps[4:]:
        s.request["messages"][3]["content"] = json.dumps(failed.steps[1].response)
    assert recheck(AGENT, failed, sandbox) == [1]
    known = Suspect(step=1, why="llm", args={"order_id": "A100"})
    assert [s.why for s in add_rechecked(failed, [known], [1])] == ["llm"]
    assert [s.step for s in add_rechecked(failed, [], [1])] == [1]
