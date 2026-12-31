import json
import sys

import pytest

from causeproof import cli
from causeproof.fix import gate, save_case
from causeproof.record import Run
from causeproof.verify import Verdict
from examples.support_agent.agent import check, make_agent, sandbox
from examples.support_agent.tasks import BY_NAME

from .fake import reply

TASK, OTHER = BY_NAME["refund_in_window"], BY_NAME["late_delivery"]


def model(messages, **_):
    """Refunds when told GOOD; gives the $10 credit unless told BAD."""
    prompt, user = messages[0]["content"], messages[1]["content"]
    if messages[-1]["role"] == "tool":
        return reply("Done")
    if user == TASK["message"]:
        return reply(refund={"order_id": "A100", "amount": 40}) if "GOOD" in prompt else reply("No")
    return reply("No") if "BAD" in prompt else reply(store_credit={"order_id": "A100", "amount": 10})


def go(new):
    return gate(make_agent, "old", new, TASK, [OTHER], model, sandbox, check)


def test_gate():
    assert go("GOOD").accepted
    useless = go("still old")
    assert not useless.accepted and "did not clearly improve" in useless.reason
    harmful = go("GOOD BAD")
    assert not harmful.accepted and harmful.broken == ["late_delivery"]


def test_command_fails_when_the_fix_is_removed(tmp_path, monkeypatch, capsys):
    prompt = tmp_path / "prompt.txt"
    monkeypatch.setattr("examples.support_agent.target.PROMPT_FILE", prompt)
    monkeypatch.setattr(cli, "DeepSeek", lambda purpose: model)
    cases = tmp_path / "cases"

    def exit_code():
        monkeypatch.setattr(sys, "argv", ["causeproof", "--cases", str(cases), "test"])
        with pytest.raises(SystemExit) as e:
            cli.main()
        return e.value.code

    prompt.write_text("GOOD")
    assert "no cases" in exit_code()
    save_case(cases, Run(task=TASK), "wrong", Verdict(2, "why", "confirmed"), "GOOD")
    assert json.loads((cases / "refund_in_window.json").read_text())["min_pass"] == 13
    assert exit_code() == 0
    prompt.write_text("old")
    assert exit_code() == 1
