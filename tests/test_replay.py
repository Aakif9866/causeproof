import pytest

from causeproof.record import ReplayError, Store, execute, tool
from causeproof.replay import replay
from examples.support_agent.agent import check, get_order, make_agent, sandbox
from examples.support_agent.tasks import BY_NAME

from .fake import Script, reply

TASK = BY_NAME["refund_in_window"]
AGENT = make_agent()


@pytest.fixture
def failed():
    s = Script(reply(get_order={"order_id": "A100"}), reply(refund={"order_id": "A100", "amount": 4}), reply("Done"))
    r = execute(AGENT, TASK, s, sandbox(TASK), check)
    assert not r.ok and [x.kind for x in r.steps] == ["model", "tool", "model", "tool", "model"]
    return r


def test_full_replay_is_exact_and_free(failed, tmp_path):
    store = Store(tmp_path / "r.db")
    loaded = store.load(store.save(failed).id)  # must survive storage too
    model = Script()
    again = replay(AGENT, loaded, 4, model, sandbox, check)
    assert model.calls == 0
    assert (again.steps, again.output, again.ok) == (failed.steps, failed.output, failed.ok)


def test_correcting_the_bad_step_recovers(failed):
    fix = {"response": reply(refund={"order_id": "A100", "amount": 40})}
    new = replay(AGENT, failed, 2, Script(reply("Done")), sandbox, check, correction=fix)
    assert new.ok and new.meta == {"parent": failed.id, "step": 2, "corrected": True}


def test_control_keeps_the_original_step(failed):
    assert not replay(AGENT, failed, 2, Script(reply("Done")), sandbox, check).ok


def test_changed_agent_is_detected(failed):
    with pytest.raises(ReplayError, match="different from the recording"):
        replay(make_agent("another prompt"), failed, 2, Script(), sandbox, check)


def test_writes_need_a_sandbox(failed):
    with pytest.raises(ReplayError, match="no sandbox"):
        replay(AGENT, failed, 4, Script(), None, None)


def test_write_that_ignores_the_sandbox_is_blocked(failed):
    sent = []

    @tool(writes=True)
    def send_email(to: str):
        sent.append(to)

    def agent(task):
        get_order(order_id="A100")
        send_email(to="x")

    r = execute(agent, TASK, None, sandbox(TASK))
    assert sent == ["x"]
    with pytest.raises(ReplayError, match="no sandbox"):
        replay(agent, r, 0, None, sandbox)
    assert sent == ["x"]


def test_result_of_a_write_cannot_be_corrected(failed):
    with pytest.raises(ReplayError, match="result of a write"):
        replay(AGENT, failed, 3, Script(), sandbox, check, correction={"response": {"ok": True}})


def test_agent_cannot_swallow_a_safety_stop(failed):
    def careless(task):
        try:
            return AGENT(task)
        except Exception:  # noqa: BLE001 - this is what the test is about
            return "all good"

    with pytest.raises(ReplayError):
        replay(careless, failed, 4, Script(), None, None)


def test_correction_that_changes_nothing_is_rejected(failed):
    with pytest.raises(ReplayError, match="changes nothing"):  # the tool really does return this
        replay(AGENT, failed, 1, Script(), sandbox, check, correction={"args": {"order_id": "A100"}})
