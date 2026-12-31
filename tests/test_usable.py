"""Things a new user does first: start a project, use another provider, share the viewer."""

import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from causeproof import cli, llm, template
from causeproof.budget import PRICES
from causeproof.llm import Stalled, _within
from causeproof.record import async_client, execute, tool

from .fake import Script, reply


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["causeproof", *args])
    cli.main()


def test_template_agent_works():
    for task, call in zip(template.TASKS, ({"voucher": {"amount": 5}}, {"report_lost": {"parcel_id": "P1"}})):
        s = Script(reply(get_parcel={"parcel_id": "P1"}), reply(**call), reply("Done"))
        assert execute(template.make_agent("p"), task, s, template.sandbox(task), template.check).ok


def test_init_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_cli(monkeypatch, "init")
    (tmp_path / "causeproof_target.py").write_text("mine")
    with pytest.raises(SystemExit, match="already exists"):
        run_cli(monkeypatch, "init")
    assert (tmp_path / "causeproof_target.py").read_text() == "mine"


def test_demo_export_is_complete_and_leaves_own_runs_out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_cli(monkeypatch, "export", "site", "--demo")
    listed = json.loads((tmp_path / "site/api/runs.json").read_text())
    assert listed and all((tmp_path / f"site/api/runs/{r['id']}.json").exists() for r in listed)
    assert (tmp_path / "site/index.html").exists() and not (tmp_path / ".causeproof").exists()


@pytest.fixture
def server():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110, "prompt_tokens_details": {"cached_tokens": 40}}
            body = json.dumps({**reply("hi"), "usage": usage}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", seen
    httpd.shutdown()


def test_any_openai_compatible_server(server, tmp_path, monkeypatch):
    url, seen = server
    monkeypatch.chdir(tmp_path)
    for k, v in {"API_KEY": "x", "BASE_URL": url, "MODEL": "local"}.items():
        monkeypatch.setenv(f"CAUSEPROOF_{k}", v)
    monkeypatch.delenv("CAUSEPROOF_PRICES", raising=False)
    with pytest.raises(llm.ConfigError, match="CAUSEPROOF_PRICES"):  # unknown price would defeat the limit
        llm.Model("t")(messages=[])
    monkeypatch.setenv("CAUSEPROOF_PRICES", "1,2,3")
    m = llm.Model("t")
    assert m(messages=[{"role": "user", "content": "x"}])["choices"][0]["message"]["content"] == "hi"
    assert "thinking" not in seen[0] and seen[0]["max_tokens"] == 1024
    assert m.ledger.total() == pytest.approx((40 * 1 + 60 * 2 + 10 * 3) / 1e6)
    PRICES.pop("local")


def test_async_agent_and_positional_tool_arguments():
    @tool(writes=False)
    def add(a: int, b: int = 1):
        return a + b

    async def main():
        r = await async_client.chat.completions.create(messages=[])
        return f"{r.choices[0].message.content} {add(2)} {add(2, 3)}"

    r = execute(lambda task: asyncio.run(main()), {"name": "t"}, Script(reply("hi")))
    assert r.output == "hi 3 5" and r.steps[1].request == {"a": 2}
    with pytest.raises(TypeError, match="normal function"):
        tool(writes=False)(main)


def test_a_stalled_call_is_given_up():
    start = time.time()
    with pytest.raises(Stalled):
        _within(0.1, lambda: time.sleep(5))
    assert time.time() - start < 2
    with pytest.raises(ZeroDivisionError):
        _within(1, lambda: 1 / 0)
