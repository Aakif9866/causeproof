from fastapi.testclient import TestClient

from causeproof.record import Run, Store
from causeproof.web import app


def test_viewer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = Store().save(Run(task={"name": "t"}, ok=False))
    web = TestClient(app)
    assert "causeproof" in web.get("/").text
    assert web.get("/api/runs.json").json()[0]["id"] == run.id
    assert web.get(f"/api/runs/{run.id}.json").json()["task"] == {"name": "t"}
    assert web.get("/api/runs/nope.json").status_code == 404
