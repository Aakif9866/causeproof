"""Read-only viewer for recorded runs."""

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .record import Store

app = FastAPI(title="causeproof")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/runs")
def runs():
    return [{"id": r.id, "task": r.task.get("name"), "ok": r.ok, "steps": len(r.steps),
             "diagnosed": "report" in r.meta} for r in Store().list()]


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    try:
        return asdict(Store().load(run_id))
    except KeyError:
        raise HTTPException(404, "no such run") from None
