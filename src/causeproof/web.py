"""Read-only viewer for recorded runs."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .record import Store, run_from_dict

HERE = Path(__file__).parent
app = FastAPI(title="causeproof")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(HERE / "index.html")


def _list(store: Store) -> list[dict]:
    return [{"id": r.id, "task": r.task.get("name"), "ok": r.ok, "steps": len(r.steps),
             "diagnosed": "report" in r.meta} for r in store.list()]


@app.get("/api/runs.json")
def runs():
    return _list(Store())


@app.get("/api/runs/{run_id}.json")
def run(run_id: str):
    try:
        return asdict(Store().load(run_id))
    except KeyError:
        raise HTTPException(404, "no such run") from None


def load_samples(store: Store) -> None:
    for d in reversed(json.loads((HERE / "sample_runs.json").read_text())):  # newest shows first
        store.save(run_from_dict(d))


def export(store: Store, folder: Path) -> int:
    """Write the viewer as plain files for any static host. Everything in the traces becomes readable there."""
    (folder / "api" / "runs").mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "index.html", folder / "index.html")
    (folder / "api" / "runs.json").write_text(json.dumps(_list(store)))
    for r in store.list():
        (folder / "api" / "runs" / f"{r.id}.json").write_text(json.dumps(asdict(r)))
    return len(store.list())
