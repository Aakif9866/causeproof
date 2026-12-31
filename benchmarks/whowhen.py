"""External check of the LLM diagnosis step alone, on the public Who&When logs (MIT licence).

    git clone https://github.com/ag2ai/Agents_Failure_Attribution
    uv run python -m benchmarks.whowhen Agents_Failure_Attribution

Uses all 126 Algorithm-Generated logs. The model sees the question and the log, not the right answer.
These logs cannot be replayed, so this says nothing about the controlled trials.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from causeproof.llm import DeepSeek

OUT = Path(__file__).parent / "results" / "whowhen.jsonl"
PROMPT = """You debug teams of AI agents. You get a failed conversation as numbered steps.
Name up to 3 different steps that may hold the decisive error, most likely first. The decisive error is the
earliest mistake that, if corrected, would have led to the right answer.
Reply with JSON only: {"suspects": [{"step": 0, "why": "short reason"}]}"""


class S(BaseModel):
    step: int
    why: str


class Answer(BaseModel):
    suspects: list[S] = Field(min_length=1)


def main(repo: str):
    files = sorted((Path(repo) / "Who&When" / "Algorithm-Generated").glob("*.json"))
    llm = DeepSeek("whowhen")

    def one(path: Path) -> dict:
        d = json.loads(path.read_text())
        log = "\n".join(f"[{i}] {h.get('name') or h['role']}: {h['content']}" for i, h in enumerate(d["history"]))
        reply = llm(messages=[{"role": "system", "content": PROMPT},
                              {"role": "user", "content": f"TASK: {d['question']}\n\n{log}"}],
                    response_format={"type": "json_object"})["choices"][0]["message"]["content"]
        try:
            steps = [s.step for s in Answer.model_validate_json(reply or "").suspects[:3]]
        except ValidationError:
            steps = []  # counts as wrong
        agent = d["history"][steps[0]].get("name") if steps and 0 <= steps[0] < len(d["history"]) else None
        return {"file": path.name, "truth": int(d["mistake_step"]), "agent_ok": agent == d["mistake_agent"],
                "guess": steps, "steps": len(d["history"])}

    with ThreadPoolExecutor(16) as pool:
        rows = list(pool.map(one, files))
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"spent ${llm.ledger.total('whowhen'):.4f}, total ${llm.ledger.total():.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
