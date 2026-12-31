"""The only place that calls a paid model. Every call goes through the budget ledger."""

import json
import os

import openai
from dotenv import load_dotenv

from .budget import Ledger

MODEL = "deepseek-flash"
LEDGER_PATH = ".causeproof/ledger.db"


class DeepSeek:
    def __init__(self, purpose: str, limit_usd: float | None = None):
        load_dotenv()
        self.purpose = purpose
        self.ledger = Ledger(LEDGER_PATH, limit_usd or float(os.getenv("CAUSEPROOF_LIMIT_USD", "0.80")))
        self._client = openai.OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com", timeout=60, max_retries=0
        )

    def __call__(self, **kw) -> dict:
        kw = {"model": MODEL, "max_tokens": 1024, **kw}
        # Real text is 3-4 characters per token; 2 keeps the reservation above the true cost.
        size = len(json.dumps([kw["messages"], kw.get("tools")])) // 2
        for attempt in range(3):
            row = self.ledger.reserve(kw["model"], self.purpose, size, kw["max_tokens"])
            try:
                reply = self._client.chat.completions.create(**kw, extra_body={"thinking": {"type": "disabled"}})
                break
            except openai.APIStatusError as e:
                self.ledger.settle(row, kw["model"], 0, 0, 0)  # rejected, so not billed
                if attempt == 2 or (e.status_code != 429 and e.status_code < 500):
                    raise
            except openai.APIConnectionError:  # includes timeouts: may be billed, so keep the reservation
                if attempt == 2:
                    raise
        u = reply.usage.model_dump()
        cached = u.get("prompt_cache_hit_tokens") or 0
        self.ledger.settle(row, kw["model"], cached, u["prompt_tokens"] - cached, u["completion_tokens"])
        return reply.model_dump(mode="json", exclude_none=True)
