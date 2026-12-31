"""The only place that calls a paid model. Every call goes through the budget ledger.

Works with any OpenAI-compatible API. Settings come from the environment or a .env file:
  CAUSEPROOF_API_KEY    (or DEEPSEEK_API_KEY)
  CAUSEPROOF_BASE_URL   default https://api.deepseek.com
  CAUSEPROOF_MODEL      default deepseek-flash
  CAUSEPROOF_PRICES     USD per 1M tokens as "cached input,input,output"; needed for other models
  CAUSEPROOF_LIMIT_USD  default 0.80, for this folder's ledger in total
"""

import json
import os
import threading

import openai
from dotenv import load_dotenv

from .budget import PRICES, Ledger

LEDGER_PATH = ".causeproof/ledger.db"
DEADLINE = 90  # seconds for one call in total


class ConfigError(RuntimeError):
    pass


def _prices(text: str) -> tuple[float, float, float]:
    try:
        cached, uncached, output = (float(x) for x in text.split(","))
        if min(cached, uncached, output) < 0:
            raise ValueError
    except ValueError:
        raise ConfigError('CAUSEPROOF_PRICES must be three numbers, such as "0.1,1,4"') from None
    return cached, uncached, output


class Stalled(openai.APIConnectionError):
    def __init__(self, message: str):
        Exception.__init__(self, message)  # the parent wants an HTTP request object, which we do not have


def _within(seconds: float, fn, **kw):
    """Run fn with a total time limit. The SDK's timeout restarts with every byte received, and a busy
    server can send keep-alive bytes for many minutes."""
    box: dict = {}

    def work():
        try:
            box["reply"] = fn(**kw)
        except Exception as e:  # noqa: BLE001 - handed to the caller below
            box["error"] = e

    t = threading.Thread(target=work, daemon=True)  # daemon: an abandoned call must not keep the program open
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise Stalled(f"the model did not answer within {seconds:.0f} seconds")
    if "error" in box:
        raise box["error"]
    return box["reply"]


class Model:
    def __init__(self, purpose: str):
        load_dotenv(".env")
        self.purpose = purpose
        self.name = os.getenv("CAUSEPROOF_MODEL", "deepseek-flash")
        self.base_url = os.getenv("CAUSEPROOF_BASE_URL", "https://api.deepseek.com")
        key = os.getenv("CAUSEPROOF_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise ConfigError("no API key: put CAUSEPROOF_API_KEY=... in a .env file (any value works for a local model)")
        if text := os.getenv("CAUSEPROOF_PRICES"):
            PRICES[self.name] = _prices(text)
        self.ledger = Ledger(LEDGER_PATH, float(os.getenv("CAUSEPROOF_LIMIT_USD", "0.80")))
        self._client = openai.OpenAI(api_key=key, base_url=self.base_url, timeout=60, max_retries=0)

    def __call__(self, **kw) -> dict:
        kw = {"model": self.name, **kw}
        if kw["model"] not in PRICES:
            raise ConfigError(f"no price known for {kw['model']}: set CAUSEPROOF_PRICES so the spend limit works "
                              '("0,0,0" for a local model)')
        limit = kw.pop("max_tokens", None) or kw.pop("max_completion_tokens", None) or 1024
        # OpenAI's newer models refuse max_tokens; most other servers know only that name.
        kw["max_completion_tokens" if "api.openai.com" in self.base_url else "max_tokens"] = limit
        if "api.deepseek.com" in self.base_url:
            kw.setdefault("extra_body", {"thinking": {"type": "disabled"}})
        # Real text is 3-4 characters per token; 2 keeps the reservation above the true cost.
        size = len(json.dumps([kw["messages"], kw.get("tools")], default=str)) // 2
        for attempt in range(3):
            row = self.ledger.reserve(kw["model"], self.purpose, size, limit)
            try:
                reply = _within(DEADLINE, self._client.chat.completions.create, **kw)
                break
            except openai.APIStatusError as e:
                self.ledger.settle(row, kw["model"], 0, 0, 0)  # rejected, so not billed
                if attempt == 2 or (e.status_code != 429 and e.status_code < 500):
                    raise
            except openai.APIConnectionError:  # includes timeouts: may be billed, so keep the reservation
                if attempt == 2:
                    raise
        if u := reply.usage:  # without usage, the worst-case reservation stands
            details = u.prompt_tokens_details
            cached = getattr(u, "prompt_cache_hit_tokens", None) or (details and details.cached_tokens) or 0
            self.ledger.settle(row, kw["model"], cached, u.prompt_tokens - cached, u.completion_tokens)
        return reply.model_dump(mode="json", exclude_none=True)
