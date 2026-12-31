"""Cost ledger with a hard stop. Every live model call must pass through it."""

import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# USD per 1M tokens, off-peak: (cached input, uncached input, output).
# https://api-docs.deepseek.com/quick_start/pricing, read 2027-01-01.
PRICES = {"deepseek-flash": (0.003, 0.15, 0.60)}


class BudgetExceeded(RuntimeError):
    pass


def is_peak(now: datetime) -> bool:
    """Peak rates are double. Chinese holidays are ignored, so cost is never under-counted."""
    now = now.astimezone(timezone.utc)
    return now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)


def cost(model: str, cached: int, uncached: int, output: int, now: datetime | None = None) -> float:
    hit, miss, out = PRICES[model]  # unknown model: fail loudly rather than spend untracked
    usd = (cached * hit + uncached * miss + output * out) / 1e6
    peak = model.startswith("deepseek") and is_peak(now or datetime.now(timezone.utc))
    return usd * (2 if peak else 1)


class Ledger:
    """reserve() before a call, settle() after. Reserving stops parallel calls overshooting."""

    def __init__(self, path: str | Path, limit_usd: float):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.limit = limit_usd
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30, isolation_level=None)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS spend(id INTEGER PRIMARY KEY, ts REAL, model TEXT, purpose TEXT,"
            " cached INT, uncached INT, output INT, usd REAL)"
        )

    def total(self, purpose: str | None = None) -> float:
        with self._lock:
            return self._db.execute(
                "SELECT COALESCE(SUM(usd), 0) FROM spend WHERE ?1 IS NULL OR purpose = ?1", (purpose,)
            ).fetchone()[0]

    def reserve(self, model: str, purpose: str, max_input: int, max_output: int) -> int:
        usd = cost(model, 0, max_input, max_output)
        with self._lock:
            # One atomic statement, so separate processes sharing the ledger cannot race.
            cur = self._db.execute(
                "INSERT INTO spend(ts, model, purpose, usd) SELECT ?, ?, ?, ?"
                " WHERE (SELECT COALESCE(SUM(usd), 0) FROM spend) + ? <= ?",
                (time.time(), model, purpose, usd, usd, self.limit),
            )
            if cur.rowcount != 1:
                raise BudgetExceeded(f"this call could pass the ${self.limit:.2f} limit; raise it with CAUSEPROOF_LIMIT_USD")
            return cur.lastrowid

    def settle(self, row: int, model: str, cached: int, uncached: int, output: int) -> float:
        usd = cost(model, cached, uncached, output)
        with self._lock:
            self._db.execute(
                "UPDATE spend SET cached=?, uncached=?, output=?, usd=? WHERE id=?",
                (cached, uncached, output, usd, row),
            )
        return usd
