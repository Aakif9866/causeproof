from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest

from causeproof.budget import BudgetExceeded, Ledger, cost, is_peak

OFF = datetime(2027, 1, 2, 2, tzinfo=timezone.utc)  # Saturday
PEAK = datetime(2027, 1, 4, 2, tzinfo=timezone.utc)  # Monday


def test_cost_matches_published_prices():
    assert cost("deepseek-flash", 0, 1_000_000, 0, OFF) == pytest.approx(0.15)
    assert cost("deepseek-flash", 1_000_000, 0, 1_000_000, OFF) == pytest.approx(0.603)
    assert cost("deepseek-flash", 0, 1_000_000, 0, PEAK) == pytest.approx(0.30)
    assert is_peak(PEAK) and not is_peak(OFF)


def test_unknown_model_is_refused():
    with pytest.raises(KeyError):
        cost("mystery", 1, 1, 1)


def test_parallel_reservations_never_pass_the_limit(tmp_path):
    ledger = Ledger(tmp_path / "l.db", limit_usd=0.01)

    def go(_):
        try:
            return ledger.reserve("deepseek-flash", "t", 10_000, 0)
        except BudgetExceeded:
            return None

    with ThreadPoolExecutor(16) as pool:
        rows = [r for r in pool.map(go, range(40)) if r]
    assert 0 < len(rows) < 40 and ledger.total() <= 0.01


def test_settle_replaces_the_reservation(tmp_path):
    ledger = Ledger(tmp_path / "l.db", limit_usd=1)
    row = ledger.reserve("deepseek-flash", "dev", 100_000, 1000)
    usd = ledger.settle(row, "deepseek-flash", 0, 10, 10)
    assert ledger.total("dev") == pytest.approx(usd)
