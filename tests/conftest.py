import numpy as np
import pytest

from examples.support_agent import search


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    """Tests are offline, so the embedding model is never fetched."""
    monkeypatch.setattr(search, "_model", lambda: type("Fake", (), {"embed": lambda self, texts: np.ones((len(texts), 1))})())
