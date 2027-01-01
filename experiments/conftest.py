import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import signals


@pytest.fixture(autouse=True)
def same_inputs_afterwards(monkeypatch):
    """Some experiments add inputs to the shared list. Undo that after each test, so the main tests see the submitted list."""
    monkeypatch.setattr(signals, "GROUPS", dict(signals.GROUPS))
