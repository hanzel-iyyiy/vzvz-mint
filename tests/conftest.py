"""Shared pytest fixtures.

The retry loop in MintExecutor now actually honours its backoff (FIX C2), so
without this the suite spends ~57s asleep. `sleep_calls` is autouse, so every
test gets instant sleeps; request it as a parameter when you want to assert on
what the backoff actually did.
"""

import time

import pytest


@pytest.fixture(autouse=True)
def sleep_calls(monkeypatch):
    """Replace time.sleep with a recorder. Returns the list of slept durations."""
    calls = []
    monkeypatch.setattr(time, "sleep", lambda seconds: calls.append(seconds))
    return calls
