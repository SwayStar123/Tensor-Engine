"""The normalised-stream experiment's per-arm derivation, shared as copies by the tests that only use its result."""
import pytest

from experiments import normalized_stream_depth as experiment
from tests.cached import copied

derive_arm = copied(experiment._derive)
derive_limit = copied(experiment._derive_limit)


@pytest.fixture
def shared_derivation(monkeypatch):
    """Not for a test that patches what `_derive` calls (the patch would not reach a cached result)."""
    monkeypatch.setattr(experiment, "_derive", derive_arm)
    monkeypatch.setattr(experiment, "_derive_limit", derive_limit)
