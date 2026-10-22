"""Repository-wide regression scan of desiderata enforcement outcomes."""
import pytest

from tools.desiderata_scan import scan


@pytest.mark.slow
def test_shipped_derivation_desiderata_statuses_are_stable():
    """Freeze each status, not merely totals: a new split or fallback must be reviewed explicitly."""
    statuses = scan(jobs=3)
    expected = {name: "exact" for name in statuses}
    expected.update({name: "falls back" for name in statuses if name.startswith("model_zoo/completep_transformer/")})
    assert statuses == expected
