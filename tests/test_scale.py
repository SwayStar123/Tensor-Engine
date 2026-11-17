import re
from types import SimpleNamespace

import pytest

from tensor_engine.position_cov import PositionCov
from tensor_engine.errors import DerivationError, LimitRefusal
from tensor_engine.primitives.scale import Scale


# Regression guard for the explicit rejection; not a feature test.
def test_fixed_table_statistics_reject_on_the_statistics_paths():
    op = SimpleNamespace(attrs={"table_value": [1.0, 2.0]}, output=SimpleNamespace(name="table scale"))
    primitive = Scale()
    message = "scale table scale: fixed table statistics are not implemented"

    with pytest.raises(DerivationError, match=re.escape(message)):
        primitive.predict(op, [PositionCov.exchangeable(1, 1.0, 0.0)], None)
    with pytest.raises(DerivationError, match=re.escape(message)):
        primitive.first_step(op, None, None, None)
    with pytest.raises(LimitRefusal, match="joint law with the fixed table"):
        primitive.limit_fluctuation(op, None, None, None, None)
