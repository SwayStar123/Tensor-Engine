import re
from types import SimpleNamespace

import pytest

from tensor_engine.errors import LimitRefusal
from tensor_engine.primitives.scale import Scale


# Regression guard for the explicit rejection; not a feature test.
def test_fixed_table_statistics_reject_on_every_statistics_path():
    op = SimpleNamespace(attrs={"table_value": [1.0, 2.0]}, output=SimpleNamespace(name="table scale"))
    primitive = Scale()
    message = "scale table scale: fixed table statistics are not implemented"

    with pytest.raises(NotImplementedError, match=re.escape(message)):
        primitive.predict(op, [(1.0, 0.0)], None)
    with pytest.raises(NotImplementedError, match=re.escape(message)):
        primitive.first_step(op, None, None, None)
    with pytest.raises(LimitRefusal, match=re.escape(message)):
        primitive.limit(op, None, None, None, None)
    with pytest.raises(LimitRefusal, match=re.escape(message)):
        primitive.limit_fluctuation(op, None, None, None, None)
