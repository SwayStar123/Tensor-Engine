import re

import pytest

from tensor_engine import Graph, Mono
from tensor_engine.errors import DerivationError, LimitRefusal
from tensor_engine.primitives.scale import Scale


# Regression guard for the explicit rejection; not a feature test.
def test_fixed_table_statistics_reject_on_the_statistics_paths():
    g = Graph()
    op = g.scale(g.input("x", g.dim("d", base_size=2), encoding="dense"), Mono(), "table scale").producer
    op.attrs["table_value"] = [1.0, 2.0]
    primitive = Scale()
    message = "scale table scale: fixed table statistics are not implemented"

    with pytest.raises(DerivationError, match=re.escape(message)):
        primitive.predict(op, [(1.0, 0.0)], None)
    with pytest.raises(DerivationError, match=re.escape(message)):
        primitive.first_step(op, None, None, None)
    with pytest.raises(LimitRefusal, match="joint law with the fixed table"):
        primitive.limit_fluctuation(op, None, None, None, None)
