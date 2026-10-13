"""Unit-gauge conformance for coherent forward uses of shared parameters."""
from __future__ import annotations

import numpy as np
import pytest

from tensor_engine import SGD, Assumptions, derive_for
from tensor_engine.parameterize import UnitInit, parameterize
from tensor_engine.validate import measure

from tensor_engine.model_zoo.models import deep_transformer
from .tp_models import attention_graph, unit


@pytest.mark.slow
@pytest.mark.parametrize(
    "build,target,base,base_depth",
    [
        (unit(lambda: deep_transformer(tied=True), "unembed"), "unembed",
         {"vocab": 32, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64, "ctx": 4}, {"stream": 2}),
        (unit(lambda: attention_graph(shared_qk=True, scale_heads=False), "scores"), "scores",
         {"vocab": 32, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64, "ctx": 4}, {}),
    ],
)
def test_unit_gauge_coherent_forward_conforms_at_three_widths(build, target, base, base_depth):
    """The coherent LLN scale stays order one; a CLT multiplier would instead produce width^1/2."""
    graph = build()
    derivation = derive_for(graph, SGD)
    rendered = parameterize(derivation, SGD, UnitInit())
    _, _, data = measure(graph, SGD, "width", (1, 2, 4), base, base_depth, seeds=3,
                         derivation=derivation, rules=rendered)
    values = [data[ratio][("forward", target)] for ratio in (1, 2, 4)]
    measured = float(np.polyfit(np.log((1, 2, 4)), np.log(values), 1)[0])
    engine = float(derivation.forward[target].get("width"))
    assert engine == 0
    assert abs(measured - engine) < 0.3

    if target == "scores":
        clt = derive_for(graph, SGD, Assumptions(init_coherent=()))
        clt_rules = parameterize(clt, SGD, UnitInit())
        _, _, clt_data = measure(graph, SGD, "width", (1, 2, 4), base, base_depth, seeds=3,
                                 derivation=clt, rules=clt_rules)
        clt_values = [clt_data[ratio][("forward", target)] for ratio in (1, 2, 4)]
        clt_measured = float(np.polyfit(np.log((1, 2, 4)), np.log(clt_values), 1)[0])
        # The two readings differ by exactly width^1/2; comparing paired slopes avoids accepting a shared finite-width
        # bias merely because it happens to have the convenient sign.
        assert abs((clt_measured - measured) - 0.5) < 0.1
