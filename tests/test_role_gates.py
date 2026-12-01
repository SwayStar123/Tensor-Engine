"""`roles.parameter_roles`' gates: the trainable groups multiplying a group's output, read from structure."""
import pytest

from tensor_engine import Graph
from tensor_engine.model_zoo.models import gated_residual
from tensor_engine.roles import parameter_roles


def test_a_multiplicative_gate_gates_its_branch():
    assert "W_gate" in parameter_roles(gated_residual())["W_down"].gates


def test_a_delta_rules_keys_queries_and_gates_gate_its_values():
    from tensor_engine.primitives.delta_rule import conformance_graph
    gates = parameter_roles(conformance_graph())["W_v"].gates
    assert {"W_q", "W_k", "W_beta", "W_decay"} <= set(gates)


@pytest.mark.parametrize("bias", [False, True])
def test_a_pools_logits_and_their_bias_gate_its_values(bias):
    g = Graph()
    d, block = g.dim("d", width=1), g.dim("block")
    x = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_x")
    pooled = g.pool(g.linear(x, d, "W_v"), g.linear(x, d, "W_z"), block, "pooled", bias=bias)
    g.loss(g.linear(g.add(pooled, g.linear(g.pool(x, x, block, "skip", bias=False), d, "W_s"), "sum"),
                    g.dim("out"), "head"))
    gates = parameter_roles(g)["W_v"].gates
    assert "W_z" in gates and "W_s" not in gates and ("pooled_bias" in gates) == bias
