"""`experiments.attention_coherence`: the changes are `depth_coherence.decompose`'s families on the shipped path, the
statistics are the stated ratios, the engine's decay gives every group the same lr wd, and the prefix statistic fires
(grows like L) on a stack made coherent by construction."""
import pytest
import torch

from experiments import attention_coherence as ac
from experiments import depth_coherence as dc
from tensor_engine.torch_model import param_groups
from tensor_engine.validate import BASE_EPS

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_the_statistic_fires_on_a_coherent_stack"})

D = torch.float64


def test_prefix_ratio_is_the_partial_depth_ratio():
    V = torch.tensor([[1.0, 0.0], [1.0, 2.0], [-2.0, 0.0]], dtype=D)
    D2 = torch.tensor([1.0, 4.0, 2.0], dtype=D)
    expected = torch.tensor([3 * 1 / 1, 3 * 8 / 5, 3 * 4 / 7], dtype=D)
    torch.testing.assert_close(ac.prefix_ratio(V, D2), expected, rtol=1e-14, atol=0)


def test_mxs_statistics_are_lean_s_ratios():
    # two writes, one sample, two tokens, two features
    V = torch.tensor([[[1.0, 1.0], [0.0, 2.0]], [[1.0, -1.0], [0.0, 2.0]]], dtype=D).reshape(2, 1, 2, 2)
    S = torch.tensor([[[2.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 4.0]]], dtype=D).reshape(2, 1, 2, 2)
    torch.testing.assert_close(ac.mxs(V), torch.tensor([[2.0], [2.0]], dtype=D))
    torch.testing.assert_close(ac.mxs(S), torch.tensor([[2.0], [8.0]], dtype=D))
    # prefix sums: mxs(V_0) = 2, mxs(V_0 + V_1) = max(ms(2, 0), ms(0, 4)) = 8
    torch.testing.assert_close(ac.prefix_mxs(V, S), torch.tensor([[2 * 2 / 2], [2 * 8 / 10]], dtype=D))
    assert ac.remainder(V, V, S, 1.0) == 0
    assert ac.remainder(V, torch.zeros_like(V), S, 1.0) == 4 * 1.0
    assert ac.own_sums(V, V) == 16.0


def test_cross_coefficients_are_per_block_ratios():
    Q = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, -2.0]], dtype=D)
    D2 = torch.tensor([1.0, 4.0, 1.0], dtype=D)
    # j = 1: S = (1, 0), <S, Q_1> = 1; j = 2: S = (2, 1), <S, Q_2> = -2
    expected = torch.tensor([3 * 1 / (2 * 1), 3 * -2 / (1 * 5 ** 0.5)], dtype=D)
    torch.testing.assert_close(ac.cross_coefficients(Q, D2), expected, rtol=1e-14, atol=0)


def test_cumulative_cross_is_lean_s_ratio_and_reports_its_depth():
    # two writes, one sample, one token: S_1 = V_0, so the J = 2 ratio is 2 <V_0, V_1>_n / (√mxs s_1 √ms V_0)
    V = torch.tensor([[1.0, 1.0], [2.0, -1.0]], dtype=D).reshape(2, 1, 1, 2)
    s_mxs = torch.tensor([[1.0], [4.0]], dtype=D)
    value, J = ac.cumulative_cross(V, s_mxs)
    assert abs(value - 2 * ((1 * 2 + 1 * -1) / 2) / (2.0 * 1.0)) < 1e-15
    assert J == 2


def test_zero_history_ratios_are_zero():
    V = torch.zeros((3, 1, 1, 2), dtype=D)
    S = torch.zeros_like(V)
    torch.testing.assert_close(ac.prefix_ratio(V.flatten(1), torch.zeros(3, dtype=D)), torch.zeros(3, dtype=D))
    torch.testing.assert_close(ac.prefix_mxs(V, S), torch.zeros((3, 1), dtype=D))
    assert ac.remainder(V, V, S, 1.0) == 0
    torch.testing.assert_close(ac.cross_coefficients(V.flatten(1), torch.zeros(3, dtype=D)), torch.zeros(2, dtype=D))
    assert ac.cumulative_cross(V, ac.mxs(S)) == (0.0, 2)


def test_zero_displacement_with_nonzero_change_is_infinite():
    V = torch.tensor([[0.0], [1.0]], dtype=D)
    D2 = torch.zeros(2, dtype=D)
    torch.testing.assert_close(ac.prefix_ratio(V, D2), torch.tensor([0.0, torch.inf], dtype=D))

    writes = V.reshape(2, 1, 1, 1)
    zero = torch.zeros_like(writes)
    torch.testing.assert_close(ac.prefix_mxs(writes, zero), torch.tensor([[0.0], [torch.inf]], dtype=D))
    assert ac.remainder(writes, zero, zero, 1.0) == torch.inf

    Q = torch.tensor([[1.0], [1.0]], dtype=D)
    torch.testing.assert_close(ac.cross_coefficients(Q, D2), torch.tensor([torch.inf], dtype=D))
    assert ac.cumulative_cross(Q.reshape(2, 1, 1, 1), torch.zeros((2, 1), dtype=D)) == (torch.inf, 2)


def test_measure_gram_certificate_handles_zero_history(monkeypatch):
    writes = torch.zeros((2, 1, 1, 3), dtype=D)
    history = {key: writes.clone() for key in ("Q", "P", "shared", "local", "C", "S")}
    monkeypatch.setattr(ac, "build", lambda *args, **kwargs: (object(), object()))
    monkeypatch.setattr(ac, "make_batch", lambda *args: object())
    monkeypatch.setattr(ac, "stepper", lambda *args: lambda batch: None)
    monkeypatch.setattr(ac, "units", lambda model: [object(), object()])
    monkeypatch.setattr(ac, "channels", lambda unit: (True, frozenset()))
    monkeypatch.setattr(ac, "changes", lambda *args: history)

    result = ac.measure(8, 2, 0, 0, 0.003)

    assert result["lam"] == 0.0


def test_gram_certificate_rejects_nonzero_change_without_displacement():
    assert ac.gram_certificate(torch.tensor([[0.0], [2.0]], dtype=D), torch.tensor([0.0, 4.0], dtype=D)) == 2.0
    Q = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=D)
    with pytest.raises(ValueError, match=r"Gram certificate undefined.*rows \[1\]"):
        ac.gram_certificate(Q, torch.zeros(2, dtype=D))


def test_the_engine_s_decay_gives_every_group_the_same_product():
    model, optimizer = dc.build("transformer", "B", "adam", 8, 0)
    groups = param_groups(model, 0.003, BASE_EPS, optimizer=optimizer, base_weight_decay=0.1 / 0.003,
                          base_betas=(0.9, 0.99))
    products = {g["lr"] * g["weight_decay"] for g in groups if not g["name"].startswith(dc.OLD)}
    assert max(products) - min(products) < 1e-12 and abs(min(products) - 0.1) < 1e-12


@pytest.mark.slow
def test_changes_are_the_decomposition_families():
    model, optimizer = dc.build("transformer", "B", "adam", 4, 0)
    batch = dc.make_batch("transformer", 8, 1000)
    us = dc.units(model)
    dc.stepper(model, optimizer, 0.003)(batch)
    flat, change, _ = dc.decompose(model, batch, us)
    ch = ac.changes(model, batch, us)
    for key, family in (("Q", "prop0"), ("P", "prop")):
        torch.testing.assert_close(ch[key].flatten(1), flat[family], rtol=1e-12, atol=1e-14)
    torch.testing.assert_close((ch["shared"] + ch["local"]).flatten(1), flat["own"], rtol=1e-12, atol=1e-14)
    mlp = [k for k, u in enumerate(us) if not ac.channels(u)[0]]
    assert ch["local"][mlp].abs().max() == 0 and ch["shared"][mlp].abs().max() > 0
    torch.testing.assert_close(ch["S"][-1] + ch["P"][-1] + ch["shared"][-1] + ch["local"][-1],
                               change.reshape(ch["S"][-1].shape), rtol=1e-12, atol=1e-14)


def test_channels_follow_primitive_dataflow_not_names():
    model, _ = dc.build("transformer", "B", "adam", 2, 0)
    us = dc.units(model)
    attention = [u for u in us if ac.channels(u)[0]]
    assert attention
    for i, unit in enumerate(attention):
        unit.residual.output.name = f"renamed_write_{i}"
    assert all(ac.channels(unit)[0] for unit in attention)
    for unit in attention:
        shared = ac.channels(unit)[1]
        attend = next(op for op in ac._ops_from(unit.residual.inputs[1]) if op.kind == "attend")
        assert attend.inputs[1].producer.param.name in shared
        assert attend.inputs[0].producer.param is None


@pytest.mark.slow
def test_the_statistic_fires_on_a_coherent_stack():
    small, large = (ac.measure(64, L, 0, 1, 0.003) for L in (4, 16))
    assert large["control"] > 3 * small["control"]
    assert large["control"] > 3 * large["null"]
