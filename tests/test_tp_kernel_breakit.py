"""Break-it regressions for `tp.kernel.first_order_gains`: graphs on which it returned a confidently wrong `ExactGain`,
each asserting the correct behaviour (refused, or within the executed first step's 1/n-extrapolated band, as
`test_tp_kernel_executed`)."""
import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, Mono
from tensor_engine.tp.kernel import ExactGain, first_order_gains

from .test_tp_kappa import MLP_BASE, PROBE, _model
from .test_tp_kernel_executed import BLOCK, BLOCKS, SEEDS, WIDTH, _executed_blocks, _extrapolated, _miss


def _assert_refused_or_executed(build, optimizer):
    """Every group's exact a within the 1/n-extrapolated executed a's band (paired over blocks); refusals pass."""
    exact = first_order_gains(_model(build(), optimizer, MLP_BASE), optimizer, **PROBE, replicas=SEEDS)
    for h, found in exact.items():
        if not isinstance(found, ExactGain):
            continue
        blocks = np.array(found.per_replica).reshape(BLOCKS, BLOCK).mean(axis=1)
        small = _executed_blocks(build, optimizer, h, WIDTH) - blocks
        large = _executed_blocks(build, optimizer, h, 4 * WIDTH) - blocks
        assert _miss(_extrapolated(small, large), found.error) <= 0, (h, found.a, _extrapolated(small, large).mean())


def norm_at_eps_order(downstream: bool) -> Graph:
    """An RMSNorm whose mean square is of eps's order at init (both r^0, about 0.4 against eps 1), read by the readout
    or (``downstream``) by a further tanh layer."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h")
    y = g.norm(g.linear(h, n, "W_h"), "ln", eps=1.0)
    if downstream:
        y = g.act(g.linear(y, n, "W_2"), "tanh", name="t")
    g.loss(g.linear(y, d_out, "W_out"))
    return g


@pytest.mark.parametrize("downstream", [False, True], ids=["readout", "downstream"])
def test_a_norm_whose_statistic_is_of_eps_order_keeps_the_statistic_in_its_forward(downstream):
    """The norm's forward at r^0 is x / sqrt(ms + eps); `norm._kernel_scaled` drops ms wherever its smallest row is
    below eps at order r^0 (x / sqrt(eps)), so every group reading the norm's output was given a gain too large by
    about (ms + eps) / eps (W_out: 0.070 against the executed 0.049, 13 standard errors)."""
    _assert_refused_or_executed(lambda: norm_at_eps_order(downstream), SGD)


def norm_cancelled_on_one_position() -> Graph:
    """d = attend(probs, v) - v under the causal mask: exactly zero at position 0 (it attends only to itself), of unit
    order elsewhere; its RMSNorm is added to the embedding's residual and read by the readout."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in), n, "embed")
    s = g.contract(g.linear(h, n, "W_q"), g.linear(h, n, "W_k"), over=n, name="scores", scale=None,
                   free_axes=("width",))
    v = g.linear(h, n, "W_v")
    d = g.add(g.attend(g.softmax(s, "probs"), v, "attn"), g.scale(v, Mono(), "neg_v", base_factor=-1.0), name="d")
    g.loss(g.linear(g.add(h, g.norm(d, "ln"), name="res"), d_out, "unembed"))
    return g


def test_a_norm_cancelled_on_some_rows_is_not_zero_on_the_others():
    """`norm._kernel_scaled` reads a statistic cancelled on any row as an exactly zero output on every row, so the
    readout's gradient factor lost the norm's unit-RMS output on positions 1.. (Adam's unembed a too large: its step's
    entry variance misses those rows' share; 1.60 against the executed 1.33, 4.7 standard errors)."""
    _assert_refused_or_executed(norm_cancelled_on_one_position, ADAM)
