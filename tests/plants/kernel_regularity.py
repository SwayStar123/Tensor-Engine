"""Plants of the kernel-regularity statements (`kernel_regularity`): a non-PL kernel and a norm feeding a kink."""
from __future__ import annotations

from tensor_engine import kernel_regularity
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tests.plants import Plant


def mlp(fn: str, norm: bool = False, frozen_input: bool = False, gate: str | None = None) -> Graph:
    """x -> W_in -> fn -> W_h (-> RMSNorm) -> gate -> W_out; W_in frozen where ``frozen_input``. ``gate``: an
    activation, "indicator" (h 1[h > 0], relu spelled with a step leaf) or None (fn)."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), fn, name="h0")
    h = g.linear(h, n, "W_h")
    h = g.norm(h, "n1") if norm else h
    gate = gate or fn
    h = g.mul(h, g.step(h, "positive", "ind"), "h1") if gate == "indicator" else g.act(h, gate, name="h1")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    if frozen_input:
        g.freeze("W_in")
    return g


def _input_kink() -> Graph:
    """relu of the data only (no trained parameter upstream of its derivative), then a gelu MLP."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.act(g.input("x", g.dim("in")), "relu", name="r"), n, "W_in"), "gelu", name="h0")
    g.loss(g.linear(g.act(g.linear(h, n, "W_h"), "gelu", name="h1"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


PLANTS = {
    "tensor_engine.kernel_regularity:non_pl": (
        Plant(lambda: kernel_regularity.non_pl(mlp("relu"), set()),
              lambda: kernel_regularity.non_pl(mlp("gelu"), set())),
        Plant(lambda: kernel_regularity.non_pl(mlp("gelu"), {"W_h"}),         # a sign-type step
              lambda: kernel_regularity.non_pl(_input_kink(), set())),
        Plant(lambda: kernel_regularity.non_pl(mlp("gelu", gate="indicator"), set()),     # a step leaf's kink
              lambda: kernel_regularity.non_pl(mlp("gelu"), set()))),
    "tensor_engine.kernel_regularity:feeds_norm_kink": (
        Plant(lambda: kernel_regularity.feeds_norm_kink(mlp("relu", norm=True), "W_h"),
              lambda: kernel_regularity.feeds_norm_kink(mlp("gelu", norm=True), "W_h")),
        Plant(lambda: kernel_regularity.feeds_norm_kink(mlp("relu", norm=True), "W_h"),
              lambda: kernel_regularity.feeds_norm_kink(mlp("relu"), "W_h")),             # a kink but no norm
        Plant(lambda: kernel_regularity.feeds_norm_kink(mlp("relu", norm=True), "W_h"),
              lambda: kernel_regularity.feeds_norm_kink(mlp("relu", norm=True), "n1"))),  # the norm's own gain
}
