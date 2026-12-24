"""Plants of the kernel-regularity statements (`kernel_regularity`): a non-PL kernel and a norm feeding a kink."""
from __future__ import annotations

from tensor_engine import kernel_regularity
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tests.plants import Refusal


def mlp(fn: str, norm: bool = False, frozen_input: bool = False) -> Graph:
    """x -> W_in -> fn -> W_h (-> RMSNorm) -> fn -> W_out; W_in frozen where ``frozen_input``."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), fn, name="h0")
    h = g.linear(h, n, "W_h")
    h = g.act(g.norm(h, "n1") if norm else h, fn, name="h1")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    if frozen_input:
        g.freeze("W_in")
    return g


CASES = {
    "tensor_engine.kernel_regularity:non_pl": (
        Refusal(lambda: kernel_regularity.non_pl(mlp("relu"), set())),
        Refusal(lambda: kernel_regularity.non_pl(mlp("gelu"), {"W_h"}))),
    "tensor_engine.kernel_regularity:feeds_norm_kink": (
        Refusal(lambda: kernel_regularity.feeds_norm_kink(mlp("relu", norm=True), "W_h")),
        Refusal(lambda: kernel_regularity.feeds_norm_kink(mlp("relu", norm=True),
                                                          "W_h")),             # a kink but no norm
        Refusal(lambda: kernel_regularity.feeds_norm_kink(mlp("relu", norm=True), "W_h"))),  # the norm's own gain
}
