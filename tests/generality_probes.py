"""User terms and independent torch formulae on moderate inputs."""
import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from tensor_engine import Mono
from tensor_engine.defn import term as t
from tensor_engine.defn.term import co, red
from tensor_engine.graph import Dim


@dataclass(frozen=True)
class Probe:
    term: Callable
    torch_fn: Callable
    layout: str = "single"  # surrounding projections
    shipped: Callable | None = None  # independent graph decomposition where available
    also_first_step: bool = False


def c(x):
    return t.Const((), x)


def norm(x, *, centre=False, divide=False, eps_first=False, product=False, reverse=False):
    axes = x.labels[2:]
    if centre:
        x = co("sub", x, red("mean", axes, x))
    ms = red("mean", axes, co("mul", x, x) if product else co("sq", x))
    v = co("add", c(1e-6), ms) if eps_first else co("add", ms, c(1e-6))
    if divide:
        return co("div", x, co("sqrt", v))
    inv = co("rsqrt", v)
    return co("mul", inv, x) if reverse else co("mul", x, inv)


def probabilities(x, *, axes=None, shift=None):
    axes = axes or x.labels[-1:]
    z = co("sub", x, red(shift, axes, x)) if shift else x
    e = co("exp", z)
    return co("div", e, red("sum", axes, e))


def sigmoid(x):
    return co("div", co("add", co("tanh", co("div", x, c(2))), c(1)), c(2))


def gelu(x):
    cubic = co("mul", c(.044715), co("pow", x, c(3)))
    u = co("mul", c(math.sqrt(2 / math.pi)), co("add", x, cubic))
    return co("mul", co("mul", x, c(.5)), co("add", c(1), co("tanh", u)))


def matrix(x, *, transpose=False, first=False):
    """x @ W.T (out, in) as in the audit; transpose=True stores the transpose and uses x @ W."""
    j = x.labels[-1]
    i = t.feature(j.dim, "#out")
    w = t.Param((j, i) if transpose else (i, j))
    return t.ein((t.B, t.P, i), *((w, x) if first else (x, w)))


def scores(q, k):
    return t.ein((t.B, t.P, k.labels[1]), q, k)


def rms(g, x):
    return g.norm(x, "probe", gain=False, eps=1e-6)


def layer(g, x):
    return g.norm(x, "probe", gain=False, kind="layer", eps=1e-6)


def softmax(g, x):
    return g.feature_softmax(x, x.dims[-1], "probe")


def half(g, x):
    return g.scale(x, Mono(), "probe", base_factor=.5)


def act(fn):
    return lambda g, x: g.act(x, fn, "probe")


def linear(g, x):
    return g.linear(x, x.dims, "probe")


def contract(g, q, k):
    return g.contract(q, k, q.dims, "probe")


def residual(g, a, b):
    return g.add(a, b, "probe")


def rms_fn(x):
    return F.rms_norm(x, x.shape[2:], eps=1e-6)


def layer_fn(x):
    return F.layer_norm(x, x.shape[2:], eps=1e-6)


def dot(q, k):
    return q @ k.mT


RESPELLINGS = {
    "rms_user": Probe(norm, rms_fn, shipped=rms),
    "rms_div": Probe(lambda x: norm(x, divide=True), rms_fn, shipped=rms),
    "rms_eps_first": Probe(lambda x: norm(x, eps_first=True), rms_fn, shipped=rms),
    "rms_xx": Probe(lambda x: norm(x, product=True), rms_fn, shipped=rms),
    "rms_inverse_first": Probe(lambda x: norm(x, reverse=True), rms_fn, shipped=rms),
    "layer_hand": Probe(lambda x: norm(x, centre=True), layer_fn, shipped=layer),
    "layer_div": Probe(lambda x: norm(x, centre=True, divide=True), layer_fn, shipped=layer),
    "softmax_noshift": Probe(probabilities, lambda x: x.softmax(-1), shipped=softmax),
    "softmax_mean_shift": Probe(lambda x: probabilities(x, shift="mean"), lambda x: x.softmax(-1), shipped=softmax),
    "softmax_live_max": Probe(lambda x: probabilities(x, shift="max"), lambda x: x.softmax(-1), shipped=softmax),
    "half_mul": Probe(lambda x: co("mul", x, c(.5)), lambda x: x / 2, shipped=half, also_first_step=True),
    "half_div": Probe(lambda x: co("div", x, c(2)), lambda x: x / 2, shipped=half),
    "half_left": Probe(lambda x: co("mul", c(.5), x), lambda x: x / 2, shipped=half),
    "gelu_tanh_hand": Probe(gelu, lambda x: F.gelu(x, approximate="tanh"), shipped=act("gelu_tanh")),
    "silu_gate": Probe(lambda x: co("mul", co("sigmoid", x), x), F.silu, shipped=act("silu")),
    "abs_twice": Probe(lambda x: co("abs", co("abs", x)), torch.abs, shipped=act("abs")),
    "silu_tanh": Probe(lambda x: co("mul", x, sigmoid(x)), F.silu, shipped=act("silu")),
    "sigmoid_tanh": Probe(sigmoid, torch.sigmoid, shipped=act("sigmoid")),
    "abs_max": Probe(lambda x: co("max", x, co("neg", x)), torch.abs, shipped=act("abs")),
    "abs_relu": Probe(lambda x: co("add", co("relu", x), co("relu", co("neg", x))), torch.abs, shipped=act("abs")),
    "residual_ab": Probe(lambda a, b: co("add", a, b), torch.add, "branches", residual),
    "residual_ba": Probe(lambda a, b: co("add", b, a), torch.add, "branches", residual),
    # The graph stores the transpose of the user's (in, out) operand.
    "linear_transpose": Probe(lambda x: matrix(x, transpose=True), lambda x, stored: x @ stored.mT, shipped=linear),
    "linear_weight_first": Probe(lambda x: matrix(x, first=True), F.linear, shipped=linear),
    "scores_ein": Probe(scores, dot, "scores", contract),
    "scores_reduce": Probe(lambda q, k: red("sum", q.labels[-1:], co("mul", q, k)), dot, "scores", contract),
}


def temp_hand(x):
    f = x.labels[-1:]
    shifted = co("sub", x, t.Stop(red("max", f, x)))
    return probabilities(co("div", shifted, c(2)))


def temperature_variant(x, form):
    axis = x.labels[-1]
    z = t.co("sub", x, t.Stop(t.red("max", (axis,), x)))
    two = t.Const((), 2.)
    if form == "extra exp":
        two = t.co("exp", t.co("log", two))
    if form == "inner simplex":
        two = t.co("mul", two, t.red("sum", (axis,), t.softmax(x, axis)))
    scaled = t.co("mul", t.Const((), .5), z) if form == "reordered" else t.co("div", z, two)
    return t.softmax(scaled, axis)


def powermean4(x):
    m4 = red("mean", x.labels[2:], co("sq", co("sq", x)))
    return co("div", x, co("sqrt", co("sqrt", co("add", m4, c(1e-6)))))


def lerp(x):
    a = t.Param(x.labels[-1:])
    return co("add", co("mul", x, co("sub", c(1), a)), co("mul", a, co("tanh", x)))


def cumsum(x):
    return t.recurrence((x,), (t.B, *x.labels[2:]), x.labels, Mono(),
                        lambda s, xi: (co("add", s, xi), co("add", s, xi)), "cumsum")


def attention(q, k, v):
    gate = co("sigmoid", co("mul", scores(q, k), c(.25)))
    return t.ein(q.labels, gate, v)


def score_gate(g, q, k, v):
    scores = g.scale(g.contract(q, k, q.dims, "products"), Mono(), "score", base_factor=.25)
    return g.attend(g.act(scores, "sigmoid", "weights"), v, "probe")


def half_softmax(g, x):
    return softmax(g, g.scale(x, Mono(), "temp", base_factor=.5))


def temperature(x):
    return (x / 2).softmax(-1)


NOVEL = {
    "softmax_bias": Probe(lambda x: t.softmax(co("add", x, t.Param(x.labels[-1:])), x.labels[-1]),
                          lambda x, b: (x + b).softmax(-1),
                          shipped=lambda g, x: softmax(g, g.bias(x, "probe_0", zero_init=True))),
    "rms_two_axes": Probe(norm, rms_fn, "split", shipped=rms),
    "softmax_temp": Probe(lambda x: t.softmax(co("div", x, c(2)), x.labels[-1]), temperature, shipped=half_softmax),
    "softmax_temp_hand": Probe(temp_hand, temperature, shipped=half_softmax),
    "powermean4": Probe(powermean4, lambda x: x / (x.pow(4).mean(-1, True) + 1e-6).pow(.25)),
    "glu_tanh": Probe(lambda a, b: co("mul", a, co("tanh", b)), lambda a, b: a * b.tanh(), "branches",
                      shipped=lambda g, a, b: g.mul(a, g.act(b, "tanh", "right"), "probe")),
    "swish_hand": Probe(lambda x: co("mul", x, co("sigmoid", x)), F.silu, shipped=act("silu")),
    "scaled_residual": Probe(lambda x: co("add", x, co("mul", t.Param(x.labels[-1:]), co("tanh", x))),
                             lambda x, a: x + a * x.tanh()),
    "lerp_rewritten": Probe(lerp, lambda x, a: torch.lerp(x, x.tanh(), a),
                            shipped=lambda g, x: g.lerp(x, g.act(x, "tanh", "target"), "probe", "probe", x.dims)),
    "transposed_weight": Probe(matrix, F.linear, shipped=linear),
    "cumsum_mixer": Probe(cumsum, lambda x: x.cumsum(1), shipped=lambda g, x: g.scan(x, "probe", "sum", 1)),
    "sigmoid_attention": Probe(attention, lambda q, k, v: (dot(q, k) / 4).sigmoid() @ v, "qkv",
                               shipped=score_gate),
    "learned_temperature": Probe(lambda x: t.softmax(co("mul", x, t.Param((), start=t.Start.ONES)), x.labels[-1]),
                                 lambda x, a: (x * a).softmax(-1),
                                 shipped=lambda g, x: softmax(g, g.gain(x, "probe_0", ()))),
    "softmax_two_axes": Probe(lambda x: probabilities(x, axes=x.labels[1:]),
                              lambda x: x.flatten(1).softmax(-1).view_as(x)),
    "gated_residual": Probe(lambda a, b: co("add", a, co("mul", co("sigmoid", a), b)),
                            lambda a, b: a + a.sigmoid() * b, "branches",
                            shipped=lambda g, a, b: g.add(a, g.mul(g.act(a, "sigmoid", "gate"), b, "change"), "probe")),
    "rms_pool": Probe(lambda x: co("sqrt", red("mean", (t.P,), co("sq", x))),
                      lambda x: x.square().mean(1).sqrt()),
    "softsign": Probe(lambda x: co("div", x, co("add", co("abs", x), c(1))), F.softsign),
    "sine_skip": Probe(lambda x: co("add", x, co("sin", x)), lambda x: x + x.sin(),
                       shipped=lambda g, x: g.add(x, g.act(x, "sin", "change"), "probe")),
    "smooth_clip": Probe(lambda x: co("tanh", co("silu", x)), lambda x: F.silu(x).tanh(),
                         shipped=lambda g, x: g.act(g.act(x, "silu", "probe_0"), "tanh", "probe")),
    "phase_gate": Probe(lambda x: co("sigmoid", co("sin", x)), lambda x: x.sin().sigmoid(),
                        shipped=lambda g, x: g.act(g.act(x, "sin", "probe_0"), "sigmoid", "probe")),
    "parallel_act": Probe(lambda a, b: co("add", co("gelu", a), co("tanh", b)),
                          lambda a, b: F.gelu(a) + b.tanh(), "branches",
                          shipped=lambda g, a, b: g.add(g.act(a, "gelu", "left"), g.act(b, "tanh", "right"), "probe")),
    "softmax_capped": Probe(lambda x: t.softmax(co("tanh", x), x.labels[-1]),
                            lambda x: x.tanh().softmax(-1),
                            shipped=lambda g, x: softmax(g, g.act(x, "tanh", "probe_0"))),
    "mean_abs_norm": Probe(lambda x: co("div", x, co("add", red("mean", x.labels[2:], co("abs", x)), c(1e-6))),
                           lambda x: x / (x.abs().mean(-1, True) + 1e-6)),
}


TEMPERATURE_VARIANTS = {
    "temp_extra_exp": Probe(lambda x: temperature_variant(x, "extra exp"), temperature,
                            shipped=half_softmax),
    "temp_inner_simplex": Probe(lambda x: temperature_variant(x, "inner simplex"), temperature,
                                shipped=half_softmax),
    "temp_reordered": Probe(lambda x: temperature_variant(x, "reordered"), temperature,
                            shipped=half_softmax),
}


# One equivalence class: x + (sum of x over d), the sum spelled over copies of x and zeros (a copy-sum calculus: copies
# are fully correlated, so m of them scale the sum by m; zeros add nothing but widen the summed axis).
DOUBLE, TRIPLE, COPY = Dim("d2", Mono.of(width=1), 32), Dim("d3", Mono.of(width=1), 48), Dim("copy", Mono(), 2)
COPY_DIMS = DOUBLE, TRIPLE, COPY


def plus_sum(x, y=None, *, doubled=False):
    """x + (sum of y, default x, over its last feature; doubled: s + s), broadcast back over x's."""
    y = x if y is None else y
    s = red("sum", y.labels[-1:], y)
    d = x.labels[-1]
    return co("add", x, t.move(x.labels, t.Bc(d, d.dim), co("add", s, s) if doubled else s))


def joined(dim, *parts):
    """The parts concatenated along ``dim``, each port read under its own part label."""
    j = t.feature(dim, ":joined")
    ports = [t.Input((*p.labels[:-1], t.feature(p.labels[-1].dim, f":part{i}")), p.index) if isinstance(p, t.Input)
             else p for i, p in enumerate(parts)]
    return t.move((*parts[0].labels[:-1], j), t.Cat(j, tuple(p.labels[-1] for p in ports)), *ports)


def zeros(x):
    return t.Const(x.labels, 0., like=x)


def copies(x, first=False):
    k = t.feature(COPY, ":copy")
    return t.move((*x.labels[:-1], k, x.labels[-1]) if first else (*x.labels, k), t.Bc(k, COPY), x), k


def regrouped(x, first=False):
    """Two copies of each feature laid out as one dim: interleaved (repeat_interleave), or tiled (repeat)."""
    y, k = copies(x, first)
    j = t.feature(DOUBLE, ":joined")
    return t.move((*x.labels[:-1], j), t.Radix((k, x.labels[-1]) if first else (x.labels[-1], k), (j,), (DOUBLE,)), y)


def stacked(x):
    """x + the sum of a stack of two copies of x over both its axes."""
    y, k = copies(x)
    d = x.labels[-1]
    return co("add", x, t.move(x.labels, t.Bc(d, d.dim), red("sum", (d, k), y)))


def summed(doubled):
    """The class's reference: the sum spelled directly."""
    def build(g, x):
        port = t.Input((t.B, t.P, *t.features(x.dims)), 0)
        return g.define(t.Defn(plus_sum(port, doubled=doubled)), (x,), "probe")
    return build


def once(x):
    return x + x.sum(-1, keepdim=True)


def twice(x):
    return x + 2 * x.sum(-1, keepdim=True)


COPY_SUMS = {
    "sum_pad": Probe(lambda x: plus_sum(x, joined(DOUBLE, x, zeros(x))), once, "copies", summed(False)),
    "sum_pad_left": Probe(lambda x: plus_sum(x, joined(DOUBLE, zeros(x), x)), once, "copies", summed(False)),
    "sum_pad_both": Probe(lambda x: plus_sum(x, joined(TRIPLE, zeros(x), x, zeros(x))), once, "copies", summed(False)),
    "sum_cat": Probe(lambda x: plus_sum(x, joined(DOUBLE, x, x)), twice, "copies", summed(True)),
    "sum_half_cat": Probe(lambda x: plus_sum(x, co("mul", joined(DOUBLE, x, x), c(.5))), once, "copies", summed(False)),
    "sum_stack": Probe(stacked, twice, "copies", summed(True)),
    "sum_interleave": Probe(lambda x: plus_sum(x, regrouped(x)), twice, "copies", summed(True)),
    "sum_tile": Probe(lambda x: plus_sum(x, regrouped(x, first=True)), twice, "copies", summed(True)),
}
