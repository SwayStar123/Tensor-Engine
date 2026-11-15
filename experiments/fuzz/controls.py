"""Negative controls of the under-statement fuzzer: engine under-statements found by hand, as bugs it must find.

Each `Control` names the commits fixing it and a `plant` re-introducing it on the current engine (the pre-fix code of
the one function, restored on exit, as `mutants.planted`); ``plant`` None: the bug is live on master, which is then
the control. ``witness`` is a minimal recipe showing it, for checking the plant only: the fuzzer must find the bug from
random generation, never from it. ``shows`` is the (quantity, name) whose executed slope along ``axis`` exceeds the
derivation's on the witness (None: no measured exponent shows the bug); ``needs`` is what random generation must reach.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass

from tensor_engine import Mono, measurable, provenance
from tensor_engine.primitives import contract
from tensor_engine.primitives.base import unknown_value

from . import gate
from .graphs import _P, OPTIMIZERS, Recipe, _Writer, build, measure_kwargs

LOOKS = (8,)        # the witnesses' seeds: each under-statement is several half-widths outside the band at 8


@dataclass(frozen=True)
class Control:
    name: str
    fixed_by: tuple[str, ...]
    plant: Callable[[], AbstractContextManager] | None
    witness: Recipe | None
    optimizer: str
    axis: str
    shows: tuple[str, str] | None
    needs: str


@contextmanager
def _replaced(owner, attr: str, value):
    original = getattr(owner, attr)
    setattr(owner, attr, value)
    try:
        yield
    finally:
        setattr(owner, attr, original)


def witness_slopes(control: Control, planted: bool = True, looks=LOOKS) -> list[gate.SlopeStat]:
    """`gate.slopes` of the witness along the control's axis, under its plant if ``planted``."""
    def measure():
        return gate.slopes(lambda: build(control.witness), OPTIMIZERS[control.optimizer], control.axis,
                           ratios=gate.extended((1, 2, 4)), looks=looks, **measure_kwargs(control.witness))
    if planted and control.plant is not None:
        with control.plant():
            return measure()
    return measure()


def _recipe(write, **settings) -> Recipe:
    w = _Writer(random.Random(0))
    write(w)
    return Recipe(tuple(w.dims), tuple(w.steps), depth=tuple(w.depth), **{"batch": 4, "seq_len": 2, **settings})


# ----- 1. a copy axis read as a CLT sum (#230, #239) -----------------------------------------------------------------

def _no_copy_axes():
    """Pre-#230 `Linear.lineage`: one weight applied along an axis of its input reads distinct entries along it."""
    return _replaced(provenance, "correlated_along", lambda t, axis, out: False)


def _copy_axis(w):
    """summed[b] = sum_c W u_c, u_c = W_in embed copied along c: C W u, coherent."""
    vocab, d = w.dim("vocab", 16), w.dim("d", 8)
    a, b, c = (w.dim(n, 8, width=1) for n in "abc")
    u = w("expand", w("linear", w("linear", w("input", "tokens", (vocab,), "one_hot"), d, "embed"), a, "W_in"),
          (c, a), "u", new=(0,))
    rows = w("linear", u, b, "W", over=(a,))
    w("loss", w("linear", w("feature_reduce", rows, (c,), (b,), "summed", "sum", (2,), False), vocab, "head"))


# ----- 2. a summed axis read as the first axis holding its dim (465006fc2, fdad9b5d2) --------------------------------

def _second_axis_copies(w):
    """s[i] = mean_j h[i, j], h[i, j] = (W x)_i copied along j: coherent; read along i (the first n), a CLT mean."""
    n = w.dim("n", 8, width=1)
    h = w("expand", w("linear", w("input", "x", (w.dim("in", 8, exact=True),), "dense"), n, "W"), (n, n), "h",
          new=(1,))
    w("loss", w("feature_reduce", h, (n,), (n,), "s", "mean", (3,), False))


# ----- 3. a data mean of a non-odd map read as a CLT sum (#242) ------------------------------------------------------

def _data_means_odd(t, out):
    """Pre-#242 `provenance.mean_sources`: a graph input's entries never share a mean."""
    read = sorted(out.lineage[t.name].keys() - out.inputs)
    return read if read and not provenance.zero_mean(t.name, out) else []


def _no_data_means():
    return _replaced(provenance, "mean_sources", _data_means_odd)


def _relu_data_mean(w):
    """summed[b] = mean_c relu(x[c, b]) of dense data: E relu(x), Theta(1)."""
    b, c = w.dim("b", 4), w.dim("c", 8, width=1)
    y = w("act", w("input", "x", (c, b), "dense"), "relu", "y")
    w("loss", w("linear", w("feature_reduce", y, (c,), (b,), "summed", "mean", (2,), False), w.dim("o", 4), "head"))


# ----- 4. the product law derived for a depth-tied key (a0da38c79, on master as #210) -------------------------------

def _own_weights_apart(facts, op) -> bool:
    """Pre-a0da38c79 `contract._distinct_sources`: own weights distinct and independent of their own inputs only."""
    sides = [{id(u): u for u in contract._producers(t)} for t in op.inputs]
    common = sides[0].keys() & sides[1].keys()
    own = [[u for key, u in side.items() if key not in common and u.param is not None and unknown_value(u) is not None]
           for side in sides]
    names = [{u.param.name for u in ops} for ops in own]
    return not names[0] & names[1] and all(measurable.independent_of_weight(facts, u) for ops in own for u in ops)


def _product_law_for_tied_keys():
    return _replaced(contract, "_distinct_sources", _own_weights_apart)


def _tied_key(w):
    """score = Wq ln(h) . Wk x, the layer writing Wwrite Wk x into the stream h, all tied over depth."""
    d, k = w.dim("d", 8, width=1), w.dim("k", 8, width=1)
    x = w("input", "x", (d,), "dense")
    h = w("stream", w("linear", x, d, "embed"), "stream", Mono.of(depth=1))
    w.depth.append(("stream", 2))
    keys = w("linear", x, k, "Wk")
    ln = w("norm", h, "ln")
    q = w("linear", ln, k, "Wq")
    write = w("linear", keys, d, "Wwrite")
    out = w("residual", h, write, "res", scale=None)
    w("loss", w("linear", w("norm", out, "lnf"), d, "head"))
    w("loss", w("contract", q, keys, k, "score", scale=None))
    w("tie_depth", *(_P(v.index) for v in (keys, q, write, ln)))


CONTROLS = (
    Control("copy_axis_clt", ("eed5e3a (#230)", "e6fe6f7 (#239)"), _no_copy_axes, _recipe(_copy_axis), "adam",
            "width", ("forward", "summed"),
            "a growing copy axis (expand new=(0,), a stream copy) of a correlated input, a linear applied along it "
            "(over= the other axes), then a reduction over the copy axis (feature_reduce, mix, contract); #239: a "
            "bias broadcast along it, an rms norm over a fixed head of copies, a contract over copies"),
    # found building these: dW = sum_c g_c u_c^T = C g u^T, rows' gradient and u both copies along c
    Control("copy_axis_gradient", (), None, _recipe(_copy_axis), "adam", "width", ("param", "W"),
            "as copy_axis_clt, read at the gradient of the weight applied along the copy axis"),
    Control("first_matching_axis", ("465006fc2", "fdad9b5d2 (unmerged: origin/cl-114a-p39)"), None,
            _recipe(_second_axis_copies), "adam", "width", ("forward", "s"),
            "a tensor holding one growing dim on two axes (expand new=(1,), linear to (n, n), a transposing reshape) "
            "whose sources repeat along the second only, summed over that axis by feature_reduce, mix (over=(n, n)), "
            "contract or feature_softmax"),
    Control("data_mean_clt", ("47efec7 (#242)",), _no_data_means, _recipe(_relu_data_mean), "adam", "width",
            ("forward", "summed"),
            "a dense data input with a growing feature axis, a non-odd map of it (relu, x * x, relu after a bias) and "
            "a feature_reduce over that axis; the position-axis mean of relu(data) is live on master but no "
            "measurable graph reaches it (a growing position_reduce refuses any trainable parameter near it)"),
    Control("product_law_tied_key", ("a0da38c79", "4293dddd7 (#210)"), _product_law_for_tied_keys,
            _recipe(_tied_key, batch=4, seq_len=4), "adam", "width", None,
            "only CONTRACT_FORWARD_PRODUCT_LAW's derived-or-stated status moves: no exponent, rendered rule or "
            "limit constant (a finite-width excess of E[score^2])"),
    Control("tp_pruned_order", ("436876775", "82fb171a6 (unmerged: origin/cl-tp-pruned-order)"), None, None, "adam",
            "width", None,
            "the TP limit calculator (`tp`), not the derivation: a sum (add, bilinear, smooth map) of two paths "
            "equal through the kept window (WINDOW = 1 order below the lead) whose difference lies in a pruned "
            "order is decided an exact zero; needs TP orders (`tp.compare.tp_orders`) compared with executed slopes"),
)
