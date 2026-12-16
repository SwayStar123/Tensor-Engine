"""The term's flip parity (`defn.parity`, decided in `Core/Flip.lean`) against the executed kernel: on the ops of a few
`defn_corpus` graphs, flipping the sign of one input or of the parameter changes the kernel's output exactly as the
core's answer for that key says (odd: negated, even: unchanged). The boundary between the core's instruction laws and
the torch kernels; the decision procedure itself is proved (`Flip.output_sound`)."""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from tensor_engine import core
from tensor_engine.graph import DENSE, Graph
from tensor_engine.defn import parity
from tensor_engine.provenance import Parity
from tensor_engine.primitives import of
from tests.defn_corpus import corpus, graph
from tests.lipschitz_harness import build
from tests.test_defn import KINDS

pytestmark = pytest.mark.skipif(not core.available(), reason="the verified core is not built")
CASES = ("transformer", "deep", "moe", "coordinatewise", "tables", "delta_rule_channel_True_True", "conformance_zero")


def _answer(op, defn, flipped, w):
    """The core's parity of the output under flipping slot ``flipped`` (an input index, or len(inputs): the
    parameter), every other slot fixed."""
    xs = [Parity.of({"k": -1}) if i == flipped else Parity() for i in range(len(op.inputs))]
    p = None if w is None else Parity.of({"k": -1}) if flipped == len(op.inputs) else Parity()
    return parity.init_parity(op, defn, xs, p).get("k")


@pytest.mark.parametrize("name", CASES)
def test_a_flipped_slot_moves_the_kernel_as_the_core_says(name):
    make, base, inputs = corpus(KINDS)[name]
    g = graph(make)
    own = {n: dim.base_size for n, dim in g.dims.items() if dim.base_size is not None}
    model = build(g, base=own if base is None else base)
    model.tape = []
    torch.manual_seed(1)
    model(None, inputs=inputs(model))
    claims = 0
    for op, layer, xs, out in model.tape:
        defn = of(op).defn(op)
        if defn is None:
            continue
        w = None if op.param is None else model.used_parameter(op, layer)
        ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
        for slot in range(len(op.inputs) + (w is not None)):
            if slot < len(xs) and not xs[slot].is_floating_point():
                continue                        # lookup ids: no sign to flip
            answer = _answer(op, defn, slot, w)
            if answer == 0:
                continue
            flipped = [-x if i == slot else x for i, x in enumerate(xs)]
            state = torch.get_rng_state()
            y = defn.executes_as(xs, w, ctx)
            torch.set_rng_state(state)          # the same draws
            moved = defn.executes_as(flipped, -w if slot == len(xs) else w, ctx)
            expected = -y if answer == -1 else y
            torch.testing.assert_close(moved, expected, rtol=0, atol=1e-12 * max(y.abs().max().item(), 1.0),
                                       msg=lambda m, op=op, slot=slot: f"{op.kind} {op.output.name} slot {slot}: {m}")
            claims += 1
    assert claims, "the core claimed no parity on the graph's ops"


def test_a_broadcast_free_draw_leaves_an_own_values_key_mixed():
    """y = x + b, b a free draw broadcast over the examples and positions: an own-values key flips x at one entry, but
    b's flip moves every y it is broadcast to (E[y_i y_j] = Var(b) != 0), so x~ is mixed and a sum over the positions
    is read coherent (`provenance.correlated`); x's whole flip together with b's is a symmetry (odd)."""
    g = Graph()
    op = g.bias(g.input("x", g.dim("d", width=1), encoding=DENSE), "b", zero_init=False).producer
    got = parity.init_parity(op, of(op).defn(op), [Parity.of({"x": -1, "x~": -1})], parity.FREE)
    assert got == {"x": -1, "x~": 0}
