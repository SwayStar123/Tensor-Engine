"""A primitive's term (`Primitive.defn`) against its kernel: the term interpreted (`defn.run.interpret`) gives the
output its `executes_as` kernel does, on every op of a kind with a term in `defn_corpus`'s graphs, at float64
(rounding of a different summation order only: 1e-12 of the output's scale)."""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from tensor_engine.defn.run import interpret
from tensor_engine.defn.term import Draw, walk
from tensor_engine.primitives import of
from tests.defn_corpus import corpus, graph
from tests.lipschitz_harness import build

from tensor_engine.primitives import KINDS


@pytest.mark.parametrize("make,base,inputs", [pytest.param(*case, id=name) for name, case in corpus(KINDS).items()])
def test_term_runs_as_its_kernel(make, base, inputs):
    g = graph(make)
    own = {name: dim.base_size for name, dim in g.dims.items() if dim.base_size is not None}
    model = build(g, base=own if base is None else base)
    model.tape = []
    torch.manual_seed(1)
    batch = inputs(model)
    state = torch.get_rng_state()
    model(None, inputs=batch)
    torch.set_rng_state(state)     # replay the same draws in tape order
    checked = 0
    for op, layer, xs, out in model.tape:
        defn = of(op).defn(op)
        if defn is None:
            continue
        w = None if op.param is None else model.used_parameter(op, layer)
        ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
        y = interpret(defn, op, xs, w, ctx)
        # Hidden scores are -inf and must match exactly, not set the tolerance for the visible entries.
        scale = out.masked_fill(out.isneginf(), 0).abs().max().item() if out.numel() else 0.0
        torch.testing.assert_close(y, out, rtol=0, atol=1e-12 * max(scale, 1.0),
                                   msg=lambda m, op=op: f"{op.kind} {op.output.name}: {m}")
        if any(isinstance(t, Draw) for t in walk(defn.out)):
            evaluation = replace(ctx, training=False)
            torch.testing.assert_close(interpret(defn, op, xs, w, evaluation), defn.executes_as(xs, w, evaluation),
                                       rtol=0, atol=0)
        checked += 1
    assert checked, "the model ran no op of a kind with a term"
