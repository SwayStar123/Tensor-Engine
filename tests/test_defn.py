"""A primitive's term (`Primitive.defn`) against its kernel: the term interpreted (`defn.run.interpret`) gives the
output its `executes_as` kernel does, on every op of a kind with a term in `defn_corpus`'s graphs, at float64
(rounding of a different summation order only: 1e-12 of the output's scale)."""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from tensor_engine.defn.run import interpret
from tensor_engine.primitives import of
from tests.defn_corpus import corpus, graph
from tests.lipschitz_harness import build

KINDS = ("act", "attend", "delta_rule", "linear", "norm", "route")


@pytest.mark.parametrize("make,base,inputs", [pytest.param(*case, id=name) for name, case in corpus(KINDS).items()])
def test_term_runs_as_its_kernel(make, base, inputs):
    g = graph(make)
    own = {name: dim.base_size for name, dim in g.dims.items() if dim.base_size is not None}
    model = build(g, base=own if base is None else base)
    model.tape = []
    torch.manual_seed(1)
    model(None, inputs=inputs(model))
    checked = 0
    for op, layer, xs, out in model.tape:
        defn = of(op).defn(op)
        if defn is None:
            continue
        w = None if op.param is None else model.used_parameter(op, layer)
        ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
        y = interpret(defn, op, xs, w, ctx)
        torch.testing.assert_close(y, out, rtol=0, atol=1e-12 * max(out.abs().max().item(), 1.0),
                                   msg=lambda m, op=op: f"{op.kind} {op.output.name}: {m}")
        checked += 1
    assert checked, "the model ran no op of a kind with a term"


def test_linearisation_and_pullback():
    """A repeated gather, detached masks, a reduction and a weighted scan exercise both directions of AD."""
    from types import SimpleNamespace
    from tensor_engine.defn import diff, term as t

    b, p = t.B, t.P
    f = t.Label("f", t.FEATURE)
    x = t.Input((b, p, f), 0)
    w = t.Param((f,))
    y = t.move(x.labels, t.Gat(f, f, (0, 1, 0)), x)
    mask = t.Sel(x.labels, y, f, None, lambda ctx: 2)
    a = t.co("mul", t.co("tanh", y), mask)
    z = t.co("sub", a, t.Stop(t.red("max", (f,), a)))
    z = t.co("div", z, t.co("add", t.red("mean", (f,), t.co("sq", z)), t.Const((), 1.)))

    def step(state, slot):
        next_state = t.co("add", t.co("tanh", state), slot)
        return next_state, t.ein((b,), slot, next_state)

    inp = t.co("mul", z, w)
    scan = t.recurrence((inp,), (b, f), (b, p), None, step, "memory", None)
    d = t.Defn(t.Fold(scan.labels, scan, scan, None), None)
    ctx = SimpleNamespace(dtype=torch.float64)
    gen = torch.Generator().manual_seed(23)

    def draw(*shape):
        return torch.randn(*shape, generator=gen, dtype=ctx.dtype)

    def run(out, u, v):
        return interpret(replace(d, out=out), None, [u], v, ctx)

    args = (draw(2, 4, 3).requires_grad_(), draw(3).requires_grad_())
    g = draw(2, 4)
    adj = diff.adjoint(d, t.Buf(scan.labels, lambda ctx: g))
    expected = torch.autograd.grad(run(d.out, *args), args, g)
    for i, leaf, x0, grad in zip((0, None), (x, w), args, expected):
        torch.testing.assert_close(run(adj[i], *args), grad, rtol=0, atol=1e-12)
        seed = draw(*x0.shape)
        direction = tuple(seed if x0 is v else torch.zeros_like(v) for v in args)
        _, dy = torch.autograd.functional.jvp(lambda u, v: run(d.out, u, v), args, direction)
        tangent = diff.tangent(d, i, t.Buf(leaf.labels, lambda ctx: seed))
        torch.testing.assert_close(run(tangent, *args), dy, rtol=0, atol=1e-12)
