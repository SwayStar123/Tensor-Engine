"""The structural interpreter (`structural`): its zeros are exact at fresh generic points, its witnesses refuse
cancellations, and the definitions it cannot read as functions are refused."""
import pytest
import torch
import torch.nn.functional as F

from tensor_engine import structural, torch_ops
from tensor_engine.primitives.keymask import keymask
from tensor_engine.primitives.softmax import causal_softmax


def _point(shape, fixed, seed):
    return structural.generic(shape, fixed, seed)[0].requires_grad_()


def _zeros_hold(fn, specs, demanded, points=8, same=lambda i, j: False):
    """Every gradient entry `gradients` proves zero is an exact 0.0 at fresh generic points (the leaves' fixed entries
    held, the cotangent fixed at 0 off ``demanded``)."""
    ins, w = structural.gradients(fn, specs, None, demanded, same)
    for seed in range(points):
        xs = [_point(shape, fixed, 7919 * (seed + 1) + (0 if same(0, k) else k)) for k, (shape, fixed) in enumerate(specs)]
        out = fn(xs, None)
        g = torch.randn(out.shape, dtype=torch.float64) * demanded
        grads = torch.autograd.grad(out, xs, g, allow_unused=True)
        for grad, verdict in zip(grads, ins):
            if grad is not None:
                assert (grad[verdict.zero] == 0).all()
    return ins


def _with_zeros(shape, where):
    fixed = torch.full(shape, float("nan"), dtype=torch.float64)
    fixed[where] = 0.0
    return fixed


CASES = {   # one per table class; each has a proved zero to check
    "multilinear": (lambda xs, w: xs[0] @ xs[1], [((3, 4), _with_zeros((3, 4), (slice(None), 1))), ((4, 2), None)]),
    "transport": (lambda xs, w: torch.cat([xs[0].t(), xs[1]]).tril().sum(0), [((3, 2), None), ((2, 3), None)]),
    "varying index": (lambda xs, w: xs[1].gather(0, xs[0].topk(1, 0).indices), [((4, 3), None),
                                                                                 ((4, 3), _with_zeros((4, 3), 0))]),
    "division": (lambda xs, w: xs[0] / xs[1].exp(), [((5,), _with_zeros((5,), slice(0, 2))), ((5,), None)]),
    "pointwise VJP": (lambda xs, w: F.relu(xs[0]) * xs[1], [((4,), _with_zeros((4,), 0)), ((4,), None)]),
    "softmax": (lambda xs, w: causal_softmax(xs[0]), [((1, 4, 4), None)]),
    "max pool": (lambda xs, w: F.max_pool2d(xs[0], 2), [((1, 1, 4, 4), None)]),
    "cumprod": (lambda xs, w: xs[0].cumprod(0) * xs[1], [((5,), _with_zeros((5,), 2)), ((5,), None)]),
    "where": (lambda xs, w: torch.where(torch.arange(4) > 1, xs[0], 0.0), [((4,), None)]),
}


@pytest.mark.parametrize("name", CASES)
def test_proved_zeros_are_exact_at_fresh_points(name):
    fn, specs = CASES[name]
    out = fn([structural.generic(s, f, 0)[0] for s, f in specs], None)
    demanded = torch.zeros(out.shape, dtype=torch.bool)
    demanded.view(-1)[-1] = True
    ins = _zeros_hold(fn, specs, demanded)
    assert any(v.zero.any() for v in ins), "the case proves no zero: it tests nothing"


def _aliased_write(xs, w):
    a = xs[0] * 1
    kept = a.clone()
    a[:2].add_(xs[0][:2] * 3)       # a write through a view: `a` is no longer a copy of `kept`
    return a - kept


NAN = float("nan")
HARD = {    # each once read unsound or crashed: their zeros must hold, and they must run
    "topk first value": (lambda xs, w: xs[0].topk(2, 1).values[:, :1], [((2, 4), torch.tensor([[NAN] * 3 + [-1.5]] * 2,
                                                                                                dtype=torch.float64))]),
    "sorted first value": (lambda xs, w: xs[0].sort(1).values[:, :1], [((2, 4), None)]),
    "scatter at a varying index": (lambda xs, w: torch.zeros(4, 3, dtype=torch.float64).scatter(
        0, xs[1].argmax(1)[:, None].expand(5, 3), xs[0]), [((5, 3), None), ((5, 4), None)]),
    "sub with alpha": (lambda xs, w: torch.sub(xs[0], xs[0], alpha=2), [((3,), None)]),
    "write through a view": (_aliased_write, [((3,), None)]),
    "difference of equal inputs": (lambda xs, w: (xs[1] - xs[0]) * xs[0], [((3,), None), ((3,), None)]),
    "vector norm over a dim": (lambda xs, w: torch.linalg.vector_norm(xs[0], 2, 1), [((2, 5), None)]),
    "kthvalue": (lambda xs, w: torch.kthvalue(xs[0], 2, 1).values, [((2, 5), None)]),
    "max over a dim": (lambda xs, w: xs[0].max(1).values, [((2, 5), None)]),
    "var over a dim": (lambda xs, w: torch.var(xs[0], 1, keepdim=False), [((2, 5), None)]),
}


@pytest.mark.parametrize("name", HARD)
def test_no_unsound_zero(name):
    fn, specs = HARD[name]
    out = fn([structural.generic(s, f, 0)[0] for s, f in specs], None)
    demanded = torch.zeros(out.shape, dtype=torch.bool)
    demanded.view(-1)[0] = True
    # inputs that are one tensor: (x - x) x is constant on their region, yet each moves it alone
    same = (lambda i, j: True) if name == "difference of equal inputs" else (lambda i, j: False)
    _zeros_hold(fn, specs, demanded, points=40, same=same)


def test_an_exact_copy_cancels_and_an_algebraic_cancellation_stays_open():
    # one routed member normalised: s / sum(s) divides a value by its exact copy (a sum over one entry), the constant 1,
    # so the scores get no gradient; two members do get one
    routed = lambda k: structural.gradients(lambda xs, w: torch_ops.route(xs[0], xs[1], k=k),
                                            [((3, 4), None), ((3, 4, 2), None)], None, torch.ones(3, 2, dtype=torch.bool))
    assert routed(1)[0][0].zero.all() and routed(2)[0][0].nonzero.any()
    # a softmax ignores a shift of its row: zero by algebra, not structure, and its rounding residue is no witness
    (_, shift), _ = structural.gradients(lambda xs, w: torch.softmax(xs[0] + xs[1], -1), [((5,), None), ((1,), None)],
                                         None, torch.ones(5, dtype=torch.bool))
    assert shift.open.all()


def test_equal_operands_share_a_value_number():
    spec = ((2, 4), None)
    run = lambda xs, w: torch_ops.interpolated(xs[0], xs[1], w)
    _, step = structural.gradients(run, [spec, spec], ((4,), None), torch.ones(2, 4, dtype=torch.bool),
                                   same=lambda i, j: True)
    _, moved = structural.gradients(run, [spec, spec], ((4,), None), torch.ones(2, 4, dtype=torch.bool))
    assert step.zero.all() and moved.nonzero.all()


def test_seeded_randomness_is_never_fixed():
    ins, _ = structural.gradients(lambda xs, w: xs[0] * (torch.rand(8) > 0.5), [((8,), None)], None,
                                  torch.ones(8, dtype=torch.bool))
    assert not ins[0].zero.any()


@pytest.mark.parametrize("fn", [lambda x: x * 2 if x.tolist()[0] > 0 else x, lambda x: x if torch.equal(x, x) else -x,
                                lambda x: x[x.nonzero(as_tuple=True)], lambda x: x * float(x.sum())])
def test_a_value_read_in_python_is_refused(fn):
    with pytest.raises(structural.ValueDependent):
        structural.gradients(lambda xs, w: fn(xs[0]), [((4,), None)], None, torch.ones(4, dtype=torch.bool))


def test_a_write_through_a_view_marks_the_storage_varying():
    def run(xs, w):
        buffer = torch.zeros(4, dtype=torch.float64)
        buffer[:2].copy_(xs[0])         # the write reaches `buffer` through a view
        return buffer * xs[1]
    ins, _ = structural.gradients(run, [((2,), None), ((4,), None)], None, torch.ones(4, dtype=torch.bool))
    assert ins[1].nonzero[:2].all()     # a missed write would prove them zero (and the witness would contradict it)


def test_a_selection_index_reads_every_candidate():
    # top-k keys of a selector: which keys pass is value dependent, so no score's gradient is proved zero
    ins, _ = structural.gradients(lambda xs, w: keymask(xs[0], "topk", count=2, selector=xs[1]),
                                  [((2, 5, 5), None), ((2, 5, 5), None)], None, torch.ones(2, 5, 5, dtype=torch.bool))
    assert ins[0].nonzero.all() and ins[1].zero.all()     # the selector gets no gradient through the selection
