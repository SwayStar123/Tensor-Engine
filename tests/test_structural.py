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


def _zeros_hold(fn, specs, demanded, points=8, same=lambda i, j: False, param=None):
    """Every gradient entry `gradients` proves zero is an exact 0.0 at fresh generic points (the leaves' fixed entries
    held, the cotangent fixed at 0 off ``demanded``), the parameter's (``param``: its spec) included."""
    ins, w = structural.gradients(fn, specs, param, demanded, same)
    for seed in range(points):
        xs = [_point(shape, fixed, 7919 * (seed + 1) + (0 if same(0, k) else k))
              for k, (shape, fixed) in enumerate(specs)]
        p = None if param is None else _point(*param, 7919 * (seed + 1) + len(specs))
        out = fn(xs, p)
        g = torch.randn(out.shape, dtype=torch.float64) * demanded
        grads = torch.autograd.grad(out, [*xs, *([p] if p is not None else [])], g, allow_unused=True)
        for grad, verdict in zip(grads, [*ins, *([w] if w is not None else [])]):
            if grad is not None:
                assert (grad[verdict.zero] == 0).all()
    return ins if param is None else (ins, w)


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
    "index_add with a negative scale": (lambda xs, w: xs[0].index_add(0, torch.arange(4), xs[1], alpha=-1),
                                        [((4, 3), None), ((4, 3), None)]),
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


def test_a_parameter_gradient_is_derived():
    # x (3, 4) with feature 1 an exact zero, and w (4, 2) with entry (2, 0) an exact zero: row 1 of w gets no gradient,
    # and x's gradient keeps every entry (each reads a row of w with a varying entry)
    specs = [((3, 4), _with_zeros((3, 4), (slice(None), 1)))]
    ins, w = _zeros_hold(lambda xs, w: xs[0] @ w, specs, torch.ones(3, 2, dtype=torch.bool),
                         param=((4, 2), _with_zeros((4, 2), (2, 0))))
    assert w.zero[1].all() and w.nonzero[[0, 2, 3]].all() and ins[0].nonzero.all()


class _Doubled(torch.autograd.Function):
    """The identity whose backward doubles: autograd's gradient is not the forward's derivative."""
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return 2 * g


def _no_grad_view(xs, w):
    with torch.no_grad():
        view = xs[0].view(-1)
    return xs[0] - view


DETACHED = {    # each constant in value, yet autograd's gradient is nonzero everywhere
    "difference with its detached copy": lambda xs, w: xs[0] - xs[0].detach(),
    "ratio to its detached copy": lambda xs, w: xs[0] / xs[0].detach(),
    "difference with its data": lambda xs, w: xs[0] - xs[0].data,
    "difference with a view under no_grad": _no_grad_view,
    "custom function whose backward doubles": lambda xs, w: xs[0] - _Doubled.apply(xs[0]),
    "straight-through estimator": lambda xs, w: xs[0] + (xs[0].round() - xs[0]).detach(),
}


@pytest.mark.parametrize("name", DETACHED)
def test_autograd_gradient_not_the_forward_derivative_is_witnessed(name):
    ins = _zeros_hold(DETACHED[name], [((4,), None)], torch.ones(4, dtype=torch.bool))
    assert ins[0].nonzero.all()


def test_an_exact_copy_cancels_and_an_algebraic_cancellation_stays_open():
    # one routed member normalised: s / sum(s) divides a value by its exact copy (a sum over one entry), the constant 1,
    # so the scores' gradient is a cancelled zero (the executed backward leaves a residue), never a proved one; two
    # members do get one
    def routed(k):
        return structural.gradients(lambda xs, w: torch_ops.route(xs[0], xs[1], k=k),
                                    [((3, 4), None), ((3, 4, 2), None)], None, torch.ones(3, 2, dtype=torch.bool))
    one = routed(1)[0][0]
    assert one.cancelled.all() and not one.zero.any() and routed(2)[0][0].nonzero.any()
    # over eps plus the sum, one member's weight s / (s + eps) is no constant: a witnessed gradient eps / (s + eps)^2
    (kept, _), _ = structural.gradients(lambda xs, w: torch_ops.route(xs[0], xs[1], k=1, eps=0.5),
                                        [((3, 4), None), ((3, 4, 2), None)], None, torch.ones(3, 2, dtype=torch.bool))
    assert kept.nonzero.any() and not kept.cancelled.any()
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
    assert step.zero.all() and moved.nonzero.all()      # end - start of one tensor: 0 in floats


def test_seeded_randomness_is_never_fixed():
    ins, _ = structural.gradients(lambda xs, w: xs[0] * (torch.rand(8) > 0.5), [((8,), None)], None,
                                  torch.ones(8, dtype=torch.bool))
    assert not ins[0].zero.any()


@pytest.mark.parametrize("fn", [lambda x: x * 2 if x.tolist()[0] > 0 else x, lambda x: x if torch.equal(x, x) else -x,
                                lambda x: x[x.nonzero(as_tuple=True)], lambda x: x * float(x.sum()),
                                lambda x: x if "-" in repr(x) else -x])
def test_a_value_read_in_python_is_refused(fn):
    with pytest.raises(structural.Refused, match="varying"):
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


def test_the_witness_margin_sits_far_above_a_cancellation_residue():
    # the null: the executed gradient of an exact cancellation, a rounding residue (one routed member normalised, a
    # softmax's row shift), over the largest magnitude the computation reached, at probe sizes; a witness needs MARGIN
    worst = 0.0
    for seed in range(50):
        gen = torch.Generator().manual_seed(seed)
        s = torch.randn(64, 16, dtype=torch.float64, generator=gen).requires_grad_()
        v = torch.randn(64, 16, 8, dtype=torch.float64, generator=gen)
        out = torch_ops.route(s, v, k=1)
        g = torch.randn(out.shape, dtype=torch.float64, generator=gen)
        residue, = torch.autograd.grad(out, s, g)
        worst = max(worst, float(residue.abs().max()) / max(float(t.detach().abs().max()) for t in (s, v, out, g)))
        x = torch.randn(64, 32, dtype=torch.float64, generator=gen)
        shift = torch.zeros(64, 1, dtype=torch.float64, requires_grad=True)
        p = torch.softmax(x + shift, -1)
        g = torch.randn(p.shape, dtype=torch.float64, generator=gen)
        residue, = torch.autograd.grad(p, shift, g)
        worst = max(worst, float(residue.abs().max()) / max(float(t.detach().abs().max()) for t in (x, p, g)))
    assert 0 < worst < structural.MARGIN / 1e4


def _written_without_grad(write):
    def run(xs, w):
        y = xs[0] * 1
        with torch.no_grad():
            write(y)
        return y * xs[1]
    return run


@pytest.mark.parametrize("write", [lambda y: y.mul_(0), lambda y: y.fill_(0.0), lambda y: y.copy_(torch.zeros(4)),
                                   lambda y: y.masked_fill_(torch.arange(4) < 2, 0.0), lambda y: y.data.zero_(),
                                   lambda y: y.set_(torch.zeros(4, dtype=torch.float64)),
                                   lambda y: torch.mul(y, 0, out=y), lambda y: torch.zeros(4, out=y)],
                         ids=["mul_", "fill_", "copy_", "masked_fill_", "data zero_", "set_", "mul out=", "zeros out="])
def test_a_write_autograd_does_not_record_proves_no_zero(write):
    # the values become 0, but autograd's graph keeps y = x0, so x0's gradient is x1 g
    ins = _zeros_hold(_written_without_grad(write), [((4,), None), ((4,), None)], torch.ones(4, dtype=torch.bool))
    assert not ins[0].zero.any()


def test_an_as_strided_read_beyond_its_view_proves_no_zero():
    # the offset is the storage's, not the view's: entries 3, 4 of the storage, x's last and a zero (no replay on a mask)
    def run(xs, w):
        return torch.cat([xs[0], torch.zeros(2, dtype=torch.float64)])[:3].as_strided((2,), (1,), 2) * xs[1]
    ins = _zeros_hold(run, [((3,), None), ((2,), None)], torch.ones(2, dtype=torch.bool))
    assert ins[1].nonzero[0] and not ins[1].zero.any()


def test_a_nested_tensor_is_refused():
    with pytest.raises(structural.Refused, match="nested tensor"):
        structural.gradients(lambda xs, w: torch.nested.nested_tensor([xs[0], xs[1]]).to_padded_tensor(0.0),
                             [((2,), None), ((3,), None)], None, torch.ones(2, 3, dtype=torch.bool))


def test_an_out_write_makes_its_buffer_vary():
    # a zero buffer an ``out=`` write fills with x1 + 1: x0's gradient is that buffer, not the zeros it held
    def run(xs, w):
        buffer = torch.zeros(4, dtype=torch.float64)
        with torch.no_grad():
            torch.add(xs[1], 1, out=buffer)
        return xs[0] * buffer
    ins = _zeros_hold(run, [((4,), None), ((4,), None)], torch.ones(4, dtype=torch.bool))
    assert ins[0].nonzero.all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_a_low_precision_residue_is_no_witness(dtype):
    # a softmax ignores a shift of its row: computed in a coarser dtype, its residue is far above float64's rounding
    (_, shift), _ = structural.gradients(lambda xs, w: torch.softmax(xs[0].to(dtype) + xs[1].to(dtype), -1).double(),
                                         [((5,), None), ((1,), None)], None, torch.ones(5, dtype=torch.bool))
    assert shift.open.all()


def test_a_float32_gradient_is_still_witnessed():
    ins, _ = structural.gradients(lambda xs, w: (xs[0].float() * xs[1].float()).double(), [((3,), None), ((3,), None)],
                                  None, torch.ones(3, dtype=torch.bool))
    assert all(v.nonzero.all() for v in ins)


def test_a_tie_survives_an_expanded_index_flattened():
    # an index expanded (stride 0) then copied and flattened: the tie's map takes the same view
    def run(xs, w):
        index = xs[0].argmax(1, keepdim=True).expand(3, 2).reshape(6)
        return xs[1].reshape(-1)[:6] * index
    _zeros_hold(run, [((3, 4), None), ((3, 4), None)], torch.ones(6, dtype=torch.bool))


def _fixed_holds(fn, specs, points=6):
    """Every output entry the table calls fixed (one forward under the interpreter) keeps its value when the varying
    entries of the operands are redrawn."""
    ip = structural._Interpreter()
    leaves = []
    for k, (shape, fixed) in enumerate(specs):
        value, varies = structural.generic(shape, fixed, k)
        ip.set(value, varies)
        ip.name(value)
        leaves.append(value)
    with ip:
        out = fn(*leaves)
        fixed = ~ip.mask(out)
    for seed in range(1, points + 1):
        moved = fn(*[structural.generic(shape, f, 100 * seed + k)[0] for k, (shape, f) in enumerate(specs)])
        assert torch.equal(moved[fixed], out[fixed].detach())
    return fixed


def _mostly_zero(shape, keep):
    fixed = torch.zeros(shape, dtype=torch.float64)
    fixed.view(-1)[keep] = float("nan")
    return fixed


A, B = ((3, 4), _mostly_zero((3, 4), [0, 5])), ((4, 2), _mostly_zero((4, 2), [1, 2, 7]))   # row 2, columns 2, 3 fixed
TABLE = {   # one op per table entry kind, on operands with fixed zeros: every entry the rule calls fixed must hold
    "view": (lambda a: a.view(4, 3), [A]), "permute": (lambda a: a.t(), [A]), "cat": (lambda a: torch.cat([a, a]), [A]),
    "gather": (lambda a: a.gather(1, torch.tensor([[0], [2], [3]])), [A]), "sum": (lambda a: a.sum(1), [A]),
    "cumsum": (lambda a: a.cumsum(1), [A]), "pad": (lambda a: F.pad(a, (1, 1)), [A]),
    "flip": (lambda a: a.flip(0), [A]),
    "scatter_add": (lambda a: torch.zeros(3, 5, dtype=torch.float64).scatter_add(1, torch.tensor([[0, 1, 1, 4]] * 3),
                                                                                 a), [A]),
    "index_add": (lambda a: torch.zeros(4, 4, dtype=torch.float64).index_add(0, torch.tensor([3, 3, 0]), a,
                                                                             alpha=-2), [A]),
    "avg_pool": (lambda a: F.avg_pool1d(a[None], 2), [A]),
    "mm": (lambda a, b: a @ b, [A, B]), "mul": (lambda a: a * a.flip(1), [A]),
    "conv": (lambda a: F.conv1d(a[None], torch.ones(2, 3, 2, dtype=torch.float64)), [A]),
    "div": (lambda a: a / a.exp(), [A]), "where": (lambda a: torch.where(a.abs() > 9, a, 0.0), [A]),
    "masked_fill": (lambda a: a.masked_fill(torch.arange(4) < 2, 0.0), [A]),
    "relu": (lambda a: F.relu(a), [A]), "exp": (lambda a: a.exp(), [A]),
    "softmax": (lambda a: torch.softmax(a.masked_fill(torch.arange(4) > 0, float("-inf")), 1), [A]),
    "cumprod": (lambda a: a.cumprod(1), [A]), "amax": (lambda a: a.amax(1), [A]),
    "topk": (lambda a: a.topk(2, 1).values, [A]), "max_pool": (lambda a: F.max_pool1d(a[None], 2), [A]),
    "zeros_like": (lambda a: torch.zeros_like(a) * a.sum(), [A]),
}


@pytest.mark.parametrize("name", TABLE)
def test_every_entry_the_table_calls_fixed_keeps_its_value(name):
    fn, specs = TABLE[name]
    fixed = _fixed_holds(fn, specs)
    assert fixed.any(), "the op fixes no entry: it tests nothing"


def _assigned(xs, w):
    y = xs[0] * 1
    y.data = torch.zeros(4, dtype=torch.float64)
    return y * xs[1]


def _hooked(xs, w):
    copy = xs[0].clone()
    copy.register_hook(lambda g: 2 * g)
    return xs[0] - copy                 # constant 0 in value; autograd's gradient is -g


def _running_mean(xs, w):
    mean = torch.zeros(1, dtype=torch.float64)
    F.batch_norm(F.relu(-xs[0]).view(1, 1, 1).expand(2, 1, 1) * 1.0, mean, torch.ones(1, dtype=torch.float64),
                 training=True, momentum=1.0)       # writes mean, which its schema does not declare
    return xs[1] * mean


def _shifted_index(xs, w):
    index = xs[0].argmax(1, keepdim=True)
    first = xs[1].gather(1, index.clone())
    index.add_(1).remainder_(4)             # the ties on the old index entries must not carry over
    return torch.zeros(3, 4, dtype=torch.float64).scatter_add(1, index, first * xs[2].gather(1, index.clone()))


OPAQUE = {      # autograd or the op moves values the interpreter cannot follow: no entry may be proved or cancelled
    "data assignment": (_assigned, [((4,), None), ((4,), None)], torch.ones(4, dtype=torch.bool)),
    "gradient hook": (_hooked, [((4,), None)], torch.ones(4, dtype=torch.bool)),
    "undeclared write": (_running_mean, [((1,), None), ((1,), None)], torch.ones(1, dtype=torch.bool)),
    "uninitialised memory": (lambda xs, w: xs[0] * torch.empty(4, dtype=torch.float64), [((4,), None)],
                             torch.ones(4, dtype=torch.bool)),
}


@pytest.mark.parametrize("name", OPAQUE)
def test_no_zero_where_values_leave_the_interpreter(name):
    fn, specs, demanded = OPAQUE[name]
    ins = _zeros_hold(fn, specs, demanded)
    assert not (ins[-1].zero | ins[-1].cancelled).any()


def test_a_written_index_drops_its_ties():
    zeros = [_with_zeros((3, 4), (slice(None), 3)), _with_zeros((3, 4), (slice(None), 0))]
    _zeros_hold(_shifted_index, [((3, 4), None), ((3, 4), zeros[0]), ((3, 4), zeros[1])],
                torch.ones(3, 4, dtype=torch.bool))


def _hooked_after_use(xs, w):
    copy = xs[0].clone()
    difference = xs[0] - copy               # read as a cancellation before the hook exists
    copy.grad_fn.register_hook(lambda inputs, outputs: (inputs[0] * 0,))
    return difference * xs[1]


def test_a_hook_added_after_the_fact_is_refused():
    with pytest.raises(structural.Refused, match="not the derivative"):
        structural.gradients(_hooked_after_use, [((3,), None), ((3,), None)], None, torch.ones(3, dtype=torch.bool))


@pytest.mark.parametrize("select", [lambda x: x.max(0).values, lambda x: x.sort().values, lambda x: x.topk(1).values])
def test_a_selection_of_a_scalar_runs(select):
    _zeros_hold(lambda xs, w: select(xs[0] * xs[1]), [((), None), ((), None)], torch.ones((), dtype=torch.bool))


def _routed(xs, w):
    # gather two operands by one top-k index, weigh (a quotient, a product, a sum over the routed dim), copy, scatter
    index = xs[0].topk(2, 1).indices
    weights = xs[1].gather(1, index)
    weights = (weights / weights.sum(1, keepdim=True)).clone()
    values = xs[2].gather(1, index)
    return torch.zeros(3, 4, dtype=torch.float64).scatter_add(1, index, weights * values)


def test_entries_tied_to_one_index_pass_nothing_to_a_member_they_are_zero_at():
    # member 1's weight is fixed at 0: whenever it is routed its value meets that zero, so its value gets no gradient
    # (each tie rule on the way, gather, quotient, sum, copy, product and the scatter by the same index, is needed)
    weight_zero = _with_zeros((3, 4), (slice(None), 1))
    ins = _zeros_hold(_routed, [((3, 4), None), ((3, 4), weight_zero), ((3, 4), None)],
                      torch.ones(3, 4, dtype=torch.bool))
    assert ins[2].zero[:, 1].all() and ins[2].nonzero[:, [0, 2, 3]].all()


def test_a_routed_score_whose_value_row_is_zero_gets_no_gradient():
    # unnormalised route: a score's gradient is its routed value row summed with the cotangent over the features (a
    # sum along which the tie is constant); member 2's row is fixed at 0, so its score gets none
    values = torch.full((3, 4, 2), float("nan"), dtype=torch.float64)
    values[:, 2] = 0.0
    ins = _zeros_hold(lambda xs, w: torch_ops.route(xs[0], xs[1], k=2, normalize=False),
                      [((3, 4), None), ((3, 4, 2), values)], torch.ones(3, 2, dtype=torch.bool))
    assert ins[0].zero[:, 2].all() and ins[0].nonzero[:, [0, 1, 3]].all()


@pytest.mark.parametrize("fn", [lambda x: torch.complex(x, x),
                                lambda x: torch.utils.checkpoint.checkpoint(torch.sin, x, use_reentrant=True)],
                         ids=["complex output", "reentrant checkpoint"])
def test_a_gradient_autograd_does_not_take_is_refused(fn):
    with pytest.raises(structural.Refused):
        structural.gradients(lambda xs, w: fn(xs[0]), [((3,), None)], None, torch.ones(3, dtype=torch.bool))


@pytest.mark.parametrize("dtype, step", [(torch.int32, 2), (torch.uint8, 8)])
def test_a_storage_read_through_a_smaller_dtype_keeps_its_varying_entries(dtype, step):
    # a float64's bits read as an index: the index varies, so the value read is refused, not proved fixed
    def run(xs, w):
        index = (xs[0].detach().view(dtype)[::step].long().abs() % 3)
        return xs[0][index] * 2
    with pytest.raises(structural.Refused, match="varying"):
        structural.gradients(run, [((4,), None)], None, torch.ones(4, dtype=torch.bool))


def test_a_fixed_zero_read_as_bits_varies():
    # x * 0 is -0.0 where x < 0: its bits follow x's sign, so a read of them is no constant
    _zeros_hold(lambda xs, w: (xs[0] * 0).view(torch.int64).double() * xs[0], [((3,), None)],
                torch.ones(3, dtype=torch.bool), points=24)


def reads(run, entries):
    return bool(structural.reads(run, [((3,), None)], (5,), [None, torch.tensor(entries)]).any())


def test_a_forward_read_is_read_off_the_forward():
    """Entries the forward slices off are unread; a selection over the parameter reads every candidate."""
    assert reads(lambda xs, w: xs[0] * w[:3], [False, False, False, False, True]) is False
    assert reads(lambda xs, w: xs[0] * w[:3], [False, True, False, False, False]) is True
    assert reads(lambda xs, w: xs[0] * w.topk(3).values, [False, False, False, False, True]) is True
    assert reads(lambda xs, w: xs[0] * w.max(), [True, False, False, False, False]) is True


class _StopsTail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return w * 2

    @staticmethod
    def backward(ctx, g):
        return g * torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0], dtype=g.dtype)


def test_a_custom_backward_that_stops_an_entry_is_still_a_read():
    """`gradients` proves the entry's zero through the custom backward; the forward alone (no `_Guard`, which would make
    a custom Function's output vary everywhere) still shows it read, and shows an entry the forward drops unread."""
    run = lambda xs, w: xs[0] * _StopsTail.apply(w)[:3] + _StopsTail.apply(w)[2:]
    assert reads(run, [False, False, False, False, True]) is True
    _, w = structural.gradients(run, [((3,), None)], ((5,), None), torch.ones(3, dtype=torch.bool))
    assert w.zero.tolist() == [False, False, False, False, True]      # the backward's zero is proved
    assert reads(lambda xs, w: xs[0] * _StopsTail.apply(w)[:3], [False, False, False, False, True]) is False
