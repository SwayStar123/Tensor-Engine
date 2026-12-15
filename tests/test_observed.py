"""`tensor_engine.observed`: what an eager forward gives the nodes of its module's trace, as the forward uses them."""
import os
import threading

import pytest
import torch
from torch import nn
from torch.testing._internal.two_tensor import TwoTensor
from torch.utils._python_dispatch import _disable_current_modes

from tensor_engine import observed as observed_module
from tensor_engine.frontend import _symbolic_trace, canonical_graph
from tensor_engine.observed import LOSSY, observation, observed
from tensor_engine.torch_ops import sinkhorn


class _Norm(nn.Module):
    """A leaf normalising its input with an op of the table (`observed.READS`): a softmax."""

    def forward(self, x):
        return torch.softmax(x, -1)


class _Mixed(nn.Module):
    """Leaf modules (a linear, a norm), an engine function (`sinkhorn`) and torch calls between them; ``twice``: a
    second linear call the trace lacks; ``swapped``: the norm's two calls in the other order."""

    def __init__(self):
        super().__init__()
        self.lin, self.norm, self.twice, self.swapped = nn.Linear(4, 4), _Norm(), False, False

    def forward(self, x):
        h = self.lin(x)
        if self.twice:
            h = self.lin(h)
        if self.swapped:
            first = self.norm(x)
            healthy = self.norm(h)
        else:
            healthy = self.norm(h)
            first = self.norm(x)
        mixed = sinkhorn((healthy + 0 * first).unflatten(-1, (2, 2)), 5, 1e-6)
        return torch.tanh(mixed.flatten(-2) + 1)


def _found(model, inputs, nodes, leaves=()):
    """``model``'s observation of ``nodes`` on ``inputs`` (one tensor or a tuple), its `_Norm`s and ``leaves`` leaf
    calls."""
    inputs = inputs if isinstance(inputs, tuple) else (inputs,)
    norms = tuple(path for path, module in model.named_modules() if isinstance(module, _Norm))
    raw = _symbolic_trace(model, inputs, stack_traces=True, leaf_modules=norms + tuple(leaves))
    return observation(model, raw, nodes, inputs)


def _read(model, x, nodes, leaves=()):
    found = _found(model, x, nodes, leaves)
    with torch.no_grad(), observed(found) as forward:
        model(x)
    return forward


def test_an_observed_forward_gives_each_node_its_traced_value():
    """Nodes taken at a leaf call making or consuming them get the trace's values; one only torch calls make and
    consume is unread."""
    torch.manual_seed(0)
    model, x = _Mixed(), torch.randn(3, 4)
    values = canonical_graph(model, (x,))[1]
    forward = _read(model, x, {"lin", "unflatten", "add_1"})
    assert set(forward.values) == {"lin", "unflatten"}, forward.unread
    for name, value in forward.values.items():
        assert torch.equal(value, values[name]), name
    assert "no call the trace keeps as a node" in forward.unread["add_1"]


def test_a_forward_making_other_calls_than_the_trace_leaves_their_nodes_unread():
    """The trace saw one call of the linear, the eager forward makes two: the nodes read at that call are unread (which
    call is the traced one is unknown), the rest still read."""
    torch.manual_seed(0)
    model, x = _Mixed(), torch.randn(3, 4)
    found = _found(model, x, {"x", "unflatten"})
    model.twice = True
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert "x" not in forward.values and "the forward made 2 calls of lin, the trace 1" in forward.unread["x"]
    assert "unflatten" in forward.values


def test_calls_of_one_key_in_another_order_leave_their_nodes_unread():
    """The norm normalises the healthy and the other tensor in the opposite order at run time, the count still
    matching: the call sites differ from the trace's, so neither output is read."""
    torch.manual_seed(0)
    model, x = _Mixed(), torch.randn(3, 4)
    found = _found(model, x, {"norm", "norm_1"})
    model.swapped = True
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert not forward.values and all("is made at" in forward.unread[n] for n in ("norm", "norm_1")), forward.unread


class _Axes(nn.Module):
    """A norm, doubled, of its input transposed at one call site, along ``axes`` (equal-sized axes: the shape alone is
    alike)."""

    def __init__(self):
        super().__init__()
        self.norm, self.axes = _Norm(), (1, 2)

    def forward(self, x):
        return 2 * self.norm(x.transpose(*self.axes))


@pytest.mark.parametrize("axes", [(1, 2), (0, 1)])
def test_a_call_with_other_literals_than_the_traces_leaves_its_values_unread(axes):
    """The one transpose picks other axes than the trace's: same shape, other layout."""
    model, x = _Axes(), torch.randn(4, 4, 4)
    found = _found(model, x, {"transpose"})
    model.axes = axes
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert ("transpose" in forward.values) == (axes == (1, 2)), forward.unread
    assert axes == (1, 2) or "not the trace's" in forward.unread["transpose"]


class _Relaid(nn.Module):
    """A norm of its input transposed along axes computed from its rank (``back``), or (``extra``) permuted back on the
    same line: the trace's run computes both alike."""

    def __init__(self):
        super().__init__()
        self.norm, self.back, self.extra = _Norm(), 1, False

    def forward(self, x):
        d = x.dim() - self.back
        return self.norm(x.transpose(d - 1, d).permute(0, 2, 1) if self.extra else x.transpose(d - 1, d))


@pytest.mark.parametrize("change", [None, "back", "extra"])
def test_a_forward_relaying_a_value_otherwise_than_the_trace_leaves_it_unread(change):
    """Axes computed otherwise, or a permute the trace lacks at a call site it has."""
    model, x = _Relaid(), torch.randn(4, 4, 4)
    found = _found(model, x, {"transpose"})
    model.back, model.extra = (2 if change == "back" else 1), change == "extra"
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert ("transpose" in forward.values) == (change is None), forward.unread
    assert change is None or "not the trace's" in forward.unread["transpose"]


_DELIVERED = {"transposed": lambda x: x.transpose(0, 1), "flipped": lambda x: x.flip(0), "copied": torch.clone,
              "whole_view": lambda x: x.view_as(x), "detached": torch.Tensor.detach,
              "chained": lambda x: x.detach().clone().view_as(x), "written": lambda x: x.mul_(2),
              "negated_view": torch._neg_view, "cast_back": lambda x: x.to(torch.bfloat16).to(x.dtype),
              "restrided_alike": lambda x: x.as_strided(x.shape, x.stride(), x.storage_offset())}


@pytest.mark.parametrize("delivered", [None, *_DELIVERED])
@pytest.mark.parametrize("hook", ["pre", "post"])
def test_a_hook_delivering_anything_but_its_callers_object_leaves_every_value_unread(hook, delivered):
    """A hook may deliver anything; only the very object passed, unwritten, is the caller's."""
    model, x = _Axes(), torch.randn(4, 4, 4)
    found = _found(model, x, {"transpose", "norm"})
    if delivered is not None:
        change = _DELIVERED[delivered]
        if hook == "pre":
            model.norm.register_forward_pre_hook(lambda module, args: (change(args[0]),))
        else:
            model.norm.register_forward_hook(lambda module, args, output: change(output))
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if delivered is None:
        assert set(forward.values) == {"transpose", "norm"}, forward.unread
    else:
        assert not forward.values and all("hooks delivered other operands" in forward.unread[n]
                                          for n in ("transpose", "norm")), forward.unread


class _Tempered(nn.Module):
    """A `_Norm`, doubled, of its input transposed, called with a non-tensor leaf (``temperature``, unused by the
    leaf)."""

    def __init__(self):
        super().__init__()
        self.norm, self.temperature = _TemperedNorm(), 0.5

    def forward(self, x):
        return 2 * self.norm(x.transpose(1, 2), self.temperature)


class _TemperedNorm(_Norm):
    def forward(self, x, temperature):
        return torch.softmax(x, -1)


@pytest.mark.parametrize("rebuilt", [False, True])
def test_a_hook_delivering_an_equal_rebuilt_non_tensor_leaf_leaves_every_value_unread(rebuilt):
    """Only the very non-tensor object passed is the caller's: an equal float built anew is not."""
    model, x = _Tempered(), torch.randn(4, 4, 4)
    found = _found(model, x, {"transpose", "norm"})
    model.norm.register_forward_pre_hook(lambda module, args: (args[0], float(str(args[1])) if rebuilt else args[1]))
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if rebuilt:
        assert not forward.values and all("hooks delivered other operands" in forward.unread[n]
                                          for n in ("transpose", "norm")), forward.unread
    else:
        assert set(forward.values) == {"transpose", "norm"}, forward.unread


def test_a_global_module_hook_leaves_every_value_unread():
    """A global module hook runs before the observer's hooks, so what it delivers is not seen."""
    model, x = _Axes(), torch.randn(4, 4, 4)
    found = _found(model, x, {"transpose"})
    handle = torch.nn.modules.module.register_module_forward_pre_hook(lambda module, args: None)
    try:
        with torch.no_grad(), observed(found) as forward:
            model(x)
    finally:
        handle.remove()
    assert not forward.values and "global module hooks" in forward.unread["transpose"], forward.unread


@pytest.mark.parametrize(("source", "casts", "read"), [
    (torch.float32, (torch.int32,), LOSSY), (torch.float32, (torch.bool,), LOSSY),
    (torch.float32, (torch.float16, torch.bfloat16), LOSSY), (torch.bfloat16, (torch.float16,), torch.float16),
    (torch.int64, (torch.int8,), LOSSY), (torch.int64, (torch.bool,), LOSSY), (torch.int64, (torch.float32,), LOSSY),
    (torch.complex64, (torch.float32,), LOSSY), (torch.int8, (torch.int16, torch.float32), None),
    (torch.float32, (torch.bfloat16,), torch.bfloat16), (torch.float32, (torch.float64,), None),
    (torch.float8_e4m3fnuz, (torch.float8_e4m3fn,), torch.float8_e4m3fn),
    (torch.float8_e5m2, (torch.float8_e5m2fnuz,), torch.float8_e5m2fnuz),
    (torch.float16, (torch.bfloat16, torch.float16), LOSSY)])
def test_casts_read_their_operand_at_the_one_dtype_rounding_it(source, casts, read):
    """An exact cast keeps its operand, one floating rounding reads it there, any other change is `LOSSY`
    (FP16 to BF16 and back: 65504 becomes 65536, then inf)."""
    assert observed_module._effect(source, casts) == read


class _Cast(nn.Module):
    """The kept input cast to each of ``dtypes`` in turn, then doubled."""

    def __init__(self, dtypes):
        super().__init__()
        self.keep, self.dtypes = nn.Identity(), dtypes

    def forward(self, x):
        x = self.keep(x)
        for dtype in self.dtypes:
            x = x.to(dtype)
        return x * 2


@pytest.mark.parametrize(("dtypes", "read"), [((), torch.float32), ((torch.bfloat16,), torch.bfloat16),
                                              ((torch.float64,), torch.float32),
                                              ((torch.bfloat16, torch.float32), None)])
def test_a_value_is_read_through_one_cast_at_most(dtypes, read):
    """One cast of the table (`CASTS`) reads the value at its rounding (none, exact to FP64); a second leaves it unread,
    back to its own dtype too."""
    forward = _read(_Cast(dtypes), torch.randn(1, 4), {"keep"})
    if read is None:
        assert not forward.values and "cast twice" in forward.unread["keep"], forward.unread
    else:
        assert forward.values["keep"].dtype == read, forward.unread


_HALF = torch.ones(1, 4, dtype=torch.bfloat16)


class _Promoted(nn.Module):
    """An integer value multiplied by a BF16 tensor: the kernel casts it to their common dtype, BF16."""

    def __init__(self):
        super().__init__()
        self.keep = nn.Identity()

    def forward(self, x):
        return self.keep(x) * _HALF


@pytest.mark.parametrize("dtype, value, read", [(torch.int16, 257, False), (torch.int8, 100, True)])
def test_an_integer_promoted_to_a_narrow_float_is_read_at_it(dtype, value, read):
    """int16 times BF16 computes in BF16, where 257 is 256: unread; an int8 fits BF16."""
    forward = _read(_Promoted(), torch.full((2, 4), value, dtype=dtype), {"keep"})
    if read:
        assert torch.equal(forward.values["keep"], torch.full((2, 4), value, dtype=dtype)), forward.unread
    else:
        assert LOSSY in forward.unread["keep"], forward.values


_LIBRARY = torch.library.Library("tensor_engine_tests", "DEF")
_LIBRARY.define("negated(Tensor x) -> Tensor", tags=(torch.Tag.pointwise,))
_LIBRARY.impl("negated", lambda x: x.bfloat16().neg().float(), "CompositeExplicitAutograd")


def _broadcast(h):
    rows = torch.zeros(4, 4)
    rows[:2].copy_(h)
    return rows[2:].sum(dtype=torch.bfloat16)


_USES = {"doubled": lambda h: h * 2, "negated": lambda h: torch.ops.tensor_engine_tests.negated(h) * 2,
         "restrided": lambda h: h.as_strided((1,), (1,), 0).sum(), "broadcast": _broadcast,
         "non_blocking": lambda h: h.to(torch.bfloat16, non_blocking=True) * 2, "matmul": lambda h: h @ h.T,
         "bits": lambda h: h.view(torch.int32) * 2, "in_place": lambda h: h.add_(1),
         "two_dtypes": lambda h: h * 2 + (h.to(torch.bfloat16) * 2).float()}


class _Row(nn.Module):
    """A leaf giving its input's second row, a view."""

    def forward(self, x):
        return x[1:2]


class _Used(nn.Module):
    """The kept row used by ``use`` (`_USES`)."""

    def __init__(self, use):
        super().__init__()
        self.keep, self.use = _Row(), _USES[use]

    def forward(self, x):
        return self.use(self.keep(x))


@pytest.mark.parametrize("use", _USES)
def test_a_value_used_otherwise_than_through_the_table_is_unread(use):
    """Only the table's ops read a value; a value read at two dtypes is unread; doubled, it is read."""
    forward = _read(_Used(use), torch.randn(4, 4), {"keep"}, leaves=("keep",))
    if use == "doubled":
        assert "keep" in forward.values, forward.unread
    else:
        assert not forward.values and "used it as" in forward.unread["keep"], forward.unread


class _Aliased(nn.Module):
    """Writes the kept value through a view of it made before it was taken, then doubles it."""

    def __init__(self):
        super().__init__()
        self.keep = nn.Identity()

    def forward(self, x):
        base = x * 1
        alias = base.view(-1)
        h = self.keep(base)
        alias.add_(1)
        return h * 2


def test_a_value_written_through_another_alias_is_unread():
    """A write through any alias moves the version counter they share, so the value read after it is unread."""
    forward = _read(_Aliased(), torch.randn(1, 4), {"keep"})
    assert not forward.values and "written in place" in forward.unread["keep"], forward.unread


class _Streamed(nn.Module):
    """DeepSeek's stream form: the input expanded, taken by a leaf call, read by the table's ops directly and through
    views; ``also``: read in BF16 too."""

    def __init__(self, also=False):
        super().__init__()
        self.keep, self.also = nn.Identity(), also

    def forward(self, x):
        stream = self.keep(x.unsqueeze(-2).expand(-1, 2, -1))
        out = (stream * 2).sum() + (stream.unsqueeze(0) * 3).sum() + stream.view(-1, 2, 4).pow(2).sum()
        return out + ((stream.to(torch.bfloat16) * 2).sum().float() if self.also else 0)


@pytest.mark.parametrize("also", [False, True])
def test_a_node_read_through_views_is_read_as_its_readers_use_it(also):
    """The release's sites are read through views (`VIEWS`) by multiplies, powers and softmaxes (`READS`): read so,
    the value is read; read in BF16 too, unread."""
    forward = _read(_Streamed(also), torch.tensor([[1.001, -1.0, 1.0, -1.0]]), {"expand"})
    if also:
        assert not forward.values and "used it as" in forward.unread["expand"], forward.unread
    else:
        assert forward.values["expand"].dtype == torch.float32, forward.unread


class _Weighted(nn.Module):
    """A parameter passed to a leaf call, then cast to BF16 and doubled."""

    def __init__(self):
        super().__init__()
        self.w, self.keep = nn.Parameter(torch.tensor([1.001, -1.0, 1.0, -1.0])), nn.Identity()

    def forward(self, x):
        return self.keep(self.w).to(torch.bfloat16) * 2


def test_a_parameter_cast_by_its_reader_is_read_cast():
    forward = _read(_Weighted(), torch.randn(1, 4), {"w"})
    assert forward.values["w"].dtype == torch.bfloat16, forward.unread


class _Inferred(nn.Module):
    """A buffer made under inference mode (no version counter), passed to a leaf call."""

    def __init__(self):
        super().__init__()
        with torch.inference_mode():
            self.register_buffer("shift", torch.ones(4))
        self.keep, self.lin = nn.Identity(), nn.Linear(4, 4)

    def forward(self, x):
        return self.lin(x) * self.keep(self.shift)


def test_an_inference_tensor_passed_to_a_call_leaves_every_value_unread():
    """No version counter tells whether a hook wrote an inference tensor passed on."""
    forward = _read(_Inferred(), torch.randn(1, 4), {"lin"})
    assert not forward.values and "no version counter" in forward.unread["lin"], forward.unread


class _Ordered(nn.Module):
    """A norm of its input transposed then flipped, or (``swapped``) flipped then transposed, on one line."""

    def __init__(self):
        super().__init__()
        self.norm, self.swapped = _Norm(), False

    def forward(self, x):
        return 2 * self.norm(x.flip(1).transpose(1, 2) if self.swapped else x.transpose(1, 2).flip(1))


class _Turn(nn.Module):
    """A leaf giving its input transposed, or (``copied``) a contiguous copy of that."""

    def __init__(self):
        super().__init__()
        self.copied = False

    def forward(self, x):
        turned = x.transpose(1, 2)
        return turned.contiguous() if self.copied else turned


class _Restrided(nn.Module):
    """A norm of the leaf's result restrided in place to one layout, whichever layout it had."""

    def __init__(self):
        super().__init__()
        self.turn, self.norm = _Turn(), _Norm()

    def forward(self, x):
        return 2 * self.norm(self.turn(x).as_strided_((4, 4, 4), (16, 4, 1)))


def test_an_in_place_call_is_compared_on_the_operands_it_is_passed():
    """An in-place restride is logged with the layout it is passed (the leaf's view of the input, or a copy of it),
    not the one it leaves, as their values differ."""
    model, x = _Restrided(), torch.randn(4, 4, 4)
    found = _found(model, x, {"norm"}, leaves=("turn",))
    for copied in (False, True):
        model.turn.copied = copied
        with torch.no_grad(), observed(found) as forward:
            model(x)
        assert ("norm" in forward.values) != copied, forward.unread
    assert "not the trace's" in forward.unread["norm"]


def test_calls_in_another_order_at_one_call_site_leave_the_value_unread():
    """A site's calls are kept in order, each tensor with its strides and its maker, so a flip and a transpose of
    equal-sized axes in either order differ."""
    model, x = _Ordered(), torch.randn(4, 4, 4)
    found = _found(model, x, {"flip"})
    for swapped in (False, True):
        model.swapped = swapped
        with torch.no_grad(), observed(found) as forward:
            model(x)
        assert ("flip" in forward.values) != swapped, forward.unread
    assert "not the trace's" in forward.unread["flip"]


def test_another_hooks_calls_are_not_the_forwards():
    """A wrapper's hook (FSDP's unshard, say) calling torch at the norm's call site makes no call of the forward."""
    model, x = _Axes(), torch.randn(4, 4, 4)
    found = _found(model, x, {"transpose"})
    library = os.path.join(os.path.dirname(torch.__file__), "wrapper_hook.py")
    namespace = {"torch": torch}
    exec(compile("def hook(module, *_):\n    torch.zeros(1).add_(1)\n", library, "exec"), namespace)
    hook = namespace["hook"]
    model.norm.register_forward_pre_hook(hook)
    model.norm.register_forward_hook(hook)
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert "transpose" in forward.values, forward.unread


class _Branched(nn.Module):
    """A rectifier of one of two values made on other lines (``other``: the second) at one call site."""

    def __init__(self):
        super().__init__()
        self.keep, self.other = nn.Identity(), False

    def forward(self, x):
        a = x + 1
        b = x - 1
        return self.keep(torch.relu(b if self.other else a)) * 2


@pytest.mark.parametrize("other", [False, True])
def test_a_call_taking_a_value_made_by_another_call_leaves_it_unread(other):
    """Each tensor is logged by the call made it, so the rectifier of the other value differs from the trace's."""
    model, x = _Branched(), torch.randn(2, 4)
    found = _found(model, x, {"keep"})
    model.other = other
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if other:
        assert not forward.values and "are not the trace's" in forward.unread["keep"], forward.unread
    else:
        assert "keep" in forward.values, forward.unread


class _Picked(nn.Module):
    """A rectifier of its first input, or (``other``) of its second."""

    def __init__(self):
        super().__init__()
        self.keep, self.other = nn.Identity(), False

    def forward(self, x, y):
        return self.keep(torch.relu(y if self.other else x)) * 2


@pytest.mark.parametrize("other", [False, True])
def test_a_call_taking_another_input_than_the_traces_leaves_its_value_unread(other):
    """Inputs (and parameters) are bound to their traced slots, so the rectifier of another input of the same layout
    is not the trace's."""
    model, x, y = _Picked(), torch.randn(2, 4), torch.randn(2, 4)
    found = _found(model, (x, y), {"keep"})
    model.other = other
    with torch.no_grad(), observed(found) as forward:
        model(x, y)
    if other:
        assert not forward.values and "are not the trace's" in forward.unread["keep"], forward.unread
    else:
        assert "keep" in forward.values, forward.unread


class _Pair(nn.Module):
    def forward(self, x):
        return x * 1, x * 2


class _Picked2(nn.Module):
    """A softmax of the first of two outputs, or (``other``) of the second: of a chunk, or of a leaf call."""

    def __init__(self, leaf):
        super().__init__()
        self.norm, self.pair, self.leaf, self.other = _Norm(), _Pair(), leaf, False

    def forward(self, x):
        a, b = self.pair(x) if self.leaf else (x * 1).chunk(2, -1)
        return self.norm(b if self.other else a)


@pytest.mark.parametrize("leaf", [False, True])
@pytest.mark.parametrize("other", [False, True])
def test_a_call_taking_another_output_of_the_same_call_leaves_its_value_unread(leaf, other):
    model, x = _Picked2(leaf), torch.randn(3, 4)
    found = _found(model, x, {"getitem"}, ("pair",) if leaf else ())
    model.other = other
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if other:
        assert not forward.values and "other arguments than the trace's" in forward.unread["getitem"], forward.unread
    else:
        assert "getitem" in forward.values, forward.unread


class _Failing(nn.Module):
    fail = False

    def forward(self, x):
        if self.fail:
            raise ValueError
        return x * 3


class _Caught(nn.Module):
    """A softmax of a leaf's output, or (when it raises, caught) of the input; ``function``: of an engine function's
    (`sinkhorn`), or, raising on a vector, of the input."""

    def __init__(self, function):
        super().__init__()
        self.norm, self.failing, self.function = _Norm(), _Failing(), function

    def forward(self, x):
        try:
            y = sinkhorn(x[0] if self.failing.fail else x, 5, 1e-6) if self.function else self.failing(x)
        except (ValueError, IndexError):
            y = x * 1
        return self.norm(y)


@pytest.mark.parametrize("function", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_a_call_raising_inside_the_forward_leaves_every_value_unread(function, fail):
    model, x = _Caught(function), torch.randn(4, 4)
    taken = "sinkhorn" if function else "failing"
    found = _found(model, x, {taken}, () if function else ("failing",))
    model.failing.fail = fail
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if fail:
        assert not forward.values and "raised inside the forward" in forward.unread[taken], forward.unread
    else:
        assert taken in forward.values, forward.unread


class _Cached(nn.Module):
    """A parameter a linear reads, then taken (autocast off) and read by a second linear, or (``doubled``) by a
    multiply."""

    def __init__(self, doubled):
        super().__init__()
        self.w, self.keep, self.doubled = nn.Parameter(torch.randn(4, 4)), nn.Identity(), doubled

    def forward(self, x):
        first = nn.functional.linear(x, self.w).sum()
        with torch.autocast("cpu", enabled=False):      # off where taken, the cast cached all the same
            kept = self.keep(self.w)
        return first + (kept * 2 if self.doubled else nn.functional.linear(x, kept)).sum()


@pytest.mark.parametrize("cached", [False, True])
def test_a_parameter_taken_under_autocast_with_its_cast_cache_is_unread(cached):
    """Autocast casts a parameter once and caches the cast, so the second linear reads the cast with no cast
    dispatched; without the cache, a multiply (no autocast op) reads the parameter itself."""
    model, x = _Cached(doubled=not cached), torch.randn(2, 4)
    found = _found(model, x, {"keep"}, ("keep",))
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cached), observed(found) as forward:
        model(x)
    if cached:
        assert not forward.values and "under autocast" in forward.unread["keep"], forward.unread
    else:
        assert torch.equal(forward.values["keep"], model.w), forward.unread


class _Bypassed(nn.Module):
    """``h = keep(x); return h * 2``, or (``bypass``) the doubling of the input instead."""

    def __init__(self):
        super().__init__()
        self.keep, self.bypass = nn.Identity(), False

    def forward(self, x):
        h = self.keep(x * 1)
        return (x if self.bypass else h) * 2


@pytest.mark.parametrize("bypass", [False, True])
def test_a_value_no_op_of_the_table_reads_is_unread(bypass):
    model, x = _Bypassed(), torch.randn(2, 4)
    found = _found(model, x, {"keep"}, ("keep",))
    model.bypass = bypass
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if bypass:
        assert not forward.values and "no op of the table" in forward.unread["keep"], forward.unread
    else:
        assert "keep" in forward.values, forward.unread


def _added_through(alias):
    def write(h):
        other = alias(h)
        return lambda: other.add_(1)
    return write


def _batch_norm_into(h):     # its schema declares no write into its running mean, nor moves its version counter
    return lambda: torch.native_batch_norm(torch.randn(3, h.shape[-1]), None, None, h, torch.ones(h.shape[-1]), True,
                                           0.5, 1e-5)


_WRITERS = {"set": _added_through(lambda h: torch.empty(0).set_(h)),
            "dlpack": _added_through(lambda h: torch.from_dlpack(torch.utils.dlpack.to_dlpack(h))),
            "unannotated": _batch_norm_into}


class _Realiased(nn.Module):
    """Writes the kept value by ``writer`` (made before the value is taken: an alias counting its own version, or an op
    whose schema omits the write), before its doubling, or (``last``) after it."""

    def __init__(self):
        super().__init__()
        self.keep, self.writer, self.last = nn.Identity(), None, False

    def forward(self, x):
        base = x[0] * 1
        write = _WRITERS[self.writer](base) if self.writer else None
        h = self.keep(base)
        if write and not self.last:
            write()
        out = h * 2
        if write and self.last:
            write()
        return out


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("writer", [None, *_WRITERS])
def test_a_change_of_a_taken_values_memory_its_version_unmoved_leaves_every_value_unread(writer, last):
    model, x = _Realiased(), torch.randn(2, 4)
    found = _found(model, x, {"keep"}, ("keep",))
    model.writer, model.last = writer, last
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if writer is None:
        assert "keep" in forward.values, forward.unread
    else:
        assert not forward.values and "version counter unmoved" in forward.unread["keep"], forward.unread


class _Touched(nn.Module):
    """A kept view of the input, its memory touched again (so compared) by a sum of the input."""

    def __init__(self):
        super().__init__()
        self.keep = nn.Identity()

    def forward(self, x):
        return self.keep(x[:1]) * 2 + x.sum()


def test_nan_payloads_and_signed_zeros_compare_equal_to_their_copy():
    bits = torch.tensor([[0x7F800001, 0x7FC12345, -0x80000000, -0x3FFFFF], [1, 2, 3, 4]], dtype=torch.int32)
    forward = _read(_Touched(), bits.view(torch.float32), {"keep"}, ("keep",))
    assert torch.equal(forward.values["keep"].view(torch.int32), bits[:1]), forward.unread


class _Writing(nn.Module):
    """A leaf giving its input, having written it through ``alias`` (an alias counting its own version)."""

    def __init__(self):
        super().__init__()
        self.alias = None

    def forward(self, x):
        if self.alias is not None:
            self.alias.add_(1)
        return x


class _Retaken(nn.Module):
    """One tensor taken as the leaf's argument and again as its output, the leaf writing it between."""

    def __init__(self):
        super().__init__()
        self.keep, self.write = _Writing(), False

    def forward(self, x):
        base = x * 1
        self.keep.alias = torch.empty(0).set_(base) if self.write else None
        return self.keep(base) * 2


@pytest.mark.parametrize("write", [False, True])
def test_a_tensor_taken_again_keeps_the_bytes_it_was_first_taken_with(write):
    model, x = _Retaken(), torch.randn(2, 4)
    found = _found(model, x, {"mul", "keep"}, ("keep",))
    model.write = write
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if write:
        assert not forward.values and "version counter unmoved" in forward.unread["mul"], forward.unread
    else:
        assert set(forward.values) == {"mul", "keep"}, forward.unread


_UNLOADED = {"power": (1, lambda h, x: h.pow(2)), "power_0": (1, lambda h, x: h.pow(0)),
             "power_0.0": (1, lambda h, x: h.pow(0.0)), "empty": (1, lambda h, x: h * x[:0]),
             "empty_softmax": (0, lambda h, x: torch.softmax(h, -1))}


class _Unloaded(nn.Module):
    """A kept value of ``rows`` rows, read only by ``use`` (a table op), doubled."""

    def __init__(self, use):
        super().__init__()
        self.keep, self.use = nn.Identity(), use

    def forward(self, x):
        rows, use = _UNLOADED[self.use]
        return use(self.keep(x[:rows] * 1), x) * 2


@pytest.mark.parametrize("use", list(_UNLOADED))
def test_a_table_op_loading_no_element_of_its_operand_reads_nothing(use):
    forward = _read(_Unloaded(use), torch.randn(2, 4), {"keep"}, ("keep",))
    if use == "power":
        assert "keep" in forward.values, forward.unread
    else:
        assert not forward.values and "load" in forward.unread["keep"], forward.unread


class _Passed(nn.Module):
    """A leaf's output, doubled, of the first input, or (``other``) of the second."""

    def __init__(self):
        super().__init__()
        self.keep, self.other = nn.Identity(), False

    def forward(self, x, y):
        return self.keep(y if self.other else x) * 2


@pytest.mark.parametrize("other", [False, True])
def test_a_call_passed_other_arguments_than_the_traces_leaves_its_output_unread(other):
    model, x, y = _Passed(), torch.randn(2, 4), torch.randn(2, 4)
    found = _found(model, (x, y), {"keep"}, ("keep",))
    model.other = other
    with torch.no_grad(), observed(found) as forward:
        model(x, y)
    if other:
        assert not forward.values and "other arguments than the trace's" in forward.unread["keep"], forward.unread
    else:
        assert "keep" in forward.values, forward.unread


class _Twice(nn.Module):
    def __init__(self):
        super().__init__()
        self.twice = True

    def forward(self, x):
        a = x * 1
        return a, (a if self.twice else x * 1)


class _Repeated(nn.Module):
    """A softmax of a leaf's first output, or (``second``) its second; the leaf gives one object twice."""

    def __init__(self):
        super().__init__()
        self.pair, self.norm, self.second = _Twice(), _Norm(), False

    def forward(self, x):
        a, b = self.pair(x)
        return self.norm(b if self.second else a) * 2


class _Inputs(nn.Module):
    """A softmax of the first input, or (``second``) of the second, doubled."""

    def __init__(self):
        super().__init__()
        self.norm, self.second = _Norm(), False

    def forward(self, x, y):
        return self.norm(y if self.second else x) * 2


@pytest.mark.parametrize("traced", [True, False])
def test_a_leaf_giving_one_tensor_twice_leaves_the_position_taken_untold(traced):
    """The leaf gives (a, a) in the trace and (a, b) in the forward, or (a, b) and (a, a); the second taken in the
    forward where the trace took the first."""
    model, x = _Repeated(), torch.randn(3, 4)
    model.pair.twice = traced
    found = _found(model, x, {"getitem"}, ("pair",))
    model.pair.twice, model.second = not traced, True
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if traced:
        assert "no call, parameter or input" in found.unread["getitem"], found.unread
    else:
        assert not forward.values and "other arguments than the trace's" in forward.unread["getitem"], forward.unread


def test_an_input_passed_twice_leaves_its_position_untold():
    found = _found(_Inputs(), (x := torch.randn(3, 4), x), {"norm"})
    assert "no call, parameter or input" in found.unread["norm"], found.unread


@pytest.mark.parametrize("view", [lambda: torch.randn(3, 8)[:, ::2], lambda: torch.randn(1, 4).expand(3, 4)])
def test_a_negative_view_input_is_read_as_laid_out(view):
    """The trace runs on a copy of a negative view of a strided slice or an expanded tensor with its strides, so the
    forward's softmax of it is the trace's (`frontend.owned_inputs`)."""
    model, x = _Inputs(), torch._neg_view(view())
    found = _found(model, (x, torch.randn(3, 4)), {"norm"})
    with torch.no_grad(), observed(found) as forward:
        model(x, torch.randn(3, 4))
    assert set(forward.values) == {"norm"}, (found.unread, forward.unread)


class _Constant(nn.Module):
    """A plain tensor attribute (no parameter or buffer) scaling the kept value."""

    def __init__(self):
        super().__init__()
        self.keep, self.scale = nn.Identity(), torch.full((4,), 2.0)

    def forward(self, x):
        return self.keep(x * self.scale) * 2


def test_a_tensor_no_call_parameter_or_input_made_leaves_its_value_unread():
    """The trace's constant has no maker the forward's could be compared with, so the value it scales is unread."""
    forward = _read(_Constant(), torch.randn(2, 4), {"keep"})
    assert not forward.values and "no call, parameter or input" in forward.unread["keep"], forward.unread


class _Switched(nn.Module):
    """``fast``: another executor of the same function (the doubling by an add in place of a multiply)."""

    def __init__(self):
        super().__init__()
        self.fast = False

    def forward(self, x):
        if self.fast:
            return x + x
        return x * 2


class _Executed(nn.Module):
    def __init__(self):
        super().__init__()
        self.body, self.norm = _Switched(), _Norm()

    def forward(self, x):
        return self.norm(self.body(x).transpose(0, 1))


@pytest.mark.parametrize("declared", [False, True])
def test_a_modules_other_executor_is_checked_by_its_calls_alone_where_declared(declared):
    """A module's other executor changes the calls inside it: unread, unless it is declared an executor."""
    model, x = _Executed(), torch.randn(4, 4)
    raw = _symbolic_trace(model, (x,), stack_traces=True, leaf_modules=("norm",))
    found = observation(model, raw, {"transpose"}, (x,), ("body",) if declared else ())
    model.body.fast = True
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert ("transpose" in forward.values) == declared, forward.unread


class _Paired(nn.Module):
    """A softmax of the second output of an executor (``pair``), or (``other``) of its first."""

    def __init__(self):
        super().__init__()
        self.norm, self.pair, self.other = _Norm(), _Pair(), False

    def forward(self, x):
        a, b = self.pair(x)
        return self.norm(a if self.other else b)


@pytest.mark.parametrize("other", [False, True])
def test_a_value_made_by_an_executor_giving_several_outputs_is_unread(other):
    """The trace does not tell which output of an executor's a node is, so its value is not told from the others'."""
    model, x = _Paired(), torch.randn(3, 4)
    raw = _symbolic_trace(model, (x,), stack_traces=True, leaf_modules=("norm",))
    found = observation(model, raw, {"mul_1"}, (x,), ("pair",))
    model.other = other
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert not forward.values and "other arguments than the trace's" in forward.unread["mul_1"], forward.unread


class _Uncompared(nn.Module):
    """``extra``: the eager forward doubles ``x`` on a line the trace makes no call at."""

    def __init__(self):
        super().__init__()
        self.norm, self.extra = _Norm(), False

    def forward(self, x):
        if self.extra:
            x = x * 2
        return self.norm(x + 1)


class _InPlace(nn.Module):
    """``extra``: the eager forward doubles a value in place, the call returning its operand."""

    def __init__(self):
        super().__init__()
        self.norm, self.extra = _Norm(), False

    def forward(self, x):
        h = x * 1
        if self.extra:
            h.mul_(2)
        return self.norm(h + 1)


class _CastChain(nn.Module):
    """``extra``: the eager forward casts the value to FP32 straight, skipping the trace's BF16 rounding."""

    def __init__(self):
        super().__init__()
        self.norm, self.extra = _Norm(), False

    def forward(self, x):
        h = x * 1
        rounded = h.to(torch.bfloat16)
        return self.norm((h if self.extra else rounded).to(torch.float32) + 1)


@pytest.mark.parametrize("model", [_Uncompared, _InPlace, _CastChain])
@pytest.mark.parametrize("extra", [False, True])
def test_a_call_only_the_forward_makes_leaves_its_value_unread(model, extra):
    """A call the trace does not make, before the value's own, changes the lineage it is read by: a constant's maker,
    an operand a call returns, a cast of another value."""
    model, x = model(), torch.randn(2, 4)
    found = _found(model, x, {"add"})
    model.extra = extra
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert ("add" in forward.values) != extra, forward.unread


class _Wrapping(nn.Module):
    """``wrap``: the eager forward also runs an op on a wrapper subclass, which the trace does not see."""

    def __init__(self):
        super().__init__()
        self.lin, self.wrap = nn.Linear(4, 4), False

    def forward(self, x):
        if self.wrap:
            TwoTensor(x, x) * 2
        return self.lin(x)


@pytest.mark.parametrize("wrap", [False, True])
def test_an_op_on_a_tensor_without_its_own_storage_leaves_every_value_unread(wrap):
    model, x = _Wrapping(), torch.randn(1, 4)
    found = _found(model, x, {"lin"})
    model.wrap = wrap
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert (not forward.values and "no storage of their own" in forward.unread["lin"]) == wrap, forward.unread


def test_a_wrapper_subclass_taken_is_unread():
    model, x = _Wrapping(), torch.randn(1, 4)
    found = _found(model, x, {"x"})
    with torch.no_grad(), observed(found) as forward:
        model(TwoTensor(x, x))
    assert not forward.values and "no storage of their own" in forward.unread["x"], forward.unread


_EXPOSED = {"storage_write": lambda h: h.untyped_storage().__setitem__(0, 0), "numpy": torch.Tensor.numpy,
            "data": lambda h: h.data.mul_(2), "data_set": lambda h: setattr(h, "data", h + 1),
            "data_ptr": torch.Tensor.data_ptr, "dlpack": torch.Tensor.__dlpack__, "share": torch.Tensor.share_memory_,
            "cuda_array": lambda h: getattr(h, "__cuda_array_interface__", None)}    # raises on the CPU, after the call


class _Exposer(nn.Module):
    """Exposes the kept value's memory (``mode``, `_EXPOSED`), then doubles it."""

    def __init__(self):
        super().__init__()
        self.keep, self.mode = nn.Identity(), None

    def forward(self, x):
        h = self.keep(x)
        if self.mode is not None:
            _EXPOSED[self.mode](h)
        return h * 2


@pytest.mark.parametrize("mode", [None, *_EXPOSED])
def test_a_forward_exposing_memory_leaves_every_value_unread(mode):
    """Memory handed outside dispatch (a storage, written bytewise; an address; an array; ``.data``, whose writes move
    no version counter) may be written unseen, so every value is unread."""
    model, x = _Exposer(), torch.randn(3, 4)
    found = _found(model, x, {"keep"})
    model.mode = mode    # after the trace, which compiles some of them
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if mode is None:
        assert "keep" in forward.values, forward.unread
    else:
        assert not forward.values and "exposed memory" in forward.unread["keep"], forward.unread


class _Hidden(nn.Module):
    """Runs its submodule with the observers' modes off (``off``: torch functions disabled, or dispatch modes)."""

    def __init__(self):
        super().__init__()
        self.inner, self.off = nn.Identity(), None

    def forward(self, x):
        if self.off is None:
            return self.inner(x)
        with torch._C.DisableTorchFunction() if self.off == "functions" else _disable_current_modes():
            return self.inner(x)


class _Unwatched(nn.Module):
    def __init__(self):
        super().__init__()
        self.keep, self.hidden = nn.Identity(), _Hidden()

    def forward(self, x):
        return self.hidden(self.keep(x)) * 2


@pytest.mark.parametrize("off", [None, "functions", "dispatch"])
def test_a_hook_run_with_the_observers_modes_off_leaves_every_value_unread(off):
    """Calls made with torch functions disabled, or dispatch modes off, are not seen, so where a hook finds the modes
    off every value is unread."""
    model, x = _Unwatched(), torch.randn(3, 4)
    found = _found(model, x, {"keep"})
    model.hidden.off = off    # after the trace, which runs on torch functions
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if off is None:
        assert "keep" in forward.values, forward.unread
    else:
        assert not forward.values and "modes were off" in forward.unread["keep"], forward.unread


def test_one_observed_forward_at_a_time():
    """An observer inside another would patch the leaf functions the outer one watches."""
    model, x = _Axes(), torch.randn(4, 4, 4)
    found = _found(model, x, {"norm"})
    with observed(found), pytest.raises(RuntimeError, match="another observed forward is open"), observed(found):
        pass


def test_two_threads_never_both_open_an_observed_forward(monkeypatch):
    """Opening is atomic: two threads entering together, each held at the observer's first step past the check, do
    not both patch the module-wide leaf functions; one is refused, the other times out held."""
    model, x = _Axes(), torch.randn(4, 4, 4)
    found = _found(model, x, {"norm"})
    real, barrier, outcomes = observed_module._bound, threading.Barrier(2, timeout=5), []

    def held(module):
        barrier.wait()
        return real(module)

    def enter():
        try:
            with observed(found):
                outcomes.append("opened")
        except (RuntimeError, threading.BrokenBarrierError) as error:
            outcomes.append(type(error).__name__)
    monkeypatch.setattr(observed_module, "_bound", held)
    threads = [threading.Thread(target=enter) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes) == ["BrokenBarrierError", "RuntimeError"], outcomes


def test_an_observed_forward_leaves_torch_and_the_module_as_they_were():
    """Leaving, on an exception too, restores every binding it made: the leaf functions and the hooks; and it binds
    nothing on torch's classes (storage methods bound there and restored left the inherited ones behind)."""
    model, x = _Mixed(), torch.randn(3, 4)
    found = _found(model, x, {"lin"})
    hooks = [(dict(m._forward_pre_hooks), dict(m._forward_hooks)) for m in model.modules()]
    with pytest.raises(ValueError), observed(found):
        raise ValueError
    assert [(dict(m._forward_pre_hooks), dict(m._forward_hooks)) for m in model.modules()] == hooks
    assert _Mixed.forward.__globals__["sinkhorn"] is sinkhorn
    inherited = [name for name, value in vars(torch.UntypedStorage).items()
                 if getattr(value, "__objclass__", torch.UntypedStorage) is not torch.UntypedStorage]
    assert not inherited, inherited


class _Threaded(nn.Module):
    """Runs its submodule on another thread, as ``DataParallel`` does."""

    def __init__(self):
        super().__init__()
        self.inner = nn.Identity()

    def forward(self, x):
        out = []
        thread = threading.Thread(target=lambda: out.append(self.inner(x)))
        thread.start()
        thread.join()
        return out[0]


class _OnAThread(nn.Module):
    def __init__(self):
        super().__init__()
        self.keep, self.runner = nn.Linear(4, 4), _Threaded()

    def forward(self, x):
        return self.runner(self.keep(x))


def test_a_module_run_on_another_thread_leaves_every_value_unread():
    """Another thread's ops are not seen, so a module run on one may write a value unseen."""
    forward = _read(_OnAThread(), torch.randn(3, 4), {"keep"})
    assert "another thread" in forward.unread.get("keep", ""), forward.values


def test_no_op_of_the_table_declares_a_write():
    """The ops the write check skips (`observed.TABLE`) are functional: no argument of theirs is written."""
    assert all(spec.alias_info is None or not spec.alias_info.is_write
               for op in observed_module.TABLE for spec in op._schema.arguments)
