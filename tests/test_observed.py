"""`tensor_engine.observed`: what an eager forward gives the nodes of its module's trace, as the forward uses them."""
import functools
import math
import os
import threading

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.testing._internal.two_tensor import TwoTensor

from tensor_engine import observed as observed_module
from tensor_engine.frontend import _symbolic_trace, canonical_graph
from tensor_engine.observed import LOSSY, observation, observed
from tensor_engine.torch_ops import sinkhorn


class _Mixed(nn.Module):
    """Leaf modules (a linear, a norm), an engine function (`sinkhorn`) and plain torch calls between them;
    ``twice``: the eager forward calls the linear a second time, which a trace taken before the switch does not;
    ``swapped``: the norm reads the linear's output and its input in the other order (one call each way, at two call
    sites), so a count of calls cannot tell which is the traced one."""

    def __init__(self):
        super().__init__()
        self.lin, self.norm, self.twice, self.swapped = nn.Linear(4, 4), nn.LayerNorm(4), False, False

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


def _found(model, x, nodes, leaves=()):
    raw = _symbolic_trace(model, (x,), stack_traces=True, leaf_modules=leaves)
    return observation(model, raw, nodes, (x,))


def _read(model, x, nodes, autocast=False, leaves=()):
    found = _found(model, x, nodes, leaves)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast), observed(found) as forward:
        model(x)
    return forward


def test_an_observed_forward_gives_each_node_its_traced_value():
    """Each node taken at a leaf call making it (the linear's output) or consuming it (sinkhorn's operand) gets the
    value the trace's own execution gives it; one only plain torch calls make and consume (the add read by tanh) is
    unread, saying so."""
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
    """Codex's case: the norm normalises the healthy and the other tensor in the opposite order at run time, the count
    still matching: the call sites differ from the trace's, so neither output is read."""
    torch.manual_seed(0)
    model, x = _Mixed(), torch.randn(3, 4)
    found = _found(model, x, {"norm", "norm_1"})
    model.swapped = True
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert not forward.values and all("is made at" in forward.unread[n] for n in ("norm", "norm_1")), forward.unread


class _Axes(nn.Module):
    """A norm of its input transposed at one call site, along ``axes`` (equal-sized axes: the shape alone is alike)."""

    def __init__(self):
        super().__init__()
        self.norm, self.axes = nn.LayerNorm(4), (1, 2)

    def forward(self, x):
        return self.norm(x.transpose(*self.axes))


@pytest.mark.parametrize("axes", [(1, 2), (0, 1)])
def test_a_call_with_other_literals_than_the_traces_leaves_its_values_unread(axes):
    """Codex's case: call site and call count hold, but the one transpose picks other axes in the eager forward than
    in the trace (an autocast branch): the norm's operand is another layout of the same shape. A torch call a value
    passes through must take the trace's literal arguments."""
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
        self.norm, self.back, self.extra = nn.LayerNorm(4), 1, False

    def forward(self, x):
        d = x.dim() - self.back
        return self.norm(x.transpose(d - 1, d).permute(0, 2, 1) if self.extra else x.transpose(d - 1, d))


@pytest.mark.parametrize("change", [None, "back", "extra"])
def test_a_forward_relaying_a_value_otherwise_than_the_trace_leaves_it_unread(change):
    """Reviewer's cases: axes the trace computes from a size it read (a wildcard once) taken otherwise by the forward,
    and a call the trace has not at a call site it has (a permute after the transpose): the norm's operand is another
    layout of the same shape, so it is unread. Unchanged, it is read."""
    model, x = _Relaid(), torch.randn(4, 4, 4)
    found = _found(model, x, {"transpose"})
    model.back, model.extra = (2 if change == "back" else 1), change == "extra"
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert ("transpose" in forward.values) == (change is None), forward.unread
    assert change is None or "not the trace's" in forward.unread["transpose"]


def _data_set(x):
    x.data = x.data.flip(0).clone()
    return x


def _address_reused(x):
    copy = x.clone()
    address = copy.data_ptr()
    del copy
    held = []
    while len(held) < 64:    # each kept, so the next lands elsewhere
        held.append(x * 2)
        if held[-1].data_ptr() == address:
            return held[-1]
    raise AssertionError("no new tensor took the freed copy's address")


def _swapped(make):
    def change(x):
        made = make(x)
        made.data = torch.zeros_like(x)
        return made
    return change


def _set_then_copied(x):
    x.data = torch.zeros_like(x)
    return x.clone()


def _copied_while_set(x):
    kept = x.data
    x.data = torch.zeros_like(x)
    copy = x.clone()
    x.data = kept
    return copy


def _resized(x, copied=True):
    made = x.clone() if copied else x
    storage = made.untyped_storage()
    size = storage.nbytes()
    storage.resize_(0)    # FSDP's free and regrow, outside dispatch
    storage.resize_(size)
    return made


_ZAPPING = torch.library.Library("tensor_engine_zap", "DEF")
_ZAPPING.define("zap(Tensor x) -> ()")    # writes ``x``, its schema not declaring it
_ZAPPING.impl("zap", lambda x: (x.zero_(), None)[1], "CompositeExplicitAutograd")


def _zapped(x):
    copy = x.clone()
    torch.ops.tensor_engine_zap.zap(copy)
    return copy


def _self_copied(x):
    copy = x.clone()
    return copy.copy_(copy)


def _regrown(x):
    copy = x.clone()
    address = copy.data_ptr()
    copy.untyped_storage().resize_(0)    # freed outside dispatch
    held = []
    while len(held) < 2000:    # each kept, so the next lands elsewhere
        held.append(torch.empty_like(copy))
        if held[-1].data_ptr() == address:
            copy.data = held[-1]    # unwritten: only its allocation tells
            return copy
    raise AssertionError("no new tensor took the freed copy's address")


_HELD = []


def _rounded_twice(x):
    _HELD[:] = [bf16 := x.to(torch.bfloat16), bf16.to(torch.float16)]    # each link held
    return _HELD[1].to(torch.float32)


def _chained(x):
    _HELD[:] = [detached := x.detach(), detached.clone()]    # each link held: an operand is held weakly
    return _HELD[1].view_as(x)


_DELIVERED = {"transposed": lambda x: x.transpose(0, 1), "flipped": lambda x: x.flip(0),
              "transposed_copy": lambda x: x.transpose(1, 2).contiguous(),
              "copied_transposed": lambda x: torch.empty_like(x).copy_(x.transpose(1, 2)),
              "written": lambda x: x.mul_(2), "written_copy": lambda x: x.mul_(2).clone(),
              "copy_written": lambda x: x.clone().mul_(2), "data_set": _data_set,
              "negated_view": torch._neg_view,
              "reinterpreted": lambda x: x.view(torch.int32).to(x.dtype),
              "restrided_alike": lambda x: x.as_strided(x.shape, x.stride(), x.storage_offset()),
              "view_swapped": _swapped(lambda x: x.view_as(x)), "copy_swapped": _swapped(torch.clone),
              "broadcast_copy": lambda x: torch.ops.aten.copy(torch.empty(3, *x.shape), x),
              "set_then_copied": _set_then_copied, "self_copied": _self_copied, "regrown": _regrown,
              "copied_while_set": _copied_while_set, "rounded_twice": _rounded_twice, "resized": _resized,
              "resized_passed": lambda x: _resized(x, copied=False), "zapped": _zapped,
              "same": lambda x: x.view_as(x), "copied": lambda x: x.clone(),
              "chained": _chained}


@pytest.mark.parametrize("delivered", _DELIVERED)
@pytest.mark.parametrize("hook", ["pre", "post"])
def test_a_hook_delivering_another_operand_than_its_callers_leaves_every_value_unread(hook, delivered):
    """Codex's case: a pre-hook gave the norm its operand transposed along equal-sized axes (its calls are no node's,
    and a view uses no storage), so the norm's operand was taken under the traced node though the trace's has the
    other layout; so too a forward hook giving the caller another output, and (reviewer's cases) a copy of another
    view of it alike in shape and strides, or a copy of it written before or after; and a tensor given other storage
    in place (``.data``), a negated view, a cast of its bits reinterpreted; and a tensor alike in storage and layout
    that no whole view or copy made (an ``as_strided``); a whole view or copy given other storage after (``.data``),
    a copy broadcasting it, a copy of it given other storage first (or only while copied), a copy of itself, a copy
    whose storage was freed outside dispatch and allocated again or resized (FSDP's free and regrow), or itself
    resized, a copy an op of no known semantics wrote, and casts rounding it twice. The tensor passed, a
    whole view of it (``view_as``'s, as an autograd function returning its input makes, FSDP's), a whole copy of it, or
    a chain of them is the same operand."""
    model, x = _Axes(), torch.randn(4, 4, 4)
    found = _found(model, x, {"transpose", "norm"})
    change = _DELIVERED[delivered]
    if hook == "pre":
        model.norm.register_forward_pre_hook(lambda module, args: (change(args[0]),))
    else:
        model.norm.register_forward_hook(lambda module, args, output: change(output))
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if delivered in ("same", "copied", "chained"):
        assert set(forward.values) == {"transpose", "norm"}, forward.unread
    else:
        assert not forward.values and all("hooks delivered other operands" in forward.unread[n]
                                          for n in ("transpose", "norm")), forward.unread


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


class _ForeachCopied(nn.Module):
    """The kept input copied into a BF16 buffer by an op giving no result (a foreach copy, as a wrapper's copy-in)."""

    def __init__(self):
        super().__init__()
        self.keep = nn.Identity()

    def forward(self, x):
        x = self.keep(x)
        buffer = torch.empty(x.shape, dtype=torch.bfloat16)
        torch._foreach_copy_([buffer], [x])
        return buffer.float() * 2


def test_an_op_writing_a_narrower_operand_rounds_what_it_reads():
    """Reviewer's case: an op giving no tensor result logged no use of its operand, though it writes it rounded into
    another (a foreach copy into BF16): its written operands are results too, so the read is unread."""
    forward = _read(_ForeachCopied(), torch.randn(1, 4), {"keep"})
    assert not forward.values and "used it as" in forward.unread["keep"], forward.unread


class _EmptyCopy(nn.Module):
    """The kept input copied into a buffer of no elements beside its use by a linear."""

    def __init__(self):
        super().__init__()
        self.keep, self.lin = nn.Identity(), nn.Linear(4, 4)

    def forward(self, x):
        x = self.keep(x)
        torch.empty(0, 4).copy_(x)
        return self.lin(x)


def test_a_copy_into_no_elements_is_no_copy():
    """Reviewer's case: a copy op into an empty destination gives no result to carry its operand into (it crashed the
    observer); its operand is read as passed."""
    forward = _read(_EmptyCopy(), torch.randn(1, 4), {"keep"})
    assert forward.values["keep"].dtype == torch.float32, forward.unread


class _Cast(nn.Module):
    """The kept input cast along ``dtypes`` before an FP32 linear."""

    def __init__(self, dtypes):
        super().__init__()
        self.keep, self.lin, self.dtypes = nn.Identity(), nn.Linear(4, 4), dtypes

    def forward(self, x):
        x = self.keep(x)
        for dtype in self.dtypes:
            x = x.to(dtype)
        return self.lin(x.float())


@pytest.mark.parametrize(("source", "dtypes", "read"), [
    (torch.float32, (torch.int32,), None), (torch.float32, (torch.bool,), None),
    (torch.float32, (torch.float16, torch.bfloat16), None), (torch.bfloat16, (torch.float16,), torch.float16),
    (torch.int64, (torch.int8,), None), (torch.int64, (torch.bool,), None), (torch.int64, (torch.float32,), None),
    (torch.complex64, (torch.float32,), None),
    (torch.int8, (torch.int16, torch.float32), torch.int8), (torch.float32, (torch.bfloat16,), torch.bfloat16),
    (torch.float8_e4m3fnuz, (torch.float8_e4m3fn,), torch.float8_e4m3fn),
    (torch.float8_e5m2, (torch.float8_e5m2fnuz,), torch.float8_e5m2fnuz),
    (torch.float16, (torch.bfloat16, torch.float16), None)])
def test_a_cast_reads_its_operand_at_the_one_dtype_rounding_it(source, dtypes, read):
    """An exact cast keeps its operand; one floating rounding reads it there (to finer steps but a smaller range, BF16
    to FP16; a larger least subnormal; no infinity); any other change leaves it unread: a cast to an integer or bool,
    an integer narrowed or past a float's exact range, a complex value cast real, two roundings (FP16 to BF16 and
    back: 65504 becomes 65536, then inf)."""
    x = (torch.randn(1, 4) * 300).to(source) if source.is_floating_point or source.is_complex else \
        torch.tensor([[300, -7, 2 ** 24 + 1, 5]]).clamp(torch.iinfo(source).min, torch.iinfo(source).max).to(source)
    forward = _read(_Cast(dtypes), x, {"keep"})
    if read is None:
        assert not forward.values and "used it as" in forward.unread["keep"], forward.unread
    else:
        assert forward.values["keep"].dtype == read, forward.unread


def test_a_new_tensor_at_a_freed_copys_address_is_no_copy():
    """Reviewer's case: a forward hook copied the output, freed the copy and gave the caller a new tensor the allocator
    put at the copy's address, so it matched the copy's record. A copy's storage allocated again since is no copy."""
    model, x = _Axes(), torch.randn(4, 4, 4)
    found = _found(model, x, {"norm"})
    model.norm.register_forward_hook(lambda module, args, output: _address_reused(output))
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert not forward.values and "hooks delivered other operands" in forward.unread["norm"], forward.unread


class _Inferred(nn.Module):
    """A buffer made under inference mode (no version counter), passed to a leaf call."""

    def __init__(self):
        super().__init__()
        with torch.inference_mode():
            self.register_buffer("shift", torch.ones(4))
        self.keep, self.lin = nn.Identity(), nn.Linear(4, 4)

    def forward(self, x):
        return self.lin(x) + self.keep(self.shift)


def test_an_inference_tensor_passed_to_a_call_is_read():
    """Reviewer's case: the hooks read each passed tensor's version counter, which an inference tensor lacks, so the
    observer raised on it."""
    forward = _read(_Inferred(), torch.randn(1, 4), {"lin"})
    assert set(forward.values) == {"lin"}, forward.unread


def test_a_copy_reinterpreted_as_another_dtype_is_no_copy():
    """Reviewer's case: a forward hook gave the caller a copy of a BF16 output viewed as FP16 (same size, other
    numbers): the copy's source dtype matched, its dtype was not checked."""
    model, x = _Axes().to(torch.bfloat16), torch.randn(4, 4, 4, dtype=torch.bfloat16)
    found = _found(model, x, {"norm"})
    model.norm.register_forward_hook(lambda module, args, output: output.clone().view(torch.float16))
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert not forward.values and "hooks delivered other operands" in forward.unread["norm"], forward.unread


class _Reinterpreted(nn.Module):
    """The kept input's bits viewed as integers and shifted before a linear."""

    def __init__(self):
        super().__init__()
        self.keep, self.lin = nn.Identity(), nn.Linear(4, 4)

    def forward(self, x):
        return self.lin((self.keep(x).view(torch.int32) >> 1).float())


def test_a_view_of_a_values_bits_as_another_dtype_leaves_it_unread():
    """Reviewer's case: a view rereading a value's bits as another dtype recorded no use, so the value read as passed
    though the forward uses other numbers."""
    forward = _read(_Reinterpreted(), torch.randn(1, 4), {"keep"})
    assert not forward.values and "used it as" in forward.unread["keep"], forward.unread


class _Rotated(nn.Module):
    """A rotary embedding's form: the kept value viewed as complex pairs, rotated, viewed real again."""

    def __init__(self):
        super().__init__()
        self.keep, self.lin = nn.Identity(), nn.Linear(8, 4)

    def forward(self, x):
        rotated = torch.view_as_complex(self.keep(x).reshape(2, 4, 2)) * torch.polar(torch.ones(4), torch.arange(4.0))
        return self.lin(torch.view_as_real(rotated).flatten(-2))


class _ComplexSum(nn.Module):
    """The kept value viewed as complex pairs, summed at a narrower complex dtype."""

    def __init__(self):
        super().__init__()
        self.keep, self.lin = nn.Identity(), nn.Linear(4, 4)

    def forward(self, x):
        summed = torch.view_as_complex(self.keep(x).reshape(1, 2, 2)).cumsum(1, dtype=torch.complex64)
        return self.lin(torch.view_as_real(summed).flatten(-2))


def test_an_op_narrowing_a_complex_view_leaves_its_value_unread():
    """Reviewer's case: an FP64 value viewed as complex pairs and summed at complex64 is used at FP32, but narrowing
    was weighed on floating dtypes only, so it read as passed."""
    forward = _read(_ComplexSum(), torch.randn(1, 4, dtype=torch.float64), {"keep"})
    assert not forward.values and LOSSY in forward.unread["keep"], forward.unread


class _Widened(nn.Module):
    """The kept complex value's bits viewed as FP64 before a linear."""

    def __init__(self):
        super().__init__()
        self.keep, self.lin = nn.Identity(), nn.Linear(4, 4)

    def forward(self, x):
        return self.lin(self.keep(x).view(torch.float64).float())


def test_a_complex_view_as_another_real_dtype_leaves_it_unread():
    """The refusing side of complex views: complex64 viewed as FP64 rereads its bits."""
    forward = _read(_Widened(), torch.randn(1, 4, dtype=torch.complex64), {"keep"})
    assert not forward.values and "used it as" in forward.unread["keep"], forward.unread


def test_a_view_as_complex_pairs_reads_its_value_as_passed():
    """Reviewer's case: a view of a value as complex pairs of its own dtype, as rotary embeddings take, keeps its
    numbers but was refused as a reinterpretation of its bits."""
    forward = _read(_Rotated(), torch.randn(2, 8), {"keep"})
    assert forward.values["keep"].dtype == torch.float32, forward.unread


class _Part(nn.Module):
    """A part of the kept complex value, rounded to FP32, before a linear."""

    def __init__(self, part):
        super().__init__()
        self.keep, self.lin, self.part = nn.Identity(), nn.Linear(4, 4), part

    def forward(self, x):
        return self.lin(getattr(self.keep(x), self.part).float())


@pytest.mark.parametrize("part", ["real", "imag"])
def test_a_rounded_part_of_a_complex_value_leaves_it_unread(part):
    """Reviewer's case: a complex FP64 value's imaginary part rounded to FP32 read as the value cast to FP32, which
    keeps its real part."""
    forward = _read(_Part(part), torch.randn(1, 4, dtype=torch.complex128), {"keep"})
    assert not forward.values and LOSSY in forward.unread["keep"], forward.unread


class _RealPart(nn.Module):
    """The kept value's real part before a linear."""

    def __init__(self):
        super().__init__()
        self.keep, self.lin = nn.Identity(), nn.Linear(4, 4)

    def forward(self, x):
        return self.lin(self.keep(x).real)


def test_a_hook_casting_a_real_value_complex_delivers_another_operand():
    """Reviewer's case: a forward hook gave the caller its output cast to complex, a whole copy of another kind than the
    traced value's, and it was taken as delivered."""
    model, x = _RealPart(), torch.randn(1, 4)
    found = _found(model, x, {"keep"})
    model.keep.register_forward_hook(lambda module, args, output: output.to(torch.complex64))
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert not forward.values and "hooks delivered other operands" in forward.unread["keep"], forward.unread


class _Ordered(nn.Module):
    """A norm of its input transposed then flipped, or (``swapped``) flipped then transposed, on one line."""

    def __init__(self):
        super().__init__()
        self.norm, self.swapped = nn.LayerNorm(4), False

    def forward(self, x):
        return self.norm(x.flip(1).transpose(1, 2) if self.swapped else x.transpose(1, 2).flip(1))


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
        self.turn, self.norm = _Turn(), nn.LayerNorm(4)

    def forward(self, x):
        return self.norm(self.turn(x).as_strided_((4, 4, 4), (16, 4, 1)))


def test_an_in_place_call_is_compared_on_the_operands_it_is_passed():
    """Reviewer's case: a call's operands were logged after it ran, so an in-place restride logged one layout whatever
    it was passed (the leaf's view of the input, or a copy of it), though their values differ."""
    model, x = _Restrided(), torch.randn(4, 4, 4)
    found = _found(model, x, {"norm"}, leaves=("turn",))
    for copied in (False, True):
        model.turn.copied = copied
        with torch.no_grad(), observed(found) as forward:
            model(x)
        assert ("norm" in forward.values) != copied, forward.unread
    assert "not the trace's" in forward.unread["norm"]


def test_calls_in_another_order_at_one_call_site_leave_the_value_unread():
    """Codex's case: the calls at a site were kept by function and their tensors by shape, so a flip and a transpose
    of equal-sized axes in either order compared equal. They are kept in order, each tensor with its strides and the
    call making it."""
    model, x = _Ordered(), torch.randn(4, 4, 4)
    found = _found(model, x, {"flip"})
    for swapped in (False, True):
        model.swapped = swapped
        with torch.no_grad(), observed(found) as forward:
            model(x)
        assert ("flip" in forward.values) != swapped, forward.unread
    assert "not the trace's" in forward.unread["flip"]


def test_another_hooks_calls_are_not_the_forwards():
    """Reviewer's case: a wrapper's hook on the norm (FSDP's unshard) makes torch calls at the norm's call site, where
    the transpose the norm reads is made: they are no call of the forward, which still reads the value. The hook's code
    is a library's (its frames are no user call site), as FSDP's is."""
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
        self.keep, self.lin, self.other = nn.Identity(), nn.Linear(4, 4), False

    def forward(self, x):
        a = x + 1
        b = x - 1
        return self.lin(self.keep(torch.relu(b if self.other else a)))


@pytest.mark.parametrize("other", [False, True])
def test_a_call_taking_a_value_made_by_another_call_leaves_it_unread(other):
    """A call's tensor made at another call site was logged as made elsewhere, whichever call made it, so the
    rectifier of the other value matched the trace's: each tensor is logged by the call made it."""
    model, x = _Branched(), torch.randn(2, 4)
    found = _found(model, x, {"keep"})
    model.other = other
    with torch.no_grad(), observed(found) as forward:
        model(x)
    if other:
        assert not forward.values and "are not the trace's" in forward.unread["keep"], forward.unread
    else:
        assert "keep" in forward.values, forward.unread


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
        self.body, self.norm = _Switched(), nn.LayerNorm(4)

    def forward(self, x):
        return self.norm(self.body(x).transpose(0, 1))


@pytest.mark.parametrize("declared", [False, True])
def test_a_modules_other_executor_is_checked_by_its_calls_alone_where_declared(declared):
    """The trained forward runs a module's training executor where the trace ran its reference path: the torch calls
    inside differ, so a value computed through it is unread, unless the module is declared an executor (checked
    elsewhere to compute the traced function), whose calls alone are then checked; the calls after it still are."""
    model, x = _Executed(), torch.randn(4, 4)
    raw = _symbolic_trace(model, (x,), stack_traces=True)
    found = observation(model, raw, {"transpose"}, (x,), ("body",) if declared else ())
    model.body.fast = True
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert ("transpose" in forward.values) == declared, forward.unread


class _Narrowed(nn.Module):
    """A linear consuming its input, a norm consuming the linear's output: under BF16 autocast the linear rounds its
    operand to BF16 before using it, the norm runs in FP32."""

    def __init__(self):
        super().__init__()
        self.lin, self.norm = nn.Linear(4, 4), nn.LayerNorm(4)

    def forward(self, x):
        return self.norm(self.lin(x))


@pytest.mark.parametrize("autocast", [False, True])
def test_an_operand_a_call_narrows_is_read_narrowed(autocast):
    """Codex's case: copies [1.001, -1, 1, -1] have a nonzero mean in FP32 but none once rounded to BF16, which the
    linear uses under autocast: the operand read is what it uses."""
    model, x = _Narrowed(), torch.tensor([[1.001, -1.0, 1.0, -1.0]])
    forward = _read(model, x, {"x"}, autocast)
    assert forward.values["x"].sum().item() == (0.0 if autocast else pytest.approx(0.001, rel=1e-3))
    assert forward.values["x"].dtype == (torch.bfloat16 if autocast else torch.float32)


class _Both(nn.Module):
    """A call using its operand both as passed and narrowed: the add reads it in FP32, the linear in BF16."""

    def __init__(self):
        super().__init__()
        self.inner = nn.Linear(4, 4)

    def forward(self, x):
        return self.inner(x) + x


class _Outer(nn.Module):
    def __init__(self):
        super().__init__()
        self.both = _Both()

    def forward(self, x):
        return self.both(x)


def test_an_operand_used_both_as_passed_and_narrowed_is_unread():
    forward = _read(_Outer(), torch.randn(2, 4), {"x"}, autocast=True, leaves=("both",))
    assert not forward.values and "used it as" in forward.unread["x"], forward.unread


class _Copied(nn.Module):
    """A call narrowing its operand with no cast: it copies it into a BF16 buffer, then works in FP32."""

    def forward(self, x):
        return torch.empty(x.shape, dtype=torch.bfloat16).copy_(x).float() * 2


class _CopiedOuter(nn.Module):
    def __init__(self):
        super().__init__()
        self.copied = _Copied()

    def forward(self, x):
        return self.copied(x)


def test_an_operand_copied_into_a_narrower_tensor_is_read_narrowed():
    """Reviewer's case: only a cast counted as narrowing, so an operand copied into a BF16 tensor read as passed. A
    copy into a buffer (`copy_`) is a cast of it too."""
    forward = _read(_CopiedOuter(), torch.tensor([[1.001, -1.0, 1.0, -1.0]]), {"x"}, leaves=("copied",))
    assert forward.values["x"].dtype == torch.bfloat16 and forward.values["x"].sum().item() == 0.0, forward.unread


_LIBRARY_SEMANTICS = torch.library.Library("tensor_engine_semantics", "DEF")
_LIBRARY_SEMANTICS.define("doubled_half(Tensor x) -> Tensor")
_LIBRARY_SEMANTICS.impl("doubled_half", lambda x: (x * 2).to(torch.bfloat16), "CompositeExplicitAutograd")


_EQUAL = {"maximum": lambda x: torch.maximum(x, torch.zeros(x.shape)),
          "add_zeros": lambda x: x + torch.zeros(x.shape),
          "mul_ones": lambda x: x * torch.ones(x.shape),
          "all_true": lambda x: torch.where(torch.ones(x.shape, dtype=torch.bool), x, torch.zeros(x.shape)),
          "clamped": lambda x: torch.clamp(x, -50, 50),
          "add_int_zeros": lambda x: x + torch.zeros(x.shape, dtype=torch.long),
          "mul_int_ones": lambda x: x * torch.ones(x.shape, dtype=torch.long),
          "nan_to_num": torch.nan_to_num,     # equal on every finite operand, so on any random draw
          "clamped_infinite": lambda x: torch.clamp(x, -math.inf, math.inf),
          "threshold": lambda x: nn.functional.threshold(x, -math.inf, 0.0)}


class _Equal(nn.Module):
    """``op`` on the kept input: an FP32 op giving the input's values back on it but no copy of it (`_EQUAL`) read by a
    BF16 linear, or an op computing in FP32 that casts only its result."""

    def __init__(self, op):
        super().__init__()
        self.keep, self.lin, self.op = nn.Identity(), nn.Linear(4, 4), op

    def forward(self, x):
        x = self.keep(x)
        if self.op in _EQUAL:
            return self.lin(_EQUAL[self.op](x).to(torch.bfloat16).float())
        return torch.ops.tensor_engine_semantics.doubled_half(x).float()


@pytest.mark.parametrize("op", _EQUAL)
def test_an_op_whose_result_equals_its_operand_by_chance_reads_it_whole(op):
    """Codex's and the reviewer's cases: a result equal to the operand (a maximum against smaller values, an add of
    zeros, a product with ones, either of them integer, an all-true select, a clamp past its values) counted as a
    copy, so the BF16 cast after it read the operand narrowed; random draws could not tell (``nan_to_num``, an
    infinite clamp or threshold equal it on every finite draw). Only a copy, cast or view op (`COPIES`, `VIEWS`) passes
    its use on."""
    forward = _read(_Equal(op), torch.rand(1, 4) + 0.5, {"x"})
    assert forward.values["x"].dtype == torch.float32, forward.unread


def test_an_op_of_no_known_semantics_giving_a_narrower_result_leaves_its_operand_unread():
    """An op computing in FP32 and casting only its result, or rounding its operand first: not told apart."""
    forward = _read(_Equal("doubled_half"), torch.rand(1, 4) + 0.5, {"x"})
    assert not forward.values and "used it as" in forward.unread["x"], forward.unread


class _Streamed(nn.Module):
    """An FP32 stream expanded from the input, taken by a leaf call (``keep``) and read by a linear through a reshape
    that copies it (the expanded stream is not contiguous); ``also``: an FP32 sum reads it too."""

    def __init__(self, also=False):
        super().__init__()
        self.keep, self.out, self.also = nn.Identity(), nn.Linear(8, 4), also

    def forward(self, x):
        stream = self.keep(x.unsqueeze(-2).expand(-1, 2, -1))
        return self.out(stream.flatten(-2)) + (stream.sum() if self.also else 0)


@pytest.mark.parametrize("autocast, also", [(False, False), (True, False), (True, True)])
def test_a_node_read_through_a_copying_reshape_is_read_as_that_reader_uses_it(autocast, also):
    """The release case: DeepSeek's stream reaches the linear computing its mixing logits through a flatten, which no
    observer sees and which copies it. The value is taken once and every use of it, through views and copies, counts:
    narrowed by the linear under autocast it is read narrowed; read in FP32 too, unread."""
    model, x = _Streamed(also), torch.tensor([[1.001, -1.0, 1.0, -1.0]])
    forward = _read(model, x, {"expand"}, autocast)
    if also:
        assert not forward.values and "used it as" in forward.unread["expand"], forward.unread
    else:
        assert forward.values["expand"].dtype == (torch.bfloat16 if autocast else torch.float32), forward.unread


class _Weighted(nn.Module):
    """A parameter passed to a linear as its input: under autocast the linear narrows it."""

    def __init__(self):
        super().__init__()
        self.w, self.lin = nn.Parameter(torch.tensor([1.001, -1.0, 1.0, -1.0])), nn.Linear(4, 4)

    def forward(self, x):
        return self.lin(self.w) + x


def test_a_parameter_narrowed_by_its_reader_is_read_narrowed():
    """Reviewer's case: operands were kept only when exactly `torch.Tensor`, so a parameter's uses went unlogged and it
    read as passed though the linear used it in BF16."""
    forward = _read(_Weighted(), torch.randn(1, 4), {"w"}, autocast=True)
    assert forward.values["w"].dtype == torch.bfloat16, forward.unread


class _Written(nn.Module):
    def __init__(self):
        super().__init__()
        self.keep = nn.Identity()

    def forward(self, x):
        h = self.keep(x * 2)
        return h.add_(1)


def test_a_value_written_in_place_after_it_is_taken_is_unread():
    forward = _read(_Written(), torch.randn(1, 4), {"mul"})
    assert not forward.values and "written in place" in forward.unread["mul"], forward.unread


_LIBRARY = torch.library.Library("tensor_engine_tests", "DEF")
_LIBRARY.define("halves(Tensor x, int full) -> (Tensor, Tensor)")
_LIBRARY.define("halves_view(Tensor(a) x) -> (Tensor, Tensor(a))")
_FULL = {"new": lambda x: x * 2, "copy": lambda x: x.clone(), "mask": lambda x: x > 0}
_LIBRARY.define("masked_view(Tensor(a) x) -> (Tensor(a), Tensor)")
_LIBRARY.impl("halves", lambda x, full: (x.to(torch.bfloat16), _FULL[list(_FULL)[full]](x)),
              "CompositeExplicitAutograd")
_LIBRARY.impl("halves_view", lambda x: (x.to(torch.bfloat16), x.view(x.shape)), "CompositeExplicitAutograd")
_LIBRARY.impl("masked_view", lambda x: (x.view(x.shape), x > 0), "CompositeExplicitAutograd")
_LIBRARY.define("negated(Tensor x) -> Tensor")
_LIBRARY.impl("negated", lambda x: x.bfloat16().neg().float(), "CompositeExplicitAutograd")


class _Negated(nn.Module):
    """An opaque kernel negating the kept input in BF16, giving FP32."""

    def __init__(self):
        super().__init__()
        self.keep, self.lin = nn.Identity(), nn.Linear(4, 4)

    def forward(self, x):
        return self.lin(torch.ops.tensor_engine_tests.negated(self.keep(x)))


def test_an_opaque_kernel_reading_its_operand_leaves_it_unread():
    """An op of no known semantics giving an FP32 result read its FP32 operand as passed, though it rounds it to BF16
    first: a read is known only through an op of the table."""
    forward = _read(_Negated(), torch.randn(1, 4), {"keep"})
    assert not forward.values and "no known semantics" in forward.unread["keep"], forward.unread


class _Halved(nn.Module):
    """An op giving ``x`` in BF16 beside ``full``: a new FP32 tensor, a copy of it, a mask of it, or a view of it."""

    def __init__(self, full):
        super().__init__()
        self.keep, self.full = nn.Identity(), full

    def forward(self, x):
        x = self.keep(x)
        ops = torch.ops.tensor_engine_tests
        low, high = ops.halves_view(x) if self.full == "view" else ops.halves(x, list(_FULL).index(self.full))
        return low.float() + high


@pytest.mark.parametrize("full", [*_FULL, "view"])
def test_an_op_giving_a_narrower_and_a_full_result_uses_its_operand_both_ways(full):
    """Reviewers' cases: one narrower result marked every operand narrowed, though the op also reads it whole (an FP32
    result, an integer one); and, the full result a copy or a view of it, the narrowed use was dropped for the full
    one's (the downstream add reads a view at FP32, a copy through its carrier)."""
    forward = _read(_Halved(full), torch.randn(1, 4), {"x"})
    assert not forward.values and "used it as" in forward.unread["x"], forward.unread


class _MaskedView(nn.Module):
    def __init__(self):
        super().__init__()
        self.keep = nn.Identity()

    def forward(self, x):
        view, mask = torch.ops.tensor_engine_tests.masked_view(self.keep(x))
        return view.to(torch.bfloat16).float() + mask


def test_a_mask_beside_a_view_reads_its_operand_whole():
    """Reviewer's case: an op giving a view and a mask recorded no use of its own, so the view's later BF16 cast alone
    read the operand narrowed, though the mask read it in FP32."""
    forward = _read(_MaskedView(), torch.randn(1, 4), {"x"})
    assert not forward.values and "used it as" in forward.unread["x"], forward.unread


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
    assert not forward.values and "with no storage of its own" in forward.unread["x"], forward.unread


@pytest.mark.parametrize("backend, precision, device, reduced", [
    (None, None, "cpu", False), (None, None, "cuda", False), (("mkldnn", "matmul"), "bf16", "cpu", True),
    (("mkldnn",), "bf16", "cpu", True), ((), "tf32", "cpu", True), (("mkldnn", "conv"), "ieee", "cpu", False),
    (("cuda", "matmul"), "tf32", "cuda", True), (("cudnn", "conv"), "tf32", "cuda", True),
    (("cudnn", "rnn"), "tf32", "cpu", False), ((), None, "mps", True)])
def test_a_reduced_fp32_precision_is_seen_on_its_devices(monkeypatch, backend, precision, device, reduced):
    """Reviewer's case: oneDNN's BF16 fp32 precision rounded a CPU matmul's operands, unseen: each backend's
    ``fp32_precision`` (or its parent's) counts on its device; a device of no known backends counts as reduced."""
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    if precision is not None:
        monkeypatch.setattr(functools.reduce(getattr, backend, torch.backends), "fp32_precision", precision)
    assert observed_module._reduced(device) == reduced


@pytest.mark.parametrize("precision", ["medium", "high"])
def test_a_legacy_matmul_precision_is_seen_on_the_cpu(precision):
    """``set_float32_matmul_precision`` sets oneDNN's matmul precision (BF16, TF32)."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        assert observed_module._reduced("cpu")
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize("reduced", [False, True])
def test_an_op_run_at_a_reduced_precision_leaves_every_value_unread(monkeypatch, reduced):
    """The flags as `_reduced` reads them at each op: one op rounding refuses every value."""
    monkeypatch.setattr(observed_module, "_reduced", lambda device: reduced)
    forward = _read(_Mixed(), torch.randn(3, 4), {"lin", "unflatten"})
    assert (not forward.values and "reduced precision" in forward.unread["lin"]) == reduced, forward.unread


class _ComplexProduct(nn.Module):
    def __init__(self):
        super().__init__()
        self.keep = nn.Identity()

    def forward(self, x):
        return self.keep(x) @ x


@pytest.mark.parametrize("reduced", [False, True])
def test_a_complex64_op_at_a_reduced_precision_leaves_its_value_unread(monkeypatch, reduced):
    """Reviewer's case: TF32 rounds complex64 matmuls too."""
    monkeypatch.setattr(observed_module, "_reduced", lambda device: reduced)
    forward = _read(_ComplexProduct(), torch.randn(4, 4, dtype=torch.complex64), {"keep"})
    assert ("keep" in forward.values) != reduced, forward.unread


_HALF = torch.ones(1, 4, dtype=torch.bfloat16)


class _Promoted(nn.Module):
    """An integer value added to a BF16 tensor: the kernel casts it to their common dtype, BF16."""

    def __init__(self):
        super().__init__()
        self.keep, self.lin = nn.Identity(), nn.Linear(4, 4)

    def forward(self, x):
        return self.lin((self.keep(x) + _HALF).float())


@pytest.mark.parametrize("dtype, value, read", [(torch.int16, 257, False), (torch.int8, 100, True)])
def test_an_integer_promoted_to_a_narrow_float_is_read_at_it(dtype, value, read):
    """Reviewer's case: int16 + bf16 was read as int16 exact (the computation dtype, FP32), though the kernel casts
    257 to BF16's 256; an int8 fits BF16."""
    forward = _read(_Promoted(), torch.full((2, 4), value, dtype=dtype), {"keep"})
    if read:
        assert torch.equal(forward.values["keep"], torch.full((2, 4), value, dtype=dtype)), forward.unread
    else:
        assert "changed past one floating rounding" in forward.unread["keep"], forward.values


class _Uncompared(nn.Module):
    """``extra``: the eager forward doubles ``x`` on a line the trace makes no call at."""

    def __init__(self):
        super().__init__()
        self.lin, self.extra = nn.Linear(4, 4), False

    def forward(self, x):
        if self.extra:
            x = x * 2
        return self.lin(x + 1)


class _InPlace(nn.Module):
    """``extra``: the eager forward doubles a value in place, the call returning its operand."""

    def __init__(self):
        super().__init__()
        self.lin, self.extra = nn.Linear(4, 4), False

    def forward(self, x):
        h = x * 1
        if self.extra:
            h.mul_(2)
        return self.lin(h + 1)


class _CastChain(nn.Module):
    """``extra``: the eager forward casts the value to FP32 straight, skipping the trace's BF16 rounding."""

    def __init__(self):
        super().__init__()
        self.lin, self.extra = nn.Linear(4, 4), False

    def forward(self, x):
        h = x * 1
        rounded = h.to(torch.bfloat16)
        return self.lin((h if self.extra else rounded).to(torch.float32) + 1)


@pytest.mark.parametrize("model", [_Uncompared, _InPlace, _CastChain])
@pytest.mark.parametrize("extra", [False, True])
def test_a_call_only_the_forward_makes_leaves_its_value_unread(model, extra):
    """Reviewer's cases, false reads once a constant's maker, an operand a call returns, or a cast kept another
    call's lineage: a call the trace does not make, before the value's own, changes the lineage it is read by."""
    model, x = model(), torch.randn(2, 4)
    found = _found(model, x, {"add"})
    model.extra = extra
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert ("add" in forward.values) != extra, forward.unread


_STATS, _TARGET = torch.ones(4), torch.tensor([1, 3])
_LEGIT = torch.ops.aten._native_batch_norm_legit
_TABLED = {"batch_norm": lambda h: F.batch_norm(h, _STATS, _STATS), "pad": lambda h: F.pad(h, (1, 1)),
           "flip": lambda h: h.flip(0), "roll": lambda h: h.roll(1, 0), "repeat": lambda h: h.repeat(2, 1),
           "tril": torch.tril, "nll_loss": lambda h: F.nll_loss(h, _TARGET),
           "legit": lambda h: _LEGIT(h, None, None, torch.zeros(4), torch.ones(4), True, 0.1, 1e-5),
           "legit_no_stats": lambda h: _LEGIT.no_stats(h, None, None, True, 0.1, 1e-5),
           "legit_no_training": lambda h: torch.ops.aten._native_batch_norm_legit_no_training(
               h, None, None, _STATS, _STATS, 0.1, 1e-5),
           "dropout": lambda h: torch.native_dropout(h, 0.5, True), "complex": lambda h: torch.complex(h, h),
           "polar": lambda h: torch.polar(h.abs(), h)}


class _Tabled(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.keep, self.op = nn.Identity(), op

    def forward(self, x):
        return self.op(self.keep(x))


@pytest.mark.parametrize("op", _TABLED)
def test_an_op_of_the_table_reads_its_operand(op):
    """Reviewer's cases: ops reading or rearranging a value at its own dtype were outside the table, so a CNN's norm
    input or a log-softmax was unread."""
    forward = _read(_Tabled(_TABLED[op]), torch.randn(2, 4), {"keep"})
    assert "keep" in forward.values, forward.unread


def test_a_value_filled_into_a_narrower_tensor_is_read_at_its_dtype():
    """``masked_fill`` casts its value into ``self``'s dtype (`INTO`)."""
    half = _STATS.bfloat16()
    forward = _read(_Tabled(lambda h: half.masked_fill(half > 0, h[0, 0])), torch.randn(2, 4) + 1 / 3, {"keep"})
    assert getattr(forward.values.get("keep"), "dtype", None) == torch.bfloat16, forward.unread


class _RunningStats(nn.Module):
    """A batch norm's running mean read beside the norm updating it in training."""

    def __init__(self):
        super().__init__()
        self.keep, self.bn, self.lin = nn.Identity(), nn.BatchNorm1d(4), nn.Linear(4, 4)

    def forward(self, x):
        mean = self.keep(self.bn.running_mean)
        return self.lin(self.bn(x) + mean)


def test_running_statistics_a_norm_updates_undeclared_are_unread():
    """Reviewer's case: ``native_batch_norm`` writes its running statistics in training, which its schema does not
    declare, so the mean was read as before the update."""
    forward = _read(_RunningStats(), torch.randn(3, 4), {"keep"})
    assert "keep" not in forward.values, forward.values


def _on_a_thread(h):
    thread = threading.Thread(target=lambda: h.untyped_storage().resize_(h.untyped_storage().nbytes() + 4096))
    thread.start()
    thread.join()


_MOVES = {"resize": lambda h: h.untyped_storage().resize_(h.untyped_storage().nbytes() + 4096),
          "share": torch.Tensor.share_memory_, "share_filename": lambda h: h.untyped_storage()._share_filename_cpu_(),
          "dispatched": lambda h: h.resize_(h.numel() + 1024), "regrown": lambda h: h.resize_(0).resize_(3, 4),
          "empty_view": lambda h: h[:0].resize_(3, 4).mul_(1), "storage_fill": lambda h: h.untyped_storage().fill_(0),
          "strided_empty": lambda h: h[:0].as_strided((3, 4), (4, 1)).mul_(1), "thread": _on_a_thread,
          "out_empty": lambda h: torch.add(h, 1, out=h[:0]),
          "set_view": lambda h: torch.empty(0).set_(h.untyped_storage(), 0, (3, 4)).mul_(1),
          "set_grown": lambda h: torch.empty(0).set_(h.untyped_storage(), 0, (4108,)),
          "byteswap": lambda h: h.untyped_storage().byteswap(torch.float32),
          "numpy": lambda h: h.numpy().__setitem__(slice(None), 7), "data_set": lambda h: setattr(h, "data", h + 1),
          "cuda_array": lambda h: getattr(h, "__cuda_array_interface__", None)}    # raises on the CPU, after the call


_SHOWN = {"shown": lambda h: (str(h), h.tolist(), h[0, 0].item())}    # hands no memory out


class _Mover(nn.Module):
    """Moves its operand's storage or reaches it otherwise (``mode``, `_MOVES`) then, ``written``, doubles it in
    place."""

    def __init__(self, mode, written):
        super().__init__()
        self.mode, self.written = mode, written

    def forward(self, h):
        if self.mode is not None:
            {**_MOVES, **_SHOWN}[self.mode](h)
        if self.written:
            h.mul_(2)
        return h * 1


class _Moved(nn.Module):
    def __init__(self, mode, written):
        super().__init__()
        self.keep, self.mover = nn.Linear(4, 4), _Mover(mode, written)

    def forward(self, x):
        return self.mover(self.keep(x))


@pytest.mark.parametrize("written", [False, True])
@pytest.mark.parametrize("mode", [None, "shown", *_MOVES])
def test_a_value_whose_storage_moves_is_unread(mode, written):
    """Reviewer's cases: a storage resized (to another address) after the value was taken ended its log there, so a
    write after was unseen: a move is a use where the storage was; and an op making an empty tensor of it nonempty
    again was logged as allocating it, as was one setting a tensor to it, and a storage it set grown; a move on another
    thread; memory handed to NumPy, a CUDA array interface asked for, or memory replaced (``.data``). Each changes,
    moves or may change it by itself; a value shown, listed or taken as a number is no change."""
    model, x = _Moved(None, False), torch.randn(3, 4)
    found = _found(model, x, {"keep"}, leaves=(_Mover,))
    model.mover.mode, model.mover.written = mode, written    # after the trace, which compiles some of them
    with torch.no_grad(), observed(found) as forward:
        model(x)
    assert ("keep" in forward.values) == (mode in (None, "shown") and not written), forward.unread


def test_one_observed_forward_at_a_time():
    """An observer inside another would take the storage moves the outer one watches."""
    model, x = _Axes(), torch.randn(4, 4, 4)
    found = _found(model, x, {"norm"})
    with observed(found), pytest.raises(RuntimeError, match="another observed forward is open"), observed(found):
        pass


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
    """Reviewer's case: another thread's ops are not seen, so a module run on one may write a value unseen."""
    forward = _read(_OnAThread(), torch.randn(3, 4), {"keep"}, leaves=(_Threaded,))
    assert "another thread" in forward.unread.get("keep", ""), forward.values
