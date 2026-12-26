"""Options and forms of supported ops that the traced graph cannot represent: refused with a precise error under
``check=False`` (where no graph check would catch them), or traced exactly as torch executes them."""
import copy
import inspect
import random
import re
import types

import pytest
import sympy
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize

from tensor_engine import ADAM, derive_for, frontend, parameterize, shape_guards
from tensor_engine.errors import FrontendError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.frontend import _canonical_norms, _record, _symbolic_trace, trace
from tensor_engine.primitives.grouped import grouped_linear
from tensor_engine.primitives.pool import pool

TOKENS = lambda m: (torch.randn(2, 5, m.width),)  # noqa: E731


class _Block(nn.Module):
    """Two projections of the input handed to ``body(self, x, y)``."""

    def __init__(self, width, body):
        super().__init__()
        self.width = width
        self.body = body
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)

    def forward(self, x):
        return self.body(self, self.q(x), self.k(x))


def _trace(body, **options):
    return trace(lambda width: _Block(width, body), TOKENS, (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY, **options)


def _scores(m, q, k):
    heads = lambda y: y.view(*y.shape[:2], 2, m.width // 2).transpose(1, 2)  # noqa: E731
    return heads(q) @ heads(k).transpose(-2, -1), heads(q)


def test_a_hand_written_rms_norm_divided_with_a_rounding_mode_is_not_canonicalised():
    class Floored(nn.Module):
        def forward(self, x):
            return torch.div(x, torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6), rounding_mode="floor")

    inputs = (torch.randn(2, 5, 8),)
    gm = _symbolic_trace(Floored(), inputs)
    assert not _canonical_norms(gm, _record(gm, inputs))
    assert F.rms_norm not in {node.target for node in gm.graph.nodes}


@pytest.mark.parametrize("use_export", [False, True])
def test_softmax_without_a_dim_is_refused(use_export):
    def body(m, q, k):
        scores, values = _scores(m, q, k)
        return (F.softmax(scores) @ values).transpose(1, 2).flatten(2)

    with pytest.raises(FrontendError, match="softmax without an explicit dim"):
        _trace(body, check=False, use_export=use_export)


def test_layer_norm_default_eps_is_torchs_under_export():
    traced = _trace(lambda m, q, k: F.layer_norm(q, (m.width,)), use_export=True)     # runs the graph check
    (norm,) = [op for op in traced.graph.ops if op.kind == "norm"]
    assert norm.attrs["eps"] == 1e-5 and not norm.attrs.get("default_eps")


@pytest.mark.parametrize("norm", [F.layer_norm, F.rms_norm])
def test_a_computed_norm_gain_is_refused(norm):
    with pytest.raises(FrontendError, match="computed .* gain"):
        _trace(lambda m, q, k: norm(q, (m.width,), k[0, 0]), check=False)


def test_tensor_repeats_are_refused():
    def body(m, q, k):
        heads = q.view(q.shape[0], q.shape[1], 2, m.width // 2)
        return heads.repeat_interleave(torch.tensor([1, 3]), dim=2).flatten(2)

    with pytest.raises(FrontendError, match="tensor of repeats"):
        _trace(body, check=False)


def test_a_one_entry_tensor_of_repeats_traces_as_its_count():
    def body(m, q, k, repeats):
        heads = q.view(q.shape[0], q.shape[1], 2, m.width // 2)
        return heads.repeat_interleave(repeats, dim=2).flatten(2)

    traced = _trace(lambda m, q, k: body(m, q, k, torch.tensor([3])))
    counted = _trace(lambda m, q, k: body(m, q, k, 3))
    assert [op.kind for op in traced.graph.ops] == [op.kind for op in counted.graph.ops]
    assert [tuple(d.base_size for d in t.dims) for t in traced.graph.tensors.values()] == \
        [tuple(d.base_size for d in t.dims) for t in counted.graph.tensors.values()]


def test_a_fixed_projection_of_a_learned_value_is_refused():
    class Fourier(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.proj = nn.Linear(width, width)
            self.register_buffer("frequencies", torch.randn(width, width))

        def forward(self, x):
            return (self.proj(x) @ self.frequencies).sin()

    with pytest.raises(FrontendError, match="computed from 'proj"):
        trace(Fourier, TOKENS, (8, 16), {"x": "BTF"}, check=False)


class _FrozenFourier(nn.Module):
    """Fixed frequencies applied to a frozen projection of the input, or to the input itself."""

    def __init__(self, width, project=True):
        super().__init__()
        self.width = width
        self.project = project
        self.proj = nn.Linear(width, width).requires_grad_(False)
        self.register_buffer("frequencies", torch.randn(width, width))
        self.head = nn.Linear(width, width)

    def forward(self, x):
        return self.head(((self.proj(x) if self.project else x) @ self.frequencies).sin())


def test_a_fixed_projection_of_a_frozen_value_is_refused_for_its_derived_scale():
    """Frozen, the projection has no gradient to cut, but its scale is derived (its init rule, or a pretraining's
    growth); a new input would take an assumed O(1) scale instead."""
    with pytest.raises(FrontendError, match="computed from 'proj.bias' would become a new input of assumed O"
                                            r"\(1\) scale, dropping the scale the engine derives"):
        trace(_FrozenFourier, TOKENS, (8, 16), {"x": "BTF"}, check=False)


def test_a_fixed_projection_of_an_input_traces_as_a_new_input():
    traced = trace(lambda width: _FrozenFourier(width, project=False), TOKENS, (8, 16), {"x": "BTF"}, check=False,
                   objective=CROSS_ENTROPY)
    assert [t.name for t in traced.graph.tensors.values() if t.producer is None] == ["x", "matmul"]
    assert (traced.graph.tensors["matmul"].encoding, traced.graph.tensors["matmul"].origin) == ("dense", "fixed_map")


def test_a_cast_to_a_non_floating_dtype_is_refused():
    with pytest.raises(FrontendError, match="casts a float tensor to torch.int64"):
        _trace(lambda m, q, k: q.to(torch.long).to(torch.float32), check=False)


def test_a_float_to_float_cast_traces_as_an_identity():
    cast = _trace(lambda m, q, k: q.to(torch.float64).to(torch.float32) + k)
    plain = _trace(lambda m, q, k: q + k)
    assert [op.kind for op in cast.graph.ops] == [op.kind for op in plain.graph.ops]


class _Square(nn.Module):
    def forward(self, weight):
        return weight * weight


@pytest.mark.parametrize("module, example, layout", [
    (lambda width: nn.Linear(width, width), TOKENS, "BTF"),
    (lambda width: nn.LayerNorm(width), TOKENS, "BTF"),
    (lambda width: nn.Conv2d(3, width, 3), lambda m: (torch.randn(2, 3, 6, 6),), "BCHW"),
    (lambda width: nn.Embedding(11, width), lambda m: (torch.randint(0, 11, (2, 5)),), "BT"),
], ids=["linear", "layer_norm", "conv2d", "embedding"])
def test_a_parametrized_module_is_refused(module, example, layout):
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.inner = module(width)
            parametrize.register_parametrization(self.inner, "weight", _Square())

        def forward(self, x):
            return self.inner(x)

    with pytest.raises(FrontendError, match="inner: torch parametrizations"):
        trace(Model, example, (8, 16), {"x": layout}, check=False)


def test_a_parametrized_parameter_read_by_its_own_module_is_refused():
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.weight = nn.Parameter(torch.randn(width, width))
            parametrize.register_parametrization(self, "weight", _Square())

        def forward(self, x):
            return F.linear(x, self.weight)

    with pytest.raises(FrontendError, match=r"model: torch parametrizations of \['weight'\]"):
        trace(Model, TOKENS, (8, 16), {"x": "BTF"}, check=False)


@pytest.mark.parametrize("layout", ["BT", "BTFF"])
def test_an_input_layout_names_every_axis(layout):
    with pytest.raises(FrontendError, match=f"layout '{layout}' names {len(layout)} axes, the input has 3"):
        trace(lambda width: _Block(width, lambda m, q, k: q), TOKENS, (8, 16), {"x": layout}, check=False)


@pytest.mark.parametrize("layout", ["bTF", "BXF", "BT?"])
def test_an_input_layout_letter_must_name_a_role(layout):
    with pytest.raises(FrontendError, match=f"layout '{re.escape(layout)}' has letters"):
        trace(lambda width: _Block(width, lambda m, q, k: q), TOKENS, (8, 16), {"x": layout}, check=False)


@pytest.mark.parametrize("layout", ["BTF", "BSF", "BDF", "BHF", "BWC"])
def test_every_documented_position_letter_traces_a_position_axis(layout):
    traced = trace(lambda width: _Block(width, lambda m, q, k: q), TOKENS, (8, 16), {"x": layout},
                   objective=CROSS_ENTROPY)
    assert traced.graph.tensors["x"].dims[0].base_size == 8
    assert list(traced.graph.counts.position_extents) == [("x", 1)]


@pytest.mark.parametrize("check", [False, True])
def test_a_matmul_with_a_fixed_left_operand_drawn_per_build_is_refused(check):
    """A fixed map over positions is one table at every size; one drawn afresh in each build is not."""
    class FixedLeft(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.register_buffer("fixed", torch.randn(5, 5))
            self.fc = nn.Linear(width, width)

        def forward(self, x):
            return self.fc(self.fixed @ x)

    with pytest.raises(FrontendError, match="matmul: matmul's fixed left operand differs between builds"):
        trace(FixedLeft, TOKENS, (8, 16), {"x": "BTF"}, check=check)


class _Residual(nn.Module):
    def __init__(self, width, inner=0):
        super().__init__()
        self.fc = nn.Linear(width, width)
        self.inner = nn.ModuleList([_Residual(width) for _ in range(inner)])

    def forward(self, x):
        for block in self.inner:
            x = block(x)
        return x + self.fc(torch.relu(x))


class _Stacked(nn.Module):
    """A residual stack ``blocks`` of ``n`` blocks, each holding a residual stack ``inner`` of ``inner`` blocks."""

    def __init__(self, width, n=1, inner=0):
        super().__init__()
        self.width = width
        self.inp, self.out = nn.Linear(width, width), nn.Linear(width, 4)
        self.blocks = nn.ModuleList([_Residual(width, inner) for _ in range(n)])

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.out(x)


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("n", [0, 2])
def test_a_declared_stack_must_hold_one_block(n, check):
    """Two blocks would trace as one repeated unit of two layers; none leaves nothing to repeat."""
    with pytest.raises(FrontendError, match=re.escape(f"stack 'blocks': trace one block per stack (the build has {n} "
                                                      f"blocks: {[str(i) for i in range(n)]})")):
        trace(lambda width: _Stacked(width, n), TOKENS, (8, 16), {"x": "BTF"}, stacks={"blocks": "depth"},
              check=check)


def test_a_declared_stack_names_a_module():
    with pytest.raises(FrontendError, match="stack 'block': the model has no module 'block'"):
        trace(_Stacked, TOKENS, (8, 16), {"x": "BTF"}, stacks={"block": "depth"})


@pytest.mark.parametrize("stacks", [{"blocks": "depth", "blocks.0.inner": "depth_inner"},
                                    {"blocks.0.inner": "depth_inner", "blocks": "depth"}])
def test_nested_stacks_are_refused(stacks):
    with pytest.raises(FrontendError, match="stacks 'blocks' and 'blocks.0.inner' are nested"):
        trace(lambda width: _Stacked(width, inner=1), TOKENS, (8, 16), {"x": "BTF"}, stacks=stacks, check=False)


class _PairedTwice(nn.Module):
    """A container holding ``depth`` residual blocks beside a parameter-owning child that executes the same ops."""

    def __init__(self, width, depth):
        super().__init__()
        self.width = width
        self.body = nn.ModuleDict({"twin": _Residual(width)} | {f"b{i}": _Residual(width) for i in range(depth)})

    def forward(self, x):
        for block in self.body.values():
            x = block(x)
        return x


class _TanhResidual(_Residual):
    def forward(self, x):
        return x + self.fc(torch.tanh(x))


class _TwoStacksInOne(nn.Module):
    """One container holding two stacks' blocks: ``depth`` relu residuals, then ``depth`` tanh residuals."""

    def __init__(self, width, depth):
        super().__init__()
        self.width = width
        self.body = nn.ModuleDict({f"r{i}": _Residual(width) for i in range(depth)}
                                  | {f"t{i}": _TanhResidual(width) for i in range(depth)})

    def forward(self, x):
        for block in self.body.values():
            x = block(x)
        return x


def test_two_stacks_in_one_container_are_refused():
    """Concrete parameter names map to a stack by container (`stack_member`), so each stack needs its own."""
    with pytest.raises(FrontendError, match=re.escape("module 'body' holds the blocks of 2 stacks (added blocks pair "
                                                      "with {'r0': ['r1'], 't0': ['t1']}): put each stack in its own "
                                                      "container module")):
        trace(_TwoStacksInOne, TOKENS, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)}, check=False)


def test_an_added_block_pairing_with_two_base_children_is_refused():
    with pytest.raises(FrontendError, match=re.escape("stack 'body': trace one block per stack (added block 'b1' "
                                                      "pairs ambiguously with base blocks ['twin', 'b0'])")):
        trace(_PairedTwice, TOKENS, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)}, check=False)


def test_a_chunk_of_a_parameter_is_its_indexing_view():
    """``W.chunk(2)[0]`` (it raised ZeroDivisionError, then was refused) derives as ``W[:W.shape[0] // 2]``."""
    chunked = derive_for(_trace(lambda m, q, k: F.linear(q, m.q.weight.chunk(2)[0])).graph, ADAM)
    indexed = derive_for(_trace(lambda m, q, k: F.linear(q, m.q.weight[:m.q.weight.shape[0] // 2])).graph, ADAM)
    assert parameterize(chunked, ADAM) == parameterize(indexed, ADAM)


def test_a_free_entry_naming_no_module_is_refused():
    with pytest.raises(FrontendError, match=r"free names \['missing'\]"):
        trace(lambda w: _Block(w, lambda self, x, y: x + y), TOKENS, (32, 64), {"x": "BTF"},
              free={"missing": ("width",)})


class _HeadSplit(nn.Module):
    """Tokens (the mean over 4 copies with ``mean``) projected and split into heads of 4: a linear and a view, or a
    per-head stack (``stacked``)."""

    def __init__(self, width, mean, stacked):
        super().__init__()
        self.mean, self.stacked = mean, stacked
        self.embed, self.head = nn.Embedding(32, width), nn.Linear(width, 32, bias=False)
        self.proj = (nn.Parameter(torch.randn(width // 4, 4, width) / width ** 0.5) if stacked else
                     nn.Linear(width, width, bias=False))

    def forward(self, idx):
        x = self.embed(idx)
        if self.mean:
            x = x.unsqueeze(2).expand(-1, -1, 4, -1).mean(dim=-2)
        B, T, d = x.shape
        heads = grouped_linear(x, self.proj) if self.stacked else self.proj(x).view(B, T, d // 4, 4)
        return self.head(heads.reshape(B, T, d))


def _ops(graph):
    return [(op.kind, op.output.dims, op.param and op.param.name, op.attrs) for op in graph.ops]


def _head_split(mean, stacked=False):
    torch.manual_seed(0)
    return _ops(trace(lambda width: _HeadSplit(width, mean, stacked), lambda m: (torch.randint(0, 32, (2, 5)),),
                      (16, 32), {"idx": "BT"}).graph)


def test_a_feature_split_after_a_mean_over_a_fixed_axis_is_the_tokens_feature_split():
    """The mean over a fixed feature axis leaves (batch, positions, features): the graph is the plain tokens' with the
    copies and the mean added, the view's heads a per-head stack's (it was refused as a conv's layout)."""
    split = _head_split(mean=True)
    assert [op for op in split if op[0] not in ("expand", "feature_reduce")] == _head_split(mean=False)
    (view,) = [dims for kind, dims, *_ in split if kind == "reshape" and len(dims) == 2]
    (stack,) = [dims for kind, dims, *_ in _head_split(mean=True, stacked=True) if kind == "grouped"]
    assert view == stack


@pytest.mark.parametrize("axes", [1, 2])
def test_a_norm_shape_read_off_the_traced_shape_is_its_trailing_axes(axes):
    """``F.rms_norm(y, y.shape[-k:])`` traces as the shape written out (it raised TypeError)."""
    def norm(read):
        def body(m, q, k):
            written = (2, m.width // 2) if axes == 2 else (m.width,)
            y = q.unflatten(-1, written)
            return F.rms_norm(y, y.shape[-axes:] if read else written).flatten(-axes)
        return _ops(_trace(body).graph)
    read = norm(read=True)
    assert read == norm(read=False) and [op[0] for op in read].count("norm") == 1


def test_unflatten_sizes_read_off_a_traced_shape_split_features_as_written():
    """``y.unflatten(-1, r.shape[-2:])`` traces as the sizes written out (it raised TypeError); position sizes refuse."""
    def split(read):
        def body(m, q, k):
            r = k.unflatten(-1, (2, m.width // 2))
            return (q.unflatten(-1, r.shape[-2:] if read else (2, m.width // 2)) * r).flatten(-2)
        return _ops(_trace(body).graph)
    assert split(read=True) == split(read=False)
    with pytest.raises(FrontendError, match="unflatten sizes read off a traced shape split a pos axis"):
        _trace(lambda m, q, k: q[:, :4].unflatten(1, q.new_zeros(2, 2).shape).flatten(1, 2))


class _BlockAverage(nn.Module):
    def __init__(self, width, logits):
        super().__init__()
        self.width, self.logits = width, logits
        self.v = nn.Linear(width, width)

    def forward(self, x):
        v = self.v(x)
        return pool(v, self.logits(v), 2)


def test_zero_pool_logits_are_a_zero_tensor_of_the_values_layout():
    """``pool(v, torch.zeros_like(v), r)``, the block average, pools over an exact zero of v's layout (it raised
    AttributeError); exactly zero at every step, the logits are read at no scale (no degenerate read)."""
    graph = trace(lambda width: _BlockAverage(width, torch.zeros_like), TOKENS, (8, 16), {"x": "BTF"},
                  objective=CROSS_ENTROPY).graph
    (pooled,) = [op for op in graph.ops if op.kind == "pool"]
    values, logits = pooled.inputs
    assert logits.producer.kind == "zero" and logits.producer.inputs == (values,)
    derivation = derive_for(graph, ADAM)
    assert not derivation.unresolved and not [r for r in derivation.reads if r.tensor == logits.name]


def test_nonzero_fixed_pool_logits_are_refused():
    with pytest.raises(FrontendError, match=r"^pool: pool's fixed logits must be a zero table of the values' shape$"):
        trace(lambda width: _BlockAverage(width, torch.ones_like), TOKENS, (8, 16), {"x": "BTF"})


class _Extents(nn.Module):
    """``body(self, x)`` over a projected input, with a fixed (6, 6) buffer."""
    def __init__(self, width, body):
        super().__init__()
        self.body = body
        self.proj, self.head = nn.Linear(3, width, bias=False), nn.Linear(width, 5, bias=False)
        self.register_buffer("adj", torch.ones(6, 6))

    def forward(self, x):
        return self.body(self, x)


def _extents(body, x, layout="BTF", **options):
    return trace(lambda width: _Extents(width, body), lambda _: (x,), (4, 8), {"x": layout}, **options)


def _gain(norm):
    def body(m, x):
        h = m.proj(x)
        return m.head(norm(h, h.shape[-1:], weight=torch.full((h.shape[-1],), 1.0 / x.shape[0])))
    return body


def _contrastive(m, x):
    z = m.proj(x)
    scores = z @ z.transpose(0, 1)
    return scores.masked_fill(torch.ones(z.shape[0], z.shape[0]).triu(1).bool(), float("-inf"))


@pytest.mark.parametrize("body, layout", [
    (_gain(F.layer_norm), "BTF"),
    (_gain(F.rms_norm), "BTF"),
    (lambda m, x: m.head((m.adj / x.shape[0]) @ m.proj(x)), "BTF"),                # a fixed matmul operand
    (lambda m, x: m.head(m.proj(x)[:, torch.arange(x.shape[1]) // x.shape[0]]), "BTF"),     # a gather's index
    (_contrastive, "BF"),                                                          # a self-mask over the batch
], ids=["layer_norm_gain", "rms_norm_gain", "matmul_table", "gather_index", "batch_self_mask"])
def test_fixed_tables_computed_from_the_batch_extent_are_refused(body, layout):
    """A const table is certified free of the extents where it is classified, whatever later reads it."""
    x = torch.randn(4, 6, 3) if layout == "BTF" else torch.randn(4, 3)
    with pytest.raises(FrontendError, match=r"is computed from the runtime batch extent: its traced value would be "
                                            r"baked in as Θ\(1\)"):
        _extents(body, x, layout, objective=CROSS_ENTROPY)


def test_a_periodic_function_of_the_position_extent_is_refused():
    """T % 8 agrees at T and T // 2 for T = 16; the second position point (T + 1) sees it."""
    with pytest.raises(FrontendError, match=r"mul: \w+ is computed from the runtime position extent"):
        _extents(lambda m, x: m.head(m.proj(x) * (x.shape[1] % 8 + 1)), torch.randn(4, 16, 3),
                 objective=CROSS_ENTROPY)


@pytest.mark.parametrize("use_export", [False, True], ids=["fx", "dynamo"])
def test_an_activation_scaled_by_the_batch_extent_is_refused(use_export):
    """``h * B`` would derive as a Θ(1) multiplier and break batch transfer silently."""
    with pytest.raises(FrontendError, match=r"mul: \w+ is computed from the runtime batch extent"):
        _extents(lambda m, x: m.head(m.proj(x) * x.shape[0]), torch.randn(4, 6, 3), objective=CROSS_ENTROPY,
                 use_export=use_export)


@pytest.mark.parametrize("eps, reason", [
    (lambda h, x: 1e-5 * (h.shape[-1] // h.shape[-1]), None),
    (lambda h, x: 1.0 / x.shape[1], r"layer_norm: truediv is computed from the runtime position extent"),
    (lambda h, x: 1e-5 * x.shape[0], r"layer_norm: mul is computed from the runtime batch extent"),
], ids=["fixed", "position", "batch"])
def test_layer_norm_eps_read_from_a_shape_is_certified(eps, reason):
    def body(m, x):
        h = m.proj(x)
        return m.head(F.layer_norm(h, h.shape[-1:], eps=eps(h, x)))

    if reason is None:
        _extents(body, torch.randn(4, 6, 3), objective=CROSS_ENTROPY)
        return
    with pytest.raises(FrontendError, match=reason):
        _extents(body, torch.randn(4, 6, 3), objective=CROSS_ENTROPY)


def _harmonic(m, x):
    n = sum(1.0 / (t + 1) for t in range(x.shape[1]))     # unrolled by Dynamo under a guard on T
    return m.head(m.proj(x) / n)


def _pooled_when_long(m, x):
    if x.shape[1] > 8:      # taken at T = 16: the graph always pools
        x = x[:, ::2]
    return m.head(m.proj(x))


def _branch_on_positions(m, x):     # FX cannot trace it: Dynamo does, the batch extent read as a scale
    if x.shape[1] > 100:
        x = x * 2
    return m.head(m.proj(x) / x.shape[0])


@pytest.mark.parametrize("body, x, reason", [
    (_harmonic, torch.randn(4, 16, 3), r"its shape guard \"L\['x'\]\.size\(\)\[1\] == 16\", false at another position "
                                       r"extent"),
    (_pooled_when_long, torch.randn(4, 16, 3), r"its shape guard \"9 <= L\['x'\]\.size\(\)\[1\]\", false at another "
                                               r"position extent, where the graph does not compute the model"),
    (_branch_on_positions, torch.randn(1, 16, 3), r"input 'x': the Dynamo trace fixes its batch extent \(axis 0\): "
                                                  r"Dynamo specialised it to the literal 1 \(it specialises every extent"),
    (_harmonic, torch.randn(4, 1, 3), r"input 'x': the Dynamo trace fixes its pos extent \(axis 1\): Dynamo "
                                      r"specialised it to the literal 1"),
], ids=["unrolled_loop", "pooled_when_long", "unit_batch", "unit_position"])
def test_a_dynamo_trace_that_fixes_an_input_extent_is_refused(body, x, reason):
    """Dynamo's graph holds only where its shape guards do: one false at another batch or position extent (or an
    extent specialised to a literal) would bake the traced extent in."""
    with pytest.raises(FrontendError, match=reason):
        _extents(body, x, objective=CROSS_ENTROPY)


def _cropped(window):
    def body(m, x):
        if x.shape[1] > window:
            x = x[:, -window:]
        return m.head(m.proj(x))
    return body


def test_a_dynamo_guard_false_below_the_traced_extent_bounds_the_stated_domain():
    """``if T > 8: x = x[:, -8:]`` taken at T = 16: its guard ``9 <= T`` is false from T = 8 down, where Dynamo traces
    another graph; the guard bounds the domain from below, so it is stated, not refused."""
    traced = _extents(_cropped(8), torch.randn(4, 16, 3), objective=CROSS_ENTROPY)
    (domain,) = [s for s in traced.graph.stated if s.name == "extent domain 9 <= L['x'].size()[1]"]
    assert "Dynamo's graph is not certified at x's axis 1 = 8" in domain.statement


def _doubled_when_single(m, x):
    h = m.proj(x)
    if x.shape[1] == 1:      # untaken at T = 16: Dynamo guards only its own ``2 <= T``
        h = h * 2
    return m.head(h)


def test_a_branch_on_an_extent_of_one_is_refused():
    """Dynamo specialises extents 0 and 1, so ``if T == 1`` leaves only its ``2 <= T``: solved like any guard, it is
    false at T = 1, where the graph is not the model."""
    with pytest.raises(FrontendError, match=r"its shape guard \"2 <= L\['x'\]\.size\(\)\[1\]\", false at another "
                                            r"position extent, where the graph does not compute the model \(x's axis "
                                            r"1 = 1\)"):
        _extents(_doubled_when_single, torch.randn(4, 16, 3), objective=CROSS_ENTROPY, use_export=True)


def test_every_dynamic_extent_states_its_lower_bound():
    """A graph computing the model at extent 1 is still Dynamo's graph from 2 up only: each ``2 <= size`` is stated."""
    traced = _extents(lambda m, x: m.head(m.proj(x)), torch.randn(4, 16, 3), objective=CROSS_ENTROPY, use_export=True)
    assert {s.name: s.statement.split(",")[0] for s in traced.graph.stated if s.name.startswith("extent domain")} == {
        f"extent domain 2 <= L['x'].size()[{j}]": f"Dynamo's graph is not certified at x's axis {j} = 1"
        for j in (0, 1)}


def _indexed_while_short(m, x):
    h = m.proj(x)
    if x.shape[1] <= 64:
        h = h + h.cumsum(1)
    return m.head(h + h[:, 8:9])


def test_a_dynamo_guard_is_tested_on_both_sides_of_the_traced_extent():
    """Guards ``9 <= T`` (the model raises below) and ``T <= 64`` traced at T = 16: the nearest false extent, T = 8,
    is the model's domain, and T = 65 past the other side is still tested, and refused."""
    with pytest.raises(FrontendError, match=r"shape guard \"L\['x'\]\.size\(\)\[1\] <= 64\", false at another "
                                            r"position extent, where the graph does not compute the model \(x's axis "
                                            r"1 = 65\)"):
        _extents(_indexed_while_short, torch.randn(4, 16, 3), objective=CROSS_ENTROPY)


def _sparse_when_long(m, x):
    h = m.proj(x)
    if x.shape[1] > 20 and x.shape[1] % 64 == 0:      # traced at T = 16: Dynamo guards only T <= 20
        h = h * 2
    return m.head(h)


def _cut_when_long(m, x):
    t = x.shape[1]
    return m.head(m.proj(x[:, :t if t <= 20 else 21 + (t - 21) // 2]))      # the same graph at T = 21 but its slice


def test_a_guard_false_above_is_covered_only_by_the_re_traces_guards():
    """A re-trace's own guards are solved as the traced ones: ``T > 20 and T % 64 == 0`` traced at T = 16 re-traces at
    T = 21 to the same graph under ``21 <= T, T % 64 != 0``, which leaves T = 64 uncovered and unproved: refused."""
    with pytest.raises(FrontendError, match=r"its re-traces', which the engine cannot solve over the runtime extents "
                                            r"\(no extent above the traced ones falsifies \(\(2 <= batch\) & \(2 <= x_1\) & "
                                            r"\(x_1 <= 20\)\) \| \(\(2 <= batch\) & \(21 <= x_1\) & "
                                            r"Ne\(mod\(x_1, 64\), 0\)\)"):
        _extents(_sparse_when_long, torch.randn(4, 16, 3), objective=CROSS_ENTROPY, use_export=True)


def test_a_re_trace_differing_only_in_extent_arithmetic_is_another_graph():
    """A branch changing only a slice's extent arithmetic: the re-trace at T = 21 compares its size expressions."""
    with pytest.raises(FrontendError, match=r"\"L\['x'\]\.size\(\)\[1\] <= 20\", false at another position "
                                            r"extent, where Dynamo traces the model to another graph \(x's axis 1 = "
                                            r"21\)"):
        _extents(_cut_when_long, torch.randn(4, 16, 3), objective=CROSS_ENTROPY, use_export=True)


def test_a_guard_its_re_traces_cover_is_certified():
    """``if T > 20: h = h`` traced at T = 16: the re-trace's guard ``21 <= T`` covers every extent with ``T <= 20``,
    which the core proves, so nothing but each extent's ``2 <= size`` is stated."""
    def same(m, x):
        h = m.proj(x)
        if x.shape[1] > 20:
            h = h
        return m.head(h)
    traced = _extents(same, torch.randn(4, 16, 3), objective=CROSS_ENTROPY, use_export=True)
    assert all(re.fullmatch(r"extent domain 2 <= L\['x'\]\.size\(\)\[[01]\]", s.name)
               for s in traced.graph.stated if s.name.startswith("extent domain"))


def test_a_float_guard_is_stated_as_read_exactly():
    """A root guard is read as an exact real: stated, beside the domain its far bound leaves."""
    def rooted(m, x):
        h = m.proj(x)
        if int(x.shape[1] ** 0.5) < 100:
            h = h * 2
        return m.head(h)
    traced = _extents(rooted, torch.randn(4, 16, 3), objective=CROSS_ENTROPY, use_export=True)
    (floats,) = [s for s in traced.graph.stated if s.name == frontend.FLOAT_GUARDS.name]
    assert floats.statement.endswith("[\"math.trunc(torch.sym_float(L['x'].size()[1]) ** 0.5) < 100\"]")


def test_a_chained_guard_is_falsified_on_both_sides():
    """torch writes a refined range as one chained guard: each of its bounds is falsified on its own side."""
    T = sympy.Symbol("T", integer=True)
    guard = shape_guards.formula("9 <= L['x'].size()[1] <= 64", {("x", 1): T}, lambda source: 0)
    points = [shape_guards.false_points(c, {T: 16}, lambda s: [frozenset([s])]) for c in shape_guards.conjuncts(guard)]
    assert points == [[{T: 8}], [{T: 65}]]


@pytest.mark.parametrize("guard, above", [("64 // L['x'].size()[1] >= 3", 22), ("64 // L['x'].size()[1] != 3", 17),
                                          ("1 // (64 // L['x'].size()[1] + 1) == 0", 65)])
def test_a_guard_python_raises_on_does_not_hold_there(guard, above):
    """A division by zero at T = 0 makes the guard false there in any relation (sympy's ``Ne(zoo, 3)`` is true and
    ``1 / zoo`` is 0), as past its bound above."""
    T = sympy.Symbol("T", integer=True)
    guard = shape_guards.formula(guard, {("x", 1): T}, lambda source: 0)
    assert shape_guards.false_points(guard, {T: 16}, lambda s: [frozenset([s])]) == [{T: 0}, {T: above}]


def _mixed_while_short(m, x):
    h = m.proj(x)
    if x.shape[1] <= 64:
        h = h + h.cumsum(1)
    return m.head(h)


def _doubled_while_small(m, x):
    h = m.proj(x)
    if x.shape[0] <= 32:
        h = h * 2
    return m.head(h)


@pytest.mark.parametrize("body, reason", [
    (_cropped(100), r"shape guard \"L\['x'\]\.size\(\)\[1\] <= 100\", false at another position extent, where the "
                    r"graph does not compute the model \(x's axis 1 = 101\)"),
    (_mixed_while_short, r"shape guard \"L\['x'\]\.size\(\)\[1\] <= 64\", false at another position extent, where the "
                         r"graph does not compute the model \(x's axis 1 = 65\)"),
    (_doubled_while_small, r"shape guard \"L\['x'\]\.size\(\)\[0\] <= 32\", false at another batch extent, where the "
                           r"graph does not compute the model \(x's axis 0 = 33\)"),
], ids=["crop_untaken", "position_threshold", "batch_threshold"])
def test_a_dynamo_threshold_guard_past_the_replay_points_is_refused(body, reason):
    """A branch on an extent threshold far from the traced extent (T = 8, B = 4): the guard is solved for its boundary
    and the graph checked just past it, not only at the fixed replay points."""
    with pytest.raises(FrontendError, match=reason):
        _extents(body, torch.randn(4, 8, 3), objective=CROSS_ENTROPY)


def test_a_dynamo_guard_the_model_raises_past_is_its_stated_domain():
    """A position table of 6 rows cropped to T: past its guard ``T <= 6`` the model itself raises, so the guard bounds
    the model's domain and is stated."""
    traced = _extents(lambda m, x: m.head(m.proj(x) + m.adj[: x.shape[1], :1]), torch.randn(4, 5, 3),
                      objective=CROSS_ENTROPY, use_export=True)
    (domain,) = [s for s in traced.graph.stated if s.name == "extent domain L['x'].size()[1] <= 6"]
    assert domain.statement.startswith("the model raises at x's axis 1 = 7, where Dynamo's shape guard "
                                       "\"L['x'].size()[1] <= 6\" is false")


class _CrossAttention(nn.Module):
    """Decoder queries attending to encoder keys, every head view sized by literals (no extent lineage)."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.q, self.k, self.v = (nn.Linear(width, width) for _ in range(3))

    def forward(self, src, tgt):
        heads = lambda y: y.view(2, 5, 2, self.width // 2).transpose(1, 2)  # noqa: E731
        scores = heads(self.q(tgt)) @ heads(self.k(src)).transpose(-2, -1)
        return (scores.softmax(-1) @ heads(self.v(src))).transpose(1, 2).reshape(2, 5, self.width)


class _PositionAttention(nn.Module):
    """Queries over ``arange(T)`` and keys over ``arange(T * T // 8)``: both read x's extent, equal at T = 8."""
    def __init__(self, width):
        super().__init__()
        self.inp, self.head = nn.Linear(3, width, bias=False), nn.Linear(width, 5, bias=False)
        self.pos_q, self.pos_k = nn.Embedding(64, width), nn.Embedding(64, width)
        self.wq, self.wk = nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False)

    def forward(self, x):
        h = self.inp(x)
        pooled = h.mean(1, keepdim=True)
        q = self.wq(self.pos_q(torch.arange(x.shape[1])) + pooled)
        k = self.wk(self.pos_k(torch.arange(x.shape[1] * x.shape[1] // 8)) + pooled)
        return self.head(h + (q @ k.transpose(-2, -1)).softmax(-1) @ k)


def test_attention_keys_over_an_arange_are_counted_by_its_length():
    """Each arange's ids carry its length's lineage, so keys over ``arange(T * T // 8)`` are counted by that length of
    the input's extent, not as the queries, and the count stays on the input rather than the arange's ids."""
    traced = trace(_PositionAttention, lambda m: (torch.randn(4, 8, 3),), (8, 16), {"x": "BTF"},
                   objective=CROSS_ENTROPY)
    (softmax,) = [op for op in traced.graph.ops if op.kind == "softmax"]
    x = ("input", "x", 1)
    assert softmax.attrs["position_count"] == ("floordiv", ("mul", x, x), 8)


def test_attention_keys_without_extent_lineage_are_refused():
    """Traced with source length = target length, keys of no lineage are not counted as the queries."""
    with pytest.raises(FrontendError, match=r"attention keys \(extents \(5, 5, 5\)\) have no extent lineage .*computed "
                                            r"from other model inputs"):
        trace(_CrossAttention, lambda m: (torch.randn(2, 5, m.width), torch.randn(2, 5, m.width)), (8, 16),
              {"src": "BTF", "tgt": "BTF"}, objective=CROSS_ENTROPY, check=False)


class _Channelled(nn.Module):
    """``out(body(self, relu(a(x))))``: a forward ``body`` may leave by a channel the graph does not carry."""

    def __init__(self, width, body):
        super().__init__()
        self.width, self.body = width, body
        self.a, self.out = nn.Linear(8, width), nn.Linear(width, 4)
        self.key = nn.Linear(width, width)
        self.key.load_state_dict(nn.Linear(width, width).state_dict())
        self.query = copy.deepcopy(self.key)
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))
        self.updates = 0
        self.norm = nn.BatchNorm1d(width)
        self.store = types.SimpleNamespace(prev=None)

    def forward(self, x):
        return self.out(self.body(self, torch.relu(self.a(x))))


def _counted(m, h):
    m.steps += 1        # read below: the gate opens at forward 101 (h, then h * n)
    return h * (1 + (m.steps > 100).to(h.dtype) * (h.shape[-1] - 1))


def _ema(m, h):
    with torch.no_grad():     # MoCo's key encoder: identity while it equals the query encoder, as at init
        for key, query in zip(m.key.parameters(), m.query.parameters()):
            key.mul_(0.99).add_(query, alpha=0.01)
    return m.query(h) + m.key(h).detach()


def _stashed(m, h):
    m.aux_loss = h.pow(2).mean()      # an auxiliary loss leaving the forward on the module
    return h


def _previous_input(m, h):     # state from the inputs: the same after two calls on one input
    old = h.detach() if m.store.prev is None else m.store.prev
    m.store.prev = h.detach()
    return h + (h.detach() - old) * 8


def _python_counter(m, h):
    m.updates += 1
    return h * (2.0 if m.updates > 100 else 1.0)


def _channelled(body):
    return trace(lambda width: _Channelled(width, body), lambda m: (torch.randn(6, 8),), (8, 16), {"x": "BF"},
                 objective=CROSS_ENTROPY)


@pytest.mark.parametrize("body, reason", [
    (_counted, "steps: the forward writes this buffer"),
    (_ema, "key.bias: the forward writes this parameter"),
    (_stashed, "aux_loss: the forward leaves a differentiable value on the module"),
    (_python_counter, r"the forward changes its module's state"),
    (_previous_input, r"the forward changes its module's state \(attribute store\)"),
], ids=["step_buffer", "parameter_ema", "stashed_aux_loss", "python_counter", "input_statistic"])
def test_a_forward_writing_its_module_state_is_refused(body, reason):
    """Each traced before (one gradient check at init, where the write changes nothing): a later forward computes
    another function (the gate open, the key encoder moved) or a loss leaves by an attribute."""
    with pytest.raises(FrontendError, match=reason):
        _channelled(body)


def test_batch_statistics_written_by_a_training_batch_norm_are_unread():
    """The one write the traced function provably never reads: running statistics where batch statistics are used."""
    traced = _channelled(lambda m, h: m.norm(h))
    assert traced.held_modes == {"norm": True}


def _gated_by_statistics(m, h):     # the norm's update count, read beside it, opens a gate at step 10001
    return m.norm(h) * (1 + (m.norm.num_batches_tracked > 10000).to(h.dtype) * (h.shape[-1] - 1))


def _gated_by_data(m, h):       # the same gate through an alias the read check must follow by storage
    return m.norm(h) * (1 + (m.norm.num_batches_tracked.data > 10000).to(h.dtype) * (h.shape[-1] - 1))


@pytest.mark.parametrize("body", [_gated_by_statistics, _gated_by_data], ids=["direct", "data_alias"])
def test_batch_statistics_read_beside_their_norm_are_refused(body):
    with pytest.raises(FrontendError, match=r"reads a batch norm's running statistics \(norm.num_batches_tracked"):
        _channelled(body)


def _cached(m, h):      # a lazy table and a stored shape: written by the first forward, then only read
    if getattr(m, "table", None) is None:
        m.table = torch.arange(4.0)
    m.features = h.shape[-1]
    return h + m.table.sum() * 0


class _GradScale(torch.autograd.Function):
    """Identity forward; the backward scales the cotangent by ``k``."""

    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return x * 1.0

    @staticmethod
    def backward(ctx, g):
        return g * ctx.k, None


def test_a_forward_filling_a_cache_on_its_first_call_traces():
    assert "out.weight" in _channelled(_cached).graph.params


def test_a_custom_autograd_function_is_refused():
    """k = n / 8 is 1 at the base width: the gradient check at init passed while the backward scaled with width."""
    with pytest.raises(FrontendError, match="custom autograd.Function _GradScale"):
        _channelled(lambda m, h: _GradScale.apply(h, h.shape[-1] / 8))


def _gated_detached(m, h):      # a zero readout over a no_grad block: in torch no key gradient, at init none in the graph
    with torch.no_grad():
        g = m.key(h)
    return h + m.query(g)


def _detached_off_base(m, h):     # a no_grad block (1/8 - 1/n) * sum(h): zero at the base width only
    with torch.no_grad():
        s = h.sum(-1, keepdim=True) / 8 - h.mean(-1, keepdim=True)
    return h + s


@pytest.mark.parametrize("body, reason", [
    (_gated_detached, "parameter gradient differs"),
    (_detached_off_base, "parameter gradient differs.* at the width=16 build"),
], ids=["zero_gate", "factor_zero_at_base"])
def test_a_gradient_channel_vanishing_at_the_checked_point_is_refused(body, reason):
    """Both traced before: the one gradient check ran at init (the readout zero) and at the base width (the factor 0),
    where the no_grad block the fx graph does not see gets no gradient either way."""
    def build(width):
        model = _Channelled(width, body)
        nn.init.zeros_(model.query.weight)
        nn.init.zeros_(model.query.bias)
        return model
    with pytest.raises(FrontendError, match=reason):
        trace(build, lambda m: (torch.randn(6, 8),), (8, 16), {"x": "BF"}, objective=CROSS_ENTROPY)


def _patched(width):
    model = _Channelled(width, lambda m, h: h)
    linear = model.a
    linear.forward = types.MethodType(lambda self, x: nn.Linear.forward(self, x) * (self.out_features / 8), linear)
    return model


def _rules(build):
    traced = trace(build, lambda m: (torch.randn(6, 8),), (8, 16), {"x": "BF"}, objective=CROSS_ENTROPY)
    return {name: (rule.multiplier, rule.init_std, rule.lr)
            for name, rule in parameterize(derive_for(traced.graph, ADAM), ADAM).items()}


def test_a_linear_with_a_forward_set_on_the_instance_is_traced_through():
    """Before, ``a`` was a Linear leaf (its class's rule; the forward's n/8 factor is 1 at the base width, so the
    check passed): the coefficients were the plain model's. Traced through, they are the explicit product's."""
    explicit = _rules(lambda width: _Channelled(width, lambda m, h: h * (h.shape[-1] / 8)))
    assert explicit != _rules(lambda width: _Channelled(width, lambda m, h: h))
    assert _rules(_patched) == explicit


class _Looked(nn.Module):
    def __init__(self, width, functional):
        super().__init__()
        self.width, self.functional = width, functional
        self.emb = nn.Embedding(10, width, scale_grad_by_freq=not functional)
        self.out = nn.Linear(width, 4)

    def forward(self, ids):
        h = F.embedding(ids, self.emb.weight, scale_grad_by_freq=True) if self.functional else self.emb(ids)
        return self.out(h)


@pytest.mark.parametrize("functional", [False, True], ids=["module", "functional"])
def test_an_embedding_scaling_its_gradient_by_id_frequency_is_refused(functional):
    """Before, the flag reached only the executor: the rules sized the gradient of an unscaled lookup."""
    with pytest.raises(FrontendError, match="scale_grad_by_freq other than torch's default is a setting no rule reads"):
        trace(lambda width: _Looked(width, functional), lambda m: (torch.randint(0, 10, (6, 5)),), (8, 16),
              {"ids": "BT"}, objective=CROSS_ENTROPY)


def test_every_module_rule_lists_its_constructor_settings():
    """`_check_module_flags` refuses a setting off torch's default unless listed: every ruled class but an activation
    has a list, naming only real constructor settings with a default."""
    for kinds, _ in frontend._MODULE_RULES:
        for kind in kinds if isinstance(kinds, tuple) else (kinds,):
            listed = next(frontend.MODULE_FLAGS[cls] for cls in kind.__mro__ if cls in frontend.MODULE_FLAGS)
            defaults = {name for name, parameter in inspect.signature(kind.__init__).parameters.items()
                        if parameter.default is not inspect.Parameter.empty}
            assert set(listed) <= defaults, (kind, set(listed) - defaults)


def _tokens(rows):
    return trace(lambda width: _Channelled(width, lambda m, h: rows(h)), lambda m: (torch.randn(6, 5, 8),), (8, 16),
                 {"x": "BTF"}, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("rows", [
    lambda h: h[:3], lambda h: h[3:], lambda h: h[::2], lambda h: h.narrow(0, 1, 4), lambda h: torch.cat([h, h[:1]]),
    lambda h: torch.cat([h, 2 * h]), lambda h: torch.cat([h[3:], h[:3]]), lambda h: h[:3] + h[3:],
    lambda h: torch.cat([h[:2], h[3:]]), lambda h: torch.cat([h, 2 * h])[3:9],
], ids=["head", "tail", "step", "narrow", "cat", "duplicated", "parts_reordered", "parts_mixed", "part_dropped",
        "stack_straddled"])
def test_rows_selected_from_the_batch_are_refused(rows):
    """Before, these traced with the batch rules of all six rows (the readout's uses counted per row kept)."""
    with pytest.raises(FrontendError, match="leaves a batch axis with"):
        _tokens(rows)


@pytest.mark.parametrize("rows", [
    lambda h: torch.cat([h[:3], h[3:]]), lambda h: torch.cat([2 * h[:2], h[2:5].sin(), h.narrow(0, 5, 1)]),
    lambda h: torch.cat([h, 2 * h])[6:],
], ids=["halves", "processed_thirds", "stack_block"])
def test_a_batch_partitioned_and_rejoined_in_order_traces(rows):
    """Each row still one example, processed apart: a partition is no batch mix (the h[:B//2] / h[B//2:] pattern),
    nor one operand's block of a stack of the batch's values."""
    assert "out.weight" in _tokens(rows).graph.params


def _reseeded(m, h):
    return h * (torch.rand(h.shape, generator=torch.Generator().manual_seed(0)) > 0.5)


def test_a_reseeded_random_draw_is_refused():
    """A draw from a generator seeded in the forward repeats every step: not the fresh noise the dropout rules read."""
    with pytest.raises(FrontendError, match="generator"):
        _channelled(_reseeded)


def test_a_python_random_layer_drop_is_refused():
    """Dynamo export would bake one ``random.random()`` draw into the graph as a constant branch."""
    def layer_drop(m, h):
        return h if random.random() < 0.5 else m.key(h)
    with pytest.raises(FrontendError, match="the forward drew random numbers in Python"):
        _channelled(layer_drop)


def test_a_norm_epsilon_varying_with_width_is_refused():
    """Before, the base build's epsilon was read as every width's."""
    def norm(m, h):
        return m.eps_norm(h)
    def build(width):
        model = _Channelled(width, norm)
        model.eps_norm = nn.LayerNorm(width, eps=width ** -2)
        return model
    with pytest.raises(FrontendError, match="normalization epsilon varies between builds"):
        trace(build, lambda m: (torch.randn(6, 8),), (8, 16), {"x": "BF"}, objective=CROSS_ENTROPY)


class _Blocks(nn.Module):
    """A residual stack whose last block's projection is zero-initialised."""

    def __init__(self, width, depth, zeroed=True):
        super().__init__()
        self.a, self.out = nn.Linear(8, width), nn.Linear(width, 4)
        self.blocks = nn.Sequential(*(_Residual(width) for _ in range(depth)))
        if zeroed:
            nn.init.zeros_(self.blocks[-1].fc.weight)

    def forward(self, x):
        return self.out(self.blocks(self.a(x)))


def _blocks(zeroed):
    return trace(lambda width, depth: _Blocks(width, depth, zeroed), lambda m: (torch.randn(6, 8),), None, {"x": "BF"},
                 axes={"width": (8, 16), "depth": (1, 2)}, objective=CROSS_ENTROPY)


def test_blocks_initialised_by_depth_index_are_refused():
    """Before, every block's init was read off block 0 (zero at depth 1): the deeper blocks' nonzero init unseen."""
    with pytest.raises(FrontendError, match="initialised unlike"):
        _blocks(True)


def _tempered(width):
    model = _Channelled(width, lambda m, h: h * m.temperature)
    model.temperature = torch.ones(1, requires_grad=True)
    return model


def test_a_trainable_tensor_that_is_no_parameter_is_refused():
    """Before, it was read as a fixed table: an optimizer given it trained a weight no rule sized."""
    with pytest.raises(FrontendError, match="temperature: a tensor that requires grad but is no registered parameter"):
        trace(_tempered, lambda m: (torch.randn(6, 8),), (8, 16), {"x": "BF"}, objective=CROSS_ENTROPY)


@pytest.mark.parametrize("view", [lambda w: w[:4], lambda w: w.t()], ids=["rows", "transpose"])
def test_parameters_overlapping_in_storage_are_refused(view):
    """Before, ``part`` and ``key.weight`` were independent parameters, while each update to ``part`` moves both."""
    def build(width):
        model = _Channelled(width, lambda m, h: m.key(h))
        model.part = nn.Parameter(view(model.key.weight.data))
        return model
    with pytest.raises(FrontendError, match="key.weight and part share storage as different tensors"):
        trace(build, lambda m: (torch.randn(6, 8),), (8, 16), {"x": "BF"}, objective=CROSS_ENTROPY)
