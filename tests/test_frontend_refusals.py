"""Options and forms of supported ops that the traced graph cannot represent: refused with a precise error under
``check=False`` (where no graph check would catch them), or traced exactly as torch executes them."""
import re
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.errors import FrontendError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.frontend import EXTENT_GUARDS, _canonical_norms, _extent_guards, _record, _symbolic_trace, trace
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
    heads = lambda y: y.view(2, 5, 2, m.width // 2).transpose(1, 2)  # noqa: E731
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


def test_a_hook_based_weight_norm_on_a_build_is_refused():
    """``weight_norm``'s forward pre-hook computes the weight the module reads (it raised a raw KeyError)."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.inner = torch.nn.utils.weight_norm(nn.Linear(width, width))

        def forward(self, x):
            return self.inner(x)

    with pytest.raises(FrontendError, match="^inner: module hook WeightNorm runs code the trace does not see"):
        trace(Model, TOKENS, (8, 16), {"x": "BTF"})


class _DeadBranch(nn.Module):
    """A branch of a second input times an exact zero constant, a literal or a one-element buffer (``zero``)."""
    def __init__(self, width, zero):
        super().__init__()
        self.width, self.zero = width, zero
        self.main, self.aux, self.out = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, 4)
        self.register_buffer("gate", torch.zeros(()))

    def forward(self, x, c):
        dead = torch.relu(self.aux(c))
        return self.out(torch.relu(self.main(x)) + (0.0 * dead if self.zero == "literal" else self.gate * dead))


@pytest.mark.parametrize("zero", ["literal", "buffer"])
def test_a_constant_zero_multiplier_is_an_exact_zero(zero):
    """It was a live scale of base factor 0 (fused or not), so the dead branch's parameters were stepped; the graph
    check reads the gradient the graph does not reach, its input's included, as zero."""
    graph = trace(lambda width: _DeadBranch(width, zero), lambda m: (*TOKENS(m), *TOKENS(m)), (8, 16),
                  {"x": "BTF", "c": "BTF"}).graph
    assert [op.kind for op in graph.ops if op.kind in ("zero", "scale")] == ["zero"]
    assert not [op for op in graph.ops if op.attrs.get("base_factor") == 0]
    assert set(derive_for(graph, ADAM).unstepped) == {"aux.weight", "aux.bias"}


class _Rows(nn.Module):
    """Tokens flattened into rows before the readout, as ``form`` writes it."""
    def __init__(self, width, form):
        super().__init__()
        self.width, self.form = width, form
        self.inp, self.out, self.flat = nn.Linear(width, width), nn.Linear(width, 4), nn.Flatten(0, 1)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        rows = {"reshape": lambda: h.reshape(-1, h.shape[-1]), "flatten": lambda: h.flatten(0, 1),
                "module": lambda: self.flat(h)}[self.form]()
        return self.out(rows)


def test_flattening_batch_and_positions_is_the_merged_batch_axis():
    """``flatten(0, 1)`` and ``nn.Flatten(0, 1)`` were refused as a flatten into features; returning the rows failed
    the graph check (the batch extent read as the rows')."""
    def ops(form):
        graph = trace(lambda width: _Rows(width, form), TOKENS, (8, 16), {"x": "BTF"}).graph
        return [(op.kind, op.output.name, [d.name for d in op.output.dims]) for op in graph.ops]

    assert ops("flatten") == ops("module") == ops("reshape")


class _Attention(nn.Module):
    """``nn.MultiheadAttention`` with its default ``need_weights=True``, the weights unread as ``form`` writes it."""
    def __init__(self, width, form):
        super().__init__()
        self.width, self.form = width, form
        self.attn, self.out = nn.MultiheadAttention(width, 2, batch_first=True), nn.Linear(width, 4)

    def forward(self, x):
        if self.form == "unpacked":
            attended, _ = self.attn(x, x, x)
        else:
            attended = self.attn(x, x, x, need_weights=self.form != "unneeded")[0]
        return self.out(x + attended)


def test_attention_weights_returned_unread_are_not_traced():
    """Refused as averaged weights with no output rule, though nothing read them."""
    def ops(form):
        graph = trace(lambda width: _Attention(width, form), TOKENS, (8, 16), {"x": "BTF"}).graph
        return [(op.kind, op.output.name) for op in graph.ops]

    assert ops("indexed") == ops("unpacked") == ops("unneeded")


class _Branched(nn.Module):
    """A hidden layer whose tanh and halves (under ``torch.no_grad()``, beside a cast that returns the layer itself)
    and sigmoid (under ``torch.inference_mode()``) feed a projection; the layer doubled when the input has more than 4
    positions; ``written``: the layer doubled in place under ``torch.no_grad()``."""
    def __init__(self, width, written=False):
        super().__init__()
        self.width, self.written = width, written
        self.inp, self.proj, self.out = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, 4)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        with torch.no_grad():
            if self.written:
                h.mul_(2)
            t, same, halves = torch.tanh(h), h.float(), torch.chunk(h, 2, -1)
        with torch.inference_mode():
            s = torch.sigmoid(h)
        if x.shape[1] > 4:
            h = 2 * h
        return self.out(same + h * torch.cat(halves, -1) + self.proj(t + s.clone()))


def test_an_exported_grad_mode_switch_and_extent_branch_are_read():
    """Dynamo's ``_set_grad_enabled`` nodes were dropped (the no_grad region traced as differentiable) and its guards
    on input extents discarded (the branch specialised silently)."""
    graph = trace(_Branched, TOKENS, (8, 16), {"x": "BTF"}, use_export=True).graph
    stopped = [op.inputs[0].producer for op in graph.ops if op.kind == "stop_gradient"]
    assert sorted(op.attrs.get("fn", op.kind) for op in stopped) == ["reshape", "reshape", "sigmoid", "tanh"]
    (guards,) = [s for s in graph.stated if s.name == "traced extent guards"]
    assert "where 5 <= x.shape[1] (" in guards.statement
    with pytest.raises(FrontendError, match="an in-place write with grad off to a value with grad"):
        trace(lambda width: _Branched(width, written=True), TOKENS, (8, 16), {"x": "BTF"}, use_export=True)


class _Augmented(nn.Module):
    """tanh of a hidden layer made under ``torch.no_grad()``, then added to in place: the layer under no_grad
    (``inside``) or a learned shift with grad (``after``)."""
    def __init__(self, width, case):
        super().__init__()
        self.width, self.case = width, case
        self.inp, self.out = nn.Linear(width, width), nn.Linear(width, 4)
        self.shift = nn.Parameter(torch.randn(width) / 4)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        with torch.no_grad():
            t = torch.tanh(h)
            if self.case == "inside":
                t += h
        if self.case == "after":
            t += self.shift
        return self.out(h + t)


@pytest.mark.parametrize("case, cut", [("inside", ["add", "tanh"]), ("after", ["tanh"])])
def test_an_exported_in_place_write_is_cut_as_torch_cuts_it(case, cut):
    """The cut was read after the run and spared a call returning an argument: ``t += h`` under no_grad (it returns
    the argument without grad) and tanh written in place later with grad (it then had a history) were not cut."""
    graph = trace(lambda width: _Augmented(width, case), TOKENS, (8, 16), {"x": "BTF"}, use_export=True).graph
    stopped = [op.inputs[0].producer for op in graph.ops if op.kind == "stop_gradient"]
    assert sorted(op.attrs.get("fn", op.kind) for op in stopped) == cut


def test_extent_guards_keep_those_a_branch_sets():
    """Strides, offsets, parameter sizes, a feature extent's value and Dynamo's own lower bound set no branch; a
    nested input's guard and an unrecognised one are kept (they were dropped)."""
    codes = ("L['x'].stride()[0] == 16*L['x'].size()[1]", "L['x'].storage_offset() == 0", "L['x'].size()[2] == 16",
             "L['self']._modules['l']._parameters['weight'].size()[0] == 8", "2 <= L['x'].size()[0]",
             "L['x'].size()[1] == 6", "5 <= L['x']['ids'].size()[1]", "Eq(Mod(L['x'].size()[1], 2), 0)",
             "L['n'] == 3")
    assert _extent_guards([SimpleNamespace(meta={EXTENT_GUARDS: codes})], {"x": "BTF"}) == (
        "x.shape[1] == 6", "5 <= x['ids'].shape[1]", "Eq(Mod(x.shape[1], 2), 0)", "L['n'] == 3")
