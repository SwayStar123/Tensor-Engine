"""A parameter whose parts reach the loss on their own paths (`parts`): a fused q / k / v projection.
With an exchange for every part (q against k through their product, v against the output projection) the fused rule is
the separate one's gauge image and every part binds; without one (no output projection) the shared rule starves the
value slice, which the derivation reports. One row-coupled step (Muon, Shampoo) over slices of unequal gradients moves
them by shares the slices' gradient spectra set (`calculus.RowBlocks`). Measured on the user's module (`slope_null`)."""
import copy
import math
from dataclasses import fields, replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from tests.cached import cache, copied
from tests.slope_null import Mean, slopes
from tests.test_frontend_cases import rendered
from tensor_engine import ADAM, DUAL, LION, MUON, SGD, SHAMPOO, SOAP, derive_for, lint, parameterize, trace
from tensor_engine.validate import _unrefused
from tensor_engine import parts, rescaling, solve
from tensor_engine.assumptions import EPS_DAMPED_ONSET, Assumptions, GradientScale, NotDerived, NotMaximal
from tensor_engine.calculus import Assignment, Chain, Elementwise, Kronecker, Manifold, Orthogonal, Rotated, RowBlocks
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Mono, mono_max, mono_min
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.geometry import ROW_SPHERE_RAW, SPHERE
from tensor_engine.graph import Graph
from tensor_engine.newton_schulz import Orthogonaliser, ROW_BLOCK_SATURATION
from tensor_engine.param_geometry import is_matrix, is_vector
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.parts import below_maximum, sliced, split
from tensor_engine.provenance import backward_regimes
from tensor_engine.update_norms import Balanced, Clipped, SignOrthogonal
from tensor_engine.validate import BASE_EPS

T, V, HEADS = 4, 32, 2
RATIOS = (2, 4, 8, 16)          # widths 16 to 128: the delta slopes' finite-width bias stays inside the band


class Attention(nn.Module):
    """Embedding, pre-norm attention added to the stream, norm, head. ``slicing``: "separate" q / k / v projections,
    or one fused projection cut by "chunk" or by a head-major "unbind" (with a bias, as timm and GPT-2 have)."""

    def __init__(self, width, slicing="chunk", out_proj=True, separate_bias=False):
        super().__init__()
        self.slicing, self.out_proj = slicing, out_proj
        self.emb, self.norm1, self.norm2 = nn.Embedding(V, width), nn.LayerNorm(width), nn.LayerNorm(width)
        if slicing == "separate":
            self.q, self.k, self.v = (nn.Linear(width, width, bias=separate_bias) for _ in range(3))
        else:
            self.qkv = nn.Linear(width, 3 * width, bias=slicing == "unbind")
        self.o = nn.Linear(width, width, bias=False) if out_proj else None
        self.head = nn.Linear(width, V, bias=False)

    def forward(self, tokens):
        x = self.emb(tokens)
        h = self.norm1(x)
        b = x.shape[0]
        if self.slicing == "unbind":
            q, k, v = self.qkv(h).view(b, T, 3, HEADS, -1).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            if self.slicing == "chunk":
                q, k, v = self.qkv(h).chunk(3, -1)
            else:
                q, k, v = self.q(h), self.k(h), self.v(h)
            q, k, v = (t.view(b, T, HEADS, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, T, -1)
        return self.head(self.norm2(x + (self.o(a) if self.out_proj else a)))


def example(_model):
    return (torch.randint(0, V, (2, T)),)


def derived(build, optimizer=ADAM):
    traced = trace(build, example, (8, 16), {"tokens": "BT"})
    return traced, derive_for(traced.graph, optimizer)


def slices(derivation, param="qkv.weight"):
    """The fused projection's slices (q, k, v), in graph order."""
    found = [s for s in sliced(derivation.graph) if s.param == param]
    readers = {p.reader for p in split(derivation.graph, found)[1].values() if p.param == param}
    return [op.output.name for op in derivation.graph.ops if op.output.name in readers]


def outputs(derivation, projections):
    """The q, k, v tensors of the separate model: its projections' outputs."""
    return [next(op.output.name for op in derivation.graph.ops
                 if op.param is not None and op.param.name == f"{p}.weight") for p in projections]


def branch(derivation):
    """The attention branch the stream adds: the stream add's input that is not the embedding."""
    add = next(op for op in derivation.graph.ops if op.kind == "add")
    return next(t.name for t in add.inputs if t.name != "emb.weight")


@copied
def separate_without_output(optimizer):
    """The separate-projection model's derivation, once per optimizer for the slicings that compare with it."""
    return derived(lambda w: Attention(w, "separate", out_proj=False), optimizer)[1]


@cache
def _attention_with_output(slicing, optimizer):
    return derived(lambda w: Attention(w, slicing), optimizer)[1]


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON, LION, SHAMPOO, DUAL],
                         ids=["adam", "sgd", "muon", "lion", "shampoo", "dual"])
@pytest.mark.parametrize("slicing", ["chunk", "unbind"])
def test_value_slice_without_exchange_is_reported_with_its_separate_rule(slicing, optimizer):
    """Without an output projection the value slice has nothing to trade scale with: the fused rule (bound by the
    scores) starves it, and its maximum alone is the separate model's value rule; with one, every slice binds."""
    _, fused = derived(lambda w: Attention(w, slicing, out_proj=False), optimizer)
    separate = separate_without_output(optimizer)
    value = slices(fused)[2]
    found = {(part.reader, kind, axis): alone for (part, kind, axis), (_, alone) in
             below_maximum(fused, sliced(fused.graph)).items() if part.param == "qkv.weight"}
    v = separate.params["v.weight"]
    assert found == {(value, "sigma", "width"): v.sigma.get("width"), (value, "mu", "width"): v.mu.get("width")}
    (issue,) = [issue for issue in fused.issues if "qkv.weight" in getattr(issue, "params", ())]
    assert isinstance(issue, NotMaximal) and value in issue
    exchanged = _attention_with_output(slicing, optimizer)
    assert not below_maximum(exchanged, sliced(exchanged.graph))


class Stacked(nn.Module):
    """`Attention`'s residual block repeated ``depth`` times (its own pre-norm, the stream added inside)."""

    def __init__(self, width, depth, slicing="chunk", out_proj=True):
        super().__init__()
        self.emb, self.norm, self.head = nn.Embedding(V, width), nn.LayerNorm(width), nn.Linear(width, V, bias=False)
        self.blocks = nn.ModuleList(Block(width, slicing, out_proj) for _ in range(depth))

    def forward(self, tokens):
        x = self.emb(tokens)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


class Block(nn.Module):
    def __init__(self, width, slicing, out_proj):
        super().__init__()
        self.slicing, self.norm = slicing, nn.LayerNorm(width)
        if slicing == "separate":
            self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        else:
            self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.o = nn.Linear(width, width, bias=False) if out_proj else None

    def forward(self, x):
        b, h = x.shape[0], self.norm(x)
        q, k, v = self.qkv(h).chunk(3, -1) if self.slicing == "chunk" else (self.q(h), self.k(h), self.v(h))
        q, k, v = (t.view(b, T, HEADS, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, T, -1)
        return x + (a if self.o is None else self.o(a))


def stacked(**options):
    traced = trace(lambda width, depth: Stacked(width, depth, **options), example, None, {"tokens": "BT"},
                   axes={"width": (8, 16), "depth": (1, 2)})
    return derive_for(traced.graph, ADAM)


def test_a_depth_stacked_fused_projection_with_exchanges_binds_every_slice():
    exchanged = stacked()
    (s,) = sliced(exchanged.graph)
    assert (s.param, s.reason) == ("blocks.0.qkv.weight", None)
    assert not below_maximum(exchanged, [s])
    assert not [issue for issue in exchanged.issues if isinstance(issue, NotMaximal)]


def test_a_depth_stacked_fused_projection_is_checked_along_both_axes():
    """Stacked blocks without an output projection: the fused rule carries the block's L^-1 on q and k too (their
    scores vanish, a degenerate read) and starves v along width; each slice's maximum alone is the separate stacked
    model's exponent along that axis."""
    fused, separate = stacked(out_proj=False), stacked(slicing="separate", out_proj=False)
    (s,) = sliced(fused.graph)
    assert (s.param, s.reason) == ("blocks.0.qkv.weight", None)
    found = below_maximum(fused, [s])
    names = dict(zip(slices(fused, s.param), ("q", "k", "v")))
    assert {(names[part.reader], axis) for part, _, axis in found} == {("q", "depth"), ("k", "depth"), ("v", "width")}
    for (part, kind, axis), (_, alone) in found.items():
        assert alone == getattr(separate.params[f"blocks.0.{names[part.reader]}.weight"], kind).get(axis)
    assert any(isinstance(issue, NotMaximal) and issue.params == (s.param,) for issue in fused.issues)


def test_a_param_issue_keeps_its_type_and_params_through_copy_and_pickle():
    """Cached derivations are deep-copied (`tests/cached.py`) and parallel runs pickle them."""
    import copy
    import pickle
    from tensor_engine.assumptions import NotMaximal
    issue = NotMaximal("w: a slice below its maximum", ("w",), "split w")
    for copied in (copy.deepcopy(issue), pickle.loads(pickle.dumps(issue))):
        assert (type(copied), copied, copied.params, copied.fix) == (NotMaximal, issue, ("w",), "split w")


def test_a_slice_below_its_maximum_is_linted_as_not_maximal():
    """Its own lint kind, not "undetermined": the theory determines what the slice attains alone."""
    traced, d = derived(lambda w: Attention(w, out_proj=False))
    (finding,) = [f for f in lint(traced, derivation=d) if "qkv.weight" in f.params and f.kind in
                  ("not_maximal", "undetermined")]
    (issue,) = [issue for issue in d.issues if isinstance(issue, NotMaximal)]
    assert finding.kind == "not_maximal" and finding.reason == str(issue)


@pytest.mark.parametrize("held", ["pretrained", "init", "zero"])
def test_a_given_init_is_held_not_raised(held):
    """A fused projection whose init the derivation was given (pretrained, ``init=``, or zero) is not reported as able
    to raise its init scale: that sigma is not the solve's; its update, when trained, still is."""
    traced, free = derived(lambda w: Attention(w, out_proj=False))
    if held == "pretrained":
        traced.graph.freeze("qkv.weight", pretrained=True)
        d = derive_for(traced.graph, ADAM)
    else:
        d = derive_for(traced.graph, ADAM, init={"qkv.weight": "zero" if held == "zero" else
                                                 free.params["qkv.weight"].sigma})
    assert ("qkv.weight" in d.given_inits) is (held != "zero")
    kinds = {kind for (part, kind, _) in below_maximum(d, sliced(d.graph)) if part.param == "qkv.weight"}
    assert kinds == (set() if held == "pretrained" else {"mu"})


def test_a_parameter_named_as_another_uses_output_keeps_its_copies_apart():
    """Parameter and tensor names are apart: the fused weight renamed to a broadcast gain's use output (and the gain to
    the weight's name) derives the same rules and issues under the names swapped."""
    traced, d = derived(lambda w: Attention(w), MUON)
    swap = {"qkv.weight": "norm1.bias", "norm1.bias": "qkv.weight"}
    renamed = copy.deepcopy(traced.graph)
    renamed.params = {swap.get(name, name): param for name, param in renamed.params.items()}
    for name, param in renamed.params.items():
        param.name = name
    r = derive_for(renamed, MUON)
    assert {swap.get(name, name): (p.sigma, p.mu) for name, p in r.params.items()} == {
        name: (p.sigma, p.mu) for name, p in d.params.items()}
    assert [str(i).replace("norm1.bias", "qkv.weight") for i in r.issues] == [str(i) for i in d.issues]


class SwiGLU(nn.Module):
    """A fused gate / up projection chunked in two: both slices read alike (silu(a) * b), so one rule fits both."""

    def __init__(self, width):
        super().__init__()
        self.emb, self.norm = nn.Embedding(V, width), nn.LayerNorm(width)
        self.up, self.down = nn.Linear(width, 4 * width, bias=False), nn.Linear(2 * width, width, bias=False)
        self.head = nn.Linear(width, V, bias=False)

    def forward(self, tokens):
        x = self.emb(tokens)
        gate, up = self.up(self.norm(x)).chunk(2, -1)
        return self.head(x + self.down(F.silu(gate) * up))


def test_fused_gate_and_up_bind_together():
    _, d = derived(SwiGLU)
    assert [s.param for s in sliced(d.graph)] == ["up.weight"]
    assert below_maximum(d, sliced(d.graph)) == {}
    assert not [issue for issue in d.issues if "up.weight" in issue]


def test_a_model_without_slices_skips_the_check(monkeypatch):
    """No parameter reaches two slices: neither the graph copy nor the lineage sweep runs, and nothing is added."""
    def refuse(*args, **kwargs):
        raise AssertionError("the slice check ran")
    monkeypatch.setattr(parts, "split", refuse)
    monkeypatch.setattr(parts, "init_provenance", refuse)
    _, d = derived(lambda w: Attention(w, "separate"))
    assert parts.check(d) == ([], ())


def test_an_infeasible_held_point_is_reported_not_raised(monkeypatch):
    _, d = derived(lambda w: Attention(w, out_proj=False))

    def infeasible(*args, **kwargs):
        raise solve.Infeasible("stale pin")
    monkeypatch.setattr(solve, "maxima_alone", infeasible)
    (issue,), stated = parts.check(d)
    assert issue.params == ("qkv.weight",) and "maximality check failed" in issue and "stale pin" in issue
    assert stated == ()


class Packed(nn.Module):
    """Attention added to an un-normed stream, its projections written as nn.MultiheadAttention ("mha": one packed
    in_proj used three times), one fused Linear ("fused"), three Linears ("separate"), or a fused Linear under a
    LayerNorm over its output ("normed", no output projection)."""

    def __init__(self, width, form="mha"):
        super().__init__()
        self.form = form
        self.emb = nn.Embedding(V, width)
        if form == "mha":
            self.attn = nn.MultiheadAttention(width, HEADS, bias=False, batch_first=True)
        elif form == "separate":
            self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        else:
            self.qkv = nn.Linear(width, 3 * width, bias=False)
        if form == "normed":
            self.norm = nn.LayerNorm(3 * width)
        elif form != "mha":
            self.out = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, V, bias=False)

    def forward(self, tokens):
        x = self.emb(tokens)
        if self.form == "mha":
            return self.head(x + self.attn(x, x, x, need_weights=False)[0])
        b = x.shape[0]
        if self.form == "separate":
            q, k, v = self.q(x), self.k(x), self.v(x)
        else:
            q, k, v = (self.norm(self.qkv(x)) if self.form == "normed" else self.qkv(x)).chunk(3, -1)
        q, k, v = (t.view(b, T, HEADS, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, T, -1)
        return self.head(x + (a if self.form == "normed" else self.out(a)))


class Reused(nn.Module):
    """One fused q / k / v projection used by two attention layers (a tied weight): each use reads every row."""

    def __init__(self, width):
        super().__init__()
        self.emb, self.qkv = nn.Embedding(V, width), nn.Linear(width, 3 * width, bias=False)
        self.head = nn.Linear(width, V, bias=False)

    def attend(self, x):
        q, k, v = (t.view(x.shape[0], T, HEADS, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        return x + F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape[0], T, -1)

    def forward(self, tokens):
        return self.head(self.attend(self.attend(self.emb(tokens))))


@pytest.mark.parametrize("build, reason", [
    (lambda w: Packed(w, "normed"), "a reader on the way to its slices mixes rows or reads another input"),
    (Reused, "its slices do not read each of its rows exactly once")], ids=["normed", "reused"])
def test_a_sliced_parameter_that_cannot_be_split_is_stated(build, reason):
    _, d = derived(build)
    assert ("qkv.weight", reason) in [(s.param, s.reason) for s in sliced(d.graph)]
    (statement,) = [s for s in d.stated if s.name == "slice maximality unchecked"]
    assert f"qkv.weight ({reason})" in statement.statement


def _coefficients(rule) -> dict:
    return {c: getattr(rule, c) for c in COEFFICIENTS}


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON, LION], ids=["adam", "sgd", "muon", "lion"])
def test_a_packed_in_proj_is_split_as_the_fused_projection(optimizer):
    """nn.MultiheadAttention's in_proj, one parameter used three times, each use read through its own disjoint row
    slice, is split as the one-use fused projection: the two writings' rules are equal."""
    _, mha = derived(lambda w: Packed(w), optimizer)
    _, fused = derived(lambda w: Packed(w, "fused"), optimizer)
    assert [(s.param, s.reason) for s in sliced(mha.graph)] == [("attn.in_proj_weight", None)]
    names = {"attn.in_proj_weight": "qkv.weight", "attn.out_proj.weight": "out.weight"}
    a, b = parameterize(mha, optimizer), parameterize(fused, optimizer)
    assert {names.get(n, n): _coefficients(rule) for n, rule in a.items()} == {
        n: _coefficients(rule) for n, rule in b.items()}
    # its q and k are two uses of one tensor, not two slices of one use: `contract._distinct_sources` keeps their
    # product law stated
    assert {s.name for s in mha.stated} - {s.name for s in fused.stated} == {"contraction forward product law"}
    assert {s.name for s in fused.stated} <= {s.name for s in mha.stated}


@pytest.mark.parametrize("optimizer, exact", [
    (SGD, "exact"), (LION, "exact"), (ADAM, "per-entry eps"), (MUON, "row-coupled"), (SHAMPOO, "row-coupled")],
    ids=["sgd", "lion", "adam", "muon", "shampoo"])
def test_a_fused_projections_rules_are_the_separate_ones_moved_along_the_value_gauge(optimizer, exact):
    """The fused projection's one init is the separate q and k's (their scores bind it), so its value slice sits below
    the separate v and the output projection makes up the difference: the fused rules are the separate ones moved
    along the separate graph's v / out gauge (`rescaling.gauges`, `rescaling.moved_rule`), q and k unmoved, all others
    equal. Exactly under SGD and Lion; under Adam but for the one per-entry eps, its smallest slice's, which the v
    slice's moved eps is not; under a row-coupled step (Muon, Shampoo) the whole-matrix eps reads the largest slice
    and the one step moves each slice at its rule only under `parts.ROW_BLOCK_SPECTRA`."""
    _, separate = derived(lambda w: Packed(w, "separate"), optimizer)
    _, fused = derived(lambda w: Packed(w, "fused"), optimizer)
    a, b = parameterize(separate, optimizer), parameterize(fused, optimizer)
    (direction,) = [v for g in rescaling.gauges(separate.graph, optimizer) for v in g.basis
                    if set(v) == {"v.weight", "out.weight"}]
    assert a["q.weight"].init_std == a["k.weight"].init_std     # the one init q and k bind
    unit = (a["q.weight"].init_std - a["v.weight"].init_std) * Fraction(1, direction["v.weight"])
    assert unit != ONE
    expected = {name: _coefficients(rule) for name, rule in a.items()} | {
        name: rescaling.moved_rule(a[name], unit * k, optimizer, separate.params[name]) for name, k in direction.items()}
    qkv = _coefficients(b["qkv.weight"])
    eps = [expected[f"{p}.weight"].pop("eps") for p in "qkv"]
    if exact == "exact":
        assert qkv.pop("eps") == eps[2] is None
    elif exact == "per-entry eps":
        assert qkv.pop("eps") == mono_min(eps) != eps[2]
    else:
        assert qkv.pop("eps") == mono_max(eps) == eps[2]
    assert all(expected[f"{p}.weight"] == qkv for p in "qkv")
    assert {name: expected[name] for name in b if name != "qkv.weight"} == {
        name: _coefficients(rule) for name, rule in b.items() if name != "qkv.weight"}
    assert (parts.ROW_BLOCK_SPECTRA in b["qkv.weight"].assumes) is (exact == "row-coupled")


def _halved(other: str) -> Graph:
    """W0's two row halves each read by the loss, with ``other``: a second use of W0 read whole ("whole"), unread
    ("unread") or transposed as a head ("transposed"); a bias on the halves' way that is also added elsewhere ("bias
    elsewhere"), nowhere else ("bias") or also to a second projection cut into halves ("tied bias"); or the halves
    shrunk to their first quarters, leaving gaps ("gapped")."""
    g = Graph()
    vocab, d, rows, half, out = (g.dim("vocab"), g.dim("d", width=1), g.dim("rows", width=1), g.dim("half", width=1),
                                 g.dim("out"))
    x = g.linear(g.input("tokens", vocab), d, "W_in")
    projections = [g.linear(x, rows, "W0")] + ([g.linear(x, rows, "W2")] if other == "tied bias" else [])
    if other.startswith("bias") or other == "tied bias":
        projections = [g.bias(full, f"b{k}", param_name="b") for k, full in enumerate(projections)]
    if other == "bias elsewhere":
        g.loss(g.linear(g.bias(g.linear(x, rows, "Z"), "b1", param_name="b"), out, "R_b"))
    elif other == "whole":
        g.loss(g.linear(g.linear(g.norm(x, "h"), rows, "W1", shared="W0"), out, "R_w"))
    elif other == "unread":
        g.linear(g.norm(x, "h"), rows, "W1", shared="W0")
    elif other == "transposed":
        g.loss(g.linear(g.linear(x, rows, "Z"), d, "W1", shared="W0", parameter_transpose=True))
    span = Fraction(1, 4 if other == "gapped" else 2)
    for k, full in enumerate(projections):
        for i in range(2):
            cut = g.slice(full, (half,), f"s{k}{i}", select={0: (Fraction(i, 2), Fraction(i, 2) + span)})
            g.loss(g.linear(cut, out, f"R{k}{i}"))
    return g


@pytest.mark.parametrize("other, reason", [
    ("whole", "a reader on the way to its slices mixes rows or reads another input"),
    ("unread", "a reader on the way to its slices mixes rows or reads another input"),
    ("transposed", "its output's features are not its rows"),
    ("bias elsewhere", "a parameter on the way to its slices is also used off them"), ("bias", None),
    ("tied bias", "a parameter on the way to its slices is also used off them"),
    ("gapped", "its slices do not read each of its rows exactly once")])
def test_a_parameter_with_a_use_off_its_slices_is_not_split(other, reason):
    """A second use read but not through its slices, a bias on the slices' way read elsewhere too or by another split's
    slices (its copies would untie it), or rows no slice reads keep the parameter whole; a bias whose every use is on
    the way is split with it, not on its own."""
    found = {s.param: s.reason for s in sliced(_halved(other))}
    assert found["W0"] == reason
    assert found.get("W2") == (reason if other == "tied bias" else None)
    assert ("b" in found) is (other == "bias elsewhere")


def test_a_gapped_matrix_keeps_its_whole_matrix_step():
    """Rows no slice reads are left in the one matrix: a row-coupled step over it (Muon) is read as moving each slice at
    the rule, stated, not split into slices that drop the gap from its geometry."""
    d = derive_for(_halved("gapped"), MUON)
    assert any(s.name == "row-block step unchecked" and "W0" in s.statement for s in d.stated)
    assert not d.issues


@pytest.mark.parametrize("parts_per_use, reason", [
    (2, "its slices do not read each of its rows exactly once"), (4, None)], ids=["common-rows", "disjoint-rows"])
def test_several_uses_are_split_only_where_their_slices_rows_are_disjoint(parts_per_use, reason):
    """One matrix applied to two inputs, each output cut into ``parts_per_use`` row slices: reading two of them per use,
    the same two (halves) read every row twice, so it is not split; the first use's two quarters and the second's
    other two read each row at most once, so it is."""
    g = Graph()
    vocab, d, rows, piece, out = (g.dim("vocab"), g.dim("d", width=1), g.dim("rows", width=1),
                                  g.dim("piece", width=1), g.dim("out"))
    x = g.linear(g.input("tokens", vocab), d, "W_in")
    for use, source in enumerate((x, g.norm(x, "h"))):
        full = g.linear(source, rows, f"W{use}", shared=None if use == 0 else "W0")
        for i in range(2):
            at = i + (use * 2 if parts_per_use == 4 else 0)
            cut = g.slice(full, (piece,), f"s{use}{i}", select={0: (Fraction(at, parts_per_use),
                                                                     Fraction(at + 1, parts_per_use))})
            g.loss(g.linear(cut, out, f"R{use}{i}"))
    (s,) = sliced(g)
    assert (s.param, s.reason) == ("W0", reason)


def test_a_packed_weight_used_once_per_slice_is_split():
    """`nn.MultiheadAttention`'s in_proj, applied once per q / k / v slice: its uses read disjoint rows, so each slice
    is its own parameter, nothing stated unchecked."""
    _, d = derived(lambda w: Packed(w))
    assert [(s.param, s.reason) for s in sliced(d.graph)] == [("attn.in_proj_weight", None)]
    assert len(slices(d, "attn.in_proj_weight")) == 3
    assert not [s for s in d.stated if s.name in ("slice maximality unchecked", "row-block step unchecked")]


class CrossAttention(nn.Module):
    """Queries from the tokens, keys and values from a memory, through one packed q / k / v projection: as
    `nn.MultiheadAttention` ("mha") or by hand, the packed weight applied once per slice ("hand")."""

    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.emb, self.mem = nn.Embedding(V, width), nn.Embedding(V, width)
        self.mha = nn.MultiheadAttention(width, HEADS, batch_first=True)
        if form == "hand":
            self.in_proj, self.out_proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
            for mine, theirs in ((self.in_proj, (self.mha.in_proj_weight, self.mha.in_proj_bias)),
                                 (self.out_proj, (self.mha.out_proj.weight, self.mha.out_proj.bias))):
                mine.weight.data.copy_(theirs[0].data)
                mine.bias.data.copy_(theirs[1].data)
            del self.mha
        self.head = nn.Linear(width, V, bias=False)

    def forward(self, tokens, memory):
        x, m = self.emb(tokens), self.mem(memory)
        if self.form == "mha":
            return self.head(x + self.mha(x, m, m, need_weights=False)[0])
        n = x.shape[-1]
        q, k, v = (self.in_proj(t)[..., i * n:(i + 1) * n].view(t.shape[0], T, HEADS, -1).transpose(1, 2)
                   for i, t in enumerate((x, m, m)))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape[0], T, -1)
        return self.head(x + self.out_proj(a))


CROSS_NAMES = {"mha.in_proj_weight": "in_proj.weight", "mha.in_proj_bias": "in_proj.bias",
               "mha.out_proj.weight": "out_proj.weight", "mha.out_proj.bias": "out_proj.bias"}


def test_packed_cross_attention_derives_the_hand_written_rules():
    """Packed cross-attention (queries and keys / values from different inputs) splits per slice as self-attention
    does: `nn.MultiheadAttention` and the same packed weight applied by hand derive the same coefficients."""
    def rules(form):
        traced = trace(lambda w: CrossAttention(w, form), lambda _m: (torch.randint(0, V, (2, T)),) * 2, (8, 16),
                       {"tokens": "BT", "memory": "BT"})
        d = derive_for(traced.graph, ADAM)
        assert all(s.reason is None for s in sliced(d.graph))
        return rendered(d, lambda name: CROSS_NAMES.get(name, name))
    assert rules("mha") == rules("hand")


def measured(build):
    traced, d = derived(build)
    # the attention scores and probabilities inside F.scaled_dot_product_attention are measured on its reference path
    return d, slopes(build, example, traced, d, parameterize(d, ADAM), ADAM, ratios=RATIOS)


@pytest.fixture
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def differential(fused, separate, pairs):
    """Per (quantity, fused tensor, separate tensor): the engine's slope difference and the measured one (`Mean`),
    both models' nulls combined (the seed sets draw the same normals, but the models' base constants differ, e.g.
    the q and k inits' product, which moves the scores' softmax at finite width: the paired spread is not their
    null)."""
    out = {}
    for quantity in ("forward", "delta"):
        for f, s in pairs:
            (ef, mf), (es, ms) = fused[quantity, f], separate[quantity, s]
            out[quantity, f, s] = (ef - es, Mean.of(mf) - Mean.of(ms))
    return out


def test_fused_projection_is_the_separate_rule_up_to_exchanges(float64):
    """Fused q / k / v with an output projection: each slice moves at the engine's exponents, and against the separate
    model the slices differ by the exchanges where the engine says so (v down and o up by the same power; q and k
    agree, the separate pair's exchange split equally as the fused rule splits it) while the attention branch and the
    stream do not; the value slice's alternative (no exchange: the separate exponent) lies outside the band."""
    d, fused = measured(lambda w: Attention(w))
    e, separate = measured(lambda w: Attention(w, "separate"))
    for name in slices(d):
        engine, slope = fused["forward", name]
        assert Mean.of(slope).within(engine), name
    shared = [("o.weight", "o.weight"), ("add", "add")]
    pairs = list(zip(slices(d), outputs(e, "qkv"))) + shared
    moved = set()
    for (quantity, f, s), (engine, diff) in differential(fused, separate, pairs).items():
        assert diff.within(engine), (quantity, f, s, diff)
        if engine != 0:
            assert (f, s) not in shared and diff.rejects(0, at=engine), (quantity, f, s, diff)
            moved.add(s)
    assert moved == {"v.weight"}


def test_starved_value_slice_moves_the_stream_less_than_the_separate_one(float64):
    """Without an output projection the fused rule's attention branch (the value slice's write to the stream) is
    measured below the separate model's at init and per step, by the engine's gap; the gap is not zero."""
    d, fused = measured(lambda w: Attention(w, out_proj=False))
    e, separate = measured(lambda w: Attention(w, "separate", out_proj=False))
    for (quantity, f, s), (engine, diff) in differential(fused, separate, [(branch(d), branch(e))]).items():
        assert engine < 0
        assert diff.within(engine), (quantity, diff)
        assert diff.rejects(0, at=engine), (quantity, diff)


# ----- one step over the row slices (`calculus.RowBlocks`, `parts.row_block_steps`) --------------------------------

FEATURES, OUT = 16, 8


class Pooled(nn.Module):
    """Data into one projection fused from a hidden slice (added to a normalised stream read by a readout) and a slice
    summed per group into a fixed readout: the second slice's gradient is the readout's, Theta(1), the first's the
    stream's, n^-1. The data input holds the projection's input fixed, so a slice's delta is its rows' update."""

    def __init__(self, width, groups=2):
        super().__init__()
        self.groups = groups
        self.fused = nn.Linear(FEATURES, 2 * width, bias=False)
        self.inp, self.norm = nn.Linear(FEATURES, width, bias=False), nn.LayerNorm(width, elementwise_affine=False)
        self.head, self.pooled = nn.Linear(width, OUT, bias=False), nn.Linear(groups, OUT, bias=False)

    def forward(self, x):
        a, z = self.fused(x).chunk(2, -1)
        pooled = self.pooled(z.view(x.shape[0], x.shape[1], self.groups, -1).sum(-1))
        return self.head(self.norm(self.inp(x) + F.relu(a))) + pooled


def features(tokens=(2, T)):
    return lambda _model: (torch.randn(*tokens, FEATURES),)


def pooled(optimizer, tokens=(2, T)):
    """The traced `Pooled`, its derivation and its (hidden, pooled) slices."""
    traced = trace(Pooled, features(tokens), (8, 16), {"x": "BTF"})
    d = derive_for(traced.graph, optimizer)
    return traced, d, slices(d, "fused.weight")


def row_issues(d):
    return [i for i in d.issues if isinstance(i, NotDerived) and "over slices of unequal gradients" in i]


@pytest.mark.parametrize("optimizer", [MUON, SHAMPOO, SOAP, ADAM, Chain(Balanced())], ids=lambda o: o.name)
def test_balanced_slices_take_one_step_at_the_rule(optimizer):
    """Fused q / k / v with an output projection: the slices' gradients share one scale at the derived point, so the
    step moves each at the rule. A row-coupled step assumes comparable spectra."""
    _, d = derived(lambda w: Attention(w), optimizer)
    assert len({d.grad[name] for name in slices(d)}) == 1
    coupled = optimizer.transform.row_blocks not in (RowBlocks.OWN, RowBlocks.POOLED)
    premises = {parts.ROW_BLOCK_SPECTRA} if coupled else set()
    steps = parts.row_block_steps(d, optimizer)
    assert (steps.shifts, steps.eps_gradients, steps.issues) == ({}, {}, [])
    regimes = set(backward_regimes(d.graph, d.assumptions, d.scales)["qkv.weight"])    # the slices' gradients' own
    assert set(steps.stated) - regimes == premises
    assert set(steps.param_stated) <= {"qkv.weight"}
    assert set(steps.param_stated.get("qkv.weight", ())) - regimes == premises
    rule = parameterize(d, optimizer)["qkv.weight"]
    assert (parts.ROW_BLOCK_SPECTRA in rule.assumes) == coupled
    assert not [i for i in d.issues if "qkv.weight" in i.params]


# name -> (model, optimizer): peak-sized steps' readers; eps onset readings, whole and by slices
INIT_READERS = {
    "sgd-chunk": (lambda w: Attention(w, "chunk"), SGD),
    "sgd-unbind": (lambda w: Attention(w, "unbind"), SGD),
    "adam-unbind": (lambda w: Attention(w, "unbind"), ADAM),
    "adam-detached": (lambda w: DetachedValue(w, "chunk"), ADAM),
}


@pytest.mark.parametrize("case", INIT_READERS)
def test_every_init_scale_reading_states_its_backward_regimes(monkeypatch, case):
    """Each init-scale gradient evaluation `derive_for` reads at training scale, on the whole graph or its split one,
    rests on its backward regimes, stated on what its reader reads: a peak-sized step's parameters (on the derivation),
    a row-block step's split ones (on its `RowBlockSteps`), every parameter an eps reading sizes (`eps_readings`, on
    the derivation). Exempt: `_sampled_readers`' evaluations (and its eps readings) decide rule ownership only."""
    build, optimizer = INIT_READERS[case]
    evaluations, readers = [], {"row_block_steps": [], "eps_readings": [], "_sampled_readers": []}

    def recording(evaluate):
        def recorded(*args, **kwargs):
            evaluated = evaluate(*args, **kwargs)
            if evaluated.assumptions.gradient_scale is GradientScale.INIT:
                evaluations.append(evaluated)
            return evaluated
        return recorded

    def reading(module, name):      # the evaluations made inside ``name``, with its arguments and result
        real = getattr(module, name)

        def read(*args, **kwargs):
            start = len(evaluations)
            result = real(*args, **kwargs)
            readers[name].append((evaluations[start:], args, result))
            del evaluations[start:]
            return result
        monkeypatch.setattr(module, name, read)

    for name in ("evaluate_resolved", "evaluated_copy"):
        monkeypatch.setattr(solve, name, recording(getattr(solve, name)))
    reading(parts, "row_block_steps")
    reading(solve, "eps_readings")
    reading(solve, "_sampled_readers")
    d = derived(build, optimizer)[1]
    assert d.assumptions.gradient_scale is GradientScale.TRAINING
    slices = parts.slices_of(d.graph)
    owner = {name: part.param for name, part in slices.parts.items()}
    peaked = {name for name, r in d.params.items() if r.mu is not None and optimizer.sized_by_peak(r.param, r.geometry)}
    stepped = {s.param for s in slices.found}       # a row-block step reads its split parameters, not a bias
    # (evaluations, where their regimes are stated, the parameters read)
    checks = [(e, d.param_stated, peaked) for e in evaluations]
    # the peak's init-scale readings are the onset recurrence's (`solve._peak_sized_steps`), at the derivation's scales
    recurrence = SimpleNamespace(graph=d.graph, assumptions=replace(d.assumptions, gradient_scale=GradientScale.INIT),
                                 scales=d.scales)
    checks += [(recurrence, d.param_stated, peaked)]
    checks += [(e, steps.param_stated, stepped & peaked)
               for found, _, steps in readers["row_block_steps"] for e in found]
    for found, (at, _, sized, other, _), _ in readers["eps_readings"]:    # read only where its slices' reading was
        if at is d:         # not a `_sampled_readers` point's
            checks += [(e, d.param_stated, set(sized)) for e in (*found, *([other] if found else []))]
    assert {e.graph is d.graph for e, _, read in checks if read} == {True, False}     # whole and split readings checked
    for e, stated, read in checks:
        for name, regimes in backward_regimes(e.graph, e.assumptions, e.scales).items():
            if owner.get(name, name) in read and (e.graph is d.graph or name in owner):
                assert set(regimes) <= set(stated.get(owner.get(name, name), ())), name


COLUMNS = Chain(Elementwise(moment="columns"), "adam_mini_columns")
DAMPED_OWN_ROWS = [ADAM, Chain(Elementwise(power=2, moment="factored"), "factored_adam"),
                   Assignment([(is_vector, ADAM, None), (is_matrix, ADAM, ROW_SPHERE_RAW)], "row_sphere")]


@pytest.mark.parametrize("optimizer", [SGD, COLUMNS], ids=lambda o: o.name)
def test_a_step_no_eps_can_hold_moves_each_slice_by_its_gradient(optimizer):
    """SGD's step is the gradient; a column estimator pools every row's square, so the one eps (at the largest slice,
    above the pool) sizes every slice's step alike: the hidden slice moves below the rule by its gradient ratio, and
    the slice maximality check reads that realised step."""
    _, d, (a, z) = pooled(optimizer)
    assert d.grad[a] != d.grad[z]
    steps = parts.row_block_steps(d, optimizer)
    assert steps.issues == [] and steps.eps_gradients == {}
    assert steps.shifts == {"fused.weight": {a: d.grad[a] - d.grad[z], z: ONE}}
    (issue,) = [i for i in d.issues if isinstance(i, NotMaximal) and "row slices" in i]
    mu = d.params["fused.weight"].mu + steps.shifts["fused.weight"][a]
    assert f"update scale from width^{mu.get('width')}" in issue and f"{a} by its rule times" in issue


@pytest.mark.parametrize("optimizer", DAMPED_OWN_ROWS, ids=lambda o: o.name)
def test_a_damped_own_row_steps_eps_tracks_the_smallest_slice(optimizer):
    """Adam, factored Adam, a per-row sphere's Adam: each slice's step reads its own statistic, so an eps sized at the
    smallest slice's gradient (the quantity it is added to, entry by entry) damps none and every slice moves at the
    rule; the rule's eps is that slice's."""
    _, d, (a, z) = pooled(optimizer)
    steps = parts.row_block_steps(d, optimizer)
    assert steps.shifts == {} and steps.issues == []
    assert steps.eps_gradients == {"fused.weight": d.grad[a]} and d.grad[a].strictly_below(d.grad[z])
    r = d.params["fused.weight"]
    assert r.eps_gradient == d.grad[a]
    rule = parameterize(d, optimizer)["fused.weight"]
    transform = optimizer.transform_for(r.param, r.geometry)
    assert rule.eps == transform.eps(rule.multiplier + d.grad[a], r.geometry.read_fan_in, r.param.fan_out)
    assert not [i for i in d.issues if "by its rule times" in i]


def test_sign_descent_moves_every_slice_at_the_rule():
    _, d, _ = pooled(LION)
    assert parts.row_block_steps(d, LION) == parts.RowBlockSteps()


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=lambda o: o.name)
@pytest.mark.parametrize("build, inputs, dims", [(Pooled, features(), {"x": "BTF"}),
                                                 (lambda w: Attention(w), example, {"tokens": "BT"})],
                         ids=["unequal", "balanced"])
def test_parameterize_refuses_a_derivation_lacking_its_row_block_steps(build, inputs, dims, optimizer):
    """A derivation made without the optimizer (or for another) renders only where the optimizer's step over its row
    slices adds nothing to it (then as the one made with it); otherwise it is refused, naming what the step adds."""
    graph = trace(build, inputs, (8, 16), dims).graph
    plain, stepped = solve.derive(graph), solve.derive(graph, optimizer=optimizer)
    if build is Pooled:
        hidden, summed = slices(stepped, "fused.weight")
        assert stepped.grad[hidden] != stepped.grad[summed]
    if _adds_nothing(stepped.row_steps[1], parts.RowBlockSteps(), plain):
        assert parameterize(plain, optimizer) == parameterize(stepped, optimizer)
    else:
        with pytest.raises(ValueError, match=f"derived with no optimizer, .* not {optimizer.name}'s: .*derive_for"):
            parameterize(plain, optimizer)
    other = ADAM if optimizer is MUON else MUON
    if _adds_nothing(parts.row_block_steps(stepped, other), stepped.row_steps[1], stepped):
        assert parameterize(stepped, other) == parameterize(solve.derive(graph, optimizer=other), other)
    else:
        with pytest.raises(ValueError, match=f"derived with {optimizer.name}, .* not {other.name}'s"):
            parameterize(stepped, other)


def _adds_nothing(step, held, d) -> bool:
    """``step`` moves, damps and refuses as ``held``, and states per parameter what ``d`` does, none of ``held``'s
    premises dropped."""
    if (step.shifts, step.eps_gradients, step.issues) != (held.shifts, held.eps_gradients, held.issues):
        return False
    return all(set(held.param_stated.get(n, ())) <= set(step.param_stated.get(n, ())) <= set(d.param_stated.get(n, ()))
               for n in {*step.param_stated, *held.param_stated})


MHC_FUSED = "h.0.hc_attn.fn.weight"


@pytest.fixture(scope="module")
def mhc_muon():
    from tests.test_streammix import mhc_derivation
    d = mhc_derivation(MUON)
    return d, parts.slices_of(d.graph)


def _slice_ratios(d, optimizer, split, name):
    readings = parts.RowBlockSteps()
    blocks = dict(parts._slice_gradients(d, optimizer, split, {name}, readings))[name]
    assert all(rows == d.params[name].param.fan_out for _, rows in blocks.values())
    largest = mono_max(g for g, _ in blocks.values())
    ratios = {reader: g - largest for reader, (g, _) in blocks.items()}
    assert 0 < list(ratios.values()).count(ONE) < len(ratios)      # a largest and a smaller slice
    return ratios, readings.param_stated.get(name, ())


MHC_ONE_SIDED = [MUON, Chain(Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR)), Chain(Balanced()),
                 Assignment([(is_vector, MUON, None), (is_matrix, MUON, Manifold(per="row"))], "row_sphere")]


@pytest.mark.parametrize("optimizer", MHC_ONE_SIDED, ids=["polar", "exact-polar", "balanced", "row-sphere"])
def test_a_one_sided_slice_gradient_refuses_the_coupled_row_block_step(mhc_muon, optimizer):
    """The coefficient projection's split evaluation bounds a slice's gradient above only, so no share that reads the
    slices' gradient ratios is derived: refused, no slice moved, no band premise stated."""
    d, split = mhc_muon
    evaluated = parts._split_evaluation(d, split, None)
    one_sided = [name for name, part in split.parts.items() if part.param == MHC_FUSED and name in evaluated.params
                 and evaluated.gradient_read(name).status != "exact"]
    # the read's and the mixing's slices (the stream's transport and Sinkhorn are upper-only); the write's is exact
    assert one_sided == [f"{MHC_FUSED}@getitem_2", f"{MHC_FUSED}@getitem_4"]
    readings = parts.RowBlockSteps()
    assert MHC_FUSED not in dict(parts._slice_gradients(d, optimizer, split, {MHC_FUSED}, readings))
    steps = parts.row_block_steps(d, optimizer, split)
    (issue,) = [i for i in steps.issues if i.params == (MHC_FUSED,)]
    assert isinstance(issue, NotDerived) and issue == (f"coefficients not derived: {MHC_FUSED}'s row blocks: its "
                                                       "row-block gradient is one-sided")
    assert MHC_FUSED not in steps.shifts and ROW_BLOCK_SATURATION not in steps.param_stated.get(MHC_FUSED, ())
    if optimizer is MUON:
        assert issue in d.unresolved


@pytest.mark.parametrize("manifold", [None, Manifold(per="row"), Manifold()], ids=["adam", "adam-row-sphere",
                                                                               "adam-sphere"])
def test_a_one_sided_slice_gradient_leaves_an_own_row_eps_unsized_unless_a_manifold_couples_the_rows(mhc_muon,
                                                                                                     manifold):
    """Adam's own-row step reads the one-sided slices only through its eps: unsized, `EPS_DAMPED_ONSET` stated, no
    issue, also on a per-row sphere. A whole-matrix manifold's retraction couples the rows: refused."""
    d, split = mhc_muon
    optimizer = Assignment([(is_vector, ADAM, None), (is_matrix, ADAM, manifold)], "adam_manifold")
    steps = parts.row_block_steps(d, optimizer, split)
    issues = [i for i in steps.issues if i.params == (MHC_FUSED,)]
    if manifold is None or manifold.per == "row":
        assert issues == [] and steps.eps_gradients[MHC_FUSED] is None
        assert EPS_DAMPED_ONSET in steps.param_stated[MHC_FUSED]
    else:
        assert [str(i) for i in issues] == [f"coefficients not derived: {MHC_FUSED}'s row blocks: its manifold's "
                                            "retraction couples them (not declared)"]
        assert MHC_FUSED not in steps.eps_gradients


def _planted(monkeypatch, d, split):
    """Plants exact readings of the coefficient projection's slices (the first L^-2, the rest L^-1: the orders its
    split evaluation gave before sidedness was carried), so each share is read at its geometry (fixed rows, growing
    fan-in: Newton-Schulz's unit rows)."""
    readers = [part.reader for part in split.parts.values() if part.param == MHC_FUSED]
    rows = d.params[MHC_FUSED].param.fan_out
    blocks = {reader: (Mono.of(depth=-2 if i == 0 else -1), rows) for i, reader in enumerate(readers)}
    monkeypatch.setattr(parts, "_slice_gradients", lambda *args: [(MHC_FUSED, blocks)])


def test_polar_branch_moves_planted_exact_slices_at_the_rule_under_its_band_premise(monkeypatch, mhc_muon):
    """Under the planted exact readings (the real ones are one-sided: refused above) Newton-Schulz's band moves every
    slice at the rule, stated as `ROW_BLOCK_SATURATION`."""
    d, split = mhc_muon
    _planted(monkeypatch, d, split)
    _slice_ratios(d, MUON, split, MHC_FUSED)
    r = d.params[MHC_FUSED]
    assert MUON.transform_for(r.param, r.geometry).unit_rows(r.geometry)
    steps = parts.row_block_steps(d, MUON, split)
    assert not [issue for issue in steps.issues if MHC_FUSED in issue.params]
    assert MHC_FUSED not in steps.shifts
    assert ROW_BLOCK_SATURATION in steps.param_stated[MHC_FUSED]


def test_linear_branch_moves_each_slice_by_its_gradient_ratio(tied_muon):
    """Read the linear share at Muon's point with growing fans. A fixed counted rank resolves to polar."""
    d, split = tied_muon
    name = "W_p"
    linear = Chain(Orthogonal(branch="linear"))
    p = d.params[name]
    assert linear.transform_for(p.param, p.geometry).row_blocks is RowBlocks.RATIO
    ratios, premises = _slice_ratios(d, linear, split, name)
    steps = parts.row_block_steps(d, linear, split)
    assert steps.issues == [] and steps.shifts == {name: ratios}
    assert steps.param_stated.get(name, ()) == premises


def test_exact_polar_brackets_unequal_slices(monkeypatch, mhc_muon):
    """On the planted exact readings (`_planted`)."""
    d, split = mhc_muon
    _planted(monkeypatch, d, split)
    optimizer = Chain(Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR))
    ratios, _ = _slice_ratios(d, optimizer, split, MHC_FUSED)
    steps = parts.row_block_steps(d, optimizer, split)
    (issue,) = [i for i in steps.issues if i.params == (MHC_FUSED,)]
    assert isinstance(issue, NotDerived) and MHC_FUSED not in steps.shifts
    assert all(f"{reader} moves by its rule times {ratio} to 1" in issue
               for reader, ratio in ratios.items() if ratio != ONE)
    assert "gradient spectrum covers the step's (not derived)" in issue
    assert ROW_BLOCK_SATURATION not in steps.param_stated.get(MHC_FUSED, ())


def test_balanced_reports_the_slices_zeroed_in_the_limit(monkeypatch, mhc_muon):
    """On the planted exact readings (`_planted`)."""
    d, split = mhc_muon
    _planted(monkeypatch, d, split)
    optimizer = Chain(Balanced())
    ratios, _ = _slice_ratios(d, optimizer, split, MHC_FUSED)
    steps = parts.row_block_steps(d, optimizer, split)
    (issue,) = [i for i in steps.issues if i.params == (MHC_FUSED,)]
    assert isinstance(issue, NotDerived) and MHC_FUSED not in steps.shifts
    dropped = [reader for reader, ratio in ratios.items() if ratio != ONE]
    assert issue.endswith(f"{', '.join(dropped)} {'takes' if len(dropped) == 1 else 'take'} no step in the limit "
                          "where the gradient is below the mean row RMS (zeroed by the relative row threshold tau)")


def tied_halves():
    """q and k: disjoint row halves of a depth-tied projection of the normalised stream (`test_lineage`'s CLT case):
    the slices' gradients are max(1, L n^-1) and L, an envelope below a monomial on every ray."""
    g = Graph()
    vocab, d, d2 = g.dim("vocab"), g.dim("d", width=1), g.dim("d2", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "W_e"), "stream", depth=Mono.of(depth=1))
    hn = g.norm(h, "ln", gain=False)
    p = g.linear(hn, d2, "W_p")
    q = g.slice(p, (d,), "q", select={0: (Fraction(0), Fraction(1, 2))})
    k = g.slice(p, (d,), "k", select={0: (Fraction(1, 2), Fraction(1))})
    g.contract(g.add(q, hn, "qq"), k, (d,), "scores")
    g.loss(g.linear(g.norm(g.residual(h, g.act(q, "tanh", name="w"), "res"), "ln_f"), vocab, "head"))
    g.loss(g.softmax(g.tensors["scores"], "probs"))
    g.tie_depth("W_p")
    return g


ENVELOPE, DEPTH = Mono().max(Mono.of(depth=1, width=-1)), Mono.of(depth=1)


@pytest.fixture(scope="module")
def tied_muon():
    d = derive_for(tied_halves(), MUON)
    return d, parts.slices_of(d.graph)


def tied_gradients(d, optimizer):
    (blocks,) = [b for p, b in parts._slice_gradients(d, optimizer, parts.slices_of(d.graph), {"W_p"}, parts.RowBlockSteps())
                if p == "W_p"]
    return {reader: g for reader, (g, _) in blocks.items()}


@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_peak_slice_gradients_report_the_init_backward_reading(gradient_scale):
    from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE

    d = derive_for(tied_halves(), SGD, Assumptions(gradient_scale=gradient_scale))
    steps = parts.RowBlockSteps()
    assert parts._slice_gradients(d, SGD, parts.slices_of(d.graph), {"W_p"}, steps)
    assert RANDOM_BACKWARD_INDEPENDENCE in d.stated + steps.stated
    if gradient_scale == "training":
        assert RANDOM_BACKWARD_INDEPENDENCE in steps.stated
        assert {name for name, stated in steps.param_stated.items() if RANDOM_BACKWARD_INDEPENDENCE in stated} == {"W_p"}


@pytest.mark.parametrize("optimizer", [ADAM, SGD, Chain(Orthogonal(branch="linear")),
                                       Chain(Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR))],
                         ids=["adam", "sgd", "linear", "exact-polar"])
def test_envelope_slice_gradients_ordered_on_every_ray_are_read_exactly(optimizer, request):
    """An envelope's order on every ray is exact: Adam's eps sits at the smaller (an envelope) and both slices move
    at the rule. A gradient-linear or ratio step moves q by its gradient ratio. Exact polar reports its bracket."""
    if optimizer.transform.row_blocks is RowBlocks.RATIO:
        # This graph gives a frame. Read the linear share at Muon's point without deriving the full linear rule.
        d, split = request.getfixturevalue("tied_muon")
    else:
        d = derive_for(tied_halves(), optimizer)
        split = parts.slices_of(d.graph)
    assert tied_gradients(d, optimizer) == {"q": ENVELOPE, "k": DEPTH}
    steps = parts.row_block_steps(d, optimizer, split)
    p = d.params["W_p"]
    transform = optimizer.transform_for(p.param, p.geometry)
    assert transform.row_blocks is optimizer.transform.row_blocks
    if transform.row_blocks is RowBlocks.OWN and transform.eps(ONE, ONE, ONE) is not None:
        assert (steps.shifts, steps.eps_gradients, steps.issues) == ({}, {"W_p": ENVELOPE}, [])
        rule = parameterize(d, optimizer)["W_p"]
        assert rule.eps == transform.eps(rule.multiplier + ENVELOPE, ONE, ONE)
    elif transform.row_blocks in (RowBlocks.OWN, RowBlocks.RATIO):
        assert steps.issues == [] and steps.shifts == {"W_p": {"q": ENVELOPE - DEPTH, "k": ONE}}
    else:
        (issue,) = steps.issues
        assert f"q moves by its rule times {ENVELOPE - DEPTH} to 1" in issue


@pytest.mark.parametrize("optimizer", [SGD, MUON, Chain(Orthogonal(branch="linear")), Chain(Balanced())],
                         ids=["sgd", "muon", "linear", "balanced"])
def test_crossed_slice_envelopes_report_why_the_share_is_refused(monkeypatch, optimizer):
    """Each slice falls below the threshold on some ray. The other shares need a common gradient order."""
    d = derive_for(tied_halves(), SGD)
    crossed = {"q": (Mono.of(width=2).max(Mono.of(depth=1)), Mono.of(width=1)),
               "k": (Mono.of(width=1).max(Mono.of(depth=2)), Mono.of(width=1))}
    monkeypatch.setattr(parts, "_slice_gradients", lambda *args: [("W_p", crossed)])
    steps = parts.row_block_steps(d, optimizer)
    (issue,) = steps.issues
    assert isinstance(issue, NotDerived) and issue.params == ("W_p",) and "W_p" not in steps.shifts
    r = d.params["W_p"]
    if optimizer.transform_for(r.param, r.geometry).row_blocks is RowBlocks.THRESHOLD:
        assert all(rows == r.param.fan_out for _, rows in crossed.values())
        assert "q, k take no step in the limit" in issue and "zeroed by the relative row threshold tau" in issue
    else:
        assert "not ordered on every ray" in issue


def test_axiswise_reads_plain_exponents_only():
    with pytest.raises(TypeError, match="envelopes"):
        parts._axiswise(max, ONE, ENVELOPE)


def test_an_unsplit_slices_unchecked_step_is_in_its_rule():
    _, d = derived(lambda w: Packed(w, "normed"), MUON)
    (statement,) = [s for s in d.stated if s.name == "row-block step unchecked"]
    assert statement in parameterize(d, MUON)["qkv.weight"].assumes


@pytest.mark.parametrize("optimizer, why", [
    (Chain(Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR)), "moves by its rule times n^-1 to 1, as far as"),
    (SHAMPOO, "moves by its rule times n^-1 to 1, as far as"), (SOAP, "moves by its rule times n^-1 to 1, as far as"),
    (Chain(Balanced(side="out")), "declares no share"),
    (Assignment([(is_vector, ADAM, None), (is_matrix, ADAM, SPHERE)], "sphere"), "manifold's retraction")],
    ids=["exact-polar", "shampoo", "soap", "balanced-out", "sphere"])
def test_unbalanced_slices_under_a_coupled_step_are_reported(optimizer, why):
    """Exact polar / Shampoo / SOAP: the hidden slice moves between its gradient ratio and its own step, set by the
    pooled slice's gradient spectrum: reported with the bracket. Column balancing reports an undeclared share, and the
    whole-matrix sphere its coupled retraction."""
    _, d, (a, _) = pooled(optimizer)
    (issue,) = row_issues(d)
    assert why in issue and a in issue


@pytest.mark.parametrize("step", [MUON, Chain(Orthogonal(branch="linear"))], ids=["polar", "linear"])
def test_a_per_row_sphere_keeps_the_newton_schulz_bracket(request, monkeypatch, step):
    """Polar on the planted exact readings (`_planted`), linear on the tied halves' own."""
    d, split = request.getfixturevalue("mhc_muon" if step is MUON else "tied_muon")
    name = MHC_FUSED if step is MUON else "W_p"
    if step is MUON:
        _planted(monkeypatch, d, split)
    optimizer = Assignment([(is_vector, step, None), (is_matrix, step, Manifold(per="row"))], "row_sphere")
    ratios, _ = _slice_ratios(d, optimizer, split, name)
    steps = parts.row_block_steps(d, optimizer, split)
    (issue,) = [i for i in steps.issues if i.params == (name,)]
    assert name not in steps.shifts and ROW_BLOCK_SATURATION not in steps.param_stated[name]
    assert all(f"{reader} moves by its rule times {ratio} to 1" in issue
               for reader, ratio in ratios.items() if ratio != ONE)
    assert "gradient spectrum covers the step's (not derived)" in issue


def test_balanced_moves_equal_slices_of_unequal_row_counts_at_the_rule(monkeypatch):
    """Equal gradients put no slice below the mean row RMS, whatever the slices' row counts (GQA's q / k / v): no issue,
    the comparable-spectra premise stated."""
    d = derive_for(tied_halves(), SGD)
    name = "W_p"
    rows = d.params[name].param.fan_out
    g = tied_gradients(d, SGD)["k"]
    assert ONE.strictly_below(rows)
    monkeypatch.setattr(parts, "_slice_gradients", lambda *args: [(name, {"q": (g, ONE), "k": (g, rows)})])
    steps = parts.row_block_steps(d, Chain(Balanced()))
    assert steps.issues == [] and name not in steps.shifts
    assert parts.ROW_BLOCK_SPECTRA in steps.param_stated[name]


@pytest.mark.parametrize("optimizer", [Chain(Orthogonal(branch="linear")), Chain(Balanced())],
                         ids=["linear", "threshold"])
def test_slices_with_different_row_growth_are_reported(monkeypatch, optimizer):
    """Non-proportional rows leave the linear step bracketed and the threshold share undetermined."""
    d = derive_for(tied_halves(), SGD)
    name = "W_p"
    r = d.params[name]
    rows = r.param.fan_out
    gradients = tied_gradients(d, SGD)
    g_q, g_k = gradients["q"], gradients["k"]
    assert ONE.strictly_below(rows) and g_q.le(g_k) and g_q != g_k
    blocks = {"q": (g_q, ONE), "k": (g_k, rows)}
    monkeypatch.setattr(parts, "_slice_gradients", lambda *args: [(name, blocks)])
    steps = parts.row_block_steps(d, optimizer)
    (issue,) = steps.issues
    assert issue.params == (name,) and name not in steps.shifts
    transform = optimizer.transform_for(r.param, r.geometry)
    assert transform.row_blocks is optimizer.transform.row_blocks
    assert ROW_BLOCK_SATURATION not in steps.param_stated[name]
    if transform.row_blocks is RowBlocks.RATIO:
        fan_in = r.geometry.read_fan_in
        upper = transform.entry(g_q, fan_in, ONE) - transform.entry(g_k, fan_in, rows)
        assert f"q moves by its rule times {g_q - g_k} to {upper}, as far as k's gradient spectrum" in issue
    else:
        assert "slices' row counts scale unlike the fused rows (not derived)" in issue
        assert parts.ROW_BLOCK_SPECTRA in steps.param_stated[name]


def test_an_unsplit_slice_states_its_step_unchecked():
    """A fused projection under a LayerNorm over its rows is not split, so its slices' gradients are unknown: stated
    for every step whose share reads them, not for sign descent."""
    for optimizer, stated in ((MUON, True), (SGD, True), (ADAM, True), (LION, False)):
        _, d = derived(lambda w: Packed(w, "normed"), optimizer)
        assert any(s.name == "row-block step unchecked" and "qkv.weight" in s.statement
                   for s in d.stated) == stated, optimizer.name


def test_row_block_declarations():
    """Sign inputs are balanced whatever the gradient; a per-entry, per-row or factored estimator reads its own rows, a
    column one pools them; Shampoo's roots are bracketed only up to e_left + e_right = 1/2, blocked Shampoo is not
    declared; MARS's corrected gradient and AdEMAMix's numerator keep the inner's."""
    assert SignOrthogonal().row_blocks is RowBlocks.EQUAL
    assert Orthogonal().row_blocks is RowBlocks.SPANNED_BAND
    assert Orthogonal(branch="linear").row_blocks is RowBlocks.RATIO
    exact = Orthogonal(orthogonaliser=Orthogonaliser.EXACT_POLAR)
    assert exact.row_blocks is Kronecker().row_blocks is RowBlocks.SPANNED
    assert Balanced().row_blocks is RowBlocks.THRESHOLD
    assert Balanced(tau=0).row_blocks is RowBlocks.EQUAL
    assert Balanced(side="out").row_blocks is None
    assert Kronecker("1/2", "1/2").row_blocks is Kronecker(block=(ONE, ONE)).row_blocks is None
    assert {m: Elementwise(moment=m).row_blocks for m in ("entry", "rows", "factored", "columns")} == {
        "entry": RowBlocks.OWN, "rows": RowBlocks.OWN, "factored": RowBlocks.OWN, "columns": RowBlocks.POOLED}
    assert Corrected(Orthogonal()).row_blocks is RowBlocks.SPANNED_BAND
    assert Corrected(Orthogonal(branch="linear")).row_blocks is RowBlocks.RATIO
    assert AdEMAMix().row_blocks is RowBlocks.OWN


EXECUTED = {"muon": lambda g: Orthogonal(momentum=0.0).execute(g, {}, 1, (0.0, 0.0), 0.0),
            # damping far below the gradient's eigenvalues, above the null space's rounding
            "shampoo": lambda g: Kronecker().execute(g, {}, 1, (0.0, 0.0), 1e-10 * g.pow(2).sum().item())}
GAP, RANK, WIDTHS = 0.5, 4, (32, 64, 128, 256)


def block_gap(step, ranks, seed):
    """The slope of block 2's RMS over block 1's under ``step`` on G = [G_1; G_2]: n x n blocks reading the same rank-4
    inputs (as a fused projection's rows do), G_2 n^-GAP below G_1, G_i of rank ``ranks[i]``."""
    logs = []
    for n in WIDTHS:
        gen = torch.Generator().manual_seed(1000 * seed + n)
        x = torch.randn(RANK, n, generator=gen, dtype=torch.float64)
        g = torch.cat([torch.randn(n, r, generator=gen, dtype=torch.float64) @ x[:r] * n ** -a
                       for r, a in zip(ranks, (0, GAP))])
        first, second = step(g).split(n)
        logs.append(math.log(second.pow(2).mean().sqrt() / first.pow(2).mean().sqrt()))
    return float(np.polyfit(np.log(WIDTHS), logs, 1)[0])


@pytest.mark.parametrize("step", ["muon", "shampoo"])
@pytest.mark.parametrize("ranks, end", [((RANK, RANK), "ratio"), ((1, RANK), "fill")])
def test_a_spanned_steps_shares_follow_the_largest_blocks_spectrum(step, ranks, end):
    """The bracket's ends on the executed steps, over seeds: below a block covering the step's rank the smaller one
    moves by its gradient ratio (n^-GAP); against one of rank 1 it fills the rest at the larger's scale. Each lands
    nearer its end than the other by more than the seed band: the ends are asymptotic, and at these widths the fill
    end carries a finite-width bias above the seed noise (Newton-Schulz ~0.1, shrinking with width; Shampoo ~0.007)."""
    gaps = np.array([block_gap(EXECUTED[step], ranks, seed) for seed in range(6)])
    expected, other = {"ratio": (-GAP, 0.0), "fill": (0.0, -GAP)}[end]
    gap = Mean.of(gaps)
    assert abs(gap.value - expected) + gap.band < abs(gap.value - other), gap


# Adam at a base eps far above the gradients': its eps, sized at the hidden slice, still damps none (the rule end)
@pytest.mark.parametrize("optimizer, tokens, seeds, base_eps, end, ratios", [
    (SGD, (2, T), 2, BASE_EPS, "ratio", RATIOS), (ADAM, (2, T), 2, 10.0, "fill", RATIOS),
    # one token: a rank-one step with no unit rows; at widths 16 .. 128 its hidden gradient and pooled step sit +0.07
    # and +0.08 above their exponents (-1.85 against -2 at 32 seeds), at 64 .. 512 within 0.02
    (MUON, (1, 1), 8, BASE_EPS, "ratio", (8, 16, 32, 64)),
    (MUON, (2, T), 2, BASE_EPS, "fill", RATIOS)],   # the hidden slice fills singular directions in the polar band
    ids=["sgd", "adam", "muon-one-token", "muon-tokens"])
def test_slices_move_at_their_realised_steps(float64, optimizer, tokens, seeds, base_eps, end, ratios):
    """Measured on the module: the hidden slice's delta moves by the rule times its gradient ratio (SGD: derived; Muon
    with one token: the bracket's ratio end) or at the rule (Adam with its eps at the hidden slice; Muon over several
    tokens: the bracket's fill end); the other end lies outside the band."""
    traced, d, (a, z) = pooled(optimizer, tokens)
    rendered = parameterize(d, optimizer)
    assert any(rule.refused for rule in rendered.values()) == (optimizer is MUON)      # Muon's: measured though refused
    found = slopes(Pooled, features(tokens), traced, d, _unrefused(rendered), optimizer, ratios=ratios,
                   seeds=seeds, base_eps=base_eps)
    engine, slope = found["delta", a]
    ends = {"ratio": engine + (d.grad[a] - d.grad[z]).get("width"), "fill": engine}
    expected, other = ends[end], ends["fill" if end == "ratio" else "ratio"]
    mean = Mean.of(slope)
    assert mean.within(expected), (mean, expected)
    assert mean.rejects(other, at=expected), (mean, other)


def stated_sets(d) -> dict[str, bool]:
    """Whether each parameter states `EPS_DAMPED_ONSET`; the separate q / k / v projections read as the fused one."""
    fused = {f"{p}.{kind}": f"qkv.{kind}" for p in "qkv" for kind in ("weight", "bias")}
    found: dict[str, bool] = {}
    for name in d.params:
        key = fused.get(name, name)
        found[key] = found.get(key, False) or EPS_DAMPED_ONSET in d.param_stated.get(name, ())
    return found


@pytest.mark.parametrize("slicing", ["chunk", "unbind"])
def test_a_fused_projection_sizes_its_eps_at_its_smallest_slice(slicing):
    """Adam's eps is per entry: a fused q / k / v step's eps sits at its smallest slice reading at either gradient scale
    (`solve.size_eps`), as each separate projection's sits at its own smallest reading: neither model states an
    eps-damped onset (the stated sets agree, embedding, head and norms included)."""
    separate = derived(lambda w: Attention(w, "separate", separate_bias=slicing == "unbind"))[1]
    fused = _attention_with_output(slicing, ADAM)
    assert not any(stated_sets(separate).values()) and not any(stated_sets(fused).values())
    read = [g.value for scale in GradientScale for layers in parts.slice_gradients(fused, scale)[0]["qkv.weight"]
            for g in layers]
    assert fused.params["qkv.weight"].eps_gradient == mono_min(read)


def test_a_refused_slice_reading_breaks_the_fused_and_separate_agreement(monkeypatch):
    """Negative control: with the slices' gradients never read, every damped fused step is stated, so the stated sets
    no longer agree (neither states anything when they are read: the test above)."""
    separate = derived(lambda w: Attention(w, "separate"))[1]

    def refused(*args, **kwargs):
        raise DerivationError("planted refusal")

    monkeypatch.setattr(parts, "slice_gradients", refused)
    fused = derived(lambda w: Attention(w, "chunk"))[1]
    assert {n for n, on in stated_sets(fused).items() if on} != {n for n, on in stated_sets(separate).items() if on}


def bottlenecked_halves():
    """A fused [W_a; W_b] over a fixed-rank code c = f_down h, whose gradient at init is n^-1/2 below its trained
    Theta(1): a's rows reach the loss through a normaliser, b's through a growing layer. b's init-scale gradient is
    n^-1/2 below a's and below the whole matrix's, b's trained one is a's."""
    g = Graph()
    vocab, d, rank, half, out = g.dim("vocab"), g.dim("d", width=1), g.dim("rank"), g.dim("half"), g.dim("out")
    h = g.norm(g.linear(g.input("tokens", vocab), d, "W_in"), "h")
    fused = g.linear(g.linear(h, rank, "f_down"), g.dim("rows"), "W_ab")
    a = g.slice(fused, (half,), "a", select={0: (Fraction(0), Fraction(1, 2))})
    b = g.slice(fused, (half,), "b", select={0: (Fraction(1, 2), Fraction(1))})
    g.loss(g.linear(g.norm(a, "ln_a"), out, "R_a"))
    g.loss(g.linear(g.norm(g.linear(b, d, "F_up"), "ln_b"), out, "R_b"))
    return g


@cache
def _bottlenecked_derivation(optimizer):
    return derive_for(bottlenecked_halves(), optimizer)


# Clipped declares no row-block share (None): its per-entry eps is read per slice
@pytest.mark.parametrize("optimizer, per_slice", [(ADAM, True), (Chain(Clipped(ADAM.transform)), True), (MUON, False)],
                         ids=["adam", "clipped-adam", "muon"])
def test_a_whole_matrix_eps_reads_the_whole_gradient_not_its_slices(optimizer, per_slice):
    """A slice's init-scale gradient below the matrix's sizes eps where it is per row block (Adam's): eps sits at or
    below it. Where eps reads the whole matrix (Muon's Frobenius damping) it is sized at the whole gradient's readings,
    which do not fall that far. Neither is stated."""
    d = _bottlenecked_derivation(optimizer)
    low, high = sorted((g.value for (g,) in parts.slice_gradients(d, GradientScale.INIT)[0]["W_ab"]),
                       key=lambda g: g.get("width"))
    assert low.strictly_below(high) and low.strictly_below(d.params["W_ab"].grad)
    assert d.params["W_ab"].eps_gradient.le(low) is per_slice
    assert EPS_DAMPED_ONSET not in d.param_stated.get("W_ab", ())


def test_a_per_entry_eps_reads_each_slices_steps(monkeypatch):
    """The whole parameter's recurrence reads the max over its slices: a per-entry eps also reads each slice's
    gradient at every step of the split graph's recurrence (`parts.slice_steps`). It sits at or below each, and a slice
    step planted below every other reading lowers it there (read, not merely bounded)."""
    d = _bottlenecked_derivation(ADAM)
    steps = [reading.gradient for reading in parts.slice_steps(d, ADAM)["W_ab"]]
    assert steps and all(d.params["W_ab"].eps_gradient.le(g) for g in steps)
    low = d.params["W_ab"].eps_gradient - Mono.of(width=1)
    real = parts.slice_steps
    monkeypatch.setattr(parts, "slice_steps",
                        lambda *args: {n: [*g, solve.EpsReading(solve.Estimate(low))] for n, g in real(*args).items()})
    planted = derive_for(bottlenecked_halves(), ADAM)
    assert planted.params["W_ab"].eps_gradient == low and EPS_DAMPED_ONSET not in planted.param_stated["W_ab"]


def test_a_refused_slice_steps_reading_states_the_fused_step(monkeypatch):
    def refused(*args):
        raise DerivationError("planted refusal")

    monkeypatch.setattr(parts, "slice_steps", refused)
    d = derive_for(bottlenecked_halves(), ADAM)
    assert EPS_DAMPED_ONSET in d.param_stated["W_ab"]


class DetachedValue(Attention):
    """`Attention` whose value slice of the fused projection is detached: its gradient is identically zero."""

    def forward(self, tokens):
        b = tokens.shape[0]
        q, k, v = self.qkv(self.norm1(self.emb(tokens))).chunk(3, -1)
        q, k, v = (t.view(b, T, HEADS, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v.detach()).transpose(1, 2).reshape(b, T, -1)
        return self.head(self.norm2(self.emb(tokens) + self.o(a)))


@pytest.mark.parametrize("optimizer", [ADAM, MUON, SGD], ids=lambda o: o.name)
def test_a_detached_slice_has_no_step_and_is_stated(optimizer):
    """A slice no gradient reaches takes no step: it is left out of the row-block comparison (`GRADIENT_FREE_SLICE`)
    rather than read as a gradient (it crashed `row_block_steps`); Adam's eps per row block, which that slice never
    reads, sits at or below the other slices' readings: no onset is stated (`solve.eps_readings`)."""
    d = derived(lambda w: DetachedValue(w, "chunk"), optimizer)[1]
    assert parts.GRADIENT_FREE_SLICE in d.row_steps[1].param_stated["qkv.weight"]
    assert () in parts.slice_gradients(d)[0]["qkv.weight"]
    if optimizer is ADAM:
        read = [g.value for scale in GradientScale for layers in parts.slice_gradients(d, scale)[0]["qkv.weight"]
                for g in layers]
        assert read and all(d.params["qkv.weight"].eps_gradient.le(g) for g in read)
        assert EPS_DAMPED_ONSET not in d.param_stated["qkv.weight"]


class FusedBlock(nn.Module):
    """One pre-norm attention block with a fused qkv (rows q, k, v) and a head on token 0."""

    def __init__(self, width=32):
        super().__init__()
        self.inp = nn.Linear(8, width)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.head = nn.Linear(width, 10)
        for linear in (self.inp, self.qkv, self.proj, self.head):
            nn.init.normal_(linear.weight, 0.0, 0.02)
            nn.init.zeros_(linear.bias)

    def forward(self, x):
        h = self.inp(x)
        b, t, d = h.shape
        q, k, v = self.qkv(self.norm(h)).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        return self.head((h + self.proj(y))[:, 0])


def test_soap_sizes_a_fused_matrixs_eps_on_its_whole_gradient():
    """SOAP's sqrt(v) at step 1 is the stacked gradient's singular values (`Rotated.row_blocks`: spanned), which the
    value rows set, not the query rows' n^-1/2 smaller gradient: the derived eps tracks them (blind wave 7, N2)."""
    batch, tokens, widths, seeds = 4, 5, (32, 64, 128, 256), 4
    traced = trace(FusedBlock, lambda model: (torch.randn(batch, tokens, 8),), None, {"x": "BTF"},
                   axes={"width": (32, 64)})
    rules = parameterize(derive_for(traced.graph, SOAP), SOAP)
    init = {name: float(rules[name].init_std.get("width"))
            for name in ("inp.weight", "qkv.weight", "proj.weight", "head.weight")}
    points = []
    for width in widths:
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = FusedBlock(width).double()
            with torch.no_grad():
                for name, exponent in init.items():
                    model.get_parameter(name).normal_(0.0, 0.02 * (width / 32) ** exponent)
            x = torch.randn(batch, tokens, 8, dtype=torch.float64)
            F.cross_entropy(model(x), torch.randint(10, (batch,))).backward()
            singular = torch.linalg.svdvals(model.qkv.weight.grad)[:batch * tokens]     # rank: one per token use
            points.append((width, singular.square().mean().sqrt().item()))
    (measured, _), cov = np.polyfit(np.log([w for w, _ in points]), np.log([s for _, s in points]), 1, cov=True)
    assert cov[0, 0] ** 0.5 < 0.05      # the band (the blind repro's) is five standard errors
    assert abs(measured - float(rules["qkv.weight"].eps.get("width"))) <= 0.25, (rules["qkv.weight"].eps, measured)


@pytest.mark.parametrize("soap, spanned", [(Rotated(), True), (Rotated(rank="one"), True),
                                           (Rotated(rank="one", spread=Fraction(1, 2)), False),
                                           (Rotated(left=False, rank="one"), False)],
                         ids=["flat", "rank-one", "rank-one-spread", "one-sided"])
def test_soap_declares_the_spanned_share_only_under_its_diagonal_premise(soap, spanned):
    """G h(G^T G) needs G diagonal in its statistics' eigenbases: a spread's off-diagonal mass (or one side) can turn
    a rank-one gradient's left direction, so those read per row slice (`RowBlocks` undeclared)."""
    assert (soap.row_blocks is RowBlocks.SPANNED) is spanned
