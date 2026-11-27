"""The concrete soundness oracle (`tensor_engine.soundness`) over every primitive: no declared fact is refuted on the
corpus, every primitive and every probe is exercised, each probe refutes planted wrong declarations, its comparisons
are calibrated against valid identities and small local violations, and the probes it cannot run are listed."""
from __future__ import annotations

import functools

import pytest
import torch

from tensor_engine import Graph, parameterize, soundness
from tensor_engine.calculus import ADAM
from tensor_engine.primitives import PRIMITIVES, conformance_cases, of
from tensor_engine.primitives.base import POSITION_WISE, POSITIVE, PositionMap, Primitive, rescaled
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import _inputs, at_measurement, derive_for
from tests.derivation_grid import BASE_BUILDS, GRAPHS
from tests.first_step_mhc_cases import _gated_mix

# graphs the oracle cannot execute, and why (reported, so no skip is silent)
OMITTED = {"hdit": "its AdaNorm offset reads a buffer `GraphModel` does not execute"}


def _eps_free():
    """Facts no grid or conformance graph declares: a lerp, a scalar offset, an eps-free norm (fixed radius), an L2
    norm (unit norm)."""
    g = Graph()
    d = g.dim("d", width=1)
    a, b = (g.linear(g.input(n, d, encoding="dense"), d, f"W_{n}") for n in "xy")
    radial = g.norm(g.offset(g.lerp(a, b, "mixed", "w_mix", (d,)), "shifted", value=1.0), "radial", eps=0.0)
    g.loss(g.linear(g.norm(radial, "unit", gain=False, kind="l2"), g.dim("out"), "head"))
    return g


def _tabled_offset():
    """An offset adding a recorded fixed table (one entry per feature, distinct) to a projection."""
    g = Graph()
    d = g.dim("d", width=1)
    shifted = g.offset(g.linear(g.input("x", d, encoding="dense"), d, "W"), "shifted", table="feature_table")
    shifted.producer.attrs["table_value"] = [0.25 * k for k in range(8)]
    g.loss(g.linear(shifted, g.dim("out"), "head"))
    return g


def _sinkhorn_eps():
    """A Sinkhorn projection with a positive eps: its column sums are s / (s + eps), not exactly one."""
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    x = g.expand(g.linear(g.input("x", d, encoding="dense"), d, "W"), (n, d), "copies", new=(0,))
    mixing = g.sinkhorn(g.linear(g.norm(x, "xh", gain=False), (n, n), "W_res"), n, n, "B", eps=1e-6)
    g.loss(g.linear(g.mix(mixing, x, n, "mixed"), g.dim("out"), "head"))
    return g


def _one_row_members():
    """A batched grouped map of two members with one output row each: an input entry reaches its own member's row."""
    g = Graph()
    d, group = g.dim("d", width=1), g.dim("group")
    h = g.linear(g.linear(g.input("x", d, encoding="dense"), d, "W_in"), (group, d), "W_split")
    g.loss(g.linear(g.grouped(h, group, g.dim("one"), "W_rows"), g.dim("out"), "head"))
    return g


def _corpus():
    """(name, graph builder, base sizes, base depths, positions) of every graph the oracle executes."""
    for name, make in GRAPHS.items():
        if name in BASE_BUILDS and name not in OMITTED:
            yield name, make, *BASE_BUILDS[name], 8
    for kind, case in conformance_cases().items():
        kwargs = dict(case.kwargs)
        yield f"conformance {kind}", case.graph, kwargs["base"], kwargs.get("base_depth", {}), kwargs.get("seq", 8)
    yield "eps-free norms", _eps_free, {"d": 16, "out": 8}, {}, 8
    yield "sinkhorn eps 0", _gated_mix, {"vocab": 16, "d": 16, "n": 4}, {}, 8
    yield "sinkhorn eps 1e-6", _sinkhorn_eps, {"d": 16, "n": 4, "out": 8}, {}, 8
    yield "tabled offset", _tabled_offset, {"d": 8, "out": 8}, {}, 8
    yield "one-row members", _one_row_members, {"d": 16, "group": 2, "one": 1, "out": 8}, {}, 8


@functools.cache
def sites() -> dict[str, list]:
    """Graph name -> its executed sites (float64, training mode, batch 2)."""
    found = {}
    for name, make, base, depth, seq in _corpus():
        d = derive_for(at_measurement(make(), base, depth, batch=2, seq=seq), ADAM)
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(base, AxisRatios(), depth)).double()
        model.tape = []
        drawn = _inputs(d.graph, model.shape, 2, seq)
        model(None, inputs={k: v.double() if v.is_floating_point() else v for k, v in drawn.items()})
        found[name] = soundness.sites(model, model.tape)
    return found


def _all_sites():
    return [site for group in sites().values() for site in group]


@functools.cache
def results() -> list:
    """(site, fact -> refutations or `Skipped`) for every site: the one corpus pass the tests read."""
    return [(site, soundness.check(site)) for site in _all_sites()]


def _skipped(found) -> bool:
    return isinstance(found, soundness.Skipped)


# declared facts the oracle refutes, by (corpus graph, kind, fact): each a finding (docs/findings.md), none silent
REFUTED = {("sinkhorn eps 1e-6", "sinkhorn", "eps_moment"): "eps added to its Theta(1/n) entries and sums, undeclared"}


def test_no_declared_fact_is_refuted_on_execution_beyond_the_listed_findings():
    graph = {id(site): name for name, group in sites().items() for site in group}
    refuted = {(graph[id(site)], site.op.kind, fact): facts for site, found in results()
               for fact, facts in found.items() if not _skipped(facts) and facts}
    assert set(refuted) == set(REFUTED), "\n".join(r for facts in refuted.values() for r in facts)


def test_every_primitive_and_every_probe_is_exercised():
    assert {site.op.kind for site, _ in results()} == set(PRIMITIVES)
    probed = {fact for _, found in results() for fact, facts in found.items() if not _skipped(facts)}
    assert probed == set(soundness.CHECKS), f"never probed: {sorted(set(soundness.CHECKS) - probed)}"


# declared facts the oracle cannot probe at some corpus site, by (kind, fact): reported, so none is skipped silently
SKIPPED = {
    ("bias", "local_along"): "n names several axes",
    ("spatial_transform", "position_map"): "a feature axis precedes a position axis",
    ("reshape", "position_map"): "a feature axis precedes a position axis",
    ("linear", "constant_param"): "not the use the parameter is initialised at, or a mapped parameter",
    ("grouped", "applies_matrix"): "one output row per member: reach cannot tell a matrix from a per-entry map",
}


def test_the_skipped_probes_are_the_listed_ones():
    skipped = {}
    for site, found in results():
        for fact, facts in found.items():
            if _skipped(facts):
                skipped.setdefault((site.op.kind, fact), facts.why)
    assert skipped == SKIPPED


def _plant(value):
    return lambda self, op, *args, **kwargs: value(op) if callable(value) else value


# (fact, kind, Primitive attribute, planted value: a constant or a function of the op): each a wrong declaration
PLANTED = [
    ("elementwise", "softmax", "elementwise", True),
    ("position_map", "attend", "position_map", _plant(POSITION_WISE)),
    ("position_map", "pool", "position_map", _plant(PositionMap(keeps=True))),                 # a changed count
    ("position_map", "contract", "position_map", _plant(PositionMap(gathers=True))),
    ("position_map", "position_reduce", "position_map", _plant(PositionMap(keeps=True))),      # a dropped axis
    ("position_map", "concat", "position_map", _plant(PositionMap(of=1))),                     # unequal lengths
    ("local_along", "norm", "local_along", _plant(True)),
    ("local_along", "attend", "local_along", _plant(True)),                                   # a key feeds every query
    ("copy_axes", "linear", "copy_axes", _plant((0,))),
    ("copy_flow", "softmax", "copy_flow", _plant(lambda op: frozenset(range(len(op.output.dims))))),
    ("linear_inputs", "act", "linear_inputs", _plant((0,))),
    ("applies_matrix", "gain", "applies_matrix", _plant(True)),
    ("applies_matrix", "linear", "applies_matrix", _plant(False)),
    ("bilinear_score", "residual", "bilinear_score", True),
    ("odd_slots", "act", "odd_slots", _plant((0,))),
    ("affine", "norm", "affine", True),
    ("rescaling", "act", "rescaling", _plant(lambda op: rescaled(op, {0: 2}))),
    ("multiplicative_inputs", "add", "multiplicative_inputs", _plant(((0, 1),))),
    ("multiplicative_inputs", "pool", "multiplicative_inputs", Primitive.multiplicative_inputs),     # the default
    ("parameter_multiplied_inputs", "bias", "parameter_multiplied_inputs", _plant((0,))),
    ("parameter_multiplied_inputs", "gain", "parameter_multiplied_inputs", Primitive.parameter_multiplied_inputs),
    ("exchangeable_inputs", "attend", "exchangeable_inputs", _plant((0, 1))),
    ("scalar_function", "norm", "scalar_function", _plant(())),
    ("noncancelling", "linear", "noncancelling", _plant(True)),
    ("entry_floor", "linear", "entry_floor", _plant(POSITIVE)),
    ("fixed_radius", "act", "fixed_radius", _plant(True)),
    ("unit_l2_over", "act", "unit_l2_over", _plant(lambda op: op.output.dims)),
    ("fixed_sums", "act", "fixed_sums", _plant(frozenset({0}))),
    ("order_preserving", "linear", "order_preserving", _plant(True)),
    ("order_preserving", "act", "order_preserving", _plant(True)),                             # relu's ties at 0
    ("value_preserving_inputs", "linear", "value_preserving_inputs", _plant((0,))),
    ("forward_zero", "act", "forward_zero", _plant(True)),
    ("backward_zero", "linear", "backward_zero",
     _plant(lambda op: ([True] * len(op.inputs), None if op.param is None else True))),
    ("flat_at", "act", "flat_at", _plant(lambda op: [False] * len(op.inputs))),          # relu at -1 is flat
    ("flat_at", "linear", "flat_at", _plant(lambda op: [True] * len(op.inputs))),
    ("normalises", "softmax", "normalises", None),                                           # the default's claim
    ("normalises", "sink_softmax", "normalises", None),                                      # a hidden sink's mass
    ("contracts_pairs", "contract", "contracts_pairs", False),
    ("copy_axes", "expand", "copy_axes", Primitive.copy_axes),                               # the default's claim
    ("unit_l2_over", "norm", "unit_l2_over", Primitive.unit_l2_over),                        # the default's claim
    ("noise_channel", "dropout", "noise_channel", Primitive.noise_channel),                  # the default's claim
    ("eps_moment", "norm", "eps_moment", Primitive.eps_moment),                              # the default's claim
    ("added_table", "offset", "added_table", Primitive.added_table),                          # a real fixed table
    ("constant_param", "linear", "constant_param", True),
    ("constant_param", "gain", "constant_param", False),                                      # the default's claim
    # a vanishing divisor (a zero pattern's: zero input, zero scores) taken as nonzero, read by every zero, constant
    # and change rule of a dividing op
    *((fact, kind, "divisor_nonzero", _plant(True)) for kind in ("norm", "route")
      for fact in ("forward_zero", "backward_zero", "constants", "changes")),
    # a fully masked row (`_constant_patterns`: logits all -inf) taken as having a nonzero sum
    *(("constants", kind, "divisor_nonzero", _plant(True)) for kind in ("softmax", "feature_softmax", "pool")),
]


@pytest.mark.parametrize("fact, kind, attribute, value", PLANTED,
                         ids=[f"{p[0]}-{p[1]}-{i}" for i, p in enumerate(PLANTED)])
def test_a_planted_wrong_declaration_is_refuted(monkeypatch, fact, kind, attribute, value):
    monkeypatch.setattr(type(PRIMITIVES[kind]), attribute, value)
    of_kind = [site for site in _all_sites() if site.op.kind == kind]
    assert of_kind
    assert any(isinstance(found := soundness.check(site, (fact,)).get(fact), list) and found for site in of_kind), (
        f"{fact} on {kind} not refuted")


def _inheriting(classes) -> list[str]:
    """Primitive classes subclassing another primitive's class: each would inherit facts written for another op."""
    return sorted(f"{c.__name__}({b.__name__})" for c in classes for b in classes if c is not b and issubclass(c, b))


def test_no_primitive_inherits_another_primitives_facts():
    classes = [type(p) for p in PRIMITIVES.values()]
    assert not _inheriting(classes)
    planted = type("Planted", (type(PRIMITIVES["reshape"]),), {})
    assert _inheriting(classes + [planted]) == ["Planted(Reshape)"]


def test_a_kind_whose_attainment_rows_differ_by_variant_declares_its_variant():
    """`Primitive.variant` None reads every `ATTAINS` row of the kind for every op of it: a kind with variant-specific
    rows (a role prefixed by other than an operand name) must declare the variant that selects them."""
    import re
    from tensor_engine.claims.attainment import input_names
    from tensor_engine.claims.positivity import ATTAINS
    from tensor_engine.primitives.base import Primitive
    operands = {(site.op.kind, f"in{name}") for site in _all_sites() for name in input_names(site.op)}  # input roles
    prefixes = {(kind, m[1]) for kind, *_, role in ATTAINS if (m := re.match(r"(\w+): ", role))}
    prefixed = {kind for kind, prefix in prefixes - operands}
    assert prefixed and all(type(PRIMITIVES[kind]).variant is not Primitive.variant for kind in prefixed)


def test_the_added_table_control_is_a_real_table_its_own_declaration_passes(monkeypatch):
    """The tabled offset's own declaration names its table and is not refuted; the base default (no table) is."""
    (site,) = [site for site in sites()["tabled offset"] if site.op.kind == "offset"]
    assert not soundness.check(site, ("added_table",)).get("added_table")
    monkeypatch.setattr(type(PRIMITIVES["offset"]), "added_table", Primitive.added_table)
    found = soundness.check(site, ("added_table",))["added_table"]
    assert isinstance(found, list) and found


def test_controls_cover_every_probe():
    assert {fact for fact, *_ in PLANTED} == set(soundness.CHECKS)


def test_every_probed_default_has_a_control_where_the_default_is_wrong():
    """A `Primitive` hook whose constant default is admitted as `Probed:` (`tools.code_check`, rule constant-hook) names
    a probe, and a control has a kind rely on that default where it is false (the probe must refute it)."""
    import ast
    import inspect
    from pathlib import Path

    from tools import code_check
    probed = {name: m[2] for name, fn in vars(Primitive).items() if callable(fn)
              and (m := code_check.JUSTIFIED.search(inspect.getdoc(fn) or "")) and m[2]}
    path = Path(inspect.getsourcefile(Primitive))
    source = code_check.Source(path.name, path.read_text(encoding="utf-8"))
    cls = next(n for n in source.tree.body if isinstance(n, ast.ClassDef) and n.name == "Primitive")
    probed |= {(n.target if isinstance(n, ast.AnnAssign) else n.targets[0]).id: m[2] for n in cls.body
               if isinstance(n, (ast.Assign, ast.AnnAssign)) and (m := code_check.JUSTIFIED.search(" ".join(
                   source.comments.get(k, "").lstrip("# ") for k in range(n.lineno, n.end_lineno + 1)))) and m[2]}
    assert probed
    for hook, fact in probed.items():
        base = getattr(Primitive, hook)
        assert fact in soundness.CHECKS, hook
        assert any(f == fact and (value is base if attribute == hook else getattr(type(PRIMITIVES[kind]), hook) is base)
                   for f, kind, attribute, value in PLANTED), f"no control plants {hook}'s default where it is wrong"


def test_a_violation_only_after_the_first_layer_is_refuted(monkeypatch):
    """Every recorded execution is checked: a linear map bent only at a later layer's weight is refuted there, and at
    no first-layer site."""
    cls = type(PRIMITIVES["linear"])
    first = {site.op: site.w for site in _all_sites() if site.layer == 0 and site.w is not None}
    later = next(site for site in _all_sites() if site.op.kind == "linear" and site.layer > 0
                 and site.xs[0].is_floating_point() and not torch.equal(site.w, first[site.op]))
    op = later.op
    run = cls.run

    def bent(self, at, xs, w, ctx):
        out = run(self, at, xs, w, ctx)
        return out + 1e-3 * xs[0].sum() ** 2 if at is op and torch.equal(w, later.w) else out
    monkeypatch.setattr(cls, "run", bent)
    refuted = [site.layer for site in _all_sites() if site.op is op
               and soundness.check(site, ("linear_inputs",))["linear_inputs"]]
    assert later.layer in refuted and 0 not in refuted


def test_matrix_reach_is_counted_within_one_member(monkeypatch):
    """A broadcast grouped map made diagonal per member (each input entry reaches one row of every member) applies no
    matrix: summed across the members its reach would read as one."""
    broadcast = [site for site in _all_sites() if site.op.kind == "grouped" and not site.op.attrs["batched"]
                 and "kernel" not in site.op.attrs]

    def diagonal(self, op, xs, w, ctx):
        n = min(w.shape[1], w.shape[2])
        return torch.nn.functional.pad(w.diagonal(dim1=1, dim2=2) * xs[0][..., None, :n], (0, w.shape[1] - n))
    monkeypatch.setattr(type(PRIMITIVES["grouped"]), "run", diagonal)
    assert broadcast and all(soundness.check(site, ("applies_matrix",))["applies_matrix"] for site in broadcast)


# ----- the divisor guard's coverage ------------------------------------------------------------------------------------
_DIVIDING = {"softmax", "log_softmax", "layer_norm", "rms_norm", "normalize", "div", "true_divide", "divide",
             "reciprocal", "rsqrt", "sinkhorn", "mean", "batch_norm", "group_norm", "instance_norm"}

# dividing ops whose divisor cannot vanish, and why: their zero, constant and change rules need no guard
NONVANISHING = {
    "depth_read": "a softmax over unmasked depth logits (max-subtracted: a sum of at least 1) and sqrt(ms + eps)",
    "dropout": "1 - p, p < 1",
    "feature_reduce": "a mean's entry count",
    "keymask": "integer position arithmetic only",
    "position_reduce": "a mean's position count",
    "residual": "the normalised step's sqrt(ms + eps), eps > 0",
    "rope": "constant frequencies",
    "scale": "a fixed factor, a table refused where it holds a zero, or rsqrt(a variance + eps), eps > 0",
    "sink_softmax": "its finite sink logit (a trained parameter) is in every row's sum",
    "act": "registry activations: only sigmoid-like denominators, 1 + e^-x >= 1",
    "spatial_pool": "an average's window count",
}


def _divides(fn, seen, owner=None) -> bool:
    """Whether ``fn`` (a method of ``owner``) divides or normalises: a division or a negative power, a dividing torch
    function (called or referenced), a registry dispatch (`resolve`: the function is not readable), or an engine function
    it calls (module level, imported inside it, or a method of ``owner``) that does."""
    import ast
    import importlib
    import inspect
    import sys
    import textwrap
    if fn in seen:
        return False
    seen.add(fn)
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError):
        return False
    module_name = getattr(fn, "__module__", "") or ""
    scope = dict(vars(sys.modules[module_name])) if module_name in sys.modules else {}
    for node in ast.walk(tree):                         # names imported inside the function
        if isinstance(node, ast.ImportFrom):
            base = importlib.import_module(("." * node.level) + (node.module or ""), module_name.rpartition(".")[0]
                                           if node.level else None)
            scope.update({alias.asname or alias.name: getattr(base, alias.name, None) for alias in node.names})
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Div):
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and isinstance(node.right, ast.UnaryOp) \
                and isinstance(node.right.op, ast.USub):
            return True
        if isinstance(node, ast.Attribute) and (node.attr in _DIVIDING or "avg_pool" in node.attr):
            return True                     # called, or picked from a table of functions
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name in _DIVIDING or name == "resolve":
                return True
            if isinstance(f, ast.Name):
                target = scope.get(name)
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name):
                holder = owner if f.value.id == "self" else scope.get(f.value.id)
                target = getattr(holder, name, None)
            else:
                target = None
            if callable(target) and (getattr(target, "__module__", "") or "").startswith("tensor_engine") \
                    and _divides(target, seen, owner):
                return True
    return False


def test_every_dividing_op_guards_its_claims_or_lists_why_its_divisor_cannot_vanish(monkeypatch):
    """A dividing op (its `run` divides or normalises, found by reading it) is listed in `NONVANISHING`, or none of its
    zero, constant and change rules claims anything once `divisor_nonzero` proves nothing (each reads the guard, or
    claims nothing at all, as the sinkhorn's)."""
    dividing = {kind for kind, p in PRIMITIVES.items() if _divides(type(p).run, set(), type(p))}
    assert set(NONVANISHING) <= dividing, sorted(set(NONVANISHING) - dividing)
    guarded = dividing - set(NONVANISHING)
    sites = _all_sites()
    for kind in guarded:
        monkeypatch.setattr(type(PRIMITIVES[kind]), "divisor_nonzero", _plant(False))
    for site in (site for site in sites if site.op.kind in guarded):
        prim, op = of(site.op), site.op
        for z, pz in soundness._zero_patterns(site):
            assert not prim.forward_zero(op, z, pz), (op.kind, z)
            xs, p = prim.backward_zero(op, z, pz)
            assert not any(xs) and not p, (op.kind, z)
            for moved in site.free:
                d = [i == moved for i in range(len(op.inputs))]
                assert prim.changes(op, d, z, [a and not b for a, b in zip(z, d)], False, pz), (op.kind, z)
        assert soundness.check(site, ("constants",)).get("constants") is None, op.kind


# ----- calibration: valid identities pass, small local violations do not ---------------------------------------------
def test_comparisons_read_entries_locally_and_non_finite_patterns_exactly():
    big = torch.tensor([1e2, 1.0, 1e-4], dtype=torch.float64)
    assert soundness.same(big, big * (1 + 1e-12))                           # rounding at every entry's own size
    assert not soundness.same(big, big + torch.tensor([0.0, 1e-8, 0.0], dtype=torch.float64))   # a global margin
    assert soundness.same(big, big + torch.tensor([0.0, 0.0, 1e-12], dtype=torch.float64))      # missed: below FLOOR
    nan, inf = float("nan"), float("inf")
    assert soundness._finite_same(torch.tensor([1.0, nan]), torch.tensor([1.0, nan]))
    assert not soundness._finite_same(torch.tensor([1.0, nan]), torch.tensor([1.0, 2.0]))
    assert not soundness._finite_same(torch.tensor([1.0, inf]), torch.tensor([1.0, -inf]))
    rows = torch.tensor([[1.0, 2.0], [nan, nan]])                           # a partly singular output
    assert soundness._finite_same(rows, rows.clone()) and not soundness._finite_same(rows, rows.nan_to_num(0.0))


@pytest.mark.parametrize("size, refuted", [(0.0, False), (1e-6, True)])
def test_linearity_is_refuted_by_a_small_local_bend_only(monkeypatch, size, refuted):
    """One output entry of a linear op bent by ``size`` times its input's square there."""
    cls = type(PRIMITIVES["linear"])
    run = cls.run

    def bent(self, op, xs, w, ctx):
        out = run(self, op, xs, w, ctx).clone()
        out[(0,) * out.dim()] += size * xs[0][(0,) * xs[0].dim()] ** 2
        return out
    monkeypatch.setattr(cls, "run", bent)
    site = next(site for site in _all_sites() if site.op.kind == "linear" and site.xs[0].is_floating_point())
    assert bool(soundness.check(site, ("linear_inputs",))["linear_inputs"]) is refuted


def test_an_entry_preserving_op_that_declares_nothing_hides_no_fixed_table(monkeypatch):
    """A fixed table under a stop-gradient (its input, detached: it keeps every entry): the frontend's walk reaches the
    table; with the stop-gradient's declaration taken away (the base `keeps_entries`, unknown), the walk refuses
    instead of reporting no table."""
    from tensor_engine.frontend import _Builder
    from tensor_engine.primitives.base import Primitive
    graph = _tabled_offset()
    shifted = next(op.output for op in graph.ops if op.kind == "offset")
    detached = graph.stop_gradient(shifted, "detached")
    assert _Builder.added_table(detached) == "feature_table"
    monkeypatch.setattr(type(PRIMITIVES["stop_gradient"]), "keeps_entries", Primitive.keeps_entries)
    assert "undeclared" in _Builder.added_table(detached)
