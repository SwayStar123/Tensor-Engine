"""The desiderata beyond stability: witness rows can establish a solution; only the necessary system
can establish infeasibility. An upper alternative without a sufficient witness leaves a stated obligation."""
import copy
import dataclasses
import re
from dataclasses import replace
from fractions import Fraction
from unittest import mock

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MUON, SGD, Assumptions, Graph, Mono, derive_for, parameterize, solve, trace
from tensor_engine import DerivationError, core, desiderata as desiderata_module, onset
from tensor_engine.defn import term as terms
from tensor_engine.defn.term import co
from tensor_engine.solve import evaluate
from tensor_engine.claims import positivity
from tensor_engine.claims.attainment import attains_table
from tensor_engine.assumptions import CROSS_ENTROPY_SHIFT, DESIDERATA, Coherence, Decision, Propagation
from tensor_engine.exponents import ONE, Affine, Var, mono_max
from tensor_engine.graph import Count, Reduction
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.lp import FeasibleRows
from tensor_engine.rules import ParamScales
from tensor_engine.rulecheck_fields import untoken
from tensor_engine.lp import SearchCertificate, SearchNode, verify as verify_certificate
from tensor_engine.dual import DUAL
from tensor_engine.model_zoo.models import (attention_block, deep_transformer, dropout_mlp, mlp, prenorm_tanh_stack,
                                            readout_into_stack, tied_roundtrip, transformer)
from tests.cached import copied
from tests.tp_models import attention_graph, unit
from tests.witnessed_rows import witnessed
from tensor_engine.primitives.route import moe_block
from tests.derivation_grid import derivation_cases
from tests.generality_probes import c
from tests.patching import patch_depth_coherence
from tests.test_op_order import equal_depth
from tools import assumption_reach as reach

F = Fraction
OFF = Assumptions(desiderata=())
CONFLICT = "the stated desiderata conflict with stability"   # prefix of `Derivation.unmet()["conflict"]` reasons
# the normalized stream's decisive rows: the scores read (its change an upper bound) against the q / k exchange
NORMALIZED_DECISIVE = {"scores is Theta(1) in training (read by probs)",
                       "the exchange of k_norm, q_norm at its midpoint"}
# upper_only ATTAINS rows the tests below isolate. A linear's action on its input's change (`PROPAGATION_SPLIT`):
PROPAGATION_ROWS = (("linear", "delta", "propagation_split", 0, "dx0+factor+gain+sigma"),
                    ("linear", "delta", "propagation_split", 1, "dx0+factor+gain+sigma"))
# the score gradient's mean term (it needs g aligned with v) and the query / key gradients' (dS aligned with k / q):
# W_q / W_k's gradients are upper bounds
SCORE_GRADIENT_ROWS = (("attend", "backward", "attend_backward_probs", 0, "in0: g+x1"),
                       ("contract", "backward", "contract_backward_keys", 0, "in0: factor+g+x1"),
                       ("contract", "backward", "contract_backward_queries", 0, "in1: factor+g+x0"))
BIAS_UPDATE = ("bias", "delta", "add_bound", 1, "mu")      # a bias's own update term: conditional (a sum's tie)
SILU_CHANGE = ("act", "delta", "act_lipschitz", 0, "silu: dx0")     # silu's change: its Lipschitz bound, upper_only
# an aligned (SGD) update's grown part acting on its layer's input's change: upper_only
ALIGNED_ON_CHANGE = ("linear", "delta", "aligned_update_action", 0, "dx0+factor+gain+grown")


def _exempt(monkeypatch, *keys):
    """Read the upper_only ATTAINS rows ``keys`` attained, to isolate their effect."""
    for key in keys:
        assert attains_table()[key][0] == "upper_only", key
        monkeypatch.setitem(positivity.ATTAINS, key, "exact")


def _same_rules(a, b) -> bool:
    return (a.factors == b.factors and all((r.sigma, r.mu) == (b.params[k].sigma, b.params[k].mu)
                                           for k, r in a.params.items()))


def test_the_assumption_is_validated_and_ordered_by_priority():
    assert Assumptions().desiderata == DESIDERATA == ("non_lazy", "nondegenerate")
    assert Assumptions(desiderata=("nondegenerate", "non_lazy")).desiderata == DESIDERATA
    assert Assumptions(desiderata=()).desiderata == ()
    with pytest.raises(ValueError):
        Assumptions(desiderata=("fast",))


@pytest.mark.parametrize("graph, kwargs", [
    (lambda: mlp(), {}), (lambda: mlp(act="tanh"), {}),
    (lambda: deep_transformer(), {"init_independent_of": ("depth",)}),
    (lambda: deep_transformer(stream="normalized"), {"init_independent_of": ("depth",)}),
    (lambda: transformer(), {}), (lambda: attention_block("scaled"), {})])
def test_a_derivation_the_order_already_satisfies_is_unchanged(graph, kwargs):
    """Where the order makes every desideratum hold exactly (or the desiderata cannot hold), the rules are the pure order's:
    the solver never moves a satisfied axis. (The golden behaviour dump has the same check on every graph of it.)"""
    on, off = derive_for(graph(), ADAM, **kwargs), derive_for(graph(), ADAM, OFF, **kwargs)
    assert _same_rules(on, off) and on.enforced == {}


def test_a_derived_parameterization_is_non_lazy_and_nondegenerate():
    d = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    assert d.unmet() == {} and d.lazy() == {} and d.degenerate() == {}
    assert _reads(d) == [("norm", "stream"), ("norm", "W_q"), ("norm", "W_k"), ("softmax", "scores"),
                         ("norm", "res_attn"), ("act", "W_up"), ("norm", "res_mlp")]
    # every member reads attained, yet both stay stated, every member named open: never recorded derived
    assert not _decisions(d) and {s.family for s in d.stated} >= set(STATED)
    assert _listed(d, "nondegenerate read")[0] == {f"{r.tensor} (read by {r.op})" for r in d.reads if r.enforced}
    off = derive_for(deep_transformer(), ADAM, OFF, init_independent_of=("depth",))
    assert not {s.family for s in off.stated} & set(STATED)
    assert not _decisions(off)


STATED = ("non-lazy tensor", "nondegenerate read")
UNCANCELLED = "attained change not cancelled"


def _decisions(d):
    return {(o.name, o.ray): o for o in d.decided if o.name.startswith(tuple(f"{f} at " for f in STATED))}


def _listed(d, family: str) -> tuple[set[str], set[str]]:
    """Only a ray-scoped failure can coexist with a premise for a different ray."""
    opened = {s.name.removeprefix(f"{family} at ") for s in d.stated if s.family == family}
    if family == "nondegenerate read":
        opened = {f"{untoken(t.split()[0])} (read by {op})" for t, op in (item.split(" at ", 1) for item in opened)}
    failed = {n: o.reason for (n, _), o in _decisions(d).items()
              if n.startswith(f"{family} at ") and o.outcome is Decision.FAILED}
    mixed = failed.keys() & {s.name for s in d.stated}
    assert all(o.ray for o in d.decided if o.name in mixed and o.outcome is Decision.FAILED)
    assert all("Only on admitted rays" in p.statement for p in d.stated if p.name in mixed)
    return opened, set(failed.values())


# graph -> the members non-lazy through an attained part not shown uncancelled. Every change but the embedding lookup's
# own passes an upper-only term (`attainment.Unattained`: an activation's Lipschitz bound, W's init on a change, a
# product's ties, attention's backward mean terms); in the readout stack the stream's start is a readout of the outer
# level. A matrix's own update's terms are attained beside its init acting on its input's change (`PROPAGATION_ROWS`);
# deep_transformer's ln_attn: its own gain update beside the stream it reads, whose writes' sum witnesses no lower bound
# (`solve._accumulation_checked`)
UNCANCELLED_AT = {"deep_transformer": {"W_down", "W_k", "W_o", "W_q", "W_up", "W_v", "ln_attn", "ln_f", "ln_mlp",
                                       "unembed"},
                  "readout_stack": {"W_a", "W_out", "merge", "mid.down", "split", "tanh(W_a)", "tanh(split)"}}
# the members whose uncancelled change is a stream's start change beside its summed writes
BESIDE = {"deep_transformer": {"ln_attn", "ln_f", "ln_mlp"}, "readout_stack": {"split"}}


@pytest.mark.parametrize("graph", [deep_transformer, readout_into_stack], ids=list(UNCANCELLED_AT))
def test_every_member_that_did_not_fail_is_stated(graph, request):
    """Every non-lazy tensor and enforced read is named, attained or open alike (`solve._decide_desiderata`: an attained
    reading rests on `absorption`), whether or not another member is open; a tensor non-lazy through an attained part
    not shown uncancelled is also named "attained change not cancelled". An open read's bound reaches Theta(1): open,
    not degenerate. Nothing fails on either."""
    d = derive_for(graph(), ADAM)
    tensors, failed_tensors = _listed(d, "non-lazy tensor")
    reads, failed_reads = _listed(d, "nondegenerate read")
    uses = next((s.reasons for s in d.stated if s.name == UNCANCELLED), ())
    uncancelled = {use.split(": ")[0] for use in uses
                   if use.endswith(": non-lazy") or ": non-lazy, beside stream " in use}
    covered = {t.name for t in d.graph.tensors.values() if t.producer is not None
               and not solve._in_stream(t.producer) and d.delta[t.name] is not None}
    assert tensors == covered and reads == {f"{r.tensor} (read by {r.op})" for r in d.reads if r.enforced}
    assert uncancelled == UNCANCELLED_AT[request.node.callspec.id]
    assert failed_tensors == failed_reads == set() and d.lazy() == {} and d.degenerate() == {}
    assert all(d.unattained_delta.get(name) is not None for name in uncancelled)
    # a member beside a summed stream names it and its writes (`solve._stream_writes`)
    beside = {f": non-lazy, beside stream {stream}'s writes {', '.join(solve._stream_writes(d.graph, stream))}"
              for stream in solve._summed_streams(d.graph)}
    besides = {use for use in uses if ": non-lazy, beside stream " in use}
    assert {use for use in besides if any(use.endswith(b) for b in beside)} == besides
    assert {use.split(": ")[0] for use in besides} == BESIDE[request.node.callspec.id]
    regimes = d.regimes()
    assert all(ONE.le(r.scale(d)) for r in d.reads if r.enforced and regimes[r] == "unknown")


HALF_DEPTH = [case[:4] for case in derivation_cases()
              if case[0].split(" / ")[0] in ("deep_alpha_half", "deep_normalized_alpha_half")
              and case[0].endswith(" / default")]


@pytest.mark.parametrize("label, make, optimizer, assumptions", HALF_DEPTH, ids=[case[0] for case in HALF_DEPTH])
def test_a_failed_desideratum_is_decided_not_stated(label, make, optimizer, assumptions):
    """A read the derived point makes vanish on a ray (`degenerate`: the half-depth stacks' softmax scores) and a lazy
    tensor are failures, not discharges: the derivation records each
    as FAILED on its ray (never DERIVED). A width-only opening must not discharge a depth failure."""
    d = derive_for(make(), optimizer, assumptions)
    degenerate = {f"{r.tensor} (read by {r.op})" for r in d.degenerate()}
    lazy = set(d.lazy())
    assert degenerate and len(d.degenerate_issues()) == len(degenerate)
    assert _listed(d, "nondegenerate read")[1] == degenerate
    assert _listed(d, "non-lazy tensor")[1] == lazy
    names = {f"non-lazy tensor at {t}" for t in lazy} | {
        solve.nondegenerate_read(r.tensor, r.op, r.input_index, r.what).name for r in d.degenerate()}
    assert {n for n, _ in _decisions(d)} == names
    assert all(o.outcome is Decision.FAILED for o in _decisions(d).values())
    assessed = reach.assess(d, [], "grid:" + label, {})
    counts = reach.counts(assessed)
    assert counts["failed records"] == sum(o.outcome is Decision.FAILED for o in d.decided)
    assert counts["derived records"] == sum(o.outcome is Decision.DERIVED for o in d.decided)
    unstated = sum(o.outcome is Decision.FAILED and o.name not in assessed["stated"] for o in d.decided)   # #339's
    assert counts["unchecked"] == sum(a["status"] not in reach.DISCHARGED
                                      for a in assessed["stated"].values()) + unstated
    # Half-depth writes fail on depth. Preserve the obligation outside the failed region;
    # width can be either witnessed under its premises or still open.
    width = d.desiderata_at({"width": F(1)})
    assert names <= assessed["stated"].keys()
    for p in d.stated:
        if p.name in names:
            assert "Only on admitted rays" in p.statement
            assert ("open on width=1" in p.line) == (width[p.name] == "open")
    for ray in ({"width": F(1)}, {"depth": F(1)}, {"width": F(1), "depth": F(1)}):
        expected = {solve.non_lazy_tensor(t).name for t in d.lazy(ray)}
        expected.update(solve.nondegenerate_read(r.tensor, r.op, r.input_index, r.what).name
                        for r in d.reads if r.enforced and r.scale(d).at(ray) < 0)
        failed = {o["name"] for o in assessed["decided"] if o["name"] in names and o["ray"] == solve.ray_label(ray)}
        assert failed == expected
        assert {k for k, v in d.desiderata_at(ray).items() if v == "failed"} == expected
    alone = {"stated": {}, "decided": [o for o in assessed["decided"] if o["name"] in names]}
    assert reach.unchecked(alone) == sum(o.name in names for o in d.decided)


def _scalar_shifts(kind: str = "layer", per_feature: bool = False, side: str | None = "shift", gain: bool = False,
                   positions: int = 0) -> Graph:
    """A trained per-position scalar "w" broadcast over the features into a norm of ``kind`` (``per_feature``: one value
    per feature instead; ``positions``: its statistic also over that many positions) and, through a shared weight, into
    the logits as a class-constant ``side`` "shift", through a trained "readout", or not (None)."""
    g = Graph()
    d_in, n, d_out, one = g.dim("in"), g.dim("hidden", width=1), g.dim("out"), g.dim("one", base_size=1)
    x = g.input("x", d_in, encoding="dense")
    shift = g.linear(x, n, "w") if per_feature else g.expand(g.linear(x, one, "w"), (n,), "a", new=())
    over = Reduction.of(g, (n, Count(ONE, positions)), "z", executed=((2, 1), 3)) if positions else None
    z = g.norm(g.add(g.linear(x, n, "W_in"), shift, "shifted"), "z", gain=gain, kind=kind, over=over)
    logits = g.linear(z, d_out, "W_out")
    if side is not None:
        w_side = g.linear(x, n if per_feature else one, "w_side", shared="w")
        # a per-feature w_side (n) is not whole repeats of d_out: it reaches the side through a map
        broadcast = side == "shift" and not per_feature
        shifted = g.expand(w_side, (d_out,), "side", new=()) if broadcast else g.linear(w_side, d_out, "W_s")
        logits = g.add(logits, shifted, "logits")
    g.loss(logits)
    g.freeze("W_in")
    return g


@pytest.mark.parametrize("gain", [False, True], ids=["gain_free", "gain"])
def test_a_parameter_every_use_of_which_is_absorbed_is_invariant(gain):
    """A LayerNorm's centring and the cross-entropy's logsumexp absorb every change of "w": its gradient is zero, on the
    loss being shift-invariant."""
    reliance = onset.invariant_reliance(_scalar_shifts(gain=gain))
    assert CROSS_ENTROPY_SHIFT in reliance["w"]


def test_an_invariance_without_the_loss_does_not_rest_on_its_shift():
    assert CROSS_ENTROPY_SHIFT not in onset.invariant_reliance(_scalar_shifts(side=None))["w"]


@pytest.mark.parametrize("kwargs", [{"kind": "rms"}, {"per_feature": True}, {"side": "readout"}, {"positions": 3}],
                         ids=["rms_norm", "per_feature", "readout", "over_positions"])
def test_a_parameter_with_a_use_not_absorbed_stays_live(kwargs):
    assert "w" not in onset.invariant_params(_scalar_shifts(**kwargs))


@pytest.mark.parametrize("on_keys", [True, False], ids=["key_bias", "query_bias"])
def test_a_key_constant_shift_of_a_pairwise_objective_is_absorbed(on_keys):
    """A bias on the keys shifts the scores alike at every key, which their cross-entropy over the keys ignores; one on
    the queries does not."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    q, k = g.linear(a, (heads, head_dim), "W_q"), g.linear(a, (heads, head_dim), "W_k")
    q, k = (q, g.bias(k, "b")) if on_keys else (g.bias(q, "b"), k)
    g.loss(g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",)))
    assert ("b" in onset.invariant_params(g)) == on_keys


@pytest.mark.parametrize("optimizer", [SGD, MUON], ids=["sgd", "muon"])
def test_a_tensor_the_desideratum_is_not_enforced_on_stays_open(optimizer):
    """The routed output reads an unattained claim (`exempt`: no desideratum is enforced on it), so its non-laziness
    rests on that bound: it stays named open, not dropped."""
    d = derive_for(moe_block(), optimizer)
    assert "routed" in d.exempt and "routed" not in d.lazy()
    assert "routed" in _listed(d, "non-lazy tensor")[0]


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_coupled_rules_classify_attainment_at_the_returned_scales(optimizer):
    """Where the returned rules are coupled (`solve._at_returned_rules`), the attained and unattained changes, and the
    non-lazy classification read from them, are those of a fresh evaluation at the returned scales."""
    d = derive_for(readout_into_stack(), optimizer)
    assert d.coupled
    fresh = evaluate(d.graph, d.scales, d.assumptions, dict(d.factors))
    for field in ("attained_delta", "unattained_delta", "attained_own"):
        assert getattr(d, field) == getattr(fresh, field), field
    assert d.uncancelled_non_lazy() == fresh.uncancelled_non_lazy()


def _reads(d) -> list[tuple[str, str]]:
    return [(r.kind, r.tensor) for r in d.reads]


def test_reads_are_found_from_the_rules_not_from_names():
    """An input an op's rule reads against an O(1) scale of its own (`rules._regime`): the pre-activation of a bounded
    activation (not a relu's), the scores of a softmax, which saturate above it, a norm's input, scale-free above its
    eps. The attention graphs here grow their head count, so the fixed-head score distinction does not apply."""
    assert _reads(derive_for(mlp(act="relu"), ADAM)) == []
    assert _reads(derive_for(mlp(act="tanh"), ADAM)) == [("act", "b_in"), ("act", "b_h1")]
    d = derive_for(attention_block("scaled"), ADAM)
    assert [(r.kind, r.op, r.tensor, r.saturates) for r in d.reads] == [
        ("norm", "ln", "embed", False), ("softmax", "probs", "scores", True), ("norm", "ln_f", "res", False)]


def test_nondegeneracy_removes_the_gauge_a_bounded_activation_breaks(monkeypatch):
    """A relu MLP's hidden scales are a gauge (homogeneous); after a tanh the pre-activation's scale is pinned to Theta(1):
    no pivot, every objective determined. Without the desideratum the LP cannot see the nonlinearity and the gauge is
    there for tanh as for relu. With biases W_h1's trained reads rest on upper_only rows and its gauge stays. After a
    silu (its change only its Lipschitz bound) W_in's is pinned through its own update's attained terms, which its
    non-lazy row compares with or without its bias's (`BIAS_UPDATE`) read upper_only; after a tanh its attained change
    (claims.ACT_SATURATING_CHANGE) pins it, and with that row upper_only W_h1's goes too: h1's change, no longer
    attained through its bias, is a stated non-lazy desideratum."""
    relu = derive_for(mlp(act="relu", biases=False), ADAM).uniqueness().solves[0]
    tanh = derive_for(mlp(act="tanh", biases=False), ADAM).uniqueness().solves[0]
    assert len(relu.pivots) == 2 and tanh.pivots == [] and len(tanh.determined) == len(tanh.lp.order)
    assert len(derive_for(mlp(act="tanh", biases=False), ADAM, OFF).uniqueness().solves[0].pivots) == 2

    def biased_pivots(act):
        return {pivot.owner for pivot in derive_for(mlp(act=act), ADAM).uniqueness().solves[0].pivots}
    assert biased_pivots("silu") == biased_pivots("tanh") == {"W_h1"}
    monkeypatch.setitem(positivity.ATTAINS, BIAS_UPDATE, "upper_only: read unattained")
    assert biased_pivots("silu") == {"W_h1"} and biased_pivots("tanh") == set()
    assert "non-lazy tensor at h1" in {s.name for s in derive_for(mlp(act="tanh"), ADAM).stated}


def test_an_evaluated_parameterization_reports_degenerate_reads(monkeypatch):
    """The audit distinguishes reads whose every trained-scale bound vanishes from reads that vanish only at init (the
    attained Theta(1) update makes them nondegenerate). W_h1's input silu(h0) vanishes at init and its Theta(1) change
    is only silu's Lipschitz bound (`SILU_CHANGE`): W_h1's attained change, its update on that vanishing init, stays
    below Theta(1), so its read is open, not a failure; with that row exempted it
    is nondegenerate. The layers' grown parts are read attained on their input's change (`ALIGNED_ON_CHANGE`) to
    isolate silu's row."""
    _exempt(monkeypatch, ALIGNED_ON_CHANGE)
    g = mlp(depth=2, biases=False, act="silu")
    small = {name: ParamScales(sigma=-p.fan_in / 2 - Mono.of(width=1), mu=-p.fan_in - Mono.of(width=1))
             for name, p in g.params.items()}
    d = evaluate(g, small)
    assert {(read.op, read.tensor): scale for read, scale in d.degenerate().items()} == {
        ("h0", "W_in"): Mono.of(width=-1), ("h1", "W_h1"): Mono.of(width=-2)}
    late = {name: ParamScales(sigma=-p.fan_in / 2 - Mono.of(width=1), mu=-p.fan_in) for name, p in g.params.items()}

    def audit():
        d = evaluate(g, late)
        assert {"W_in", "W_h1"} <= set(d.vanishing())
        assert d.degenerate() == {}
        return d, {(read.op, read.tensor): verdict for read, verdict in d.regimes().items()}
    d, regimes = audit()
    assert regimes == {("h0", "W_in"): None, ("h1", "W_h1"): "unknown"}
    (read,) = [read for read in d.reads if read.op == "h1"]
    assert d.delta["W_h1"] == Mono() and not Mono().le(d.attained_delta["W_h1"])
    assert d.unwitnessed() == {read: mono_max([d.forward["W_h1"], d.attained_delta["W_h1"]])}
    assert d.unmet() == {} and not d.open_rays    # evaluation, not a witness search
    assert any(p.at == ("W_h1",) and "unwitnessed" in p.line for p in d.stated)
    assert derive_for(g, ADAM).degenerate() == {}
    _exempt(monkeypatch, SILU_CHANGE)
    d, regimes = audit()
    assert regimes == {("h0", "W_in"): None, ("h1", "W_h1"): None}
    assert d.unmet() == {}


def test_relaxed_change_bounds_cannot_hide_a_nondegenerate_violation(monkeypatch):
    """A relaxed D bound may be unit scale while every change term it bounds vanishes; the exact post-solve audit
    rejects that candidate and reports the saturating read as nondegenerate-unmet."""
    g = Graph()
    hidden = g.dim("hidden", width=1)
    x = g.input("x", hidden)
    left = g.linear(x, hidden, "left")
    right = g.linear(x, hidden, "right")
    merged = g.add(left, right, "merged")
    h = g.act(merged, "tanh")
    g.loss(g.linear(h, g.dim("out"), "readout"))

    real = solve._solve_axis
    relaxed_alternatives = []

    def vanishing_candidate(*args, **kwargs):
        result = real(*args, **kwargs)
        desiderata = args[5] if len(args) > 5 else kwargs.get("desiderata", ())
        if desiderata:
            relaxed_alternatives.extend(desiderata)
        for variable in result:
            if variable.kind == "mu":
                result[variable] -= 2
        return result

    monkeypatch.setattr(solve, "_solve_axis", vanishing_candidate)
    assumptions = Assumptions(desiderata=("nondegenerate",))
    small_init = {"left": Mono.of(width=-2), "right": Mono.of(width=-2)}
    d = derive_for(g, ADAM, assumptions, init=small_init)

    assert any(variable.kind.startswith("D") for item in relaxed_alternatives
               for alternative in item.alternatives for variable, _ in alternative.coeffs)
    assert d.delta["left"] == d.delta["right"] == d.delta["merged"] == Mono.of(width=-2)
    assert d.enforced == {}
    (read, scale), = d.unmet()["nondegenerate"].items()
    assert (read.op, read.tensor, read.what, scale) == ("tanh(merged)", "merged", "input", Mono.of(width=-2))


def test_a_forced_laziness_is_derived_and_reported():
    """Imposing alpha = 1/2 makes every block lazy (nothing stable avoids it): the solver derives it, as before, and
    `unmet` says which desideratum fails where a desideratum covers the tensor; the derivation is the order's."""
    d = derive_for(deep_transformer(branch_scale=Mono.of(depth="-1/2")), ADAM, init_independent_of=("depth",))
    off = derive_for(deep_transformer(branch_scale=Mono.of(depth="-1/2")), ADAM, OFF, init_independent_of=("depth",))
    assert d.issues == [] and _same_rules(d, off)
    unmet = d.unmet()
    assert set(unmet) == {"non_lazy", "conflict"}
    assert set(unmet["conflict"]) == {"depth=1", "depth=1, width=1"}      # an axis ray and a sampled ray
    assert all(reason.startswith(CONFLICT) for reason in unmet["conflict"].values())
    # the activation and attention read upper_only terms alone (its Lipschitz bound, the attention's product): lazy,
    # stated failed, but `exempt` from the unmet desiderata; the matrices compare their own updates' attained terms
    # (their input change's `PROPAGATION_ROWS` aside): covered, so unmet
    matrices, unread = {"W_q", "W_up", "W_down"}, {"act", "attn"}
    assert set(d.lazy()) >= matrices | unread and unread <= set(d.exempt) and not matrices & set(d.exempt)
    assert unmet["non_lazy"] == {t: c for t, c in d.lazy().items() if t not in d.exempt}
    assert _listed(d, "non-lazy tensor")[1] == set(d.lazy())
    members = {t.name for t in d._learning() if d.delta[t.name] is not None}
    # The exempt activation and attention fail on depth, yet on width alone their upper
    # changes reach their initial scale without an attained change.
    width = {"width": F(1)}
    mixed = {name for name in d.lazy() if not d._lazy_change(name, width)
             and d._lazy_change(name, width, attained=True)}
    assert unread <= mixed
    assert _listed(d, "non-lazy tensor")[0] == members
    opened = {p.at[0] for p in d.stated if p.family == "non-lazy tensor" and "open on width=1" in p.line}
    assert opened == mixed


@pytest.mark.parametrize("optimizer", [DUAL, ADAM], ids=["dual", "adam"])
def test_the_tied_uses_non_laziness_sets_the_tied_init(optimizer):
    """tied_roundtrip's W: the order's n^-1/2 init leaves its tied uses Wt and Wf open along width (their attained
    changes n^-1, n^-1/2 fall short). The full own terms can reach both inits. Making the
    witnesses suffice by lowering W to n^-1 is not necessary for the returned maximum."""
    off = derive_for(tied_roundtrip(), optimizer, OFF)
    assert off.params["W"].sigma == Mono.of(width=F(-1, 2)) and not off.lazy()
    assert {t: c for t in off.attained_compared if (c := off._lazy_change(t, attained=True))} == {
        "Wt": (Mono.of(width=-1),), "Wf": (Mono.of(width="-1/2"),)}
    d = derive_for(tied_roundtrip(), optimizer)
    assert not d.enforced and d.open_rays == {"width=1"} and not d.lazy() and not d.unmet()
    assert _same_rules(d, off) and parameterize(d, optimizer)["W"].init_std == Mono.of(width="-1/2")
    for tensor, init in (("Wt", Mono.of(width="-1/2")), ("Wf", ONE)):
        assert d.own[tensor] == d.forward[tensor] == init
        assert d.attained_own[tensor] == init + Mono.of(width="-1/2")
        assert any(p.name == solve.non_lazy_tensor(tensor).name and "unwitnessed own update on width=1" in p.line
                   for p in d.param_stated["W"])


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON])
def test_attention_logits_are_nondegenerate_through_the_aligned_score_gradient(optimizer, monkeypatch):
    """muP's vanishing initial logits have a Theta(1) change under the stated update alignment, driven by W_q / W_k's
    gradients, whose mean terms (`SCORE_GRADIENT_ROWS`) are attained under the alignment their rules state
    (`positivity.ALIGNED_MEAN_READINGS`, stated): the read is nondegenerate. With those rows upper_only the read rests on
    its vanishing init alone. The total update can still reach one; the rules are the order's either way."""
    d = derive_for(transformer(), optimizer)
    assert d.factors["scores0"] == Mono.of(width=-1) and d.forward["scores0"] == Mono.of(width=F(-1, 2))
    assert d.delta["scores0"] == Mono() and d.enforced == {} and d.unmet() == {}
    assert not {"W_q0", "W_k0", "W_q1", "W_k1"} & d.unattained_grads[0]
    assert {"gradient independence", "coefficient-gradient independence"} <= {s.name for s in d.stated}
    assert _same_rules(d, derive_for(transformer(), optimizer, OFF))
    for key in SCORE_GRADIENT_ROWS:
        assert attains_table()[key][0] == "conditional", key
        monkeypatch.setitem(positivity.ATTAINS, key, "upper_only: the mean term read without its alignment")
    d = derive_for(transformer(), optimizer)
    assert {"W_q0", "W_k0", "W_q1", "W_k1"} <= d.unattained_grads[0]
    assert not d.unmet()
    assert {(read.tensor, read.change is not None, scale, read.scale(d)) for read, scale in d.unwitnessed().items()} == {
        (name, False, d.forward[name], ONE) for name in ("scores0", "scores1")}
    assert {s.at[0] for s in d.stated if s.family == "nondegenerate read" and "unwitnessed" in s.line} == {
        "scores0", "scores1"}
    assert _same_rules(d, derive_for(transformer(), optimizer, OFF))


@pytest.mark.parametrize("gain", [ONE, Mono.of(width=-1, depth=-1)])
def test_a_partial_read_can_only_be_refuted_at_its_upper_bound(gain, monkeypatch):
    """The map's n^-1 init witnesses only gain/n. Its unit update passes through a Lipschitz bound, so the read
    might reach gain. At unit gain this is open; after division by nL even the upper bound cannot reach one."""
    g = Graph()
    x = g.linear(g.input("x", g.dim("in")), g.dim("n", width=1), "map")
    t = g.scale(g.act(x, "silu", "smooth"), gain, "scaled")
    g.loss(g.linear(g.act(t, "tanh", "read"), g.dim("out"), "out"))
    small = Mono.of(width=-1)
    d = derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",)), init={"map": small})
    read, = [r for r in d.reads if r.op == "read"]
    assert (d.params["map"].sigma, d.params["map"].mu) == (small, ONE)
    assert (read.attained_scale(d), read.scale(d)) == (small + gain, gain)
    premise = solve.nondegenerate_read(read.tensor, read.op, read.input_index, read.what)
    if gain == ONE:
        assert d.regimes()[read] == "unknown" and not d.unmet() and not d.enforced
        assert not desiderata_module.violates(d, d.assumptions, {"width": F(1)})
        stated, = [s for s in d.stated if s.name == premise.name]
        assert "unwitnessed" in stated.line and premise.name not in {n for n, _ in _decisions(d)}
        point = evaluate(g, d.scales, d.assumptions)
        assert stated in point.stated and not point.unmet() and not point.open_rays
    else:
        assert d.unmet()["nondegenerate"] == {read: gain}
        assert set(d.desiderata_conflicts) == {"width=1", "depth=1", "depth=1, width=1"}
        assert all(_decisions(d)[premise.name, label].outcome is Decision.FAILED
                   for label in d.desiderata_conflicts)
        conflict = d.desiderata_conflicts["width=1"].conflict
        assert d.desiderata_conflicts["width=1"].conditional
        assert "coverage not checked by the verified core" in d.unmet()["conflict"]["width=1"]
        assert "smooth changes by O(1) per step" in conflict.rows
        assert any("scaled" in item.why and "read" in item.why for item in conflict.desiderata)

    monkeypatch.setattr(core, "_LIB", None)
    with pytest.warns(solve.CoreUnavailableWarning):
        fallback = derive_for(g, ADAM, d.assumptions, init={"map": small})
    assert core.UNAVAILABLE in fallback.stated and _same_rules(d, fallback)
    # The numerical audit remains, but without a checked order no candidate shortfall is a decision.
    assert fallback.unmet() == {} and not fallback.enforced and not fallback.desiderata_conflicts
    assert _decisions(fallback) and all(o.outcome is Decision.UNDECIDED for o in _decisions(fallback).values())
    with pytest.warns(solve.CoreUnavailableWarning):
        point = evaluate(g, d.scales, d.assumptions)
    assert point.stated.count(core.UNAVAILABLE) == 1
    assert not point.degenerate() and _decisions(point) == _decisions(fallback)
    for result in (fallback, point):
        assert any(p.name == premise.name and "ray comparisons unverified" in p.line for p in result.stated)
        assert result.desiderata_at({"width": F(1)})[premise.name] == "undetermined"


def test_a_sufficient_restriction_cannot_lower_the_maximal_stable_init():
    """The extra stream permits a stronger whole-graph witness. That does not make
    a down projection smaller than its fan-in bound necessary."""
    g = moe_block(fixed_top=True).along({"width": F(1)}, axis="width")
    w = g.dim("w", width=1)
    stream = g.stream(g.input("x", w, encoding="dense"), "stream", depth=ONE)
    raw = g.scale(stream, Mono.of(width=1), "raw")
    gate = g.scale(g.mul(raw, g.linear(stream, w, "v"), "mix"), None, "gate2")
    out = g.residual(stream, gate, "res2", scale=Mono.of(width=-1))
    g.loss(g.linear(out, g.dim("o"), "readout"), CROSS_ENTROPY)
    d = derive_for(g, ADAM, Assumptions(held_selection=True, desiderata=("non_lazy",)))
    small = Mono.of(width="-1/2")
    rule = parameterize(d, ADAM)["W_down"]
    assert rule.init_std == d.params["W_down"].sigma == small
    assert not d.enforced and not d.unmet() and d.open_rays == {"width=1"}
    for tensor in ("W_down", "routed"):
        assert d.forward[tensor] == d.delta[tensor] == ONE and d.attained_delta[tensor] == small
        name = solve.non_lazy_tensor(tensor).name
        assert d.desiderata_at({"width": 1})[name] == "open"
        assert any(p.name == name and "open on width=1" in p.line and p in rule.assumes
                   for p in d.param_stated["W_down"])


def test_openings_name_each_comparison_and_its_verified_rays():
    d = derive_for(moe_block(), ADAM)
    for point in (d, evaluate(d.graph, d.scales, d.assumptions, d.factors)):
        name = solve.non_lazy_tensor("W_down").name
        statement, = [p for p in point.stated if p.name == name]
        assert point.desiderata_at({"width": 1})[name] == "open"
        assert "open on width=1" in statement.line and statement in point.param_stated["W_down"]
        assert "unwitnessed total change on width=1" in statement.line
        assert "unwitnessed own update on width=1" in statement.line
        for axis in ("experts", "granularity"):
            assert point.desiderata_at({axis: 1})[name] == "witnessed"
            assert any("witnessed under its premises" in reason and axis + "=1" in reason
                       for reason in statement.reasons)


def _crossing_read(g, axis, nonlinearity):
    u = g.input("u" + axis, g.dim("d" + axis), encoding="dense")
    n = g.dim("h" + axis) if nonlinearity else g.dim("h" + axis, width=1)
    x = g.linear(u, n, "X" + axis)
    y = g.linear(u, n, "Y" + axis)
    if nonlinearity:
        y = g.act(y, "silu", "smooth" + axis)
    first = g.scale(x, Mono.of(p=1, **{axis: -1}), "first" + axis)
    second = g.scale(y, Mono.of(p=-1), "second" + axis)
    z = g.act(g.add(first, second, "sum" + axis), "tanh", "read" + axis)
    g.loss(g.linear(z, g.dim("o" + axis), "out" + axis), CROSS_ENTROPY)


def test_an_off_diagonal_face_failure_is_bound_on_the_wire(monkeypatch):
    from tensor_engine import certificate, linting
    # Exercise completed atlases, independent of the default time-saving work budget.
    monkeypatch.setattr(solve, "PARAMETRIC_REGION_BUDGET", 2048)
    from tensor_engine.rulecheck_fields import token
    from tests.joint_router import joint_router
    g = joint_router()
    for axis in ("width", "experts"):
        _crossing_read(g, axis, True)
    a = Assumptions(propagation=Propagation(), desiderata=("nondegenerate",))
    d, emitted = certificate.emit(lambda: derive_for(g, ADAM, a, init={"Ywidth": Mono.of(width=-1)}))
    read, = [r for r in d.reads if r.op == "readwidth"]
    name = solve.nondegenerate_read(read.tensor, read.op, read.input_index, read.what).name
    assert len(d.face_readings.atlases) == 2
    assert d.desiderata_at({"width": 1})[name] == "open"
    assert d.desiderata_at({"width": 1, "p": 1})[name] == "witnessed"
    assert d.desiderata_at({"width": 2, "p": 1})[name] == "failed"
    ray = d.regimes()[read]
    assert ray and ray != "unknown" and ray["width"] > ray["p"] > 0
    assert d.desiderata_at(ray)[name] == "failed" and d.unmet()["nondegenerate"][read].at(ray) < 0
    assert any(o.name == name and o.ray == solve.ray_label(ray) and o.outcome is Decision.FAILED for o in d.decided)
    assert any("sumwidth" in f.reason and solve.ray_label(ray) in f.scaling for f in linting._vanishing(g, d))
    assert any(p.name == name and "open on width=1" in p.line for p in d.stated)
    # The wire uses primitive rates; the proposal can be a rational multiple.
    def direction(vector):
        pairs = (item.split(":") for item in untoken(vector).split(","))
        return solve.ray_label({a: F(q) for a, q in pairs})

    assert emitted
    for e in emitted:
        decision, = [line.split()[2] for line in e.text.splitlines() if line.startswith(f"decided {token(name)} ")]
        prefix, failures = untoken(decision).split(":", 1)
        assert prefix == "failed"
        assert solve.ray_label(ray) in {direction(vector) for vector in failures.split("|")}
    # Site-scoped disclosures on either face still cannot authorize fallback.
    other, = [r for r in d.reads if r.op == "readexperts"]
    pending = solve.nondegenerate_read(other.tensor, other.op, other.input_index, other.what).name
    assert any(p.name == pending and "joint coverage unchecked" in p.line for p in d.stated)
    for e in emitted:
        assert f"stated {token(pending)} {token(other.op)}" in e.text.splitlines()
        assert f"stated {token(pending)}" not in e.text.splitlines()
        assert f"stated {token(name)} {token(read.op)}" in e.text.splitlines()
        assert f"stated {token(name)}" not in e.text.splitlines()
        assert not any(line.startswith(f"stated {token(n)} on ") for line in e.text.splitlines() for n in (name, pending))


def test_open_read_owners_follow_the_actual_parameter_not_the_output_spelling():
    a = Assumptions(desiderata=("nondegenerate",))
    small = Mono.of(width=-1)
    for name in ("smooth", "otherName"):
        g = Graph()
        n = g.dim("n", width=1)
        h = g.act(g.linear(g.input("x", g.dim("in")), n, "map"), "silu", name)
        g.loss(g.linear(g.act(h, "tanh", "read"), g.dim("out"), "out"))
        g.loss(g.conv(g.input("data", n, encoding="dense"), g.dim("otherout"), g.dim("kernel"),
                      "independent", param_name="smooth"))
        d = derive_for(g, ADAM, a, init={"map": small})
        premise, = [s for s in d.stated if s.family == "nondegenerate read" and s.at == (name,)]
        rules = parameterize(d, ADAM)
        assert premise in rules["map"].assumes and premise not in rules["smooth"].assumes

    for name, identity in (("b", False), ("shift", False), ("shift", True)):
        g = Graph()
        x = g.linear(g.input("x", g.dim("in")), g.dim("n", width=1), "map")
        h = g.bias(g.act(x, "silu", "smooth"), name, param_name="b")
        if identity:
            h = g.scale(h, ONE, "identity")
        g.loss(g.linear(g.act(h, "tanh", "read"), g.dim("out"), "out"))
        d = derive_for(g, ADAM, a, init={"map": small})
        point = evaluate(g, {**d.scales, "b": replace(d.scales["b"], mu=small, grown=small)}, d.assumptions, d.factors)
        premise, = [s for s in point.stated if s.family == "nondegenerate read" and s.at == (h.name,)]
        assert point.desiderata_at({"width": 1})[premise.name] == "open"
        rules = parameterize(point, ADAM)
        assert premise in rules["b"].assumes and premise in rules["map"].assumes


def test_a_shared_owner_gets_one_batch_of_openings():
    class Written(dict):
        entries = 0

        def __setitem__(self, key, value):
            self.entries += len(value)
            super().__setitem__(key, value)

    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in")), g.dim("w", width=1), "A"), "silu", "smooth")
    for j in range(16):
        g.loss(g.act(g.scale(h, ONE, str(j)), "tanh", "sat" + str(j)), CROSS_ENTROPY)
    point = evaluate(g, {"A": ParamScales(Mono.of(width=-1), ONE)}, Assumptions(desiderata=("nondegenerate",)))
    copy = replace(point, stated=(), decided=(), param_stated=Written())
    solve._decide_desiderata(copy.graph, copy)
    expected = {solve.nondegenerate_read(str(i), "sat" + str(i), 0, "input").name for i in range(16)}
    assert {s.name for s in copy.param_stated["A"]} == expected
    assert all("open on width=1" in s.line for s in copy.param_stated["A"])
    verdicts = copy.desiderata_at({"width": F(1)})
    assert {name for name, outcome in verdicts.items() if outcome == "open"} == expected
    assert copy.param_stated.entries == len(expected)


def test_skipped_desiderata_qualify_the_stability_only_step(monkeypatch):
    from tensor_engine import export_rules
    from tensor_engine.model_zoo.models import dropout_mlp
    init = {"W_out": Mono.of(width="-1/2"), "W_h1": Mono.of(width="-1/2")}
    with monkeypatch.context() as patch:
        patch.setattr(core, "_LIB", None)
        with pytest.warns(solve.CoreUnavailableWarning):
            d = derive_for(dropout_mlp(p=0.2), ADAM, init=init)
        rules = parameterize(d, ADAM)
        assert not d.enforced and rules["W_out"].lr == Mono.of(width=-1)
        for rule in rules.values():
            assert core.UNAVAILABLE in rule.assumes and core.UNAVAILABLE in rule.qualified_by
        assert "stability-only" in core.UNAVAILABLE.statement and "desiderata unchecked" in core.UNAVAILABLE.statement
        table = export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})
        lr = table["parameters"]["W_out"]["entries"]["lr"]
        assert lr["status"] == "qualified" and core.UNAVAILABLE.name in lr["premises"]
    # The skipped comparisons really matter: this is not the enforceable non-lazy point.
    assert evaluate(d.graph, d.scales, d.assumptions, d.factors).lazy()


def test_a_stability_atlas_without_the_core_does_not_claim_a_desiderata_check(monkeypatch):
    g = Graph()
    _crossing_read(g, "width", False)
    monkeypatch.setattr(core, "_LIB", None)
    a = Assumptions(propagation=Propagation(), desiderata=("nondegenerate",))
    with pytest.warns(solve.CoreUnavailableWarning):
        d = derive_for(g, ADAM, a)
    assert d.coupled and core.UNAVAILABLE in d.stated
    assert all("stability-only" in v.reason and "desiderata unchecked" in v.reason for v in d.coupled.values())
    assert all(o.outcome is Decision.UNDECIDED for o in _decisions(d).values())


@pytest.fixture(scope="module")
def mixed_read_certificate():
    from tensor_engine import certificate

    g = Graph()
    x = g.linear(g.input("x", g.dim("in")), g.dim("n", width=1), "map")
    t = g.scale(g.act(x, "silu", "smooth"), Mono.of(depth=-1), "scaled")
    g.loss(g.linear(g.act(t, "tanh", "read"), g.dim("out"), "out"))
    small = Mono.of(width=-1)
    a = Assumptions(desiderata=("nondegenerate",))

    def run():
        return derive_for(g, ADAM, a, init={"map": small})

    d, emitted = certificate.emit(run)
    read, = [r for r in d.reads if r.op == "read"]
    name = solve.nondegenerate_read(read.tensor, read.op, read.input_index, read.what).name

    return g, a, small, run, d, emitted, read, name


@pytest.fixture(scope="module")
def width_wire(mixed_read_certificate):
    from tensor_engine.rulecheck_fields import token

    *_, emitted, _, name = mixed_read_certificate
    width, = (e for e in emitted if "axis width" in e.text.splitlines())
    return width, token(name)


def test_scoped_axis_cannot_alias_a_different_solve(width_wire):
    from tensor_engine import certificate
    from tensor_engine.rulecheck_fields import token

    width, key = width_wire
    # The old export of "width " used these two distinct spellings on the same wire.
    bad = token("width :1")
    failure = f"decided {key} " + token("failed:" + bad)
    lines = [failure if line.startswith(f"decided {key} ") else line for line in width.text.splitlines()]
    for original, axis in ((lines, "axis width "), (lines, "axis width"),
                           (width.text.splitlines(), "axis width "), (width.text.splitlines(), "axis  width")):
        edited = [axis if line == "axis width" else line for line in original]
        with pytest.raises(core.CoreError, match="invalid"):
            certificate.check([certificate.rebound(width, edited)])
    with pytest.raises(ValueError, match="axis"):
        certificate._projection("width%20=1")


@pytest.mark.parametrize("fault", ["malformed", "orphan", "overlap", "site", "unknown", "bad failure"])
def test_scopes_are_checked_even_when_unused(width_wire, fault):
    from tensor_engine import certificate
    from tensor_engine.rulecheck_fields import token

    width, key = width_wire
    ray = token("width:1")
    failed = token("failed:" + ray)
    extra = {
        "malformed": ["stated nonsense on %XX"],
        "orphan": [f"stated nonsense on {ray}"],
        "overlap": [f"stated nonsense on {ray}", f"decided nonsense {failed}"],
        "site": [f"stated {key} read"],
        "unknown": [f"stated nonsense on {token('depth:1')}", f"decided nonsense {failed}"],
        "bad failure": ["decided nonsense " + token("failed:%XX")],
    }[fault]
    with pytest.raises(core.CoreError, match="invalid member"):
        certificate.check([certificate.rebound(width, [*width.text.splitlines(), *extra])])


def test_a_partial_read_can_fail_and_still_be_open_on_another_ray(monkeypatch, mixed_read_certificate):
    """The gain L^-1 makes this read impossible on depth, but not width. A global FAILED
    verdict must not erase the width obligation or let the checker assume away the other rays."""
    from tensor_engine import certificate
    from tensor_engine.rulecheck_fields import token

    g, a, small, run, d, emitted, read, name = mixed_read_certificate

    def audit(point):
        assert (point.params["map"].sigma, point.params["map"].mu) == (small, ONE)
        assert (read.attained_scale(point), read.scale(point)) == (Mono.of(width=-1, depth=-1), Mono.of(depth=-1))
        failures = [item for item in point.decided if item.name == name]
        if core.available():
            assert point.desiderata_at({"width": F(1)})[name] == "open"
            assert point.desiderata_at({"depth": F(1)})[name] == "failed"
            assert point.desiderata_at({"depth": F(1), "width": F(2)})[name] == "failed"
            assert all(item.outcome == Decision.FAILED for item in failures)
            assert {item.ray for item in failures} == {"depth=1", "depth=1, width=1"}
        else:
            assert all(item.outcome is Decision.UNDECIDED for item in failures)
            assert {item.ray for item in failures} == {"depth=1", "depth=1, width=1", "width=1"}
            assert point.desiderata_at({"depth": F(1)})[name] == "undetermined"
        data = reach.assess(point, [], "mixed", {})
        assert {o["ray"] for o in data["decided"] if o["name"] == name} == {item.ray for item in failures}
        premise, = [item for item in point.stated if item.name == name]
        assert "width=1" in premise.line and "unwitnessed" in premise.line
        assert ("open on width=1" in premise.line) == core.available()
        if not core.available():
            assert "ray comparisons unverified" in premise.line and "open on " not in premise.line

    audit(d)
    audit(evaluate(g, d.scales, a))
    assert d.open_rays == {"width=1"} and set(d.desiderata_conflicts) == {"depth=1", "depth=1, width=1"}
    # All projections bind one record. Only width may use the premise; the joint solve
    # still carries the given init through the product pin, not a proof of the read.
    target = Var("mu", "map")
    permit = f"stated {token(name)} on {token('width:1')}"
    failed = f"decided {token(name)} " + token("failed:" + token("depth:1") + "|" + token("depth:1,width:1"))
    by_axis = {next(line for line in e.text.splitlines() if line.startswith("axis ")): (e, report)
               for e, report in zip(emitted, certificate.check(emitted), strict=True)}
    assert len(by_axis) == len(emitted)
    assert by_axis.keys() == {"axis width", "axis depth", "axis ray depth:1,width:1"}
    for axis, (e, report) in by_axis.items():
        assert name in report.stated
        assert e.text.splitlines().count(permit) == e.text.splitlines().count(failed) == 1
        if axis == "axis width":
            assert report.verdicts[target] == "certified" and report.values[target] == 0
            assert name in report.reads[target][1]
        else:
            assert f"{name} failed on this solve" in report.verdicts[target]
            assert report.blockers[target] == ("recipe row", False)
            assert target not in report.reads and target not in report.values
    joint, carried = by_axis["axis ray depth:1,width:1"]
    assert carried.justified[Var("sigma", "map")] == "product"
    assert carried.values[Var("sigma", "map")] == -1

    def change(e, old, new):
        return certificate.rebound(e, e.text.replace(old, new).splitlines())

    # Even a locally well-formed change to the common statement cannot be spliced into the chain.
    edited = change(joint, permit, f"stated {token(name)} on -")
    with pytest.raises(core.CoreError, match="different premise records"):
        certificate.check([edited if e is joint else e for e in emitted])

    width, certified = by_axis["axis width"]
    # The earlier read has a small exact init. It needs both its own statement and
    # the actual trained alternative (μ ≥ 0), not a Python discharge of the multiplier.
    earlier = next(r for r in d.reads if r.op == "smooth")
    trained = solve.nondegenerate_read(earlier.tensor, earlier.op, earlier.input_index, earlier.what).name
    assert trained in certified.reads[target][1]
    assert "multiplier scale bounds" in certified.verdicts[Var("mu", "out")]
    choice, = [line for line in width.text.splitlines() if line.startswith("disj ")]
    for line in (choice, f"stated {token(trained)}"):
        missed, = certificate.check([change(width, line, "")])
        assert "violates a row the recipe imposes (the nondegenerate read of map at smooth)" in missed.verdicts[target]

    # An empty permit or site-only disclosure may accompany a failure, but cannot license this step.
    for declaration in (f"stated {token(name)} on -", f"stated {token(name)} read", ""):
        rejected, = certificate.check([change(width, permit, declaration)])
        assert name in rejected.verdicts[target] and target not in rejected.values
    multi = [*width.text.splitlines(), "stated shared map", "stated shared smooth"]
    assert certificate.check([certificate.rebound(width, multi)])[0].verdicts[target] == "certified"

    decision = f"decided {token(name)} "
    for line, replacement in (
        (permit, f"stated {token(name)}"),
        (permit, permit.replace(token("width:1"), token("width:1,depth:1"))),
        (permit, permit + "|" + token("depth:1")), (permit, permit + "\n" + permit),
        (failed, ""), (failed, decision + "derived"), (failed, decision + "failed"),
        (failed, failed + "\n" + decision + "failed"), (failed, decision + token("failed:-")),
        (failed, failed + token("|" + token("width:2"))),
        (failed, failed + token("|" + token("depth:1,depth:2"))),
        (failed, failed + token("|" + token("depth:0"))),
    ):
        with pytest.raises(core.CoreError, match="invalid member"):
            certificate.check([change(width, line, replacement)])
    for invalid in ("axis width width:0", "axis width width:-1", "axis width width:2,width:1",
                    "axis depth\naxis width"):
        with pytest.raises(core.CoreError, match="invalid"):
            certificate.check([change(width, "axis width", invalid)])

    # An opening can be only on a proper face, not the axes or the equal-rate diagonal.
    # Plant min(n/L^2, L^2/n), which reaches one only for width:depth = 2:1, over a smaller init.
    tilt = Mono.of(width=1, depth=-2)
    unit_on_face = tilt.min(-tilt)
    face = replace(d, reads=(read,), decided=(), stated=(), param_stated={}, certificates=(),
                   forward={**d.forward, "scaled": unit_on_face + small}, delta={**d.delta, "scaled": unit_on_face})
    solve._decide_desiderata(g, face)
    assert face.desiderata_at({"depth": F(1), "width": F(2)})[name] == "open"
    assert any(p.name == name and "open on depth=1, width=2" in p.line for p in face.stated)
    with monkeypatch.context() as limited:
        limited.setattr(solve, "MAX_CASES", 0)
        capped = replace(face, stated=(), decided=(), issues=[])
        solve._decide_desiderata(g, capped)
        assert any(name in i and "ray search inconclusive" in i for i in capped.issues)
        assert any(p.name == name and "remains open" in p.line for p in capped.stated)
        assert capped.desiderata_at({"depth": F(1), "width": F(2)})[name] == "open"
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.warns(solve.CoreUnavailableWarning):
        fallback = run()
    audit(fallback)
    with pytest.warns(solve.CoreUnavailableWarning):
        audit(evaluate(g, fallback.scales, a))


def test_a_scale_only_axis_still_needs_its_own_premises():
    """Direct evaluation supplies depth only in the readout scale. Both earlier layers
    are short on width; on depth one is witnessed, the other only upper-bounded."""
    g = Graph()
    x = g.linear(g.input("x", g.dim("in")), g.dim("n", width=1), "map")
    g.loss(g.linear(g.act(x, "silu", "smooth"), g.dim("out"), "out"))
    step = Mono.of(width=-1)
    point = evaluate(g, {"map": ParamScales(ONE, step), "out": ParamScales(Mono.of(depth=-1, width=-1), step)},
                     Assumptions(desiderata=("non_lazy",)))
    assert not point.issues
    for tensor, outcome in (("map", "witnessed"), ("smooth", "open")):
        name = solve.non_lazy_tensor(tensor).name
        assert point.desiderata_at({"depth": F(1)})[name] == outcome
        assert point.desiderata_at({"width": F(1)})[name] == "failed"
        assert {o.ray for o in point.decided if o.name == name} == {"width=1", "depth=1, width=1"}
        premise, = [p for p in point.stated if p.name == name]
        assert outcome in premise.line and "depth=1" in premise.line


def test_noncancellation_owners_share_the_upstream_walk(monkeypatch):
    from tensor_engine import findings

    g = Graph()
    w = g.dim("w", width=1)
    h = g.linear(g.linear(g.input("x", g.dim("in")), w, "map"), w, "p")
    for i in range(8):
        h = g.scale(h, ONE, str(i))
    g.loss(g.linear(h, g.dim("out"), "out"))
    step = Mono.of(width=-1)
    point = evaluate(g, {"map": ParamScales(ONE, ONE), "p": ParamScales(step / 2, step),
                         "out": ParamScales(step, step)})
    uses = []
    actual = findings.nearest_params

    def track(graph, *names):
        uses.append(set(names))
        return actual(graph, *names)

    monkeypatch.setattr(findings, "nearest_params", track)
    copy = replace(point, stated=(), param_stated={})
    solve._state_uncancelled(copy.graph, copy, True)
    names = {"p", "out", *(str(i) for i in range(8))}
    assert uses == [names] and set(copy.param_stated) == {"p", "out"}
    assert all(any(p.name == UNCANCELLED and names <= set(p.at) for p in ps)
               for ps in copy.param_stated.values())


def test_a_last_iterate_gives_no_member_verdict():
    from tensor_engine.model_zoo.models import slow_stream
    g, scales = slow_stream(-5)
    g.loss(g.act(g.tensors["W_a"], "tanh", "sat"), CROSS_ENTROPY)
    diagnostic = evaluate(g, scales, unsettled=True)
    assert diagnostic.unsettled and not any("sat reads" in issue for issue in diagnostic.issues)
    for check in (diagnostic.degenerate, diagnostic.unwitnessed, diagnostic.regimes, diagnostic.lazy):
        with pytest.raises(solve.Unsettled):
            check()
    with pytest.raises(solve.Unsettled):
        diagnostic.desiderata_at({"width": F(1)})
    with pytest.raises(solve.Unsettled):
        diagnostic.unmet()

    from tensor_engine import linting
    from tensor_engine.sde import Undetermined
    rates = {"width": F(1)}
    refusal = diagnostic.ray_refusal(rates)
    assert isinstance(refusal, Undetermined)
    assert diagnostic.exponent_at("delta", "W_a", rates) == diagnostic.rules_along(rates) == refusal
    assert diagnostic.unsound_along(rates) == refusal
    diagnostic._structure()   # collect the read to pass to unwitnessed; it has no verdict
    with pytest.raises(solve.Unsettled):
        desiderata_module.violates(diagnostic, diagnostic.assumptions, rates)
    with pytest.raises(solve.Unsettled):
        desiderata_module.unwitnessed(next(r for r in diagnostic.reads if r.op == "sat"), diagnostic, rates)
    with pytest.raises(solve.Unsettled):
        linting._lazy(g, diagnostic)


def test_an_excluded_graph_discloses_the_missing_core_at_every_entry_point(monkeypatch):
    from tests.joint_router import EMPIRICAL_RAY, joint_router

    g = joint_router(free=True).along(EMPIRICAL_RAY)
    monkeypatch.setattr(core, "_LIB", None)
    for run in (lambda: solve.derive(g), lambda: derive_for(g, ADAM), lambda: evaluate(g, {})):
        with pytest.warns(solve.CoreUnavailableWarning):
            d = run()
        assert d.outside_domain is not None and d.stated.count(core.UNAVAILABLE) == 1
        with pytest.raises(DerivationError, match="outside the rule domain"):
            d.desiderata_at({"t": F(1)})


def test_only_admitted_rays_can_refute_a_member():
    """The router rules forbid width and experts growing together. At max(1/n, 1/E) there is
    no vanishing read in-domain. At max(1/n, 1/(Ez)) width and z can still refute it."""
    from tests.joint_router import EMPIRICAL_RAY, joint_router

    # Projecting onto the excluded ray gives no point at all. The free multiplier is
    # a refusal, not a scale from which to infer comparison axes.
    excluded = derive_for(joint_router(free=True).along(EMPIRICAL_RAY), ADAM)
    assert excluded.outside_domain is not None
    for check in (excluded.regimes, excluded.degenerate, excluded.unmet, excluded.unwitnessed, excluded.lazy,
                  lambda: excluded.lazy({"t": F(1)}), lambda: excluded.desiderata_at({"t": F(1)})):
        with pytest.raises(DerivationError, match="outside the rule domain"):
            check()

    a = Assumptions(desiderata=("nondegenerate",))
    tiny = Mono.of(z=F(-1, 10**9))
    for extra in (ONE, Mono.of(z=-1), tiny):
        g = joint_router()
        w = g.dim("w", width=1)
        v = g.dims["vocab"]
        other = g.input("other", v)
        x = g.scale(g.linear(other, w, "Wx"), Mono.of(width=-1), "x")
        y = g.scale(g.linear(other, w, "Wy"), Mono.of(experts=-1) + extra, "y")
        g.loss(g.linear(g.act(g.add(x, y, "sum"), "tanh", "sat"), v, "out"))
        if extra == tiny:
            # Exercise the exact diagnostic directly, independent of the coefficient LP's resolution.
            scales = dict(derive_for(joint_router(), ADAM, a).scales)
            scales["Wx"] = scales["Wy"] = ParamScales(ONE, ONE)
            scales["out"] = ParamScales(Mono.of(width=-1), Mono.of(width=-1))
            points = (evaluate(g, scales, a),)
        else:
            d = derive_for(g, ADAM, a)
            points = (d, evaluate(g, d.scales, d.assumptions, d.factors))
        for point in points:
            read, = [r for r in point.reads if r.op == "sat"]
            name = solve.nondegenerate_read(read.tensor, read.op, read.input_index, read.what).name
            if extra == tiny:
                assert read.scale(point).at({"width": F(1), "z": F(1)}) == F(-1, 10**9)
            with pytest.raises(DerivationError, match="outside the rule domain"):
                point.desiderata_at({"width": F(1), "experts": F(1)})
            with pytest.raises(DerivationError, match="outside the rule domain"):
                point.lazy({"width": F(1), "experts": F(1)})
            failed = {item.ray for item in point.decided if item.name == name and item.outcome is Decision.FAILED}
            assert all(label and "experts" not in label for label in failed)
            if extra == ONE:
                assert not failed and read not in point.degenerate() and point.regimes()[read] == "unknown"
                for axis in ("width", "experts"):
                    assert point.desiderata_at({axis: F(1)})[name] == "witnessed"
                assert not any("sat reads" in issue for issue in point.issues)
            else:
                assert "width=1, z=1" in failed
                ray = point.regimes()[read]
                assert ray and not point.ray_refusal(ray) and point.desiderata_at(ray)[name] == "failed"
                assert read in point.unmet()["nondegenerate"]


def test_admitted_axis_failure_survives_exhaustion_of_the_extra_ray_search(monkeypatch):
    from tests.joint_router import joint_router
    a = Assumptions(desiderata=("nondegenerate",))
    g = joint_router()
    scales = dict(derive_for(g, ADAM, a).scales)
    w, v = g.dim("w", width=1), g.dims["vocab"]
    other = g.input("other", v)
    x = g.scale(g.linear(other, w, "Wx"), Mono.of(width=-1, z="-1/4"), "x")
    y = g.scale(g.linear(other, w, "Wy"), Mono.of(experts=-1, z="-1/4"), "y")
    g.loss(g.linear(g.act(g.add(x, y, "sum"), "tanh", "sat"), v, "out"))
    scales["Wx"] = scales["Wy"] = ParamScales(ONE, ONE)
    scales["out"] = ParamScales(Mono.of(width=-1), Mono.of(width=-1))
    monkeypatch.setattr(solve, "MAX_CASES", 0)
    d = evaluate(g, scales, a)
    read, = [r for r in d.reads if r.op == "sat"]
    assert d.regimes()[read] == {"z": 1} and read in d.unmet()["nondegenerate"]
    assert desiderata_module.violates(d, a, {"z": 1}) == ("nondegenerate",)
    assert any(o.ray == "z=1" and o.outcome is Decision.FAILED and "at sat" in o.name for o in d.decided)


def test_member_on_a_certified_face_uses_the_returned_point():
    """Each position-dependent MLP gets its own joint solution. On positions-width the
    hidden step is n^-1/2, not n^-1: the possible unit change makes the read open."""
    from tests.joint_router import joint_router
    g = joint_router()
    g.positions = Mono.of(positions=1)
    init = {}
    for axis in ("width", "experts"):
        n = g.dim(axis, **{axis: 1})
        x = g.act(g.linear(g.input("x" + axis, g.dim("in" + axis)), n, "W_in" + axis), "relu")
        y = g.act(g.linear(x, n, "W_h" + axis), "silu", "smooth" + axis)
        g.loss(g.linear(g.act(y, "tanh", "read" + axis), g.dim("out" + axis), "out" + axis), CROSS_ENTROPY)
        init["W_h" + axis] = Mono.of(**{axis: -1})
    d = derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",)), init=init)
    rates = {"positions": F(1), "width": F(1)}
    assert d.scales["W_hwidth"].mu.at(rates) == -1
    assert d.exponent_at("mu", "W_hwidth", rates) == F(-1, 2)
    # A replay has no divisor-attainment table. Never substitute the product evidence.
    for tensor in ("embed", "tokens", "xwidth"):
        assert d.exponent_at("attained_forward", tensor, {"width": 1}) == 0
        assert "unavailable" in d.exponent_at("attained_forward", tensor, rates).reason
    assert d.exponent_at("delta", "smoothwidth", rates) == d.exponent_at("attained_delta", "W_hwidth", rates) == 0
    assert d.exponent_at("param", "W_hwidth", rates) == d.exponent_at("grad", "smoothwidth", rates) == F(-1, 2)
    read, = [r for r in d.reads if r.op == "readwidth"]
    name = solve.nondegenerate_read(read.tensor, read.op, read.input_index, read.what).name
    assert d.desiderata_at(rates)[name] == "open"
    assert not any(o.name == name and o.ray == solve.ray_label(rates) for o in d.decided)
    assert any(p.name == name and solve.ray_label(rates) in p.line for p in d.stated)
    assert read not in d.degenerate()
    assert not desiderata_module.violates(d, d.assumptions, rates)
    assert not d.unmet()
    missing = replace(d, face_readings=solve.FaceReadings((frozenset(rates),), (), lambda _: None))
    assert missing.desiderata_at(rates)[name] == "undetermined"
    assert "no certified joint point" in missing.exponent_at("delta", "smoothwidth", rates).reason
    # No adverse point has been proved for this read. Withhold unrestricted fallback
    # credit, without binding it as failed or omitting the disclosure.
    from tensor_engine import certificate
    from tensor_engine.rulecheck_fields import token
    lines = certificate._premise_lines(missing)
    assert f"stated {token(name)} {token(read.op)}" in lines and f"stated {token(name)}" not in lines
    assert name not in dict(certificate._decisions(missing, {}))

    def bad_certificate(_):
        raise solve.CertificateValidationError("planted face rejection")

    invalid = replace(d, face_readings=replace(missing.face_readings, _solve_point=bad_certificate))
    with pytest.raises(solve.CertificateValidationError, match="planted face rejection"):
        invalid.desiderata_at(rates)
    with pytest.raises(solve.CertificateValidationError, match="planted face rejection"):
        invalid.exponent_at("delta", "smoothwidth", rates)

    # A separate read is unit on each axis, vanishing on the admitted face itself.
    u = g.input("u", g.dim("inu"))
    w = g.dim("z", width=1)
    left = g.scale(g.linear(u, w, "Xa"), Mono.of(width=-1), "xa")
    right = g.scale(g.linear(u, w, "Ya"), Mono.of(positions=-1), "ya")
    total = g.add(left, right, "zsum")
    z = g.act(total, "tanh", "sat")
    g.loss(g.linear(z, g.dim("final"), "finalmap"), CROSS_ENTROPY)
    g.loss(g.linear(g.norm(total, "check", gain=False), g.dim("last"), "lastmap"), CROSS_ENTROPY)
    d = derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",)), init=init)
    joint, = [r for r in d.reads if r.op == "sat"]
    member = solve.nondegenerate_read(joint.tensor, joint.op, joint.input_index, joint.what).name
    assert d.desiderata_at(rates)[member] == "failed"
    assert desiderata_module.violates(d, d.assumptions, rates) == ("nondegenerate",)
    assert joint in d.unmet()["nondegenerate"] and read not in d.degenerate()
    assert d.regimes()[joint] == rates and any("sat reads" in issue for issue in d.issues)
    assert d.degenerate()[joint].at(rates) == d.unwitnessed()[joint].at(rates) == -1
    assert d.degenerate()[joint].at({axis: 2 * rate for axis, rate in rates.items()}) == -2
    for invalid in ({}, dict.fromkeys(rates, 0), dict.fromkeys(rates, 1.0)):
        with pytest.raises(DerivationError, match="reported ray"):
            d.degenerate()[joint].at(invalid)
    norm, = [r for r in d.reads if r.op == "check"]
    assert not norm.enforced and d.regimes()[norm] == rates and any("check reads" in issue for issue in d.issues)
    assert any(o.name == member and o.ray == solve.ray_label(rates) for o in d.decided)


def test_only_the_face_needs_the_read_change_not_to_cancel():
    from tests.joint_router import joint_router
    g = joint_router()
    g.positions = Mono.of(positions=1)
    init = {}
    for axis in ("width", "experts"):
        n = g.dim(axis, **{axis: 1})
        inputs = g.input("x" + axis, g.dim("in" + axis))
        x = g.act(g.linear(inputs, n, "W_in" + axis), "relu")
        h = g.linear(x, n, "W_h" + axis)
        z = g.scale(g.linear(inputs, n, "Z" + axis), Mono.of(positions="-1/2"), "z" + axis)
        u = g.act(g.linear(x, n, "U" + axis), "silu", "u" + axis)
        y = g.add(g.add(h, z, "hz" + axis), u, "smooth" + axis)
        g.loss(g.linear(g.act(y, "tanh", "read" + axis), g.dim("out" + axis), "out" + axis), CROSS_ENTROPY)
        init["W_h" + axis] = init["U" + axis] = Mono.of(**{axis: -1})
    d = derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",)), init=init)
    rates = {"positions": F(1), "width": F(1)}
    tensor = "smoothwidth"
    read, = [r for r in d.reads if r.op == "readwidth"]
    name = solve.nondegenerate_read(read.tensor, read.op, read.input_index, read.what).name
    assert d.attained_delta[tensor] == d.forward[tensor] == Mono.of(positions="-1/2").max(Mono.of(width="-1/2"))
    assert d.exponent_at("forward", tensor, rates) == F(-1, 2)
    assert d.exponent_at("attained_delta", tensor, rates) == d.exponent_at("unattained_delta", tensor, rates) == 0
    assert d.desiderata_at(rates)[name] == "witnessed"
    statement, = [s for s in d.stated if s.name == UNCANCELLED]
    assert tensor in statement.at and "smoothwidth: read by readwidth" in statement.reasons
    for owner in ("W_hwidth", "Zwidth", "Uwidth"):
        assert statement in d.param_stated[owner]


def test_an_excluded_only_shortage_does_not_name_an_open_ray():
    from tests.joint_router import joint_router
    g = joint_router()
    w = g.dim("w", width=1)
    v = g.dims["vocab"]
    a = g.input("other", v)
    x = g.scale(g.linear(a, w, "Wx"), Mono.of(width=-1), "x")
    y = g.scale(g.linear(a, w, "Wy"), Mono.of(experts=-1), "y")
    z = g.act(g.linear(a, w, "Wz"), "silu", "z")
    g.loss(g.linear(g.act(g.add(g.add(x, y, "sum"), z, "sum2"), "tanh", "sat"), v, "out"))
    d = derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",)), init={"Wz": Mono.of(width=-1)})
    read, = [r for r in d.reads if r.op == "sat"]
    name = solve.nondegenerate_read(read.tensor, read.op, read.input_index, read.what).name
    assert read.scale(d) == ONE and read.attained_scale(d) == Mono.of(width=-1).max(Mono.of(experts=-1))
    assert all(d.desiderata_at({axis: F(1)})[name] == "witnessed" for axis in ("width", "experts"))
    assert not d.unwitnessed() and not d.open_rays
    premise, = [p for p in d.stated if p.name == name]
    assert "open" not in premise.line


def test_ray_labels_distinguish_axes_from_joint_supports():
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("in")), g.dim("out"), "readout"))
    single, joint = {"a=1, b": F(1)}, {"a": F(1), "b": F(1)}
    d = evaluate(g, {"readout": ParamScales(Mono.of(a=-1, b=-1), Mono.from_dict({"a=1, b": -1}))})
    name = solve.non_lazy_tensor("readout").name
    assert d.desiderata_at(single)[name] == "failed" and d.desiderata_at(joint)[name] == "witnessed"
    assert solve.ray_label(single) != solve.ray_label(joint)
    unusual = desiderata_module.RayScale((("a=1, b", F(2)),), F(-1))
    assert "a%3D1%2C%20b=2" in str(unusual) and unusual.at(single) == F(-1, 2)
    failed = {o.ray for o in d.decided if o.name == name}
    assert solve.ray_label(single) in failed and solve.ray_label(joint) not in failed
    g.loss(g.act(g.tensors["readout"], "tanh", "sat"))
    read_point = evaluate(g, d.scales)
    read, = read_point.reads
    for invalid in ({}, {"a": 0}, {"a": -1}, {"unknown": 1}):
        for check in (d.desiderata_at, d.lazy, lambda w: d.exponent_at("forward", "readout", w),
                      lambda w: desiderata_module.violates(read_point, read_point.assumptions, w),
                      lambda w: desiderata_module.unwitnessed(read, read_point, w)):
            with pytest.raises(ValueError, match="nonzero nonnegative"):
                check(invalid)
    with pytest.raises(DerivationError, match="nonempty"):
        evaluate(g, {"readout": ParamScales(ONE, Mono.from_dict({"": -1}))})
    g = Graph()
    x = g.linear(g.input("x", g.dim("in")), g.dim("hidden", **{"": 1}), "W")
    g.loss(g.linear(g.act(x, "tanh", "read"), g.dim("o"), "out"))
    with pytest.raises(DerivationError, match="nonempty"):
        derive_for(g, ADAM)


def test_lint_groups_share_nearest_owners_on_a_fanout(monkeypatch):
    from tensor_engine import findings, linting

    g = Graph()
    n = 16
    w = g.dim("w", width=1)
    a, b = [g.linear(g.input(name + "_in", g.dim("input" + name), encoding="dense"), w, name)
            for name in ("A", "B")]
    u = g.add(g.act(a, "silu", "smooth"), b, "join")
    for j in range(n):
        u = g.scale(u, ONE, f"chain{j}")
    for j in range(n):
        g.loss(g.scale(u, Mono.of(width=-j-1), f"arm{j}"), CROSS_ENTROPY)
    d = evaluate(g, {"A": ParamScales(ONE, ONE), "B": ParamScales(ONE, Mono.of(width=-1))})
    visits = []
    actual = findings.of

    def track(op):
        visits.append(op)
        return actual(op)

    monkeypatch.setattr(findings, "of", track)
    groups = linting._lazy(g, d)
    arms = [f for f in groups if "arm" in f.reason]
    assert len(arms) == 2 * n and all(f.params == ("A", "B") for f in arms)
    assert len(visits) == 2   # one rescaling check per owner, not one per distinct shortage


def test_stream_write_owners_do_not_rewalk_the_update_prefix():
    g = Graph()
    w = g.dim("w", width=1)
    h = g.stream(g.input("x", w), "stream", depth=Mono.of(depth=1))
    writes = [f"W{i}" for i in range(32)]
    for name in writes:
        h = g.residual(h, g.linear(h, w, name), "res" + name, scale=Mono.of(depth=-1))
    with mock.patch.object(Graph, "stream_of", wraps=Graph.stream_of) as seen:
        assert solve._stream_writes(g, "stream") == writes
        assert solve._summed_streams(g) == {"stream"}
        assert seen.call_count <= len(g.ops)


def test_each_meeting_keeps_its_upstream_parameters_in_a_single_walk(monkeypatch):
    g = Graph()
    w = g.dim("w", width=1)
    x = g.linear(g.input("x", g.dim("in")), w, "embed")
    h = g.add(x, x, "sum")
    for i in range(8):
        h = g.scale(h, ONE, "s" + str(i))
    h = g.stream(h, "stream", depth=Mono.of(depth=1))
    g.loss(g.linear(g.residual(h, g.linear(h, w, "W"), "res", scale=Mono.of(depth=-1)), g.dim("o"), "out"))
    v = Mono.of(width=-1)
    d = evaluate(g, {"embed": ParamScales(ONE, ONE), "W": ParamScales(v / 2, v), "out": ParamScales(v, v)})
    assert set(d.met) == {"sum", *("s" + str(i) for i in range(8))}
    upstream, seen = Graph.upstream_ops, []

    def visit(inputs):
        for op in upstream(inputs):
            seen.append(op.output.name)
            yield op

    monkeypatch.setattr(Graph, "upstream_ops", staticmethod(visit))
    issues = solve._unresolved_meetings(d)
    assert len(set(seen)) == len(seen)
    assert len(issues) == len(d.met) and all(issue.params == ("embed",) for issue in issues)

    # Distinct meetings share a chain of two-input ops; measuring just the first graph walk
    # would miss repeated walks over a second representation of the very same prefix.
    g = Graph()
    w = g.dim("w", width=1)
    x = h = g.linear(g.input("x", w), w, "embed")
    z = g.scale(g.input("fixed", w), ONE, "fixed_view")
    for j in range(16):
        x = g.add(x, z, "plus" + str(j))
    met = {g.add(x, h, "sum" + str(j)).name: ("parameter embed",) for j in range(16)}
    again = replace(d, graph=g, met=met)
    with mock.patch.object(solve, "_meeting_step", wraps=solve._meeting_step) as walk:
        shared = solve._unresolved_meetings(again)
    assert [call.args[0] for call in walk.call_args_list] == g.ops
    assert len(shared) == len(met)
    assert all(issue.params == ("embed",) for issue in shared)

    # A long prefix with different owners must not be copied down each fan-out arm, not
    # even when each arm adds its own owner. Only the final union needs a materialized list.
    for extra in (False, True):
        size = 64
        g = Graph()
        w = g.dim("w", width=1)
        x = g.input("x", w)
        for i in range(size):
            x = g.linear(x, w, f"w{i:02}")
        arms = [g.linear(x, w, f"p{i:02}") if extra else g.scale(x, ONE, f"s{i:02}") for i in range(size)]
        result = arms[0]
        for j, arm in enumerate(arms[1:]):
            result = g.add(result, arm, f"add{j}")
        again = replace(d, graph=g, met={result.name: ("parameter w00",)})
        with mock.patch.object(solve, "_meeting_step", wraps=solve._meeting_step) as walk:
            issue, = solve._unresolved_meetings(again)
        assert issue.params == tuple(sorted(g.params))
        assert walk.call_count == len(g.ops)
        owners = walk.call_args.args[-1]
        assert len(owners.links) + len(owners.unions) < 10 * len(g.ops)


def test_an_uncapped_change_can_supply_a_necessary_alternative():
    """Moving the free scale off the contraction leaves an uncapped interior score. Its coherent change
    can grow as sqrt(n), offsetting the second n^-1/2 multiplier. The necessary LP cannot discard it."""
    def example(separate):
        g = Graph()
        w = g.dim("n", width=1)
        x = g.input("x", w, encoding="dense")
        q, k = (g.norm(g.linear(x, w, "W_" + c), c, gain=False, eps=0) for c in "qk")
        if separate:
            scores = g.contract(q, k, w, "scores", scale=Mono.of(width="-1/2"))
            gate = g.scale(scores, None, "gate")
        else:
            gate = g.contract(q, k, w, "gate", scale=None)
        y = g.attend(g.softmax(gate, "prob"), g.linear(x, w, "v"), "att")
        a = g.linear(x, w, "a")
        z = g.act(g.linear(y, w, "z"), "tanh", "sat")
        g.loss(g.linear(g.scale(g.mul(a, z, "prod"), Mono.of(width=1), "boost"), g.dim("out"), "out"))
        return g

    for separate in (False, True):
        g = example(separate)
        d = derive_for(g, ADAM)
        assert not d.desiderata_conflicts
        assert d.forward["gate"] == Mono.of(width="-1/2") and d.delta["gate"] == ONE
        if separate:
            assert d.delta["scores"] == Mono.of(width="1/2")
        # Transfer a power of n from a to z. Their product still fits n^-1, but now sat reads a unit input.
        scales = d.scales.copy()
        for name, shift in (("a", -1), ("z", 1)):
            scale, step = scales[name], Mono.of(width=shift)
            scales[name] = replace(scale, sigma=scale.sigma + step, mu=scale.mu + step, grown=scale.mu + step)
        alt = evaluate(g, scales, d.assumptions, d.factors)
        assert not alt.issues and not alt.unmet() and not alt.lazy()
        assert alt.forward["z"] == ONE and alt.forward["a"] == Mono.of(width=-1)


def test_an_uncapped_forward_still_compares_with_the_unit_capped_target():
    """Moving n from a free multiplier to its input makes raw's init n. Its change 1 still suffices:
    the target is min(init, 1). The saturated read can reach one by transferring a power from a to z."""
    def example(separate):
        g = Graph()
        w = g.dim("w", width=1)
        x = g.input("x", w, encoding="dense")
        s = g.stream(x, "stream", depth=ONE)
        raw = g.scale(s, Mono.of(width=1), "raw") if separate else s
        gate = g.scale(g.mul(raw, g.linear(s, w, "v"), "mix"), None, "gate")
        r = g.residual(s, gate, "res", scale=Mono.of(width=-1))
        a = g.linear(x, w, "a")
        z = g.act(g.linear(r, w, "z"), "tanh", "sat")
        g.loss(g.linear(g.scale(g.mul(a, z, "prod"), Mono.of(width=1), "boost"), g.dim("out"), "out"))
        return g

    plain, moved = (derive_for(example(separate), ADAM) for separate in (False, True))
    assert moved.forward["raw"] == Mono.of(width=1) and moved.delta["raw"] == ONE
    assert plain.scales == moved.scales and plain.factors["gate"] == moved.factors["gate"] + Mono.of(width=1)
    for d in (plain, moved):
        assert d.enforced == {"nondegenerate": ("width",)} and not d.unmet()
        assert d.forward["z"] == ONE and d.forward["a"] == Mono.of(width=-1)


def test_a_partial_read_at_settled_stream_pins_is_still_open():
    """The stream's change settles at n^-1, not the initial unit LP bound. Its view multiplied by
    n changes at 1. Neither the view nor the resulting stream pins rule out a unit SiLU change."""
    g = Graph()
    w = g.dim("w", width=1)
    x = g.input("x", w, encoding="dense")
    b = g.linear(g.input("b", g.dim("in")), w, "bmap")
    p = g.act(g.act(b, "silu", "smooth"), "tanh", "read")
    s = g.stream(x, "stream", depth=ONE)
    raw = g.scale(s, Mono.of(width=1), "raw")
    gate = g.scale(g.mul(raw, g.linear(s, w, "v"), "mix"), None, "gate")
    r = g.residual(s, gate, "res", scale=Mono.of(width=-1))
    g.loss(g.linear(g.add(r, p, "sum"), g.dim("out"), "out"))
    d = derive_for(g, ADAM, init={"bmap": Mono.of(width=-1)})
    assert d.delta["stream"] == Mono.of(width=-1) and d.delta["raw"] == ONE
    assert not d.unmet() and d.open_rays == {"width=1"}
    assert any(p.at == ("smooth",) and "unwitnessed" in p.line for p in d.stated)


def test_an_evaluation_preserves_the_carried_start_premise():
    from tests.test_identity_streams import stream_graph
    g = stream_graph("plain")
    d = derive_for(g, ADAM)
    point = evaluate(g, d.scales, d.assumptions, d.factors)
    assert point.carried_reads == d.carried_reads == {"pre": "stream"}
    for at in (d, point):
        assert any(p.name == UNCANCELLED and "pre: non-lazy, its stream stream's start change" in p.reasons
                   for p in at.param_stated["embed"])


def test_an_open_evaluation_retains_the_own_comparison():
    g = tied_roundtrip()
    order = derive_for(g, ADAM, OFF)
    point = evaluate(g, order.scales, factors=order.factors)
    assert not point.unmet() and not point.open_rays
    for name in ("Wt", "Wf"):
        assert point._lazy_change(name, attained=True)
        assert any(p.name == solve.non_lazy_tensor(name).name and "unwitnessed" in p.line for p in point.stated)


@pytest.mark.parametrize("scale", [ONE, Mono.of(depth=-1)])
def test_a_depth_suppressed_remainder_can_cancel_a_read_on_width(scale, monkeypatch):
    g = Graph()
    w = g.dim("n", width=1)
    x = g.input("x", w, encoding="dense")
    t = g.add(x, g.scale(g.linear(x, w, "embed"), Mono.of(depth=-1), "small"), "sum")
    h = g.linear(t, w, "hid")
    t = h if scale == ONE else g.scale(h, scale, "shrunk")
    g.loss(g.linear(g.act(t, "tanh", "read"), g.dim("out"), "out"))

    def check():
        d = solve.derive(g, Assumptions(desiderata=("nondegenerate",)), init={"hid": Mono.of(width="-3/2")})
        assert d.forward["hid"] == Mono.of(width=-1) and d.attained_delta["hid"] == ONE
        assert d.unattained_delta["hid"] == Mono.of(depth=-1)
        for point in (d, evaluate(g, d.scales, d.assumptions)):
            read, = solve._uncancelled_reads(point)
            assert read.tensor == t.name
            name = solve.nondegenerate_read(read.tensor, read.op, read.input_index, read.what).name
            assert any(s.name == UNCANCELLED and t.name in s.at for s in point.param_stated["hid"])
            if not core.available():
                assert point.desiderata_at({"width": F(1)})[name] == "undetermined"
                assert any(p.name == name and "unverified" in p.line for p in point.stated)
                continue
            assert point.desiderata_at({"width": F(1)})[name] == "witnessed"
            assert point.desiderata_at({"depth": F(1)})[name] == ("witnessed" if scale == ONE else "failed")
            if scale != ONE:
                assert any(p.name == name and "witnessed under its premises on width=1" in p.line for p in point.stated)

    check()
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.warns(solve.CoreUnavailableWarning):
        check()


def test_without_the_core_witness_search_cannot_promote_a_held_read_or_placement(monkeypatch):
    from tests.test_tied_head_gauge import shared_free
    prepared = shared_free(ONE)
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.warns(solve.CoreUnavailableWarning), pytest.raises(DerivationError, match="verified core unavailable"):
        derive_for(prepared, ADAM, init={"W_s": ONE})
    with pytest.warns(solve.CoreUnavailableWarning):
        d = derive_for(tied_roundtrip(), ADAM)
    # Without the verified ordering, the pure order stays at the fan-in init. No witness is asserted.
    assert core.UNAVAILABLE in d.stated and d.params["W"].sigma == Mono.of(width="-1/2")
    assert not d.enforced and not d.unmet()
    for name in ("Wt", "Wf"):
        assert any(p.name == solve.non_lazy_tensor(name).name and "unverified" in p.line for p in d.stated)
    g = tied_roundtrip()
    x, n = g.tensors["x"], g.dims["hidden"]
    total = g.add(g.linear(x, n, "W1"), g.linear(x, n, "W2"), "sum")
    g.loss(g.linear(g.norm(total, "norm", gain=False), g.dim("out"), "out"))
    with pytest.warns(solve.CoreUnavailableWarning):
        previous = derive_for(g, ADAM)
    assert previous.params["W"].sigma == Mono.of(width="-1/2")
    assert any(p.name == "previous-solve fixed point" for p in previous.stated)
    assert not any(o.name == "previous-solve fixed point" for o in previous.decided)
    assert not previous.held_maximal
    with pytest.warns(solve.CoreUnavailableWarning), pytest.raises(DerivationError, match="verified core unavailable"):
        derive_for(readout_into_stack(), ADAM)
    for scale in (None, ONE):
        with pytest.raises(ValueError, match="keys are restricted upstream .*verified core unavailable"):
            shared_free(scale)


def test_partial_reads_through_user_gates_and_scale_respellings():
    """Each gate is linear to leading order at zero, with nonzero slope. It cannot witness the missing
    change of its SiLU input. Unit features with coherent updates give the fixed-fan-out readout n^-1 init and step."""
    def graph(make):
        g = Graph()
        x = g.linear(g.input("x", g.dim("in")), g.dim("n", width=1), "map")
        h = g.act(x, "silu", "smooth")
        port = terms.Input((terms.B, terms.P, *terms.features(h.dims)), 0)
        z = (g.scale(h, ONE, "gate", base_factor=.25) if make is None else
             g.define(terms.Defn(make(port)), (h,), "gate"))
        g.loss(g.linear(g.act(z, "tanh", "read"), g.dim("out"), "out"))
        return g

    small = Mono.of(width=-1)
    assumptions = Assumptions(desiderata=("nondegenerate",))
    canonical = derive_for(graph(None), ADAM, assumptions, init={"map": small})
    for gate in (lambda x: co("mul", x, co("sigmoid", co("add", c(.125), co("mul", x, c(1.5))))),
                 lambda x: co("mul", x, co("rsqrt", co("add", c(3), co("sq", x)))),
                 lambda x: co("mul", x, co("rsqrt", co("add", c(3), co("sq", co("tanh", x))))),
                 lambda x: co("mul", c(.25), x), lambda x: co("mul", x, c(.25)), lambda x: co("div", x, c(4))):
        d = derive_for(graph(gate), ADAM, assumptions, init={"map": small})
        assert d.scales == canonical.scales and d.factors == canonical.factors
        read, = [r for r in d.reads if r.op == "read"]
        assert d.params["map"].mu == ONE and d.params["out"].sigma == d.params["out"].mu == small
        assert (read.attained_scale(d), read.scale(d)) == (small, ONE)
        assert not d.unmet() and d.regimes()[read] == "unknown"
    with pytest.raises(DerivationError, match="need a coordinatewise value, finite-change and adjoint claim"):
        graph(lambda x: co("div", x, co("add", c(2), co("mul", co("abs", x), co("sq", co("tanh", x))))))
    with pytest.raises(DerivationError, match="missing unit scalar chart certificate"):
        graph(lambda x: co("mul", x, co("exp", co("neg", co("sq", x)))))


def test_an_inherited_change_cannot_witness_a_missing_own_update(monkeypatch):
    """The stream propagates a unit change through W even when W's own update is upper-only."""
    g = Graph()
    width = g.dim("w", width=1)
    h = g.stream(g.input("tokens", width, encoding="dense"), "stream", depth=ONE)
    g.loss(g.linear(g.residual(h, g.linear(h, width, "W"), "res"), g.dim("out"), "out"))
    for i in (0, 1):
        key = ("linear", "delta", "sign_update_coherence", i, "factor+gain+mu+x0")
        assert attains_table()[key][0] == "conditional"
        monkeypatch.setitem(positivity.ATTAINS, key, "upper_only: no own witness")
    d = derive_for(g, ADAM)
    assert d.own["W"] == d.attained_delta["W"] == ONE and d.attained_own["W"] is None
    assert "W" in d.exempt and not d.unmet()
    assert d.unattained_delta["W"] == ONE
    for premises in (d.stated, d.param_stated["W"]):
        assert any(p.name == UNCANCELLED and "W" in p.at for p in premises)
    statement, = [s for s in d.stated if s.name == "non-lazy tensor at W"]
    assert "unwitnessed own update" in statement.line and "unwitnessed total change" not in statement.line
    from tensor_engine import linting
    own, = [f for f in linting._lazy(g, d) if "W" in f.params and "own" in f.reason]
    assert own.kind == "undetermined" and own.scaling == "no attained change per step"


def test_a_block_budget_does_not_witness_the_whole_change():
    from tensor_engine import linting
    from tensor_engine.primitives.stream_map import conformance_graph
    d = derive_for(conformance_graph(weights=True), ADAM)
    gap, = [f for f in linting._lazy(d.graph, d) if "attained total change" in f.reason and "ln1" in f.reason]
    assert gap.kind == "undetermined" and gap.scaling == "attained change L^-1 per step"
    assert {"ln1", "ln2"} <= set(gap.params)
    for name in ("ln1", "ln2", "b1", "b2"):
        assert name in gap.reason and d.forward[name] == d.delta[name] == ONE
        assert d.attained_delta[name] == d.attained_own[name] == -d._own_budget(name) == Mono.of(depth=-1)
        assert not d._lazy_change(name) and d._lazy_change(name, attained=True) == (Mono.of(depth=-1),)
        statement, = [p for p in d.stated if p.name == solve.non_lazy_tensor(name).name]
        assert "total change" in statement.statement and "own update" in statement.statement
        assert "unwitnessed total change" in statement.line and "unwitnessed own update" not in statement.line
        assert name in d.uncancelled_non_lazy()
    # Additive biases are owned by the nearest scaling parameters, the two norm gains.
    for gain, bias in (("ln1", "b1"), ("ln2", "b2")):
        assert any(p.name == UNCANCELLED and {gain, bias} <= set(p.at) for p in d.param_stated[gain])
    # A larger inherited change protects only the total, not a tie at the smaller own scale.
    same = Mono.of(depth=-1)
    tied = replace(d, attained_delta={**d.attained_delta, "ln1": ONE},
                   unattained_delta={**d.unattained_delta, "ln1": same})
    assert solve.uncancelled(tied.attained_delta["ln1"], tied.unattained_delta["ln1"])
    assert "ln1" in tied.uncancelled_non_lazy()
    below = replace(tied, unattained_delta={**tied.unattained_delta, "ln1": same * 2})
    # The smaller depth power still ties both witnesses along width alone.
    assert below.unattained_delta["ln1"].get("width") == below.attained_own["ln1"].get("width")
    assert "ln1" in below.uncancelled_non_lazy()
    absent = replace(tied, unattained_delta={**tied.unattained_delta, "ln1": None})
    assert "ln1" not in absent.uncancelled_non_lazy()


def test_a_gain_is_projected_with_the_read_on_a_joint_ray():
    """Key entries scale as width^-1/2, but the erased key's length stays unit, including on the diagonal."""
    g = Graph()
    d, heads = g.dim("d", width=1), g.dim("heads")
    dk, dv = (g.dim(name, width=1) for name in ("dk", "dv"))
    h = g.norm(g.linear(g.input("x", g.dim("in", features=1), encoding="dense"), d, "W_in"), "h")
    q, k = (g.norm(g.linear(h, (heads, dk), "W_" + label), label, gain=False, over=(dk,), kind="l2")
            for label in ("q", "k"))
    v = g.linear(h, (heads, dv), "W_v")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads, dk), "W_decay"), "bounded_decay", "decay")
    o = g.delta_rule(q, k, v, decay, beta, "o")
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    result = derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",)))
    read, = [r for r in result.reads if r.what == "key length"]
    assert read.gain == Mono.of(width="1/2") and result.trained("k") == -read.gain
    assert not result.unmet() and not result.open_rays


def test_a_fresh_evaluation_initializes_the_non_lazy_comparison():
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("in", width=1), encoding="dense"), g.dim("out"), "W"))
    a = solve.resolve_assumptions(g, Assumptions(desiderata=("non_lazy",)))
    point = solve.evaluate_resolved(g, {"W": ParamScales(Mono.of(width="-1/2"), Mono.of(width=-2))}, a, {})
    assert not replace(point).unwitnessed()
    assert desiderata_module.violates(point, a, {"width": F(1)}) == ("non_lazy",)
    assert point.lazy() == {"W": Mono.of(width=-1)}


def test_an_open_read_is_premised_not_violated():
    """A read the softmax may partly absorb (`Read.change_open`) at muP's 1/d: its init n^-1/2, its change Theta(1).
    It is stated (`nondegenerate_read`), and neither `unmet` nor the solver's check reports it."""
    from tests.plants.desiderata import open_scores
    d = derive_for(open_scores(), ADAM)
    read = next(r for r in d.reads if r.tensor == "scores")
    assert d.factors["scores"] == Mono.of(width=-1) and d.forward["scores"] == Mono.of(width=F(-1, 2))
    assert read.change_open and d.regimes()[read] == "unknown"
    assert "scores (read by probs)" in _listed(d, "nondegenerate read")[0]
    assert d.unmet() == {} and not desiderata_module.unwitnessed(read, d, {"width": Fraction(1)})
    shut = replace(read, change_open=False)         # its witness fails, not the upper comparison
    assert desiderata_module.unwitnessed(shut, d, {"width": Fraction(1)})
    with mock.patch.object(d, "reads", [shut]):
        assert set(d.unwitnessed()) == {shut} and not d.unmet()


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON])
def test_logits_unit_at_init_make_the_stream_into_attention_lazy(optimizer):
    """Why nondegeneracy is not asked at init (documents the conflict; the rule under test is `require_unit`): scores
    required Theta(1) at init (multiplier n^-1/2) leave the stream gradient's query / key path at n^-1/2, so the
    lexicographic maximum makes the embedding and the attention norm lazy with W_q, W_k, not only q and k. Measured:
    `experiments/attention_desiderata.py`, condition B. W_q and W_k read their input's change through
    `PROPAGATION_SPLIT`'s upper_only terms (`PROPAGATION_ROWS`), but their own updates' terms are attained, so the
    desideratum covers them (not `exempt`): lazy, stated failed and unmet."""
    d = derive_for(unit(lambda: attention_graph(scale_heads=False), "scores")(), optimizer)
    half = Mono.of(width=F(-1, 2))
    assert d.forward["scores"] == Mono() and d.factors["scores"] == half
    assert all(attains_table()[key][0] == "upper_only" for key in PROPAGATION_ROWS)
    lazy = {t: half for t in ("embed", "ln_attn", "W_q", "W_k")}
    assert d.lazy() == lazy and not {"W_q", "W_k"} & set(d.exempt)
    unmet = d.unmet()
    assert set(unmet.pop("conflict")) == {"width=1"}
    assert unmet == {"non_lazy": lazy}
    assert _listed(d, "non-lazy tensor")[1] == {"embed", "ln_attn", "W_q", "W_k"}
    assert d.params["embed"].mu == half and d.params["ln_attn"].mu == half


def test_enforcement_changes_a_derivation_the_order_made_lazy_where_the_desiderata_can_be_met():
    """A dropout MLP with an SP-style init pinned (every matrix at 1 / sqrt(fan_in)): the pure order leaves every hidden
    layer lazy (their change falls like width^-1/2: the kernel regime); the solver finds a point where nothing is lazy
    (larger learning rates) and keeps it because it satisfies the desiderata exactly."""
    from tensor_engine.model_zoo.models import dropout_mlp
    sp = {"W_out": Mono.of(width=F(-1, 2)), "W_h1": Mono.of(width=F(-1, 2))}
    on, off = derive_for(dropout_mlp(p=0.2), ADAM, init=sp), derive_for(dropout_mlp(p=0.2), ADAM, OFF, init=sp)
    assert set(off.lazy()) >= {"W_in", "h0", "W_h1", "h1"} and on.lazy() == {}
    assert on.enforced == {"non_lazy": ("width",)}
    assert on.issues == [] and on.params["W_out"].mu == Mono.of(width=F(-1, 2)) and off.params["W_out"].mu == Mono.of(width=-1)


class _Merge(nn.Module):
    """``x + merge(cat([x, relu(side(x))]))``, or (``summed``) the merge's two column blocks as two maps added."""

    def __init__(self, d, summed):
        super().__init__()
        self.summed, self.side = summed, nn.Linear(d, d)
        if summed:
            self.merge_x, self.merge_side = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        else:
            self.merge = nn.Linear(2 * d, d, bias=False)

    def forward(self, x):
        side = torch.relu(self.side(x))
        return x + (self.merge_x(x) + self.merge_side(side) if self.summed else self.merge(torch.cat([x, side], -1)))


class _Patches(nn.Module):
    """Image patches (a biased strided conv) as tokens, the merge blocks, the tokens' mean read out."""

    def __init__(self, width, depth, summed):
        super().__init__()
        self.stem = nn.Module()
        self.stem.embed = nn.Conv2d(3, width, 2, stride=2)
        self.blocks = nn.ModuleList(_Merge(width, summed) for _ in range(depth))
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        x = self.stem.embed(x).flatten(2).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        return self.head(x.mean(1))


def test_a_parameterless_ops_change_through_grown_maps_counts_toward_its_non_laziness():
    """The non-lazy desideratum on a parameterless op (the head's token mean) reads all its inherited change, through
    grown maps too (`Derivation.lazy`'s total). The merge written as two added maps, whose x map the order leaves lazy
    along depth, then gets the concatenated writing's stem rules, not a stream start shrunk to the stream's init-map
    change (L^-1/2, whose stem bias rule the sampled-rule certificate check refused)."""
    def rules(summed):
        traced = trace(lambda width, depth: _Patches(width, depth, summed), lambda m: (torch.randn(4, 3, 8, 8),),
                       None, {"x": "BCHW"}, axes={"width": (8, 16), "depth": (1, 2)})
        return parameterize(derive_for(traced.graph, ADAM), ADAM)

    concatenated, summed = rules(False), rules(True)
    for name in ("stem.embed.weight", "stem.embed.bias"):
        assert (summed[name].init_std, summed[name].multiplier, summed[name].lr) == (
            concatenated[name].init_std, concatenated[name].multiplier, concatenated[name].lr)
    assert (summed["stem.embed.weight"].init_std.get("depth"), summed["stem.embed.bias"].lr.get("depth")) == (0, 0)


def test_pruning_drops_only_what_changes_no_feasible_point():
    """An alternative another one implies (b <= a everywhere), a desideratum some alternative of which always holds (an
    upper-bound variable, <= 1 by its row, plus a constant <= 1) and a desideratum another implies are dropped."""
    from tensor_engine.solve import _pruned
    mu, sigma, change = (Affine.var(Var(k, "p")) for k in ("mu", "sigma", "Dshared"))
    weaker = mu - Mono.of(width=1)                      # mu <= n: implied by mu <= 1
    first = witnessed("non_lazy", (mu, weaker, sigma), "first")
    always = witnessed("non_lazy", (sigma, change - Mono.of(width=1)), "always")
    implied = witnessed("non_lazy", (weaker, sigma, mu + sigma), "implied by first")
    pruning = _pruned([first, always, implied])
    assert pruning.after == (witnessed("non_lazy", (weaker, sigma), "first"),)
    assert [step.kind for step in pruning.steps] == ["alternative", "always", "desideratum"]


def test_pruning_steps_are_the_alternative_always_and_implied_removals():
    from tensor_engine.solve import _pruned
    mu, sigma, change = (Affine.var(Var(k, "p")) for k in ("mu", "sigma", "Dshared"))
    weaker = mu - Mono.of(width=1)
    items = [witnessed("non_lazy", (mu, weaker, sigma), "first"),
             witnessed("non_lazy", (sigma, change - Mono.of(width=1)), "always"),
             witnessed("non_lazy", (weaker, sigma, mu + sigma), "implied by first"),
             witnessed("non_lazy", (mu, sigma), "mixed"), witnessed("non_lazy", (sigma, mu), "mixed")]
    kinds = ["alternative", "always", "desideratum", "desideratum", "desideratum"]
    assert [step.kind for step in _pruned(items).steps] == kinds


def test_duplicate_pruning_is_an_ordered_replay_of_single_removals():
    """Adjacent and interleaved duplicates are each removed by one indexed rewrite."""
    from tensor_engine.solve import _pruned
    mu, sigma = (Affine.var(Var(k, "p")) for k in ("mu", "sigma"))
    alternatives = (mu, mu, mu, sigma, mu, sigma)
    item = witnessed("non_lazy", alternatives, "duplicates")
    pruning = _pruned([item])
    expected = (
        (mu, mu, sigma, mu, sigma),
        (mu, sigma, mu, sigma),
        (mu, sigma, sigma),
        (mu, sigma),
    )
    state = list(pruning.before)
    for step, remaining in zip(pruning.steps, expected, strict=True):
        assert step.kind == "duplicate"
        assert step.position == 0
        assert step.source == state[step.position]
        assert step.target == replace(step.source, alternatives=remaining)
        assert step.target != step.source
        state[step.position] = step.target
    assert tuple(state) == pruning.after == (replace(item, alternatives=(mu, sigma)),)


def test_a_case_split_abandoned_at_its_limit_keeps_the_order_and_says_so(monkeypatch):
    """A search stopped at its case limit proves nothing: the order's (certified) solution is kept, the abandoned axis
    is reported, and nothing is certified for the search (certifying it would rebuild the same over-limit tree)."""
    from tensor_engine import desiderata
    from tensor_engine.model_zoo.models import dropout_mlp
    monkeypatch.setattr(desiderata, "MAX_CASES", 0)
    sp = {"W_out": Mono.of(width=F(-1, 2)), "W_h1": Mono.of(width=F(-1, 2))}
    d = derive_for(dropout_mlp(p=0.2), ADAM, init=sp)
    assert d.enforced == {} and set(d.lazy()) >= {"W_in", "h0", "W_h1", "h1"}
    assert d.unmet()["coupled"]["width=1"].startswith("order solution kept: the case split over the desiderata")


def test_an_enforced_axis_failing_the_exact_check_keeps_the_order_and_says_so(monkeypatch):
    """An enforced maximum (over a relaxation) that the exact check rejects falls back to the order, reported per
    axis with the desiderata it still violates."""
    from tensor_engine.model_zoo.models import dropout_mlp
    monkeypatch.setattr(solve, "_violates", lambda *args: ("non_lazy",))
    sp = {"W_out": Mono.of(width=F(-1, 2)), "W_h1": Mono.of(width=F(-1, 2))}
    d = derive_for(dropout_mlp(p=0.2), ADAM, init=sp)
    assert d.enforced == {} and "conflict" not in d.unmet()
    assert d.unmet()["coupled"] == {"width=1": "order solution kept: the enforced solution still violates non_lazy "
                                               "(the desiderata are not shown unattainable)"}


def test_an_unbounded_desiderata_solve_is_not_reported_as_infeasible(monkeypatch):
    from tensor_engine.model_zoo.models import dropout_mlp
    graph = dropout_mlp(p=0.2)
    init = {"W_out": Mono.of(width=F(-1, 2)), "W_h1": Mono.of(width=F(-1, 2))}
    real = solve._solve_axis

    def unbounded(*args, **kwargs):
        desiderata = args[5] if len(args) > 5 else kwargs.get("desiderata", ())
        if any(item.family in DESIDERATA for item in desiderata):
            raise solve.Unbounded("test objective has a feasible unbounded ray")
        return real(*args, **kwargs)

    monkeypatch.setattr(solve, "_solve_axis", unbounded)
    derived = derive_for(graph, ADAM, init=init)

    assert "conflict" not in derived.unmet()
    assert derived.issues == []
    assert set(derived.lazy()) >= {"W_in", "h0", "W_h1", "h1"}
    assert derived.unmet()["coupled"]["width=1"] == (
        "order solution kept: test objective has a feasible unbounded ray "
        "(the desiderata are not shown unattainable)"
    )


@copied
def _half_depth(stream="normalized", qk_norm=True):
    """One clean Adam solve for the conflict, structural and renaming checks, each reading a private copy."""
    graph = deep_transformer(stream=stream, qk_norm=qk_norm, branch_scale=Mono.of(depth=F(-1, 2)))
    return graph, derive_for(graph, ADAM)


def test_normalized_half_depth_attention_reports_the_forced_tradeoff():
    graph, derived = _half_depth()
    # q_norm c, k_norm / c is exact: their exchange is split equally (the order once gave q_norm 1, k_norm L^-1/2)
    assert derived.params["q_norm"].sigma == derived.params["k_norm"].sigma == Mono.of(depth=F(-1, 4))
    assert derived.forward["scores"] == Mono.of(depth=F(-1, 2))
    rules = parameterize(derived, ADAM)
    assert [(derived.params[name].mu, rules[name].eps) for name in ("W_q", "W_k")] == [
        (Mono.of(width=-1), Mono.of(depth=-1, width=-1)),
        (Mono.of(width=-1), Mono.of(depth=-1, width=-1)),
    ]
    assert any(issue.startswith("degenerate: softmax probs reads its input scores") for issue in derived.issues)
    # The midpoint excludes the scores' *init* witness (checked below), not all their changes. Even allowing
    # those, non-lazy unit probabilities would produce L coherent writes at L^-1/2: a genuine conflict.
    every_case = ("no stable parameterization exists: every case of the stability and desiderata constraints is "
                  "infeasible; conflicting ")
    chain = ("rows: term of F[embed_norm]; term of F[stream]; stream stream's grown-map change is O(1) per step; "
             "term of F[W_v]; term of Dshared[probs]; term of Dshared[attn]; term of Dshared[merge]; "
             "term of Dlocal[W_o]; term of Dlocal[res_attn_norm]; grown-map change of stream stream, "
             "with desiderata: saturated change of res_attn_norm; ")
    imposed = "residual op 'res_attn' has imposed scale on input 1 (parameter 'step_attn')"
    update = "probs's own change is not below its init scale"
    assert set(derived.unmet()["conflict"]) == {"depth=1", "depth=1, width=1"}
    assert derived.unmet()["conflict"]["depth=1, width=1"] == (
        f"{CONFLICT} ({every_case}{chain}{update}, under the pinned values of sigma[step_attn])")
    assert derived.unmet()["conflict"]["depth=1"] == str(derived.desiderata_conflicts["depth=1"]) == (
        f"{CONFLICT} ({every_case}{chain}{imposed}; {update})")
    recorded = derived.desiderata_conflicts["depth=1"].conflict
    assert {item.why for item in recorded.desiderata} == {"saturated change of res_attn_norm", imposed, update}
    assert "grown-map change of stream stream" in recorded.rows
    assert "W_v" in derived.exempt
    assert not any(CONFLICT in issue for issue in derived.issues)

    depth = next(c for c in derived.certificates if c.label == "depth" and c.point)
    q_sigma, k_sigma = (depth.names.index(f"sigma[{name}_norm]") for name in "qk")
    q_mu, k_mu = (depth.names.index(f"mu[{name}_norm]") for name in "qk")
    assert [depth.point[i] for i in (q_sigma, q_mu, k_sigma, k_mu)] == [F(-1, 4)] * 4     # the exchange's midpoint
    assert [depth.objectives.index(i) for i in (q_sigma, q_mu, k_sigma, k_mu)] == [8, 9, 10, 11]

    trials = [c for c in derived.certificates if c.label == "depth" and not c.point]
    rejected, = [c for c in trials if c.objectives]
    assert verify_certificate(rejected) == []
    leaves = list(_search_leaves(rejected.tree))
    assert any(NORMALIZED_DECISIVE <= {leaf.whys[row] for row in leaf.infeasible} for leaf in leaves)
    # A second, feasibility-only search includes the upper change alternatives, not only the scores' init.
    necessary, = [c for c in trials if not c.objectives]
    assert verify_certificate(necessary) == []
    read = "scores is Theta(1) in training (read by probs)"
    alts = necessary.disjunctions[necessary.disjunction_whys.index(read)]
    # Init and, in each channel, dq*k, q*dk and dq*dk. Each includes the multiplier.
    wanted = {frozenset(("alpha[scores]", q, k))
              for channel in ("Dshared", "Dprop", "Dprop_grown")
              for q in ("sigma[q_norm]", f"{channel}[q_norm]")
              for k in ("sigma[k_norm]", f"{channel}[k_norm]")}
    assert {frozenset(necessary.names[i] for i in row) for row, _ in alts} == wanted
    assert all(set(row.values()) == {-1} and bound == 0 for row, bound in alts)
    leaves = list(_search_leaves(necessary.tree))
    assert all(leaf.infeasible for leaf in leaves)
    assert any(update in {leaf.whys[row] for row in leaf.infeasible} for leaf in leaves)

    unit_gains = derive_for(graph, ADAM, init={"q_norm": Mono.of(), "k_norm": Mono.of()})
    assert unit_gains.forward["scores"] == Mono.of()
    # now the scores' non-laziness, through the unit gains (q_norm's own row reads its update, whose gradient is only an
    # upper bound: no witnessed term, no row)
    assert "q_norm" in unit_gains.unattained_grads[0]
    assert unit_gains.unmet()["conflict"]["depth=1"] == (
        f"{CONFLICT} ({every_case}rows: term of F[embed_norm]; term of F[stream]; stream stream's grown-map change is "
        "O(1) per step; term of F[W_v]; term of F[q_norm]; term of F[k_norm]; term of Dshared[scores]; "
        "term of Dshared[probs]; term of Dshared[attn]; term of Dshared[merge]; term of Dlocal[W_o]; "
        "term of Dlocal[res_attn_norm]; grown-map change of stream stream, with desiderata: saturated change of "
        "res_attn_norm; residual op 'res_attn' has imposed scale on input 1 (parameter 'step_attn'); scores's own "
        "change is not below its init scale, under the pinned values of alpha[scores], sigma[k_norm], sigma[q_norm])")
    # the matrices, the attention product and the activation read upper_only terms: lazy, but `exempt`
    assert unit_gains.unmet()["non_lazy"] == {t: c for t, c in unit_gains.lazy().items() if t not in unit_gains.exempt}
    assert {"W_q", "W_k", "W_v", "attn", "W_o", "W_up", "act", "W_down"} <= set(unit_gains.exempt)
    assert not any(CONFLICT in issue for issue in unit_gains.issues)
    half = Mono.of(depth=F(-1, 2))
    assert unit_gains.lazy() == {name: half for name in (
        "W_q", "W_k", "W_v", "q_norm", "k_norm", "scores", "probs", "attn", "merge", "W_o",
        "res_attn_norm", "W_up", "act", "W_down", "res_mlp_norm",
    )}


@pytest.mark.parametrize("stream", ["normalized", "prenorm"])
def test_nondegeneracy_alone_is_met_where_the_relaxed_change_bounds_hid_it(stream):
    """Unit q / k gains make the scores read nondegenerate here; its change alternatives read the norms' change bound
    variables, which the desiderata solve holds at the terms they bound (`solve._term_splits`): left loose, they met
    every alternative in the relaxation and the solver fell back to the degenerate order point."""
    graph = deep_transformer(stream=stream, branch_scale=Mono.of(depth=F(-1, 2)))
    nondegenerate = Assumptions(desiderata=("nondegenerate",))
    derived = derive_for(graph, ADAM, nondegenerate)
    assert derived.issues == []
    assert derived.unmet() == {}
    assert derived.enforced == {"nondegenerate": ("depth",)}
    assert all(regime is None for regime in derived.regimes().values())
    assert derived.forward["scores"] == Mono.of()
    assert _same_rules(derived, derive_for(graph, ADAM, nondegenerate, init={"q_norm": Mono.of(), "k_norm": Mono.of()}))


def test_term_splits_record_which_rest_on_frozen_term_rows():
    graph = transformer(qk_norm=True)     # its norms divide by multi-term scales: `Frozen` change rows
    built = solve.build(graph, solve.resolve_assumptions(graph, Assumptions()), {}, set(), {}, True)
    frozen_terms = {why.removeprefix("term of ") for _, why in built.rows
                    if isinstance(why, solve.Frozen) and why.startswith("term of ")}
    split_variable = {split.why: split.why.removesuffix(" attains one of its terms") for split in built.splits}
    assert {split_variable[split.why] for split in built.frozen_splits} == (set(split_variable.values()) & frozen_terms)
    assert {"Dshared[q_norm1]", "Dshared[k_norm1]"} <= {split_variable[split.why] for split in built.frozen_splits}
    assert set(built.frozen_splits) < set(built.splits)


def test_a_split_on_frozen_terms_is_ordered_last():
    """A split on a variable whose term rows read the previous solve's scales (`Frozen`) is recorded and ordered
    last."""
    u, v = Var("F", "u"), Var("F", "v")
    wanted = witnessed("nondegenerate", (_alt({u: -1}), _alt({v: -1})), "u or v is Theta(1)")
    terms = {u: [_alt({A: 1})], v: [_alt({A: 1}), _alt({B: 1})]}
    splits = solve._term_splits((wanted,), terms, frozenset({u}), {})
    assert [(split.why, split.frozen) for split in splits] == [("F[v] attains one of its terms", False),
                                                               ("F[u] attains one of its terms", True)]
    assert solve._term_splits((wanted,), terms, frozenset({u}), {}, frozenset({u})) == splits[:1]   # held: skipped


def test_a_rule_reading_an_input_the_op_lacks_is_an_engine_bug_not_a_refusal():
    from tensor_engine.errors import REFUSALS, EngineBug
    graph, ctx = Graph(), solve._LPContext(Assumptions(), {})
    ctx.operands = (graph.input("x", graph.dim("n")),)
    ctx.regime(0, "gain", False, ONE)
    with pytest.raises(EngineBug, match="but the op has 1 inputs") as error:
        ctx.regime(1, "gain", False, ONE)
    assert not isinstance(error.value, REFUSALS)


@pytest.mark.parametrize("arity", [1, 2])
def test_a_held_split_on_frozen_term_rows_stays_frozen(arity):
    """A forward scale read negatively without an exact affine form is held at one of its terms: where those term rows
    read the previous solve's scales, the split is marked ``frozen`` whatever its arity (one term: a `Frozen` row in
    `_build`; more: a stability split), so `_frozen_note` qualifies a conflict on it and the desiderata do not split
    it again."""
    ctx = solve._LPContext(Assumptions(), {})
    x, change = Var("F", "x"), Affine.var(Var("Dshared", "y"))
    ctx.frozen = True                                       # x's terms read the previous solve's scales
    solve._bound_var(ctx, [_alt({A: 1}), _alt({B: 1})][:arity], x, "x is O(1) at init")
    ctx.frozen = False
    ctx.le(ctx.sound(change - Affine.var(x)), ONE, "y changes by at most x")
    assert solve._binding_reads(ctx) == [x]
    held, holding = solve._held_at_terms(solve._binding_reads(ctx), ctx.terms, frozenset(ctx.frozen_terms), ctx.pieces)
    (split,) = held
    assert split.frozen and len(split.alternatives) == arity and x in holding
    wanted = witnessed("nondegenerate", (_alt({x: -1}),), "x is Theta(1)")
    assert solve._term_splits((wanted,), ctx.terms, frozenset(ctx.frozen_terms), ctx.pieces, holding) == ()
    error, requested, marked = _frozen_case(frozen=True)
    assert marked.frozen and marked in error.conflict.desiderata
    frozen = tuple(item for item in requested if item.frozen)
    assert solve._frozen_note(error, requested, frozen) == solve.FROZEN_CONFLICT


T = Var("Dshared", "t")


def _named_row(coefs, bound, why):
    return _row(coefs, bound)[0], why


def _frozen_case(*extra, frozen=False):
    """The split t <= a - 1 against a <= t: infeasible only with the split."""
    rows = [_named_row({A: 1, T: -1}, 0, "a <= t"), _named_row({T: 1}, 0, "t <= 0"), _named_row({A: 1}, 0, "a <= 0")]
    wanted = witnessed("nondegenerate", (_alt({T: -1}),), "t >= 0")
    split = solve.Desideratum("stability", (_alt({T: 1, A: -1}, -1),), "t attains one of its terms", frozen)
    requested = (wanted, *extra, split)
    with pytest.raises(solve.Infeasible) as raised:
        solve._solve_axis(rows, [A, T], [A], "width", {}, requested)
    return raised.value, requested, split


def test_a_conflict_resting_on_a_frozen_split_is_qualified():
    error, requested, split = _frozen_case()
    assert error.conflict == solve.Conflict(("a <= t",), (split,))
    assert solve._frozen_note(error, requested, (split,)) == solve.FROZEN_CONFLICT
    assert solve._frozen_note(error, requested, ()) == ""
    recorded = solve._conflict(error, solve.FROZEN_CONFLICT)
    assert (recorded.conflict, recorded.unnamed, recorded.frozen) == (error.conflict, None, solve.FROZEN_CONFLICT)
    assert str(recorded) == f"{CONFLICT} ({error.reason}){solve.FROZEN_CONFLICT}"
    assert str(recorded).endswith(
        "; conflicting rows: a <= t, with desiderata: t attains one of its terms)" + solve.FROZEN_CONFLICT)


def test_a_conflict_that_also_holds_without_the_frozen_splits_is_not_qualified():
    """Frozen splits come last, so the canonical conflict drops them whenever the rest conflict without them."""
    error, requested, split = _frozen_case(witnessed("non_lazy", (_alt({A: -1}, -1),), "a >= 1"))
    assert error.conflict == solve.Conflict(("a <= t", "t <= 0"), (requested[1],))
    assert solve._frozen_note(error, requested, (split,)) == ""


def test_a_frozen_conflict_that_is_not_named_says_may_rest(monkeypatch):
    monkeypatch.setattr(solve, "MAX_CASES", 0)
    error, requested, split = _frozen_case()
    assert error.conflict is None
    assert error.reason.endswith("; no conflict is named: the conflict search is too large")
    assert solve._frozen_note(error, requested, (split,)) == solve.FROZEN_MAYBE_CONFLICT
    recorded = solve._conflict(error, solve.FROZEN_MAYBE_CONFLICT)
    assert recorded.conflict is None and recorded.unnamed == "the conflict search is too large"
    assert str(recorded) == f"{CONFLICT} ({error.reason}){solve.FROZEN_MAYBE_CONFLICT}"
    assert "may rest" in solve.FROZEN_MAYBE_CONFLICT


def test_a_case_split_conflict_names_its_deciding_cases():
    """Each alternative of 'a or b reaches 1' conflicts with a row; so does each of the later 'a reaches 2 or b
    reaches 3', which the canonical conflict (reverse order deletion) drops first; the plain b <= 1 is not needed."""
    rows = [_named_row({A: 1}, 0, "a <= 0"), _named_row({B: 1}, 0, "b <= 0"), _named_row({A: -1}, 5, "a >= -5")]
    plain = witnessed("non_lazy", (_alt({B: 1}, 1),), "b <= 1")
    first = witnessed("non_lazy", (_alt({A: -1}, -1), _alt({B: -1}, -1)), "a or b reaches 1")
    second = witnessed("non_lazy", (_alt({A: -1}, -2), _alt({B: -1}, -3)), "a reaches 2 or b reaches 3")
    for requested, named in (((plain, first, second), first), ((plain, second, first), second)):
        with pytest.raises(solve.Infeasible) as raised:
            solve._solve_axis(rows, [A, B], [A, B], "width", {}, requested)
        assert raised.value.conflict == solve.Conflict(("a <= 0", "b <= 0"), (named,))
        assert str(raised.value) == (
            "[width] no stable parameterization exists: every case of the stability and desiderata constraints is "
            f"infeasible; conflicting rows: a <= 0; b <= 0, with desiderata: {named.why}")


def _search_leaves(node):
    if node.leaf is not None:
        yield node.leaf
    for child in node.children:
        yield from _search_leaves(child)


@pytest.mark.parametrize("stream,qk_norm,decisive", [
    ("normalized", True, NORMALIZED_DECISIVE),
    ("normalized", False, {"scores is Theta(1) in training (read by probs)",
                           "the exchange of W_k, W_q at its midpoint"}),
    ("prenorm", True, {     # the MLP branch's instance, through its last matrix's own change
        "stream stream's grown-map change is O(1) per step",
        "residual op 'res_mlp' has imposed scale on input 1 (parameters 'W_down', 'W_up', 'ln_mlp')",
        "W_down's own change is not below its init scale",
    }),
])
def test_half_depth_attention_tradeoff_is_structural(stream, qk_norm, decisive):
    _, derived = _half_depth(stream, qk_norm)
    assert derived.forward["scores"] == Mono.of(depth=F(-1, 2))
    assert derived.delta["scores"] == Mono.of(depth=F(-1, 2))
    assert derived.unmet()["conflict"]["depth=1"].startswith(CONFLICT)
    trials = [c for c in derived.certificates if c.label == "depth" and not c.point]
    assert all(verify_certificate(c) == [] for c in trials)
    assert all(leaf.infeasible for c in trials for leaf in _search_leaves(c.tree))
    rejected = next(c for c in trials if c.objectives)
    leaves = list(_search_leaves(rejected.tree))
    assert all(leaf.infeasible for leaf in leaves)
    assert any(decisive <= {leaf.whys[row] for row in leaf.infeasible} for leaf in leaves)


def _renamed_graph(graph):
    """A copy with every tensor (an op is named by its output) and parameter renamed positionally, and the name maps."""
    renamed = copy.deepcopy(graph)
    tensors = {name: f"value_{i}" for i, name in enumerate(graph.tensors)}
    params = {name: f"parameter_{i}" for i, name in enumerate(graph.params)}
    for name, tensor in renamed.tensors.items():
        tensor.name = tensors[name]
    for name, param in renamed.params.items():
        param.name = params[name]
    renamed.tensors = {tensors[name]: t for name, t in renamed.tensors.items()}
    renamed.params = {params[name]: p for name, p in renamed.params.items()}
    return renamed, tensors, params


def _renamed(value, names):
    """``value`` (a string, a tuple or dataclass of strings, or a list / dict of them) with every old tensor name
    replaced, but the template's stream kind before a name ("stream stream's writes")."""
    if isinstance(value, str):
        parts = re.split(r"((?<!\w)stream (?=\w))", value)
        for old in sorted(names, key=len, reverse=True):
            parts = [part if i % 2 else re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", names[old], part)
                     for i, part in enumerate(parts)]
        return "".join(parts)
    rename = lambda item: _renamed(item, names)
    if isinstance(value, dict):
        return {rename(k): rename(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rename(v) for v in value]
    if isinstance(value, tuple) and all(isinstance(v, str) for v in value):
        return tuple(map(rename, value))
    if dataclasses.is_dataclass(value):
        return dataclasses.replace(value, **{f.name: rename(getattr(value, f.name)) for f in dataclasses.fields(value)
                                             if isinstance(getattr(value, f.name), (str, tuple))})
    return value


def _held_renamed(s, params):
    """A held-init statement (stated at its parameters, sorted) with its parameters renamed."""
    return dataclasses.replace(s, at=tuple(sorted(params[n] for n in s.at)))


def _relisted(s, names, ordered: bool):
    """``s`` with what it is stated at renamed, sorted again by name unless ``ordered`` (graph order, which renaming
    keeps)."""
    at, reasons = (tuple(_renamed(item, names) for item in items) for items in (s.at, s.reasons))
    if not ordered:
        at, reasons = (tuple(sorted(items, key=lambda item: item.split(": ", 1)[0])) for items in (at, reasons))
    return dataclasses.replace(s, at=at, reasons=reasons)


def _rule_renamed(rule, tensors, params):
    """``rule`` with the tensors its broadcast-mean, attained-change, consumer-sum and divisor statements name, the
    parameters its held-init and one-sided statements name (the other statements name neither) and its gating
    parameters renamed."""
    gates = tuple(sorted(params[gate] for gate in rule.role.gates))
    return dataclasses.replace(rule, role=dataclasses.replace(rule.role, gates=gates), assumes=tuple(
        _renamed(s, tensors) if s.name.startswith("broadcast gradient mean at")
        or s.family in (*STATED, "attained divisors")
        else _held_renamed(s, params) if s.name == "inits held on joint rays"
        else _relisted(s, params, False) if s.name == "one-sided gradient coefficients"
        else _relisted(s, tensors, False) if s.name == "attained change not cancelled"
        else _relisted(s, tensors, True) if s.name == "consumer-sum noncancellation" else s for s in rule.assumes))


_NAME_LIST = re.compile(r"(the exchange of |under the pinned values of )([\w\[\]]+(?:, [\w\[\]]+)*)")


def _name_lists_unordered(value):
    """``value`` with the name lists a conflict prints in name order (an exchange's owners, the pinned variables) sorted
    again: renaming reorders them, not their members."""
    if isinstance(value, dict):
        return {key: _name_lists_unordered(item) for key, item in value.items()}
    if isinstance(value, str):
        return _NAME_LIST.sub(lambda m: m[1] + ", ".join(sorted(m[2].split(", "))), value)
    return value


def _rule_unordered(rule):
    """``rule`` with its statements' name lists unordered (`_name_lists_unordered`)."""
    return dataclasses.replace(rule, assumes=tuple(dataclasses.replace(s, statement=_name_lists_unordered(s.statement))
                                                   for s in rule.assumes))


def test_half_depth_attention_result_does_not_depend_on_names():
    original, expected = _half_depth()
    renamed, tensors, params = _renamed_graph(original)
    actual = derive_for(renamed, ADAM)
    assert {params[n]: (r.sigma, r.mu) for n, r in expected.params.items()} == {
        n: (r.sigma, r.mu) for n, r in actual.params.items()}
    assert {tensors[n]: m for n, m in expected.forward.items()} == actual.forward
    assert {tensors[n]: m for n, m in expected.delta.items()} == actual.delta
    assert {tensors[n]: m for n, m in expected.lazy().items()} == actual.lazy()
    assert _renamed(expected.factors, tensors) == actual.factors
    assert _renamed(expected.issues, tensors) == actual.issues
    assert expected.unmet().keys() == actual.unmet().keys()
    original_names = {new: old for old, new in [*params.items(), *tensors.items()]}   # conflicts name parameters too
    for family, found in expected.unmet().items():      # renamed back: "stream stream" reads a kind and a name
        renamed_back = _renamed(actual.unmet()[family], original_names)
        assert _name_lists_unordered(found) == _name_lists_unordered(renamed_back), family
    # no original name leaks into the renamed run: the only one allowed is the template's stream kind before a name
    text = repr(actual.unmet())
    leaked = [(name, text[m.end():m.end() + 7]) for name in original_names.values()
              for m in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text)]
    assert "value_" in text and all(item == ("stream", " value_") for item in leaked), leaked
    assert expected.unmet()["conflict"]
    rules, rules_renamed = parameterize(expected, ADAM), parameterize(actual, ADAM)
    assert {params[n]: _rule_unordered(_rule_renamed(dataclasses.replace(r, param=params[n]), tensors, params))
            for n, r in rules.items()} == {n: _rule_unordered(r) for n, r in rules_renamed.items()}


# ----- the case split ------------------------------------------------------------------------------------

A, B = Var("mu", "a"), Var("mu", "b")


def _row(coefs, bound):
    return Affine(Mono.of(width=-bound), tuple((v, F(c)) for v, c in coefs.items())), "row"


def _alt(coefs, bound=0):
    return _row(coefs, bound)[0]


def test_alternative_projection_preserves_root_failure_order(monkeypatch):
    rows = [_row({A: 1}, 0), _row({A: -1}, -1)]  # x <= 0 and x >= 1
    either = witnessed("non_lazy", (_alt({A: 1}, -10**400), _alt({A: -1})), "two alternatives")

    def enforce(rows):
        return desiderata_module.enforce(rows, [A], [A], "width", {}, (either,))

    with pytest.raises(solve.Infeasible) as rejected:
        enforce(rows)
    with pytest.raises(OverflowError):
        _ = rejected.value.conflict  # naming the conflict does read the alternative
    with pytest.raises(OverflowError):
        enforce(rows[:1])  # a feasible root reaches completion

    monkeypatch.setattr(desiderata_module, "MAX_CASES", 0)
    with pytest.raises(solve.CaseSplitLimitError):
        enforce(rows)
    monkeypatch.setattr(solve, "MAX_CASES", 0)
    with pytest.raises(OverflowError):
        solve._certify_branches(rows, [A], [A], "width", {}, (either,), None)


def test_search_and_replay_visit_the_same_ordered_pieces(monkeypatch):
    from tensor_engine import lp
    rows = [_row({A: 1}, 4)]
    choices = tuple(witnessed("non_lazy", tuple(_alt({A: 1}, b) for b in bounds), why)
                    for bounds, why in [((3, 2), "first"), ((1, -1), "second")])
    pieces, group_sizes = [], []
    lexmax, merged = solve._lexicographic_max, lp.merged

    def record(branch_rows, *args, **kwargs):
        pieces.append([(-expr.const.get("width"), why) for expr, why in branch_rows])
        return lexmax(branch_rows, *args, **kwargs)

    def group(alternatives):
        group_sizes.append(len(alternatives))
        return merged(alternatives)

    monkeypatch.setattr(solve, "_lexicographic_max", record)
    monkeypatch.setattr(lp, "merged", group)
    result = desiderata_module.enforce(rows, [A], [A], "width", {}, choices)
    certificate = solve._certify_branches(rows, [A], [A], "width", {}, choices, result)
    root = [(4, "row")]
    expected = [root]
    for b in (3, 2):
        child = root + [(b, "first")]
        expected += [child, child + [(1, "second")], child + [(-1, "second")]]
    assert pieces == expected * 2 and group_sizes == [2, 2]
    assert result == {A: 1} and certificate.result == [1] and verify_certificate(certificate) == []
    assert certificate.tree.split == (0,)
    for child in certificate.tree.children:
        assert child.split == (1,) and [leaf.leaf.point for leaf in child.children] == [[1], [-1]]


def test_cached_alternatives_still_charge_semantic_envelope_comparisons():
    from tensor_engine.exponents import Envelope, SearchExhausted, search_budget
    w, d = Mono.of(width=1), Mono.of(depth=1)
    # max(w, d) and w + d agree on the coordinate rays (same hash) and differ on the diagonal.
    exprs = tuple(Affine(const) for const in (Envelope(((w,), (d,))), Envelope(((w + d,),))))
    projected = desiderata_module.SearchRows([], [witnessed("non_lazy", exprs, "choice")], {}, {"width": F(1)})
    projected.alternatives([0])  # a standalone projection does not perform the derive memo's comparisons
    token = solve._solve_memo.set({})
    try:
        projected.alternatives([0])
        with search_budget(0), pytest.raises(SearchExhausted):
            projected.alternatives([0])
    finally:
        solve._solve_memo.reset(token)


def test_free_axis_alternatives_use_ordinary_projection():
    from tensor_engine.exponents import NotUniform, free, swept, unswept
    choice = witnessed("non_lazy", (_alt({A: 1}, 1), _alt({A: -1}, -1)), "two alternatives")
    rows = [(Affine(Mono.of(depth=-1)), "base")]
    path = [(0, 0)]
    projected = desiderata_module.SearchRows(rows, [choice], {A: 0}, {"width": F(1), "depth": F(1)})
    token = solve._solve_memo.set({})
    try:
        with free({"width"}), unswept({"width"}):  # projection is allowed here, but the scale's type is still guarded
            assert [row for _, row in projected.alternatives([0])[0]] == [({0: 1}, 1), ({0: -1}, -1)]
        projected.alternatives([0])
        assert [row for _, row in projected.entries_at(path)] == [({}, 1), ({0: 1}, 1)]
        with free({"width"}):
            with pytest.raises(NotUniform, match="a read of"):
                projected.alternatives([0])
            with pytest.raises(NotUniform, match="a read of"):
                projected.entries_at(path)
        with swept({"depth"}), pytest.raises(NotUniform, match="a read of"):
            projected.entries_at([])
    finally:
        solve._solve_memo.reset(token)


def test_the_lexicographic_maximum_over_a_union_is_the_largest_of_the_pieces():
    """a <= 1, b <= 1 and (a <= 0 or b <= 0): the order (a, b) gives (1, 0), the order (b, a) gives (0, 1)."""
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 5), _row({B: -1}, 5)]
    either = witnessed("non_lazy", (_alt({A: 1}), _alt({B: 1})), "one of them is 0 or less")
    got = lambda order: solve._solve_axis(rows, [A, B], order, "width", {}, (either,))
    assert got([A, B]) == {A: 1, B: 0} and got([B, A]) == {A: 0, B: 1}
    assert solve._solve_axis(rows, [A, B], [A, B], "width", {}) == {A: 1, B: 1}      # without it


def test_certified_split_chooses_verified_branch_points(monkeypatch):
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 0), _row({B: -1}, 0)]
    either = witnessed("non_lazy", (_alt({A: 1}), _alt({B: 1})), "a <= 0 or b <= 0")
    original = solve._lexicographic_max

    def corrupted(*args, **kwargs):
        result = original(*args, **kwargs)
        if result[A] <= 1 and result[B] <= 1 and (result[A] <= 0 or result[B] <= 0):
            result[A] += F(1, 4)
        return result

    monkeypatch.setattr(solve, "_lexicographic_max", corrupted)
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        result = solve._solve_axis(rows, [A, B], [A, B], "width", {}, (either,))
        with pytest.raises(solve.CertificateValidationError, match="invalid search certificate"):
            solve._certify_branches(*solve._branch_requests.get()[0])
        assert result == {A: F(5, 4), B: F(0)}
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)


def test_large_split_certifies_a_falsely_rejected_leaf(monkeypatch):
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 0), _row({B: -1}, 0)]
    either = witnessed("non_lazy", (_alt({A: 1}), _alt({B: 1})), "a <= 0 or b <= 0")
    original = solve._lexicographic_max

    def falsely_reject(*args, **kwargs):
        branch_rows = args[0]
        if branch_rows and branch_rows[-1][0] == either.alternatives[1]:
            raise solve.Infeasible("mutated rejection")
        return original(*args, **kwargs)

    monkeypatch.setattr(solve, "_lexicographic_max", falsely_reject)
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        solve._solve_axis(rows, [A, B], [A, B], "width", {}, (either,) * 4)
        with pytest.raises(FeasibleRows, match="the rows are feasible"):
            solve._certify_branches(*solve._branch_requests.get()[0])
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)


def _two_branch_certificate():
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 0), _row({B: -1}, 0)]
    either = witnessed("non_lazy", (_alt({A: 1}), _alt({B: 1})), "a <= 0 or b <= 0")
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        result = solve._solve_axis(rows, [A, B], [A, B], "width", {}, (either,))
        return solve._certify_branches(*solve._branch_requests.get()[0]), result
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)


def test_search_certificate_rejects_deleted_losing_leaf_and_substituted_winner():
    certificate, _ = _two_branch_certificate()
    assert isinstance(certificate, SearchCertificate) and verify_certificate(certificate) == []
    missing = copy.deepcopy(certificate)
    missing.tree.children.pop()
    assert any("children" in problem for problem in verify_certificate(missing))
    substituted = copy.deepcopy(certificate)
    substituted.result = list(substituted.tree.children[0].leaf.point)
    assert any("certified maximum" in problem for problem in verify_certificate(substituted))


def test_search_certificate_rejects_a_collapsed_tree_that_ignores_a_disjunction():
    certificate, _ = _two_branch_certificate()
    assert verify_certificate(certificate) == []
    collapsed = copy.deepcopy(certificate)
    controls = []
    token = solve._solve_certificates.set(controls)
    try:
        solve._lexicographic_max(
            [_row({[A, B][i]: coefficient for i, coefficient in form.items()}, bound)
             for form, bound in collapsed.rows],
            [A, B], [A, B], "width", {})
    finally:
        solve._solve_certificates.reset(token)
    collapsed.tree = SearchNode(leaf=controls[0])
    assert verify_certificate(collapsed.tree.leaf, rows=collapsed.rows,
                              objectives=collapsed.objectives, pins=collapsed.pin_values) == []
    assert any("remaining disjunction" in problem for problem in verify_certificate(collapsed))


def test_search_certificate_binds_a_pinned_nonobjective_result_coordinate():
    rows = [_row({A: 1}, 1), _row({B: 1}, 1), _row({A: -1}, 0), _row({B: -1}, 0)]
    either = witnessed("non_lazy", (_alt({A: 1}), _alt({B: 1})), "a <= 0 or b <= 0")
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        result = solve._solve_axis(rows, [A, B], [A, B], "width", {B: F(0)}, (either,))
        certificate = solve._certify_branches(*solve._branch_requests.get()[0])
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)
    assert result == {A: F(1), B: F(0)} and verify_certificate(certificate) == []
    certificate.result[1] = F(999)
    assert any("requested pin" in problem for problem in verify_certificate(certificate))


@pytest.mark.parametrize("corruption", ["value", "deletion"])
def test_branch_certification_rejects_a_pinned_result_corrupted_by_enforce(monkeypatch, corruption):
    rows = [_row({A: 1}, 1), _row({B: 1}, 7), _row({A: -1}, 0), _row({B: -1}, -7)]
    either = witnessed("non_lazy", (_alt({A: 1}), _alt({B: 1}, 7)), "a <= 0 or b <= 7")
    original = solve._enforce

    def corrupted(*args, **kwargs):
        result = original(*args, **kwargs)
        if corruption == "deletion":
            del result[B]
        else:
            result[B] = F(999)
        return result

    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        assert solve._solve_axis(rows, [A, B], [A], "width", {B: F(7)}, (either,)) == {A: F(1), B: F(7)}
        assert verify_certificate(solve._certify_branches(*solve._branch_requests.get()[0])) == []
        solve._branch_requests.get().clear()
        monkeypatch.setattr(solve, "_enforce", corrupted)
        if corruption == "deletion":
            with pytest.raises(solve.CertificateValidationError, match="missing requested coordinate"):
                solve._solve_axis(rows, [A, B], [A], "width", {B: F(7)}, (either,))
            with pytest.raises(solve.CertificateValidationError, match="missing requested coordinate"):
                solve._certify_branches(*solve._branch_requests.get()[0])
            return
        assert solve._solve_axis(rows, [A, B], [A], "width", {B: F(7)}, (either,)) == {A: F(1), B: F(999)}
        with pytest.raises(solve.CertificateValidationError, match="requested pin"):
            solve._certify_branches(*solve._branch_requests.get()[0])
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)


def test_search_certificate_rejects_deleted_infeasible_leaf():
    rows = [_row({A: 1}, 1), _row({A: -1}, 0)]
    either = witnessed("non_lazy", (_alt({A: 1}), _alt({A: -1}, -5)), "a <= 0 or a >= 5")
    certificates = []
    token = solve._solve_certificates.set(certificates)
    request_token = solve._branch_requests.set([])
    try:
        result = solve._solve_axis(rows, [A], [A], "width", {}, (either,))
        certificate = solve._certify_branches(*solve._branch_requests.get()[0])
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)
    assert result == {A: 0} and certificate.tree.children[1].leaf.infeasible
    missing = copy.deepcopy(certificate)
    missing.tree.children.pop()
    assert any("children" in problem for problem in verify_certificate(missing))
    leaf = certificate.tree.children[1].leaf
    leaf.rows[2][0][0] = F(-2)
    leaf.infeasible = {0: F(2), 2: F(1)}
    assert verify_certificate(leaf) == []
    assert any("certificate rows differ" in problem for problem in verify_certificate(certificate))


def test_search_certificate_rejects_an_edited_infeasible_root_row():
    rows = [_row({A: 1}, 0), _row({A: -1}, -1), _row({B: 1}, 1)]
    search = solve._certify_branches(rows, [A, B], [A], "width", {}, (), None)
    leaf = search.tree.leaf
    assert leaf.infeasible and verify_certificate(search) == []
    leaf.rows[2][0][1] = F(2)  # the Farkas witness uses only the first two rows
    assert verify_certificate(leaf) == []
    assert any("certificate rows differ" in problem for problem in verify_certificate(search))


def test_derive_rejects_a_false_enforcement_rejection(monkeypatch):
    def falsely_reject(*args, **kwargs):
        raise solve.Infeasible("mutated rejection")

    monkeypatch.setattr(solve, "_enforce", falsely_reject)
    from tensor_engine.model_zoo.models import dropout_mlp
    sp = {"W_out": Mono.of(width=F(-1, 2)), "W_h1": Mono.of(width=F(-1, 2))}
    with pytest.raises(solve.CertificateValidationError, match="rejected search contains a feasible leaf"):
        derive_for(dropout_mlp(p=0.2), ADAM, init=sp)


def test_an_alternative_that_cannot_hold_is_skipped_and_none_is_infeasible():
    rows = [_row({A: 1}, 1), _row({A: -1}, 0)]
    unattainable = witnessed("non_lazy", (_alt({A: -1}, -5), _alt({A: 1}, 0)), "a >= 5 or a <= 0")
    assert solve._solve_axis(rows, [A], [A], "width", {}, (unattainable,)) == {A: 0}
    impossible = witnessed("non_lazy", (_alt({A: -1}, -5), _alt({A: -1}, -6)), "a >= 5 or a >= 6")
    with pytest.raises(solve.Infeasible):
        solve._solve_axis(rows, [A], [A], "width", {}, (impossible,))


def test_a_single_alternative_is_a_row():
    rows = [_row({A: 1}, 1), _row({A: -1}, 5)]
    solve_with = lambda bound: solve._solve_axis(
        rows, [A], [A], "width", {}, (witnessed("non_lazy", (_alt({A: 1}, bound),), "a <= bound"),))
    assert solve_with(1) == {A: 1} and solve_with(0) == {A: 0}


def test_a_relaxation_the_desiderata_bound_is_not_unbounded():
    """a <= b with b free above is unbounded, but (b <= 1 or b <= 2) bounds it: the maximum of the union is 2. Only a
    union all of whose pieces are unbounded is."""
    rows = [_row({A: 1, B: -1}, 0)]
    bounded = witnessed("non_lazy", (_alt({B: 1}, 1), _alt({B: 1}, 2)), "b <= 1 or b <= 2")
    assert solve._solve_axis(rows, [A, B], [A, B], "width", {}, (bounded,)) == {A: 2, B: 2}
    with pytest.raises(solve.Unbounded):
        solve._solve_axis(rows, [A, B], [A, B], "width", {})
    away = witnessed("non_lazy", (_alt({B: -1}, 1), _alt({B: -1}, 2)), "b >= -1 or b >= -2")
    with pytest.raises(solve.Unbounded):
        solve._solve_axis(rows, [A, B], [A, B], "width", {}, (away,))


@pytest.mark.parametrize("alpha", [F(1, 2), F(3, 4), F(1)])
def test_an_imposed_alpha_below_one_is_not_absorbed_by_block_init(alpha):
    """The imposed multiplier fixes the effective branch exponent, even when non-laziness cannot then be met."""
    on = derive_for(prenorm_tanh_stack(alpha), SGD)
    off = derive_for(prenorm_tanh_stack(alpha), SGD, OFF)
    assert on.params["W"].sigma.get("depth") == off.params["W"].sigma.get("depth") == 0
    assert (set(on.lazy()) == set(off.lazy()) == {"W"}) == (alpha < 1)
    assert on.enforced == {}


def test_no_desideratum_is_imposed_through_an_unattained_gradient(monkeypatch):
    """An unattained Sinkhorn update cannot impose a nondegeneracy lower bound; copy-deviation scaling remains L^-1. Its
    gradient rests on two unattained claims (the Sinkhorn's and the mixing's own, `COEFFICIENT_GRADIENT`): with both
    attained (no `Claim.unattained`, their ATTAINS rows attained) the read is enforced."""
    from dataclasses import replace
    from tensor_engine import claims
    from tensor_engine.primitives.hyper_residual import conformance_graph
    d, off = derive_for(conformance_graph(), ADAM), derive_for(conformance_graph(), ADAM, OFF)
    (read,) = [read for read in d.reads if read.kind == "sinkhorn"]
    assert not read.attained and not read.enforced and d.regimes()[read] == "unknown"
    assert _same_rules(d, off) and d.factors["res"] == Mono.of(depth=-1)
    assert d.lazy() == {} and d.unmet() == {} and d.degenerate() == {} and "B" in d.exempt
    for key, how in positivity.ATTAINS.items():
        if key[2] in (claims.SINKHORN_STEP_DERIVATIVE.name, claims.COEFFICIENT_GRADIENT.name) and how != "exact":
            monkeypatch.setitem(positivity.ATTAINS, key, "exact")
    with (mock.patch.object(claims, "SINKHORN_STEP_DERIVATIVE", replace(claims.SINKHORN_STEP_DERIVATIVE, unattained="")),
          mock.patch.object(claims, "COEFFICIENT_GRADIENT", replace(claims.COEFFICIENT_GRADIENT, unattained=""))):
        forced = derive_for(conformance_graph(), ADAM)
    (forced_read,) = [read for read in forced.reads if read.kind == "sinkhorn"]
    assert forced_read.attained and forced_read.enforced
    assert forced.factors["res"] == Mono.of(depth=-1) and forced.lazy() == {}


def test_attainment_is_read_from_claims_not_from_primitives():
    """Claims mark potentially unattained readings; primitive structural guards refine their application."""
    from tensor_engine import claims
    from tensor_engine.primitives import base
    unattained = {name for name, c in vars(claims).items() if isinstance(c, claims.Claim) and c.unattained}
    assert unattained == {"COEFFICIENT_GRADIENT", "ROUTE_FLIP", "SINKHORN_STEP_DERIVATIVE",
                          "LAYER_NORM_BACKWARD", "RMS_NORM_BACKWARD", "L2_NORM_BACKWARD"}
    assert not hasattr(base.Primitive, "bounds_attained")


@pytest.mark.parametrize("alignment, exponent", [(Coherence.ALIGNED, F(-1)), (Coherence.INDEPENDENT, F(-1, 2))])
def test_the_depth_exponent_follows_from_non_laziness_and_the_stated_depth_coherence_policy(
        alignment, exponent, monkeypatch):
    """alpha = 1 is not a free choice and not a separate postulate: a block's own change is bounded by the coherent depth
    sum of the blocks' stable updates (L * own <= 1 when own updates add coherently), and non-laziness asks it to be at
    least the block's init scale, so the multiplier is at most L^-1, hence exactly L^-1. If the blocks' own changes are
    read as adding incoherently by changing the stated depth-coherence policy, the same argument gives L^-1/2
    (Complete(d)P's side): the exponent is the desideratum plus the selected policy, with no pivot left for the order."""
    patch_depth_coherence(monkeypatch, shared=alignment, local=alignment, prop_grown=alignment)
    d = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    assert d.factors["res_attn"] == d.factors["res_mlp"] == Mono.of(depth=exponent)
    assert d.unmet() == {} and d.undetermined() == []


@pytest.mark.parametrize("infeasible", [True, False])
def test_a_search_leaf_lists_its_pins_in_the_order_lean_checks(infeasible):
    """`lp.search_check` (Lean's `Solver.searchCheck`) reads a leaf's pins sorted; pinned in another order (b before a),
    a feasible or an infeasible leaf's certificate must still pass it."""
    from tensor_engine.lp import search_check
    a, b, c = (Var("sigma", name) for name in "abc")
    w = Affine(Mono.of(width=1))
    rows = [(Affine.var(c) + w, "c <= -1")] + [(w - Affine.var(c), "c >= 1")] * infeasible
    pinned = {b: F(0), a: F(0)}
    search = solve._certify_branches(rows, [a, b, c], [c], "width", pinned, (), None if infeasible else {c: F(-1), **pinned})
    assert bool(search.tree.leaf.infeasible) == infeasible and search_check(search)


def test_relaxed_maximum_has_a_verified_union_membership_witness(monkeypatch):
    original = solve._lexicographic_max

    def relaxed(*args, **kwargs):
        result = original(*args, **kwargs)
        certificates = solve._solve_certificates.get()
        assert certificates is not None
        certificates[-1].point[1] = F(-1)     # feasible relaxation, outside the union
        assert verify_certificate(certificates[-1]) == []
        if len(args) > 5:
            args[5][:] = [F(1), F(-1)]
        return result

    monkeypatch.setattr(solve, "_lexicographic_max", relaxed)
    rows = [_row({A: 1}, 1), _row({B: 1, A: -1}, 0), _row({B: 1}, 0)]
    either = solve.Desideratum("stability", (_alt({A: 1, B: -1}), _alt({B: -1})), "b = min(a, 0)")
    order = [A]
    token = solve._solve_certificates.set([])
    request_token = solve._branch_requests.set([])
    try:
        result = solve._solve_axis(rows, [A, B], order, "width", {}, (either,))
        order.clear()                         # later frozen-stream passes change their objective order
        certificate = solve._certify_branches(*solve._branch_requests.get()[0])
    finally:
        solve._branch_requests.reset(request_token)
        solve._solve_certificates.reset(token)
    assert result == {A: F(1)} and certificate.result == [F(1), F(0)]
    assert certificate.objectives == [0] and certificate.tree.leaf is not None
    assert certificate.tree.leaf.rows == certificate.rows and certificate.tree.leaf.steps
    assert verify_certificate(certificate) == []
    certificate.tree.leaf.point[1] = F(-1)
    assert any("remaining disjunction" in problem for problem in verify_certificate(certificate))


def test_exact_input_minimum_reuses_identical_pieces_and_constraints():
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("model", width=1)), "norm").producer
    ctx = solve._LPContext(Assumptions(), {})
    ctx.channel = solve.Channel.SHARED
    exact_ctx = solve._LPContext(Assumptions(), {})
    exact_ctx.channel = ctx.channel
    exact_ctx.minimums = ctx.minimums
    left, right = Affine.var(Var("mu", "gain")), Affine.var(Var("sigma", "gain"))
    minimum = ctx.minimum(op, left, right)
    assert exact_ctx.minimum(op, right, left) == minimum
    assert ctx.rows == [(minimum - left, "saturated change of norm"),
                        (minimum - right, "saturated change of norm")]
    assert ctx.disjunctions == [solve.Desideratum(
        "stability", (left - minimum, right - minimum), "saturated change of norm")]
    assert exact_ctx.rows == [] and exact_ctx.disjunctions == []
    distinct_left = left + Mono.of(width=1)
    distinct = exact_ctx.minimum(op, distinct_left, right)
    assert distinct != minimum
    assert exact_ctx.rows == [(distinct - distinct_left, "saturated change of norm"),
                              (distinct - right, "saturated change of norm")]
    assert exact_ctx.disjunctions == [solve.Desideratum(
        "stability", (distinct_left - distinct, right - distinct), "saturated change of norm")]


def test_build_shares_each_norm_minimum_between_the_lp_and_exact_input_passes():
    from tensor_engine.model_zoo.models import deep_transformer
    graph = deep_transformer(stream="normalized", branch_scale=Mono.of(depth="-1/2"))
    assumptions = solve.resolve_assumptions(graph, Assumptions())
    built = solve.build(graph, assumptions, {}, set(), {}, True)
    rows, stability = built.rows, built.stability
    owners = [{v.owner for a in d.alternatives for v, _ in a.coeffs if v.kind == "M"} for d in stability]
    assert all(len(o) == 1 for o in owners)
    minimums = [next(iter(o)) for o in owners]
    assert len(set(minimums)) == len(minimums)
    for m in minimums:
        assert sum(1 for expr, why in rows if str(why).startswith("saturated change")
                   and any(v.kind == "M" and v.owner == m for v, _ in expr.coeffs)) == 2


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="a non-lazy row's own change terms still witness while reading W_v's upper-only change, which "
                          "derives W_v's seq^-1/4 and W_o's seq^1/4 (docs/todo.md: A row's own change terms)")
def test_plain_attention_under_independent_activations_leaves_attn_open():
    """Under independent activations and value independence 1/2 the attention output and its merge reach their natural
    scale only through W_v's change, an upper bound (its gradient is): no witnessed term, so no non-lazy row. The
    derived point keeps W_v and W_o at muP along seq and leaves attn and merge lazy, named unmet."""
    assumptions = Assumptions(activation_alignment="independent", value_independence="1/2")
    d = derive_for(attention_block(), ADAM, assumptions)
    assert "W_v" in d.unattained_delta
    assert {name: d.params[name].sigma.get("seq") for name in ("W_v", "W_o")} == {"W_v": 0, "W_o": 0}
    assert {"attn", "merge"} <= set(d.lazy()) and "merge" in d.unmet()["non_lazy"]


def _random_affine(rng, variables):
    const = Mono.of(width=F(rng.randint(-9, 9), rng.choice([1, 2, 7])), depth=F(rng.randint(-3, 3), rng.choice([1, 3])))
    return Affine(const, tuple((v, F(rng.randint(-5, 5), rng.choice([1, 3, 1000])))
                               for v in rng.sample(variables, rng.randint(0, 3))))


def test_the_case_split_reads_alternatives_as_the_expressions_do():
    """`desiderata.desideratum_level` and `desiderata._held` (exact) equal the values read off the expressions
    themselves, as the same Fraction."""
    import random
    from tensor_engine.desiderata import _held
    rng = random.Random(0)
    variables = [Var("mu", str(k)) for k in range(5)]
    index = {v: i for i, v in enumerate(variables)}
    held = set()
    for weights in ({"width": F(1)}, {"width": F(1), "depth": F(2, 3)}):
        for _ in range(300):
            alternatives = tuple(_random_affine(rng, variables) for _ in range(rng.randint(1, 3)))
            exact = [F(rng.randint(-50, 50), rng.choice([1, 4, 1000])) for _ in variables]
            level = desiderata_module.desideratum_level(solve._exact_rows(alternatives, index, weights), exact)
            expected = max(-alt.const.at(weights) - sum(c * exact[index[v]] for v, c in alt.coeffs)
                           for alt in alternatives)
            assert type(level) is F and level == expected
            assert _held(solve._row_entries(alternatives, index, weights), exact) is (expected >= 0)
            held.add(expected >= 0)
    assert held == {True, False}


def test_complete_is_the_completion_read_off_the_expressions():
    """`SearchRows.complete` returns the solve's exact point where every choice holds there exactly; else the exact
    completion (the alternatives nearest to holding, the feasibility LP at the same objectives) of the reference that
    reads every alternative off its expression, or None where HiGHS finds no point or none is made exact; on random
    case-split pieces, inside `derive`'s memo and outside it."""
    import random
    from tensor_engine.lp import Inexact, Polyhedron, rational_point

    def reference(rows, index, weights, order, pinned, choices, solution, point):
        level = lambda alt: -alt.const.at(weights) - sum(c * point[index[v]] for v, c in alt.coeffs)
        if all(max(map(level, d.alternatives)) >= 0 for d in choices):
            return "held", point
        selected = rows + [(max(d.alternatives, key=level), d.why) for d in choices]
        exact = [({index[v]: F(c) for v, c in expr.coeffs}, -expr.const.at(weights)) for expr, _ in selected]
        fixed = {index[v]: value for v, value in solution.items() if v in index and (v in order or v in pinned)}
        feasibility = Polyhedron(exact, len(index)).maximize({}, fixed)
        if not feasibility.optimal:
            return "declined", None
        try:
            return "solved", rational_point(exact, fixed, feasibility.x)
        except Inexact:
            return "inexact", None

    rng = random.Random(1)
    variables = [Var("mu", str(k)) for k in range(5)]
    index = {v: i for i, v in enumerate(variables)}
    weights = {"width": F(1)}
    outcomes = set()
    for scoped in (False, True):
        for _ in range(150):
            rows = [(Affine(Mono.of(width=-4), ((v, F(sign)),)), "box") for v in variables for sign in (1, -1)]
            rows += [(_random_affine(rng, variables), f"row {k}") for k in range(rng.randint(0, 6))]
            choices = [witnessed("non_lazy", tuple(_random_affine(rng, variables) for _ in range(rng.randint(2, 3))),
                                         f"choice {k}") for k in range(rng.randint(1, 4))]
            order = rng.sample(variables, rng.randint(1, 5))
            pinned = {v: F(rng.randint(-2, 2)) for v in rng.sample([v for v in variables if v not in order],
                                                                    rng.randint(0, 5 - len(order)))}
            token = solve._solve_memo.set({} if scoped else None)
            try:
                point = []
                try:
                    solution = solve._lexicographic_max(rows, variables, order, "width", pinned, point)
                except (solve.Infeasible, solve.Unbounded):
                    continue
                assert all(type(x) is F for x in point)
                projected = desiderata_module.SearchRows(rows, choices, index, weights)
                outcome, expected = reference(rows, index, weights, order, pinned, choices, solution, point)
                assert projected.complete([], range(len(choices)), order, pinned, solution, point) == expected
                outcomes.add(outcome)
            finally:
                solve._solve_memo.reset(token)
    assert {"declined", "solved", "held"} <= outcomes


def _family(terms, shifts):
    """Desiderata whose k-th alternatives are terms[k] + shift (one per shift), as `lp.merged` groups."""
    return [witnessed("non_lazy", tuple(term + shift for term in terms), f"shifted by {shift}") for shift in shifts]


def _merge_case(rng):
    """Rows bounding four variables, and desiderata: shifted families (merged), a family with one alternative off the
    shift, and lone ones (left unmerged); the expected groups by desideratum."""
    variables = [Var("mu", str(k)) for k in range(4)]
    rows = [(Affine(Mono.of(width=-3), ((v, F(sign)),)), "box") for v in variables for sign in (1, -1)]
    rows += [(_random_affine(rng, variables), f"row {k}") for k in range(rng.randint(0, 3))]
    desiderata, expected = [], []
    for _ in range(rng.randint(1, 3)):
        terms = [_random_affine(rng, variables) for _ in range(rng.randint(2, 3))]
        family = _family(terms, [_random_affine(rng, variables) for _ in range(rng.randint(1, 3))])
        if rng.random() < 0.3:      # one alternative off the shift: a desideratum of its own
            off = family[-1].alternatives
            family[-1] = witnessed("non_lazy", (off[0] + Mono.of(width=1),) + off[1:], family[-1].why)
            expected += [family[:-1], family[-1:]] if len(family) > 1 else [family]
        else:
            expected.append(family)
        desiderata += family
    for _ in range(rng.randint(0, 2)):
        lone = witnessed("non_lazy", tuple(_random_affine(rng, variables) for _ in range(2)), "lone")
        desiderata.append(lone)
        expected.append([lone])
    order = rng.sample(desiderata, len(desiderata))
    return rows, variables, rng.sample(variables, 4), tuple(order), expected


def test_merged_groups_are_exactly_the_shifted_families():
    import random
    rng = random.Random(3)
    variables = [Var("mu", str(k)) for k in range(4)]
    index = {v: i for i, v in enumerate(variables)}
    for _ in range(200):
        *_, desiderata, expected = _merge_case(rng)
        projected = desiderata_module.SearchRows([], list(desiderata), index, {"width": F(1)})
        groups = projected.groups_left(projected.alternatives(range(len(desiderata))))
        got = {frozenset(id(desiderata[d]) for d in group) for group in groups}
        assert got == {frozenset(map(id, family)) for family in expected if family}
        assert all(group == sorted(group, key=lambda d: desiderata.index(desiderata[d])) for group in groups)


def test_the_merged_case_split_finds_the_unmerged_maximum_and_certifies_it(monkeypatch):
    """A split on each group of shifted desiderata (`lp.merged`) returns what the split on one desideratum at a time
    returns (the same maximum, or the same failure) on random families, merged and unmerged ones mixed; its certified
    search passes `verify` and the transcription of Lean's checker, and splits on merged groups."""
    import random
    from tensor_engine import lp
    from tensor_engine.lp import search_check
    rng = random.Random(4)
    merged_splits = 0

    def solved(case):
        rows, variables, order, desiderata, _ = case
        token, request_token = solve._solve_certificates.set([]), solve._branch_requests.set([])
        try:
            try:
                result = solve._solve_axis(rows, variables, order, "width", {}, desiderata)
            except (solve.Infeasible, solve.Unbounded) as error:
                return type(error).__name__, None
            (request,) = solve._branch_requests.get()
            return result, solve._certify_branches(*request)
        finally:
            solve._branch_requests.reset(request_token)
            solve._solve_certificates.reset(token)

    def splits(node):
        return ([] if node.split is None else [node.split]) + [s for child in node.children for s in splits(child)]

    for _ in range(80):
        case = _merge_case(rng)
        merged_result, search = solved(case)
        with monkeypatch.context() as patch:
            patch.setattr(lp, "merged", lambda disjunctions: [[k] for k in range(len(disjunctions))])
            unmerged_result, unmerged_search = solved(case)
        assert merged_result == unmerged_result
        if search is not None:
            assert verify_certificate(search) == [] and search_check(search)
            assert search.result == unmerged_search.result
            merged_splits += sum(len(split) > 1 for split in splits(search.tree))
    assert merged_splits


def test_a_search_split_merging_unshifted_disjunctions_is_rejected(monkeypatch):
    """Lean's `unshiftedSearch`: `x <= 0 or y <= 0`, `y <= 1/2 or x <= 1/2` over the unit box split as one group with
    consistent leaves claims max y = 1/2, but (0, 1) is feasible; only `_shifted_group` rejects it."""
    from tensor_engine import lp
    half = F(1, 2)
    x, y = ({0: F(1)}, F(0)), ({1: F(1)}, F(0))
    box = [({0: F(1)}, F(1)), ({1: F(1)}, F(1)), ({0: F(-1)}, F(0)), ({1: F(-1)}, F(0))]
    disjunctions = [[x, y], [({1: F(1)}, half), ({0: F(1)}, half)]]

    def leaf(k, point, steps):
        rows = box + [d[k] for d in disjunctions]
        return SearchNode(leaf=lp.Certificate(f"leaf {k}", ["x", "y"], ["row"] * len(rows), rows, [], point, steps))

    forged = SearchCertificate(
        "unshifted", ["x", "y"], ["box"] * 4, box, [1, 0], {}, disjunctions, ["d0", "d1"],
        SearchNode(split=(0, 1), children=[leaf(0, [F(0), half], [(1, {5: F(1)}), (0, {4: F(1)})]),
                                           leaf(1, [half, F(0)], [(1, {4: F(1)}), (0, {5: F(1)})])]),
        [F(0), half], levels=[F(0), half])
    assert lp.satisfies(box, [F(0), F(1)]) and all(any(lp.satisfies([row], [F(0), F(1)]) for row in d)
                                                   for d in disjunctions)
    assert any("not shifted" in problem for problem in verify_certificate(forged))
    assert not lp.search_check(forged)
    monkeypatch.setattr(lp, "_shifted_group", lambda disjunctions, group: True)
    assert verify_certificate(forged) == [] and lp.search_check(forged)


def test_shifted_group_rejects_a_repeated_member():
    from tensor_engine import lp
    disjunctions = [[({0: F(1)}, F(0)), ({1: F(1)}, F(0))]]
    assert lp._shifted_group(disjunctions, (0,)) and not lp._shifted_group(disjunctions, (0, 0))


@pytest.mark.parametrize("graph, init, binds", [
    (lambda: dropout_mlp(p=0.2), {"W_out": Mono.of(width=F(-1, 2)), "W_h1": Mono.of(width=F(-1, 2))}, True),
    (lambda: mlp(), None, False),
    (lambda: equal_depth(on_w=("tanh",), tied=False), None, False)])
def test_non_laziness_binds_exactly_where_dropping_it_moves_a_rule(graph, init, binds):
    """`Derivation.bound` holds the rules dropping `non-lazy tensors` moves where its enforced solution is kept: the
    SP-initialised dropout MLP, which the pure order leaves lazy, and not the muP MLP, nor where nondegeneracy alone
    moves an order choice's probe (a tanh on one of two equal-depth branches). Every member reads attained, yet it is
    never decided: exactly the bound rules rest on its statement."""
    on = derive_for(graph(), ADAM, init=init)
    without = derive_for(graph(), ADAM, Assumptions(desiderata=("nondegenerate",)), init=init)
    params = {op.output.name: op.param.name for op in on.graph.ops if op.param is not None}
    moved = {name for name, r in on.params.items() if (r.sigma, r.mu) != (without.params[name].sigma,
                                                                         without.params[name].mu)}
    moved |= {params.get(t, t) for t, factor in on.factors.items() if factor != without.factors[t]}
    assert bool(moved) is binds and set(on.bound.get("non_lazy", ())) == moved
    assert not _decisions(on) and "non-lazy tensor" in {s.family for s in on.stated}
    assert {name for name, rule in parameterize(on, ADAM).items()
            if any(s.family == "non-lazy tensor" for s in rule.assumes)} == moved


def test_desiderata_that_bind_only_together_are_stated_on_each():
    """`solve._bound_by`: two families each redundant given the other (dropping either alone, the other forces the same
    point) still bind together: what the solve without both moves rests on each. One that binds alone rests alone."""
    x, y = Var("mu", "x"), Var("sigma", "y")
    lazy, degenerate = (witnessed(family, (Affine.var(x),), "x") for family in DESIDERATA)
    split = solve.Desideratum("stability", (Affine.var(y),), "a split")
    solution, free = {x: F(0), y: F(0)}, {x: F(1), y: F(0)}
    assert solve._bound_by(solution, (lazy, degenerate, split), lambda kept: solution if kept else free) == {
        "non_lazy": frozenset({x}), "nondegenerate": frozenset({x})}
    assert solve._bound_by(solution, (lazy, degenerate, split),
                           lambda kept: solution if lazy in kept else free) == {"non_lazy": frozenset({x})}
    x2 = Var("mu", "x2")
    mixed = {x: F(0), x2: F(0), y: F(0)}
    # dropping `lazy` alone moves x, dropping `degenerate` alone moves nothing, dropping both moves x and x2
    points = {(): {**mixed, x: F(1), x2: F(1)}, (degenerate, split): {**mixed, x: F(1)}, (lazy, split): mixed}
    assert solve._bound_by(mixed, (lazy, degenerate, split), lambda kept: points[kept]) == {
        "non_lazy": frozenset({x, x2}), "nondegenerate": frozenset({x2})}
