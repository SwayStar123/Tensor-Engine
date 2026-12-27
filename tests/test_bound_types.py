"""Attainment as a type system (`bound_types`): every claim a primitive rule reads declares its bound type
(`Claim.bounds`), and no term an upper-only ATTAINS row types is read witnessed."""
from __future__ import annotations

import dataclasses
from functools import cache

import pytest

from tensor_engine import Assumptions, rules
from tensor_engine.bound_types import UPPER_MARK, tagging
from tensor_engine.claim_readers import readers
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.attainment import (InitStructure, Key, Symbolic, Unattained, attains_table, gated,
                                             settled)
from tensor_engine.claims.core import Bounds, shifted
from tensor_engine.exponents import carries_axis
from tensor_engine.onset import zero_at_init
from tests.test_claims_positivity import GRAPHS, _calls, _default_assumptions, _param_variants, distinct_ops


# engine reads of claims that declare no bounds, reviewed: none returns such a claim's term as a rule's bound
UNDECLARED_READS = {
    "balanced_unit_rows": {"update_norms.Balanced.entry"},
    "centred_mean_square": {"defn.laws._normalised", "primitives.norm.Norm.first_step"},
    "delta_rule_decay_weights": {"primitives.delta_rule.effective_memory"},
    "delta_rule_state_cap": {"primitives.delta_rule.effective_memory"},
    "flat_singular_value": {"calculus.Orthogonal.entry", "calculus._singular"},
    "kronecker_damping": {"calculus.Kronecker.eps"},
    "kronecker_rank_one": {"calculus.Kronecker.entry"},
    "lipschitz_growth_algebra": {"lipschitz_growth._combine", "lipschitz_growth._exp_growth"},
    "netsor_moment_master_joint_pl": {"tp.claim_bridge.hat_covariance", "tp.claim_bridge.zdot_coefficient"},
    "norm_sign_equivariant": {"defn.slots._wire"},
    "qk_clip": {"update_norms.clip_factor"},
    "readout_coherence": {"step_constants.wishart_inv_width"},
    "rope_pair_zero_cross_moment": {"measurable._uncorrelated"},
    "rotated_damping": {"calculus.Rotated._rotated", "calculus.Rotated.eps"},
    "sde_decay_displacement": {"core.schedule"},
    "sde_filtered_noise": {"core.schedule"},
    "sde_fixed_integrated_covariance": {"core.schedule"},
    "sde_fixed_matching": {"core.schedule"},
    "sde_fixed_mean_response": {"core.schedule"},
    "sde_step_rms": {"core.schedule"},
    "sde_transform_response": {"core.schedule"},
    "sink_softmax_backward_second_moment": {"primitives.sink_softmax.SinkSoftmax.first_step"},
    "slice_flip_zero_cross_moment": {"measurable._uncorrelated"},
    "softmax_backward_second_moment": {"primitives.feature_softmax.member_moments", "primitives.pool.Pool.first_step",
                                       "primitives.pool._shared_input", "primitives.softmax.Softmax.first_step"},
    "step_function_space_coherent": {"step_constants.ParamStep.shared_factor", "step_constants.shared_factor"},
    "step_function_space_sign": {"step_constants.sign_function_space"},
    "step_gain_gaussian": {"step_constants.expected_l1"},
    "step_norm_mean": {"step_constants.chi_mean"},
    "sum_of_mean_plus_noise": {"primitives.depth_read.DepthRead.rule_set.forward", "rules.init_gain",
                               "tp.claim_bridge.sum_power"},
}


def test_every_claim_the_engine_reads_declares_its_bounds_or_is_reviewed():
    """A term's type starts from its claim's bounds (a claim without them is typed witnessed): every engine function
    reading a claim that declares none is listed (`claim_readers` covers every runtime reading:
    `test_claims.test_every_claim_a_derivation_computes_from_is_read_statically`)."""
    undeclared = {name: set(by) for name, by in readers().items() if CLAIMS[name].bounds is None}
    assert undeclared == UNDECLARED_READS


def _exposure(factor) -> str:
    """Why a term an upper_only row settles (``factor``: its keys) can be read untagged: its claim's kind."""
    claims = {CLAIMS[key.source] for key in factor if key.source != "passthrough"}
    if not claims:
        return "passthrough row"
    if any(claim.unattained for claim in claims):
        return "Claim.unattained reading (cut by unattained_inputs, untyped)"
    if any(claim.bounds is Bounds.UPPER for claim in claims):
        return "UPPER claim read by a helper's coef / value (a Fraction carries no tag)"
    return "upper_only row of an EXACT or LOWER claim"


def _upper_terms(op, graph, a, table):
    """(call, role, exposure) of every term a rule call returns at op on symbolic inputs that rests on a factor every
    alternative of which is upper_only at op (`attainment.gated`), and whether the typed run tagged it."""
    structure = InitStructure(graph, *zero_at_init(graph, set()), Assumptions())
    unattained = Unattained(graph, lambda: structure)
    found = []
    for params in _param_variants(op):
        for direction, channel, sign, present in _calls(op):
            p = params
            if p is not None and direction == "delta" and channel not in ("shared", "deviation"):
                p = rules.ParamScales(p.sigma, None, p.grown)
            noisy = channel in rules.NOISE_CHANNELS
            call_a = rules.noise_assumptions(a, rules.Channel(channel)) if noisy else a
            with shifted(tagging(unattained, op, direction, 1, [])):
                terms = Symbolic().run(op, direction, channel, call_a, p, present, sign) or []
            for f in terms:
                factors = [tuple(Key(op.kind, direction, source, index, f.role) for source, index in factor)
                           for factor in f.factors]
                read = {key: gated(key, table[key], lambda: structure.met(op))
                        for factor in factors for key in factor if key in table}
                settling = [factor for factor in factors if settled(factor, read)]
                if settling:
                    found.append(((direction, channel, sign, present), f.role, _exposure(settling[0]),
                                  carries_axis(f.term, UPPER_MARK)))
    return found


@cache
def _untagged() -> dict[str, frozenset]:
    """Exposure -> the (op kind, direction, role) of the upper_only-settled terms the typed run leaves untagged, over
    every op signature of the positivity graphs at their default assumptions."""
    table, defaults = attains_table(), {}
    ops = distinct_ops(((op, graph) for graph in (make() for make in GRAPHS) for op in graph.ops), defaults)
    found: dict[str, set] = {}
    for op, graph in ops:
        for call, role, exposure, tagged in _upper_terms(op, graph, _default_assumptions(graph, defaults), table):
            if not tagged:
                found.setdefault(exposure, set()).add((op.kind, call[0], role))
    return {exposure: frozenset(rows) for exposure, rows in found.items()}


# what the typed run does not tag yet (tags reach only `Claim.exponent` reads of UPPER claims): passthrough rows, the
# `Claim.unattained` readings (mix's weight gradient), and an EXACT claim's upper_only rows, helpers' coef / value reads
# among them (typing them moves transformer, moe and hourglass exponents, held for the rows' Stated mapping)
EXPOSED = frozenset({"passthrough row", "Claim.unattained reading (cut by unattained_inputs, untyped)",
                     "upper_only row of an EXACT or LOWER claim"})


def test_every_untagged_upper_only_term_is_a_listed_exposure():
    """Each upper_only-settled term the typed run leaves untagged is one of the `EXPOSED` kinds, each still present."""
    assert set(_untagged()) == EXPOSED


@pytest.mark.xfail(strict=True, reason="the `EXPOSED` kinds are untagged")
def test_no_upper_only_term_is_read_witnessed():
    """Every term an upper_only row types (at its op, gated on the op's structure) carries an upper-only tag: the typed
    run never reads it as a lower bound."""
    assert not _untagged()


def test_a_gradient_summed_over_consumers_rests_on_a_witness_or_a_stated_noncancellation():
    """The transformer's first attention norm feeds W_q, W_k and W_v. At training scale nothing witnesses its gradient's
    sum, so `consumer-sum noncancellation` is stated on the parameters upstream of it and on no parameter only
    downstream of it; at init each consumer passes its own fresh weight (`fresh_weight_conditioning_sum`): witnessed,
    under `random backward independence`, charged on the parameters upstream of it."""
    from tensor_engine import ADAM, Assumptions, derive_for
    from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE
    from tensor_engine.model_zoo.models import transformer
    from tensor_engine.solve import upstream_params

    def charged(d, name="consumer-sum noncancellation"):
        stated = next((s for s in d.stated if s.name == name), None)
        return d, stated, {name for name, items in d.param_stated.items() if stated in items}
    d, stated, params = charged(derive_for(transformer(), ADAM, Assumptions()))
    upstream = upstream_params([d.graph.tensors["ln_attn0"]]) & set(d.params)
    assert "ln_attn0: 3 consumers" in stated.reasons
    assert upstream <= params and "unembed" not in params
    init = derive_for(transformer(), ADAM, Assumptions(gradient_scale="init"))
    _, stated, _ = charged(init)
    assert "ln_attn0" not in stated.at and "embed: 2 consumers" in stated.reasons
    _, independence, params = charged(init, RANDOM_BACKWARD_INDEPENDENCE.name)
    assert independence is RANDOM_BACKWARD_INDEPENDENCE and upstream <= params


def test_a_lower_bound_row_is_built_only_from_witnessed_terms():
    """A nondegenerate or non-lazy row needs a `Lowered` (`bound_types.lower`), the only maker of one, which drops an
    upper-only tagged term and refuses where a consumer requires a witness and none is left."""
    from tensor_engine.bound_types import Lowered, lower
    from tensor_engine.desiderata import Desideratum
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE, Affine, Mono
    upper = ONE + Mono.of(**{f"{UPPER_MARK}0": 1})
    with pytest.raises(DerivationError, match="witnessed terms"):
        Desideratum("nondegenerate", (Affine(ONE),), "x read")
    for forged in (None, "bound_types.lower", object()):
        with pytest.raises(DerivationError, match="built only by"):
            Lowered((ONE,), "x read", forged)
    with pytest.raises(DerivationError, match="no witnessed lower bound"):
        lower([upper], "x read", required=True)
    assert lower([upper], "x read") is None and lower([upper, ONE], "x read").terms == (ONE,)
    n = Affine(Mono.of(width=1))
    witness = lower([n], "x read")
    row = Desideratum("non_lazy", (-n,), "x read", witness=witness, form=lambda term: (-term,))
    assert row.witness is witness and row.mapped(lambda a: a + n).alternatives == (-n + n,)
    with pytest.raises(DerivationError, match="not built from its witnessed terms"):
        Desideratum("non_lazy", (n,), "x read", witness=witness, form=lambda term: (-term,))
    with pytest.raises(DerivationError, match="not built from its witnessed terms"):
        dataclasses.replace(row, alternatives=(n,))
    with pytest.raises(DerivationError, match="witnessed terms"):
        Desideratum("non_lazy", (-n,), "x read", witness=witness)
    with pytest.raises(DerivationError, match="witnessed terms"):
        Desideratum("imposed_scale", (Affine(ONE),), "x imposed")


def test_a_divisor_is_one_witnessed_term():
    """A negative read takes a tensor's exact scale only from `bound_types.Divisors`, which holds one witnessed term
    (`lower`); an upper-only exact form is not stored (the read falls back to a held or previous-solve value)."""
    from tensor_engine.bound_types import Divisors, lower, typed
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE, Affine, Mono
    divisors = Divisors()
    with pytest.raises(DerivationError, match="one witnessed term"):
        divisors["x"] = Affine(ONE)
    with pytest.raises(DerivationError, match="one witnessed term"):
        divisors["x"] = lower([ONE, Mono.of(width=1)], "divisor x")
    for mutation in (lambda: divisors.update(x=Affine(ONE)), lambda: divisors.setdefault("x", Affine(ONE))):
        with pytest.raises(DerivationError, match="one witnessed term"):
            mutation()
    assert lower(typed([ONE], True), "divisor x") is None
    divisors["x"] = lower(typed([ONE], False), "divisor x")
    assert divisors["x"].terms == (ONE,)


def test_a_quantity_is_two_sided_only_where_its_type_is_exact():
    """`bound_types.QuantityType`, what `bounds.bounds` reads: UPPER along an axis where the witnessed part falls short
    of the value (a floor where the upper-only rest is shown below it), not along an axis a depth sum's count does not
    grow on, nor along one the gradient scale discounts every counted unattained reading on."""
    from fractions import Fraction
    from tensor_engine.bound_types import QuantityType
    from tensor_engine.exponents import ONE, Mono
    n = Mono.of(width=1)
    change = QuantityType(n, ONE, "change", rest=-n)
    assert change.upper("width") and change.floor("width") == ONE and not change.upper("depth")
    assert QuantityType(n, ONE, "change", rest=n).floor("width") is None
    depth_sum = QuantityType(n, None, "depth sum", rest=n, count=Mono.of(depth=1))
    assert not depth_sum.upper("width") and depth_sum.upper("depth") and depth_sum.floor("depth") is None
    counted = QuantityType(n, None, "gradient", discounted=(Mono.of(width=Fraction(-1, 2)),))
    assert not counted.upper("width") and counted.upper("depth")


def _zero_init_logits(cut: bool):
    """A zero-init lookup's logits (its grown size an exact `linear_lookup` reading) read by a Sinkhorn, whose step
    derivative (an upper_only backward row) leaves the lookup's gradient an upper bound, or by a tanh: attained."""
    from tensor_engine import Graph
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    tokens = g.input("tokens", vocab)
    logits = g.linear(tokens, (n, n), "W_logits", zero_init=True)
    x = g.norm(g.linear(tokens, d, "embed"), "ln0", gain=False)
    weights = g.sinkhorn(logits, n, n, "B") if cut else g.act(logits, "tanh", "B")
    g.loss(g.linear(g.norm(g.mix(weights, g.linear(x, (n, n, d), "W_x"), (n, n), "read"), "ln"), vocab, "head"))
    return g


@pytest.mark.parametrize("cut", [False, True], ids=["attained", "weak"])
def test_a_grown_size_is_witnessed_only_where_its_gradient_is(cut, monkeypatch):
    """A zero-init writer's forward scale is its update's size: where that update's gradient is only an upper bound
    (`Derivation.unattained_grads`) its divisor, its read and its non-lazy row are built from no witnessed term."""
    from tensor_engine import ADAM, derive_for, solve
    from tensor_engine.bound_types import lower
    built = {}

    def recorded(terms, use, required=False):
        out = lower(terms, use, required)
        built.setdefault(use, out is not None)
        return out
    monkeypatch.setattr(solve, "lower", recorded)
    d = derive_for(_zero_init_logits(cut), ADAM)
    assert ("W_logits" in d.unattained_grads[0]) == cut
    uses = ("divisor W_logits", "W_logits is Theta(1) in training (read by B)",
            "W_logits's own change is not below its init scale")
    assert {use: built[use] for use in uses} == dict.fromkeys(uses, not cut)


def _summed(branch: str | None):
    """W's output read by a ``branch`` activation beside a scaled-down tanh (the branch is the larger gradient
    contribution), or twice by one product (``branch`` None)."""
    from tensor_engine import Graph, Mono
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    t = g.linear(g.input("x", d_in, encoding="dense"), n, "W")
    if branch is None:
        h = g.mul(t, t, "sq")
    else:
        h = g.add(g.act(t, branch, "a"), g.scale(g.act(t, "tanh", "b"), Mono.of(width="-1/2"), "small"), "sum")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


@pytest.mark.parametrize("branch, stated", [("relu", None), ("softplus", "W: 2 consumers"),
                                            (None, "W: 1 consumers, 2 uses")])
def test_a_consumer_sum_is_witnessed_only_by_a_witnessed_dominant_part(branch, stated):
    """A contribution strictly above the others witnesses the sum only through its witnessed part: relu's backward is
    attained (`act_backward_lower`), softplus's an upper_only row, so its larger contribution witnesses nothing. A
    tensor read twice by one op sums two uses of one consumer: nothing witnesses it."""
    from tensor_engine import ADAM, derive_for
    d = derive_for(_summed(branch), ADAM)
    found = next((s for s in d.stated if s.name == "consumer-sum noncancellation"), None)
    assert (found is None) if stated is None else (found.at, found.reasons) == (("W",), (stated,))
