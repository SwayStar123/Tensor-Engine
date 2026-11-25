"""Attainment as a type system (`bound_types`): every claim a primitive rule reads declares its bound type
(`Claim.bounds`), and no term an upper-only ATTAINS row types is read witnessed."""
from __future__ import annotations

import pytest

from tensor_engine import rules
from tensor_engine.bound_types import UPPER_MARK, tagging
from tensor_engine.claims import CLAIMS
from tensor_engine.claims.attainment import (InitStructure, Key, Symbolic, Unattained, attains_table, gated,
                                             settled)
from tensor_engine.claims.core import shifted
from tensor_engine.exponents import carries_axis
from tensor_engine.onset import zero_at_init
from tests.test_claims_positivity import (GRAPHS, _calls, _default_assumptions, _param_variants, distinct_ops,
                                          returned)  # noqa: F401  (`returned`: every key the rules return)


def test_every_claim_a_rule_reads_declares_its_bounds(returned):
    """The claims behind every term the rules return, over the positivity graphs and configurations, declare what
    their Lean conclusion pins: a term's type starts from its claim's."""
    read = {key[2] for key in returned} - {"passthrough"}
    assert not sorted(name for name in read if CLAIMS[name].bounds is None)


def _upper_terms(op, graph, a, table):
    """(call, role) of every term a rule call returns at op on symbolic inputs that rests on a factor every alternative
    of which is upper_only at op (`attainment.gated`), and whether the typed run tagged it."""
    structure = InitStructure(graph, *zero_at_init(graph, set()))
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
                if any(settled(factor, read) for factor in factors):
                    found.append(((direction, channel, sign, present), f.role, carries_axis(f.term, UPPER_MARK)))
    return found


@pytest.mark.xfail(strict=True, reason="tags reach only `Claim.exponent` reads of UPPER claims (`Unattained.terms`). "
                   "Untagged: an EXACT claim's upper_only rows (typing them moves transformer, moe and hourglass "
                   "exponents, held for the rows' Stated mapping), among them those a helper reads by `coef` / `value` "
                   "(aligned_ / independent_update_action, linear_init_forward, equicorrelated_sum: a Fraction carries "
                   "no tag; no UPPER claim is read so); passthrough rows; mix's weight gradient, read under "
                   "COEFFICIENT_GRADIENT_INDEPENDENCE")
def test_no_upper_only_term_is_read_witnessed():
    """Every term an upper_only row types (at its op, gated on the op's structure) carries an upper-only tag, over every
    op signature of the positivity graphs at their default assumptions: the typed run never reads it as a lower
    bound."""
    table, defaults = attains_table(), {}
    ops = distinct_ops(((op, graph) for graph in (make() for make in GRAPHS) for op in graph.ops), defaults)
    untagged = sorted({(op.kind, call[0], role) for op, graph in ops
                       for call, role, tagged in _upper_terms(op, graph, _default_assumptions(graph, defaults), table)
                       if not tagged})
    assert not untagged


def test_a_gradient_summed_over_consumers_rests_on_a_witness_or_a_stated_noncancellation():
    """The transformer's first attention norm feeds W_q, W_k and W_v. At training scale nothing witnesses its gradient's
    sum, so `consumer-sum noncancellation` is stated on the parameters upstream of it and on no parameter only
    downstream of it; at init each consumer passes its own fresh weight (`fresh_weight_conditioning_sum`): witnessed."""
    from tensor_engine import ADAM, Assumptions, derive_for
    from tensor_engine.model_zoo.models import transformer
    from tensor_engine.solve import upstream_params

    def charged(a):
        d = derive_for(transformer(), ADAM, a)
        stated = next((s for s in d.stated if s.name == "consumer-sum noncancellation"), None)
        return d, stated, {name for name, items in d.param_stated.items() if stated in items}
    d, stated, params = charged(Assumptions())
    assert "ln_attn0 (3 consumers)" in stated.statement
    assert upstream_params([d.graph.tensors["ln_attn0"]]) & set(d.params) <= params and "unembed" not in params
    _, stated, _ = charged(Assumptions(gradient_scale="init"))
    assert "ln_attn0" not in stated.statement and "embed (2 consumers)" in stated.statement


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
    with pytest.raises(DerivationError, match="built only by"):
        Lowered((ONE,), "x read")
    with pytest.raises(DerivationError, match="no witnessed lower bound"):
        lower([upper], "x read", required=True)
    assert lower([upper], "x read") is None and lower([upper, ONE], "x read").terms == (ONE,)
    witness = lower([ONE], "x read")
    assert Desideratum("non_lazy", (Affine(ONE),), "x read", witness=witness).witness is witness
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
