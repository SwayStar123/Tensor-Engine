"""An eps sized on a gradient the derivation bounds only above as a possible cancellation remainder
(`assumptions.UPPER_ONLY_EPS`): which parameters state it (from the unattained claims' structure, `Claim.cancels`), and
how their first update rows read it (`validate._update_checks`)."""
from dataclasses import replace

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine import validate as V
from tensor_engine.assumptions import UNCROSSED_DAMPING, UPPER_ONLY_EPS
from tensor_engine.bounds import UPPER
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.solve import cancelling_reasons, unattained_reasons
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, conformance
from tests.plants.first_step import _crossing, _row, _update_args, _updated
from tests.plants.validate import _mlp_measured
from tests.test_conformance import MLP_KWARGS, _nonpositive_exp
from tests.test_streammix import conformance_derivation


def test_a_mixing_gradient_may_cancel_and_a_softplus_derivative_bound_may_not():
    """The mixing's gradient rests on sums whose equal-order terms can cancel (the coefficient gradient's mean term, the
    Sinkhorn backward's gauge parts): its rule states `UPPER_ONLY_EPS`. Softplus' derivative bound attenuates without
    cancelling: below it no rule does."""
    mixing = conformance_derivation(ADAM)
    rules = parameterize(mixing, ADAM)
    for name in ("W_res", "S_res"):
        assert set(cancelling_reasons(mixing, name)) == {"coefficient_gradient", "sinkhorn_step_derivative"}
        assert UPPER_ONLY_EPS in rules[name].assumes
    softplus = derive_for(_nonpositive_exp(), ADAM)
    rules = parameterize(softplus, ADAM)
    for name in ("W0", "b0"):
        assert unattained_reasons(softplus, name) == ("act_softplus_backward",)
        assert cancelling_reasons(softplus, name) == () and UPPER_ONLY_EPS not in rules[name].assumes


def _stopped_sinkhorn() -> Graph:
    """`_nonpositive_exp` with a Sinkhorn projection of its stopped hidden state mixing that state back in."""
    g = Graph()
    d_in, n, d_out, k = g.dim("in"), g.dim("hidden", width=1), g.dim("out"), g.dim("k")
    h = g.input("x", d_in)
    for i in range(2):
        soft = g.act(g.bias(g.linear(h, n, f"W{i}"), f"b{i}"), "softplus", name=f"s{i}")
        h = g.act(g.scale(soft, Mono(), f"n{i}", base_factor=-1.0), "exp", name=f"e{i}")
    b = g.sinkhorn(g.linear(g.stop_gradient(h, "stopped"), (k, k), "W_sk"), k, k, "B")
    h = g.add(h, g.mix(b, g.linear(h, (k, k, n), "V"), (k, k), "mixed"), "h")
    g.loss(g.bias(g.linear(h, d_out, "W_out"), "b_out"), CROSS_ENTROPY)
    return g


def test_a_cancelling_claim_on_a_stopped_path_leaves_the_softplus_updates_two_sided():
    """The Sinkhorn backward cuts an edge below the softplus parameters, but on a stopped path: no gradient of theirs
    passes it, so it is no cancellation of theirs (`Derivation.cancelling`) and their updates stay two-sided. The
    Sinkhorn logits' own weight, which its live path reaches at its order, states `UPPER_ONLY_EPS`."""
    graph = _stopped_sinkhorn()
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    below = {f"{kind}{i}" for kind in "Wb" for i in range(2)}
    for name in below:
        assert set(unattained_reasons(d, name)) == {"act_softplus_backward", "sinkhorn_step_derivative"}
        assert cancelling_reasons(d, name) == () and UPPER_ONLY_EPS not in rules[name].assumes
    assert cancelling_reasons(d, "W_sk") == ("sinkhorn_step_derivative",) and UPPER_ONLY_EPS in rules["W_sk"].assumes
    checks = conformance(graph, ADAM, "width", **{**MLP_KWARGS, "base": {**MLP_KWARGS["base"], "k": 4}})
    sides = {c.name: c.side for c in checks if c.quantity == "update"}
    assert {name: sides[name] for name in below} == dict.fromkeys(below) and sides["W_sk"] == "upper", sides


def test_a_damping_crossing_over_the_ratios_leaves_a_remainders_row_undetermined(monkeypatch):
    """|g| / eps = 1 - 0.99 r0 / r: the eps is right, but the damping weakens across the ratios, so the step rises past
    its undamped ceiling. A remainder's gradient against its eps is not derived, so `damped_crossings` locating no
    crossover does not resolve it: the excess is undetermined, not a failure, as is a located crossover."""
    real, reached = V.damped_crossings, []
    monkeypatch.setattr(V, "damped_crossings", lambda *args: reached.append(args) or real(*args))
    row = _row(_updated(_crossing, remainders=frozenset({"W_h1"})), "W_h1")
    # the update rows locate the derivation's own crossovers for the remainder alone (the damped rows' carry a step)
    assert [args[1] for args in reached if len(args) == 5] == ["W_h1"], reached
    assert real(*reached[-1]) == [] and row.undetermined is not None, row
    assert UPPER_ONLY_EPS.name in row.undetermined and "exceeds its undamped" in row.undetermined, row
    assert _row(_updated(_crossing, remainders=frozenset()), "W_h1").failure(SMALL_SIZES, ERROR_RATE) is not None
    crossed = _row(_updated(_crossing, remainders=frozenset({"W_h1"}), crossed=("a located crossover",)), "W_h1")
    assert crossed.undetermined is not None and "a located crossover" in crossed.undetermined


def test_an_eps_outgrowing_its_first_gradient_states_uncrossed_damping():
    """An eps outgrowing the first gradient it damps only lowers the step under `UNCROSSED_DAMPING`, which its row
    states; a remainder's row does not (it rests on no uncrossed damping: its excess is undetermined)."""
    d, rules, axis, ratios, data, checks, grads, executed, _ = _update_args(_mlp_measured)
    r = d.params["W_h1"]
    outgrown = replace(d, params={**d.params, "W_h1": replace(r, eps_gradient=grads.params["W_h1"].grad
                                                              + Mono.of(width=1))})
    for remainders, premise in ((frozenset(), UNCROSSED_DAMPING), (frozenset({"W_h1"}), UPPER_ONLY_EPS)):
        row = _row(V._update_checks(outgrown, rules, axis, ratios, data, checks, grads, executed, remainders), "W_h1")
        assert row.bound.side == UPPER and premise in row.stated, row
        assert (UNCROSSED_DAMPING in row.stated) == (premise is UNCROSSED_DAMPING), row
