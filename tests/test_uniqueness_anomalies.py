"""Why the uniqueness analysis found what it found (docs/findings.md 2026-10-03 "Is the derived parameterization
unique?", explained in 2026-10-04): the two anomalies, each pinned by the rows that bind and by interventions that
remove or add the responsible structure and show the trade-off appear or disappear as the explanation predicts.

Run without the desiderata (`Assumptions(desiderata=())`: the pure upstream-first order that analysis studied). A
*choice* is a pivot that no symmetry moves: lowering it raises a later objective (`uniqueness.Tradeoff`).

1. Grouped K / V (GQA) removes the attention branch's depth trade-off on the depth axis alone but not on depth +
   width. Depth alone: K has a width exponent (a fixed number of kv heads makes its projection readout-like, sigma
   n^-1), so the norm after it reads an input whose exact scale is not 1; the LP's norm rule (`Norm.delta`) uses the
   relative change `gain + dx - x` only if that scale is exactly 1 on every axis (its row coefficients cannot differ
   per axis) and the saturated bound `gain` otherwise, which has no mu in it: the branch's change through the scores
   is then init-only and bounds alpha[res_attn] <= -1 whatever the block's mu are. Depth + width: that chain has
   width slack +1/2 (the attention output carries V's scale n^-1/2), which the combined variable spends: the
   trade-off returns, on a ray whose depth part is still determined.
2. nGPT's bounded sigma[unembed]: logits at init need sigma[unembed] <= -1/2 (the normalised stream is exactly unit
   scale), and the readout reads the stream's change coherently (its derived built share is 0,
   `Assumptions.propagation`): Dprop[unembed] = S + sigma[unembed] + 1 <= 0 with S the stream's change, which the embedding and the steps' updates set. The order
   maximises those first (S = 0), leaving sigma[unembed] = -1; lowering them all by 1/2 buys sigma[unembed] = -1/2.
   The alternative keeps every tensor O(1): logits start Theta(1) instead of n^-1/2, the stream, embedding and blocks
   move n^-1/2 less per step, the gradients of the embedding and the steps are n^1/2 larger.
"""
from fractions import Fraction
from unittest import mock

import pytest

from tensor_engine import ADAM, Assumptions, Mono, derive_for, solve
from tensor_engine import uniqueness as uq
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.assumptions import Propagation
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import deep_transformer

F = Fraction
OFF = Assumptions(desiderata=())


def _choices(graph, assumptions=OFF, **kw) -> dict[str, set]:
    d = derive_for(graph, ADAM, assumptions, init_independent_of=("depth",), **kw)
    return {uq.axis_name(s.call.axis): {(str(t.objective), str(t.partner)) for t in s.tradeoffs}
            for s in d.uniqueness().solves}


def _space(graph, axis, assumptions=OFF):
    d = derive_for(graph, ADAM, assumptions, init_independent_of=("depth",))
    calls = sc.capture(lambda: solve.derive(d.graph, d.assumptions, *d.derived_with))
    (call,) = [c for c in calls if uq.axis_name(c.axis) == axis]
    cert = sc.certify(call, "x")
    return d, call, cert, uq.Space(cert)


def _alone(space, name) -> Fraction:
    """The maximum of a variable with only the pins fixed (every objective free)."""
    return F(space.poly.maximize({space.cert.names.index(name): 1.0}, space.pins).value).limit_denominator(100)


def _binding(space, name) -> list[str]:
    cert = space.cert
    dual = sc.exact_dual(space.poly, space.pins, {cert.names.index(name): F(1)})
    return [cert.whys[r] for r in dual]


# ----- 1. GQA ------------------------------------------------------------------------------------------

MLP_CHOICE = ("mu[ln_mlp]", "alpha[res_mlp]")
ATTN_CHOICE = ("mu[ln_attn]", "alpha[res_attn]")


def test_the_branch_multiplier_is_a_choice_without_the_desiderata_and_determined_with_them():
    base = _choices(deep_transformer())
    assert base["depth"] == {ATTN_CHOICE, MLP_CHOICE} == base["depth+width"]
    both = _choices(deep_transformer(), Assumptions())
    assert all(not found for found in both.values())          # non-laziness decides alpha = 1: no choice left


def test_gqa_depth_only_the_mlp_branch_is_a_choice():
    gqa = _choices(deep_transformer(kv_groups=True))
    assert gqa["depth"] == {MLP_CHOICE}
    assert gqa["depth+width"] == {("mu[ln_attn]", "mu[W_o]"), MLP_CHOICE}


def test_k_is_readout_like_so_the_norm_after_it_reads_a_scale_other_than_one():
    base = derive_for(deep_transformer(), ADAM, OFF, init_independent_of=("depth",))
    gqa = derive_for(deep_transformer(kv_groups=True), ADAM, OFF, init_independent_of=("depth",))
    assert base.forward["W_k"] == ONE
    assert gqa.forward["k_rep"] == gqa.forward["W_k"] == Mono.of(width="-1/2") and gqa.params["W_k"].sigma == Mono.of(width=-1)


def test_the_binding_rows_on_depth():
    """Alone, alpha[res_attn] is limited by the init sum over blocks (L^-1/2) in the plain model: a trade-off with the
    block's mu. In GQA it is limited by the change chain through the saturated norm, whose rows hold no mu of the
    block (`Frozen` rows: built from the previous solve's scales), at L^-1: determined."""
    _, _, cert, space = _space(deep_transformer(), "depth")
    assert _binding(space, "alpha[res_attn]") == ["branches of res_attn summed over depth stay within the stream's "
                                                 "scale at init"]
    assert _alone(space, "alpha[res_attn]") == F(-1, 2) > cert.point[cert.names.index("alpha[res_attn]")]
    _, _, cert, space = _space(deep_transformer(kv_groups=True), "depth")
    chain = _binding(space, "alpha[res_attn]")
    assert "term of Dlocal[k_norm]" in chain and "change of stream stream" in chain
    assert not any("branches of res_attn" in why for why in chain)
    assert _alone(space, "alpha[res_attn]") == F(-1) == cert.point[cert.names.index("alpha[res_attn]")]
    saturated = [r for r, why in enumerate(cert.whys) if why == "term of Dlocal[k_norm]"]
    assert saturated and all(r in cert.frozen for r in saturated)
    assert all(cert.names[i].startswith(("sigma", "Dlocal", "F", "alpha", "S")) for r in saturated
               for i in cert.rows[r][0])                     # no mu in the saturated norm row


def test_the_norms_saturated_rule_decides_the_depth_trade_off():
    """Intervene on the rule: reading every input a rule divides by (a norm's) as exactly unit scale brings GQA's
    attention trade-off back on depth; reading it as n^-1/2 removes the plain model's."""
    def reading(graph, scale):
        normed = {op.inputs[0].name for op in graph.ops if op.kind == "norm"}

        def known_reads(self, expr):
            self.known = {**self.known, **dict.fromkeys(normed, scale)}
            return real(self, expr)
        return known_reads

    real = solve._LPContext._known_reads
    g = deep_transformer(kv_groups=True)
    with mock.patch.object(solve._LPContext, "_known_reads", reading(g, ONE)):
        assert _choices(g)["depth"] == {ATTN_CHOICE, MLP_CHOICE}
    g = deep_transformer()
    with mock.patch.object(solve._LPContext, "_known_reads", reading(g, Mono.of(width="-1/2"))):
        assert _choices(g)["depth"] == {MLP_CHOICE}


def test_the_depth_plus_width_trade_off_spends_a_width_slack_of_one_half():
    """Per axis, GQA's alpha[res_attn] alone is -1 on depth and -1/2 on depth + width: the difference is the width slack
    of the change chain, V's scale n^-1/2 (the attention output is read through `v_rep`). The plain model's depth +
    width is its depth bound with no slack."""
    for kv_groups, slack in ((False, 0), (True, F(1, 2))):
        g = lambda: deep_transformer(kv_groups=kv_groups)
        d, _, _, space = _space(g(), "depth")
        _, _, _, joint = _space(g(), "depth+width")
        assert _alone(joint, "alpha[res_attn]") - _alone(space, "alpha[res_attn]") == slack
        if kv_groups:
            assert slack == -d.forward["v_rep"].get("width")


def test_without_the_multiplier_free_on_width_gqa_still_trades_on_depth_plus_width():
    """The slack is spent by any variable free on width: restricting alpha[res_attn] to depth leaves the trade-off,
    on mu[W_o] (its width exponent is as free)."""
    g = deep_transformer(kv_groups=True)
    for op in g.free_scales:
        if op.output.name == "res_attn":
            op.attrs["free_axes"] = ("depth",)
    assert {partner for _, partner in _choices(g)["depth+width"]} == {"mu[W_o]", "alpha[res_mlp]"}


# ----- 2. nGPT -----------------------------------------------------------------------------------------

def _ngpt():
    return deep_transformer(stream="normalized")


def test_ngpts_readout_is_a_bounded_choice_without_the_desiderata():
    assert _choices(_ngpt())["width"] == {("mu[embed]", "sigma[unembed]")}
    d = derive_for(_ngpt(), ADAM, OFF, init_independent_of=("depth",))
    (t,) = [t for s in d.uniqueness().solves for t in s.tradeoffs if s.call.axis == "width"]
    assert (t.engine, t.gain) == (F(0), F(-1, 2)) and d.params["unembed"].sigma == Mono.of(width=-1)
    assert t.competitors == {v: F(-1, 2) for v in t.competitors} and {str(v) for v in t.competitors} == {
        "mu[embed]", "sigma[step_attn]", "mu[step_attn]", "sigma[step_mlp]", "mu[step_mlp]"}


def test_ngpts_binding_rows():
    """Alone, sigma[unembed] is capped at -1/2 by the logits at init (the unit stream times the readout's CLT sum). The
    order's -1 is the coherent propagated change: a unit stream whose change S is at least the step's update."""
    _, _, cert, space = _space(_ngpt(), "width")
    assert _alone(space, "sigma[unembed]") == F(-1, 2)
    assert _binding(space, "sigma[unembed]") == ["term of F[res_mlp]", "term of F[unembed]", "unembed is O(1) at init"]
    (step,) = [dual for t, dual in cert.steps if cert.names[t] == "sigma[unembed]"]
    assert [cert.whys[r] for r in step] == ["term of F[embed_norm]", "term of F[stream]", "change of stream stream",
                                           "term of Dprop[unembed]", "unembed changes by O(1) per step"]


def test_the_readouts_coherent_reading_of_the_stream_change_is_what_binds():
    """Read the readout's propagated change as a CLT sum instead (nothing built: `Propagation(default=None)`): the trade-off is
    gone and sigma[unembed] = -1/2, logits Theta(1) at init, with the stream moving by Theta(1)."""
    d = derive_for(_ngpt(), ADAM, Assumptions(desiderata=(), propagation=Propagation(default=None)),
                   init_independent_of=("depth",))
    assert d.params["unembed"].sigma == Mono.of(width="-1/2") and d.forward["unembed"] == ONE
    assert all(("mu[embed]", "sigma[unembed]") not in c for c in _choices(_ngpt(), d.assumptions).values())


def test_the_alternative_keeps_everything_o1_logits_start_larger_and_the_stream_moves_less():
    """What the bounded trade-off implies for HyperP's unembedding (docs/findings.md, "may let logits grow as
    sqrt(width)"): at the alternative nothing exceeds O(1) (stability still holds). The logits are Theta(1) at init
    instead of n^-1/2 (they do not grow beyond it), the stream, embedding and blocks move n^-1/2 less per step, and the
    gradients of the embedding and the steps are n^1/2 larger (Adam's eps). No stable point has sigma[unembed] above
    -1/2, so a readout of width-independent init (sigma = 0: logits n^1/2 at init, as in the ArchScale code) is stable
    for no choice of the other scales."""
    d = derive_for(_ngpt(), ADAM, OFF, init_independent_of=("depth",))
    (t,) = [t for s in d.uniqueness().solves for t in s.tradeoffs if s.call.axis == "width"]
    assert t.effects["forward[unembed]"] == F(1, 2)
    assert {k: v for k, v in t.effects.items() if k.startswith("delta[")} == {
        f"delta[{n}]": F(-1, 2) for n in ("embed", "embed_norm", "res_attn", "res_mlp", "stream")}
    assert {k: v for k, v in t.effects.items() if k.startswith("grad[")} == {
        "grad[embed]": F(1, 2), "grad[step_attn]": F(1, 2), "grad[step_mlp]": F(1, 2)}
    _, _, cert, space = _space(_ngpt(), "width")
    assert _alone(space, "sigma[unembed]") == F(-1, 2) < 0
    assert F(space.poly.maximize({cert.names.index("F[unembed]"): 1.0}, space.pins).value).limit_denominator(100) <= 0


def test_non_laziness_resolves_the_readout_choice():
    """With the desiderata the embedding and the steps must stay non-lazy, which holds their update scales: sigma[unembed]
    is determined at -1 on width, no choice."""
    d = derive_for(_ngpt(), ADAM, init_independent_of=("depth",))
    assert d.params["unembed"].sigma == Mono.of(width=-1) and d.undetermined() == [] and d.unmet() == {}
    assert uq.Var("sigma", "unembed") in [v for s in d.uniqueness().solves if s.call.axis == "width"
                                          for v in s.determined]


def test_the_pre_norm_stream_has_the_same_choice_on_width():
    """The same mechanism in the pre-norm model (what the first analysis read as an unbounded gauge with ln_f): without
    non-laziness, lowering the embedding's update lets the readout's init rise."""
    assert ("mu[embed]", "sigma[unembed]") in _choices(deep_transformer())["width"]
