"""Sequence-length axis: attention averaging over T key positions (the muS observation)."""
import math
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Mono, derive, derive_for, parameterize, validate
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.graph import AVERAGED, Count, Reduction
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import mono_max
from tensor_engine.provenance import across_overlaps, along_ray, core_overlaps
from tensor_engine.primitives.base import stored_std
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.validate import Check

from tensor_engine.model_zoo.models import attention_block

from tests.known_misses import listed
from tests.slope_null import expected_miss

from .slope_checks import ratio_check, ratio_seeds, slope_check
from .lean_runner import requires_lean

T = lambda p: Mono.of(seq=p)  # noqa: E731
N = lambda p: Mono.of(width=p)  # noqa: E731


@lru_cache(maxsize=None)
def _token_read(assumptions, **options):
    """Share the identical default and independent controls across the score-factor and width checks."""
    return derive(attention_block(**options), assumptions)


@pytest.mark.parametrize("score_factor", [1., 100.])
def test_fixed_head_gaussian_overlap_explicitly_assumes_the_missing_moment_regime(score_factor):
    """The review's scalar-head counterexample must never be reported as an unconditional Gaussian theorem."""
    from tensor_engine.assumptions import GAUSSIAN_SCORE_MOMENT_REGIME, Rung, SCORE_REMAINDER
    g = attention_block(seq=N(1), vocab=N(3))
    g.tensors["scores"].producer.attrs["base_factor"] = score_factor
    d = derive(g)
    assert g.tensors["W_q"].dims[-1].size == Mono()
    assert d.forward["scores"] == Mono()
    assert d.forward["attn"] - d.forward["W_v"] == N("-1/2")
    assert GAUSSIAN_SCORE_MOMENT_REGIME in d.stated and SCORE_REMAINDER in d.stated
    assert GAUSSIAN_SCORE_MOMENT_REGIME.rung == Rung.STATED
    text = GAUSSIAN_SCORE_MOMENT_REGIME.statement
    assert "head_dim > 32 s_0 eventually" in text and "lambda <= s_0" in text
    assert "not checked from exponents or base constants" in text
    assert "bounded-score theorem does not prove that case" in SCORE_REMAINDER.statement
    independent = _token_read(Assumptions(), seq=N(1), vocab=N(3), own_values=True)
    assert GAUSSIAN_SCORE_MOMENT_REGIME not in independent.stated


@pytest.mark.parametrize("beta,shrink", [("1", "-1/2"), ("13/20", "-13/40"), ("0", "0")])
def test_attention_output_at_init_shrinks_with_independent_values(beta, shrink):
    """Uniform attention at init averages T values of dense features of their own (ids share a mean: read coherent);
    T^beta independent ones shrink it by T^-beta/2."""
    d = derive(attention_block(own_values=True, value_encoding="dense"), Assumptions(value_independence=beta))
    assert d.forward["attn"] - d.forward["W_v"] == T(shrink)
    assert d.issues == [] and d.lazy() == {}


@pytest.mark.parametrize("beta, common", [("1", "-1/2"), ("13/20", "-13/40"), ("0", "0")])
def test_attention_over_maps_of_one_token_input_reads_its_score_value_covariance(beta, common):
    """q, k and v of one normed token lookup meet across the keys (`Dependence.across`): the read is the values' common
    part (seq^-beta/2) or the score-value covariance sd(scores) P^1/2, P ~ max(1 / vocab, 1 / d_model) over the
    lookup's rows (`overlap.decide`); a vocabulary growing like the width gives P^1/2 = d_model^-1/2,
    Theta(1) scores here: max(seq^-beta/2, width^-1/2), decided at the exponent level (no issue)."""
    d = derive(attention_block(vocab=N(1)), Assumptions(value_independence=beta))
    assert d.forward["scores"] == Mono()
    assert d.forward["attn"] - d.forward["W_v"] == mono_max([T(common), d.forward["scores"] + N("-1/2")])
    assert d.issues == []


@pytest.mark.parametrize("beta", ["1", "13/20", "0"])
def test_attention_over_a_fixed_vocabulary_keeps_its_values_scale(beta):
    """Over a fixed vocabulary two positions share an id with chance 1 / vocab = Theta(1), so P >= 1 / vocab is Theta(1)
    and the score-value covariance keeps sd(scores) = Theta(1) of the values' scale, decided (no issue).
    A raw-torch draw at vocab 8, causal rows, d = 32, 128, 512 measured rms(attn) / rms(v) 0.50, 0.48, 0.48 (the d^-1/2
    read: 0.18, 0.09, 0.04)."""
    d = _token_read(Assumptions(value_independence=beta))
    assert across_overlaps(attention_block()) == (("attn", Mono()),)
    assert d.forward["scores"] == Mono() and d.forward["attn"] == d.forward["W_v"] and d.issues == []


@pytest.mark.parametrize("vocab, mean", [(None, Mono()), (N("1/2"), N("-1/4")), (N(3), N("-1/2"))])
def test_lookup_collisions_floor_the_mean_even_when_scores_shrink(vocab, mean):
    """m includes pi, independently of lambda: o/v ~ max(T^-1/2, sqrt(pi), sd(scores) sqrt(P))."""
    g = attention_block(grow="head_dim", seq=N(1), vocab=vocab)
    d = derive(g)
    assert core_overlaps(g)["attn"][1] == -(vocab or Mono())
    assert d.forward["scores"] == N("-1/2")
    assert d.forward["attn"] - d.forward["W_v"] == mean
    assert d.issues == []


@requires_lean
def test_mean_collision_is_decided_by_the_core_and_the_lean_rule_uses_it():
    from tensor_engine import rules
    from .rulecheck_differential_shared import _call, _mismatches
    g = attention_block(grow="head_dim", seq=N(1))
    op = g.tensors["attn"].producer
    queries = {}
    for law, collision in ((None, "1"), ("rescaled", "_")):
        g.params["ln"].init_law = law
        floors = tuple((name, floor) for name, (_, floor) in core_overlaps(g).items() if floor is not None)
        a = Assumptions(init_coherent=((g.tensors["attn"], (AVERAGED,)),), across_overlaps=(("attn", Mono()),),
                        mean_collisions=floors)
        query, expected = _call({"forward": rules.forward}, "forward", op,
                                [N(-1), Mono(), N("-1/2")], [], None, None, None, None, a, "shared")
        assert f" mean_collision={collision} " in query
        assert expected == ((Mono() if law is None else N("-1/2"),), (), ())
        queries[query] = expected
    assert _mismatches(queries) == []
    dropped = {query.replace("mean_collision=1", "mean_collision=_"): expected
               for query, expected in queries.items() if " mean_collision=1 " in query}
    assert _mismatches(dropped)  # omitting the structural field must be detectable


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("width", [16, 64])
def test_executed_fixed_vocabulary_retains_its_table_mean_with_small_scores(width):
    """Eight orthogonal sign patterns cancel every cross-row term exactly: mean-square read/value = 1/V.
    Small nonzero scores execute the uniform limit; its error is bounded by exp(2 max|z|) - 1, without a slope gate.
    """
    torch.manual_seed(105)
    g = attention_block(grow="head_dim", seq=N(1))
    g.tensors["scores"].producer.attrs["base_factor"] = 1e-10
    d = derive_for(g, ADAM)
    assert d.forward["attn"] == d.forward["W_v"] and d.issues == []
    model = GraphModel(g, d, parameterize(d, ADAM),
                       Shape(dict(vocab=8, d_model=width, heads=1, head_dim=width), AxisRatios(), {})).double()
    signs = torch.ones(1, 1, dtype=torch.float64)
    for _ in range(3):
        signs = torch.cat((torch.cat((signs, signs), 1), torch.cat((signs, -signs), 1)), 0)
    tokens = (torch.arange(width) % 8).unsqueeze(0)
    embed = model.params[model.key("embed", 0)]
    original = embed.detach().clone()
    output_energy, mean_energy, value_energy, error_bound = 0., 0., 0., 0.
    with torch.no_grad():
        for sign in signs:
            embed.copy_(original * sign)
            _, recorded = model(tokens, record=True)
            values = recorded["W_v"][0]
            mean, output = values.mean(1), recorded["attn"][0][:, -1]
            radius = recorded["scores"][0][:, -1].abs().max()
            bound = torch.expm1(2 * radius) * values.flatten(2).norm(dim=2).max()
            assert (output - mean).norm() <= bound + 1e-12
            output_energy += output.square().sum().item()
            mean_energy += mean.square().sum().item()
            value_energy += values.square().sum().item() / width
            error_bound += (2 * mean.norm() * bound + bound.square()).item()
    assert mean_energy / value_energy == pytest.approx(1 / 8, abs=1e-12)
    assert abs(output_energy / value_energy - 1 / 8) <= error_bound / value_energy + 1e-12


def _sylvester(n: int) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while len(h) < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return h


def _two_bases(n: int) -> torch.Tensor:
    """2n ids: the standard basis (unit RMS) and the Sylvester-Hadamard rows (C^2 = 1 for one id, 1 / n across the two
    bases, 0 within one)."""
    return torch.cat((n ** .5 * torch.eye(n, dtype=torch.float64), _sylvester(n)), 1)


def _signed_frame(n: int) -> torch.Tensor:
    """n^2 ids: +- the Hadamard rows signed by n / 2 Hadamard sign patterns, a tight frame of unit-RMS columns
    (sum x x^T = n^2 I) whose sum is 0: P = 1/n exactly at equal counts, m = 0, collisions 1/n^2."""
    h = _sylvester(n)
    rows = torch.cat([h * s for s in h[:n // 2]])
    return torch.cat((rows, -rows)).T


def _designed_score_value_read(ratio: int, g: Graph, d, base: dict, table, eps: float = 1e-7) -> dict:
    """attention_block's last query at ``ratio`` x ``base`` (T = 64 ratio^2 positions over the ids of ``table``, each
    equally often), executed over weight designs reproducing the engine init's second moments exactly: W_v gives head h
    the coordinates of block h, W_k head h block h + j (run j), so the heads and runs sum W^T W exactly to the init's
    expectation; q at the last position is +-eps alpha e_r, E q q^T the init's. The linear term is the central
    difference of the executed attention outputs (scores +-eps z about 0)."""
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(base, AxisRatios({"width": float(ratio)}), {})).double()
    n, heads, hd = (model.shape.size(g, name) for name in ("d_model", "heads", "head_dim"))
    T, embed = 64 * ratio ** 2, table(n)
    ops = {name: g.tensors[name].producer for name in ("W_q", "W_k", "W_v")}
    gain = {name: model.use_multiplier(op) for name, op in ops.items()}
    sigma = {name: gain[name] * stored_std(op, model.ctx) for name, op in ops.items()}     # effective entry std
    stored = lambda name: model.params[model.key(name, 0)]  # noqa: E731
    tokens = torch.arange(T).remainder(embed.shape[1]).unsqueeze(0)
    blocks = torch.eye(n, dtype=torch.float64).reshape(heads, hd, n)
    with torch.no_grad():
        stored("embed").copy_(embed)
        stored("W_v").copy_(n ** .5 * sigma["W_v"] * blocks / gain["W_v"])
        stored("W_q").zero_()
        _, recorded = model(tokens, record=True)
        h, v, mean = recorded["ln"][0][0], recorded["W_v"][0][0], recorded["attn"][0][0][-1]
        alpha = sigma["W_q"] * h[-1].norm() * hd ** .5
        w = torch.full((T,), 1. / T, dtype=torch.float64)
        jacobian = torch.diag(w) - torch.outer(w, w)    # the softmax's at zero scores
        linear, executed, bound, scores = [], [], [], []
        for j in range(heads):
            stored("W_k").copy_(n ** .5 * sigma["W_k"] * blocks.roll(-j, 0) / gain["W_k"])
            for r in range(hd):
                outputs = []
                for sign in (1., -1.):
                    q = torch.zeros(heads, hd, dtype=torch.float64)
                    q[:, r] = sign * eps * alpha
                    stored("W_q").copy_(torch.einsum("hi,d->hid", q, h[-1]) / h[-1].square().sum() / gain["W_q"])
                    _, recorded = model(tokens, record=True)
                    torch.testing.assert_close(recorded["W_q"][0][0][-1], q, rtol=1e-12, atol=0)
                    outputs.append((recorded["attn"][0][0][-1], recorded["scores"][0][0][-1]))
                (plus, z), (minus, _) = outputs
                z = z / eps
                scores += [z, -z]
                executed.append((plus - minus) / (2 * eps))
                linear.append(torch.einsum("sh,shi->hi", jacobian @ z, v))    # attend(back(z), v)
                m = eps * z.abs().max(0).values       # the remainder bound per side, so per difference
                bound.append((2 * torch.exp(2 * m) * m ** 2)[:, None] * (w[:, None, None] * v.abs()).sum(0) / eps)
    linear, executed, bound, scores = map(torch.stack, (linear, executed, bound, scores))
    assert ((executed - linear).abs() <= bound).all()
    gram = h @ h.T
    second = torch.einsum("ksh,kth->hst", scores, scores) / len(scores)
    assert (second - second[:, -1:, -1:] / gram[-1, -1] * gram).abs().max() <= 1e-12 * second.abs().max()
    c = gram / gram[-1, -1]
    energy = v.square().sum((1, 2)).mean()
    read = dict(m=mean.square().sum() / energy, lam=scores[:, -1].square().mean(), P=w @ (c * c) @ w,
                A=torch.trace(c @ jacobian @ c @ jacobian), R=executed.square().sum((1, 2)).mean() / energy)
    # claims.attention_score_scale_moment (3) on the executed ops: E |attend(back(z), v)|^2 = lambda A |v|^2, R and
    # the bound both relative to the values' RMS
    gap = bound.square().sum((1, 2)).mean().sqrt() / energy.sqrt()
    assert abs(read["R"].sqrt() - (read["lam"] * read["A"]).sqrt()) <= gap
    return {key: value.item() for key, value in read.items()} | dict(width=n, collision=1 / embed.shape[1])


_HEADS_BASE = dict(vocab=16, d_model=8, heads=4, head_dim=2)
_TWO_BASES_MEAN = (lambda n: 1 / (2 * n), lambda n: 1 + n ** -.5)     # m = lead (d) x correction (d), correction -> 1
# graph, base sizes, the ids' table, m's closed form (None: the table's ids sum to 0, m = 0), whether the table
# separates P's rows floor 1/d from the collision chance 1/vocab, and whether the collision-capped common part alone
# sets the read
_DESIGNS = {
    # vocab 2d: the common part and lambda P both width^-1/2 (tied), P's two arms both 1/d
    "two_bases": dict(build=lambda: attention_block(seq=N(2), vocab=N(1)), base=_HEADS_BASE, table=_two_bases,
                      mean=_TWO_BASES_MEAN, floor=False, capped=False),
    # vocab d^2: P = 1/d is the rows floor, collisions 1/d^2; m = 0, so lambda P alone sets the read
    "signed_frame": dict(build=lambda: attention_block(seq=N(2), vocab=N(2)), base={**_HEADS_BASE, "vocab": 64},
                         table=_signed_frame, mean=None, floor=True, capped=False),
    # head_dim ~ width: scores width^-1/2, lambda P width^-2, so the common part (collision-capped) sets the read
    "growing_head": dict(build=lambda: attention_block(grow="head_dim", seq=N(2), vocab=N(1)), base=_HEADS_BASE,
                         table=_two_bases, mean=_TWO_BASES_MEAN, floor=False, capped=True),
}


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("design", _DESIGNS)
def test_executed_growing_vocabulary_reads_its_score_value_covariance(design, monkeypatch):
    """T = width^2, vocab ~ width or width^2: the engine reads max(common part, sd(scores) P^1/2),
    P^1/2 = max(vocab^-1/2, d^-1/2). Executed exactly (`_designed_score_value_read`, linearised about zero scores):
    m in closed form, P = 1/d (two_bases: collisions 1/(2d) plus cross-basis overlaps; signed_frame: the rows floor
    alone, collisions 1/d^2), lambda's and P's slopes those of the derived scores and overlap, m + lambda A inside
    claims.attention_score_scale_moment (4)'s bracket, so the read's exponent is the derived one. Controls: the coherent
    read fails every design; a common part under-sized by dropping its collision cap fails growing_head."""
    case = _DESIGNS[design]
    g = case["build"]()
    d = derive_for(g, ADAM)
    (overlap,) = [value for name, value in across_overlaps(g) if name == "attn"]
    reads = [_designed_score_value_read(ratio, g, d, case["base"], case["table"]) for ratio in (1, 2)]
    for r in reads:
        assert r["P"] * r["width"] == pytest.approx(1, rel=1e-12)
        if case["mean"] is None:
            assert r["m"] <= 1e-12 * r["lam"] * r["P"]
        else:
            lead, correction = case["mean"]
            assert r["m"] == pytest.approx(lead(r["width"]) * correction(r["width"]), rel=1e-12)
        assert r["lam"] <= 1
        mid = r["m"] + r["lam"] * r["A"]
        assert (r["m"] + r["lam"] * r["P"]) / (1 + 2 * r["lam"]) <= mid <= r["m"] + r["lam"] * r["P"]
    slope = lambda f: math.log(f(reads[1]) / f(reads[0])) / math.log(2)  # noqa: E731
    width = lambda m: float(m.get("width"))  # noqa: E731
    assert slope(lambda r: r["lam"]) == pytest.approx(2 * width(d.forward["scores"]), abs=1e-12)
    assert slope(lambda r: r["P"]) == pytest.approx(2 * width(overlap), abs=1e-12)
    assert (slope(lambda r: r["P"]) != pytest.approx(slope(lambda r: r["collision"]), abs=1e-12)) == case["floor"]
    # reading m + lambda A's exponent from slope("P") rests on bracket (4) and lambda <= 1 (both asserted above):
    # m + lambda A is then within 3x of m + lambda P, whose exponent is the larger of lambda P's (lambda and P exact
    # powers: lambda's slope is the derived scores', not assumed flat) and m's (its closed form's leading power)
    terms = [slope(lambda r: r["lam"] * r["P"]) / 2]
    if case["mean"] is not None:
        terms.append(slope(lambda r: case["mean"][0](r["width"])) / 2)
    executed = max(terms)
    read = lambda derivation: width(derivation.forward["attn"] - derivation.forward["W_v"])  # noqa: E731
    assert read(d) == pytest.approx(executed, abs=1e-12)
    assert read(derive_for(g, ADAM, Assumptions(across_overlaps=()))) != pytest.approx(executed, abs=1e-12)
    if case["capped"]:      # the read is the collision-capped common part: without the cap it is under-sized
        assert read(derive_for(case["build"](), ADAM, Assumptions(mean_collisions=()))) < executed


def _unit_scaled_attention(free_axes: tuple | None) -> Graph:
    """attention_block's lookup attention with a free multiplier on its output (on ``free_axes``, None: every axis)
    required exactly unit scale."""
    g = Graph(seq=T(1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.scale(g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge"), name="attn_scale",
                **({} if free_axes is None else {"free_axes": free_axes}))
    g.require_unit(o)
    g.loss(g.linear(g.norm(g.add(h, g.linear(o, d, "W_o"), "res"), "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("free_axes", [None, ("seq",)])
def test_a_unit_multiplier_over_a_fixed_vocabulary_is_the_coherent_reads(free_axes):
    """Over a fixed vocabulary the overlap read is the values' scale (P = Theta(1)), so a multiplier making the attention
    output exactly unit is the coherent read's (1), now decided: no issue, where the d^-1/2 read asked for
    min(seq^1/2, width^1/2) (free on every axis) or was violated (free along seq only)."""
    derived = derive_for(_unit_scaled_attention(free_axes), ADAM)
    coherent = derive_for(_unit_scaled_attention(free_axes), ADAM, Assumptions(across_overlaps=()))
    assert derived.factors == coherent.factors and derived.factors["attn_scale"] == Mono()
    assert derived.issues == [] and coherent.issues != []


@pytest.mark.parametrize("vocab, overlap", [(N(2), N("-1/2")), (N("1/2"), N("-1/4")), (T(1), None)])
def test_a_lookups_overlap_is_the_larger_of_its_collision_and_rows_terms(vocab, overlap):
    """P^1/2 = max(vocab^-1/2, d_model^-1/2): a vocabulary outgrowing the width keeps d_model^-1/2, a slower one gives
    vocab^-1/2; one growing along another axis than d_model (seq) leaves the two unordered, so none is derived."""
    assert across_overlaps(attention_block(vocab=vocab)) == ((("attn", overlap),) if overlap is not None else ())


def test_attention_over_one_token_input_falls_with_its_scores_where_seq_grows_with_width():
    """On the ray seq ~ width the score-value covariance falls with the lookup's width: o ~ max(T^-beta/2,
    sd(scores) d^-1/2) v = width^-1/2 at a vocabulary growing like the width (measured -0.39, causal rows' log T), no
    longer reported as an upper bound."""
    d = derive(attention_block(seq=N(1), vocab=N(1)))
    assert d.forward["attn"] - d.forward["W_v"] == N("-1/2") and d.issues == []


def test_width_rules_do_not_depend_on_sequence_length():
    rules = parameterize(_token_read(Assumptions()), ADAM)
    for r in rules.values():
        assert r.lr.get("seq") == 0 and r.init_std.get("seq") == 0


def test_static_unit_scaling_of_attention_costs_learning():
    """Forcing unit-scale attention output with a static factor needs T^(beta/2), which makes the
    attention pattern, the values and everything feeding them lazy by T^(-beta/2); the scores stay in the softmax's
    linear regime along seq (reported)."""
    d = derive(attention_block("scaled", unit=True, own_values=True, value_encoding="dense"))
    assert d.issues == ["degenerate: softmax probs reads its input scores below its own O(1) scale on the ray seq=1: the "
                        "read (trained: init scale or change) seq^(-1/2) vanishes there"]
    assert d.factors["attn_scale"] == T("1/2")
    lazy = d.lazy()
    assert {"probs", "W_v", "value_embed"} <= set(lazy)
    assert lazy["W_v"] == T("-1/2")


def test_norm_on_attention_output_gives_unit_scale_without_laziness():
    for beta in ("1", "13/20"):
        d = derive(attention_block("norm", unit=True, own_values=True, value_encoding="dense"),
                   Assumptions(value_independence=beta))
        # the attention output starts at seq^-1/2: unit scale below an eps crossover
        assert d.issues == [] and d.eps_crossovers() == {("attn_norm", "seq")}
        assert d.lazy() == {}
        assert d.forward["attn_norm"] == Mono()


def test_fully_correlated_values_need_no_correction():
    d = derive(attention_block("scaled", unit=True, own_values=True, value_encoding="dense"),
               Assumptions(value_independence="0"))
    assert d.factors["attn_scale"] == Mono() and d.lazy() == {}


def test_averaged_value_change_keeps_the_values_common_part():
    """One position-shared W_v change acts on every key's input, so the attention average of the values' change keeps
    their common part: delta attn = seq^-beta/2 = seq^-1/4 exactly (not a CLT sum over the keys, seq^-1/2), at the
    values' change scale (delta W_v = 1). The forward is attend's overlap read, W_v's scale times max(common part,
    scores n^-1/2; a vocabulary growing like the width), so it lies strictly below that change: forward <= delta."""
    d = derive_for(attention_block(vocab=N(1)), ADAM, Assumptions(activation_alignment="independent", value_independence="1/2"))
    assert d.delta["W_v"] == Mono() and d.delta["attn"] == T("-1/4")
    assert d.forward["attn"] - d.forward["W_v"] == mono_max([T("-1/4"), d.forward["scores"] + N("-1/2")])
    assert d.forward["attn"].le(d.delta["attn"]) and not d.delta["attn"].le(d.forward["attn"])
    assert d.lazy() == {}


BETA_HALF_SEQS, BETA_HALF_SEEDS = (16, 256), 3


@lru_cache(maxsize=None)
def _beta_half_fit():
    """GraphModel + EngineOptimizer under the beta = 1/2 coefficients (`experiments.attn_seq_nonlazy`, 3 seeds): each
    statistic's slope along seq, and the derivation."""
    from experiments.attn_seq_nonlazy import ASSUME, slope, stats
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        runs = [[stats(s, seed, 1, 1e-3, 0.5) for seed in range(BETA_HALF_SEEDS)] for s in BETA_HALF_SEQS]
    finally:
        torch.set_default_dtype(previous)
    fits = {key: slope(BETA_HALF_SEQS, [[r[key] for r in rs] for rs in runs])[0] for key in runs[0][0]}
    fits["attn / W_v out"] = slope(BETA_HALF_SEQS, [[r["rms attn"] / r["rms W_v out"] for r in rs] for rs in runs])[0]
    return fits, derive_for(attention_block(), ADAM, ASSUME)


def test_attention_sequence_exponents_exclude_the_clt_reading_on_the_shipped_path():
    """Under the beta = 1/2 coefficients: W_v / W_o init and the tested-use ratio of W_v's and W_o's own sign updates
    (at the data's measured P_eff) follow the derived seq powers (finite-size slack 0.1 / 0.05). The attention average
    of W_v's own change, relative to the change, keeps more than the CLT reading allows: its slope exceeds the
    keys-sign-shuffled null's (the finite-size CLT value, about -0.3) by 0.1 and lies in (-0.375, -0.05) (-0.375 is the
    midpoint of the CLT -1/2 and the value-change reading -1/4), so seq^-1/2 and the flat aligned reading both fail it
    even when the null measures low (measured -0.13 +- 0.01; open: the data's P_eff
    grows with seq). Delta attn / attn has only the weak bound > -0.3 (excludes seq^-1/2)."""
    fits, d = _beta_half_fit()
    rules = parameterize(d, ADAM)
    want = {f"{name} init std": (rules[name].init_std.get("seq"), 0.1) for name in ("W_v", "W_o")}
    want.update({"tested W_v": (0, 0.05), "tested W_o": (0, 0.05)})
    for key, (exponent, slack) in want.items():
        assert fits[key] == pytest.approx(float(exponent), abs=slack), key
    kept, null = fits["P own W_v / own"], fits["P own W_v null / own"]
    assert -0.375 < kept < -0.05 and kept - null > 0.1, (kept, null)
    assert fits["d attn / attn"] > -0.3


def test_attention_over_beta_half_tokens_follows_the_derived_read():
    """The read attn / W_v and the attention output follow the derivation along seq (slack 0.1), but for their known
    misses (tests/known_misses.py), which xfail while all miss."""
    fits, d = _beta_half_fit()
    derived = {"attn / W_v out": d.forward["attn"] - d.forward["W_v"], "rms attn": d.forward["attn"]}
    missed = {key for key, m in derived.items() if fits[key] != pytest.approx(float(m.get("seq")), abs=0.1)}
    known = set(listed("sequence beta half read"))
    assert missed <= known, f"unlisted: {missed - known}"
    assert not missed or missed == known, f"closed: remove {known - missed} from tests/known_misses.py"
    expected_miss(sorted(missed), "the beta = 1/2 read's known misses (tests/known_misses.py)")


def _normed_attention(own_values: bool, seq: Mono, normed: bool = True, features: int = 0,
                      coupled: bool = False, key_order: tuple | None = None, score_order: tuple | None = None,
                      mask: str = "causal", wrap=None) -> Graph:
    """q, k, v maps of one input of ``features`` width powers (0: fixed size), ``normed`` (``coupled``: its statistic
    summed over positions too; ``own_values``: v of an input of their own), scores contracted over a growing head dim at
    a derived multiplier, softmax over ``seq`` positions; ``key_order`` / ``score_order``: the keys' / the completed
    scores' executed axes permuted so."""
    g = Graph(seq=seq)
    feats, d, heads, hd = g.dim("feats", width=features), g.dim("d", width=1), g.dim("heads"), g.dim("hd", width=1)

    def stream(name):
        h = g.linear(g.input(name, feats, encoding="dense"), d, f"W_{name}")
        over = Reduction.of(g, (Count(Mono.of(seq=1)), d), "h", ((1, 2), 3)) if coupled else None
        return g.norm(h, f"h_{name}", over=over) if normed else h
    h = stream("x")
    q, k = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_k")
    if key_order is not None:
        k = g.reshape(k, k.dims, "permuted_keys", order=key_order)
    v = g.linear(stream("y") if own_values else h, (heads, hd), "W_v")
    scores = g.contract(q, k, over=hd, name="scores", scale=None)
    if score_order is not None:
        scores = g.reshape(scores, scores.dims, "permuted_scores", order=score_order)
    weights = g.softmax(scores, "probs", mask=mask)
    o = g.attend(weights if wrap is None else wrap(g, weights), v, "o")
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


# T = 64..1024 at d = 16 over a 2-feature input: the scores' part of the read's mean square (~ var(z) / features) is
# above the values' mean part (~ log T / T, causal rows) from the base
NORMED_ATTENTION = dict(base={"feats": 2, "d": 16, "heads": 2, "hd": 8, "hv": 16, "out": 4}, seq=64, batch=1)
NORMED_ATTENTION_SEEDS = 8
ATTENTION_NULL_UNDERIVED = "finite-window null and operating-point rejection rates not derived"


def _record_attention_measurement(record_property, name, check):
    assert check.uncalibrated == ATTENTION_NULL_UNDERIVED
    record_property(name, dict(engine=check.engine, measured=check.measured, se=check.se,
                               status=f"uncalibrated: {check.uncalibrated}"))


def _normed_attention_read(own_values: bool):
    graph = _normed_attention(own_values, T(1))
    return replace(ratio_check(graph, derive_for(graph, ADAM), ADAM, "seq", (1, 4, 16), quantity="forward", num="o",
                               den="W_v", seeds=NORMED_ATTENTION_SEEDS, positions=T(1), **NORMED_ATTENTION),
                   uncalibrated=ATTENTION_NULL_UNDERIVED)


@pytest.mark.usefixtures("one_thread")
def test_measure_attention_over_values_of_their_own_input(record_property):
    """Uncalibrated control measurement; causal/window bias and a null acceptance band remain underived."""
    _record_attention_measurement(record_property, "own_values", _normed_attention_read(True))


@pytest.mark.usefixtures("one_thread")
def test_measure_attention_over_maps_of_one_normed_input(record_property):
    """Records the read over values of one normed fixed-size input along seq at a fixed width (the engine: flat, the
    score-value covariance over a fixed-size Gram); not gated, the finite-window null is not derived."""
    _record_attention_measurement(record_property, "shared_values", _normed_attention_read(False))


RATIOS = (1, 4, 16)


def _joint_check(engine: float, seeds, varying: bool) -> Check:
    return slope_check("forward", "o / W_v", engine, RATIOS, seeds, varying=varying,
                       uncalibrated=ATTENTION_NULL_UNDERIVED)


@pytest.mark.parametrize("beta, read", [("0", "0"), ("1/2", "-1/4"), ("1", "-1/2")])
def test_attention_whose_logits_shrink_reads_their_scale(beta, read):
    """One fixed-size normed input, seq ~ width, derived scores width^-1/2: the read is max(seq^-beta/2, sd(scores)
    P^1/2) of the values', P Theta(1) over a fixed-size input, decided at the exponent level (no issue); values
    of their own, the control, read their common part alone."""
    for own in (False, True):
        d = derive_for(_normed_attention(own, N(1)), ADAM, Assumptions(value_independence=beta))
        scores = d.forward["scores"]
        assert scores == N("-1/2")
        want = N(read) if own else mono_max([N(read), scores])
        assert d.forward["o"] - d.forward["W_v"] == want and d.issues == []


def test_masked_head_premise_survives_an_identity_without_certifying_a_gram():
    """Mask support blocks a Gram, not the score reading over growing heads at fixed head size."""
    from tensor_engine.assumptions import HEAD_AVERAGED_SCORES
    from tensor_engine.defn import memo
    from tensor_engine.overlap import row_logits
    from tensor_engine.provenance import scoped
    from tensor_engine.primitives import of

    g = Graph(seq=N(1))
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("hd")
    x = g.norm(g.linear(g.input("x", g.dim("f"), encoding="dense"), d, "embed"), "norm")
    q, k, v = (g.linear(x, (heads, hd), name) for name in "qkv")
    scores = g.contract(q, k, over=hd, name="scores", scale=None)
    masked = g.keymask(scores, "masked", "window", count=4)
    p = g.softmax(masked, "p", mask="none")
    for weights in (p, g.act(p, "identity", "wrap")):
        op = g.attend(weights, v, f"out_{weights.name}").producer
        assert HEAD_AVERAGED_SCORES in of(op).own_stated(op)
        assert row_logits(weights) is None
    shifted = g.bias(p, "shift", zero_init=False)
    read = g.attend(shifted, v, "out_shift").producer
    with memo.scope():
        assert row_logits(shifted, require_plain=False) is None
        with scoped({"shift": "zero"}):
            assert HEAD_AVERAGED_SCORES in of(read).own_stated(read)
            assert row_logits(shifted) is None
        assert row_logits(shifted, require_plain=False) is None
    assert across_overlaps(g) == ()


def test_shared_head_diagnostics_visit_the_score_prefix_once(monkeypatch):
    """Fixed heads and fixed contraction: cache the absence of both directional growth witnesses."""
    from tensor_engine.assumptions import HEAD_AVERAGED_SCORES
    from tensor_engine.defn import memo
    from tensor_engine.primitives import of
    from tensor_engine.primitives.base import Primitive

    g = Graph()
    d = g.dim("d")
    q, k, v = (g.input(name, d, encoding="dense") for name in "qkv")
    scores = g.contract(q, k, over=d, name="scores")
    for i in range(16):
        scores = g.scale(scores, Mono(), f"scale{i}")
    weights = g.act(g.softmax(scores, "p", mask="none"), "identity", "wrap")
    readers = [g.attend(weights, v, f"out{i}").producer for i in range(16)]
    visits = []
    contracts_pairs = Primitive.contracts_pairs

    def counted(self, op):
        visits.append(op.output)
        return contracts_pairs(self, op)

    with memo.scope():
        # Bind the row before counting the score walk: its key extent separately queries its immediate input.
        row = g.tensors["p"].producer
        memo.term_for(of(row), row)
        monkeypatch.setattr(Primitive, "contracts_pairs", counted)
        for op in readers:
            assert of(op).declared_regime_reads(op) == ()
            assert HEAD_AVERAGED_SCORES not in of(op).own_stated(op)
    assert len(visits) == len(set(visits)) == 17 and g.tensors["scores"] in visits


def test_standalone_overlap_shares_the_weight_copy_walk():
    """The public query needs no caller-supplied memo to share the path back to a normalised row."""
    from collections import Counter
    from unittest.mock import patch
    from tensor_engine import certificate, overlap

    g = _normed_attention(False, N(1))
    w = g.tensors["probs"]
    copies = []
    for i in range(8):
        w = g.bias(w, f"shift{i}")
        copies.append(w.producer)
    for i in range(8):
        g.attend(w, g.tensors["W_v"], f"read{i}")
    with patch.object(overlap, "_declared", wraps=overlap._declared) as visits:
        found = dict(across_overlaps(g))
    assert found == {name: Mono() for name in ("o", *(f"read{i}" for i in range(8)))}
    counts = Counter(c.args[0] for c in visits.call_args_list)
    assert all(counts[op] == 1 for op in copies)
    with patch.object(overlap, "_declared", wraps=overlap._declared) as visits:
        lines = certificate.overlap_lines(g, frozenset())
    counts = Counter(c.args[0] for c in visits.call_args_list)
    assert all(counts[op] == 1 for op in copies)
    assert {line.split(" out=")[1].split()[0] for line in lines if " ov=W;V " in line} == found.keys()


def test_an_init_identity_on_probabilities_preserves_the_score_read():
    """T=n²: the true n^-1/2 logits beat the n^-1 common part. Substituting n^-2 probabilities loses that term."""
    from tensor_engine import SGD
    from tensor_engine.assumptions import GAUSSIAN_SCORE_MOMENT_REGIME, SCORE_REMAINDER
    for wrap in (None, lambda g, p: g.bias(p, "pb", zero_init=True)):
        g = _normed_attention(False, N(2), mask="none", wrap=wrap)
        d = derive(g, Assumptions(value_independence="1"))
        assert d.forward["probs"] == N(-2) and d.forward["scores"] == N("-1/2")
        assert d.forward["o"] - d.forward["W_v"] == N("-1/2")
        assert d.issues == [] and GAUSSIAN_SCORE_MOMENT_REGIME in d.stated and SCORE_REMAINDER in d.stated
        # The conditional exponent doesn't make the weights and values marginally independent.
        model = GraphModel(g, d, parameterize(d, SGD), Shape(NORMED_ATTENTION["base"], AxisRatios(), {}))
        assert "its init moment has no rule for correlated operands" in model.unpredicted["o"]


def test_a_gram_override_cannot_supply_missing_logits():
    g = _normed_attention(False, N(2), mask="none", wrap=lambda g, p: g.bias(p, "pb", zero_init=False))
    with pytest.raises(DerivationError, match="verified source of the weights' logits"):
        derive(g, Assumptions(across_overlaps=(("o", Mono()),)))


def test_attention_over_an_unnormed_input_keeps_its_coherent_upper_bound():
    """Without a norm between the input and the maps the overlap model does not hold (|h|^2 = n): the read stays
    coherent and the shrinking scores are reported."""
    d = derive_for(_normed_attention(False, N(1), normed=False), ADAM)
    assert d.forward["o"] == d.forward["W_v"]
    assert [i.split(";")[0] for i in d.issues] == [
        "o: attend reads its operands coherent across its growing count, attained at Theta(1) logits"]


def test_attention_over_slot_coupled_norm_keeps_its_coherent_upper_bound():
    """A norm whose statistic sums over positions leaves each position's |h|^2 free (the overlap model needs |h|^2 = n):
    the read stays coherent and the shrinking scores are reported."""
    g = _normed_attention(False, N(1), coupled=True)
    assert across_overlaps(g) == ()
    d = derive_for(g, ADAM)
    assert d.forward["o"] == d.forward["W_v"]
    assert [i.split(";")[0] for i in d.issues] == [
        "o: attend reads its operands coherent across its growing count, attained at Theta(1) logits"]


def _slotted_lookup_attention(encoding: str, norm_axis: int | None = None) -> Graph:
    """Ids over (slots, table) looked up over the table (slots = width; ``encoding`` one-hot over a fixed table or
    position ids, one per position), normed over (slots, d), or (``norm_axis``) ids over the table alone normed over d
    at that executed axis; fresh q, k, v maps, seq ~ width^2."""
    g = Graph(seq=N(2))
    slots, d, hd = g.dim("slots", width=1), g.dim("d", width=1), g.dim("hd", width=1)
    table = g.dim("table", width=2) if encoding == "position_index" else g.dim("table")
    ids = g.input("ids", (slots, table) if norm_axis is None else table, encoding=encoding)
    e = g.linear(ids, d, "embed", over=(table,))
    extent = None if norm_axis is None else (Count(Mono.of(batch=1), "batch"), Count(g.counts.seq), d)[norm_axis]
    over = (slots, d) if norm_axis is None else Reduction.of(g, (extent,), "ln", ((norm_axis,), 3))
    h = g.norm(e, "ln", over=over)
    q, k, v = (g.linear(h, hd, f"W_{c}") for c in "qkv")
    o = g.attend(g.softmax(g.contract(q, k, over=hd, name="scores", scale=None), "probs"), v, "attn")
    g.loss(g.linear(o, g.dim("out"), "head"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("encoding", ["one_hot", "position_index"])
def test_a_lookup_of_slotted_ids_keeps_the_coherent_upper_bound(encoding):
    """Ids with a slot axis the lookup does not consume repeat rows across slots (a rank-d Gram over (slots, d): P =
    Theta(1), not 1 / (slots d)): the lookup declares no carry (`Primitive.overlap_carry`), so no overlap is read and
    the read stays coherent, reported."""
    g = _slotted_lookup_attention(encoding)
    assert across_overlaps(g) == ()
    d = derive_for(g, ADAM)
    assert d.forward["attn"] == d.forward["W_v"]
    assert [i.split(":")[0] for i in d.issues] == ["attn"] and "read coherent" in d.issues[0]


@pytest.mark.parametrize("axis", [0, 1])
def test_a_norm_executed_over_batch_or_positions_keeps_the_coherent_upper_bound(axis):
    """A norm whose statistic runs over the executed batch (0) or position (1) axis leaves each position's |h|^2 free
    (the overlap model needs |h|^2 = n): no overlap is read and the read stays coherent, reported; over d's own axis
    (2), the control, the overlap is read."""
    g = _slotted_lookup_attention("one_hot", axis)
    assert across_overlaps(g) == ()
    d = derive_for(g, ADAM)
    assert d.forward["attn"] == d.forward["W_v"]
    assert [i.split(":")[0] for i in d.issues] == ["attn"] and "read coherent" in d.issues[0]
    assert across_overlaps(_slotted_lookup_attention("one_hot", 2)) == (("attn", Mono()),)


def test_keys_read_at_other_positions_than_the_values_keep_the_coherent_upper_bound():
    """Keys with batch and position swapped (equal counts) read h[s, b] where the values read h[b, s]: no score-value
    covariance through one Gram (the overlap needs q, k, v at corresponding positions), so the read stays coherent and
    the shrinking scores are reported; the unpermuted control reads its overlap."""
    permuted, control = (_normed_attention(False, N(1), key_order=order) for order in ((1, 0, 2, 3), None))
    assert across_overlaps(permuted) == () and across_overlaps(control) == (("o", Mono()),)
    d = derive_for(permuted, ADAM)
    assert d.forward["o"] == d.forward["W_v"]
    assert [i.split(";")[0] for i in d.issues] == [
        "o: attend reads its operands coherent across its growing count, attained at Theta(1) logits"]


@pytest.mark.usefixtures("one_thread")
def test_completed_scores_permuted_before_the_softmax_keep_the_coherent_upper_bound():
    """Scores with batch and query position swapped (equal counts) weight values of batch b by keys of batch t: the
    reshape declares no exact carry (`Primitive.overlap_carry`), so no overlap is read; the control reads its own."""
    permuted = _normed_attention(False, N(1), score_order=(1, 0, 2, 3))
    assert across_overlaps(permuted) == () and across_overlaps(_normed_attention(False, N(1))) == (("o", Mono()),)
    d = derive_for(permuted, ADAM)
    assert d.forward["o"] == d.forward["W_v"]
    assert [i.split(";")[0] for i in d.issues] == [
        "o: attend reads its operands coherent across its growing count, attained at Theta(1) logits"]
    from tensor_engine.primitives.attend import attend
    from tensor_engine.primitives.softmax import causal_softmax
    torch.manual_seed(105)
    model = GraphModel(permuted, d, parameterize(d, ADAM),
                       Shape(dict(feats=2, d=16, heads=1, hd=16, hv=16, out=4), AxisRatios(), {})).double()
    with torch.no_grad():
        _, recorded = model(None, record=True, inputs={"x": torch.randn(8, 8, 2, dtype=torch.float64)})
    scores, moved = recorded["scores"][0], recorded["permuted_scores"][0]
    torch.testing.assert_close(moved, scores.permute(1, 0, 2, 3))
    assert (moved - scores).square().sum() > 0   # the keys now belong to another batch's values
    aligned = attend(causal_softmax(scores), recorded["W_v"][0])
    assert (recorded["o"][0] - aligned).square().sum() > 0


def _residual_mixed_attention() -> Graph:
    """q, k, v maps of a d = width lookup stream mixed by nGPT's normalised residual (step a) with a scalar lookup of the
    same tokens expanded over d, head dim width, seq ~ width."""
    g = Graph(seq=N(1))
    vocab, d, hd = g.dim("vocab"), g.dim("d", width=1), g.dim("hd", width=1)
    tokens = g.input("tokens", vocab)
    stream = g.stream(g.linear(tokens, d, "embed"), "stream", depth=Mono())
    scalar = g.expand(g.linear(tokens, g.dim("one"), "scalar_embed"), (d,), "expanded", new=())
    h = g.residual(stream, scalar, "mixed", normalized="a")
    q, k, v = (g.linear(h, hd, f"W_{c}") for c in "qkv")
    o = g.attend(g.softmax(g.contract(q, k, over=hd, name="scores", scale=None), "probs"), v, "attn")
    g.loss(g.linear(o, vocab, "unembed"), CROSS_ENTROPY)
    return g


@pytest.mark.usefixtures("one_thread")
def test_a_normalised_residual_of_a_lookup_and_an_expanded_scalar_keeps_the_coherent_upper_bound():
    """The expanded scalar adds a rank-one part of constant strength to the normed Gram (P = Theta(1), not d): the
    residual declares no exact carry, so no overlap is read and the read stays coherent, reported (the residual's own
    nGPT transport issue aside)."""
    g = _residual_mixed_attention()
    assert across_overlaps(g) == ()
    d = derive_for(g, ADAM)
    assert d.forward["attn"] == d.forward["W_v"]
    (issue,) = [i for i in d.issues if i.startswith("attn:")]
    assert "read coherent" in issue
    torch.manual_seed(105)
    model = GraphModel(g, d, parameterize(d, ADAM),
                       Shape(dict(vocab=64, d=32, hd=32, one=1), AxisRatios(), {"stream": 1}),
                       base_std={"a": .5}).double()
    with torch.no_grad():
        embed = model.params[model.key("embed", 0)]
        embed.sub_(embed.mean(0, keepdim=True))
        embed.div_(embed.square().mean(0, keepdim=True).sqrt())
        model.params[model.key("scalar_embed", 0)].copy_((torch.arange(64) % 2) * 2 - 1)
        _, recorded = model(torch.arange(64).unsqueeze(0), record=True)
    h = recorded["mixed"][0].flatten(0, 1)
    covariance = h.T @ h / len(h)
    share = covariance.sum() / (h.shape[-1] * covariance.trace())
    purity = covariance.square().sum() / covariance.trace().square()
    assert share.item() == pytest.approx(.5, abs=1e-10)
    assert purity >= share.square() - 1e-12  # P >= 1/4, rather than the isotropic 1/d


@pytest.mark.parametrize("law,pretrained,zero,admitted", [
    (None, None, False, True), ("const", None, False, True),
    ("normal", None, False, False), ("rescaled", None, False, False),
    (None, True, False, False), ("const", None, True, False)])
def test_norm_overlap_carry_reads_its_own_gain_law(law, pretrained, zero, admitted):
    from tensor_engine.primitives import of
    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    h = g.norm(x, "ordinary_tensor_name", param_name="unrelated_parameter_name")
    op = h.producer
    op.param.init_law, op.param.pretrained, op.param.zero_init = law, pretrained, zero
    assert (of(op).overlap_carry(op, 0) is not None) == admitted
    bare = g.norm(x, "without_gain", gain=False).producer
    assert of(bare).overlap_carry(bare, 0) is not None
    bare.attrs["constant_gain"] = 0
    assert of(bare).overlap_carry(bare, 0) is None


def test_overlap_carries_refuse_outside_their_exact_cases():
    """The shared `overlap_carry` compiler rejects a zero-init map, a lookup over part of its ids, a norm whose
    executed axes are unverified (no layout) or another axis than its named one, and a softmax over upstream-masked
    keys; their exact counterparts carry."""
    from tensor_engine.overlap import Role
    from tensor_engine.primitives import of
    carry = lambda t: of(t.producer).overlap_carry(t.producer, 0)  # noqa: E731
    g = Graph(seq=N(1))
    d, table, slots = g.dim("d", width=1), g.dim("table"), g.dim("slots")
    x = g.input("x", d, encoding="dense")
    assert carry(g.linear(x, d, "zero", zero_init=True)) is None and carry(g.linear(x, d, "W")).role == Role.MAP
    assert carry(g.linear(g.input("ids", (slots, table)), d, "slotted", over=(table,))) is None
    assert carry(g.linear(g.input("tokens", table), d, "embed")).role == Role.LOOKUP
    y = g.linear(x, d, "Y")
    assert carry(g.norm(y, "named", over=Reduction.of(g, (d,), "named", ((2,), 3)))).role == Role.NORM
    assert carry(g.norm(y, "positions", over=Reduction.of(g, (Count(g.counts.seq),), "positions", ((1,), 3)))) is None
    y.layout = None                         # executed axes not verified
    assert carry(g.norm(y, "unverified", over=Reduction.of(g, (d,), "unverified", ((2,), 3)))) is None
    scores = g.contract(x, x, over=d, name="scores", scale=None)
    assert carry(g.softmax(g.keymask(scores, "window", "window", count=4), "masked", mask="none")) is None
    assert carry(g.softmax(scores, "rows")).role == Role.ROWS


@pytest.mark.usefixtures("one_thread")
def test_a_nonconstant_norm_gain_executes_a_rank_one_lookup_and_refuses_the_isotropic_carry():
    """The kept gain (sqrt(d), 0, ...) makes P = 1 at V=d^3, T=d^2, even though the lookup was isotropic."""
    torch.manual_seed(105)
    g = attention_block(grow="head_dim", seq=N(2), vocab=N(3))
    g.params["ln"].init_law = "rescaled"
    assert across_overlaps(g) == () and core_overlaps(g).get("attn", (None, None))[1] is None
    d = derive_for(g, ADAM)
    assert d.forward["scores"] == N("-1/2")
    assert d.forward["attn"] == d.forward["W_v"]
    assert any(issue.startswith("attn:") and "read coherent" in issue for issue in d.issues)
    width = 16
    model = GraphModel(g, d, parameterize(d, ADAM),
                       Shape(dict(vocab=width**3, d_model=width, heads=1, head_dim=width), AxisRatios(), {})).double()
    tokens = torch.arange(width**2).unsqueeze(0)
    with torch.no_grad():
        gain = model.params[model.key("ln", 0)]
        gain.zero_()
        gain[0] = width**.5
        _, recorded = model(tokens, record=True)
    h = recorded["ln"][0].flatten(0, 1)
    gram = h.T @ h
    purity = gram.square().sum() / gram.trace().square()
    assert purity.item() == pytest.approx(1., abs=1e-12)
    lookup = recorded["embed"][0].flatten(0, 1)
    gram = lookup.T @ lookup
    assert gram.square().sum() < gram.trace().square()  # the Gaussian lookup itself is not rank one


def _headed_lookup_attention(normed_over_heads: bool) -> Graph:
    """A lookup to (heads, d), normed over d (or over (heads, d)), fresh q, k, v maps over d to head_dim, heads = d =
    head_dim = vocab = width (P's 1 / vocab term at most 1 / d), seq ~ width^4."""
    g = Graph(seq=N(4))
    vocab, heads, d = g.dim("vocab", width=1), g.dim("heads", width=1), g.dim("d", width=1)
    hd = g.dim("head_dim", width=1)
    h = g.norm(g.linear(g.input("tokens", vocab), (heads, d), "embed"), "ln",
               over=(heads, d) if normed_over_heads else (d,))
    q, k, v = (g.linear(h, hd, f"W_{c}", over=(d,)) for c in "qkv")
    o = g.attend(g.softmax(g.contract(q, k, over=hd, name="scores", scale=None), "probs"), v, "attn")
    g.loss(g.linear(g.reshape(o, (g.dim("merged", width=2),), "merge"), vocab, "unembed"), CROSS_ENTROPY)
    return g


def test_the_overlap_is_over_the_coordinates_the_maps_contract():
    """Maps over d keep heads apart: one Gram per head over d, P^1/2 = d^-1/2 (not (heads d)^-1/2); a norm over
    (heads, d) leaves each head's |h|^2 free (the overlap needs |u|^2 = n over the contracted d), so no overlap is
    derived."""
    g = _headed_lookup_attention(False)
    assert across_overlaps(g) == (("attn", g.tensors["ln"].dims[1].size * Fraction(-1, 2)),)
    assert across_overlaps(_headed_lookup_attention(True)) == ()


def test_an_overlap_assumption_replaces_the_derived_one():
    """`Assumptions.across_overlaps` overrides the structure's P^1/2 exponent in the rule's max, and names only an
    average that reads its score-value covariance."""
    override = N("-1/4")
    d = derive(attention_block(vocab=N(1)), Assumptions(value_independence="1", across_overlaps=(("attn", override),)))
    assert d.forward["attn"] - d.forward["W_v"] == mono_max([T("-1/2"), d.forward["scores"] + override])
    # Along seq alone both the lookup collision and the rows floor are fixed, as is the projected override.
    ray = along_ray(d, {"seq": Fraction(1)})
    assert across_overlaps(ray.graph) == (("attn", Mono()),)
    assert ray.assumptions.across_overlaps == (("attn", Mono()),)
    with pytest.raises(DerivationError, match="across_overlaps names no average"):
        derive(attention_block(), Assumptions(across_overlaps=(("scores", Mono()),)))
    with pytest.raises(DerivationError, match="across_overlaps names averages not read coherent"):
        derive(attention_block(own_values=True, value_encoding="dense"),
               Assumptions(across_overlaps=(("attn", Mono()),)))


def test_a_ray_keeps_an_overlap_override_the_structure_does_not_derive():
    """Growing dense features leave P to the data law. At width=t², seq=t⁴ the stated width^-1/4 becomes
    t^-1/2, so the covariance term t^-3/2 beats the common part t^-2."""
    g = _normed_attention(False, T(1), features=1)
    d = derive(g, Assumptions(value_independence="1", across_overlaps=(("o", N("-1/4")),)))
    rates = {"width": Fraction(2), "seq": Fraction(4)}
    ray = along_ray(d, rates)
    assert across_overlaps(ray.graph) == ()
    assert ray.assumptions.across_overlaps == (("o", Mono.of(t="-1/2")),)
    assert (d.forward["o"] - d.forward["W_v"]).at(rates) == Fraction(-3, 2)


def test_attention_over_growing_features_keeps_its_coherent_upper_bound():
    """Features that grow with the width leave P to the data law: the read stays coherent and the issue says so."""
    d = derive_for(_normed_attention(False, T(1), features=1), ADAM)
    assert d.forward["o"] == d.forward["W_v"]
    assert [i.split(":")[0] for i in d.issues] == ["o"] and "whose features grow" in d.issues[0]


def test_a_falling_read_leaves_the_eps_of_norms_downstream_uncertified():
    """A norm on the output of attention over growing features, seq ~ width: no eps crossover is derived at the coherent
    read, and the upper-bound issue says the norm downstream is not certified where it falls."""
    g = _normed_attention(False, N(1), features=1)
    o = g.tensors["o"]
    g.loss(g.norm(g.reshape(o, (g.dim("hn", width=1),), "merged"), "o_norm"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    (issue,) = d.issues
    assert d.eps_crossovers() == set() and issue.endswith(
        "; the floored divisors of o_norm downstream read their eps crossovers (`floored divisor`) at that bound: "
        "where the read falls below it their eps-free branch ends earlier")


def test_shared_floor_warnings_keep_the_ordered_reader_relation(monkeypatch):
    """The compact warning must recover every reader of each affected divisor, without including unrelated ones."""
    import json
    from tensor_engine import solve

    g = _normed_attention(False, N(1), features=1)
    first = g.tensors["o"]
    second = g.attend(g.tensors["probs"], g.tensors["W_v"], "0")
    g.norm(second, "solo")
    both = g.add(first, second, "both")
    g.norm(g.add(first, both, "again"), "diamond")
    with monkeypatch.context() as patch:
        patch.setattr(solve, "_INLINE_FLOORS", 1)
        grouped = solve._across_issues(g, {t: Mono() for t in g.tensors.values()}, Assumptions())
    assert {issue.split(":")[0]: issue.split("floored divisors of ")[1].split(" downstream")[0]
            for issue in grouped} == {"o": "diamond", "0": "solo, diamond"}
    g.norm(both, "shared")
    g.norm(g.tensors["W_v"], "unrelated")
    fwd = {t: Mono() for t in g.tensors.values()}
    flat = solve._across_issues(g, fwd, Assumptions())
    assert {issue.split(":")[0]: issue.split("floored divisors of ")[1].split(" downstream")[0]
            for issue in flat} == {"o": "diamond, shared", "0": "solo, diamond, shared"}
    monkeypatch.setattr(solve, "_INLINE_FLOORS", 1)
    issues = solve._across_issues(g, fwd, Assumptions())
    assert {issue.split(":")[0] for issue in issues[:-1]} == {"o", "0"}
    table = json.loads(issues[-1].split("Shared dependencies: ")[1])
    groups = []

    def readers(parts):
        return set().union(*(groups[p] if isinstance(p, int) else {p} for p in parts))

    for parts in table["groups"]:
        groups.append(readers(parts))
    assert [(name, readers(parts)) for name, parts in table["floors"]] == [
        ("solo", {"0"}), ("diamond", {"0", "o"}), ("shared", {"0", "o"})]


def test_a_decided_read_derives_the_eps_crossover_of_norms_downstream():
    """Norm on the output of attention over ids, seq ~ vocab ~ width: the read is decided (width^-1/2; exponent level),
    so the norm's eps crossover is derived and no issue is reported."""
    d = derive(attention_block("norm", True, seq=N(1), vocab=N(1)))
    assert d.issues == [] and d.eps_crossovers() == {("attn_norm", "width")}


# Tokens uniform over 4096 ids (independent positions, beta = 1): the ids' Gram decays like 1 / T, so past it the read
# keeps the maps' overlap, var(scores) max(1 / vocab, 1 / d_model) (`overlap.decide`): along seq at a fixed vocabulary
# Theta(1); on the joint ray the vocabulary grows like the width (4096 d_model / 16), so the overlap is d_model^-1/2
TOKEN_ATTENTION = dict(base={"vocab": 4096, "d_model": 16, "heads": 1, "head_dim": 16}, batch=1, seeds=6)
# the derivation grid's three attention graphs (`tests/derivation_grid.py`): attn_plain, attn_scaled, attn_norm_unit
OUTPUTS = {"plain": ("plain", False), "scaled": ("scaled", False), "norm_unit": ("norm", True)}


@lru_cache(maxsize=None)
def _token_attention_seeds(output: str, own_values: bool, joint: bool):
    """The read attn / W_v of the ``output`` graph along seq at a fixed width (T = 256..4096) or along width with seq
    tied to it (T = 64..1024, d_model = 16..256, vocab = 4096..65536) (`ratio_seeds`)."""
    graph = attention_block(*OUTPUTS[output], seq=Mono.of(width=1) if joint else T(1), own_values=own_values,
                            vocab=Mono.of(width=1) if joint else None)
    axis, seq, positions = ("width", 64, Mono.of(width=1)) if joint else ("seq", 256, T(1))
    return ratio_seeds(graph, derive_for(graph, ADAM), ADAM, axis, RATIOS, quantity="forward", num="attn", den="W_v",
                       seq=seq, positions=positions, **TOKEN_ATTENTION)


def _token_attention_read(output: str, own_values: bool, joint: bool):
    engine, seeds, varying = _token_attention_seeds(output, own_values, joint)
    return slope_check("forward", "attn / W_v", engine, RATIOS, seeds, varying=varying,
                       uncalibrated=ATTENTION_NULL_UNDERIVED)


@lru_cache(maxsize=None)
def _repeating_token_attention_read(joint: bool):
    """The read attn / W_v over 16 ids at value_independence 0 (repeating ids: values fully correlated), derived under
    that assumption, along seq at d_model = 32 (T = 64..1024) or along width with seq tied to it (d_model = 16..256)."""
    graph = attention_block(seq=Mono.of(width=1) if joint else T(1))
    derivation = derive_for(graph, ADAM, Assumptions(value_independence="0"))
    axis, base, positions = ("width", {**TOKEN_ATTENTION["base"], "vocab": 16}, Mono.of(width=1)) if joint else (
        "seq", {**TOKEN_ATTENTION["base"], "vocab": 16, "d_model": 32, "head_dim": 32}, T(1))
    return replace(ratio_check(graph, derivation, ADAM, axis, (1, 4, 16), quantity="forward", num="attn", den="W_v",
                               base=base, seq=64, positions=positions, batch=1, seeds=6, seed_offset=100),
                   uncalibrated=ATTENTION_NULL_UNDERIVED)


@pytest.mark.parametrize("gate", [validate.off, validate.fired,
                                  pytest.param(lambda checks, allowance: checks[0].seen(allowance, 0.05), id="seen")])
@pytest.mark.parametrize("slope", [0., -0.5, 2.])
def test_uncalibrated_attention_measurements_refuse_agreement_and_separation_gates(monkeypatch, gate, slope):
    """Even zero sampling noise cannot calibrate causal/window bias or a rejection rate."""
    seeds = [[ratio ** slope] * 4 for ratio in RATIOS]
    monkeypatch.setattr(f"{__name__}.ratio_check", lambda *args, **kwargs: Check("forward", "ratio", 0., slope, 0., 4))
    monkeypatch.setattr(f"{__name__}._token_attention_seeds", lambda *args: (0., seeds, False))
    checks = [_joint_check(0., seeds, False), _normed_attention_read(False),
              _token_attention_read("plain", False, True),
              _repeating_token_attention_read.__wrapped__(False)]
    for check in checks:
        assert check.uncalibrated == ATTENTION_NULL_UNDERIVED
        with pytest.raises(ValueError, match="uncalibrated: finite-window null.*no gate"):
            gate([check], 0.15)
