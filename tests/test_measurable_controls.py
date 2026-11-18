"""Executed negative controls of the readings `measurable` and `route.spreads` discharge (the assumption-removal bar):
for each, a graph just outside the guard where the assumption really fails, measured through the shipped ops
(`GraphModel`), on which the engine still states it."""
import functools
import math
from collections import Counter
from statistics import fmean, stdev

import pytest
import torch

from tensor_engine import ADAM, Graph, measurable
from tensor_engine.assumptions import SYMMETRIC_ACT_INPUT, VANISHING_Z_DOT
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.primitives.route import SPREAD_ROUTING
from tensor_engine.provenance import UNCORRELATED_COORDINATES
from tensor_engine.solve import derive_for
from tests.derivation_grid import GRAPHS
from tests.test_claims_positivity import _divided
from tests.test_measurable import (Experiment, build, check_grids, copies, cross_moment_t, make_case, negated,
                                   stored_axis)
from tests.test_routing import _fixed_route


def _recorded(graph, sizes: dict, batch: int = 2, seq: int = 3) -> dict:
    """Every recorded tensor of one forward of the shipped model (`GraphModel`), the named dims at ``sizes``."""
    base = {d.name: sizes.get(d.name, d.extent or 8) for d in graph.dims.values()}
    model, inputs = build(graph, base, batch=batch, seq=seq)
    with torch.no_grad():
        return model(None, record=True, inputs=inputs)[1]


def _cosine(recorded, a: str, b: str) -> float:
    x, y = recorded[a][0], recorded[b][0]
    return torch.nn.functional.cosine_similarity(x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1]), dim=-1
                                                 ).abs().mean().item()


def test_zdot_control_a_weight_read_back_on_its_own_transpose():
    """W (W^T c), W tied (`tied_roundtrip`): the Z-dot term is the LLN diagonal n sigma^2 c, so Wf's output aligns with
    c, 1 - cos falling like 1 / n (16 times over n = 16 -> 256; the check takes at least 4, the geometric midpoint with
    no effect); untied (W' its own draw) it is a CLT sum, its cosine with the 8-dim code a random one's (1 - cos at least
    1/2). The engine states vanishing Z-dot at the tied use only."""
    tied = [_cosine(_recorded(M.tied_roundtrip(True), {"hidden": n}), "V1", "Wf") for n in (16, 256)]
    untied = _cosine(_recorded(M.tied_roundtrip(False), {"hidden": 256}), "V1", "Wf")
    assert 1 - tied[1] <= (1 - tied[0]) / 4 and 1 - untied >= 0.5, (tied, untied)
    for is_tied in (True, False):
        g = M.tied_roundtrip(is_tied)
        assert (VANISHING_Z_DOT in measurable.stated(g.tensors["Wf"].producer, measurable.analyse(g))) is is_tied


@pytest.mark.parametrize("fn", ["silu", "gelu", "hardswish"])
def test_symmetric_input_control_a_shifted_pre_activation(fn):
    """phi(z - 3) with z a fresh random map's output (no sign flip negates z - 3): the pairing bound
    E phi(u)^2 >= E u^2 / 4 fails at every width (measured mean square ratio below 1/4 at widths 16 and 256); the
    engine states the symmetric reading there."""
    def graph():
        return _divided(lambda g, h: g.act(g.offset(h, "shift", value=-3.0), fn, "act"))
    for n in (16, 256):
        rec = _recorded(graph(), {"d": n, "flat": n}, batch=16, seq=8)
        u, y = rec["shift"][0], rec["act"][0]
        assert y.pow(2).mean() < u.pow(2).mean() / 4, (fn, n, y.pow(2).mean().item(), u.pow(2).mean().item())
    assert SYMMETRIC_ACT_INPUT in derive_for(graph(), ADAM).stated


def test_grid_conformance_covers_every_kind_of_fact():
    """`check_grids` over the scores graph's regroup, partial regroup, view and GQA-style copy variants executes a
    multi-axis grid, a regrouped one, an entry copy and a rotation-justified axis (the check cannot pass vacuously)."""
    sizes = {"vocab": 8, "d_model": 16, "heads": 4, "head_dim": FEATURES, "half": FEATURES // 2, "rows": 4 * FEATURES,
             "heads2": 8, "head_dim2": FEATURES // 2}
    total = Counter()
    for variant in (dict(split=True), dict(partial=True), dict(view=True), dict(copy="repeat"), dict(copy="concat"),
                    dict(split=True, view=True)):
        total.update(check_grids(make_case("scores", _scores(**variant), sizes)))
    print(f"grid conformance: {dict(total)}")
    assert all(total[k] for k in ("multi", "regrouped", "copy executed", "rotation")), total


def test_spread_routing_control_relu_scores_can_select_a_zero_normaliser():
    """Two fixed members, both selected, relu scores of a fresh router: both scores are 0, S = 0 and the executed route
    is NaN at a position with probability 1/4 at every width (the fraction of NaN positions over 512 positions is
    within 6 binomial deviations of 1/4 at widths 16 and 256); the engine states spread routing there."""
    graph = lambda: _fixed_route(("relu",), False, 2, 2)      # noqa: E731
    for n in (16, 256):
        out = _recorded(graph(), {"d_model": n, "ff": n}, batch=64, seq=8)["routed"][0]
        nan = out.isnan().any(-1).double().mean().item()
        assert abs(nan - 0.25) <= 6 * (0.25 * 0.75 / 512) ** 0.5, (n, nan)
    route = next(op for op in graph().ops if op.kind == "route")
    assert SPREAD_ROUTING in of(route).stated(route)


HEADS, FEATURES = 2048, 8        # independent heads: one forward draws HEADS independent copies of each operand


def _scores(copy: str | None = None, split: bool = False, centred: bool = False, random_gain: str | None = None,
            partial: bool = False, view: bool = False) -> Graph:
    """q . k per head: each operand rms-normed (``centred``: q layer-normed; ``random_gain``: "q" or "k", that gain a
    random draw), rotated by rope over its features. ``split``: the map's rows are one axis regrouped into (heads,
    features). ``partial``: the normed map is regrouped into (heads2, head_dim2), neither axis kept. ``view``: the
    rotated operand is viewed again as (heads, features). ``copy``: FEATURES / 2 rotated entries, concatenated twice
    ("concat") or each repeated ("repeat", `repeat_interleave`)."""
    g = Graph()
    vocab, d, rows = g.dim("vocab"), g.dim("d_model", width=1), g.dim("rows")
    heads, head_dim, half = g.dim("heads"), g.dim("head_dim"), g.dim("half")
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    own = half if copy else head_dim
    heads2, head_dim2 = (g.dim("heads2"), g.dim("head_dim2")) if partial else (heads, head_dim)
    if random_gain:
        g.init_laws[f"{random_gain}_gain"] = "normal"

    def operand(c):
        x = g.linear(h, rows if split else (heads, own), f"W_{c}")
        x = g.reshape(x, (heads, own), f"{c}_view") if split else x
        x = g.norm(x, f"{c}_norm", over=(own,), gain_dims=(own,), kind="layer" if centred and c == "q" else "rms",
                   **({"param_name": f"{c}_gain"} if random_gain == c else {}))
        x = g.reshape(x, (heads2, head_dim2), f"{c}_regroup") if partial else x
        x = g.rope(x, f"{c}_rope", over=head_dim2 if partial else own)
        x = g.reshape(x, (heads, own), f"{c}_view2") if view else x
        if copy == "repeat":
            return g.expand(x, (heads, head_dim), f"{c}_copy", new=())
        return g.concat([x, x], (heads, head_dim), f"{c}_copy") if copy else x
    q, k = operand("q"), operand("k")
    scores = g.contract(q, k, over=head_dim2, name="scores", scale=None, free_axes=("width",))
    v = g.linear(h, (heads2, head_dim2), "W_v")
    g.loss(g.linear(g.attend(g.softmax(scores, "probs"), v, "attn"), vocab, "unembed"))
    return g


def _operands(graph, heads: int = HEADS):
    """(graph, model, facts, recorded tensors, inputs) of one forward of the shipped model."""
    sizes = {"vocab": 8, "d_model": 16, "heads": heads, "head_dim": FEATURES, "half": FEATURES // 2,
             "heads2": 2 * heads, "head_dim2": FEATURES // 2, "rows": heads * FEATURES}
    model, inputs = build(graph, sizes, batch=2, seq=3)
    with torch.no_grad():
        recorded = model(None, record=True, inputs=inputs)[1]
    return model, measurable.analyse(model.graph), {name: value[0] for name, value in recorded.items()}, inputs


def _off_diagonal(x: torch.Tensor) -> float:
    """N times the mean squared correlation between distinct features of x (batch, position, head, feature) over its
    N = HEADS heads (the independent unit: each head's rows are its own draw), at the positions after the first (its
    rotation is the identity). Null: a normed head is uniform on the sphere of R^F, not independent features, so
    N E c^2 -> E[x_a^2 x_b^2] / (E x_a^2)^2 = F / (F + 2) = 0.8 (`NULL_MEANS`); the cells share each head's weights
    (and may repeat a token), so their spread is simulated (`_simulated`), not that of independent pairs."""
    x = x[:, 1:]
    cov = torch.einsum("bsha,bshc->bsac", x, x) / x.shape[2]
    scale = cov.diagonal(dim1=-2, dim2=-1).sqrt()
    corr = cov / (scale.unsqueeze(-1) * scale.unsqueeze(-2))
    return corr[..., ~torch.eye(x.shape[-1], dtype=torch.bool)].pow(2).mean().item() * x.shape[2]


def _rotated_pair(x: torch.Tensor) -> float:
    """The mean |correlation| of the entries rope rotates together (i, i + F / 2) over the heads, after position 0.
    Null: c about normal with variance F / ((F + 2) N) (`_off_diagonal`), so E |c| = sqrt(2 F / (pi (F + 2) N)) =
    0.0158 (`NULL_MEANS`); its spread is simulated (`_simulated`)."""
    x = x[:, 1:]
    first, second = x.chunk(2, -1)
    corr = (first * second).mean(2) / (first.pow(2).mean(2) * second.pow(2).mean(2)).sqrt()
    return corr.abs().mean().item()


def _second_moment_ratio(recorded: dict) -> float:
    """The contraction's second moment over heads, E (sum_i q_i k_i)^2, of the executed operands, over the uncorrelated
    reading sum_i E q_i^2 E k_i^2 (E: the mean over heads), averaged over the query and key positions. Null 1 (and k for
    k copies of every entry: (sum_j k q_j k_j)^2 over k sum_j q_j^2 k_j^2), exact in expectation for independent q, k
    with uncorrelated coordinates; the cells share the heads' weights, so its spread is simulated (`_simulated`)."""
    q, k = recorded.get("q_copy", recorded["q_rope"]), recorded.get("k_copy", recorded["k_rope"])
    second = torch.einsum("bshd,bthd->bsth", q, k).pow(2).mean(-1)
    return (second / torch.einsum("bsd,btd->bst", q.pow(2).mean(2), k.pow(2).mean(2))).mean().item()


def _states_uncorrelated(graph) -> bool:
    return any(s.name == UNCORRELATED_COORDINATES.name for s in derive_for(graph, ADAM).stated)


Z = 5                       # standard errors of a mean (`_t`, `test_null_calibration`)
ALPHA, CALIBRATION_SEEDS, VALIDATION_SEEDS = 1e-2, 2000, 2000
NULL_MEANS = {"off": FEATURES / (FEATURES + 2), "rot": math.sqrt(2 * FEATURES / (math.pi * (FEATURES + 2) * HEADS))}
VARIANTS = {"certified": {}, "partial": {"partial": True}, "concat": {"copy": "concat"}, "repeat": {"copy": "repeat"},
            "gain_q": {"random_gain": "q"}, "gain_k": {"random_gain": "k"}}
CENTRES = {"certified": 1.0, "partial": 1.0, "concat": 2.0, "repeat": 2.0}     # the second-moment ratio's null value
STATISTICS = {"certified": ("off", "rot", "band"), "partial": ("off",), "concat": ("band",), "repeat": ("band",),
              "gain_q": ("rot",), "gain_k": ("rot",)}
OPERANDS = {"gain_q": "k", "gain_k": "q"}       # a random gain's control reads the other operand at its null
# The (1 - ALPHA) quantiles of each null statistic over the CALIBRATION_SEEDS draws (`_calibrated`, recorded to 3
# figures): "off" and "rot" of one operand, "band" the |second-moment ratio - centre|. A random gain's graph draws
# other data, so its gain-free operand's null is its own.
THRESHOLDS = {("certified", "off"): 1.07, ("certified", "rot"): 0.0235, ("certified", "band"): 0.0204,
              ("partial", "off"): 1.46, ("concat", "band"): 0.0296, ("repeat", "band"): 0.0296,
              ("gain_q", "rot"): 0.0233, ("gain_k", "rot"): 0.0232}
OFF, ROT, BAND = (THRESHOLDS["certified", s] for s in ("off", "rot", "band"))


@functools.cache
def _simulated(variant: str) -> dict[str, list[list[float]]]:
    """Per init draw (seeds 1 .. CALIBRATION_SEEDS + VALIDATION_SEEDS, none the checks' seed 0) of the shipped
    ``_scores`` model of ``VARIANTS[variant]``, the data fixed: "off" and "rot" of its `OPERANDS` (default both: the
    weights of q and k are independent draws), "ratio" and its "band" of the contraction (where it has a centre)."""
    model, _, _, inputs = _operands(_scores(**VARIANTS[variant]))
    exp, out = Experiment(model, inputs), {"off": [], "rot": [], "ratio": [], "band": []}
    for seed in range(1, CALIBRATION_SEEDS + VALIDATION_SEEDS + 1):
        rec = {name: value[0] for name, value in exp.draw(seed).items()}
        operands = OPERANDS.get(variant, "qk")
        out["off"].append([_off_diagonal(rec.get(f"{c}_copy", rec[f"{c}_rope"])) for c in operands])
        out["rot"].append([_rotated_pair(rec[f"{c}_rope"]) for c in operands])
        if variant in CENTRES:
            out["ratio"].append([_second_moment_ratio(rec)])
            out["band"].append([abs(out["ratio"][-1][0] - CENTRES[variant])])
    return out


def _samples(variant: str, stat: str) -> tuple[list[float], list[float]]:
    """The statistic's calibration and validation draws (disjoint seeds), flattened."""
    draws = _simulated(variant)[stat]
    flat = lambda part: [x for seed in part for x in seed]     # noqa: E731
    return flat(draws[:CALIBRATION_SEEDS]), flat(draws[CALIBRATION_SEEDS:])


def _quantile(values: list[float], level: float) -> float:
    return sorted(values)[min(len(values) - 1, math.ceil(level * len(values)) - 1)]


def _calibrated(variant: str, stat: str) -> float:
    """The (1 - ALPHA) empirical quantile of the statistic over the calibration seeds."""
    return _quantile(_samples(variant, stat)[0], 1 - ALPHA)


def check_threshold(label, calibration: list[float], validation: list[float], recorded: float):
    """A recorded (1 - ALPHA) quantile on its calibration and disjoint validation draws (`test_null_calibration`)."""
    n = len(calibration)
    spread = 3 * math.sqrt(ALPHA * (1 - ALPHA) / n)
    low, high = _quantile(calibration, 1 - ALPHA - spread), _quantile(calibration, 1 - ALPHA + spread)
    assert low * 0.995 <= recorded <= high * 1.005, (label, low, recorded, high)
    rate = sum(x > recorded for x in validation) / len(validation)
    bound = 3 * math.sqrt(ALPHA * (1 - ALPHA) * (1 / n + 1 / len(validation)))
    print(f"null {label}: threshold {recorded}, validation exceedance {rate:.4f} (alpha {ALPHA})")
    assert abs(rate - ALPHA) <= bound, (label, rate, bound)


@pytest.mark.slow
@pytest.mark.parametrize("variant", VARIANTS)
def test_null_calibration(variant):
    """The one-sided rejection level ALPHA = 1e-2 of each null statistic (off-diagonal, rotated pair, second-moment
    ratio band, partial-regroup off-diagonal, copy ratio band), calibrated at the operating point (F = 8, N = 2048, the
    checks' sizes and data) through the shipped model: the recorded THRESHOLDS are the (1 - ALPHA) quantiles of the
    statistic over CALIBRATION_SEEDS = 2000 independent init draws, each within the quantile's Monte Carlo error (the
    order-statistic interval at levels 1 - ALPHA +- 3 sqrt(ALPHA (1 - ALPHA) / n), n the draws, the recording's 3
    figures of rounding apart); on VALIDATION_SEEDS = 2000 disjoint draws the exceedance rate is within 3 sqrt(ALPHA
    (1 - ALPHA) (1 / n_cal + 1 / n_val)) of ALPHA (the validation's and the threshold's binomial errors); and the
    derived null means (`NULL_MEANS`; the partial regroup's operands, F / 2 features of 2N heads, are at the same F /
    (F + 2); a copy doubles the ratio) hold within Z standard errors. The controls' thresholds (10, 0.1) lie at least
    twice beyond the certified nulls' quantiles."""
    for stat in STATISTICS[variant]:
        check_threshold((variant, stat), *_samples(variant, stat), THRESHOLDS[variant, stat])
    for stat, mean in {"off": NULL_MEANS["off"], "rot": NULL_MEANS["rot"], "ratio": CENTRES.get(variant)}.items():
        if stat in STATISTICS[variant] or (stat == "ratio" and "band" in STATISTICS[variant]):
            values = [x for part in _samples(variant, stat) for x in part]
            assert abs(fmean(values) - mean) <= Z * stdev(values) / len(values) ** 0.5, (variant, stat, fmean(values))
    if variant == "certified":
        rots = (ROT, THRESHOLDS["gain_q", "rot"], THRESHOLDS["gain_k", "rot"])
        assert 10 >= 2 * max(OFF, THRESHOLDS["partial", "off"]) and 0.1 >= 2 * max(rots), (OFF, rots)


@pytest.mark.parametrize("split", [False, True], ids=["rows", "split rows"])
def test_rotated_operands_are_certified_uncorrelated_and_measured_so(split):
    """norm -> rope over the features of a linear map's rows (``split``: its rows regrouped into heads x features): the
    entries are uncorrelated (a slice of the map negates one entry, the norm and the rotation of equal-moment pairs keep
    the diagonal covariance), so the engine does not state `UNCORRELATED_COORDINATES`, on the deep modern model too,
    and the executed operands' correlations are within their null (`_off_diagonal`, `_rotated_pair`) and the
    contraction's second moment is its uncorrelated reading's (`_second_moment_ratio`), inside the calibrated
    thresholds (`THRESHOLDS`; the split rows' operands have its law, the regroup moving no entry)."""
    for graph in (_scores(split=split), GRAPHS["deep_modern_tied_pos"]()):
        facts = measurable.analyse(graph)
        for name in ("q_rope", "k_rope"):
            t = graph.tensors[name]
            assert measurable.uncorrelated_along(facts, t, t.dims.index(graph.dims["head_dim"])), name
        assert not _states_uncorrelated(graph)
    _, _, recorded, _ = _operands(_scores(split=split))
    for name in ("q_rope", "k_rope"):
        assert _off_diagonal(recorded[name]) <= OFF and _rotated_pair(recorded[name]) <= ROT, name
    assert abs(_second_moment_ratio(recorded) - 1) <= BAND


@pytest.mark.parametrize("split", [False, True], ids=["rows", "split rows"])
def test_rotated_operand_follows_its_slice_bit_for_bit(split):
    """The fact is one slice of W_q's rows: negating row e negates the normed query's entries it indexes alone (a
    feature of every head; split: the one entry (e // F, e % F)), and the rotated query is exactly the shipped rope of
    that (the entries and their pair partners change, the rest bit-identical); negating both rows of a rotated pair
    negates both rotated entries alone."""
    model, facts, _, inputs = _operands(_scores(split=split), heads=4)
    graph, exp = model.graph, Experiment(model, inputs)
    rope = graph.tensors["q_rope"].producer
    axis = graph.tensors["q_rope"].dims.index(graph.dims["head_dim"])
    (grid,) = [e for e in facts.grids["q_norm"]["W_q"] if axis in e[0]]
    stored, key = stored_axis(model, "W_q", *grid[1]), copies(model, "W_q")[0]
    base = exp.base["q_norm"][0]
    row = FEATURES + 1 if split else 1
    partner = row + FEATURES // 2

    def entries(*rows):
        where = torch.zeros_like(base, dtype=torch.bool)
        for r in rows:
            if split:
                where[..., r // FEATURES, r % FEATURES] = True
            else:
                where.select(base.dim() - 2 + axis, r).fill_(True)
        return where
    single = exp.negate("W_q", None, stored, row)
    if split:
        assert negated(exp.base["q_view"][0], single["q_view"][0], entries(row))
    assert negated(base, single["q_norm"][0], entries(row))
    assert torch.equal(single["q_rope"][0], of(rope).run(rope, [single["q_norm"][0]], None, None))
    changed = (single["q_rope"][0] != exp.base["q_rope"][0]).any(0).any(0)
    assert torch.equal(changed, entries(row, partner).any(0).any(0))

    def pair(params):
        params[key].select(stored, row).neg_()
        params[key].select(stored, partner).neg_()
    assert negated(exp.base["q_rope"][0], exp.run(pair)["q_rope"][0], entries(row, partner))


@pytest.mark.parametrize("copy", ["concat", "repeat"])
def test_copy_control_a_repeated_entry_is_stated_and_multiplies_the_second_moment(copy):
    """concat(x, x) or each entry of x twice in a row (`repeat_interleave`), of rotated entries: no slice negates one
    entry of the operand, so the engine states `UNCORRELATED_COORDINATES`; the executed pairs are equal (concat: i and
    i + F / 2, repeat: 2j and 2j + 1; correlation 1, `_off_diagonal` at least 10) and the contraction's second moment
    is 2 times the uncorrelated reading (k = 2 copies, `_second_moment_ratio`), where the graph without the copy is
    at 1."""
    graph = _scores(copy=copy)
    assert _states_uncorrelated(graph)
    _, facts, recorded, _ = _operands(graph)
    assert not measurable.uncorrelated_along(facts, graph.tensors["q_copy"], 1)
    assert _off_diagonal(recorded["q_copy"]) >= 10
    assert abs(_second_moment_ratio(recorded) - 2) <= THRESHOLDS[copy, "band"]


def test_unequal_moment_control_a_random_gain_rotates_a_correlated_pair():
    """A random gain before the rotation: entries stay uncorrelated but their second moments g_i^2 differ within a pair,
    so the rotated pair has covariance cs (g_a^2 - g_b^2) E x^2 (equal moments are what keeps it zero), measured at
    least 0.1, beyond the null's threshold (`_rotated_pair`, `THRESHOLDS`); the engine states the reading (the gain's
    entries are not alike) while the key, with no gain draw, is certified."""
    graph = _scores(random_gain="q")
    _, facts, recorded, _ = _operands(graph)
    assert _states_uncorrelated(graph)
    assert not measurable.uncorrelated_along(facts, graph.tensors["q_rope"], 1)
    assert measurable.uncorrelated_along(facts, graph.tensors["k_rope"], 1)
    assert _rotated_pair(recorded["q_rope"]) >= 0.1 and _rotated_pair(recorded["k_rope"]) <= THRESHOLDS["gain_q", "rot"]


def test_centring_control_a_layer_norm_correlates_the_entries():
    """LayerNorm's centring subtracts the mean of every entry, so negating one entry moves them all (no slice) and the
    engine states the reading; executed, the normed entries have correlation -1 / (F - 1) and the rotated ones are
    correlated (`_off_diagonal` at least 10), where the rms-normed key is at its null."""
    graph = _scores(centred=True)
    _, facts, recorded, _ = _operands(graph)
    assert _states_uncorrelated(graph)
    assert not measurable.uncorrelated_along(facts, graph.tensors["q_rope"], 1)
    assert _off_diagonal(recorded["q_rope"]) >= 10 and _off_diagonal(recorded["k_rope"]) <= OFF


def test_unequal_moment_control_on_the_key_side_alone():
    """The random gain on the key only: the key's rotated pairs are correlated (measured at least 0.1, beyond the null's
    threshold) and the engine states the reading, the query (no gain draw) is certified and at its null."""
    graph = _scores(random_gain="k")
    _, facts, recorded, _ = _operands(graph)
    assert _states_uncorrelated(graph)
    assert not measurable.uncorrelated_along(facts, graph.tensors["k_rope"], 1)
    assert measurable.uncorrelated_along(facts, graph.tensors["q_rope"], 1)
    assert _rotated_pair(recorded["k_rope"]) >= 0.1 and _rotated_pair(recorded["q_rope"]) <= THRESHOLDS["gain_k", "rot"]


def test_partial_regroup_control_is_stated_though_the_executed_operand_is_at_its_null():
    """A normed (heads, head_dim) map regrouped into (heads2, head_dim2), neither axis kept: a slice's grid is partly in
    the regrouped block, so no grid reaches the rotation and the engine states the reading (conservative: independent
    rows stay uncorrelated, and the executed operands are at their null, `_off_diagonal`)."""
    graph = _scores(partial=True)
    _, facts, recorded, _ = _operands(graph)
    assert _states_uncorrelated(graph)
    assert not measurable.uncorrelated_along(facts, graph.tensors["q_rope"], 1)
    assert all(_off_diagonal(recorded[n]) <= THRESHOLDS["partial", "off"] for n in ("q_rope", "k_rope"))


def test_depth_tied_projection_control_is_stated_where_the_tied_weight_reaches_the_stream():
    """W_q shared by every layer of the deep modern model (`Graph.tie_depth`): the engine keeps the statement where the
    tied weight reaches the stream the deeper layers read and certifies the untied model (structural: the tied stream's
    correlation is not measured)."""
    untied = GRAPHS["deep_modern_tied_pos"]()
    tied = GRAPHS["deep_modern_tied_pos"]()
    tied.tie_depth("W_q")
    assert not _states_uncorrelated(untied)
    assert _states_uncorrelated(tied)
    assert not measurable.uncorrelated_along(measurable.analyse(tied), tied.tensors["q_rope"], 1)


@pytest.mark.parametrize("split", [False, True], ids=["rows", "split rows"])
def test_the_operand_grids_negate_exactly_their_entries(split):
    """The grid facts of the rotated operands, including the regrouped one, by executed negation of the slice."""
    sizes = {"vocab": 8, "d_model": 16, "heads": 4, "head_dim": FEATURES, "half": FEATURES // 2, "rows": 4 * FEATURES}
    case = make_case("scores", _scores(split=split), sizes)
    regrouped = [e for per in case[2].grids.values() for els in per.values() for e in els if e[3]]
    assert bool(regrouped) is split and check_grids(case)["grids"]


GROUP_HEADS, GROUP_DRAWS = 8192, 8      # independent units: heads x init draws x the two operands


def _regrouped_norms(twin: bool = False) -> Graph:
    """Per operand: rows (12 H) regrouped to (H, 3, 4), l2-normed (clamped, no gain) over the 4; then (unless ``twin``)
    regrouped to (H, 2, 6) and l2-normed over the 6; rope over the last dim (base 1, position scale pi / 4: every pair
    turns by pi / 4 at position 1); q . k over that fixed dim."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, rows = g.dim("heads", width=1), g.dim("rows", width=1)
    three, four, two, six = (g.dim(n, base_size=b) for n, b in (("three", 3), ("four", 4), ("two", 2), ("six", 6)))
    last = four if twin else six
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")

    def operand(c):
        x = g.reshape(g.linear(h, rows, f"W_{c}"), (heads, three, four), f"{c}_split")
        x = g.norm(x, f"{c}_norm4", gain=False, over=(four,), kind="l2", clamp=True)
        if not twin:
            x = g.reshape(x, (heads, two, six), f"{c}_regroup")
            x = g.norm(x, f"{c}_norm6", gain=False, over=(six,), kind="l2", clamp=True)
        return g.rope(x, f"{c}_rope", over=last, base=1, position_scale=math.pi / 4)
    g.loss(g.linear(g.contract(operand("q"), operand("k"), over=last, name="scores", scale=None,
                               free_axes=("width",)), vocab, "unembed"))
    return g


def _group_samples(graph, normed: str, a: int, b: int) -> dict[str, torch.Tensor]:
    """Over GROUP_DRAWS init draws (seeds 1..) of the shipped model at GROUP_HEADS heads, one sequence of two
    positions, both operands, the first group of the last dim: per (draw, operand, head) the normed entries' squares
    y_a^2, y_b^2 at position 1 and the rotated products z_a z_b at positions 0 (the identity) and 1, and each group's
    squared norm."""
    sizes = {"vocab": 8, "d_model": 16, "heads": GROUP_HEADS, "rows": 12 * GROUP_HEADS, "three": 3, "four": 4,
             "two": 2, "six": 6}
    model, inputs = build(graph, sizes, batch=1, seq=2)
    exp, out = Experiment(model, inputs), {}
    for seed in range(1, GROUP_DRAWS + 1):
        rec = exp.draw(seed)
        for c in "qk":
            y, z = (rec[name][0][0, :, :, 0] for name in (f"{c}_{normed}", f"{c}_rope"))     # (position, head, entry)
            for key, value in (("ya", y[1, :, a] ** 2), ("yb", y[1, :, b] ** 2), ("z0", z[0, :, a] * z[0, :, b]),
                               ("z1", z[1, :, a] * z[1, :, b]), ("norm", y.pow(2).sum(-1))):
                out.setdefault(key, []).append(value.reshape(-1))
    return {key: torch.cat(values) for key, values in out.items()}


def _t(x: torch.Tensor) -> float:
    """The mean of independent units over its standard error: N(0, 1) up to the CLT where the mean is 0."""
    return (x.mean() / (x.std() / x.numel() ** 0.5)).item()


def test_regrouped_norm_control_mixes_unequal_entries_into_a_rotated_pair():
    """A norm over 4 leaves each 4-group exchangeable; regrouping into 6-groups puts a whole unit 4-vector A and half of
    another, B, in one group, so after the norm over the 6 (S = B0^2 + B1^2 ~ Uniform(0, 1)) E y1^2 = E[A1^2 / (1 + S)]
    = ln2 / 4 and E y4^2 = E[(S / 2) / (1 + S)] = (1 - ln2) / 2 differ, and rope at position 1 (pi / 4) gives
    E[z1 z4] = cs (E y1^2 - E y4^2) = 3 ln2 / 8 - 1 / 4 = 0.0099 for unit-normalised groups (each group's squared norm
    is 1 to rounding). The engine drops the exchangeable level at the regroup and states `UNCORRELATED_COORDINATES` at
    the contraction. Measured over 131072 independent (draw, operand, head) units (`_t`): y1^2 and y4^2 and z1 z4 are
    their predictions within Z standard errors and E[z1 z4] is at least Z of them from 0, while position 0's pair (the
    identity rotation; zero by the slice flip of B0's row) is the calibrated null: within Z of 0 (Z = 5: two-sided
    normal level 5.7e-7)."""
    graph = _regrouped_norms()
    facts = measurable.analyse(graph)
    assert not any(measurable.uncorrelated_along(facts, graph.tensors[f"{c}_rope"], 2) for c in "qk")
    (stated,) = [s for s in derive_for(graph, ADAM).stated if s.name == UNCORRELATED_COORDINATES.name]
    assert "scores (q_rope along six" in stated.statement and "scores (k_rope along six" in stated.statement
    sample = _group_samples(graph, "norm6", 1, 4)
    assert torch.allclose(sample["norm"], torch.ones_like(sample["norm"]), rtol=0, atol=1e-12)
    log2 = math.log(2)
    for key, predicted in (("ya", log2 / 4), ("yb", (1 - log2) / 2), ("z1", 3 * log2 / 8 - 1 / 4)):
        assert abs(_t(sample[key] - predicted)) <= Z, (key, sample[key].mean().item(), predicted)
    assert _t(sample["ya"] - sample["yb"]) >= Z and _t(sample["z1"]) >= Z and abs(_t(sample["z0"])) <= Z


def test_regrouped_norm_twin_without_the_regroup_is_certified_and_at_its_null():
    """The same chain without the second regroup (norm over the 4, rope over the 4): the rotated pair (1, 3) lies in one
    exchangeable group, the engine certifies the rotation (no `UNCORRELATED_COORDINATES`), and over the same units the
    pair's second moments agree and its rotated cross moment is at its null (within Z standard errors of 0)."""
    graph = _regrouped_norms(twin=True)
    facts = measurable.analyse(graph)
    assert all(measurable.uncorrelated_along(facts, graph.tensors[f"{c}_rope"], 2) for c in "qk")
    assert not _states_uncorrelated(graph)
    sample = _group_samples(graph, "norm4", 1, 3)
    assert abs(_t(sample["ya"] - sample["yb"])) <= Z and abs(_t(sample["z1"])) <= Z and abs(_t(sample["z0"])) <= Z


def test_cross_moment_check_fires_on_unequal_pairs():
    """`check_grids`' moment check (`cross_moment_t`) rejects a rotation of unequal pairs: rope (pi / 4 at position 1)
    over [a, b + 3], a and b fresh maps, rotates pairs whose second moments differ by 9: E[z_a z_b] = cs (E a^2 -
    E (b + 3)^2) = -9 / 2 at position 1 (cs = 1 / 2); the engine does not certify the axis (two varying slots)."""
    g = Graph()
    vocab, d, heads, half, head_dim = g.dim("vocab"), g.dim("d_model", width=1), g.dim("heads"), g.dim("half"), \
        g.dim("head_dim")
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    shifted = g.offset(g.linear(h, (heads, half), "W_b"), "shift", value=3.0)
    pairs = g.concat([g.linear(h, (heads, half), "W_a"), shifted], (heads, head_dim), "pairs")
    rotated = g.rope(pairs, "rotated", over=head_dim, base=1, position_scale=math.pi / 4)
    g.loss(g.linear(g.contract(rotated, rotated, over=head_dim, name="scores", scale=None), vocab, "unembed"))
    model, inputs = build(g, {"vocab": 8, "d_model": 16, "heads": 2, "half": 2, "head_dim": 4})
    assert not measurable.uncorrelated_along(measurable.analyse(model.graph), model.graph.tensors["rotated"], 1)
    largest, threshold = cross_moment_t(Experiment(model, inputs), {"rotated": {1}})
    assert largest > threshold, (largest, threshold)


POOL_WIDTH, POOL_DRAWS = 256, 2000      # the projections' input width; independent init draws (the units of `_t`)


def _pooled_scores(kind: str) -> Graph:
    """Per operand: a map of a dense input to FEATURES channels, rope over them, the two positions laid out as a
    (1, 2) image and pooled (``kind``) to one, viewed as a token; q . k over the channels."""
    g = Graph()
    d, feature = g.dim("d", width=1), g.dim("feature", base_size=FEATURES)
    x = g.input("x", d, encoding="dense")

    def operand(c):
        rotated = g.rope(g.linear(x, feature, f"W_{c}"), f"{c}_rope", over=feature)
        image = g.reshape(g.reshape(rotated, (feature,), f"{c}_channels", order=(0, 2, 1)), (feature,), f"{c}_image")
        image.producer.attrs.update(physical_shape=("batch", feature, 1, 2), source_batch_axis=0)
        pooled = g.spatial_pool(image, f"{c}_pool", {"kind": kind, "kernel_size": (1, 2)},
                                input_shape=("batch", feature, 1, 2))
        token = g.reshape(pooled, (feature,), f"{c}_token")
        token.producer.attrs.update(physical_shape=("batch", 1, feature), source_batch_axis=0)
        return token
    scores = g.contract(operand("q"), operand("k"), over=feature, name="scores", scale=None)
    g.loss(g.linear(g.attend(g.softmax(scores, "probs"), g.linear(x, g.dim("dv"), "W_v"), "attn"), g.dim("vocab"),
                    "unembed"))
    return g


def _pooled_units(kind: str) -> dict[str, torch.Tensor]:
    """Per init draw (seeds 1 .. POOL_DRAWS) of the shipped model, one example whose positions are all ones and
    alternating +-1 (orthogonal, equal length: the rotated projections are independent N(0, v I) vectors at the two
    positions): per operand the pooled channels' mean cross product over i != j and mean square, and per draw s^2 and
    sum_i q_i^2 k_i^2 of the contraction s = q . k."""
    model, _ = build(_pooled_scores(kind), {"d": POOL_WIDTH, "feature": FEATURES, "dv": 8, "vocab": 8}, batch=1, seq=2)
    ones = torch.ones(POOL_WIDTH, dtype=torch.float64)
    exp, out = Experiment(model, {"x": torch.stack([ones, (-1) ** torch.arange(POOL_WIDTH) * ones])[None]}), {}
    for seed in range(1, POOL_DRAWS + 1):
        rec = exp.draw(seed)
        q, k = (rec[f"{c}_token"][0].reshape(-1) for c in "qk")
        for m in (q, k):
            out.setdefault("cross", []).append((m.sum() ** 2 - m.pow(2).sum()) / (FEATURES * (FEATURES - 1)))
            out.setdefault("square", []).append(m.pow(2).mean())
        out.setdefault("s2", []).append((q @ k) ** 2)
        out.setdefault("diagonal", []).append((q * k).pow(2).sum())
    return {key: torch.stack(values) for key, values in out.items()}


def test_max_pool_control_selects_correlated_channels():
    """A max selects by value, so zero cross moments do not pass it: of independent Z1, Z2 ~ N(0, v I) the pooled
    M = max(Z1, Z2) has E M_i^2 = v and E[M_i M_j] = (E M_i)^2 = v / pi for i != j, and the contraction of independent
    operands has E s^2 = vq vk F [1 + (F - 1) / pi^2], 1 + 7 / pi^2 = 1.71 times the diagonal reading's sum_i E q_i^2
    E k_i^2 at F = 8. The engine keeps no uncorrelated axis through the pool and states `UNCORRELATED_COORDINATES`.
    Measured over POOL_DRAWS independent draws (`_t`, Z standard errors): the cross moment is positive, and it and E s^2
    are their predictions (zero-mean unit statistics: cross - square / pi, s^2 - (1 + 7 / pi^2) diagonal), while s^2
    exceeds the diagonal reading."""
    graph = _pooled_scores("max")
    facts = measurable.analyse(graph)
    assert measurable.uncorrelated_along(facts, graph.tensors["q_rope"], 0)
    assert not any(measurable.uncorrelated_along(facts, graph.tensors[f"{c}_{t}"], 0)
                   for c in "qk" for t in ("pool", "token"))
    assert _states_uncorrelated(graph)
    u, ratio = _pooled_units("max"), 1 + (FEATURES - 1) / math.pi ** 2
    print(f"max pool: cross / square {(u['cross'].mean() / u['square'].mean()).item():.4f} (1 / pi = "
          f"{1 / math.pi:.4f}), s^2 / diagonal {(u['s2'].mean() / u['diagonal'].mean()).item():.4f} ({ratio:.4f})")
    assert _t(u["cross"]) >= Z and abs(_t(u["cross"] - u["square"] / math.pi)) <= Z
    assert abs(_t(u["s2"] - ratio * u["diagonal"])) <= Z and _t(u["s2"] - u["diagonal"]) >= Z


def test_average_pool_twin_is_stated_and_at_its_null_here():
    """The same chain with an average: it is linear and pools each channel alone (a slice flip passes it), but it mixes
    positions, so an uncorrelatedness held at each position does not pass (sum_{p, r} E[y_ip y_jr] reads the cross
    positions); rope left no slice, so the engine states `UNCORRELATED_COORDINATES`. Conservative here: the pooled
    (Z1 + Z2) / 2 ~ N(0, v / 2 I), and over the same units the cross moment and s^2 - diagonal are within Z standard
    errors of 0."""
    graph = _pooled_scores("avg")
    assert not measurable.uncorrelated_along(measurable.analyse(graph), graph.tensors["q_pool"], 0)
    assert _states_uncorrelated(graph)
    u = _pooled_units("avg")
    print(f"avg pool: cross / square {(u['cross'].mean() / u['square'].mean()).item():.4f}, "
          f"s^2 / diagonal {(u['s2'].mean() / u['diagonal'].mean()).item():.4f}")
    assert abs(_t(u["cross"])) <= Z and abs(_t(u["s2"] - u["diagonal"])) <= Z


def test_unfold_keeps_a_kept_axis_grid_executed():
    """A tensor unfold of positions (windows of 2, overlapping) gathers entries without regrouping them: negating a row
    of the map negates its channel in every window and tap alone, the grid the engine carries (`check_grids`
    executes it); the taps repeat entries and carry none."""
    g = Graph()
    width, taps = g.dim("width", width=1), g.dim("taps")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    windows = g.unfold(h, (width, taps), "windows", {"kind": "tensor", "dimension": 1, "size": 2, "step": 1})
    g.loss(g.linear(windows, g.dim("out"), "W_out"))
    case = make_case("unfold", g, {"in": 12, "width": 24, "taps": 2, "out": 8})
    assert {axes for els in case[2].grids["windows"].values() for axes, _, _, _ in els} == {(0,)}
    assert case[2].uncorrelated["windows"] == {0} and check_grids(case)["grids"]
