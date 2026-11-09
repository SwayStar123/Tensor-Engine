"""Sequence-length axis: attention averaging over T key positions (the muS observation)."""
from dataclasses import replace
from functools import lru_cache

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Mono, derive, derive_for, parameterize, validate

from tensor_engine.model_zoo.models import attention_block

from .slope_checks import ratio_check

T = lambda p: Mono.of(seq=p)  # noqa: E731


@pytest.mark.parametrize("beta,shrink", [("1", "-1/2"), ("13/20", "-13/40"), ("0", "0")])
def test_attention_output_at_init_shrinks_with_independent_values(beta, shrink):
    """Uniform attention at init averages T values of tokens of their own; T^beta independent ones shrink it by
    T^-beta/2."""
    d = derive(attention_block(own_values=True), Assumptions(value_independence=beta))
    assert d.forward["attn"] - d.forward["W_v"] == T(shrink)
    assert d.issues == [] and d.lazy() == {}


@pytest.mark.parametrize("beta", ["1", "13/20", "0"])
def test_attention_over_maps_of_one_token_input_reads_its_values_scale(beta):
    """q, k and v of one token input meet across the keys (`Dependence.across`): the read keeps the values' scale
    whatever beta; through ids, whose Gram decays with beta, that is an upper bound where the width grows with seq (an
    issue unless beta is 0)."""
    d = derive(attention_block(), Assumptions(value_independence=beta))
    assert d.forward["attn"] == d.forward["W_v"]
    assert [i.split(":")[0] for i in d.issues] == ([] if beta == "0" else ["attn"])
    assert all("through 'tokens' only: ids" in i for i in d.issues)


def test_width_rules_do_not_depend_on_sequence_length():
    rules = parameterize(derive(attention_block()), ADAM)
    for r in rules.values():
        assert r.lr.get("seq") == 0 and r.init_std.get("seq") == 0


def test_static_unit_scaling_of_attention_costs_learning():
    """Forcing unit-scale attention output with a static factor needs T^(beta/2), which makes the
    attention pattern, the values and everything feeding them lazy by T^(-beta/2); the scores stay in the softmax's
    linear regime along seq (reported)."""
    d = derive(attention_block("scaled", unit=True, own_values=True))
    assert d.issues == ["degenerate: softmax probs reads its input scores below its own O(1) scale on the ray seq=1: the "
                        "read (trained: init scale or change) seq^(-1/2) vanishes there"]
    assert d.factors["attn_scale"] == T("1/2")
    lazy = d.lazy()
    assert {"probs", "W_v", "value_embed"} <= set(lazy)
    assert lazy["W_v"] == T("-1/2")


def test_norm_on_attention_output_gives_unit_scale_without_laziness():
    for beta in ("1", "13/20"):
        d = derive(attention_block("norm", unit=True, own_values=True), Assumptions(value_independence=beta))
        # the attention output starts at seq^-1/2: unit scale below an eps crossover
        assert d.issues == [] and d.eps_crossovers() == {("attn_norm", "seq")}
        assert d.lazy() == {}
        assert d.forward["attn_norm"] == Mono()


def test_fully_correlated_values_need_no_correction():
    d = derive(attention_block("scaled", unit=True, own_values=True), Assumptions(value_independence="0"))
    assert d.factors["attn_scale"] == Mono() and d.lazy() == {}


def test_averaged_value_change_keeps_the_values_common_part():
    """One position-shared W_v change acts on every key's input, so the attention average of the values' change keeps
    their common part (seq^-beta/2), not a CLT sum over the keys (seq^-1/2): the change matches the output's scale."""
    d = derive_for(attention_block(), ADAM, Assumptions(activation_alignment="independent", value_independence="1/2"))
    assert d.delta["attn"] == d.forward["attn"] == T("-1/4")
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
    even when the null measures low (measured -0.13 +- 0.01, findings 2026-10-30; open, todo item 1: the data's P_eff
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


@pytest.mark.xfail(strict=True, reason=(
    "open (findings 2026-11-08 'Attention over one input's maps reads its values' scale'): tokens over seq^1/2 ids "
    "(beta = 1/2 data) at d = 64 are below the crossover, seq^-beta > var(scores) / width, so the read keeps "
    "seq^-1/4 (measured -0.21) where the engine reads the values' scale (the ids issue); P36 (#143)"))
def test_attention_over_beta_half_tokens_follows_the_derived_read():
    """The read attn / W_v and the attention output follow the derivation along seq (slack 0.1)."""
    fits, d = _beta_half_fit()
    assert fits["attn / W_v out"] == pytest.approx(float((d.forward["attn"] - d.forward["W_v"]).get("seq")), abs=0.1)
    assert fits["rms attn"] == pytest.approx(float(d.forward["attn"].get("seq")), abs=0.1)


def _normed_attention(own_values: bool, seq: Mono, normed: bool = True) -> Graph:
    """q, k, v maps of one fixed-size input, ``normed`` (``own_values``: v of an input of their own), scores contracted
    over a growing head dim at a derived multiplier, softmax over ``seq`` positions."""
    g = Graph(seq=seq)
    feats, d, heads, hd = g.dim("feats"), g.dim("d", width=1), g.dim("heads"), g.dim("hd", width=1)

    def stream(name):
        h = g.linear(g.input(name, feats, encoding="dense"), d, f"W_{name}")
        return g.norm(h, f"h_{name}") if normed else h
    h = stream("x")
    q, k = g.linear(h, (heads, hd), "W_q"), g.linear(h, (heads, hd), "W_k")
    v = g.linear(stream("y") if own_values else h, (heads, hd), "W_v")
    o = g.attend(g.softmax(g.contract(q, k, over=hd, name="scores", scale=None), "probs"), v, "o")
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    return g


# T = 64..1024 at d = 16 over a 2-feature input: the scores' part of the read's mean square (~ var(z) / features) is
# above the values' mean part (~ log T / T, causal rows) from the base
NORMED_ATTENTION = dict(base={"feats": 2, "d": 16, "heads": 2, "hd": 8, "hv": 16, "out": 4}, seq=64, batch=1)
NORMED_ATTENTION_SEEDS, NORMED_ATTENTION_SIZES = 8, 0.15


def _normed_attention_read(own_values: bool):
    graph = _normed_attention(own_values, T(1))
    return ratio_check(graph, derive_for(graph, ADAM), ADAM, "seq", (1, 4, 16), quantity="forward", num="o",
                       den="W_v", seeds=NORMED_ATTENTION_SEEDS, positions=T(1), **NORMED_ATTENTION)


@pytest.mark.usefixtures("one_thread")
def test_attention_over_values_of_their_own_input_shrinks_as_derived():
    """The control: v of an input of its own averages down along seq as the engine reads it (value_independence 1)."""
    assert validate.off([_normed_attention_read(True)], NORMED_ATTENTION_SIZES) == []


@pytest.mark.usefixtures("one_thread")
def test_attention_over_maps_of_one_normed_input_keeps_its_values_scale():
    """The executed read over the values is flat along seq at a fixed width (the score-value covariance, var(z) w^T (C o
    C) w over the input's Gram C: Theta(1) over a fixed-size input), as the engine reads it (`Dependence.across`); the
    scores shrink only along width, so the read is exact here (the issue names the rays where both grow)."""
    assert validate.off([_normed_attention_read(False)], NORMED_ATTENTION_SIZES) == []


@lru_cache(maxsize=None)
def _normed_joint_read(own_values: bool, normed: bool = True):
    """The derivation and its read o / W_v with seq tied to width (T = 64..1024, d = 16..256), 12 seeds."""
    graph = _normed_attention(own_values, Mono.of(width=1), normed)
    d = derive_for(graph, ADAM)
    return d, ratio_check(graph, d, ADAM, "width", (1, 4, 16), quantity="forward", num="o", den="W_v", seeds=12,
                          positions=Mono.of(width=1), **NORMED_ATTENTION)


@pytest.mark.slow
@pytest.mark.usefixtures("one_thread")
def test_attention_over_maps_of_one_normed_input_falls_with_its_scores_where_seq_grows_with_width():
    """The derived score multiplier makes the scores width^-1/2, so where seq grows with width the score-value
    covariance falls with them: o ~ max(T^-1/2, sd(z) rank^-1/2) v, T^-1/2 on this ray (measured -0.37 +- 0.02), below
    the coherent read, which the derivation reports as an upper bound there; values of their own, the control, shrink
    as derived (measured -0.50 +- 0.04)."""
    (shared_d, shared), (own_d, own) = _normed_joint_read(False), _normed_joint_read(True)
    (issue,) = shared_d.issues
    assert issue.startswith("o: attend reads its operands coherent") and "logits scores (n^(-1/2))" in issue
    assert own_d.issues == [] and validate.off([own], NORMED_ATTENTION_SIZES) == []
    assert validate.fired([shared], NORMED_ATTENTION_SIZES)
    assert validate.off([replace(shared, engine=own.engine)], NORMED_ATTENTION_SIZES) == []


@pytest.mark.slow
@pytest.mark.usefixtures("one_thread")
def test_attention_over_maps_of_one_input_meeting_at_the_same_positions_reports_its_falling_read():
    """q, k and v maps of one dense input with no norm between meet at the same positions too: the across read's
    logits check still applies, the scores width^-1/2 where seq grows with width (measured -0.378 +- 0.029 against the
    derived 0; values of their own, the control, -0.481 +- 0.025 against -1/2)."""
    (shared_d, shared), (own_d, own) = _normed_joint_read(False, False), _normed_joint_read(True, False)
    (issue,) = shared_d.issues
    assert issue.startswith("o: attend reads its operands coherent") and "logits scores (n^(-1/2))" in issue
    assert own_d.issues == [] and validate.off([own], NORMED_ATTENTION_SIZES) == []
    assert validate.fired([shared], NORMED_ATTENTION_SIZES)


@pytest.mark.parametrize("beta", ["0", "1/2"])
def test_attention_whose_logits_shrink_falls_only_by_the_values_common_part(beta):
    """Where the scores shrink as seq grows, the read falls to max(seq^-beta/2, sd(scores) rank^-1/2) of the values':
    at beta 0 (repeated tokens: one value) the read holds, no issue; at beta 1/2 it falls to seq^-1/4 at most."""
    d = derive_for(_normed_attention(False, Mono.of(width=1)), ADAM, Assumptions(value_independence=beta))
    assert d.issues == ([] if beta == "0" else [
        "o: attend reads its operands coherent across its growing count, attained at Theta(1) logits; its weights' "
        "logits scores (n^(-1/2)) shrink on the ray width=1, where the read falls to max(count^-1/4 (the values' "
        "common part at value_independence 1/2), sd(logits) rank^-1/2) of the values': an upper bound there"])


def test_a_falling_read_leaves_the_eps_of_norms_downstream_uncertified():
    """Norm on the attention output over ids, seq ~ width: no eps crossover is derived at the coherent read, and the
    upper-bound issue says the norms downstream are not certified where it falls."""
    d = derive(attention_block("norm", True, seq=Mono.of(width=1)))
    (issue,) = d.issues
    assert d.eps_crossovers() == set() and issue.endswith(
        "; the eps dominance of attn_norm, ln_f downstream (`norm eps dominance`), its crossovers read at that bound, "
        "is not certified where the read falls below it")


# Tokens uniform over 4096 ids (independent positions, beta = 1): the ids' Gram decays like 1 / T, so past it the read
# keeps the maps' overlap across the width, var(scores) / d_model (the ids issue; P36 (#143))
TOKEN_ATTENTION = dict(base={"vocab": 4096, "d_model": 16, "heads": 1, "head_dim": 16}, batch=1, seeds=6)
# the derivation grid's three attention graphs (`tests/derivation_grid.py`): attn_plain, attn_scaled, attn_norm_unit
OUTPUTS = {"plain": ("plain", False), "scaled": ("scaled", False), "norm_unit": ("norm", True)}


@lru_cache(maxsize=None)
def _token_attention_read(output: str, own_values: bool, joint: bool):
    """The read attn / W_v of the ``output`` graph along seq at a fixed width (T = 256..4096) or along width with seq
    tied to it (T = 64..1024, d_model = 16..256)."""
    graph = attention_block(*OUTPUTS[output], seq=Mono.of(width=1) if joint else T(1), own_values=own_values)
    axis, seq, positions = ("width", 64, Mono.of(width=1)) if joint else ("seq", 256, T(1))
    return ratio_check(graph, derive_for(graph, ADAM), ADAM, axis, (1, 4, 16), quantity="forward", num="attn",
                       den="W_v", seq=seq, positions=positions, **TOKEN_ATTENTION)


@pytest.mark.slow
@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("output", OUTPUTS)
def test_attention_over_maps_of_one_token_input_keeps_its_values_scale_along_seq(output):
    """Along seq at a fixed width, past the crossover (1 / T below var(scores) / d_model), the read over values of the
    queries' tokens is flat as derived (plain: measured -0.08 +- 0.004), where values of tokens of their own shrink as
    the engine reads them (T^-1/2; plain: measured -0.38 +- 0.02, causal rows' log T); the measurement tells the two
    apart."""
    shared, own = _token_attention_read(output, False, False), _token_attention_read(output, True, False)
    assert validate.off([shared], NORMED_ATTENTION_SIZES) == [] and validate.off([own], NORMED_ATTENTION_SIZES) == []
    assert validate.fired([replace(shared, engine=own.engine)], NORMED_ATTENTION_SIZES)


@pytest.mark.slow
@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("output", OUTPUTS)
def test_attention_over_maps_of_one_token_input_shrinks_where_seq_grows_with_width(output):
    """The measured law on the joint ray (seq ~ d_model): the overlap var(scores) / d_model shrinks with the width, so
    the read over values of the queries' tokens shrinks like that of tokens of their own, (T^-1/2 up to causal rows'
    log T; plain: measured -0.39 +- 0.02 and -0.36 +- 0.01)."""
    shared, own = _token_attention_read(output, False, True), _token_attention_read(output, True, True)
    assert validate.off([replace(shared, engine=own.engine), own], NORMED_ATTENTION_SIZES) == []


@pytest.mark.slow
@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("output", OUTPUTS)
@pytest.mark.xfail(strict=True, reason=(
    "open (findings 2026-11-08 'Attention over one input's maps reads its values' scale'): on the joint ray seq ~ "
    "d_model the read over token ids shrinks like T^-1/2 (measured -0.39) where the engine reads the values' scale (an "
    "upper bound, reported as the ids issue): the rule needs the scores' scale and the Gram's width part; P36 (#143)"))
def test_attention_over_maps_of_one_token_input_follows_the_derived_read_where_seq_grows_with_width(output):
    assert validate.off([_token_attention_read(output, False, True)], NORMED_ATTENTION_SIZES) == []
