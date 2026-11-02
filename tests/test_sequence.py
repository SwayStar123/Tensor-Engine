"""Sequence-length axis: attention averaging over T key positions (the muS observation)."""
import pytest
import torch

from tensor_engine import ADAM, Assumptions, Mono, derive, derive_for, parameterize

from tensor_engine.model_zoo.models import attention_block

T = lambda p: Mono.of(seq=p)  # noqa: E731


@pytest.mark.parametrize("beta,shrink", [("1", "-1/2"), ("13/20", "-13/40"), ("0", "0")])
def test_attention_output_at_init_shrinks_with_independent_values(beta, shrink):
    """Uniform attention at init averages T values; T^beta independent ones shrink it by T^-beta/2."""
    d = derive(attention_block(), Assumptions(value_independence=beta))
    assert d.forward["attn"] == T(shrink)
    assert d.issues == [] and d.lazy() == {}


def test_width_rules_do_not_depend_on_sequence_length():
    rules = parameterize(derive(attention_block()), ADAM)
    for r in rules.values():
        assert r.lr.get("seq") == 0 and r.init_std.get("seq") == 0


def test_static_unit_scaling_of_attention_costs_learning():
    """Forcing unit-scale attention output with a static factor needs T^(beta/2), which makes the
    attention pattern, the values and everything feeding them lazy by T^(-beta/2); the scores stay in the softmax's
    linear regime along seq (reported)."""
    d = derive(attention_block("scaled", unit=True))
    assert d.issues == ["degenerate: softmax probs reads its input scores below its own O(1) scale on the ray seq=1: the "
                        "read (trained: init scale or change) seq^(-1/2) vanishes there"]
    assert d.factors["attn_scale"] == T("1/2")
    lazy = d.lazy()
    assert {"probs", "W_v", "embed"} <= set(lazy)
    assert lazy["W_v"] == T("-1/2")


def test_norm_on_attention_output_gives_unit_scale_without_laziness():
    for beta in ("1", "13/20"):
        d = derive(attention_block("norm", unit=True), Assumptions(value_independence=beta))
        (note,) = d.assumed         # the attention output starts at seq^-1/2: unit scale below an eps crossover
        assert d.issues == [] and note.startswith("attn_norm adds a fixed eps") and "along seq" in note
        assert d.lazy() == {}
        assert d.forward["attn_norm"] == Mono()


def test_fully_correlated_values_need_no_correction():
    d = derive(attention_block("scaled", unit=True), Assumptions(value_independence="0"))
    assert d.factors["attn_scale"] == Mono() and d.lazy() == {}


def test_averaged_value_change_keeps_the_values_common_part():
    """One position-shared W_v change acts on every key's input, so the attention average of the values' change keeps
    their common part (seq^-beta/2), not a CLT sum over the keys (seq^-1/2): the change matches the output's scale."""
    d = derive_for(attention_block(), ADAM, Assumptions(activation_alignment="independent", value_independence="1/2"))
    assert d.delta["attn"] == d.forward["attn"] == T("-1/4")
    assert d.lazy() == {}


def test_attention_sequence_exponents_exclude_the_clt_reading_on_the_shipped_path():
    """GraphModel + EngineOptimizer under the beta = 1/2 coefficients: W_v / W_o init, the attention output and the
    tested-use ratio of W_v's and W_o's own sign updates (at the data's measured P_eff) follow the derived seq powers
    (finite-size slack 0.1 / 0.05). The attention average of W_v's own change, relative to the change, keeps more than
    the CLT reading allows: its slope exceeds the keys-sign-shuffled null's (the finite-size CLT value, about -0.3) by
    0.1 and lies in (-0.375, -0.05) (-0.375 is the midpoint of the CLT -1/2 and the derived -1/4), so seq^-1/2 and the
    flat aligned reading both fail it even when the null measures low. It does not confirm the derived
    seq^-1/4 (measured -0.13 +- 0.01, findings 2026-10-30; open, todo item 1: the data's P_eff grows with seq).
    Delta attn / attn has only the weak bound > -0.3 (excludes seq^-1/2); the derivation keeps it flat and the
    measurement is -0.15 +- 0.01, the same open gap, so neither value is asserted."""
    from experiments.attn_seq_nonlazy import slope, stats
    seqs = [16, 256]
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        runs = [[stats(s, seed, 1, 1e-3, 0.5) for seed in range(2)] for s in seqs]
    finally:
        torch.set_default_dtype(previous)

    def fit(key):
        return slope(seqs, [[r[key] for r in rs] for rs in runs])[0]

    want = {"W_v init std": (0, 0.1), "W_o init std": (1 / 4, 0.1), "rms attn": (-1 / 4, 0.1),
            "tested W_v": (0, 0.05), "tested W_o": (0, 0.05)}
    for key, (exponent, slack) in want.items():
        assert fit(key) == pytest.approx(exponent, abs=slack), key
    kept, null = fit("P own W_v / own"), fit("P own W_v null / own")
    assert -0.375 < kept < -0.05 and kept - null > 0.1, (kept, null)
    assert fit("d attn / attn") > -0.3
