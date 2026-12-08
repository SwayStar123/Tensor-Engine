"""The particle-noise test of the Tensor Programs limit (`tp.compare.particle_noise`, `tp.nulltest`): its power on a
known residue (the dropout logits' fresh-mask noise) and its false alarms. Its level at the null's boundary is
anti-conservative and not established (findings 2026-11-11, 2026-11-12), so no test asserts one."""

from fractions import Fraction
import pytest
import torch
from tensor_engine.tp.compare import compare
from tensor_engine.tp.nulltest import PARTICLE_UNCALIBRATED
from .tp_checks import dropout_case


def _dropout_compare(robust: int, seed: int = 0, virtual: int = 64):
    case, inputs = dropout_case(seed)
    return compare(*case, base_lr=0.02, virtual=virtual, sample=256, noise=True, robust=robust, inputs=inputs, seed=seed)


def test_dropout_noise_orders_agree_with_the_engine():
    """The fresh-mask noise of every tensor after training (two forward passes with independent masks,
    `compare(noise=True)`) has the engine's order (`Derivation.noise`): Theta(1) for the hidden tensors, n^-1/2 at the
    muP logits. The logits' limit moment is exactly zero (the new mask is independent of everything the readout has
    seen); the sample of particles gives it a residue that shrinks like N^-1/2 (the difference of two sampled sums with
    the same mean; its RMS over 12 seeds is 0.076, 0.041, 0.022 at 16, 64, 256 particles per unit), read here as an
    order-0 term."""
    rows = _dropout_compare(0)
    noise = {r.name: r for r in rows if r.quantity == "noise"}
    assert {n for n, r in noise.items() if r.verdict == "agree"} == {"drop0", "W_h1", "h1", "drop1"}
    assert noise["W_out"].engine == Fraction(-1, 2) and noise["W_out"].tp == 0 and noise["W_out"].coef < 0.1
    differing = [r for r in rows if r.quantity != "noise" and r.verdict != "agree" and r.kind != "convention"]
    assert differing == []     # mean field: no change differs


def test_particle_noise_summary_states_unestablished_calibration():
    from tensor_engine.tp.compare import ParticleNoise
    tested = {("delta", "x", 1): 0.0}
    summary = ParticleNoise(seeds=16, family=1, t=tested).summary()
    assert PARTICLE_UNCALIBRATED in summary.note
    assert PARTICLE_UNCALIBRATED not in ParticleNoise(seeds=16, family=1).summary().note


def test_particle_noise_calls_remain_unresolved_without_a_remainder_bound():
    """The two-count diagnostic cannot bound the bias or establish the seed law."""
    from tensor_engine.tp.compare import ParticleNoise, verdicts
    key = ("delta", "x", 1)
    diagnostic = ParticleNoise(seeds=16, family=1, flagged={key}, t={key: -10.0})
    (row,) = verdicts([(*key, Fraction(0), 1.0)], {key[:2]: Fraction(-1, 2)}, diagnostic)
    assert row.kind == "unresolved"
    assert row.verdict == f"unresolved ({PARTICLE_UNCALIBRATED}): TP LARGER"
    assert row.t == -10.0


def test_a_positive_limit_term_with_two_count_bias_is_not_certified_as_noise():
    """theta=w/N=1, u/N^2=0.1: q(N)=2.1, q(N/4)=6.6 gives D=-2.7 despite theta>0."""
    from tensor_engine.tp.compare import ParticleNoise, verdicts
    from tensor_engine.tp.nulltest import particle_dominated, particle_t
    full, fewer = [2.1 ** 0.5] * 16, [6.6 ** 0.5] * 32
    assert particle_dominated(full, fewer, 4, 1)
    key = ("delta", "x", 1)
    diagnostic = ParticleNoise(seeds=16, family=1, flagged={key},
                               t={key: particle_t(full, fewer, 4)})
    (row,) = verdicts([(*key, Fraction(0), 1.0)], {key[:2]: Fraction(-1, 2)}, diagnostic)
    assert row.kind == "unresolved" and PARTICLE_UNCALIBRATED in row.verdict


def test_compare_keeps_uncalibrated_detector_calls_unresolved(monkeypatch):
    from tensor_engine.tp import compare as C
    monkeypatch.setattr(C, "particle_dominated", lambda *args: True)
    (logits,) = [r for r in _dropout_compare(2, virtual=128) if (r.quantity, r.name) == ("noise", "W_out")]
    assert logits.kind == "unresolved"
    assert logits.verdict == f"unresolved ({PARTICLE_UNCALIBRATED}): TP LARGER"


def test_particle_noise_fixes_its_family_and_judges_a_full_count_replicas_larger_order(monkeypatch):
    """Constructed replicas: a real term (seed spread 1%), a residue (mean square ~ 1 / N), rows a full-count replica
    leads at a larger order (against an engine order below it: "TP LARGER" stays visible; above it: judged at it), a row
    only a fewer-particle replica leads higher (its verdict unchanged, untested), a row one replica lacks (untested),
    one both (unresolved and untested: the summary counts it once) and an exactly-zero row (outside the family). The
    family, the Bonferroni count, is the seven rows given, partitioned by the summary's counts; a row outside it is
    neither tested nor untested, but a full-count replica's larger order still leaves it unresolved."""
    from tensor_engine.tp import compare as C
    from tensor_engine.tp.compare import FEWER_SEEDS, particle_noise, replica_seed, verdicts
    from tensor_engine.tp.nulltest import particle_dominated, particle_threshold
    families = []
    monkeypatch.setattr(C, "particle_dominated", lambda *a: families.append(a[3]) or particle_dominated(*a))
    seeds, half = 4, Fraction(1, 2)
    full_seed, fewer_seed = replica_seed(0, 2), replica_seed(0, seeds + 1)
    seen = []

    def rows(seed: int, fewer: int) -> list:
        seen.append((seed, fewer))
        jitter = torch.Generator().manual_seed(seed % 2 ** 62)
        spread = (1 + 0.01 * torch.randn(2, generator=jitter, dtype=torch.float64)).tolist()
        return [("delta", "real", 1, Fraction(0), spread[0]),
                ("delta", "residue", 1, Fraction(0), spread[1] * fewer ** 0.5),
                ("delta", "above", 1, half if seed == full_seed else Fraction(0), 1.0),
                ("delta", "below", 1, half if seed == full_seed else Fraction(0), 1.0),
                ("delta", "fewer", 1, half if seed == fewer_seed else Fraction(0), 1.0),
                ("delta", "zero", 1, None, 0.0),
                ("delta", "outside", 1, half if seed == full_seed else Fraction(0), 1.0),
                *([] if seed == fewer_seed else [
                    ("delta", "lacking", 1, Fraction(0), 1.0),
                    ("delta", "both", 1, half if seed == full_seed else Fraction(0), 1.0)])]
    own = rows(0, 1)
    family = {("delta", name, 1) for name in ("real", "residue", "above", "below", "fewer", "lacking", "both")}
    noise = particle_noise(own, rows, 0, seeds, family)
    assert seen[1:] == [(replica_seed(0, k), 1 if k <= seeds else C.FEWER)
                        for k in range(1, (1 + FEWER_SEEDS) * seeds + 1)]
    assert noise.family == 7 and families == [7, 7]        # the t test ran on the real term and the residue only
    assert noise.flagged == {("delta", "residue", 1)}
    assert noise.t.keys() == {("delta", "real", 1), ("delta", "residue", 1)}
    assert noise.larger == {("delta", name, 1): half for name in ("above", "below", "both", "outside")}
    assert noise.untested.keys() == {("delta", "fewer", 1), ("delta", "lacking", 1), ("delta", "both", 1)}
    summary = noise.summary()
    assert (summary.tested, summary.family) == (2, 7)
    assert summary.note.startswith("1 of 2 rows flagged as possible noise (family: the 7 rows larger than the engine's order; "
                                   f"4 full-count and 8 1/4-count seeds, called at t < -"
                                   f"{particle_threshold(seeds, 8, 7):.3g}); 4 unresolved; 2 otherwise untested")
    engine = {("delta", name): Fraction(0)
              for name in ("real", "residue", "above", "fewer", "zero", "lacking", "both", "outside")}
    judged = {r.name: r for r in verdicts(own, {**engine, ("delta", "below"): Fraction(1)}, noise)}
    assert judged["real"].verdict == "agree" and not judged["real"].note and judged["real"].t > 0
    assert judged["residue"].verdict == f"unresolved ({PARTICLE_UNCALIBRATED}): agree" and judged["residue"].t < 0
    assert judged["above"].verdict == "TP LARGER: seeds disagree on the order (r^0 here, r^1/2 at a full-count replica)"
    below = judged["below"]       # every seed below the engine's r^1: judged at the replica's r^1/2
    assert (below.verdict, below.tp, below.kind) == ("TP smaller", half, "real") and below.note.startswith("seeds disagree")
    assert judged["fewer"].verdict == "agree" and judged["fewer"].note == (
        "particle-noise test: untested, a fewer-particle replica leads at a larger order")
    lacking = "a replica lacks the row or refuses it"
    assert judged["lacking"].verdict == "agree" and judged["lacking"].note.endswith(lacking)
    assert judged["both"].verdict.startswith("TP LARGER") and judged["both"].note.endswith(lacking)
    assert judged["outside"].verdict.startswith("TP LARGER: seeds disagree") and not judged["outside"].note
    with pytest.raises(ValueError, match="without an order"):
        particle_noise(own, rows, 0, seeds, {("delta", "zero", 1)})


def test_compare_refuses_a_replica_seed_count_that_is_not_one(monkeypatch):
    """``robust`` counts replica seeds: True, 1 or a negative count is refused before any run."""
    monkeypatch.setattr("tensor_engine.tp.compare.limit_rows", lambda *a, **k: pytest.fail("ran"))
    for robust in (True, False, 1, -2, 2.0):
        with pytest.raises(ValueError, match="replica seeds"):
            compare(None, None, None, None, {}, None, None, robust=robust)


def test_particle_dominated_has_its_level_at_the_null_boundary():
    """The t test itself (not the operating point): at the boundary of the null (theta = w / N: mean squares
    theta + w / N and theta + 4 w / N at N and N / 4) with Gaussian seed spread, 4 full-count and 8 quarter-count
    seeds, it calls the term particle error at its nominal rate where the full-count side's spread dominates (Welch's
    degrees of freedom are then its 3, the conservative count), at most at it where the other side adds its spread, and
    it calls a residue (theta = 0) so."""
    from tensor_engine.tp.nulltest import particle_dominated
    gen = torch.Generator().manual_seed(0)
    trials, level = 4000, 0.2
    se = 4 * (level * (1 - level) / trials) ** 0.5
    for full_sd, fewer_sd, exact in ((0.1, 0.02, True), (0.1, 0.25 / 2 ** 0.5, False)):
        q = (2.0 + full_sd * torch.randn(trials, 4, generator=gen)).sqrt()
        p = (5.0 + fewer_sd * torch.randn(trials, 8, generator=gen)).sqrt()
        rate = sum(particle_dominated(a.tolist(), b.tolist(), 4, 1, level) for a, b in zip(q, p)) / trials
        assert rate < level + se and (not exact or rate > level - se), (full_sd, fewer_sd, rate)
    residue = (1.0 + 0.02 * torch.randn(4, generator=gen)).sqrt(), (4.0 + 0.08 * torch.randn(8, generator=gen)).sqrt()
    assert particle_dominated(residue[0].tolist(), residue[1].tolist(), 4, 50)
