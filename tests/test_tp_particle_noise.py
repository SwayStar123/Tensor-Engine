"""The particle-noise test of the Tensor Programs limit (`tp.compare.particle_noise`, `tp.nulltest`): its power on a
known residue (the dropout logits' fresh-mask noise), its false alarms and the t test's level (its level on the shipped
path: `test_tp_particle_level`)."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import parameterize
from tensor_engine.tp.compare import below_domain, compare
from tensor_engine.tp.nulltest import SUPPORTED_PARTICLES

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


@pytest.mark.slow
def test_the_particle_noise_test_fires_on_the_dropout_residue():
    """`compare(robust=16)` (16 full-count and 32 quarter-count replica seeds) on the logits' known residue (above),
    the only row read larger than the engine's order, so its family is that row (threshold t_15 at ALPHA). Measured on
    held-out draws (inputs and seeds 200-259): called in 56 of 60 (mean t -3.94, sd 1.16). The bound is the count a
    detector of that power falls below with probability at most 0.01; one at the null's boundary reaches it with
    probability below 1e-4 at the 99.9% Clopper-Pearson upper limit of the level (14 of 120 on one draw; the level
    test's 10 of 60 is a separate draw), 64 per unit being outside the level's supported domain (`nulltest`).
    Below it a call is "unresolved", its detector firing still counted."""
    from scipy.stats import beta, binom
    draws, power, level = 16, 56 / 60, beta.ppf(0.999, 14 + 1, 120 - 14)
    bound = int(binom.ppf(0.01, draws, power))
    assert binom.sf(bound - 1, draws, level) < 1e-4, bound
    calls = 0
    for seed in range(draws):
        rows = _dropout_compare(16, seed)
        assert not [str(r) for r in rows if r.verdict.startswith(("noise", "unresolved")) and r.name != "W_out"], seed
        (summary,) = [r for r in rows if r.name == "particle noise"]
        assert summary.tested == summary.family == 1, (seed, summary.note)
        assert below_domain(64) in summary.note
        (logits,) = [r for r in rows if (r.quantity, r.name) == ("noise", "W_out")]
        assert logits.t is not None and logits.verdict.endswith("TP LARGER"), (seed, logits.verdict)
        calls += below_domain(64) in logits.verdict     # the detector's call, held back below the domain
    assert calls >= bound, (calls, bound)


def test_a_particle_count_below_the_supported_domain_is_stated_in_the_summary():
    """Below `SUPPORTED_PARTICLES` per unit the summary row says so; at it (and above), or with no row tested, not."""
    from tensor_engine.tp.compare import ParticleNoise
    below = SUPPORTED_PARTICLES // 2
    tested = {("delta", "x", 1): 0.0}
    assert below_domain(below) in ParticleNoise(seeds=16, family=1, virtual=below, t=tested).summary().note
    assert below_domain(below) not in ParticleNoise(seeds=16, family=1, virtual=below).summary().note
    assert "particles per unit is below" not in ParticleNoise(
        seeds=16, family=1, virtual=SUPPORTED_PARTICLES, t=tested).summary().note


@pytest.mark.parametrize("virtual", [SUPPORTED_PARTICLES // 2, SUPPORTED_PARTICLES])
def test_the_particle_noise_call_is_decided_only_from_the_supported_domain(monkeypatch, virtual):
    """A row the t test calls noise is "noise" at `SUPPORTED_PARTICLES` per unit and "unresolved" below it (the test's
    false calls, a real term read as noise, are too frequent there). The detector is forced to fire (`particle_dominated`
    patched, the narrowest seam: its calls are measured in `test_tp_particle_level`)."""
    from tensor_engine.tp import compare as C
    monkeypatch.setattr(C, "particle_dominated", lambda *a: True)
    (logits,) = [r for r in _dropout_compare(2, virtual=virtual) if (r.quantity, r.name) == ("noise", "W_out")]
    if virtual < SUPPORTED_PARTICLES:
        assert logits.kind == "unresolved" and logits.verdict.startswith(f"unresolved ({below_domain(virtual)}): TP LARGER")
    else:
        assert logits.kind == "noise" and logits.verdict.startswith(f"noise ({C.PARTICLE_DOMINATED}): TP LARGER")


@pytest.mark.slow
def test_the_particle_noise_test_raises_no_false_alarm_on_real_seed_random_terms():
    """A false-alarm smoke check, not a calibration: at the recorded operating point (`propagation_cases.tp_rows`: LoRA
    under SGD, `SUPPORTED_PARTICLES` per unit, a 512-coordinate sample, 16 full-count seeds as `tools/propagation_prereg.py`)
    the adapters' changes are real terms whose law is random over seeds (A x's kept CLT fluctuation, `tp.program`),
    which the old single-pair 1.4x cutoff called noise. They agree with the engine, so `compare` does not test them;
    here every row with an order is a family (`particle_noise`), each row at the one-row threshold, stricter than
    the family's. They lie far inside the null (theta >> w / N), so no run of disjoint seeds calls any row noise; the
    level at the null's boundary is measured on a dropout row (`test_tp_particle_level`)."""
    from tensor_engine import Assumptions
    from experiments.tp_engine_check import LR, data
    from tensor_engine.tp.compare import FEWER_SEEDS, limit_rows, particle_noise
    from tensor_engine.tp.nulltest import particle_threshold
    from tests import propagation_cases as P
    case = {c.name: c for c in P.CASES}["lora"]
    g, opt = case.build(), P.OPTIMIZERS["sgd"]
    d = P.derive_for(g, opt, Assumptions(**case.assumptions), init_independent_of=("depth",))
    tokens, targets = data(g, case.base)
    limit = (g, d, parameterize(d, opt), opt, case.base, case.base_depth, None)
    seeds = 16
    threshold = particle_threshold(seeds, FEWER_SEEDS * seeds, 1)

    def run(seed: int, fewer: int) -> list:
        return limit_rows(*limit, tokens=tokens, targets=targets, steps=3, inputs=None, noise=False, base_lr=LR["sgd"],
                          virtual=SUPPORTED_PARTICLES // fewer, sample=512 // fewer, seed=seed)[2]
    for seed in range(3):
        own = run(seed, 1)
        noise = particle_noise(own, run, seed, seeds, {row[:3] for row in own if row[3] is not None}, SUPPORTED_PARTICLES)
        assert len(noise.t) >= 50, len(noise.t)          # not vacuous: the family covers the run's rows
        assert not [(k, t) for k, t in noise.t.items() if t < -threshold], seed


def test_particle_noise_fixes_its_family_and_judges_a_full_count_replicas_larger_order(monkeypatch):
    """Constructed replicas: a real term (seed spread 1%), a residue (mean square ~ 1 / N), rows a full-count replica
    leads at a larger order (against an engine order below it: "TP LARGER" stays visible; above it: judged at it), a row
    only a fewer-particle replica leads higher (its verdict unchanged, untested), a row one replica lacks (untested),
    one both (unresolved and untested: the summary counts it once) and an exactly-zero row (outside the family). The
    family, the Bonferroni count, is the seven rows given, partitioned by the summary's counts; a row outside it is
    neither tested nor untested, but a full-count replica's larger order still leaves it unresolved."""
    from tensor_engine.tp import compare as C
    from tensor_engine.tp.compare import FEWER_SEEDS, PARTICLE_DOMINATED, particle_noise, replica_seed, verdicts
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
    noise = particle_noise(own, rows, 0, seeds, family, SUPPORTED_PARTICLES)
    assert seen[1:] == [(replica_seed(0, k), 1 if k <= seeds else C.FEWER)
                        for k in range(1, (1 + FEWER_SEEDS) * seeds + 1)]
    assert noise.family == 7 and families == [7, 7]        # the t test ran on the real term and the residue only
    assert noise.flagged == {("delta", "residue", 1)}
    assert noise.t.keys() == {("delta", "real", 1), ("delta", "residue", 1)}
    assert noise.larger == {("delta", name, 1): half for name in ("above", "below", "both", "outside")}
    assert noise.untested.keys() == {("delta", "fewer", 1), ("delta", "lacking", 1), ("delta", "both", 1)}
    summary = noise.summary()
    assert (summary.tested, summary.family) == (2, 7)
    assert summary.note.startswith("1 of 2 rows tested are noise (family: the 7 rows larger than the engine's order; "
                                   f"4 full-count and 8 1/4-count seeds, called at t < -"
                                   f"{particle_threshold(seeds, 8, 7):.3g}); 4 unresolved; 2 otherwise untested")
    engine = {("delta", name): Fraction(0)
              for name in ("real", "residue", "above", "fewer", "zero", "lacking", "both", "outside")}
    judged = {r.name: r for r in verdicts(own, {**engine, ("delta", "below"): Fraction(1)}, noise)}
    assert judged["real"].verdict == "agree" and not judged["real"].note and judged["real"].t > 0
    assert judged["residue"].verdict == f"noise ({PARTICLE_DOMINATED}): agree" and judged["residue"].t < 0
    assert judged["above"].verdict == "TP LARGER: seeds disagree on the order (r^0 here, r^1/2 at a full-count replica)"
    below = judged["below"]       # every seed below the engine's r^1: judged at the replica's r^1/2
    assert (below.verdict, below.tp, below.kind) == ("TP smaller", half, "real") and below.note.startswith("seeds disagree")
    assert judged["fewer"].verdict == "agree" and judged["fewer"].note == (
        "particle-noise test: untested, a fewer-particle replica leads at a larger order")
    assert judged["lacking"].verdict == "agree" and judged["lacking"].note.endswith("a replica lacks the row")
    assert judged["both"].verdict.startswith("TP LARGER") and judged["both"].note.endswith("a replica lacks the row")
    assert judged["outside"].verdict.startswith("TP LARGER: seeds disagree") and not judged["outside"].note
    with pytest.raises(ValueError, match="without an order"):
        particle_noise(own, rows, 0, seeds, {("delta", "zero", 1)}, SUPPORTED_PARTICLES)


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
