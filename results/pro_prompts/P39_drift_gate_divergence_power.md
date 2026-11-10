# An exact equivalence test for a slope of interpolant argmins when some Gaussian losses are missing not at random

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Every level claim must be exact in finite
samples (every n ≥ 2, every covariance), not asymptotic. Keep statements finite-dimensional and explicit so they can be
checked in exact arithmetic or formalised in Lean 4 / Mathlib.

## Why it is needed

A hyperparameter-transfer release gate must show that the optimal log learning rate does not drift with width:
|θ| < τ, θ the OLS slope over log₂ width of the per-width argmins. Each compared seed costs a full training sweep at
every width and learning rate, so the number of seeds the gate needs for power 0.95 at θ = 0 is the release's cost
driver. Two defects remain. (A) A run that diverges leaves its loss missing, and divergence happens at the high-lr end
and may depend on the loss itself. With a local interpolant (shipped, below) a missing loss now costs only the tests
that read it, but the pieces next to the diverged end can only be cut by certified signs, and the local interpolant's
kinks bias its argmin. (B) Without divergence the gate's size is ≈ 0.004 against its level 0.05: the union bound over
the per-width tests and the joint t is conservative. The end goal is the test below, or a proof that it cannot exist with the
weakest condition under which it does.

## Setting

- Widths k = 1..W (W = 4 in the release: log₂ widths 8, 9, 10, 11), weights a_k = z_k / Σ_j z_j², z_k the centred log₂
  widths, so Σ_k a_k = 0 and a = (−0.3, −0.1, 0.1, 0.3).
- Per width k a grid x_{k,1} < … < x_{k,G_k} of log₂ learning rates, consecutive points 1/2 apart, G_k ≥ 3 (7 in the
  release, up to 11). The grid is chosen by an independent pilot seed (seed 1) and is fixed (conditioned on) below.
- Seeds s = 1..n are iid. Seed s has a latent loss vector Y_s = (Y_{s,k,g}) ∈ ℝ^{Σ_k G_k}, Y_s ~ N(μ, Σ) with μ and
  Σ ⪰ 0 arbitrary (any correlation across widths and learning rates, singular allowed).
- Divergence: an observed mask M ∈ {0,1}^{n × Σ G_k}; the data are O = (M, Y on M = 1). M may be any measurable
  function of all latent Y and independent extra randomness (missing not at random, across seeds too). A diverged
  run reports only the step at which its training loss became non-finite; nothing bounds its latent final loss (the
  latent value is a modelling counterfactual; see question A2). In the calibration laws divergence hits only the top
  grid point(s) of a width: each run at the top point independently with probability 0.15 ("diverge"), or exactly
  when its latent loss exceeds its mean by 1.645 sd ("mnar").
- Estimand (shipped): per width, S_k(x; μ) the local C⁰ piecewise cubic through (x_{k,g}, μ_{k,g}): on
  [x_{k,j}, x_{k,j+1}] the cubic through the four points j−1..j+2 (shifted inside the grid); m*_k a global argmin of
  S_k over [x_{k,1}, x_{k,G_k}] (any tie rule); θ = Σ_k a_k m*_k. It reproduces cubics; it is kinked at the knots.
  (Before: the not-a-knot spline, global, so one missing loss touched every test of its seed.) The gate declares "fixed" (θ ∈ (−τ, τ), TOST, τ = 0.125)
  and, for the other arm, "falls" (θ < 0), each one-sided at α = 0.05.
- Seed s's interpolant through its own losses at width k is S_{s,k}; S'_{s,k}(m) (on a piece; at a knot one-sided)
  and S_{s,k}(m) − Y_{s,k,g} are linear in Y_s and read at most five grid points (the test's support), so Gaussian
  with means S'_k(m; μ) and S_k(m; μ) − μ_{k,g}.

## Given (you may use)

From an earlier answer (P38), proved:
- Theorem 3 (completion lifting): with a completion set K(O) ∋ Y a.s., the gate "pass iff the full-data gate passes
  for every completion in K(O)" has the full-data gate's level, for every n and every mask mechanism.
- Lemma 4 (certified signs): for a Gaussian contrast H_s with mean θ_H, rejecting θ_H ≤ c when
  b_n(#{s: H_s certified > c}) ≤ η, b_n(k) = 2^{−n} Σ_{r≥k} C(n, r), has level η under any mask; the denominator is n,
  not the number of complete seeds.
- Lemma 3.1: a t test cannot be completion-robust to one unbounded missing value (the t statistic tends to 1).
- Counterexample 1: on seven half-octave points, curves t³ and t³ + (9072/11)·B(t) (B the last knot's cardinal
  spline) agree except at the top point, both hidden values above every observed one, yet their argmins are 0 and
  3/16 octave: at V = 4 widths a drift of 3/40 is unidentified, so no uniformly valid gate has power above α there.
- Corollary 2.1: with the top point hidden exactly when it exceeds the seed's other losses, any level-α gate has power
  ≤ α + 12 n V exp(−8281/(4ε²)) on a pair of laws with noise ε: no uniform efficiency factor under informative
  missingness of the spline's support.
- Theorem 8: if at most m_j seed values of contrast j are missing, the sign test's critical count k becomes k + m_j.
- Theorems 12–13: the whole-seed sign-flip joint test over contrasts is exact under any covariance and weakly dominates
  Bonferroni sign tests.
- Theorem 15: even without divergence, power 1 − β at distance δ from the null edge needs
  n ≥ (σ/δ)² (z_{1−α} + z_{1−β})², σ the per-seed sd of the scalar sufficient direction.
From P37, proved: Theorem 9: for centred Gaussian vectors Z_s ∈ ℝ^p with positive definite covariance and n > p + 1,
n Z̄ᵀ Ŝ⁻¹ Z̄ is Hotelling, ≤ q = p(n−1)/(n−p) F⁻¹_{p,n−p}(1 − η) with probability ≥ 1 − η.

## The current gate and what it measures

Shipped (`experiments/verdicts.py`, `optimum_drift`): per width and side, the reach r_k is the farthest m from the
opposite grid end surviving the per-m tests slope ±S'(m) > 0 and gap S(m) − S(x_g) > 0. Each test is a one-sided t on
all n seeds (slope 0.006/W, gaps 0.024/(WG)) where every seed has every loss of its support, and in any case a certified
sign test (P38 Lemma 4, 0.005/W split as before; a seed counts only if its support is observed; denominator n). A knot
is kept if either adjacent piece keeps it (the piece before it, toward the reach's direction, has mean slope ≤ 0 at a
kinked minimum). Then one joint t at 0.015: at a candidate m = (m_k), T_s(m) = Σ_k σ a_k S'_{s,k}(m_k) (σ = ±1 the
side, a width's term dropped at its grid end opposite sign(σ a_k)), run only on boxes whose pieces' slope supports are
observed in every seed; the bound is the sup of σ Σ a_k m_k over the box from each width's opposite end to its reach
minus the m the joint t certifiably rejects (branch and bound). Level ≤ 0.05 per side by a union bound under any mask.

Measured (1000 draws per cell, Monte Carlo se 0.0069 at 0.05; size: pass rate at θ = ±τ, and of "falls" at θ = 0;
power: pass at θ = 0; 2 / 3 / 4 / 8 / 16 / 32 / 64 compared seeds; the seed count for 0.95). "box": the not-a-knot
Bonferroni gate before the joint t; "joint": not-a-knot with the joint t; "local": shipped.

| law | box: drift-0 pass / 0.95 at | joint: drift-0 pass / 0.95 at | local (shipped): size max (+τ / −τ / falls) | local: drift-0 pass | local: 0.95 at |
|---|---|---|---|---|---|
| toy (CPU Llama, 3 widths, measured covariance) | 0.00 / 0.00 / 0.02 / 0.79 / 1.00 / 1.00 / 1.00; 11 | 0.00 / 0.00 / 0.01 / 0.80 / 1.00 / 1.00 / 1.00; 11 | 0.001 / 0.000 / 0.002 | 0.00 / 0.00 / 0.02 / 0.80 / 1.00 / 1.00 / 1.00 | 11 |
| cubic | 0.00 / 0.00 / 0.00 / 0.00 / 0.12 / 0.84 / 1.00; 39 | 0.00 / 0.00 / 0.00 / 0.03 / 0.60 / 0.99 / 1.00; 26 | 0.004 / 0.002 / 0.000 | 0.00 / 0.00 / 0.00 / 0.04 / 0.79 / 1.00 / 1.00 | 21 |
| quartic (double well; local: wells placed by their own argmins, estimand θ ±0.150 at the ±τ laws) | 0.00 / 0.00 / 0.00 / 0.00 / 0.36 / 0.98 / 1.00; 28 | 0.00 / 0.00 / 0.00 / 0.01 / 0.42 / 0.98 / 1.00; 30 | 0.000 / 0.000 / 0.000 | 0.00 / 0.00 / 0.00 / 0.00 / 0.03 / 0.74 / 1.00 | 42 |
| edge (seed 1's best on the grid edge) | 0.00 / 0.00 / 0.00 / 0.00 / 0.12 / 0.94 / 1.00; 34 | 0.00 / 0.00 / 0.00 / 0.01 / 0.57 / 0.99 / 1.00; 24 | 0.003 / 0.007 / 0.003 | 0.00 / 0.00 / 0.00 / 0.02 / 0.68 / 1.00 / 1.00 | 23 |
| diverge | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 / 0.01 / 0.06; > 256 | 0.00 / 0.00 / 0.00 / 0.00 / 0.01 / 0.01 / 0.05; > 256 | 0.004 / 0.002 / 0.000 | 0.00 / 0.00 / 0.00 / 0.00 / 0.01 / 0.36 / 0.98 | between 33 and 64 |
| mnar | 0.00 / 0.00 / 0.00 / 0.00 / 0.01 / 0.04 / 0.22; 123 | 0.00 / 0.00 / 0.00 / 0.01 / 0.05 / 0.02 / 0.21; 128 | 0.004 / 0.002 / 0.000 | 0.00 / 0.00 / 0.00 / 0.01 / 0.19 / 0.97 / 1.00 | 31 |

Interpolation error of the argmin against a smooth curve (max over 41 sub-grid shifts |d| ≤ h/2 of the curve read at
the grid; octaves): not-a-knot / C⁰ local: CPU toy widths 32, 64, 128 0.074 / 0.075, 0.040 / 0.059, 0.015 / 0.028 (natural-spline curves through its seed means); double well 0.029 / 0.097; 1 + 2u² + cu³ + 0.3u⁴ 0.001 / 0.018. The C⁰ interpolant's argmin jumps across a knot where the two adjacent cubics' slopes
there have opposite signs the wrong way round (on the double well at a knot: from 0.40 to 0.61 as the curve shifts
by 0.05), so it cannot express a smooth drift there; a C¹ Hermite interpolant with 5-point slopes has the not-a-knot
spline's accuracy (0.010 on the double well) but reads the top point from the middle piece on, and its divergence
power is lost (box prototype at 64 seeds on "diverge": 0.17, C⁰ 0.98, not-a-knot 0.07).

## The end goal

THEOREM (to prove, or to refute with the weakest condition that restores it). There is a test φ of H₀: |θ| ≥ τ such
that (i) P(φ passes) ≤ α for every μ, Σ ⪰ 0, every n ≥ 2 and every mask mechanism; (ii) at every law with θ = 0 whose
masks touch only the top grid point of each width and each run is masked with probability ≤ q, its power at n seeds
is at least that of the best exact no-divergence test (question B) at ⌈n(1 − c q)⌉ seeds, c an explicit constant.

## Questions

A1. (Estimand, top end.) Shipped and proved (report of P39's implementation): tests whose support is observed in
    every seed are exact t's on all n seeds (completion lifting, the observed contrast equals the latent one); at a
    knot the reach keeps m* through the piece before it, whose one-sided slope at a minimum has mean ≤ 0; the joint t
    restricted to boxes with observed supports stays exact. Open: (i) under a mask confined to the top point the top
    two pieces can be cut only by tests that read it; prove the best exact cut there is the sign count k + m
    (Theorem 8), or give a better exact test (e.g. a trimmed or rank statistic calibrated by its pivotal Gaussian law)
    with its power against the t. (ii) Give a local interpolant with the C⁰ one's locality (a value and slope at m
    reading at most four points, cubics reproduced) whose argmin is continuous under shifts and whose argmin error on
    smooth curves is within a constant of the not-a-knot spline's, or prove none exists (the C⁰ one's error on the
    double well is 0.097 octave against 0.029).
A2. (Completions.) Which observable, registered per-run outcome would bound a diverged run's latent final loss by
    construction (for example: the loss is defined as the final loss of a run restarted from its last finite checkpoint
    at a registered lower lr; or the latent loss is declared ≥ the run's last logged finite training loss), and for
    which of these does an exact test keep the t's power? Give the weakest condition on K(O) under which the reach
    toward a diverged end is cut with t-like power, and show that weaker conditions cannot (as Corollary 2.1 does).
B1. (No divergence.) The joint t uses fixed weights a_k, so where the curvatures κ_k = S''_k(m*_k) differ an
    adversarial m can keep T's mean ≈ 0 while σ Σ a_k m_k ≥ τ; the per-width reaches (α 0.03 of 0.05) only bound that
    escape. Give an exact test whose power at θ = 0 is within a factor (1 + o(1)) in n of the delta-method oracle
    n ≥ (z_{1−α} + z_{1−β})² Var(Σ_k a_k S'_{s,k}(m*_k)/κ_k)/τ², under any covariance: e.g. test inversion over
    (m, κ) with κ_k estimated from seed 1 (independent), or a pivotal statistic at each candidate m whose null law does
    not depend on Σ. Is there an exact test with no per-width budget at all (gap tests included) that still excludes
    other wells (a double well whose wells are an octave apart, depth gap 0.017, noise 0.01)?
B2. (Joint vs Bonferroni.) Quantify, for W = 4 and n = 16, how much of the level 0.05 the best exact construction can
    spend on the single direction a: prove an upper bound on its power at θ = 0 for the "cubic" law
    (1 + 2u² + c_k u³, c = (0.8, 0, −0.8, 0.4), iid noise sd 0.3 per run plus a per-seed tilt sd 0.1 per octave common to
    all widths), so we know how far the shipped gate (power 0.79 at 16 seeds) is from optimal.
