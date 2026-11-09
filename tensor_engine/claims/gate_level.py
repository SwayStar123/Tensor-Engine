"""The release gates' finite-sample levels: gate 1a.1's lack-of-fit test as `experiments/release/coord.py` computes it.

Lean: statements generated into `formal/TensorEngine/Generated/GateLevel.lean`; proofs in
`formal/TensorEngine/Proofs/GateLevel.lean`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY, claim_exports

AREA = "GateLevel"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Notation", "Mathlib.Data.Matrix.Mul")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "Matrix")

LACK_OF_FIT_LEVEL = Claim(
    name="lack_of_fit_level",
    used_by=("gate 1a.1's lack-of-fit test on the mixed rows normalised by a pilot (`tested_null`'s split of the "
             "level: the pilot's coverage gets coverage_share of it, Hotelling's T² the rest; `lack_of_fit` in "
             "experiments/release/coord.py); the exact-law branch (box {0}, no pilot) tests at the full level and "
             "is not this theorem"),
    statement=("Gate 1a.1's lack-of-fit test has level at most alpha. Per seed z_s = Q^T(y_s / m_p) (Q: W x p, from "
               "the law's columns relative to the pilot mean m_p), centre zbar, S^-1 any positive semidefinite "
               "matrix (the inverse sample covariance), n >= 0 seeds (n and the threshold may depend on the pilot, as the derived seed count does; the level alpha is fixed before the data). The true relative residual rho of the mean m > 0 "
               "off the law lies in the box [lo, hi] (the mix family's bound, `crossover.PATH_MIX`: a stated "
               "assumption), so E z = Q^T(rho m / m_p). The tested set is the box widened by the pilot's one-sided "
               "bound, rho' in [min(lo g, 0), max(hi g, 0)] with g = 1 + t sd / (sqrt(n_p) m_p), and the statistic is "
               "D^2 = n inf over it of (zbar - Q^T rho')^T S^-1 (zbar - Q^T rho'). Given the two laws the gate cites "
               "(each a hypothesis: exact only if RMS^power is i.i.d. Gaussian across the main and pilot seeds with "
               "an independent pilot, an approximation the theorem rests on, not establishes): Hotelling's T^2 at the true mean exceeds the threshold "
               "with probability at most (1 - coverage_share) alpha, and each width's one-sided Student-t bound "
               "m <= m_p + t sd / sqrt(n_p) fails with probability at most coverage_share alpha / W; then "
               "P(D^2 > threshold) <= alpha (on the bounds' joint coverage the widened box holds E z, so D^2 is at "
               "most the T^2 at the true mean; Bonferroni over the W widths). Pilot independence is used only "
               "through the T^2 hypothesis."),
    terms=(),
    constants=(("coverage_share", F(1, 2)),),
    lean_identity=PROBABILITY + """
  (W p : ℕ) (tq np α : ℝ) (n thr : Ω → ℝ) (lo hi ρ m : Fin W → ℝ) (Q : Ω → Fin W → Fin p → ℝ)
  (Sinv : Ω → Matrix (Fin p) (Fin p) ℝ) (c : Ω → Fin p → ℝ) (mp sd : Ω → Fin W → ℝ),
  0 < W → (∀ ω, 0 ≤ n ω) → 0 ≤ α →
  (∀ ω (v : Fin p → ℝ), 0 ≤ v ⬝ᵥ (Sinv ω *ᵥ v)) →
  (∀ w, lo w ≤ ρ w ∧ ρ w ≤ hi w) → (∀ w, 0 < m w) → (∀ ω w, 0 < mp ω w) →
  volume {ω | thr ω < n ω * ((c ω - fun j => ∑ w, Q ω w j * (ρ w * m w / mp ω w)) ⬝ᵥ
      (Sinv ω *ᵥ (c ω - fun j => ∑ w, Q ω w j * (ρ w * m w / mp ω w))))}
    ≤ ENNReal.ofReal ((1 - {k_coverage_share}) * α) →
  (∀ w, volume {ω | mp ω w + tq * sd ω w / Real.sqrt np < m w}
    ≤ ENNReal.ofReal ({k_coverage_share} * α / W)) →
  volume {ω | thr ω < n ω * ⨅ (r : {r : Fin W → ℝ //
        ∀ w, min (lo w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0 ≤ r w ∧
          r w ≤ max (hi w * (1 + tq * sd ω w / (Real.sqrt np * mp ω w))) 0}),
      (c ω - fun j => ∑ w, Q ω w j * r.1 w) ⬝ᵥ (Sinv ω *ᵥ (c ω - fun j => ∑ w, Q ω w j * r.1 w))}
    ≤ ENNReal.ofReal α
""",
)

LACK_OF_FIT_DISTANCE_SCALAR = Claim(
    name="lack_of_fit_distance_scalar",
    used_by=("`null_distance` at p = 1 in experiments/release/coord.py (every shipped mixed row: the closed form "
             "`lack_of_fit_level`'s infimum is)"),
    statement=("At p = 1 the gate's closed form is the infimum: with S > 0, n >= 0 and lo <= hi, "
               "n gap^2 / S, gap = max(e0 - c, 0) + max(c - e1, 0), e0 = sum_w min(q_w lo_w, q_w hi_w), "
               "e1 = sum_w max(q_w lo_w, q_w hi_w), equals n inf over lo <= r <= hi of (c - sum_w q_w r_w)^2 / S "
               "(`null_distance`'s interval branch; S the 1 x 1 covariance)."),
    terms=(),
    lean_identity="""
∀ (W : ℕ) (n S c : ℝ) (q lo hi : Fin W → ℝ), 0 < S → 0 ≤ n → (∀ w, lo w ≤ hi w) →
  n * (max ((∑ w, min (q w * lo w) (q w * hi w)) - c) 0 + max (c - ∑ w, max (q w * lo w) (q w * hi w)) 0) ^ 2 / S
    = n * ⨅ (r : {r : Fin W → ℝ // ∀ w, lo w ≤ r w ∧ r w ≤ hi w}), (c - ∑ w, q w * r.1 w) ^ 2 / S
""",
)

CLAIMS = (LACK_OF_FIT_LEVEL, LACK_OF_FIT_DISTANCE_SCALAR)

EXTRA_THEOREMS: tuple[str, ...] = ("lack_of_fit_level_scalar", "lack_of_fit_level_witness")

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
