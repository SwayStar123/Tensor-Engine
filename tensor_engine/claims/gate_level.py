"""The release gates' finite-sample levels, as the gates compute them: gate 1a.1's two-cone lack-of-fit test
(`experiments/release/coord.lack_of_fit`, p37 Theorem 9) and gate 2.1's drift bounds (`experiments/verdicts.
optimum_drift`, p38). Each level rests on a distributional law taken as a hypothesis (`assumptions.GAUSSIAN_GATE_SEEDS`,
`assumptions.GAUSSIAN_DRIFT_SEEDS`); what is proved is everything between that law and the rejection the code makes.

Lean: statements generated into `formal/TensorEngine/Generated/GateLevel.lean`; proofs in
`formal/TensorEngine/Proofs/GateLevel.lean`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY, claim_exports

AREA = "GateLevel"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Notation", "Mathlib.Probability.Independence.Basic",
                                 "Mathlib.Geometry.Convex.Cone.Pointed")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "Matrix")

TWO_CONE_LEVEL = Claim(
    name="two_cone_level",
    used_by=("gate 1a.1's mixed-row rejection, `lack_of_fit` in experiments/release/coord.py (both signs certified by "
             "`certified_distance` above `certified_threshold`)"),
    statement=("A certified two-cone rejection has level at most eta. z: the seeds' mean coordinates, S their sample "
               "covariance (symmetric) with inverse Sinv (symmetric, positive semidefinite), K a cone holding the "
               "true mean mu (the PATH_MIX family). The gate rejects only when, for each sign sigma, some w polar to K "
               "(w.k <= 0 on K) has w.(sigma z) > 0 and n (w.(sigma z))^2 / (w' S w) > thr (Mahalanobis "
               "Cauchy-Schwarz: then n d^2(sigma z, K) > thr), with thr at least the Hotelling quantile q. As K and -K "
               "hold the line through mu, the rejection forces n inf_t (z - t mu)' Sinv (z - t mu) > q (p37 (27)-(28)); "
               "given that statistic's law (its tail above q at most eta: the central T^2(p, n-1) law for Gaussian "
               "seeds, `assumptions.GAUSSIAN_GATE_SEEDS`), the rejection's probability is at most eta."),
    terms=(),
    lean_identity=PROBABILITY + """
  (d : ℕ) (n thr q η : ℝ) (K : Set (Fin d → ℝ)) (μ : Fin d → ℝ) (z : Ω → Fin d → ℝ)
  (S Sinv : Ω → Matrix (Fin d) (Fin d) ℝ),
  0 ≤ n → q ≤ thr → μ ∈ K → (∀ k ∈ K, ∀ t : ℝ, 0 ≤ t → t • k ∈ K) →
  (∀ ω, (S ω).IsSymm) → (∀ ω, (Sinv ω).IsSymm) → (∀ ω (v : Fin d → ℝ), 0 ≤ v ⬝ᵥ (Sinv ω *ᵥ v)) →
  (∀ ω, S ω * Sinv ω = 1) →
  volume {ω | q < n * ⨅ t : ℝ, (z ω - t • μ) ⬝ᵥ (Sinv ω *ᵥ (z ω - t • μ))} ≤ ENNReal.ofReal η →
  volume {ω | ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → ∃ w : Fin d → ℝ, (∀ k ∈ K, w ⬝ᵥ k ≤ 0) ∧ 0 < w ⬝ᵥ (σ • z ω) ∧
      thr < n * (w ⬝ᵥ (σ • z ω)) ^ 2 / (w ⬝ᵥ (S ω *ᵥ w))} ≤ ENNReal.ofReal η
""",
)

POLAR_SHIFT = Claim(
    name="polar_shift",
    used_by="`polar` and `polar_support` in experiments/release/coord.py (the certificate's polar direction)",
    statement=("Lowering the last coordinate makes a direction polar to the cone of the law's atoms: if every "
               "generator g has c.g <= s g_last (s: `polar_support`'s bound on c.f / f_W over the atoms), "
               "then (c - s e_last).k <= 0 for every k in the cone they span."),
    terms=(),
    lean_identity="""
∀ (W : ℕ) (c : Fin W → ℝ) (s : ℝ) (G : Set (Fin W → ℝ)) (last : Fin W),
  (∀ g ∈ G, c ⬝ᵥ g ≤ s * g last) →
  ∀ k ∈ PointedCone.hull ℝ G, (c - s • Pi.single last 1) ⬝ᵥ k ≤ 0
""",
)

CERTIFIED_DISTANCE = Claim(
    name="certified_distance_formula",
    used_by="`certified_distance` in experiments/release/coord.py (its per-seed formula)",
    statement=("`certified_distance`'s per-seed formula is the Cauchy-Schwarz bound of `two_cone_level`: for seeds Z_s "
               "(m >= 2) and x_s = w.Z_s, total = sum x_s, spread = sum x_s^2 - total^2 / m, total^2 (m - 1) / (m^2 "
               "spread) = (w.zbar)^2 / (w' S w), zbar the seeds' mean and S their sample covariance (ddof 1)."),
    terms=(),
    lean_identity="""
∀ (m d : ℕ) (Z : Fin m → Fin d → ℝ) (w : Fin d → ℝ), 2 ≤ m →
  let zbar : Fin d → ℝ := fun j => (∑ s, Z s j) / m
  let S : Matrix (Fin d) (Fin d) ℝ := fun i j => (∑ s, (Z s i - zbar i) * (Z s j - zbar j)) / (m - 1)
  let total := ∑ s, w ⬝ᵥ Z s
  let spread := ∑ s, (w ⬝ᵥ Z s) ^ 2 - total ^ 2 / m
  total ^ 2 * (m - 1) / (m ^ 2 * spread) = (w ⬝ᵥ zbar) ^ 2 / (w ⬝ᵥ (S *ᵥ w))
""",
)

DRIFT_LEVEL = Claim(
    name="drift_level",
    used_by=("gate 2.1's bounds, `optimum_drift` in experiments/verdicts.py (its level split `DRIFT_LEVELS` reads "
             "alpha_t and alpha_s)"),
    statement=("Gate 2.1's one-sided bound on theta = sum_k a_k m*_k has level at most alpha_t + alpha_s under any "
               "divergence. Per width k with a_k != 0 (W' of them) the reach toward sign(a_k) is the tighter of a t "
               "reach and a sign reach (a_k reach_k >= min(a_k t_k, a_k s_k); on a width with a missing loss the code "
               "reads the sign reach alone, which the same inequality covers with t_k the reach on the latent "
               "complete data). Given each reach's level at its point (a_k t_k < a_k m*_k with probability at most "
               "alpha_t / W', a_k s_k < a_k m*_k at most alpha_s / W': the t law and `sign_tail_domination`, "
               "`assumptions.GAUSSIAN_DRIFT_SEEDS`), sum_k a_k reach_k < theta has probability at most alpha_t + "
               "alpha_s. The other side is the same statement at -a."),
    terms=(),
    constants=(("alpha_t", F(9, 200)), ("alpha_s", F(1, 200))),
    lean_identity=PROBABILITY + """
  (W : ℕ) (a mstar : Fin W → ℝ) (t s reach : Ω → Fin W → ℝ),
  0 < (Finset.univ.filter fun k => a k ≠ 0).card →
  (∀ ω k, min (a k * t ω k) (a k * s ω k) ≤ a k * reach ω k) →
  (∀ k, a k ≠ 0 → volume {ω | a k * t ω k < a k * mstar k}
    ≤ ENNReal.ofReal ({k_alpha_t} / (Finset.univ.filter fun k => a k ≠ 0).card)) →
  (∀ k, a k ≠ 0 → volume {ω | a k * s ω k < a k * mstar k}
    ≤ ENNReal.ofReal ({k_alpha_s} / (Finset.univ.filter fun k => a k ≠ 0).card)) →
  volume {ω | ∑ k, a k * reach ω k < ∑ k, a k * mstar k} ≤ ENNReal.ofReal ({k_alpha_t} + {k_alpha_s})
""",
)

SIGN_TAIL_DOMINATION = Claim(
    name="sign_tail_domination",
    used_by=("`sign_reach`, `sign_count` and `sign_tail` in experiments/verdicts.py (a sign cut's level under any "
             "divergence)"),
    statement=("A sign cut has level at most its binomial tail under any missingness: independent events A_s (seed s's "
               "latent contrast positive), each of probability at most 1/2 (a null point of a symmetric law); a count "
               "at most the number of A_s that hold (a seed certifies only a positive latent contrast, and a seed with "
               "a missing loss certifies nothing, whatever made it diverge); then the count reaches k with probability "
               "at most b_n(k) = 2^-n sum_{r >= k} C(n, r) (`sign_tail`; p38's completion lifting and binomial "
               "domination)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (n k : ℕ) (A : Fin n → Set Ω) (count : Ω → ℕ),
  (∀ i, MeasurableSet (A i)) → iIndepSet A → (∀ i, volume (A i) ≤ 1 / 2) →
  (∀ ω, (count ω : ℝ) ≤ ∑ i, (A i).indicator (fun _ => (1 : ℝ)) ω) →
  volume {ω | k ≤ count ω} ≤ ENNReal.ofReal ((∑ r ∈ Finset.Icc k n, (n.choose r : ℝ)) / 2 ^ n)
""",
)

CLAIMS = (TWO_CONE_LEVEL, POLAR_SHIFT, CERTIFIED_DISTANCE, DRIFT_LEVEL, SIGN_TAIL_DOMINATION)

EXTRA_THEOREMS: tuple[str, ...] = ("GateLevel.two_cone_level_witness", "GateLevel.drift_level_witness",
                                   "GateLevel.sign_tail_domination_witness")

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
