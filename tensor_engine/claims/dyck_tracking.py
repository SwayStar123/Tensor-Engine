"""P479: Borel moment-free tracking on the Dyck region under input normalization."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "DyckTracking"
LEAN_IMPORTS: tuple[str, ...] = (
    "TensorEngine.Proofs.DyckTracking.Fluctuation",
    "TensorEngine.Proofs.DyckTracking.Backward",
    "TensorEngine.Proofs.DyckTracking.Source",
    "TensorEngine.Proofs.DyckTracking.Theorem",
)
LEAN_OPENS: tuple[str, ...] = ("MeasureTheory", "ProbabilityTheory", "Matrix", "TensorEngine.Programs",
                               "TensorEngine.DyckTracking", "TensorEngine.BorelFeedback.VarDim",
                               "TensorEngine.Programs.Measurable", "TensorEngine.VardimReal",
                               "TensorEngine.VardimReal.Forward", "TensorEngine.VardimRate")
EXTRA_THEOREMS: tuple[str, ...] = ()

DYCK_PROJECTED_EXPONENTIAL = Claim(
    name="dyck_projected_exponential",
    used_by="No rule reads it: the bounded part of the projected fluctuation estimate in P479",
    statement=(
        "Lemma II.2(2) for the engine's standardised projected innovations with leverages at most one half. "
        "For Borel tests bounded by B, the average centred at the standard Gaussian means has two-sided "
        "tail at most 2 exp(-n eta^2/(4 B^2)), with no rank restriction."),
    terms=(),
    lean_identity="""
∀ {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ}, Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) →
  ∀ {f : Fin n → ℝ → ℝ}, 0 < n → (∀ i, Measurable (f i)) → ∀ {B η : ℝ},
  0 < B → (∀ i x, |f i x| ≤ B) → 0 < η →
  stdPi n {e | η ≤ |deviation P f e|} ≤ ENNReal.ofReal (2 * Real.exp (-(n * η^2) / (4 * B^2)))
""",
)

DYCK_PROJECTED_VARIANCE = Claim(
    name="dyck_projected_variance",
    used_by="No rule reads it: the unbounded part of the projected fluctuation estimate in P479",
    statement=(
        "Mehler variance estimate for the same innovations, proved by taking the quadratic term of the log "
        "product inequality. For square-integrable Borel tests the mean square deviation is at most 2/n "
        "times the average marginal second moment, for projections of any rank."),
    terms=(),
    lean_identity="""
∀ {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ}, Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) →
  ∀ {f : Fin n → ℝ → ℝ}, (∀ i, Measurable (f i)) → (∀ i, MemLp (f i) 2 (gaussianReal 0 1)) →
  ∫ e, deviation P f e ^ 2 ∂stdPi n ≤ 2 / (n : ℝ)^2 * ∑ i, ∫ x, f i x ^ 2 ∂gaussianReal 0 1
""",
)

DYCK_PROJECTED_CUBE = Claim(
    name="dyck_projected_cube",
    used_by="No rule reads it: P479 Lemma 3 for variable-width Borel tests on projected rows",
    statement=(
        "P479 Lemma 3 on the full parameter cube. Family supplies Borel mixed partials with absolutely continuous "
        "sections and a measurable common envelope D per row. With the row-average q-th envelope moment at most M, "
        "truncation at L gives the displayed two-term bound for the supremum of the centred average. "
        "The costs depend only on cube dimension and moment order. Any rank and real q >= 2 suffice."),
    terms=(),
    lean_identity="""
∀ {n p : ℕ} {P : Matrix (Fin n) (Fin n) ℝ} {G : Fin n → ℝ → Jet p} {D : Fin n → ℝ → ℝ} {M L η q : ℝ},
  Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) → 0 < n → (∀ i, Family (G i) (D i)) →
  (∀ i, Measurable (D i)) → 2 ≤ q → (∀ i, MemLp (D i) (ENNReal.ofReal q) (gaussianReal 0 1)) →
  (∑ i, ∫ y, D i y ^ q ∂gaussianReal 0 1) ≤ n * M → 0 < η → 0 < L → ∀ r : ℕ,
  stdPi n {e | η ≤ ⨆ x : {x : Param p // inside x}, |fieldAvg P G e (base p) x|} ≤
    ENNReal.ofReal (boundedCost p r * (L^2 / (n * η^2))^r + tailCost p * M / (n * η^2 * L^(q-2)))
""",
)

DYCK_PROJECTED_FLOOR = Claim(
    name="dyck_projected_floor",
    used_by="No rule reads it: the every-order CLT-scale application of P479 Lemma 3",
    statement=(
        "For any positive minimum width m and class width n, the parameter-uniform fluctuation at threshold "
        "eta sqrt(m/n) has probability O(m^(-s)) at every order s given an average envelope moment of order "
        "4s+4. No relation between m and n is required."),
    terms=(),
    lean_identity="""
∀ {n p m : ℕ} {P : Matrix (Fin n) (Fin n) ℝ} {G : Fin n → ℝ → Jet p} {D : Fin n → ℝ → ℝ} {M η : ℝ},
  Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) → 0 < n → 0 < m → (∀ i, Family (G i) (D i)) →
  (∀ i, Measurable (D i)) → ∀ s : ℕ, (∀ i, MemLp (D i) (4*s+4 : ℕ) (gaussianReal 0 1)) →
  (∑ i, ∫ y, D i y ^ (4*s+4) ∂gaussianReal 0 1) ≤ n * M → 0 < η →
  stdPi n {e | η * Real.sqrt ((m : ℝ) / n) ≤ ⨆ x : {x : Param p // inside x}, |fieldAvg P G e (base p) x|} ≤
    ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) + tailCost p * M / η^2) / m^s)
""",
)

DYCK_POPULATION = Claim(
    name="dyck_population",
    used_by="No rule reads it: uniform population bounds for moment-free variable-width programs (P479 Lemma 2)",
    statement=(
        "On a simple executed prefix with polynomially bounded Borel gates respecting the declared reads, at the "
        "exact Convention II ratios, every pivot is uniformly bounded and either identically zero or uniformly "
        "positive on the Dyck region. Every return coefficient is bounded by a constant times its refocusing sum. "
        "For a test with polynomially weighted oscillations, the cross moment with a first use and the oscillation "
        "of its conditional expectation in that coordinate are controlled by the read-path budget. Constants may "
        "depend on the gates. The conditional expectation is specified by pairing with all bounded Borel tests."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ} {U : Usage C M},
  Admissible U K → 0 ≤ R → ∀ k ≤ K, Population U K R k ∧ ∀ t (ht : t < k), Backward U K R k t ht
""",
)

DYCK_SOURCE_OBSTRUCTION = Claim(
    name="dyck_source_obstruction",
    used_by="No rule reads it: distinguishes the source-normalized evaluator from P479 Convention II",
    statement=(
        "Source normalization (Convention I), not P479 Theorem 1. On a simple one-step prefix executedAverage cannot "
        "satisfy the Dyck rate. For one transpose applied to ones at widths m and m squared, there is no return "
        "but the output average is standard normal for every m. The order-one bound fails at threshold one, "
        "even with the exact moving realLimit. This is not a counterexample to input normalization."),
    terms=(),
    lean_identity="""
Admissible oneUsage 1 ∧ MeasProgram oneTranspose 1 ∧
  (∀ k < 1, PolyBounded fun u => oneTranspose.σ k * oneTranspose.φ k 0 u) ∧
  Measurable firstRead ∧ PolyBounded firstRead ∧
  (∀ j, wideTarget j ∈ DyckRegion oneUsage 1 1 ∧ minDim (stepProfile j) = j+1 ∧
    (law oneTranspose (stepProfile j)).map (executedAverage oneTranspose (stepProfile j) false firstRead) =
      gaussianReal 0 1) ∧
  ¬ ∃ B : ℝ, ∀ n ∈ DyckRegion oneUsage 1 1, law oneTranspose n.val
    {W | 1 ≤ |executedAverage oneTranspose n.val false firstRead W -
      oneTranspose.realLimit (minimumRatios n.val) false firstRead|} ≤ ENNReal.ofReal (B / minDim n.val)
""",
)

DYCK_PROFILE_RATE = Claim(
    name="dyck_profile_rate",
    used_by="No rule reads it: the family version of P479 Theorem 1 with input normalization",
    statement=(
        "Convention II on a simple finite prefix with moment-free, polynomially bounded Borel gates respecting "
        "the declared reads. After choosing the tolerance, one may select a different Borel test for each "
        "profile in the Dyck region, subject to a common polynomial envelope. At each inverse minimum-width "
        "order a single constant bounds the deviation probabilities across the region."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ} {U : Usage C M},
  Admissible U K → 0 ≤ R → ∀ (c : C) {ε : ℝ}, 0 < ε → ∀ F : PosProfile C → Observable K,
  (∀ n ∈ DyckRegion U K R, Measurable fun u => F n (u,0)) →
  (∃ A : ℝ, 0 ≤ A ∧ ∃ p : ℕ, ∀ n ∈ DyckRegion U K R, ∀ u, |F n (u,0)| ≤ A * (1 + ‖u‖)^p) →
  ∀ s : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
    {W | ε ≤ |U.skeleton.average .input n c (F n) W - U.skeleton.realLimit (moving U n) c (F n)|} ≤
      ENNReal.ofReal (B / (minDim n.val : ℝ)^s)
""",
)

VARDIM_DYCK_MOMENT_FREE_RATE = Claim(
    name="vardim_dyck_moment_free_rate",
    used_by="No rule reads it: P479 Theorem 1 on the executed rectangular Borel program",
    statement=(
        "P479 Theorem 1 (Convention II). On simple usages with moment-free, polynomially bounded Borel gates "
        "respecting the declared reads, every polynomially bounded Borel class average tracks its population "
        "centre at the exact input/output ratios. For each positive tolerance and every order s, the failure "
        "probability is at most B times the minimum width to power -s uniformly over the Dyck region. B may "
        "depend on the gates, but not on the width profile. Individual Stein ratios need not be bounded."),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} {R : ℝ} {U : Usage C M},
  Admissible U K → 0 ≤ R → ∀ (c : C) (f : Observable K),
  (Measurable fun u => f (u,0)) → (PolyBounded fun u => f (u,0)) →
  ∀ {ε : ℝ}, 0 < ε → ∀ s : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion U K R, matsLaw M (Width n)
    {W | ε ≤ |U.skeleton.average .input n c f W - U.skeleton.realLimit (moving U n) c f|} ≤
      ENNReal.ofReal (B / (minDim n.val : ℝ)^s)
""",
)

CLAIMS = (DYCK_PROJECTED_EXPONENTIAL, DYCK_PROJECTED_VARIANCE, DYCK_PROJECTED_CUBE, DYCK_PROJECTED_FLOOR,
          DYCK_POPULATION, DYCK_SOURCE_OBSTRUCTION, DYCK_PROFILE_RATE, VARDIM_DYCK_MOMENT_FREE_RATE)

__all__ = claim_exports(globals())
