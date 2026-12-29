"""Moment-free VarDim obstructions and population pivot bounds."""
from .core import Bounds, Claim, claim_exports

AREA = "DyckTower"
LEAN_PROOF = "DyckTower.Claims"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.DyckTower.Matrix",
    "TensorEngine.Proofs.DyckTower.Slice",
    "TensorEngine.Proofs.DyckTower.Floors",
    "TensorEngine.Proofs.DyckTower.Population",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "Filter", "scoped ENNReal")
EXTRA_THEOREMS = ()
_USE = "Limits of the TP calculator’s moving-centre prediction for transposes, not a shipped rule"

_TREE = """
open BorelFeedback.VarDim BorelFeedback.VarDim.Tower Programs VardimReal VardimReal.Forward VardimRate in
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M k r : ℕ} {U : Usage C M 0}
  (W : Witness U k r)"""
_PROGRAM = """
open BorelFeedback.VarDim BorelFeedback.VarDim.Tower Programs Programs.Measurable in
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} (P : Program C M 0),
  Once P.mat P.tr K → (∀ i, Measurable fun u => P.gate i u 0) →
  (∀ i, PolyBounded fun u => P.gate i u 0) →"""

VARDIM_BOREL_TOWER = Claim(
    name="vardim_borel_tower",
    used_by=_USE,
    statement=("At ρ = 1, the iterated-log margin forces failure with probability ≥ c > 0 on a clean path: the linear "
               "or 1{u≠0} test misses its population centre (`realLimit`) by ≥ 1 on the executed program at iid "
               "Gaussian init. The constant c comes from crude ½ caps; the paper gives P(bad) → 1."),
    bounds=Bounds.LOWER,
    terms=(),
    lean_identity=_TREE + """ {R δ : ℝ}, 0 ≤ R → 0 < δ →
  ∃ c : ℝ≥0∞, 0 < c ∧ ∃ N : ℕ, ∀ n : PosProfile C, N ≤ minDim n.1 →
    bounded n R W.tree.derive →
    2 * W.qStar n * (1+δ) * Real.log^[(W.widths n).length] ((W.widths n).getLastD 0 : ℝ) ≤
      (W.tree.monomial U n)^2 →
    W.program.pivot (W.scales n) k = W.qStar n ∧
    W.program.realLimit (W.scales n) (U.skeleton.outputClass k) W.linearTest = W.tree.monomial U n ∧
    W.program.realLimit (W.scales n) W.out W.nonzeroTest = 1 ∧
    c ≤ matsLaw M (Width n) (W.bad n)
""",
)

VARDIM_BOREL_SLICE = Claim(
    name="vardim_borel_slice",
    used_by=_USE,
    statement=("Widths (m, m·3(⌊log₂ m⌋+1)): M_T² ≍ log ν, so log(1+M_T) = o(log ν) and polynomial gates track "
               "(an unproved corollary of the Dyck-region tracking rate), yet the Borel window after the two-use "
               "slice fails with probability ≥ c."),
    bounds=Bounds.LOWER,
    terms=(),
    lean_identity="""
open BorelFeedback.VarDim BorelFeedback.VarDim.Tower Programs in
∃ c : ℝ≥0∞, 0 < c ∧ ∀ᶠ j : ℕ in atTop,
  sliceWitness.program.pivot (sliceWitness.scales (sliceProfile j)) 1 = sliceWitness.qStar (sliceProfile j) ∧
  sliceWitness.tree.monomial slice (sliceProfile j) ^ 2 = 3 * ((Nat.log 2 (j+1) : ℝ) + 1) ∧
  sliceWitness.program.realLimit (sliceWitness.scales (sliceProfile j))
    (slice.skeleton.outputClass 1) sliceWitness.linearTest = sliceWitness.tree.monomial slice (sliceProfile j) ∧
  sliceWitness.program.realLimit (sliceWitness.scales (sliceProfile j)) sliceWitness.out
    sliceWitness.nonzeroTest = 1 ∧
  c ≤ matsLaw 2 (Width (sliceProfile j)) (sliceWitness.bad (sliceProfile j))
""",
)

VARDIM_TOWER_WINDOW = Claim(
    name="vardim_tower_window",
    used_by=_USE,
    statement=("Recursive evaluation-width caps suffice once the last expected-hit bound is at most 1/2, which "
               "forces failure with probability ≥ c > 0."),
    bounds=Bounds.LOWER,
    terms=(),
    lean_identity=_TREE + """ {R t : ℝ}, 0 ≤ R → 1 < t →
  ∃ c : ℝ≥0∞, 0 < c ∧ ∃ N : ℕ, ∀ n : PosProfile C, N ≤ minDim n.1 →
    bounded n R W.tree.derive → 2 < W.tree.monomial U n →
    rare (W.widths n) (Real.exp (-(W.tree.monomial U n-2)^2 / (2*(W.qStar n*t)))) →
    c ≤ matsLaw M (Width n) (W.bad n)
""",
)

VARDIM_SHIFTED_VARIANCE = Claim(
    name="vardim_shifted_variance",
    used_by=_USE,
    statement="The top Hermite term gives a shift-independent Gaussian variance floor.",
    bounds=Bounds.LOWER,
    terms=(),
    lean_identity="""
open Polynomial in
∀ {m : ℕ}, 0 < m → ∀ p : ℝ[X], p.natDegree ≤ m → ∀ b q : ℝ, 0 < q →
  (p.coeff m)^2 * m.factorial * q^m ≤ variance (fun x => p.eval (b + √q * x)) (gaussianReal 0 1)
""",
)

VARDIM_POLYNOMIAL_PIVOT_FLOOR = Claim(
    name="vardim_polynomial_pivot_floor",
    used_by=_USE,
    statement=("Polynomial gates before K, all nonzero (the general statement allows zero pivots), on a simple graph "
               "have a common pivot floor at all ratios."),
    bounds=Bounds.LOWER,
    terms=(),
    lean_identity=_PROGRAM + """
  (∀ j < K, Leading (fun u => P.gate j u 0)) →
  ∃ c : ℝ, 0 < c ∧ ∀ γ j, j < K → c ≤ P.pivot ⟨1, γ⟩ j
""",
)

VARDIM_BOREL_PIVOT_FLOOR = Claim(
    name="vardim_borel_pivot_floor",
    used_by=_USE,
    statement=("Conditional: on a simple graph whose gates before K are all live Borel gates "
               "(the general statement allows zero pivots), if every Stein coefficient is "
               "≤ (2Λ·max(1, earlier 1/π))^a then every pivot is positive with 1/π ≤ a height-K tower in Λ. "
               "That prefix Stein bound is assumed, not proved; Λ is free, not 1+max_T M_T, so "
               "1/π_n ≤ T_K(Λ_n) is not established."),
    conditional_on=("the prefix Stein estimate (every Stein coefficient ≤ (2Λ·max(1, earlier 1/π))^a) for the chosen "
                    "Λ",),
    bounds=Bounds.UPPER,
    terms=(),
    lean_identity=_PROGRAM + """
  (∀ j < K, ¬ (fun u => P.gate j u 0) =ᵐ[stdPi j] 0) →
  ∀ a : ℕ, ∃ B : ℝ, 0 < B ∧ ∃ d : ℕ, ∀ γ Λ, 1 ≤ Λ →
    (∀ j < K, ∀ i < j, |P.stein ⟨1, γ⟩ j i| ≤ (2*(Λ * previous (P.pivot ⟨1, γ⟩) j))^a) →
    ∀ j < K, 0 < P.pivot ⟨1, γ⟩ j ∧ (P.pivot ⟨1, γ⟩ j)⁻¹ ≤ tower B d Λ K
""",
)

CLAIMS = (VARDIM_BOREL_TOWER, VARDIM_BOREL_SLICE, VARDIM_TOWER_WINDOW, VARDIM_SHIFTED_VARIANCE,
          VARDIM_POLYNOMIAL_PIVOT_FLOOR, VARDIM_BOREL_PIVOT_FLOOR)

__all__ = claim_exports(globals())
