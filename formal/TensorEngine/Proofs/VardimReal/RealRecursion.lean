/- The Z_VarDim recursion at positive real class ratios ρ. Each instruction is a MatMul g = Bx whose
   Gaussian hat has covariance t_B E[X X'] within its oriented matrix class, and whose correction is Ż = Yᵀa with
   a = γ_B⁻¹ C⁺ b, C = E[YYᵀ] over the reverse history Y and b = E[V X]. The ratios enter only through
   γ_B = ρ_out / ρ_in and t_B = ρ_in / ρ_source (1 for A, ρ_target / ρ_source for Aᵀ). -/
import TensorEngine.Proofs.VardimReal.GaussianHats
import TensorEngine.Proofs.VardimReal.Profile

open MeasureTheory ProbabilityTheory Finset
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} (S : Spec C) (ρ : C → ℝ)

/-- γ_B = ρ_out / ρ_in. -/
def Spec.aspect (k : ℕ) : ℝ := ρ (S.outputClass k) / ρ (S.inputClass k)

/-- t_B = ρ_in / ρ_source: 1 for A, ρ_target / ρ_source for Aᵀ. -/
def Spec.hatScale (k : ℕ) : ℝ := ρ (S.inputClass k) / ρ (S.source (S.mat k))

/-- Same matrix, same orientation: hats of k and l share a Gaussian family. -/
def Spec.sameClass (k l : ℕ) : Prop := S.mat k = S.mat l ∧ S.tr k = S.tr l

/-- i is a use of k's matrix in the opposite orientation: a member of k's reverse history when i < k. -/
def Spec.reverse (k i : ℕ) : Prop := S.mat i = S.mat k ∧ S.tr i ≠ S.tr k

instance [DecidableEq C] (k l : ℕ) : Decidable (S.sameClass k l) := inferInstanceAs (Decidable (_ ∧ _))
instance [DecidableEq C] (k i : ℕ) : Decidable (S.reverse k i) := inferInstanceAs (Decidable (_ ∧ _))

variable [DecidableEq C]

/-- The input X_i = σ_i φ_i(0, history of i's input class), read from a row prefix of length k ≥ i. -/
def Spec.rowInput {k : ℕ} (z : Fin k → ℝ) (i : ℕ) : ℝ :=
  S.σ i * S.φ i 0 fun t : Fin i =>
    if h : t.val < k then (if S.outputClass t = S.inputClass i then z ⟨t, h⟩ else 0) else 0

/-- The rows Z_0, …, Z_{k-1} from hats h and correction coefficients a (a k i multiplies X_i, i < k). -/
def Spec.row (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (row a h k) (h k + ∑ i : Fin k, a k i * S.rowInput (row a h k) i)

/-- The hat covariance and the correction coefficients of the instructions defined so far. -/
structure Stage where
  cov : ℕ → ℕ → ℝ
  coef : ℕ → ℕ → ℝ

/-- The covariance of the first k hats. -/
def Stage.hatCov (st : Stage) (k : ℕ) : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun a b => st.cov a b

/-- The expectation of a function of the first k hats under their Gaussian law. -/
def Stage.expect (st : Stage) (k : ℕ) (f : (ℕ → ℝ) → ℝ) : ℝ :=
  ∫ h, f (padHats h) ∂multivariateGaussian 0 (st.hatCov k)

/-- The input X_i of instruction i, read from the rows of length k of the stage, as a function of the hats. -/
def Stage.input (st : Stage) (k i : ℕ) (h : ℕ → ℝ) : ℝ := S.rowInput (S.row st.coef h k) i

/-- The Gram matrix G of the reverse-history inputs of instruction k, zero off the reverse history. -/
def Stage.gram (st : Stage) (k : ℕ) : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun i j =>
  if S.reverse k i ∧ S.reverse k j then st.expect k (fun h => st.input S k i h * st.input S k j h) else 0

/-- The cross moments b_i = E[ĥ_i X_k] of instruction k with its reverse hats. -/
def Stage.cross (st : Stage) (k : ℕ) (i : Fin k) : ℝ :=
  if S.reverse k i then st.expect k (fun h => h i * st.input S k k h) else 0

/-- The correction coefficients a = γ⁻¹ G⁺ b of instruction k. -/
def Stage.coefVec (st : Stage) (k : ℕ) : Fin k → ℝ :=
  (S.aspect ρ k)⁻¹ • cfc (·⁻¹ : ℝ → ℝ) (st.gram S k) *ᵥ st.cross S k

/-- Add instruction k: hat covariance t_B E[X_k X_l] and coefficients γ_B⁻¹ G⁺ b (see `stage_posSemidef`). -/
def Stage.step (st : Stage) (k : ℕ) : Stage where
  cov i j :=
    if (i = k ∧ j ≤ k) ∨ (j = k ∧ i ≤ k) then
      (if S.sameClass i j then S.hatScale ρ i * st.expect k (fun h => st.input S k i h * st.input S k j h) else 0)
    else st.cov i j
  coef i j := if i = k then (if hj : j < k then st.coefVec S ρ k ⟨j, hj⟩ else 0) else st.coef i j

/-- The recursion after the first k instructions. -/
def Spec.stage : ℕ → Stage
  | 0 => ⟨0, 0⟩
  | k + 1 => (stage k).step S ρ k

/-- The class-c row of the first T instructions (0 off class c), as a function of their hats. -/
def Spec.realRow (T : ℕ) (c : C) (h : EuclideanSpace ℝ (Fin T)) : Fin T → ℝ :=
  fun k => if S.outputClass k = c then S.row (S.stage ρ T).coef (padHats h) T k else 0

/-- E ψ(Z_ρ) for the class-c row of the first T instructions (meaningful where the hat covariance is PSD: for
    `PLProgram` and for moment-free Borel programs in a test class at every ρ > 0, `integral_limLaw_eq_realLimit`). -/
def Spec.realLimit {T : ℕ} (c : C) (ψ : (Fin T → ℝ) → ℝ) : ℝ :=
  ∫ h, ψ (S.realRow ρ T c h) ∂multivariateGaussian 0 ((S.stage ρ T).hatCov T)

end TensorEngine.VardimReal
