/- The Z_VarDim recursion at positive real class ratios ρ (p3b §4.1). Each instruction is a MatMul g = Bx whose
   Gaussian hat has covariance t_B E[X X'] within its oriented matrix class, and whose correction is Ż = Yᵀa with
   a = γ_B⁻¹ C⁺ b, C = E[YYᵀ] over the reverse history Y and b = E[V X]. The ratios enter only through
   γ_B = ρ_out / ρ_in and t_B = ρ_in / ρ_source (1 for A, ρ_target / ρ_source for Aᵀ). -/
import TensorEngine.Proofs.VardimReal.Profile
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory Finset
open scoped MatrixOrder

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

instance [DecidableEq C] (k l : ℕ) : Decidable (S.sameClass k l) := by unfold Spec.sameClass; infer_instance
instance [DecidableEq C] (k i : ℕ) : Decidable (S.reverse k i) := by unfold Spec.reverse; infer_instance

variable [DecidableEq C]

/-- The input X_i = σ_i φ_i(0, history of i's input class), read from a row prefix of length k ≥ i. -/
def Spec.rowInput {k : ℕ} (z : Fin k → ℝ) (i : ℕ) : ℝ :=
  S.σ i * S.φ i 0 fun t : Fin i =>
    if h : t.val < k then (if S.outputClass t = S.inputClass i then z ⟨t, h⟩ else 0) else 0

/-- The rows Z_0, …, Z_{k-1} from hats h and correction coefficients a (a k i multiplies X_i, i < k). -/
def Spec.row (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (row a h k) (h k + ∑ i : Fin k, a k i * S.rowInput (row a h k) i)

/-- A hat vector on the first k instructions, padded by zero. -/
def padHats {k : ℕ} (h : EuclideanSpace ℝ (Fin k)) (i : ℕ) : ℝ := if hi : i < k then h ⟨i, hi⟩ else 0

/-- The hat covariance and the correction coefficients of the instructions defined so far. -/
structure Stage where
  cov : ℕ → ℕ → ℝ
  coef : ℕ → ℕ → ℝ

/-- The covariance of the first k hats. -/
def Stage.hatCov (st : Stage) (k : ℕ) : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun a b => st.cov a b

/-- The expectation of a function of the first k hats under their Gaussian law. -/
def Stage.expect (st : Stage) (k : ℕ) (f : (ℕ → ℝ) → ℝ) : ℝ :=
  ∫ h, f (padHats h) ∂multivariateGaussian 0 (st.hatCov k)

/-- Add instruction k: its hat covariance row t_B E[X_k X_l] and its coefficients γ_B⁻¹ C⁺ b. -/
def Stage.step (st : Stage) (k : ℕ) : Stage :=
  let X : ℕ → (ℕ → ℝ) → ℝ := fun i h => S.rowInput (S.row st.coef h k) i
  let E := st.expect k
  let G : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun i j =>
    if S.reverse k i ∧ S.reverse k j then E (fun h => X i h * X j h) else 0
  let b : Fin k → ℝ := fun i => if S.reverse k i then E (fun h => h i * X k h) else 0
  let a : Fin k → ℝ := (S.aspect ρ k)⁻¹ • (cfc (·⁻¹ : ℝ → ℝ) G).mulVec b
  { cov := fun i j =>
      if (i = k ∧ j ≤ k) ∨ (j = k ∧ i ≤ k) then
        (if S.sameClass i j then S.hatScale ρ i * E (fun h => X i h * X j h) else 0)
      else st.cov i j
    coef := fun i j => if i = k then (if hj : j < k then a ⟨j, hj⟩ else 0) else st.coef i j }

/-- The recursion after the first k instructions. -/
def Spec.stage : ℕ → Stage
  | 0 => ⟨0, 0⟩
  | k + 1 => (stage k).step S ρ k

/-- The class-c row of the first T instructions (0 off class c), as a function of their hats. -/
def Spec.realRow (T : ℕ) (c : C) (h : EuclideanSpace ℝ (Fin T)) : Fin T → ℝ :=
  fun k => if S.outputClass k = c then S.row (S.stage ρ T).coef (padHats h) T k else 0

/-- E ψ(Z_ρ) for the class-c row of the first T instructions. -/
def Spec.realLimit {T : ℕ} (c : C) (ψ : (Fin T → ℝ) → ℝ) : ℝ :=
  ∫ h, ψ (S.realRow ρ T c h) ∂multivariateGaussian 0 ((S.stage ρ T).hatCov T)

end TensorEngine.VardimReal
