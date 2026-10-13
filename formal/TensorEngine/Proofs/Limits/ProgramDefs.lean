/- Fresh-matrix program definitions. -/
import TensorEngine.Proofs.Limits.Base

open MeasureTheory ProbabilityTheory
noncomputable section
namespace TensorEngine.Limits

/-! ### NETSOR programs in which every matrix is used once

Instruction k (k = 0, 1, ...) multiplies a fresh n × n matrix W^k (iid N(0, 1) entries, executed as
`Ops.linear (σ k / √n)`) by the vector x^k with coordinates x^k_j = φ k (g^0_j, ..., g^(k-1)_j), a function of
all previous G-vars (coordinatewise), producing the G-var g^k = W^k x^k. Each matrix is used once and the
vector it multiplies does not depend on it. (Initial Gaussian vectors are the case φ 0 = constant.) -/

/-- Sample space of the first k instructions' matrices. -/
def PSpace (n : ℕ) : ℕ → Type
  | 0 => Unit
  | k + 1 => PSpace n k × (Fin n → Fin n → ℝ)

/-- Its σ-algebra (the product σ-algebra, recursively). -/
@[instance_reducible]
def PSpace.measurableSpace (n : ℕ) : (k : ℕ) → MeasurableSpace (PSpace n k)
  | 0 => (inferInstance : MeasurableSpace Unit)
  | k + 1 => @Prod.instMeasurableSpace _ _ (PSpace.measurableSpace n k) MeasurableSpace.pi

instance (n k : ℕ) : MeasurableSpace (PSpace n k) := PSpace.measurableSpace n k

/-- The law of the matrices: independent, each `weightLaw n n`. -/
def progLaw (n : ℕ) : (k : ℕ) → Measure (PSpace n k)
  | 0 => Measure.dirac ()
  | k + 1 => (progLaw n k).prod (weightLaw n n)

/-- The G-vars after k instructions, by coordinate: `gvars σ φ n k ω i = (g^0_i, ..., g^(k-1)_i)`. -/
def gvars (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ) :
    (k : ℕ) → PSpace n k → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun ω i => Fin.snoc (α := fun _ => ℝ) (gvars σ φ n k ω.1 i)
      (Ops.linear (σ k / Real.sqrt n) ω.2 (fun j => φ k (gvars σ φ n k ω.1 j)) i)

/-- E ψ(Z^0, ..., Z^(k-1)) for independent Z^m ~ N(0, v m), as an iterated integral (the last variable
    innermost). -/
def gaussIter : (k : ℕ) → (Fin k → NNReal) → ((Fin k → ℝ) → ℝ) → ℝ
  | 0 => fun _ ψ => ψ Fin.elim0
  | k + 1 => fun v ψ => gaussIter k (Fin.init v)
      (fun u => ∫ z, ψ (Fin.snoc (α := fun _ => ℝ) u z) ∂(gaussianReal 0 (v (Fin.last k))))

/-- The limit variances: v k = σ_k² E φ_k(Z^0, ..., Z^(k-1))². -/
def progVar (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) : (k : ℕ) → Fin k → NNReal
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (α := fun _ => NNReal) (progVar σ φ k)
      (σ k ^ 2 * gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2)).toNNReal

/-- Pseudo-Lipschitz of degree p (sup norm on ℝ^k): |f u − f u'| ≤ L (1 + ‖u‖ + ‖u'‖)^p ‖u − u'‖. -/
def PseudoLipschitz {k : ℕ} (f : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ) : Prop :=
  ∀ u u', |f u - f u'| ≤ L * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖

end TensorEngine.Limits
