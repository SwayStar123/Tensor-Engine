/- Definitions of the positions model (`claims/adam_positions.py`): K positions (batch x sequence uses of one weight)
   whose inputs at one input coordinate are linear images x_k = <A_k, Z> of R independent N(0, 1) variables, the
   covariance of the inputs across positions being the Gram matrix S = A Aᵀ (any positive semidefinite matrix has such an
   A); the row's backward signals g_k sum into the gradient entry G = Sum_k g_k x_k = <Aᵀ g, Z>. -/
import Mathlib

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamPositions

section Lin

variable {Ω : Type*} [MeasureSpace Ω]

/-- ⟨a, Z⟩ = Σ_l a_l Z_l. -/
def lin {R : ℕ} (a : Fin R → ℝ) (Z : Fin R → Ω → ℝ) (ω : Ω) : ℝ := ∑ l, a l * Z l ω

/-- Standard Gaussian noise: independent N(0, 1) coordinates. -/
structure StdNoise {R : ℕ} (Z : Fin R → Ω → ℝ) : Prop where
  indep : iIndepFun Z
  law : ∀ l, HasLaw (Z l) (gaussianReal 0 1)


end Lin

section Gram

variable {K R : ℕ}

/-- The covariance of two positions' inputs at one coordinate, S_kk' = Sum_l A_kl A_k'l. -/
def gram (A : Fin K → Fin R → ℝ) (k k' : Fin K) : ℝ := ∑ l, A k l * A k' l

/-- The noise-space image of the row's backward signals, a_l = Sum_k g_k A_kl (so G = <a, Z>). -/
def gradVec (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (l : Fin R) : ℝ := ∑ k, g k * A k l

/-- gamma = Cov(x_q, G) = Sum_k g_k S_qk. -/
def posGamma (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) : ℝ := ∑ k, g k * gram A q k

/-- w = Var G = Sum_kk' g_k g_k' S_kk'. -/
def posVar (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) : ℝ := ∑ k, ∑ k', g k * g k' * gram A k k'

/-- The gradient of a matrix reused at `K` positions, written as the actual summed outer product. -/
def outerGrad {m n : ℕ} (delta : Fin K → Fin m → ℝ) (x : Fin K → Fin n → ℝ)
    (i : Fin m) (j : Fin n) : ℝ := ∑ k, delta k i * x k j

/-- One row of an elementwise update to a summed outer-product gradient, tested on use `q`. -/
def testedAction {m n : ℕ} (s : ℝ → ℝ) (delta : Fin K → Fin m → ℝ)
    (x : Fin K → Fin n → ℝ) (i : Fin m) (q : Fin K) : ℝ :=
  ∑ j, x q j * s (outerGrad delta x i j)

theorem testedAction_eq (s : ℝ → ℝ) (delta : Fin K → Fin 1 → ℝ)
    (x : Fin K → Fin R → ℝ) (q : Fin K) :
    testedAction s delta x 0 q = ∑ j, x q j * s (∑ k, delta k 0 * x k j) := by
  rfl

end Gram

end AdamPositions
end TensorEngine
