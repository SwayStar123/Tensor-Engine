/- Scaled partial derivatives of functions of the matrix entries W ∈ ℝ^(Idx M n): `dir κ F = √n ∂F/∂W_κ` is the
   derivative in A = W/√n, in which every quantity of the a-priori moment bounds is O(1). `spd es F` iterates
   `dir` along a list of entries, head first. -/
import TensorEngine.Proofs.Programs.Univ.Defs

open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ}

/-- The scaled partial derivative `√n ∂F/∂W_κ`. -/
def dir {n : ℕ} (κ : Idx M n) (F : (Idx M n → ℝ) → ℝ) (W : Idx M n → ℝ) : ℝ :=
  Real.sqrt n * fderiv ℝ F W (Pi.single κ 1)

/-- Iterated scaled partials along a list of entries, head applied first. -/
def spd {n : ℕ} : List (Idx M n) → ((Idx M n → ℝ) → ℝ) → (Idx M n → ℝ) → ℝ
  | [], F => F
  | κ :: es, F => spd es (dir κ F)

/-- Rescale the entry γ by θ. -/
def scaleAt {n : ℕ} (γ : Idx M n) (θ : ℝ) (W : Idx M n → ℝ) : Idx M n → ℝ :=
  Function.update W γ (θ * W γ)

end TensorEngine.Programs.Univ
