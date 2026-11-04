/- The concretisation: a network's tensors at ray parameter N, as functions of a random draw, and the expected mean
   square a certificate bounds. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic

namespace TensorEngine.AbsInt

open MeasureTheory

/-- A network's tensors: tensor `i` at ray parameter `N` has `dim i N` entries, entry `j` of the draw `ω` being
    `val i N ω j` (entries at or past `dim` are ignored). -/
structure Net (Ω : Type*) where
  dim : ℕ → ℝ → ℕ
  val : ℕ → ℝ → Ω → ℕ → ℝ

/-- The mean square of the first `d` entries. -/
noncomputable def ms (d : ℕ) (v : ℕ → ℝ) : ℝ := (∑ j ∈ Finset.range d, v j ^ 2) / d

variable {Ω : Type*}

/-- Tensor `out` is the executed op `exec` (its weights drawn from `ω`) of tensors `inputs`. -/
def Net.Computes (X : Net Ω) (out : ℕ) (inputs : List ℕ) (exec : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ) : Prop :=
  ∀ N ω, X.val out N ω = exec N ω (inputs.map fun j => X.val j N ω)

variable [MeasurableSpace Ω]

/-- Tensor `i`'s expected mean square at `N`. -/
noncomputable def Net.q (μ : Measure Ω) (X : Net Ω) (i : ℕ) (N : ℝ) : ℝ := ∫ ω, ms (X.dim i N) (X.val i N ω) ∂μ

/-- Tensor `i`'s expected mean-square change from `X0` to `X` at `N`. -/
noncomputable def Net.dq (μ : Measure Ω) (X0 X : Net Ω) (i : ℕ) (N : ℝ) : ℝ :=
  ∫ ω, ms (X0.dim i N) (fun j => X.val i N ω j - X0.val i N ω j) ∂μ

end TensorEngine.AbsInt
