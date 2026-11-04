/- The concretisation: a tensor at ray parameter N as a function of a random draw, and what it means for it to lie
   within a certificate (`Conc`: given the certificate's stated assumptions, its mean square is integrable and its
   expectation `Holds`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.AbsInt.Cert

namespace TensorEngine.AbsInt

open MeasureTheory

/-- A network's tensors: tensor `i` at ray parameter `N` has `dim i N` entries, entry `j` of the draw `ω` being
    `val i N ω j` (entries at or past `dim` are ignored). -/
structure Net (Ω : Type*) where
  dim : ℕ → ℝ → ℕ
  val : ℕ → ℝ → Ω → ℕ → ℝ

/-- An op's input tensors: their sizes and entries, in order. -/
structure Inputs (Ω : Type*) where
  dims : List (ℝ → ℕ)
  vals : List (ℝ → Ω → ℕ → ℝ)

/-- The mean square of the first `d` entries. -/
noncomputable def ms (d : ℕ) (v : ℕ → ℝ) : ℝ := (∑ j ∈ Finset.range d, v j ^ 2) / d

variable {Ω : Type*}

/-- Tensor `out` is the executed op `exec` (its weights drawn from `ω`) of tensors `inputs`. -/
def Net.Computes (X : Net Ω) (out : ℕ) (inputs : List ℕ) (exec : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℝ) : Prop :=
  ∀ N ω, X.val out N ω = exec N ω (inputs.map fun j => X.val j N ω)

/-- The mean square is nonnegative. -/
theorem ms_nonneg (d : ℕ) (x : ℕ → ℝ) : 0 ≤ ms d x :=
  div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

/-- The tensors `js` of `X`, as an op's inputs. -/
def Net.inputs (X : Net Ω) (js : List ℕ) : Inputs Ω := ⟨js.map X.dim, js.map X.val⟩

variable [MeasurableSpace Ω]

/-- The expected mean square of a tensor of size `d` with entries `v`. -/
noncomputable def ems (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (N : ℝ) : ℝ := ∫ ω, ms (d N) (v N ω) ∂μ

/-- The expected mean square is nonnegative. -/
theorem ems_nonneg (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (N : ℝ) : 0 ≤ ems μ d v N :=
  integral_nonneg fun _ => ms_nonneg _ _

variable (A : Finset String) (r : String → ℝ) (asm : String → Prop)

/-- The tensor lies within `c`: if `c`'s stated assumptions hold (`asm` interprets them), its mean square is
    integrable at every `N ≥ 1` and its expectation `Holds` `c`. -/
def Conc (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) (c : Cert) : Prop :=
  (∀ s ∈ c.stated, asm s) → (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => ms (d N) (v N ω)) μ) ∧ Holds A r (ems μ d v) c

/-- `Conc` for a tensor's abstract value; UNKNOWN (`error`) holds trivially. -/
def ConcE (μ : Measure Ω) (d : ℝ → ℕ) (v : ℝ → Ω → ℕ → ℝ) : Except String Cert → Prop
  | .ok c => Conc A r asm μ d v c
  | .error _ => True

end TensorEngine.AbsInt
