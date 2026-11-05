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

/-- The pointwise Minkowski step: `s t (x+y)² − (s−t)(t x² − s y²) = (t x + s y)²`. -/
theorem ms_add_ge (d : ℕ) (x y : ℕ → ℝ) (s t : ℝ) :
    (s - t) * (t * ms d x - s * ms d y) ≤ s * t * ms d (fun j => x j + y j) := by
  have key : (s - t) * (t * ∑ j ∈ Finset.range d, x j ^ 2 - s * ∑ j ∈ Finset.range d, y j ^ 2) ≤
      s * t * ∑ j ∈ Finset.range d, (x j + y j) ^ 2 := by
    rw [mul_sub, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun j _ => by nlinarith [sq_nonneg (t * x j + s * y j)]
  unfold ms
  calc (s - t) * (t * ((∑ j ∈ Finset.range d, x j ^ 2) / d) - s * ((∑ j ∈ Finset.range d, y j ^ 2) / d))
      = (s - t) * (t * ∑ j ∈ Finset.range d, x j ^ 2 - s * ∑ j ∈ Finset.range d, y j ^ 2) / d := by ring
    _ ≤ s * t * (∑ j ∈ Finset.range d, (x j + y j) ^ 2) / d := div_le_div_of_nonneg_right key (Nat.cast_nonneg _)
    _ = s * t * ((∑ j ∈ Finset.range d, (x j + y j) ^ 2) / d) := by ring

/-- The mean square of a constant. -/
theorem ms_const {d : ℕ} (hd : d ≠ 0) (c : ℝ) : ms d (fun _ => c) = c ^ 2 := by
  simp [ms, Finset.sum_const, hd]

/-- The tensors `js` of `X`, as an op's inputs. -/
def Net.inputs (X : Net Ω) (js : List ℕ) : Inputs Ω := ⟨js.map X.dim, js.map X.val⟩

variable [MeasurableSpace Ω]

/-- The mean square of a.e.-strongly measurable entries is a.e.-strongly measurable. -/
theorem aesm_ms {μ : Measure Ω} {d : ℕ} {v : Ω → ℕ → ℝ} (h : ∀ j, AEStronglyMeasurable (fun ω => v ω j) μ) :
    AEStronglyMeasurable (fun ω => ms d (v ω)) μ := by
  unfold ms
  have h2 : ∀ j, AEStronglyMeasurable (fun ω => v ω j ^ 2) μ := fun j => (h j).pow 2
  simp_rw [div_eq_mul_inv]
  exact (Finset.aestronglyMeasurable_fun_sum _ fun j _ => h2 j).mul_const _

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
