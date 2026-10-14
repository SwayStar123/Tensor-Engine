/- The part of `Proofs/RuleCheck/LinkNorm.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- The gain's step in channel c (a scalar: the step in the shared channel, 0 in the others). -/
def gstep (dg : ℝ → ℝ) : Fin 3 → ℝ → ℝ
  | 0 => dg
  | _ => fun _ => 0

/-- The norm's relative change in channel c (the input moves by dx_c, the gain stays). -/
noncomputable def normRel (n : ℝ → ℕ) (eps gv : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 3) : ∀ N, Ω N → Fin (n N) → ℝ :=
  fun N ω i => Ops.rmsnormGain (eps N) (fun _ => gv N) (fun j => X N ω j + DX c N ω j) i
    - Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω) i

/-- The norm's change in channel c (the input moves by dx_c, the gain by its step in the shared channel). -/
noncomputable def normChg (n : ℝ → ℕ) (eps gv dg : ℝ → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (c : Fin 3) : ∀ N, Ω N → Fin (n N) → ℝ :=
  fun N ω i => Ops.rmsnormGain (eps N) (fun _ => gv N + gstep dg c N) (fun j => X N ω j + DX c N ω j) i
    - Ops.rmsnormGain (eps N) (fun _ => gv N) (X N ω) i

theorem ms_mul_const (n : ℕ) (x : Fin n → ℝ) (c : ℝ) :
    Ops.meanSquare n (fun i => x i * c) = c ^ 2 * Ops.meanSquare n x := by
  simp only [Ops.meanSquare_eq, mul_pow, ← Finset.sum_mul]; ring

end TensorEngine.Rules
