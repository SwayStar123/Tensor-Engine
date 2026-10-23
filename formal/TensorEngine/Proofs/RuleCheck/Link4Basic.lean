/- The part of `Proofs/RuleCheck/Link4.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.Link3Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- The product of two independent L² variables is L². -/
theorem memLp_two_mul_of_indep {α : Type} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)]
    {f g : α → ℝ} (hf : MemLp f 2) (hg : MemLp g 2) (h : IndepFun f g) : MemLp (fun ω => f ω * g ω) 2 := by
  refine (memLp_two_iff_integrable_sq (hf.aestronglyMeasurable.mul hg.aestronglyMeasurable)).2 ?_
  have hi := (h.comp (measurable_id.pow_const 2) (measurable_id.pow_const 2)).integrable_mul hf.integrable_sq
    hg.integrable_sq
  refine hi.congr (ae_of_all _ fun ω => ?_)
  simp only [Function.comp, id, Pi.mul_apply]; ring

/-- E ms(X) = (Σ_j E X_j²) / n for a vector of L² entries. -/
theorem EQ_eq_sum {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (N : ℝ) (hX : ∀ j, MemLp (fun ω => X N ω j) 2) :
    EQ Ω n X N = (∑ j, ∫ ω, (X N ω j) ^ 2) / n N := by
  unfold EQ
  simp only [Ops.meanSquare_eq]
  rw [integral_div, integral_finset_sum _ fun j _ => (hX j).integrable_sq]

theorem msInt_of_memLp {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : ∀ N j, MemLp (fun ω => X N ω j) 2) : MsInt Ω n X := fun N => by
  simp only [Ops.meanSquare_eq]
  exact (integrable_finset_sum _ fun j _ => (hX N j).integrable_sq).div_const _

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

end TensorEngine.Rules
