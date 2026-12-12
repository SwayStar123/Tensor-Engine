/- Step-free piecewise kernel expressions: no step node, so continuous (Lipschitz when well formed) and without a kink
   atom under any measure. -/
import TensorEngine.Proofs.Programs.NonSmooth.PW

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth.PExpr

open Limits (PseudoLipschitz)

/-- No step node: the expression is continuous. -/
def StepFree {d : ℕ} : PExpr d → Prop
  | var _ => True
  | comp _ args => ∀ i, StepFree (args i)
  | step _ => False

/-- A step-free expression has no kink atom, whatever the measure. -/
lemma noKinkAtom_of_stepFree {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : MeasureTheory.Measure Ω) (u : Ω → Fin d → ℝ) :
    ∀ e : PExpr d, e.StepFree → e.NoKinkAtom μ u
  | var _, _ => trivial
  | comp _ args, h => fun i => noKinkAtom_of_stepFree μ u (args i) (h i)
  | step _, h => h.elim

/-- A well-formed step-free Lipschitz expression is Lipschitz. -/
lemma lip_of_stepFree {d : ℕ} : ∀ {e : PExpr d}, e.LipWF → e.StepFree → ∃ L, 0 ≤ L ∧ ∀ x y : Fin d → ℝ,
    |e.eval x - e.eval y| ≤ L * ‖x - y‖
  | .var j, _, _ => ⟨1, zero_le_one, fun x y => by
      simpa [PExpr.eval] using (norm_le_pi_norm (x - y) j : ‖(x - y) j‖ ≤ ‖x - y‖)⟩
  | .comp g args, h, hs => by
      obtain ⟨L, hL⟩ := h.1
      choose M hM0 hM using fun i => lip_of_stepFree (h.2 i) (hs i)
      refine ⟨|L| * ∑ i, M i, mul_nonneg (abs_nonneg _) (Finset.sum_nonneg fun i _ => hM0 i), fun x y => ?_⟩
      have hv : ‖(fun i => (args i).eval x) - fun i => (args i).eval y‖ ≤ (∑ i, M i) * ‖x - y‖ := by
        have hb : 0 ≤ (∑ i, M i) * ‖x - y‖ := mul_nonneg (Finset.sum_nonneg fun i _ => hM0 i) (norm_nonneg _)
        refine (pi_norm_le_iff_of_nonneg hb).2 fun i => ?_
        simpa [Real.norm_eq_abs] using (hM i x y).trans (mul_le_mul_of_nonneg_right
          (Finset.single_le_sum (fun j _ => hM0 j) (Finset.mem_univ i)) (norm_nonneg _))
      have := hL (fun i => (args i).eval x) fun i => (args i).eval y
      simp only [pow_zero, mul_one] at this
      calc |(comp g args).eval x - (comp g args).eval y| ≤ L * ‖_‖ := this
        _ ≤ |L| * ((∑ i, M i) * ‖x - y‖) := mul_le_mul (le_abs_self L) hv (norm_nonneg _) (abs_nonneg _)
        _ = _ := by ring
  | .step _, _, hs => hs.elim

end TensorEngine.Programs.GenX.NonSmooth.PExpr
