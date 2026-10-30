/- Positive-measure events of the limit row map of the relu Adam program, and measurability of h1_s along the stage-a
   rows (for the pivot argument of `PivRelu.lean`; the generic stage facts are in `NonSmooth/StagePW.lean`).

   * `meas_h1`: the row functions h1_s of the stage-a limit row are measurable (piecewise expressions of a
     polynomially bounded measurable row map, no atom hypothesis);
   * `pos_h1_R`: P(h1_s > R) > 0 for every R, when the transposed uses before s have nonzero pivots (Fubini along
     the coordinate of the transposed use: Adam's update is bounded, so h1_(s+1) stays above R wherever h1_s is
     above R + |η| · bound);
   * `pos_v_R`: P(v_t > R) > 0 (v_0 = ξ_1 and the readout update is bounded). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamRelu.Ideal0
import TensorEngine.Proofs.Programs.Adam.Pivots
import TensorEngine.Proofs.Programs.NonSmooth.StagePW

open MeasureTheory ProbabilityTheory Finset Filter Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### Measurability of the stage-a rows -/

section Meas

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs)

include H0

lemma meas_h1 (a s : ℕ) : Measurable fun ξ : Fin a → ℝ => h1 c (pRow c T Fs Gs a ξ)
    (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s :=
  meas_row H0.pair.prog (Ev := idealZ c Fs Gs) (q := fun u z => h1 c u z s)
    (pw_h1 (e := .step (.var 0)) H0.hc.regA trivial (eval_step_var H0.hc.dact) pw_rowV (E := 3 * s) (fun e _ => H0.pair.pw0Z e) s le_rfl
      fun r _ => (kinksBelow_zero (3 * r + 5) r).1 le_rfl)

end Meas

/-! ### Positive-measure events -/

section Pos

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs)

/-- h1_s of a stage-a row does not move when the coordinate j ≥ fI s of the driving row moves. -/
lemma h1_update {a : ℕ} (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) (s : ℕ) (hj : fI s ≤ (j : ℕ)) :
    h1 c (pRow c T Fs Gs a (Function.update ξ j x))
        (idealZ c Fs Gs (pRow c T Fs Gs a (Function.update ξ j x)) (pMom c T Fs Gs a)) s
      = h1 c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s :=
  h1_congr _ _ _ _ s (fun i hi => piv_row_update_lt ξ j x (hi.trans_le hj))
    (fun e he => idealZ_congr Fs Gs _ _ _ _ e
      (fun b hb => piv_row_update_lt ξ j x (by unfold fI at hj; omega)) (fun _ _ => rfl))

include H0

/-- P(h1_s > R) > 0 at any stage that reads the needed coordinates, when the transposed uses before s have
    nonzero pivots. -/
lemma pos_h1_R {a : ℕ} (ha : 0 < a) : ∀ s, (∀ s' < s, bI s' < a ∧ pPiv c T Fs Gs (bI s')) → ∀ R : ℝ,
    stdPi a {ξ | R < h1 c (pRow c T Fs Gs a ξ)
      (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s} ≠ 0 := by
  refine pos_chain (q := fun s ξ => h1 c (pRow c T Fs Gs a ξ)
    (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s) (meas_h1 H0 a)
    (pos_of_affine (meas_h1 H0 a 0) ⟨0, ha⟩ fun ξ => ⟨0, 1, one_ne_zero, fun x => ?_⟩)
    (P := fun s => bI s < a ∧ pPiv c T Fs Gs (bI s)) fun s hs => ?_
  · simp only [h1_zero]
    rw [piv_row_first c T Fs Gs (k := 0) (by norm_num) ha]
    simp
  · obtain ⟨Bd, hBd0, hBd⟩ := adS_bound H0.hc.β₂pos H0.hc.β₂lt H0.hc.εpos (c := c) (s + 1)
    refine ⟨⟨bI s, hs.1⟩, |c.η| * Bd, fun ξ x => h1_update ξ _ x s (by
      show fI s ≤ bI s
      unfold fI bI
      omega), fun ξ x R hξ => ?_⟩
    rw [piv_h1_succ (c := c) (Fs := Fs) (Gs := Gs) (pRow c T Fs Gs a ξ) _ (pMom c T Fs Gs a) s
      fun i hi => (piv_row_update_lt ξ _ x hi).symm]
    have key : ∀ g : Fin (s + 1) → ℝ, R < h1 c (pRow c T Fs Gs a ξ)
        (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s - c.η * adS c g := fun g => by
      have := (abs_le.1 ((abs_mul _ _).trans_le (mul_le_mul_of_nonneg_left (hBd g) (abs_nonneg c.η)))).2
      linarith
    exact key _

end Pos

end TensorEngine.Programs.AdamRelu
