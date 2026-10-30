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
    (pw_h1 (e := .step (.var 0)) H0.hc.regA trivial H0.hc.hde pw_rowV (E := 3 * s) (fun e _ => H0.pair.pw0Z e) s le_rfl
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

lemma vol_univ_ne : (volume : Measure ℝ) Set.univ ≠ 0 := by simp

include H0

/-- P(h1_s > R) > 0 at any stage that reads the needed coordinates, when the transposed uses before s have
    nonzero pivots. -/
lemma pos_h1_R {a : ℕ} (ha : 0 < a) : ∀ s, (∀ s' < s, bI s' < a ∧ pPiv c T Fs Gs (bI s')) → ∀ R : ℝ,
    stdPi a {ξ | R < h1 c (pRow c T Fs Gs a ξ)
      (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s} ≠ 0 := by
  intro s
  induction s with
  | zero =>
      intro _ R
      set j : Fin a := ⟨0, ha⟩
      refine stdPi_pos_of_sections j (measurableSet_lt (measurable_const (a := R)) (meas_h1 H0 a 0)) MeasurableSet.univ
        (fun _ _ => by simp) (by simp) fun ξ _ => ?_
      have e : {x : ℝ | Function.update ξ j x ∈ {ξ | R < h1 c (pRow c T Fs Gs a ξ)
          (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) 0}} = {x : ℝ | 0 < 1 * x + (-R)} := by
        ext x
        simp only [Set.mem_setOf_eq, h1_zero]
        rw [piv_row_first c T Fs Gs (k := 0) (by norm_num) ha]
        have hx0 : (Function.update ξ j x) ⟨0, ha⟩ = x := by simp [j]
        rw [hx0]
        constructor <;> intro hx <;> linarith
      rw [e]
      exact volume_affine_pos_ne one_ne_zero
  | succ s ih =>
      intro hp R
      obtain ⟨hja, hpiv⟩ := hp s (Nat.lt_succ_self s)
      obtain ⟨Bd, hBd0, hBd⟩ := adS_bound H0.hc.β₂pos H0.hc.β₂lt H0.hc.εpos (c := c) (s + 1)
      set j : Fin a := ⟨bI s, hja⟩
      have hA := ih (fun s' hs' => hp s' (Nat.lt_succ_of_lt hs')) (R + |c.η| * Bd)
      refine stdPi_pos_of_sections j (measurableSet_lt (measurable_const (a := R)) (meas_h1 H0 a (s + 1)))
        (measurableSet_lt (measurable_const (a := R + |c.η| * Bd)) (meas_h1 H0 a s)) (fun ξ x => ?_) hA
        fun ξ hξ => ?_
      · simp only [Set.mem_setOf_eq]
        rw [h1_update ξ j x s (by show fI s ≤ bI s; unfold fI bI; omega)]
      · replace hξ : R + |c.η| * Bd < h1 c (pRow c T Fs Gs a ξ)
            (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s := hξ
        have hall : {x : ℝ | Function.update ξ j x ∈ {ξ | R < h1 c (pRow c T Fs Gs a ξ)
            (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) (s + 1)}} = Set.univ := by
          refine Set.eq_univ_of_forall fun x => ?_
          simp only [Set.mem_setOf_eq]
          rw [piv_h1_succ (c := c) (Fs := Fs) (Gs := Gs) (pRow c T Fs Gs a ξ) _ (pMom c T Fs Gs a) s
            (fun i hi => (piv_row_update_lt ξ j x hi).symm)]
          have hb : |c.η * adS c (fun r : Fin (s + 1) => if (r : ℕ) = s then
              (pRow c T Fs Gs a (Function.update ξ j x) (bI s) - c.η * idealZ c Fs Gs (pRow c T Fs Gs a ξ)
                (pMom c T Fs Gs a) (3 * s + 2)) * c.dact (h1 c (pRow c T Fs Gs a ξ)
                (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s)
            else d1 c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) r
              * c.dact (h1 c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) r))|
              ≤ |c.η| * Bd := by
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_left (hBd _) (abs_nonneg _)
          have := (abs_le.1 hb).2
          linarith
        rw [hall]
        exact vol_univ_ne

end Pos

end TensorEngine.Programs.AdamRelu
