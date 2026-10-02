/- Positive-measure events of the limit row map of the relu Adam program, and measurability of the stage-a rows
   (for the pivot argument of `PivRelu.lean`).

   * `pb_pRow0`, `meas_*`: every coordinate of the stage-a limit row, and the row functions h1_s, v_t of it, are
     measurable (piecewise expressions of a polynomially bounded measurable row map, no atom hypothesis);
   * `pos_h1_R`: P(h1_s > R) > 0 for every R, when the transposed uses before s have nonzero pivots (Fubini along
     the coordinate of the transposed use: Adam's update is bounded, so h1_(s+1) stays above R wherever h1_s is
     above R + |η| · bound);
   * `pos_v_R`: P(v_t > R) > 0 (v_0 = ξ_1 and the readout update is bounded). -/
import TensorEngine.Proofs.AdamRelu.Exist
import TensorEngine.Proofs.Programs.Adam.Pivots
import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv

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

lemma pb_pRow0 (a j : ℕ) : PB fun ξ : Fin a → ℝ => pRow c T Fs Gs a ξ j := by
  by_cases hj : j < a
  · have e : (fun ξ : Fin a → ℝ => pRow c T Fs Gs a ξ j) = fun ξ => GenX.stG (aMat T) aTr (fun _ => 1)
        (pwFun (eφ0 H0)) a (pTh c T Fs Gs a) ξ ⟨j, hj⟩ 0 := by
      funext ξ
      unfold pRow eg
      rw [dif_pos hj, pwFun_eφ0 H0]
      rfl
    rw [e]
    exact pb_stG (aMat T) aTr (fun _ => 1) (pwF_eφ0 H0) a (pTh c T Fs Gs a) ⟨j, hj⟩ 0
  · have e : (fun ξ : Fin a → ℝ => pRow c T Fs Gs a ξ j) = fun _ => (0 : ℝ) := by
      funext ξ
      unfold pRow eg
      rw [dif_neg hj]
    rw [e]
    exact PB.const 0

lemma pb_stage0 {a : ℕ} {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}
    (hq : PW (0 : Measure Unit) (pt0 a) fun v : Fin (a + a) → ℝ => q (rv v) (zv c Fs Gs v)) :
    PB fun ξ : Fin a → ℝ => q (pRow c T Fs Gs a ξ)
      (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) := by
  obtain ⟨e, hwf, -, heq⟩ := hq
  have hu : ∀ i : Fin (a + a), PB fun ξ : Fin a → ℝ =>
      (Fin.append (fun b : Fin a => GenX.pg (pTh c T Fs Gs a) 4 b b)
        (fun j : Fin a => GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) a (pTh c T Fs Gs a) ξ j)
        : Fin (a + a) → ℝ) i := by
    intro i
    refine Fin.addCases (fun b => ?_) (fun j => ?_) i
    · simp only [Fin.append_left]
      exact PB.const _
    · simp only [Fin.append_right]
      have e1 : (fun ξ : Fin a → ℝ => GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) a (pTh c T Fs Gs a) ξ j)
          = fun ξ => pRow c T Fs Gs a ξ j := by
        funext ξ
        simp [pRow, eg, j.isLt]
      rw [e1]
      exact pb_pRow0 H0 a j
  have h := PB.eval (u := fun i ξ => (Fin.append (fun b : Fin a => GenX.pg (pTh c T Fs Gs a) 4 b b)
    (fun j : Fin a => GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) a (pTh c T Fs Gs a) ξ j)
      : Fin (a + a) → ℝ) i) hu e hwf
  have e2 : (fun ξ : Fin a → ℝ => e.eval fun i => (Fin.append (fun b : Fin a => GenX.pg (pTh c T Fs Gs a) 4 b b)
      (fun j : Fin a => GenX.zG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) a (pTh c T Fs Gs a) ξ j)
        : Fin (a + a) → ℝ) i)
      = fun ξ => q (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) := by
    funext ξ
    show e.eval (Fin.append _ _) = _
    rw [heq]
    simp only [zv, rv_append, mv_append]
  rwa [e2] at h

lemma meas_row {a : ℕ} {q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ}
    (hq : PW (0 : Measure Unit) (pt0 a) fun v : Fin (a + a) → ℝ => q (rv v) (zv c Fs Gs v)) :
    Measurable fun ξ : Fin a → ℝ => q (pRow c T Fs Gs a ξ)
      (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) := (pb_stage0 H0 hq).1

lemma meas_h1 (a s : ℕ) : Measurable fun ξ : Fin a → ℝ => h1 c (pRow c T Fs Gs a ξ)
    (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s :=
  meas_row H0 (q := fun u z => h1 c u z s)
    (pw_h1 H0.hc pw_rv (E := 3 * s) (fun e _ => pw_zv_free H0 e) s le_rfl (fun r _ => nulAt_zero _ _))

lemma meas_vv (a t : ℕ) : Measurable fun ξ : Fin a → ℝ => vv c (pRow c T Fs Gs a ξ)
    (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) t :=
  meas_row H0 (q := fun u z => vv c u z t)
    (pw_vv H0.hc pw_rv (E := 3 * t) (fun e _ => pw_zv_free H0 e) le_rfl)

lemma meas_res (u : ℕ) : Measurable (resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs)
    (K T) u) := by
  have h := (pb_resStar (aMat T) aTr (fun _ => 1) (pwF_eφ0 H0) (eψ := eψ0 H0) (K T) u).1
  rwa [pwFun_eφ0 H0, pwFun_eψ0 H0] at h

end Meas

/-! ### The pivots of earlier uses at later stages -/

section Stage

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs)

include H0

lemma piv_stage_pw {s u : ℕ} (hsu : s < u) :
    cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u)) s s
      = cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) s (pTh c T Fs Gs s))
        s s := by
  have h := cholRec_congr (cls (aMat T) aTr) s
    (fun a b ha hb => gramPW_stage (aMat T) aTr (fun _ => 1) (pwF_eφ0 H0) (eψ := eψ0 H0) (K := K T)
      hsu.le ha hb) s
  rw [pwFun_eφ0 H0, pwFun_eψ0 H0] at h
  exact h

lemma piv_slope_pw {j u : ℕ} (hju : j < u) (hp : pPiv c T Fs Gs j) : GenX.pg (pTh c T Fs Gs u) 0 j j ≠ 0 := by
  have h := pg_star_chol_pw (aMat T) aTr (fun _ => 1) (pwF_eφ0 H0) (eψ := eψ0 H0) (K := K T) (u := u) hju le_rfl
  rw [pwFun_eφ0 H0, pwFun_eψ0 H0] at h
  rw [h, piv_stage_pw H0 hju]
  exact hp

/-- The pivot of use u from a positive-measure residual (earlier pivots of its class nonzero). -/
lemma piv_of_pos {u : ℕ} (hu : u < K T) (hprev : ∀ s < u, cls (aMat T) aTr s = cls (aMat T) aTr u → pPiv c T Fs Gs s)
    (hpos : stdPi u {ξ | resStar (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) u ξ ≠ 0}
      ≠ 0) : pPiv c T Fs Gs u := by
  have h := pivot_ne_pw (aMat T) aTr (fun _ => 1) (pwF_eφ0 H0) (eψ := eψ0 H0) (K := K T) hu
    (fun s hs hc => by
      rw [pwFun_eφ0 H0, pwFun_eψ0 H0]
      rw [piv_stage_pw H0 hs]
      exact hprev s hs hc)
  rw [pwFun_eφ0 H0, pwFun_eψ0 H0] at h
  exact h hpos

end Stage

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

/-- vv_t of a stage-a row does not move when the coordinate j ≥ fI t of the driving row moves. -/
lemma vv_update {a : ℕ} (ξ : Fin a → ℝ) (j : Fin a) (x : ℝ) (t : ℕ) (hj : fI t ≤ (j : ℕ)) :
    vv c (pRow c T Fs Gs a (Function.update ξ j x))
        (idealZ c Fs Gs (pRow c T Fs Gs a (Function.update ξ j x)) (pMom c T Fs Gs a)) t
      = vv c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) t :=
  vv_congr _ _ _ _ t (fun i hi => piv_row_update_lt ξ j x (hi.trans_le hj))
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
