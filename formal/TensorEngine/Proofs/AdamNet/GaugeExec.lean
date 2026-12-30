/- The interleaved AdamW program computes the trained network at every
   finite width. Induct over time, and within a pass over instruction rank.
   The invariant works at any sufficiently long prefix of the program. -/
import TensorEngine.Proofs.AdamNet.GaugeProgram

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open GenX

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  (net : Net Tag Mat Vec) (s : Schedule Mat Vec) (T : ℕ) {n : ℕ} (W : Idx (net.nMat T) n → ℝ)

abbrev executedW (t : ℕ) := net.runW s (net.W0 T W) (net.g0 T W) t

def trainedW (t : ℕ) := net.reW (net.executedW s T W t).W (net.executedW s T W t).w

private def Ready (t b : ℕ) : Prop :=
  (∀ v, net.vslot v < b / 2) ∧ ∀ r < t, ∀ a, net.slot a r < b / 2

private def Correct (t : ℕ) : Prop :=
  ∀ b (hb : b ≤ 2 * net.K T), net.Ready (t+1) b →
    ∀ i e, net.readW s (net.beforeW s T W b hb i) t e = net.trainedW s T W t e i

variable {net s T W} {t : ℕ}

omit [Fintype Mat] in
private lemma ready_at (a : Tag) (b : ℕ) (hb : net.slot a t ≤ b / 2) : net.Ready t b :=
  ⟨fun v => (vslot_lt_slot v a t).trans_le hb, fun _ hr d => (slot_lt_slot_step hr a d).trans_le hb⟩

omit [Fintype Mat] in
private lemma Ready.earlier {b : ℕ} (h : net.Ready t b) {r : ℕ} (hr : r < t) : net.Ready (r+1) b :=
  ⟨h.1, fun l hl => h.2 l (by omega)⟩

section Step

variable (ih : ∀ r < t, net.Correct s T W r)
include ih

private lemma vec_correct {b : ℕ} (hb : b ≤ 2 * net.K T) (hr : net.Ready t b) (v : Vec) (i : Fin n) :
    net.vecW s (net.beforeW s T W b hb i) v t = (net.executedW s T W t).w v i := by
  have he : net.initR (net.beforeW s T W b hb i).1 v = net.initVec (net.g0 T W) v i := by
    rcases h : net.vinit v with _ | c
    · simp only [initR, initVec, h, beforeW_col s W hb (hr.1 v), pMat, pTr, inputW,
        lab_vslot, Bool.false_eq_true, ↓reduceIte]
      rfl
    · simp only [initR, initVec, h]
  rw [vecW_eq, he, executedW, runW_vec]
  congr 2
  exact Clock.offset_congr _ _ _ fun r h => by
    simp only [gradW, ih r h b hb (hr.earlier h), trainedW, executedW, vOuterW]

private lemma shift_correct {b : ℕ} (hb : b ≤ 2 * net.K T) (hr : net.Ready t b)
    (k : Mat) (i j : Fin n) :
    (net.executedW s T W t).W k i j =
      (s.mat k).retain (net.mlr k) t * net.W0 T W k i j - net.mlr k / Real.sqrt n *
        net.shiftW s k t (net.beforeW s T W b hb i) (net.beforeW s T W b hb j) := by
  rw [executedW, runW_mat, shiftW]
  congr 2
  exact Clock.offset_congr _ _ _ fun r h => by
    simp only [gradW, ih r h b hb (hr.earlier h), trainedW, executedW, mOuterW]

variable (hwf : net.WF)
include hwf

private lemma slot_correct (a : Tag) (b : ℕ) (hb : b ≤ 2 * net.K T)
    (ha : net.slot a t < b / 2) (i : Fin n) :
    let S := net.executedW s T W t
    let x := net.beforeW s T W b hb i
    net.outputW s x t a = net.fbW S.W S.w a i ∧
    net.momR x.2 t a = net.momW S.W S.w a := by
  induction h : net.N.rk a using Nat.strong_induction_on generalizing a b i with
  | _ k hk =>
  have he {e : RE Tag Vec} (hreads : e.Reads fun d => net.N.rk d < net.N.rk a)
      {c : ℕ} (hc : c ≤ 2 * net.K T) (hca : net.slot a t ≤ c / 2) (l : Fin n) :
      net.readW s (net.beforeW s T W c hc l) t e = net.trainedW s T W t e l := by
    have hw : (fun v => net.vecW s (net.beforeW s T W c hc l) v t) =
        fun v => (net.executedW s T W t).w v l :=
      funext fun v => vec_correct ih hc (ready_at a c hca) v l
    unfold readW trainedW reW
    rw [hw]
    exact ev_congr hwf _ (fun d hd =>
      (hk _ (h ▸ hd) d c hc ((slot_lt_slot_rk hd t).trans_le hca) l rfl).1)
      (fun d hd => (hk _ (h ▸ hd) d c hc ((slot_lt_slot_rk hd t).trans_le hca) l rfl).2) hreads
  have h0 : 2 * net.slot a t ≤ 2 * net.K T := by omega
  have h1 : 2 * net.slot a t + 1 ≤ 2 * net.K T := by omega
  have hr := hwf a
  dsimp only
  rcases hi : net.ins a with ⟨m,e⟩ | ⟨m,e⟩ | e | ⟨e,f⟩ <;> rw [hi] at hr
  · have hx := he hr h0 (by omega)
    have hy := he hr h1 (by omega)
    simp only [outputW, momR, hi, fbW, momW, pass_fwd hwf _ _ hi,
      beforeW_col s W hb ha, beforeW_event s W hb ha, pTr_fwd hi, pMat_fwd T hi,
      Bool.false_eq_true, ↓reduceIte, inputW, pairW, lab_slot, hx, hy, and_true]
    have H := act_of_entry (net.mlr m)
      (B := fun i j => (s.mat m).retain (net.mlr m) t * net.W0 T W m i j)
      (Q := fun i j => net.shiftW s m t (net.beforeW s T W _ h0 i) (net.beforeW s T W _ h0 j))
      (Wt := (net.executedW s T W t).W m)
      (shift_correct ih h0 (ready_at a _ (by omega)) m) (net.trainedW s T W t e) i
    simp only [Ops.linear_apply]
    refine Eq.trans ?_ H.symm
    unfold W0 trainedW
    rw [← mul_assoc, Finset.mul_sum]
    congr 2
    exact sum_congr rfl fun j _ => by ring
  · have hx := he hr h0 (by omega)
    have hy := he hr h1 (by omega)
    simp only [outputW, momR, hi, fbW, momW, pass_bwd hwf _ _ hi,
      beforeW_col s W hb ha, beforeW_event s W hb ha, pTr_bwd hi, pMat_bwd T hi,
      ↓reduceIte, inputW, pairW, lab_slot, hx, hy, and_true]
    have H := actT_of_entry (net.mlr m)
      (B := fun i j => (s.mat m).retain (net.mlr m) t * net.W0 T W m i j)
      (Q := fun i j => net.shiftW s m t (net.beforeW s T W _ h0 i) (net.beforeW s T W _ h0 j))
      (Wt := (net.executedW s T W t).W m)
      (shift_correct ih h0 (ready_at a _ (by omega)) m) (net.trainedW s T W t e) i
    simp only [Ops.linearT_apply]
    refine Eq.trans ?_ H.symm
    unfold W0 trainedW
    rw [← mul_assoc, Finset.mul_sum]
    congr 2
    exact sum_congr rfl fun j _ => by ring
  · simp only [outputW, momR, hi, fbW, momW, pass_row _ _ hi, Pi.zero_apply, and_self]
  · have hx := he hr.1 h0 (by omega)
    have hy := he hr.2 h0 (by omega)
    simp only [outputW, momR, hi, fbW, momW, pass_mom hwf _ _ hi, Pi.zero_apply, beforeW_event s W hb ha,
      pairW, lab_slot, hx, hy, trainedW, and_self]

end Step

private theorem correct (hwf : net.WF) (t : ℕ) : net.Correct s T W t := by
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro b hb h i e
  have ha (a : Tag) := slot_correct ih hwf a b hb (h.2 t (by omega) a) i
  have hv := funext fun v => vec_correct ih hb ⟨h.1, fun r hr => h.2 r (by omega)⟩ v i
  unfold readW trainedW reW
  rw [funext fun a => (ha a).1, funext fun a => (ha a).2, hv]

def decodeW (net : Net Tag Mat Vec) (s : Schedule Mat Vec) (T t : ℕ) (e : RE Tag Vec)
    (x : Fin (2 * net.K T + 2 * net.K T) → ℝ) :=
  net.readW s (tape (2 * net.K T) x) t e

/-- All rows, all steps through T, on the very same draws. -/
theorem decodeW_exec (hwf : net.WF) (s : Schedule Mat Vec) {t : ℕ} (ht : t ≤ T)
    (W : Idx (net.nMat T) n → ℝ) (e : RE Tag Vec) (i : Fin n) :
    net.decodeW s T t e (Programs.Outer.row Programs.Outer.ordM (net.kernelW s)
      (net.gvarsW s T W) (2 * net.K T) le_rfl i) = net.trainedW s T W t e i := by
  apply correct hwf t _ le_rfl _ i e
  simpa only [Ready, Nat.mul_div_cancel_left _ (show 0 < 2 by decide)] using
    And.intro (vslot_lt_K (net := net) T)
      (fun r (hr : r < t+1) a => slot_lt_K (net := net) (Nat.le_trans (Nat.le_of_lt_succ hr) ht) a)

/-- The bare column is available even when a step erases the entire old draw. -/
lemma bare_col (hwf : net.WF) (s : Schedule Mat Vec) (ht : t ≤ T) {a : Tag} {k : Mat} {e : RE Tag Vec}
    (ha : net.ins a = .fwd k e) (W : Idx (net.nMat T) n → ℝ) (i : Fin n) :
    (net.beforeW s T W _ le_rfl i).1 (net.slot a t) =
      Ops.linear (1 / Real.sqrt n) (net.W0 T W k) (net.trainedW s T W t e) i := by
  have ha' := slot_lt_K (net := net) ht a
  have hb : 2 * net.slot a t + 1 ≤ 2 * net.K T := by omega
  have ih : ∀ r < t, net.Correct s T W r := fun r _ => correct hwf r
  have hr := hwf a
  rw [ha] at hr
  have he (l : Fin n) : net.readW s (net.beforeW s T W _ hb l) t e = net.trainedW s T W t e l := by
    have hu := funext fun v => vec_correct ih hb (ready_at a _ (by omega)) v l
    unfold readW trainedW reW
    rw [hu]
    exact ev_congr hwf _ (fun d hd =>
      (slot_correct ih hwf d _ hb ((slot_lt_slot_rk hd t).trans_le (by omega)) l).1)
      (fun d hd => (slot_correct ih hwf d _ hb ((slot_lt_slot_rk hd t).trans_le (by omega)) l).2) hr
  rw [beforeW_col (net := net) (T := T) (j := net.slot a t) s W le_rfl (by omega)]
  simp only [pTr_fwd ha, pMat_fwd T ha, Bool.false_eq_true, ↓reduceIte, inputW, lab_slot, ha, he, W0]

lemma entryW (hwf : net.WF) (s : Schedule Mat Vec) (ht : t ≤ T)
    (W : Idx (net.nMat T) n → ℝ) (k : Mat) (i j : Fin n) :
    (net.executedW s T W t).W k i j =
      (s.mat k).retain (net.mlr k) t * net.W0 T W k i j - net.mlr k / Real.sqrt n *
        net.shiftW s k t (net.beforeW s T W _ le_rfl i) (net.beforeW s T W _ le_rfl j) := by
  apply shift_correct (fun r _ => correct hwf r) le_rfl _ k i j
  simp only [Ready, Nat.mul_div_cancel_left _ (show 0 < 2 by decide)]
  exact ⟨vslot_lt_K T, fun r hr a => slot_lt_K (hr.le.trans ht) a⟩

end TensorEngine.Programs.AdamNet.Net
