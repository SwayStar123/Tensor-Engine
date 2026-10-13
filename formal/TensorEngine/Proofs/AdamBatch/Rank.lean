/- Rank stability of the ideal batch Adam program from the pivots of the transposed uses only.

   The forward inputs x1_(t,b) do not read the moments: hh_t reads only the transposed outer events yB_(s,b') = Gs(x1
   history) of earlier steps (`hh_congr_ev2`, `idealZ_ev2_free`), so every input of a use that is not a transposed
   use of W is moment-free (`momentFree_of_notTr`). The moment master theorem's hypothesis `RankStableG` then follows
   from nonzero limit pivots of the TRANSPOSED uses of W alone (`rankStable_of_pivots`, via
   `GenX.rankStableG_of_degMomentFree`): the limit backward signals δh2_(t,b) are linearly independent in L².
   Nothing is assumed about the forward uses (the inputs x_b may be degenerate: repeated, or proportional). -/
import TensorEngine.Proofs.AdamBatch.IdealPL
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.General.Algebra

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d}

/-- hh_t reads the events only through the transposed events of the earlier steps. -/
lemma hh_congr_ev2 (u z z' : ℕ → ℝ) :
    ∀ t, (∀ s b, b < c.B → s < t → z (eB c.B s b) = z' (eB c.B s b)) → ∀ j, hh c u z t j = hh c u z' t j := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hz j
  cases t with
  | zero => rw [hh_zero, hh_zero]
  | succ t =>
      have hr : ∀ r : Fin (t + 1), ∀ j, hh c u z r j = hh c u z' r j := fun r =>
        ih r r.isLt fun s b hb hs => hz s b hb (by have := r.isLt; omega)
      rw [hh_succ, hh_succ, ih t (Nat.lt_succ_self t) (fun s b hb hs => hz s b hb (by omega)) j]
      congr 3
      funext r
      congr 1
      refine sum_congr rfl fun b hb => ?_
      have hbB := mem_range.1 hb
      have hrt := r.isLt
      have : h1of c (hh c u z r) b = h1of c (hh c u z' r) b := by
        unfold h1of
        exact sum_congr rfl fun j' _ => by rw [hr r j']
      rw [this]
      unfold d1
      rw [hz r b hbB (by omega)]

lemma x1_congr_ev2 (u z z' : ℕ → ℝ) (t b : ℕ)
    (hz : ∀ s b', b' < c.B → s < t → z (eB c.B s b') = z' (eB c.B s b')) : x1 c u z t b = x1 c u z' t b := by
  unfold x1 h1 h1of
  congr 1
  exact sum_congr rfl fun j _ => by rw [hh_congr_ev2 u z z' t hz j]

lemma idealZ_ev2_free (Fs Gs : OuterFns c.B) (u m m' : ℕ → ℝ) :
    ∀ e, e % 3 = 2 → idealZ c Fs Gs u m e = idealZ c Fs Gs u m' e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro he
  rw [idealZ_eq, idealZ_eq]
  unfold evIdeal
  simp only [if_neg (show ¬ (e % 3 = 0) by omega), if_neg (show ¬ (e % 3 = 1) by omega)]
  have hdec := slot_decomp c.B (e / 3)
  have hle := tOf_mul_le c.B (e / 3)
  congr 1
  funext r
  have hrt := r.isLt
  have hr1 := tOf_lt (B := c.B) (p := r) hrt
  have hr2 := bOf_lt c.Bpos (r : ℕ)
  have hr3 := slot_decomp c.B (r : ℕ)
  unfold histX
  refine x1_congr_ev2 u _ _ _ _ fun s b' hb' hs => ?_
  have hlt := slot_lt (B := c.B) (r := s) (t := tOf c.B (e / 3)) (b := b') (lt_trans hs hr1) hb'
  exact ih _ (by unfold eB; omega) (by unfold eB; omega)

/-- The input of an instruction that is not a transposed use does not read the moments. -/
lemma momentFree_of_notTr (Fs Gs : OuterFns c.B) {k : ℕ} (hk : aTr d k = false) :
    MomentFreeAt (idealPhi c Fs Gs) k := by
  intro m m' u
  unfold idealPhi phiRow
  have hk2 : ¬ (d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2) := by
    intro h; unfold aTr at hk; simp [h] at hk
  by_cases h0 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 0
  · rw [if_pos h0, if_pos h0]
    exact x1_congr_ev2 _ _ _ _ _ fun s b' hb' hs => idealZ_ev2_free Fs Gs _ _ _ _ (by unfold eB; omega)
  · rw [if_neg h0, if_neg h0, if_neg hk2, if_neg hk2]

/-- **RankStableG of the ideal batch Adam program from the pivots of the transposed uses.** -/
theorem rankStable_of_pivots (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns c.B} (hF : OuterPL Fs) (hG : OuterPL Gs)
    (hP : ∀ t ≤ T, ∀ b < c.B, cholRec (cls (aMat c.B d T) (aTr d)) (GenX.gramG (aMat c.B d T) (aTr d) (fun _ => 1)
      (idealPhi c Fs Gs) (bI c.B d t b)
      (GenX.thetaStarG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T)
        (bI c.B d t b))) (bI c.B d t b) (bI c.B d t b) ≠ 0) :
    RankStableG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K c.B d T) := by
  refine rankStableG_of_degMomentFree (aMat c.B d T) (aTr d) (fun _ => 1) (jointPL_idealPhi hc hF hG)
    (jointPL_idealPsi hc hF hG) (K c.B d T) fun u hu h0 => ?_
  by_cases htr : aTr d u = true
  · exfalso
    have hu2 : d + 1 ≤ u ∧ (u - (d + 1)) % 3 = 2 := by
      unfold aTr at htr; simpa using htr
    have hdec := slot_decomp c.B ((u - (d + 1)) / 3)
    have hle := tOf_mul_le c.B ((u - (d + 1)) / 3)
    have hbB := bOf_lt c.Bpos ((u - (d + 1)) / 3)
    set t := tOf c.B ((u - (d + 1)) / 3)
    set b := bOf c.B ((u - (d + 1)) / 3)
    have hut : u = bI c.B d t b := by unfold bI; omega
    have htT : t ≤ T := by
      unfold K at hu
      by_contra hcon
      have : (T + 1) * c.B ≤ t * c.B := Nat.mul_le_mul_right c.B (by omega)
      omega
    refine hP t htT b hbB ?_
    rw [← hut]; exact h0
  · have hf : aTr d u = false := by simpa using htr
    refine ⟨momentFree_of_notTr Fs Gs hf, fun s hs hcl => ?_⟩
    obtain ⟨-, ht⟩ := (cls_eq_iff (aMat c.B d T) (aTr d)).1 hcl
    exact momentFree_of_notTr Fs Gs (by rw [ht]; exact hf)

end TensorEngine.Programs.AdamBatch
