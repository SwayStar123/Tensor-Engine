/- Rank stability of the ideal Adam program from the pivots of the transposed uses only.

   The forward inputs x1_t do not read the moments: h1_t reads only the transposed outer events yB_s = Gs_s(x1_(<s))
   (`h1_congr_ev2`, `idealZ_ev2_free`), so the forward uses and the placeholders are moment-free
   (`GenX.MomentFreeAt`). The moment master theorem's hypothesis `RankStableG` then follows from nonzero limit pivots
   of the TRANSPOSED uses of W alone (`rankStable_of_pivots`, via `GenX.rankStableG_of_degMomentFree`): the limit
   backward signal δh2_t is not in the L² span of the earlier ones. -/
import TensorEngine.Proofs.Programs.Adam.Exec
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.Proofs.Programs.Degenerate.Rank

open MeasureTheory

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX

variable {c : Cfg}

lemma h1_congr_ev2 (u z z' : ℕ → ℝ) :
    ∀ t, (∀ s < t, z (3 * s + 2) = z' (3 * s + 2)) → h1 c u z t = h1 c u z' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hz
  cases t with
  | zero => rw [h1_zero, h1_zero]
  | succ t =>
      have hr : ∀ r : Fin (t + 1), h1 c u z r = h1 c u z' r := fun r =>
        ih r r.isLt fun s hs => hz s (by have := r.isLt; omega)
      rw [h1_succ, h1_succ, ih t (Nat.lt_succ_self t) fun s hs => hz s (by omega)]
      congr 3
      funext r
      unfold d1
      rw [hr r, hz r (by have := r.isLt; omega)]

lemma idealZ_ev2_free (Fs Gs : OuterFns) (u m m' : ℕ → ℝ) :
    ∀ s, idealZ c Fs Gs u m (3 * s + 2) = idealZ c Fs Gs u m' (3 * s + 2) := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  rw [idealZ_eq, idealZ_eq]
  unfold evIdeal
  simp only [if_neg (show ¬ ((3 * s + 2) % 3 = 0) by omega), if_neg (show ¬ ((3 * s + 2) % 3 = 1) by omega),
    show (3 * s + 2) / 3 = s by omega]
  congr 1
  funext r
  unfold x1
  rw [h1_congr_ev2 u _ _ r fun s' hs' => ih s' (by have := r.isLt; omega)]

lemma momentFree_fwd (Fs Gs : OuterFns) (t : ℕ) : MomentFreeAt (idealPhi c Fs Gs) (fI t) := by
  intro m m' u
  unfold idealPhi
  rw [phiRow_fI, phiRow_fI]
  unfold x1
  rw [h1_congr_ev2 _ _ _ t fun s _ => idealZ_ev2_free Fs Gs _ _ _ s]

lemma momentFree_const (Fs Gs : OuterFns) {k : ℕ} (h0 : ¬ (2 ≤ k ∧ (k - 2) % 3 = 0))
    (h2 : ¬ (2 ≤ k ∧ (k - 2) % 3 = 2)) : MomentFreeAt (idealPhi c Fs Gs) k := by
  intro m m' u
  unfold idealPhi phiRow
  rw [if_neg h0, if_neg h0, if_neg h2, if_neg h2]

lemma cls_eq {T s u : ℕ} (h : cls (aMat T) aTr s = cls (aMat T) aTr u) :
    (aMat T s : ℕ) = aMat T u ∧ aTr s = aTr u := by
  unfold cls at h
  have h' := congrArg Fin.val h
  simp only at h'
  constructor
  · split_ifs at h' <;> omega
  · split_ifs at h' with h1 h2 h2 <;> first | omega | simp [h1, h2]

lemma aMat_val {T k : ℕ} (hk : k < K T) : (aMat T k : ℕ) = if IsW k then 0 else k + 1 := by
  unfold aMat
  split_ifs <;> simp; omega

/-- **RankStableG of the ideal Adam program from the pivots of the transposed uses.** -/
theorem rankStable_of_pivots (hc : Reg c) (T : ℕ) {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs)
    (hP : ∀ t < T, cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (bI t)
      (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (bI t))) (bI t) (bI t) ≠ 0) :
    RankStableG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) := by
  refine rankStableG_of_degMomentFree (aMat T) aTr (fun _ => 1) (jointPL_idealPhi hc hF hG)
    (jointPL_idealPsi hc hF hG) (K T) fun u hu h0 => ?_
  by_cases hb : 2 ≤ u ∧ (u - 2) % 3 = 2
  · exfalso
    have hut : u = bI ((u - 2) / 3) := by unfold bI; omega
    refine hP ((u - 2) / 3) (by unfold K at hu; omega) ?_
    rw [← hut]; exact h0
  by_cases hf : 2 ≤ u ∧ (u - 2) % 3 = 0
  · have hut : u = fI ((u - 2) / 3) := by unfold fI; omega
    refine ⟨by rw [hut]; exact momentFree_fwd Fs Gs _, fun s hs hcl => ?_⟩
    obtain ⟨hm, ht⟩ := cls_eq hcl
    rw [aMat_val (hs.trans hu), aMat_val hu] at hm
    have hWu : IsW u := by unfold IsW; omega
    rw [if_pos hWu] at hm
    have hWs : IsW s := by
      by_contra hns; rw [if_neg hns] at hm; omega
    have htu : aTr u = false := by unfold aTr; simp; omega
    rw [htu] at ht
    have hsf : 2 ≤ s ∧ (s - 2) % 3 = 0 := by
      unfold aTr at ht; unfold IsW at hWs; simp at ht; omega
    have hst : s = fI ((s - 2) / 3) := by unfold fI; omega
    rw [hst]; exact momentFree_fwd Fs Gs _
  · refine ⟨momentFree_const Fs Gs hf hb, fun s hs hcl => ?_⟩
    exfalso
    obtain ⟨hm, -⟩ := cls_eq hcl
    rw [aMat_val (hs.trans hu), aMat_val hu] at hm
    have hWu : ¬ IsW u := by unfold IsW; omega
    rw [if_neg hWu] at hm
    split_ifs at hm <;> omega

end TensorEngine.Programs.AdamMlp
