/- Rank stability of the ideal attention Adam program from the pivots of the W_O uses only.

   The inputs of the W_Q, W_K, W_V uses (the tokens H_p) and of every placeholder (the constant 1) do not read the
   moments (`GenX.MomentFreeAt`), and no W_O use shares a class with them. The moment master theorem's hypothesis
   `RankStableG` then follows from nonzero limit pivots of the W_O uses alone (`rankStable_of_pivots`, via
   `GenX.rankStableG_of_degMomentFree`): the limit A_tp is not in the L² span of the earlier forward inputs of W_O,
   and the limit readout v_t not in the span of the earlier v_r. A degenerate token Gram does not matter for the
   W_Q, W_K, W_V uses, but it makes a W_O forward pivot vanish: the hypothesis needs linearly independent x_p. -/
import TensorEngine.Proofs.AttentionAdam.PL
import TensorEngine.Proofs.Programs.Degenerate.Rank

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX

variable {S d : ℕ}

/-- The uses of W_O: forward on A_tp, transposed on v_t. -/
def IsWO (S d k : ℕ) : Prop :=
  (∃ (t : ℕ) (p : Fin S), k = idx (Slot.fo (d := d) t p)) ∨ ∃ t : ℕ, k = idx (Slot.bo (S := S) (d := d) t)

lemma aMat_WO {T k : ℕ} (h : IsWO S d k) : (aMat S d T k : ℕ) = 3 := by
  rcases h with ⟨t, p, rfl⟩ | ⟨t, rfl⟩
  · rw [aMat_fo]
  · rw [aMat_bo]

lemma WO_of_aMat {T k : ℕ} (hk : k < K S d T) (h : (aMat S d T k : ℕ) = 3) : IsWO S d k := by
  unfold aMat at h
  rcases hd : dec (S := S) (d := d) k with _ | s
  · simp only [hd] at h
    omega
  · have hs := idx_of_dec hd
    cases s with
    | fw μ p => simp only [hd] at h; omega
    | fo t p => exact Or.inl ⟨t, p, hs.symm⟩
    | bo t => exact Or.inr ⟨t, hs.symm⟩
    | _ => simp only [hd] at h; omega

lemma cls_mat {T s u : ℕ} (h : cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) u) :
    (aMat S d T s : ℕ) = aMat S d T u := by
  have h' := congrArg Fin.val h
  unfold cls at h'
  simp only at h'
  split_ifs at h' <;> omega

lemma momentFree_of_not_WO (c : Cfg S d) (Of : OuterFns S) {k : ℕ} (h : ¬ IsWO S d k) :
    MomentFreeAt (idealPhi c Of) k := by
  intro m m' u
  unfold idealPhi phiRow
  rcases hd : dec (S := S) (d := d) k with _ | s
  · rfl
  · have hs := idx_of_dec hd
    cases s with
    | fo t p => exact absurd (Or.inl ⟨t, p, hs.symm⟩) h
    | bo t => exact absurd (Or.inr ⟨t, hs.symm⟩) h
    | _ => rfl

/-- **RankStableG of the ideal attention Adam program from the pivots of the W_O uses.** -/
theorem rankStable_of_pivots {c : Cfg S d} (hc : Reg c) (T : ℕ) {Of : OuterFns S} (hO : OuterPL Of)
    (hP : ∀ u < K S d T, IsWO S d u →
      cholRec (cls (aMat S d T) (aTr S d)) (GenX.gramG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) u
        (GenX.thetaStarG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T) u)) u u ≠ 0) :
    RankStableG (aMat S d T) (aTr S d) (fun _ => 1) (idealPhi c Of) (idealPsi c Of) (K S d T) := by
  refine rankStableG_of_degMomentFree (aMat S d T) (aTr S d) (fun _ => 1) (jointPL_idealPhi hc hO)
    (jointPL_idealPsi hc hO) (K S d T) fun u hu h0 => ?_
  have hu' : ¬ IsWO S d u := fun h => hP u hu h h0
  refine ⟨momentFree_of_not_WO c Of hu', fun s hs hcl => momentFree_of_not_WO c Of fun hWs => hu' ?_⟩
  exact WO_of_aMat hu ((cls_mat hcl).symm.trans (aMat_WO hWs))

end TensorEngine.Programs.AttentionAdam.Prog
