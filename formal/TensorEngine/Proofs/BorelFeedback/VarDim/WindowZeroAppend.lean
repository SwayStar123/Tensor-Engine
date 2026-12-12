import TensorEngine.Proofs.BorelFeedback.VarDim.RetainedProjection
import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow
import TensorEngine.Proofs.BorelFeedback.PositiveReindexMaps

open Set Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L k : ℕ} {P : Program C M L} {p : Scales} {dead : Set ℕ}

private abbrev PosRow (P : Program C M L) (p : Scales) (k : ℕ) := Row (Fintype.card ↑(P.pos p k))
private abbrev DeadRow (P : Program C M L) (p : Scales) (dead : Set ℕ) (k : ℕ) := Row (Fintype.card ↑(P.deadAt p dead k))

/-- Put one retained positive-coordinate read in the newly appended dead slot. -/
def zeroLastReadCLM (P : Program C M L) (p : Scales) (dead : Set ℕ) (k : ℕ)
    (hm : Fin.last k ∈ P.deadAt p dead (k+1)) (a : ℕ) :
    PosRow P p (k+1) →L[ℝ] DeadRow P p dead (k+1) :=
  let ℓ := (ContinuousLinearMap.proj (R := ℝ) (0 : Fin 1)).comp
    (BorelFeedback.selectedCoordinateCLM (P.pos p (k+1)) (fun _ : Fin 1 => a))
  let i := Fintype.equivFin ↑(P.deadAt p dead (k+1)) ⟨Fin.last k,hm⟩
  ℓ.smulRight (Pi.single i 1)

lemma zeroLastReadCLM_apply (hm : Fin.last k ∈ P.deadAt p dead (k+1)) (a : ℕ)
    (u : PosRow P p (k+1)) (i : Fin (Fintype.card ↑(P.deadAt p dead (k+1)))) :
    zeroLastReadCLM P p dead k hm a u i =
      if i = Fintype.equivFin ↑(P.deadAt p dead (k+1)) ⟨Fin.last k,hm⟩ then
        picked (P.pos p (k+1)) u a else 0 := by
  classical
  simp [zeroLastReadCLM,BorelFeedback.selectedCoordinateCLM,Pi.single_apply,mul_ite]

lemma norm_zeroLastReadCLM_le (hm : Fin.last k ∈ P.deadAt p dead (k+1)) (a : ℕ) :
    ‖zeroLastReadCLM P p dead k hm a‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro u
  rw [one_mul]
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  rw [zeroLastReadCLM_apply]
  split_ifs
  · exact BorelFeedback.norm_picked_le_reduced _ _ _
  · simpa using norm_nonneg u

/-- Extend the earlier dead-coordinate map by one retained regression at a zero pivot. -/
def zeroAppendMap (P : Program C M L) (p : Scales) (dead : Set ℕ) (k : ℕ)
    (hm : Fin.last k ∈ P.deadAt p dead (k+1)) (A : PosRow P p k →L[ℝ] DeadRow P p dead k)
    (a : ℕ → ℝ) : PosRow P p (k+1) →L[ℝ] DeadRow P p dead (k+1) :=
  ((selectedPrefix (P.deadAt p dead (k+1)) (P.deadAt p dead k))).comp (A.comp ((selectedPrefix (P.pos p k) (P.pos p (k+1))))) +
    ∑ j ∈ P.keep p k (cls P.mat P.tr k), a j • zeroLastReadCLM P p dead k hm j

lemma zeroAppendMap_old (hm : Fin.last k ∈ P.deadAt p dead (k+1))
    (A : PosRow P p k →L[ℝ] DeadRow P p dead k) (a : ℕ → ℝ) (u : PosRow P p (k+1))
    (i : Fin (Fintype.card ↑(P.deadAt p dead (k+1))))
    (hi : i ≠ Fintype.equivFin ↑(P.deadAt p dead (k+1)) ⟨Fin.last k,hm⟩) :
    zeroAppendMap P p dead k hm A a u i = ((selectedPrefix (P.deadAt p dead (k+1)) (P.deadAt p dead k))) (A ((selectedPrefix (P.pos p k) (P.pos p (k+1))) u)) i := by
  simp [zeroAppendMap,ContinuousLinearMap.add_apply,ContinuousLinearMap.sum_apply,Finset.sum_apply,
    ContinuousLinearMap.smul_apply,zeroLastReadCLM_apply,hi]

lemma zeroAppendMap_last (hm : Fin.last k ∈ P.deadAt p dead (k+1))
    (A : PosRow P p k →L[ℝ] DeadRow P p dead k) (a : ℕ → ℝ) (u : PosRow P p (k+1)) :
    zeroAppendMap P p dead k hm A a u (Fintype.equivFin ↑(P.deadAt p dead (k+1)) ⟨Fin.last k,hm⟩) =
      ∑ j ∈ P.keep p k (cls P.mat P.tr k), a j * picked (P.pos p (k+1)) u j := by
  classical
  have hOld : ((selectedPrefix (P.deadAt p dead (k+1)) (P.deadAt p dead k))) (A ((selectedPrefix (P.pos p k) (P.pos p (k+1))) u))
      (Fintype.equivFin ↑(P.deadAt p dead (k+1)) ⟨Fin.last k,hm⟩) = 0 := by
    rw [selectedPrefix_apply,Equiv.symm_apply_apply]
    simp [picked]
  simp [zeroAppendMap,ContinuousLinearMap.add_apply,ContinuousLinearMap.sum_apply,Finset.sum_apply,
    ContinuousLinearMap.smul_apply,zeroLastReadCLM_apply,hOld,smul_eq_mul]

/-- The appended frozen map uses the population regression coefficient. -/
lemma zeroAppendMap_surrogate (hm : Fin.last k ∈ P.deadAt p dead (k+1)) :
    zeroAppendMap P p dead k hm (P.surrogate p dead k) (P.coef p k) = P.surrogate p dead (k+1) := by
  classical
  apply ContinuousLinearMap.ext
  intro u
  funext i
  let a := (Fintype.equivFin ↑(P.deadAt p dead (k+1))).symm i
  have hSur : (P.surrogate p dead (k+1)) u i =
      ∑ j ∈ P.keep p a.val.val (cls P.mat P.tr a.val.val), P.coef p a.val.val j * picked (P.pos p (k+1)) u j := by
    have he := surrogate_picked_coordinate (P := P) (p := p) dead u a.val a.property
    simpa [picked,a,a.val.isLt,a.property] using he
  rw [hSur]
  by_cases h : i = Fintype.equivFin ↑(P.deadAt p dead (k+1)) ⟨Fin.last k,hm⟩
  · subst i
    simpa [a] using zeroAppendMap_last hm (P.surrogate p dead k) (P.coef p k) u
  · have ha : a.val.val < k := by
      by_contra! hn
      have he : a.val = Fin.last k := Fin.ext (by rw [Fin.val_last]; have := a.val.isLt; omega)
      exact h (by
        rw [← show (Fintype.equivFin ↑(P.deadAt p dead (k+1))) a = i by simp [a]]
        congr
        exact Subtype.ext he)
    let j : Fin k := ⟨a.val.val,ha⟩
    have hj : j ∈ P.deadAt p dead k := by
      simpa [Program.deadAt,j] using a.property
    rw [zeroAppendMap_old hm _ _ _ _ h]
    have hEq : (Fintype.equivFin ↑(P.deadAt p dead (k+1))) a = i := Equiv.apply_symm_apply _ _
    rw [← hEq,selectedPrefix_at_mem _ _ a ⟨j,hj⟩ rfl]
    rw [← show (selectedPrefix (P.deadAt p dead k) (P.deadAt p dead (k+1))
      (P.surrogate p dead (k+1) u)) = P.surrogate p dead k
        (selectedPrefix (P.pos p k) (P.pos p (k+1)) u) from surrogate_prefix_commutes (Nat.le_succ k) u]
    rw [selectedPrefix_at_mem _ _ ⟨j,hj⟩ a rfl,hEq,hSur]

/-- The old operator error plus the scalar coefficient error controls the augmented map. -/
lemma zeroAppendMap_sub_norm_le (hm : Fin.last k ∈ P.deadAt p dead (k+1))
    (A B : PosRow P p k →L[ℝ] DeadRow P p dead k) (a b : ℕ → ℝ) :
    ‖zeroAppendMap P p dead k hm A a - zeroAppendMap P p dead k hm B b‖ ≤
      ‖A-B‖ + ∑ j ∈ P.keep p k (cls P.mat P.tr k), |a j-b j| := by
  have he :
      zeroAppendMap P p dead k hm A a - zeroAppendMap P p dead k hm B b =
        ((selectedPrefix (P.deadAt p dead (k+1)) (P.deadAt p dead k))).comp ((A-B).comp ((selectedPrefix (P.pos p k) (P.pos p (k+1))))) +
          ∑ j ∈ P.keep p k (cls P.mat P.tr k), (a j-b j) • zeroLastReadCLM P p dead k hm j := by
    apply ContinuousLinearMap.ext
    intro u
    funext i
    simp only [zeroAppendMap,ContinuousLinearMap.sub_apply,ContinuousLinearMap.add_apply,
      ContinuousLinearMap.comp_apply,ContinuousLinearMap.sum_apply,Finset.sum_apply,
      ContinuousLinearMap.smul_apply,map_sub, Pi.add_apply,Pi.sub_apply,Pi.smul_apply,smul_eq_mul,
      sub_mul,Finset.sum_sub_distrib]
    ring
  rw [he]
  have hR := selectedPrefix_opNorm_le (P.pos p k) (P.pos p (k+1))
  have hL := selectedPrefix_opNorm_le (P.deadAt p dead (k+1)) (P.deadAt p dead k)
  have hOld : ‖(selectedPrefix (P.deadAt p dead (k+1)) (P.deadAt p dead k)).comp
      ((A-B).comp (selectedPrefix (P.pos p k) (P.pos p (k+1))))‖ ≤ ‖A-B‖ :=
    (ContinuousLinearMap.opNorm_comp_le _ _).trans
      ((mul_le_mul_of_nonneg_left (ContinuousLinearMap.opNorm_comp_le _ _) (norm_nonneg _)).trans
        (by simpa only [mul_one,one_mul] using
          mul_le_mul hL (mul_le_mul_of_nonneg_left hR (norm_nonneg (A-B))) (by positivity) zero_le_one))
  refine (norm_add_le _ _).trans (add_le_add hOld ((norm_sum_le _ _).trans ?_))
  apply Finset.sum_le_sum
  intro j _
  rw [norm_smul,Real.norm_eq_abs]
  exact (mul_le_mul_of_nonneg_left (norm_zeroLastReadCLM_le hm j) (abs_nonneg _)).trans_eq (mul_one _)

/-- The enlarged regression map is Borel in the old linear map and in its
    new coefficient entries, including when the empirical Gram is singular. -/
lemma continuous_zeroAppendMap (hm : Fin.last k ∈ P.deadAt p dead (k+1)) :
    Continuous (fun (z : (PosRow P p k →L[ℝ] DeadRow P p dead k) × (ℕ → ℝ)) =>
      zeroAppendMap P p dead k hm z.1 z.2) := by
  let L₁ := selectedPrefix (P.deadAt p dead (k+1)) (P.deadAt p dead k)
  let R := selectedPrefix (P.pos p k) (P.pos p (k+1))
  let E := (ContinuousLinearMap.compL ℝ (PosRow P p (k+1)) (PosRow P p k) (DeadRow P p dead k)).flip R
  have hOld : Continuous (fun A : PosRow P p k →L[ℝ] DeadRow P p dead k => L₁.comp (A.comp R)) :=
    ((ContinuousLinearMap.compL ℝ _ _ _ L₁).continuous).comp E.continuous
  exact (hOld.comp continuous_fst).add (continuous_finset_sum _ fun j _ =>
    ((continuous_apply j).comp continuous_snd).smul continuous_const)

/-- The enlargement reads only the correct class at every old and new singular slot. -/
lemma zeroAppendMap_blockDiagonal (hm : Fin.last k ∈ P.deadAt p dead (k+1))
    {A : PosRow P p k →L[ℝ] DeadRow P p dead k}
    (hA : BlockDiagonal P (P.pos p k) (P.deadAt p dead k) A) (a : ℕ → ℝ) :
    BlockDiagonal P (P.pos p (k+1)) (P.deadAt p dead (k+1))
      (zeroAppendMap P p dead k hm A a) := by
  intro c u u' hu i hi
  let J := P.pos p k
  let J' := P.pos p (k+1)
  let D' := P.deadAt p dead (k+1)
  let R := selectedPrefix J J'
  by_cases hEq : i.val = Fin.last k
  · have he : i = ⟨Fin.last k,hm⟩ := Subtype.ext hEq
    subst i
    simp only [zeroAppendMap_last]
    apply Finset.sum_congr rfl
    intro b hb
    have hlt := (mem_retained_iff.1 hb).1.trans (Nat.lt_succ_self k)
    obtain ⟨hm',ht'⟩ := (cls_eq_iff P.mat P.tr).1 (mem_retained_iff.1 hb).2.1
    have hc : P.outputClass b = c := by
      change P.outputClass k = c at hi
      simpa only [Program.outputClass,hm',ht'] using hi
    by_cases hb' : (⟨b,hlt⟩ : Fin (k+1)) ∈ J'
    · change (⟨b,hlt⟩ : Fin (k+1)) ∈ P.pos p (k+1) at hb'
      simp only [picked,dite_eq_left hlt,dite_eq_left hb']
      rw [hu ⟨⟨b,hlt⟩,hb'⟩ hc]
    · change (⟨b,hlt⟩ : Fin (k+1)) ∉ P.pos p (k+1) at hb'
      simp only [picked,dite_eq_left hlt,dite_eq_right hb']
  · have hn : Fintype.equivFin ↑D' i ≠ Fintype.equivFin ↑D' ⟨Fin.last k,hm⟩ := fun he =>
      hEq (congrArg Subtype.val ((Fintype.equivFin ↑D').injective he))
    rw [zeroAppendMap_old hm _ _ _ _ hn,zeroAppendMap_old hm _ _ _ _ hn]
    have hj : i.val.val < k := by
      by_contra! hh
      exact hEq (Fin.ext (le_antisymm (Nat.le_of_lt_succ i.val.isLt) hh))
    let j : ↑(P.deadAt p dead k) := ⟨⟨i.val.val,hj⟩,by
      simpa [Program.deadAt] using i.property⟩
    rw [selectedPrefix_at_mem _ _ i j rfl,selectedPrefix_at_mem _ _ i j rfl]
    apply hA c _ _ _ j hi
    intro s hs
    let s' : ↑J' := ⟨s.val.castSucc,by simpa [J,J',Program.pos] using s.property⟩
    rw [selectedPrefix_at_mem _ _ s s' rfl,selectedPrefix_at_mem _ _ s s' rfl]
    exact hu s' hs

end TensorEngine.BorelFeedback.VarDim
