-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveReindexMaps

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L k : ℕ} {P : Program M L} {dead : Set ℕ}

private abbrev PosRow (P : Program M L) (k : ℕ) := Row (Fintype.card ↑(P.pos k))
private abbrev DeadRow (P : Program M L) (dead : Set ℕ) (k : ℕ) := Row (Fintype.card ↑(P.deadAt dead k))

/-- Put one retained positive-coordinate read in the newly appended dead slot. -/
def zeroLastReadCLM (P : Program M L) (dead : Set ℕ) (k : ℕ)
    (hm : Fin.last k ∈ P.deadAt dead (k+1)) (a : ℕ) :
    PosRow P (k+1) →L[ℝ] DeadRow P dead (k+1) :=
  let ℓ := (ContinuousLinearMap.proj (R := ℝ) (0 : Fin 1)).comp
    (selectedCoordinateCLM (P.pos (k+1)) (fun _ : Fin 1 => a))
  let i := Fintype.equivFin ↑(P.deadAt dead (k+1)) ⟨Fin.last k,hm⟩
  ℓ.smulRight (Pi.single i 1)

lemma zeroLastReadCLM_apply (hm : Fin.last k ∈ P.deadAt dead (k+1)) (a : ℕ)
    (u : PosRow P (k+1)) (i : Fin (Fintype.card ↑(P.deadAt dead (k+1)))) :
    zeroLastReadCLM P dead k hm a u i =
      if i = Fintype.equivFin ↑(P.deadAt dead (k+1)) ⟨Fin.last k,hm⟩ then
        picked (P.pos (k+1)) u a else 0 := by
  classical
  simp [zeroLastReadCLM,selectedCoordinateCLM,Pi.single_apply,mul_ite]

lemma norm_zeroLastReadCLM_le (hm : Fin.last k ∈ P.deadAt dead (k+1)) (a : ℕ) :
    ‖zeroLastReadCLM P dead k hm a‖ ≤ 1 := by
  apply ContinuousLinearMap.opNorm_le_bound _ zero_le_one
  intro u
  rw [one_mul]
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  rw [zeroLastReadCLM_apply]
  split_ifs
  · exact norm_picked_le_reduced _ _ _
  · simpa using norm_nonneg u

/-- Extend the earlier dead-coordinate map by one retained regression at a zero pivot. -/
def zeroAppendMap (P : Program M L) (dead : Set ℕ) (k : ℕ)
    (hm : Fin.last k ∈ P.deadAt dead (k+1)) (A : PosRow P k →L[ℝ] DeadRow P dead k)
    (a : ℕ → ℝ) : PosRow P (k+1) →L[ℝ] DeadRow P dead (k+1) :=
  (P.deadReplayCLM dead k).comp (A.comp (P.positiveForgetCLM k)) +
    ∑ j ∈ P.same k, a j • zeroLastReadCLM P dead k hm j

lemma zeroAppendMap_old (hm : Fin.last k ∈ P.deadAt dead (k+1))
    (A : PosRow P k →L[ℝ] DeadRow P dead k) (a : ℕ → ℝ) (u : PosRow P (k+1))
    (i : Fin (Fintype.card ↑(P.deadAt dead (k+1))))
    (hi : i ≠ Fintype.equivFin ↑(P.deadAt dead (k+1)) ⟨Fin.last k,hm⟩) :
    zeroAppendMap P dead k hm A a u i = (P.deadReplayCLM dead k) (A (P.positiveForgetCLM k u)) i := by
  simp [zeroAppendMap,ContinuousLinearMap.add_apply,ContinuousLinearMap.sum_apply,Finset.sum_apply,
    ContinuousLinearMap.smul_apply,zeroLastReadCLM_apply,hi]

lemma zeroAppendMap_last (hm : Fin.last k ∈ P.deadAt dead (k+1))
    (A : PosRow P k →L[ℝ] DeadRow P dead k) (a : ℕ → ℝ) (u : PosRow P (k+1)) :
    zeroAppendMap P dead k hm A a u (Fintype.equivFin ↑(P.deadAt dead (k+1)) ⟨Fin.last k,hm⟩) =
      ∑ j ∈ P.same k, a j * picked (P.pos (k+1)) u j := by
  classical
  have hOld : (P.deadReplayCLM dead k) (A (P.positiveForgetCLM k u))
      (Fintype.equivFin ↑(P.deadAt dead (k+1)) ⟨Fin.last k,hm⟩) = 0 := by
    dsimp [Program.deadReplayCLM,selectedCoordinateCLM]
    simp [picked]
  simp [zeroAppendMap,ContinuousLinearMap.add_apply,ContinuousLinearMap.sum_apply,Finset.sum_apply,
    ContinuousLinearMap.smul_apply,zeroLastReadCLM_apply,hOld,smul_eq_mul]

/-- The appended frozen map uses the population regression coefficient. -/
lemma zeroAppendMap_surrogate (hm : Fin.last k ∈ P.deadAt dead (k+1)) :
    zeroAppendMap P dead k hm (P.surrogate dead k) (P.coef k) = P.surrogate dead (k+1) := by
  classical
  ext u i
  let a := (Fintype.equivFin ↑(P.deadAt dead (k+1))).symm i
  have hSur : (P.surrogate dead (k+1)) u i =
      ∑ j ∈ P.same a.val.val, P.coef a.val.val j * picked (P.pos (k+1)) u j := by
    have he := surrogate_picked_eq_sum P dead (k+1) u a.val a.property
    simpa [picked,a,a.val.isLt,a.property] using he
  rw [hSur]
  by_cases h : i = Fintype.equivFin ↑(P.deadAt dead (k+1)) ⟨Fin.last k,hm⟩
  · subst i
    simpa [a] using zeroAppendMap_last hm (P.surrogate dead k) (P.coef k) u
  · have ha : a.val.val < k := by
      by_contra! hn
      have he : a.val = Fin.last k := Fin.ext (by rw [Fin.val_last]; have := a.val.isLt; omega)
      exact h (by
        rw [← show (Fintype.equivFin ↑(P.deadAt dead (k+1))) a = i by simp [a]]
        congr
        exact Subtype.ext he)
    let j : Fin k := ⟨a.val.val,ha⟩
    have hj : j ∈ P.deadAt dead k := by
      simpa [Program.deadAt,Program.zeros,j] using a.property
    rw [zeroAppendMap_old hm _ _ _ _ h]
    change picked (P.deadAt dead k) (P.surrogate dead k (P.positiveForgetCLM k u)) j.val = _
    rw [surrogate_picked_eq_sum P dead k _ j hj]
    apply Finset.sum_congr rfl
    intro b hb
    rw [picked_positiveForget _ _ _ b ((TensorEngine.Programs.Measurable.mem_retained_iff.1 hb).1.trans ha)]

/-- The old operator error plus the scalar coefficient error controls the augmented map. -/
lemma zeroAppendMap_sub_norm_le (hm : Fin.last k ∈ P.deadAt dead (k+1))
    (A B : PosRow P k →L[ℝ] DeadRow P dead k) (a b : ℕ → ℝ) :
    ‖zeroAppendMap P dead k hm A a - zeroAppendMap P dead k hm B b‖ ≤
      ‖A-B‖ + ∑ j ∈ P.same k, |a j-b j| := by
  have he :
      zeroAppendMap P dead k hm A a - zeroAppendMap P dead k hm B b =
        (P.deadReplayCLM dead k).comp ((A-B).comp (P.positiveForgetCLM k)) +
          ∑ j ∈ P.same k, (a j-b j) • zeroLastReadCLM P dead k hm j := by
    ext u i
    simp only [zeroAppendMap,ContinuousLinearMap.sub_apply,ContinuousLinearMap.add_apply,
      ContinuousLinearMap.comp_apply,ContinuousLinearMap.sum_apply,Finset.sum_apply,
      ContinuousLinearMap.smul_apply,map_sub, Pi.add_apply,Pi.sub_apply,Pi.smul_apply,smul_eq_mul,
      sub_mul,Finset.sum_sub_distrib]
    ring
  rw [he]
  refine (norm_add_le _ _).trans (add_le_add (replay_comp_norm_le (A-B)) ((norm_sum_le _ _).trans ?_))
  apply Finset.sum_le_sum
  intro j _
  rw [norm_smul,Real.norm_eq_abs]
  exact (mul_le_mul_of_nonneg_left (norm_zeroLastReadCLM_le hm j) (abs_nonneg _)).trans_eq (mul_one _)

end TensorEngine.BorelFeedback
