import TensorEngine.Proofs.VardimRate.BetaStar.ChainLimit
import TensorEngine.Proofs.VardimRate.BetaStar.SquareLimitCompare
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessValidity

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Variance-family matrix tags below the padded slot. -/
theorem variance_mat (c : C) (D p : ℕ) (T : ℝ) (terminal : Bool) (t : ℕ) (ht : t < D) :
    ((varianceWitness c D p T terminal).spec.mat t).val =
      if t < 2*(D/2)-1 then (t+1)/2 else t+1 := by
  simp only [varianceWitness,square]
  have h : (if t < 2*(D/2)-1 then (t+1)/2 else t+1) < D+1 := by split <;> omega
  simp only [dif_pos h]

/-- The two variance-readout slots use fresh matrices. -/
theorem variance_read_fresh (c : C) (D p : ℕ) (T : ℝ) (terminal : Bool) (t : ℕ)
    (ht : t < D) (hj : 2*(D/2)-1 ≤ t) :
    ∀ k < t, (varianceWitness c D p T terminal).spec.mat k ≠
      (varianceWitness c D p T terminal).spec.mat t := by
  intro k hk he
  have h := congrArg Fin.val he
  rw [variance_mat c D p T terminal k (hk.trans ht),variance_mat c D p T terminal t ht,
    if_neg (not_lt_of_ge hj)] at h
  split at h <;> omega

private theorem square_stage_input_unmasked (c : C) (S : Spec C)
    (hsrc : ∀ m, S.source m = c) (htgt : ∀ m, S.target m = c)
    (st : Stage) (k i : ℕ) (h : ℕ → ℝ) :
    st.input S k i h = S.σ i * S.φ i 0 (fun j : Fin i =>
      if hj : j.val < k then S.row st.coef h k ⟨j.val,hj⟩ else 0) := by
  have hI : S.inputClass i = c := by unfold Spec.inputClass; split <;> simp [hsrc,htgt]
  have hO (j : ℕ) : S.outputClass j = c := by unfold Spec.outputClass; split <;> simp [hsrc,htgt]
  simp only [Stage.input,Spec.rowInput,hI,hO,if_true]

/-- The normalized variance input has population variance one before the optional clipped step. -/
theorem variance_first_gain (c : C) (D p : ℕ) (hD : 2 ≤ D) (T : ℝ) (terminal : Bool)
    (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (hI : 0 < ∫ x, reluPow p T x^2 ∂chainLimitLaw c (2*(D/2)-1) p) :
    let S := (varianceWitness c D p T terminal).spec
    let j := 2*(D/2)-1
    (S.stage ρ j).expect j (fun h => (S.stage ρ j).input S j j h ^ 2) = 1 := by
  let j := 2*(D/2)-1
  have hj : 1 ≤ j := by
    unfold j
    omega
  have hjD : j < D := by
    unfold j
    omega
  have hjodd : j%2 ≠ 0 := by
    unfold j
    omega
  let S := (varianceWitness c D p T terminal).spec
  let g (x : ℝ) := reluPow p T x^2
  have hg : Continuous g := ((((continuous_id.sub continuous_const).max continuous_const).pow (p+1)).pow 2)
  let base := chain c j p g false id
  let V := base.spec
  let κ := (Real.sqrt (base.center (fun _ => 1)))⁻¹
  let i : Fin j := ⟨j-1,by omega⟩
  have hS₁ : ∀ m, S.source m = c := fun _ => rfl
  have hS₂ : ∀ m, S.target m = c := fun _ => rfl
  have hV₁ : ∀ m, V.source m = c := fun _ => rfl
  have hV₂ : ∀ m, V.target m = c := fun _ => rfl
  have hmat (t : ℕ) (ht : t < j) : (S.mat t).val = (V.mat t).val := by
    have heff : ¬(t=j-1 ∧ j%2=0) := fun h => hjodd h.2
    have hkey : (t+1)/2 < j+1 := by omega
    rw [variance_mat c D p T terminal t (ht.trans hjD),if_pos ht]
    simp only [V,base,chain,square,if_neg heff,dif_pos hkey]
  have htr (t : ℕ) (ht : t < j) : S.tr t = V.tr t := by
    have heff : ¬(t=j-1 ∧ j%2=0) := fun h => hjodd h.2
    change decide (t < j ∧ t%2 = 1) = decide ((if t = j-1 ∧ j%2 = 0 then t-1 else t)%2 = 1)
    simp only [ht,true_and,if_neg heff]
  have hφ (t : ℕ) (ht : t < j) (u : Fin t → ℝ) : S.σ t*S.φ t 0 u = V.σ t*V.φ t 0 u := by
    have heff : ¬(t=j-1 ∧ j%2=0) := fun h => hjodd h.2
    have ht' : t < 2*(D/2)-1 := ht
    simp only [S,V,base,varianceWitness,chain,square,if_pos ht,if_pos ht',if_pos (ht.trans hjD),if_neg heff]
  have hcmp := (square_prefix_compare c S V j hS₁ hS₂ hV₁ hV₂ hmat htr hφ).2
  have hPL : PLProgram V (j+1) (freezeConst (p+1) p (j+1) (fun _ => 0)) p :=
    (chain_regular c j p).freeze_pl (fun _ => 0)
  have hFull := chain_limit_readout c j p hj g id hg false (fun _ => 1) (fun _ => zero_lt_one)
  have hCenter : V.realLimit (T := j) (fun _ => 1) c (fun u => g (u i)) =
      base.center (fun _ => 1) := by
    have he : base.center (fun _ => 1) = V.realLimit (T := j+1) (fun _ => 1) c
        (fun u => g (u (Fin.castLE (Nat.le_succ j) i))) := by
      unfold Program.center Spec.classRowLimit
      have hF : V.freeze (V.alpha (fun _ => 1)) = V := rfl
      rw [hF]
      congr 1
      funext u
      have hi : j-1 < j+1 := i.isLt.trans (Nat.lt_succ_self _)
      simp only [base,chain,square,Bool.false_eq_true,if_false,readAt,dif_pos hi]
      exact congrArg g (Fin.append_right _ u (⟨j-1,hi⟩ : Fin (j+1)))
    rw [he,square_realLimit_prefix V _ hPL (fun _ => zero_lt_one) c (Nat.le_succ j) g hg i]
  have hI' : 0 < base.center (fun _ => 1) := by
    change 0 < (chain c j p g false id).center (fun _ => 1)
    rw [hFull]
    simpa only [if_false,Bool.false_eq_true,g] using hI
  let F (h : EuclideanSpace ℝ (Fin j)) := S.realRow ρ j c h i
  have hIn (h : EuclideanSpace ℝ (Fin j)) :
      (S.stage ρ j).input S j j (padHats h) = κ*reluPow p T (F h) := by
    have hk : j-1 < j := i.isLt
    have hcol : S.outputClass i = c := by unfold Spec.outputClass; split <;> rfl
    have hg (u : Fin j → ℝ) : S.σ j * S.φ j 0 u = κ * reluPow p T (u i) := by
      have hj' : ¬ j < 2*(D/2)-1 := lt_irrefl _
      have hj'' : j = 2*(D/2)-1 := rfl
      simp only [S,varianceWitness,square,one_mul,if_pos hjD,if_neg (show j ≠ 0 by omega),
        if_neg hj',if_pos hj'',readAt,dif_pos hk,κ,base,g]
      rfl
    rw [square_stage_input_unmasked c S hS₁ hS₂,hg]
    have he : F h = S.row (S.stage ρ j).coef (padHats h) j i := if_pos hcol
    rw [he,dif_pos i.isLt]
  have hlim : (∫ h, g (F h) ∂multivariateGaussian 0 ((S.stage ρ j).hatCov j)) =
      base.center (fun _ => 1) := by
    change S.realLimit ρ c (fun u : Fin j → ℝ => g (u i)) = _
    have hEq := square_stage_ratios c S hS₁ hS₂ ρ (hρ c).ne' j
    unfold Spec.realLimit Spec.realRow
    rw [hEq]
    exact (hcmp _).trans hCenter
  change (∫ h : EuclideanSpace ℝ (Fin j), ((S.stage ρ j).input S j j (padHats h))^2
    ∂multivariateGaussian 0 ((S.stage ρ j).hatCov j)) = 1
  simp_rw [hIn,mul_pow]
  rw [integral_const_mul]
  change κ^2*(∫ h, g (F h) ∂_) = _
  rw [hlim]
  unfold κ
  rw [inv_pow,Real.sq_sqrt hI'.le,inv_mul_cancel₀ hI'.ne']

/-- The even-depth limit has gain one; the odd-depth limit first clips a gain-one Gaussian. -/
theorem variance_center_formula (c : C) (D p : ℕ) (hD : 2 ≤ D) (T : ℝ) (terminal : Bool)
    (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (hI : 0 < ∫ x, reluPow p T x^2 ∂chainLimitLaw c (2*(D/2)-1) p) :
    (varianceWitness c D p T terminal).center ρ =
      gainMean 1 (if D%2=0 then 1 else gainMean 2 1) := by
  let P := varianceWitness c D p T terminal
  let S := P.spec
  let j := 2*(D/2)-1
  have hjD : j < D := by
    unfold j
    omega
  have hjpos : 0 < j := by
    unfold j
    omega
  have hin (k : ℕ) : S.inputClass k = c := by
    unfold Spec.inputClass
    split <;> rfl
  have hout (k : ℕ) : S.outputClass k = c := by
    unfold Spec.outputClass
    split <;> rfl
  have hρ1 (k : ℕ) : S.hatScale ρ k = 1 := by
    unfold Spec.hatScale
    rw [hin,show S.source (S.mat k) = c from rfl,div_self (hρ c).ne']
  have hfrozen (a : ℕ → ℝ) : S.freeze a = S := rfl
  obtain ⟨L,hL⟩ := (variance_program_valid c D p 0 hD T terminal).regularity
  have hPL : PLProgram S (D+1) (freezeConst L p (D+1) (fun _ => 0)) p := hL.freeze_pl (fun _ => 0)
  let i : Fin D := ⟨D-1,by omega⟩
  let i' : Fin (D+1) := ⟨D-1,by omega⟩
  have hcenter : P.center ρ = S.realLimit ρ c (fun u => absClip (u i')) := by
    unfold Program.center Spec.classRowLimit
    change (S.freeze (S.alpha ρ)).realLimit ρ c _ = _
    rw [hfrozen]
    cases ht : terminal
    · congr 1
      funext u
      have hi : D-1 < D+1 := i'.isLt
      simp only [P,varianceWitness,square,ht,if_false,Bool.false_eq_true,readAt,dif_pos hi]
      exact congrArg absClip (Fin.append_right _ u (⟨D-1,hi⟩ : Fin (D+1)))
    · have hh : S.alpha ρ D = S.realLimit ρ c (fun u => absClip (u i)) := by
        rw [Spec.alpha.eq_1,hfrozen]
        congr 1
        funext u
        simp only [S,P,varianceWitness,square,ht,Bool.true_and,decide_true,if_true,readAt,dif_pos i.isLt,
          absClip,dif_pos (show D-1 < D from i.isLt)] <;> rfl
      have hT : (S.realLimit ρ c fun u : Fin (D+1) → ℝ =>
          P.test (Fin.append (fun b : Fin (D+1) => S.alpha ρ b) u)) = S.alpha ρ D := by
        unfold Spec.realLimit
        simp only [P,varianceWitness,square,ht,if_true,Fin.append_left,Fin.val_last,id_eq,
          integral_const,probReal_univ,one_smul]
      change (S.realLimit ρ c fun u : Fin (D+1) → ℝ =>
        P.test (Fin.append (fun b : Fin (D+1) => S.alpha ρ b) u)) = _
      rw [hT,hh]
      exact (square_realLimit_prefix S ρ hPL hρ c (Nat.le_succ D) absClip absClip_continuous i).symm
  rw [hcenter]
  let Q (k : ℕ) := (S.stage ρ k).expect k (fun h => (S.stage ρ k).input S k k h^2)
  have hFirst : Q j = 1 := variance_first_gain c D p hD T terminal ρ hρ hI
  have hEmit (k : ℕ) (hk : k < D) (hk' : j ≤ k) (r : ℕ) {a : ℕ} (ha : k < a) (ha' : a ≤ D+1) :
      S.realLimit ρ c (fun u : Fin a → ℝ => absClip (u ⟨k,ha⟩)^r) = gainMean r (Q k) :=
    fresh_limit_gain c S ρ ha (variance_read_fresh c D p T terminal k hk hk') (hout k) (hρ1 k)
      (hPL.mono ha') hρ r
  by_cases he : D%2=0
  · have hj' : j = D-1 := by
      unfold j
      omega
    simp only [if_pos he]
    have h := hEmit j hjD le_rfl 1 (show j < D+1 by omega) le_rfl
    rw [hFirst] at h
    simpa only [pow_one,i',i,hj'] using h
  · have hej : j+1 = D-1 := by
      unfold j
      omega
    have hj' : j+1 < D := by omega
    have hNext : Q (j+1) = gainMean 2 1 := by
      have hRow (h : EuclideanSpace ℝ (Fin (j+1))) :
          (S.stage ρ (j+1)).input S (j+1) (j+1) (padHats h)^2 =
            absClip (S.realRow ρ (j+1) c h (Fin.last j))^2 := by
        have hGate (u : Fin (j+1) → ℝ) : S.σ (j+1) * S.φ (j+1) 0 u =
            clipUnit (u (Fin.last j)) := by
          have hn₁ : ¬ j+1 < 2*(D/2)-1 := by
            change ¬j+1 < j
            omega
          have hn₂ : j+1 ≠ 2*(D/2)-1 := by
            change j+1 ≠ j
            omega
          have hj'₀ : j+1-1 = j := by omega
          simp only [S,P,varianceWitness,square,one_mul,if_pos hj',if_neg (show j+1 ≠ 0 by omega),
            if_neg hn₁,if_neg hn₂,readAt,hj'₀,dif_pos (Nat.lt_succ_self j),clipUnit]
          rfl
        rw [square_stage_input_unmasked c S (fun _ => rfl) (fun _ => rfl),hGate]
        have hActual : S.realRow ρ (j+1) c h (Fin.last j) =
          S.row (S.stage ρ (j+1)).coef (padHats h) (j+1) (Fin.last j) := if_pos (hout _)
        rw [hActual,dif_pos (Fin.last j).isLt,← abs_clipUnit,sq_abs]
      change (∫ h : EuclideanSpace ℝ (Fin (j+1)),
        ((S.stage ρ (j+1)).input S (j+1) (j+1) (padHats h))^2
        ∂multivariateGaussian 0 ((S.stage ρ (j+1)).hatCov (j+1))) = _
      simp_rw [hRow]
      change S.realLimit ρ c (fun u : Fin (j+1) → ℝ => absClip (u (Fin.last j))^2) = _
      have h := hEmit j hjD le_rfl 2 (Nat.lt_succ_self j) (by omega : j+1 ≤ D+1)
      rw [hFirst] at h
      exact h
    simp only [if_neg he]
    have h := hEmit (j+1) hj' (Nat.le_succ j) 1 (show j+1 < D+1 by omega) le_rfl
    rw [hNext] at h
    simpa only [pow_one,i',i,hej] using h

end TensorEngine.VardimReal.BetaStar
