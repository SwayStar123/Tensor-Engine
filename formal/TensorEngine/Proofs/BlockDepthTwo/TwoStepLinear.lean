/- A quantitative first-order output change for the genuine second SGD direction. -/
import TensorEngine.Proofs.BlockDepthTwo.TwoStepDerivative
import TensorEngine.Proofs.BlockDepthTwo.TwoStepLower

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

/-- The sum of all parameter pairs' output derivatives in their simultaneous SGD direction. -/
def globalFirstOrder (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) : ℝ :=
  ∑ l ∈ range L, c * localSlope a χ (A l) (B l) (netX c A B u l) (downstream c L A B v l)

/-- The denominator is a simultaneous-parameter Taylor derivative of the executed output. -/
theorem globalFirstOrder_hasDerivAt (c a χ : ℝ) (L : ℕ) (A B : ℕ → Mat n) (u v : Vec n) :
    HasDerivAt (fun t => netOut c L
      (matrixLine A (fun l => deltaA a χ (B l) (netX c A B u l) (downstream c L A B v l)) t)
      (matrixLine B (fun l => deltaB a χ (A l) (netX c A B u l) (downstream c L A B v l)) t) u v)
      (globalFirstOrder c a χ L A B u v) 0 :=
  netOut_sgdDirection_hasDerivAt c a χ L A B u v

/-- The true first-order output term of step two, evaluated at the executed first SGD matrices. -/
def secondSGDLinear (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ)
    (A B : ℕ → Mat n) (u v : Vec n) : ℝ :=
  let A₁ := sgdMatricesA c η L ℓ A B u v
  let B₁ := sgdMatricesB c η L ℓ A B u v
  globalFirstOrder c (η * c) (deriv ℓ (netOut c L A₁ B₁ u v)) L A₁ B₁ u v

/-- The second-step denominator differentiates the path of the actual coordinate-gradient update. -/
theorem secondSGDLinear_hasDerivAt (c η : ℝ) (L : ℕ) (ℓ : ℝ → ℝ)
    (A B : ℕ → Mat n) (u v : Vec n) (hℓ : Differentiable ℝ ℓ) :
    let A₁ := sgdMatricesA c η L ℓ A B u v
    let B₁ := sgdMatricesB c η L ℓ A B u v
    HasDerivAt (fun t => netOut c L
      (matrixLine A₁ (fun l i j => -(η * coordinateGradA c L ℓ A₁ B₁ u v l i j)) t)
      (matrixLine B₁ (fun l i j => -(η * coordinateGradB c L ℓ A₁ B₁ u v l i j)) t) u v)
      (secondSGDLinear c η L ℓ A B u v) 0 := by
  dsimp only
  exact netOut_actualSGDDirection_hasDerivAt c η L ℓ _ _ u v (hℓ _)

lemma globalFirstOrder_eq_descentMass (c a χ : ℝ) (L : ℕ)
    (A B : ℕ → Mat n) (u v : Vec n) :
    globalFirstOrder c a χ L A B u v =
      -(c * a * χ) * ∑ l ∈ range L,
        descentMass (A l) (B l) (netX c A B u l) (downstream c L A B v l) := by
  simp only [globalFirstOrder, localSlope_eq, mul_sum]
  apply sum_congr rfl
  intro l hl
  ring

/-- Correlation forces positive descent energy when both surrounding signals retain their norms. -/
lemma descentMass_lower_of_corr (A B : Mat n) (x d : Vec n)
    (hx : (3 / 4 : ℝ) ≤ Stab.ms x) (hd : (3 / 4 : ℝ) ≤ Stab.ms d) :
    (3 / 2 : ℝ) * |corr A B x d| ≤ descentMass A B x d := by
  have hc := abs_avg_le (mv A x) (mv (trans B) d)
  change |corr A B x d| ≤ nrm (mv A x) * nrm (mv (trans B) d) at hc
  have hs := sq_nonneg (nrm (mv A x) - nrm (mv (trans B) d))
  have hA := nrm_sq (mv A x)
  have hB := nrm_sq (mv (trans B) d)
  have h1 := mul_le_mul_of_nonneg_right hx (ms_nonneg' (mv (trans B) d))
  have h2 := mul_le_mul_of_nonneg_left hd (ms_nonneg' (mv A x))
  unfold descentMass
  nlinarith only [hc, hs, hA, hB, h1, h2]

lemma descentMass_upper {R : ℝ} (hR : 0 ≤ R) {A B : Mat n}
    (hA : Stab.OpNormLe A R) (hB : Stab.OpNormLe B R) (x d : Vec n)
    (hx : nrm x ≤ 2) (hd : nrm d ≤ 2) : descentMass A B x d ≤ 32 * R ^ 2 := by
  have hAx := DepthRay.nrm_mv_le hA x
  have hBd := DepthRay.nrm_mv_le (Stab.opNormLe_transpose hB) d
  rw [abs_of_nonneg hR] at hAx hBd
  change nrm (mv (trans B) d) ≤ R * nrm d at hBd
  have hx2 : Stab.ms x ≤ 4 := by rw [← nrm_sq]; nlinarith [nrm_nonneg x]
  have hd2 : Stab.ms d ≤ 4 := by rw [← nrm_sq]; nlinarith [nrm_nonneg d]
  have hAx2 : Stab.ms (mv A x) ≤ 4 * R ^ 2 := by
    rw [← nrm_sq]
    have h := hAx.trans (mul_le_mul_of_nonneg_left hx hR)
    nlinarith [nrm_nonneg (mv A x)]
  have hBd2 : Stab.ms (mv (trans B) d) ≤ 4 * R ^ 2 := by
    rw [← nrm_sq]
    have h := hBd.trans (mul_le_mul_of_nonneg_left hd hR)
    nlinarith [nrm_nonneg (mv (trans B) d)]
  have h1 := mul_le_mul hx2 hBd2 (ms_nonneg' _) (by norm_num : (0 : ℝ) ≤ 4)
  have h2 := mul_le_mul hAx2 hd2 (ms_nonneg' _) (by positivity : 0 ≤ 4 * R ^ 2)
  unfold descentMass
  nlinarith only [h1, h2]

/-- All first-order contributions have the same sign; the lower bound cannot cancel across layers. -/
theorem globalFirstOrder_bounds {c a R : ℝ} (hc : 0 ≤ c) (ha : 0 ≤ a) (hR : 0 ≤ R)
    (L : ℕ) (A B : ℕ → Mat n) (u : Vec n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hx : ∀ l < L, nrm (netX c A B u l) ≤ 2)
    (hd : ∀ l < L, nrm (downstream c L A B u l) ≤ 2)
    (hxm : ∀ l < L, (3 / 4 : ℝ) ≤ Stab.ms (netX c A B u l))
    (hdm : ∀ l < L, (3 / 4 : ℝ) ≤ Stab.ms (downstream c L A B u l))
    (hcorr : ∀ l < L, corr (A l) (B l) (netX c A B u l) (downstream c L A B u l) ≤ -a / 64) :
    (L : ℝ) * c * a ^ 2 * 3 / 128 ≤ |globalFirstOrder c a 1 L A B u u| ∧
      |globalFirstOrder c a 1 L A B u u| ≤ 32 * (L : ℝ) * c * a * R ^ 2 := by
  let m := fun l => descentMass (A l) (B l) (netX c A B u l) (downstream c L A B u l)
  have hm0 : 0 ≤ ∑ l ∈ range L, m l := sum_nonneg fun l _ => descentMass_nonneg _ _ _ _
  have hmlo : (L : ℝ) * (3 * a / 128) ≤ ∑ l ∈ range L, m l := by
    calc (L : ℝ) * (3 * a / 128) = ∑ _l ∈ range L, (3 * a / 128) := by simp
      _ ≤ _ := by
        apply sum_le_sum
        intro l hl
        have h := descentMass_lower_of_corr (A l) (B l) (netX c A B u l)
          (downstream c L A B u l) (hxm l (mem_range.mp hl)) (hdm l (mem_range.mp hl))
        have hcor := hcorr l (mem_range.mp hl)
        have hab := neg_le_abs (corr (A l) (B l) (netX c A B u l) (downstream c L A B u l))
        dsimp only [m]
        nlinarith only [h, hcor, hab]
  have hmhi : (∑ l ∈ range L, m l) ≤ (L : ℝ) * (32 * R ^ 2) := by
    calc _ ≤ ∑ _l ∈ range L, (32 * R ^ 2) := by
          apply sum_le_sum
          intro l hl
          exact descentMass_upper hR (hA l (mem_range.mp hl)) (hB l (mem_range.mp hl))
            _ _ (hx l (mem_range.mp hl)) (hd l (mem_range.mp hl))
      _ = _ := by simp
  have he : |globalFirstOrder c a 1 L A B u u| = c * a * ∑ l ∈ range L, m l := by
    rw [globalFirstOrder_eq_descentMass, mul_one, abs_mul, abs_neg,
      abs_of_nonneg (mul_nonneg hc ha), abs_of_nonneg hm0]
  rw [he]
  constructor
  · nlinarith only [mul_le_mul_of_nonneg_left hmlo (mul_nonneg hc ha)]
  · nlinarith only [mul_le_mul_of_nonneg_left hmhi (mul_nonneg hc ha)]

/-- Initialization events alone bound the true second-step linear term above and away from zero. -/
theorem secondSGDLinear_initial_event {c η a R δ r : ℝ} (hn : 0 < n)
    (hc : 0 ≤ c) (ha : 0 ≤ a) (hrate : η * c = a) (hR : 0 ≤ R)
    (hδ : 0 ≤ δ) (hδsmall : δ ≤ 1 / 8) (hr : 0 ≤ r)
    (L : ℕ) (A B : ℕ → Mat n) (u : Vec n)
    (hA : ∀ l < L, Stab.OpNormLe (A l) R) (hB : ∀ l < L, Stab.OpNormLe (B l) R)
    (hu : nrm u = 1)
    (hAu : ∀ l < L, 1 / 16 ≤ Stab.ms (mv (A l) u))
    (hBu : ∀ l < L, 1 / 16 ≤ Stab.ms (mv (trans (B l)) u))
    (hcorr : ∀ l < L, |corr (A l) (B l) u u| ≤ r)
    (hsmall : Real.exp (|c| * (R + 4 * a * R) ^ 2 * L) - 1 ≤ δ)
    (henergy : R ^ 2 * (2 * δ + δ ^ 2) ≤ 1 / 32)
    (herror : (1 + 16 * a ^ 2) * (r + R ^ 2 * (2 * δ + δ ^ 2)) +
      (R + 4 * a * R) ^ 2 * (8 * δ + 4 * δ ^ 2) ≤ a / 32) :
    (L : ℝ) * c * a ^ 2 * 3 / 128 ≤ |secondSGDLinear c η L id A B u u| ∧
      |secondSGDLinear c η L id A B u u| ≤ 32 * (L : ℝ) * c * a * (R + 4 * a * R) ^ 2 := by
  let S := R + 4 * a * R
  let A₁ := sgdMatricesA c η L id A B u u
  let B₁ := sgdMatricesB c η L id A B u u
  have hS : 0 ≤ S := by dsimp [S]; positivity
  have hsmallR : Real.exp (|c| * R ^ 2 * L) - 1 ≤ δ := by
    refine le_trans ?_ hsmall
    have hRS : R ≤ S := by dsimp [S]; nlinarith
    change Real.exp (|c| * R ^ 2 * L) - 1 ≤ Real.exp (|c| * S ^ 2 * L) - 1
    gcongr
  have hfirst := first_id_sgd_op_bounds hn ha hrate hR hδsmall L A B u hA hB hu hsmallR
  have hA₁ : ∀ l < L, Stab.OpNormLe (A₁ l) S := hfirst.1
  have hB₁ : ∀ l < L, Stab.OpNormLe (B₁ l) S := hfirst.2
  have hb := boundary_signal_bounds hS A₁ B₁ u L hA₁ hB₁ hu hsmall
  have hnear : ∀ z : Vec n, nrm (fun i => z i - u i) ≤ δ → nrm z ≤ 2 := by
    intro z hz
    have h := nrm_add_le u (fun i => z i - u i)
    simp only [add_sub_cancel, hu] at h
    linarith
  have hg := globalFirstOrder_bounds hc ha hS L A₁ B₁ u hA₁ hB₁
    (fun l hl => hnear _ (hb.1 l hl.le)) (fun l hl => hnear _ (hb.2 l hl))
    (fun l hl => ms_boundary_lower hδsmall u _ hu (hb.1 l hl.le))
    (fun l hl => ms_boundary_lower hδsmall u _ hu (hb.2 l hl))
    (fun l hl => learnedCorr_initial_event_le hn ha hrate hR hδ hδsmall hr L A B u
      hA hB hu hl (hAu l hl) (hBu l hl) (hcorr l hl) hsmall henergy herror)
  simpa only [secondSGDLinear, deriv_id, hrate] using hg

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.globalFirstOrder_bounds
#print axioms TensorEngine.BlockDepthTwo.globalFirstOrder_hasDerivAt
#print axioms TensorEngine.BlockDepthTwo.secondSGDLinear_hasDerivAt
#print axioms TensorEngine.BlockDepthTwo.secondSGDLinear_initial_event
