/- Genuine local Taylor diagnostics after the first complete SGD step. -/
import TensorEngine.Proofs.BlockDepthTwo.TwoStepLower

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Finset Programs Programs.ResNet

variable {n : ℕ}

/-- A learned correlation forces a positive genuine Taylor ratio under an upper operator bound. -/
theorem localLazyRatio_lower_of_corr {a R q : ℝ} (ha : 0 < a) (hR : 0 < R) (hq : 0 < q)
    (A B : Mat n) (x d : Vec n) (hA : Stab.OpNormLe A R) (hB : Stab.OpNormLe B R)
    (hx : 0 < Stab.ms x) (hd : 0 < Stab.ms d) (hcorr : q ≤ |corr A B x d|) :
    localSlope a 1 A B x d ≠ 0 ∧ a * q / (2 * R ^ 2) ≤ localLazyRatio a 1 A B x d := by
  have hy : 0 < Stab.ms (mv A x) := by
    by_contra hy
    have hz : Stab.ms (mv A x) = 0 := le_antisymm (not_lt.mp hy) (ms_nonneg' _)
    have hnz : nrm (mv A x) = 0 := by simp only [nrm, hz, Real.sqrt_zero]
    have h := abs_avg_le (mv A x) (mv (trans B) d)
    change |corr A B x d| ≤ _ at h
    rw [hnz, zero_mul] at h
    linarith
  have hm := descentMass_pos A B x d hy hd
  refine ⟨localSlope_ne_zero a 1 A B x d ha.ne' one_ne_zero hy hd, ?_⟩
  have hAx : Stab.ms (mv A x) ≤ R ^ 2 * Stab.ms x := by
    have h := DepthRay.nrm_mv_le hA x
    rw [abs_of_pos hR] at h
    have hh := (sq_le_sq₀ (nrm_nonneg _) (mul_nonneg hR.le (nrm_nonneg _))).mpr h
    simpa only [mul_pow, nrm_sq] using hh
  have hBd : Stab.ms (mv (trans B) d) ≤ R ^ 2 * Stab.ms d := by
    have h := DepthRay.nrm_mv_le (Stab.opNormLe_transpose hB) d
    rw [abs_of_pos hR] at h
    have hh := (sq_le_sq₀ (nrm_nonneg _) (mul_nonneg hR.le (nrm_nonneg _))).mpr h
    change nrm (mv (trans B) d) ^ 2 ≤ (R * nrm d) ^ 2 at hh
    simpa only [mul_pow, nrm_sq] using hh
  have hmass : descentMass A B x d ≤ 2 * R ^ 2 * Stab.ms x * Stab.ms d := by
    unfold descentMass
    have h1 := mul_le_mul_of_nonneg_left hBd hx.le
    have h2 := mul_le_mul_of_nonneg_right hAx hd.le
    nlinarith only [h1, h2]
  rw [localLazyRatio_eq a 1 A B x d ha.ne' one_ne_zero, mul_one, abs_of_pos ha]
  apply (div_le_div_iff₀ (by positivity : 0 < 2 * R ^ 2) hm).mpr
  have h1 := mul_le_mul_of_nonneg_left hmass (mul_pos ha hq).le
  have h2 := mul_le_mul_of_nonneg_left hcorr
    (show 0 ≤ 2 * a * R ^ 2 * Stab.ms x * Stab.ms d by positivity)
  nlinarith only [h1, h2]

/-- Every block has a nonzero true output derivative and a positive Taylor ratio at the second SGD step. -/
theorem secondStep_localLazyRatio_initial_event {c η a R δ r : ℝ} (hn : 0 < n)
    (hc : c ≠ 0) (ha : 0 < a) (hrate : η * c = a) (hR : 0 < R)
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
    let A₁ := sgdMatricesA c η L id A B u u
    let B₁ := sgdMatricesB c η L id A B u u
    ∀ l < L,
      let x := netX c A₁ B₁ u l
      let d := downstream c L A₁ B₁ u l
      HasDerivAt (fun t => netOut c L (vary A₁ l (deltaA a 1 (B₁ l) x d) t)
        (vary B₁ l (deltaB a 1 (A₁ l) x d) t) u u)
        (c * localSlope a 1 (A₁ l) (B₁ l) x d) 0 ∧
      c * localSlope a 1 (A₁ l) (B₁ l) x d ≠ 0 ∧
      a ^ 2 / (128 * (R + 4 * a * R) ^ 2) ≤ localLazyRatio a 1 (A₁ l) (B₁ l) x d := by
  dsimp only
  let S := R + 4 * a * R
  let A₁ := sgdMatricesA c η L id A B u u
  let B₁ := sgdMatricesB c η L id A B u u
  have hS : 0 < S := by dsimp [S]; positivity
  have hRS : R ≤ S := by dsimp [S]; nlinarith
  have hsmallR : Real.exp (|c| * R ^ 2 * L) - 1 ≤ δ := by
    apply le_trans _ hsmall
    gcongr
  have hfirst := first_id_sgd_op_bounds hn ha.le hrate hR.le hδsmall L A B u hA hB hu hsmallR
  have hA₁ : ∀ l < L, Stab.OpNormLe (A₁ l) S := hfirst.1
  have hB₁ : ∀ l < L, Stab.OpNormLe (B₁ l) S := hfirst.2
  have hb := boundary_signal_bounds hS.le A₁ B₁ u L hA₁ hB₁ hu hsmall
  intro l hl
  let x := netX c A₁ B₁ u l
  let d := downstream c L A₁ B₁ u l
  have hxm : (3 / 4 : ℝ) ≤ Stab.ms x := ms_boundary_lower hδsmall u x hu (hb.1 l hl.le)
  have hdm : (3 / 4 : ℝ) ≤ Stab.ms d := ms_boundary_lower hδsmall u d hu (hb.2 l hl)
  have hsign := learnedCorr_initial_event_le hn ha.le hrate hR.le hδ hδsmall hr L A B u
    hA hB hu hl (hAu l hl) (hBu l hl) (hcorr l hl) hsmall henergy herror
  change corr (A₁ l) (B₁ l) x d ≤ -a / 64 at hsign
  have hcorr₁ : a / 64 ≤ |corr (A₁ l) (B₁ l) x d| := by
    linarith [neg_le_abs (corr (A₁ l) (B₁ l) x d)]
  have hratio := localLazyRatio_lower_of_corr ha hS (by positivity : 0 < a / 64)
    (A₁ l) (B₁ l) x d (hA₁ l hl) (hB₁ l hl) (by linarith) (by linarith) hcorr₁
  refine ⟨netOut_localStep_hasDerivAt c a 1 L A₁ B₁ u u hl, mul_ne_zero hc hratio.1, ?_⟩
  change a ^ 2 / (128 * S ^ 2) ≤ localLazyRatio a 1 (A₁ l) (B₁ l) x d
  have he : a ^ 2 / (128 * S ^ 2) = a * (a / 64) / (2 * S ^ 2) := by ring_nf
  rw [he]
  exact hratio.2

#print axioms secondStep_localLazyRatio_initial_event

#print axioms localLazyRatio_lower_of_corr

end TensorEngine.BlockDepthTwo
