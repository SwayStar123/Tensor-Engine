/- Quantitative links from training regularity constants to the actual Gaussian training budget. -/
import TensorEngine.Proofs.LongTraining.RateHorizon
import TensorEngine.Proofs.LongTraining.BudgetMonotone
import Mathlib.Data.Nat.Log

noncomputable section

namespace TensorEngine.RatesGen

lemma four_le_gm (m q : ℕ) : (4 : ℝ) ≤ gm m q := by
  have hp : (1 : ℝ) ≤ ((m : ℝ) + 1) ^ (q + 1) := one_le_pow₀ (by linarith [Nat.cast_nonneg (α := ℝ) m])
  have hf : (1 : ℝ) ≤ q.factorial := by exact_mod_cast Nat.factorial_pos q
  unfold gm
  nlinarith [mul_nonneg (sub_nonneg.mpr hp) (sub_nonneg.mpr hf)]

/-- The moment tail coefficient dominates the regularity constant of its moment input. -/
theorem rMom_A_ge_moment (σ : ℕ → ℝ) (cφ cψ : ℕ → QC) (lam Θ : ℝ) (cm K : ℕ)
    (hψ : 1 ≤ (cψ K).L) : (cψ K).L ≤ (rMom σ cφ cψ lam Θ cm K).A := by
  have hS := qSt_L_nonneg σ cφ Θ cm K
  have hpow : 1 ≤ (1 + 2 * (qSt σ cφ Θ cm K).L) ^ max ((cψ K).p + 1) (cψ K).g :=
    one_le_pow₀ (by linarith)
  have hQ : (cψ K).L ≤ (qMom σ cφ Θ cm cψ K).L := by
    unfold qMom qCompQ
    nlinarith
  have hR := (rPar_nonneg σ cφ cψ lam Θ cm K).1
  have hG := four_le_gm K (2 * (qMom σ cφ Θ cm cψ K).g)
  have hn : 0 ≤ 4 * (qMom σ cφ Θ cm cψ K).L ^ 2 *
      (2 ^ (qMom σ cφ Θ cm cψ K).p * gm K (qMom σ cφ Θ cm cψ K).p + 1) ^ 2 *
      (rPar σ cφ cψ lam Θ cm K).A := by positivity
  apply le_trans _ (le_max_right _ _)
  change (cψ K).L ≤ (rLLN K (qMom σ cφ Θ cm cψ K) (rPar σ cφ cψ lam Θ cm K)).A
  simp only [rLLN]
  nlinarith [sq_nonneg ((qMom σ cφ Θ cm cψ K).L - 1),
    mul_nonneg (sq_nonneg (qMom σ cφ Θ cm cψ K).L) (sub_nonneg.mpr hG)]

lemma one_le_tH1_L (κ η Θ : ℝ) (T t : ℕ) : 1 ≤ (tH1 κ η Θ T t).L := by
  induction t with
  | zero => rfl
  | succ t ih => exact ih.trans (le_max_left _ _)

lemma one_le_tH2_L (κ η Θ : ℝ) (T t : ℕ) : 1 ≤ (tH2 κ η Θ T t).L := by
  induction t with
  | zero => rfl
  | succ t ih => exact ih.trans (le_max_left _ _)

lemma one_le_qLip_L {κ : ℝ} {x : QC} (hκ : 1 ≤ κ) (hx : 0 ≤ x.L) :
    1 ≤ (qLip κ x).L := by
  simp only [qLip, qComp, zero_add, pow_one]
  nlinarith

lemma one_le_tV_L {κ Θ : ℝ} (hκ : 1 ≤ κ) (hΘ : 0 ≤ Θ) (η : ℝ) (T : ℕ)
    {x : QC} (hx : 0 ≤ x.L) : 1 ≤ (tV κ η Θ T x).L := by
  have ha := one_le_qLip_L hκ hx
  have hb := one_le_qLip_L (x := qPar Θ) hκ (by simp only [qPar]; linarith)
  simp only [tV, qAdd, qCoord, qSmul, qSum, qMul]
  have : 0 ≤ |η| * ((T : ℝ) * (2 * (qLip κ (qPar Θ)).L * (qLip κ x).L)) := by positivity
  linarith

lemma one_le_tD2_L {κ Θ : ℝ} (hκ : 1 ≤ κ) (hΘ : 0 ≤ Θ) (η : ℝ) (T : ℕ) :
    1 ≤ (tD2 κ η Θ T).L := by
  have ha := one_le_qLip_L (x := qPar Θ) hκ (by simp only [qPar]; linarith)
  have hH := one_le_tH2_L κ η Θ T T
  have hv := one_le_tV_L hκ hΘ η T (show 0 ≤ (tH2 κ η Θ T T).L by linarith)
  have hb : 1 ≤ (qBdd κ (tH2 κ η Θ T T)).L := by
    simp only [qBdd]
    nlinarith
  have hab : 1 ≤ (qLip κ (qPar Θ)).L * (tV κ η Θ T (tH2 κ η Θ T T)).L :=
    by nlinarith [mul_nonneg (sub_nonneg.mpr ha) (sub_nonneg.mpr hv)]
  have habc : 1 ≤ ((qLip κ (qPar Θ)).L * (tV κ η Θ T (tH2 κ η Θ T T)).L) *
      (qBdd κ (tH2 κ η Θ T T)).L := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hab) (sub_nonneg.mpr hb)]
  simp only [tD2, qMul]
  nlinarith

/-- With κ≥1, the training moment certificate dominates the program-input certificate. -/
theorem tPhiC_L_le_tPsiC_L {κ Θ : ℝ} (hκ : 1 ≤ κ) (hΘ : 0 ≤ Θ) (η : ℝ) (T : ℕ) :
    (tPhiC κ η Θ T).L ≤ (tPsiC κ η Θ T).L := by
  have ha := one_le_qLip_L hκ (show 0 ≤ (tH1 κ η Θ T (T + 1)).L from
    zero_le_one.trans (one_le_tH1_L κ η Θ T (T + 1)))
  have hd := one_le_tD2_L hκ hΘ η T
  have hleft : 2 * (qLip κ (tH1 κ η Θ T (T + 1))).L ^ 2 ≤ (tPsiC κ η Θ T).L := by
    simpa only [tPsiC, qMax, qMul, pow_two, mul_assoc] using
      (le_max_left (2 * (qLip κ (tH1 κ η Θ T (T + 1))).L * (qLip κ (tH1 κ η Θ T (T + 1))).L)
        ((qMax (qMul (tV κ η Θ T (tH2 κ η Θ T T)) (qLip κ (tH2 κ η Θ T T)))
          (qMul (tD2 κ η Θ T) (tD2 κ η Θ T))).L))
  have hright : 2 * (tD2 κ η Θ T).L ^ 2 ≤ (tPsiC κ η Θ T).L := by
    exact (by simp only [qMul]; ring : 2 * (tD2 κ η Θ T).L ^ 2 =
      (qMul (tD2 κ η Θ T) (tD2 κ η Θ T)).L).trans_le
      ((le_max_right _ _).trans (le_max_right _ _))
  change max 1 (max (qLip κ (tH1 κ η Θ T (T + 1))).L (tD2 κ η Θ T).L) ≤ _
  apply max_le
  · nlinarith
  · apply max_le <;> nlinarith

theorem training_rMom_A_ge_tPhiC {κ Θ : ℝ} (hκ : 1 ≤ κ) (hΘ : 0 ≤ Θ)
    (η lam : ℝ) (T cm K : ℕ) :
    (tPhiC κ η Θ T).L ≤
      (rMom (fun _ => 1) (fun _ => tPhiC κ η Θ T) (fun _ => tPsiC κ η Θ T) lam Θ cm K).A := by
  have hphi : 1 ≤ (tPhiC κ η Θ T).L := le_max_left _ _
  have h := tPhiC_L_le_tPsiC_L hκ hΘ η T
  exact h.trans (rMom_A_ge_moment (fun _ => 1) (fun _ => tPhiC κ η Θ T)
    (fun _ => tPsiC κ η Θ T) lam Θ cm K (hphi.trans h))

#print axioms training_rMom_A_ge_tPhiC

end TensorEngine.RatesGen

namespace TensorEngine.LongTraining

open RatesGen

/-- The training coefficient actually used by the Gaussian width budget dominates its input regularity. -/
theorem trainingRate_A_ge_tPhiC {κ : ℝ} (hκ : 1 ≤ κ) (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) :
    let lam := trainingPivotFloor act dact dl η T
    let cm := cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T)
    let Θ := thBd (fun _ => 1) (fun Θ _ => tPhiC κ η Θ T) (fun Θ _ => tPsiC κ η Θ T) lam cm (Programs.GenX.tK T)
    (tPhiC κ η Θ T).L ≤ (trainingRate act dact dl κ η T).A := by
  exact training_rMom_A_ge_tPhiC hκ (thBd_nonneg _ _ _ _ _ _) _ _ _ _ _

#print axioms trainingRate_A_ge_tPhiC

/-- The actual width budget dominates its terminal moment coefficient. -/
theorem trainingWidthBudget_ge_A (act dact dl : ℝ → ℝ) (κ η : ℝ) (T : ℕ) :
    (trainingRate act dact dl κ η T).A ≤ trainingWidthBudget act dact dl κ η T := by
  have hs : 1 ≤ ((T : ℝ) + 1) ^ 2 := by nlinarith [Nat.cast_nonneg (α := ℝ) T]
  have hA := abs_nonneg (trainingRate act dact dl κ η T).A
  have hB := abs_nonneg (trainingRate act dact dl κ η T).B
  have hV : |(trainingRate act dact dl κ η T).A| ≤
      trainingVarianceBudget act dact dl κ η T := by
    unfold trainingVarianceBudget
    nlinarith
  have hV0 : 0 ≤ trainingVarianceBudget act dact dl κ η T := hA.trans hV
  calc
    _ ≤ |(trainingRate act dact dl κ η T).A| := le_abs_self _
    _ ≤ trainingVarianceBudget act dact dl κ η T := hV
    _ ≤ ((T : ℝ) + 1) ^ 2 * trainingVarianceBudget act dact dl κ η T := by nlinarith
    _ ≤ ⌈((T : ℝ) + 1) ^ 2 * trainingVarianceBudget act dact dl κ η T⌉₊ := Nat.le_ceil _
    _ ≤ trainingWidthBudget act dact dl κ η T := by
      unfold trainingWidthBudget
      push_cast
      linarith

/-- A double-exponential lower bound on the very budget used for κ=2 and constant η=1.
It is independent of the pivot floor because all its additional contributions are nonnegative. -/
theorem trainingWidthBudget_two_one_lower (act dact dl : ℝ → ℝ) {T : ℕ} (hT : 1 ≤ T) :
    2 ^ (2 ^ (T + 1)) ≤ trainingWidthBudget act dact dl 2 1 T := by
  have h := trainingRate_A_ge_tPhiC (by norm_num : (1 : ℝ) ≤ 2) act dact dl 1 T
  dsimp only at h
  have hh := tPhiC_two_double_exponential hT
    (thBd_nonneg (fun _ => 1) (fun Θ _ => tPhiC 2 1 Θ T)
      (fun Θ _ => tPsiC 2 1 Θ T) (trainingPivotFloor act dact dl 1 T)
      (cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T))
      (Programs.GenX.tK T))
  have hfinal := hh.trans (h.trans (trainingWidthBudget_ge_A act dact dl 2 1 T))
  exact_mod_cast hfinal

/-- The same actual-budget bound holds at any constant learning rate once T η² ≥ 1. -/
theorem trainingWidthBudget_fixed_rate_lower (act dact dl : ℝ → ℝ) {κ η : ℝ} {T : ℕ}
    (hκ : 1 ≤ κ) (hTη : 1 ≤ (T : ℝ) * η ^ 2) :
    2 ^ (2 ^ (T + 1)) ≤ trainingWidthBudget act dact dl κ η T := by
  have h := trainingRate_A_ge_tPhiC hκ act dact dl η T
  dsimp only at h
  have hh := tPhiC_fixed_rate_double_exponential hκ hTη
    (thBd_nonneg (fun _ => 1) (fun Θ _ => tPhiC κ η Θ T)
      (fun Θ _ => tPsiC κ η Θ T) (trainingPivotFloor act dact dl η T)
      (cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T))
      (Programs.GenX.tK T))
  exact_mod_cast hh.trans (h.trans (trainingWidthBudget_ge_A act dact dl κ η T))

/-- At every width certifying horizon zero, the actual κ=2,η=1 horizon is at most
the iterated base-two logarithm of the width. This is an upper bound on the
certificate's horizon, not an instability statement about the network. -/
theorem trainingHorizon_two_one_upper (act dact dl : ℝ → ℝ) {n : ℕ}
    (hn : trainingWidthBudget act dact dl 2 1 0 ≤ n) :
    trainingHorizon act dact dl 2 (fun _ => 1) n ≤ Nat.log 2 (Nat.log 2 n) := by
  let H := trainingHorizon act dact dl 2 (fun _ => 1) n
  by_cases hH : H = 0
  · change H ≤ _
    simp [hH]
  · have hH1 : 1 ≤ H := Nat.one_le_iff_ne_zero.mpr hH
    have hB : trainingWidthBudget act dact dl 2 1 H ≤ n := by
      exact Nat.findGreatest_spec (P := fun T => trainingWidthBudget act dact dl 2 1 T ≤ n)
        (Nat.zero_le n) hn
    have hlarge := (trainingWidthBudget_two_one_lower act dact dl hH1).trans hB
    have hlog := Nat.le_log_of_pow_le (by decide : 1 < 2) hlarge
    have hloglog := Nat.le_log_of_pow_le (by decide : 1 < 2) hlog
    exact (Nat.le_succ H).trans hloglog

/-- Explicit upper bound on the actual horizon at any nonzero constant learning rate.
The cutoff ceil(η⁻²) is independent of width; the growing term is log₂(log₂ n). -/
theorem trainingHorizon_fixed_rate_upper (act dact dl : ℝ → ℝ) {κ η : ℝ}
    (hκ : 1 ≤ κ) (hη : η ≠ 0) {n : ℕ}
    (hn : trainingWidthBudget act dact dl κ η 0 ≤ n) :
    trainingHorizon act dact dl κ (fun _ => η) n ≤
      max ⌈(η ^ 2)⁻¹⌉₊ (Nat.log 2 (Nat.log 2 n)) := by
  let H := trainingHorizon act dact dl κ (fun _ => η) n
  by_cases hH : H ≤ ⌈(η ^ 2)⁻¹⌉₊
  · exact hH.trans (le_max_left _ _)
  · have hsq : η ^ 2 ≠ 0 := pow_ne_zero 2 hη
    have hrecip : (η ^ 2)⁻¹ ≤ (H : ℝ) := by
      refine (Nat.le_ceil _).trans ?_
      exact_mod_cast (Nat.le_of_lt (Nat.lt_of_not_ge hH))
    have hTη : 1 ≤ (H : ℝ) * η ^ 2 := by
      calc
        1 = (η ^ 2)⁻¹ * η ^ 2 := (inv_mul_cancel₀ hsq).symm
        _ ≤ (H : ℝ) * η ^ 2 := mul_le_mul_of_nonneg_right hrecip (sq_nonneg η)
    have hB : trainingWidthBudget act dact dl κ η H ≤ n := by
      exact Nat.findGreatest_spec (P := fun T => trainingWidthBudget act dact dl κ η T ≤ n)
        (Nat.zero_le n) hn
    have hlarge := (trainingWidthBudget_fixed_rate_lower act dact dl hκ hTη).trans hB
    have hlog := Nat.le_log_of_pow_le (by decide : 1 < 2) hlarge
    have hloglog := Nat.le_log_of_pow_le (by decide : 1 < 2) hlog
    exact ((Nat.le_succ H).trans hloglog).trans (le_max_right _ _)

#print axioms trainingWidthBudget_two_one_lower
#print axioms trainingHorizon_two_one_upper
#print axioms trainingWidthBudget_fixed_rate_lower
#print axioms trainingHorizon_fixed_rate_upper

end TensorEngine.LongTraining
