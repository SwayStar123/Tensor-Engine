/- Lower growth of the actual training certificate's parameter envelope. -/
import TensorEngine.Proofs.LongTraining.BudgetEnvelope
import TensorEngine.Proofs.LongTraining.BudgetRegularityUpper

noncomputable section

namespace TensorEngine.RatesGen

lemma qNewD_const_L_lower {Θ : ℝ} {c x : QC} (hΘ : 0 ≤ Θ) (hc : 1 ≤ c.L) (hx : 0 ≤ x.L)
    (cm k : ℕ) :
    Θ + 1 ≤ (qNewD (fun _ => 1) (fun _ => c) Θ cm k x).L ∧
      x.L ^ max (c.p + 1) c.g ≤ (qNewD (fun _ => 1) (fun _ => c) Θ cm k x).L := by
  have hb : 1 ≤ 1 + 2 * x.L := by linarith
  have hp : 1 ≤ (1 + 2 * x.L) ^ max (c.p + 1) c.g := one_le_pow₀ hb
  have hi : 1 ≤ c.L * (1 + 2 * x.L) ^ max (c.p + 1) c.g := one_le_mul_of_one_le_of_one_le hc hp
  have hpow : x.L ^ max (c.p + 1) c.g ≤ c.L * (1 + 2 * x.L) ^ max (c.p + 1) c.g := by
    have hmono : x.L ^ max (c.p + 1) c.g ≤ (1 + 2 * x.L) ^ max (c.p + 1) c.g :=
      pow_le_pow_left₀ hx (by linarith) _
    exact hmono.trans (le_mul_of_one_le_left (by positivity) hc)
  have hs : 0 ≤ ((min k cm : ℕ) : ℝ) * (2 * (Θ + 1) * x.L) := by positivity
  dsimp only [qNewD, qMul, qPar, qAdd, qSum]
  rw [qInp_one_const]
  dsimp only [qCompQ]
  constructor <;> nlinarith [mul_nonneg hΘ (show 0 ≤ c.L * (1 + 2 * x.L) ^ max (c.p + 1) c.g by linarith)]

/-- A fixed certificate of input degree d-1 makes the row constant grow by powers d. -/
theorem qSt_const_power_lower {Θ : ℝ} {c : QC} (hΘ : 0 ≤ Θ) (hc : 1 ≤ c.L) (cm k : ℕ) :
    (Θ + 1) ^ ((max (c.p + 1) c.g) ^ k) ≤
      (qSt (fun _ => 1) (fun _ => c) Θ cm (k + 1)).L := by
  induction k with
  | zero =>
      have h := (qNewD_const_L_lower hΘ hc (show 0 ≤ (⟨0, 0, 0⟩ : QC).L by rfl) cm 0).1
      simpa only [pow_zero, pow_one, qSt, qMax] using h.trans ((le_max_right _ _).trans (le_max_right _ _))
  | succ k ih =>
      have hx := qSt_L_nonneg (fun _ => 1) (fun _ => c) Θ cm (k + 1)
      have hstep := (qNewD_const_L_lower hΘ hc hx cm (k + 1)).2
      have hpow := pow_le_pow_left₀ (pow_nonneg (by linarith : 0 ≤ Θ + 1) _) ih (max (c.p + 1) c.g)
      rw [← pow_mul, ← pow_succ] at hpow
      exact hpow.trans (hstep.trans ((le_max_right _ _).trans (le_max_right _ _)))

lemma qMom_const_power_lower {Θ : ℝ} {cφ cψ : QC} (hΘ : 0 ≤ Θ)
    (hφ : 1 ≤ cφ.L) (hψ : 1 ≤ cψ.L)
    (hdeg : max (cφ.p + 1) cφ.g ≤ max (cψ.p + 1) cψ.g) (cm k : ℕ) :
    (Θ + 1) ^ ((max (cφ.p + 1) cφ.g) ^ (k + 1)) ≤
      (qMom (fun _ => 1) (fun _ => cφ) Θ cm (fun _ => cψ) (k + 1)).L := by
  have hx := qSt_L_nonneg (fun _ => 1) (fun _ => cφ) Θ cm (k + 1)
  have hbase : (qSt (fun _ => 1) (fun _ => cφ) Θ cm (k + 1)).L ≤
      1 + 2 * (qSt (fun _ => 1) (fun _ => cφ) Θ cm (k + 1)).L := by linarith
  have h1 := qSt_const_power_lower hΘ hφ cm k
  have h2 := pow_le_pow_left₀ (pow_nonneg (by linarith : 0 ≤ Θ + 1) _) (h1.trans hbase) (max (cφ.p + 1) cφ.g)
  rw [← pow_mul, ← pow_succ] at h2
  have h3 := pow_le_pow_right₀ (by linarith : 1 ≤ 1 + 2 * (qSt (fun _ => 1) (fun _ => cφ) Θ cm (k + 1)).L) hdeg
  exact (h2.trans h3).trans (le_mul_of_one_le_left (by positivity) hψ)

lemma tPsiC_two_L_two_le (η : ℝ) {Θ : ℝ} (_hΘ : 0 ≤ Θ) (T : ℕ) : 2 ≤ (tPsiC 2 η Θ T).L := by
  have h := one_le_qLip_L (by norm_num : (1 : ℝ) ≤ 2)
    (zero_le_one.trans (tH1_L_one_le 2 η Θ T (T + 1)))
  have hsq : 2 ≤ 2 * (qLip 2 (tH1 2 η Θ T (T + 1))).L * (qLip 2 (tH1 2 η Θ T (T + 1))).L := by nlinarith
  exact hsq.trans (le_max_left _ _)

/-- The exact parameter-bound recursion used by the κ=2 Gaussian training rate. -/
def trainingThetaBound (η lam : ℝ) (T cm : ℕ) (k : ℕ) : ℝ :=
  thBd (fun _ => 1) (fun Θ _ => tPhiC 2 η Θ T) (fun Θ _ => tPsiC 2 η Θ T) lam cm k

lemma trainingThetaBound_nonneg (η lam : ℝ) (T cm k : ℕ) : 0 ≤ trainingThetaBound η lam T cm k :=
  thBd_nonneg _ _ _ _ _ _

lemma trainingThetaBound_one_lower (η lam : ℝ) (T cm : ℕ) : 2 ≤ trainingThetaBound η lam T cm 1 := by
  have hψ := tPsiC_two_L_two_le η (by norm_num : (0 : ℝ) ≤ 0) T
  have hgm := four_le_gm 0 0
  change 2 ≤ max 0 (max lam⁻¹ (max _ (max _ _)))
  apply le_trans _ (le_max_right _ _)
  apply le_trans _ (le_max_right _ _)
  apply le_trans _ (le_max_right _ _)
  apply le_trans _ (le_max_right _ _)
  simp only [iBd, qMom, qCompQ, qSt, thBd, mul_zero, zero_mul, add_zero, one_pow, mul_one]
  nlinarith

/-- Each positive stage raises the preceding parameter envelope to a horizon-dependent power. -/
theorem trainingThetaBound_step_lower (η lam : ℝ) (T cm k : ℕ) :
    (trainingThetaBound η lam T cm (k + 1)) ^ ((T + 2) ^ (k + 1)) ≤
      trainingThetaBound η lam T cm (k + 2) := by
  let Θ := trainingThetaBound η lam T cm (k + 1)
  have hΘ : 0 ≤ Θ := trainingThetaBound_nonneg _ _ _ _ _
  have hφ : 1 ≤ (tPhiC 2 η Θ T).L := le_max_left _ _
  have hψ : 1 ≤ (tPsiC 2 η Θ T).L := (by norm_num : (1 : ℝ) ≤ 2).trans (tPsiC_two_L_two_le η hΘ T)
  have hdφ : max ((tPhiC 2 η Θ T).p + 1) (tPhiC 2 η Θ T).g = T + 2 := by
    rw [(tPhiC_degrees _ _ _ _).1, (tPhiC_degrees _ _ _ _).2]
    omega
  have hdψ : max ((tPsiC 2 η Θ T).p + 1) (tPsiC 2 η Θ T).g = T + 3 := by
    rw [(tPsiC_degrees _ _ _ _).1, (tPsiC_degrees _ _ _ _).2]
    omega
  have hm := qMom_const_power_lower hΘ hφ hψ (by rw [hdφ, hdψ]; omega) cm k
  rw [hdφ] at hm
  have hgm := four_le_gm (k + 1)
    (qMom (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm (fun _ => tPsiC 2 η Θ T) (k + 1)).g
  have hm0 : 0 ≤ (qMom (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm
      (fun _ => tPsiC 2 η Θ T) (k + 1)).L := (pow_nonneg (by linarith : 0 ≤ Θ + 1) _).trans hm
  have hmul : (qMom (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm (fun _ => tPsiC 2 η Θ T) (k + 1)).L ≤
      iBd (k + 1) (qMom (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm (fun _ => tPsiC 2 η Θ T) (k + 1)) := by
    dsimp only [iBd]
    nlinarith
  have hbound : iBd (k + 1) (qMom (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm
      (fun _ => tPsiC 2 η Θ T) (k + 1)) ≤ trainingThetaBound η lam T cm (k + 2) :=
    (le_max_right _ _).trans ((le_max_right _ _).trans ((le_max_right _ _).trans (le_max_right _ _)))
  exact (pow_le_pow_left₀ hΘ (by linarith : Θ ≤ Θ + 1) _).trans (hm.trans (hmul.trans hbound))

lemma triangular_succ (k : ℕ) : (k + 1) * (k + 2) / 2 = k * (k + 1) / 2 + (k + 1) := by
  have heq : (k + 1) * (k + 2) = k * (k + 1) + 2 * (k + 1) := by ring
  rw [heq, Nat.add_mul_div_left]
  norm_num

/-- The actual parameter certificate has a double exponential with a quadratic stage exponent.
This is a lower bound on a proof certificate, not an instability statement about network outputs. -/
theorem trainingThetaBound_double_exponential (η lam : ℝ) (T cm k : ℕ) :
    (2 : ℝ) ^ ((T + 2) ^ (k * (k + 1) / 2)) ≤ trainingThetaBound η lam T cm (k + 1) := by
  induction k with
  | zero => simpa using trainingThetaBound_one_lower η lam T cm
  | succ k ih =>
      have hs := trainingThetaBound_step_lower η lam T cm k
      have hpow := pow_le_pow_left₀ (pow_nonneg (by norm_num : (0 : ℝ) ≤ 2) _) ih ((T + 2) ^ (k + 1))
      rw [← pow_mul, ← pow_add] at hpow
      rw [triangular_succ]
      exact hpow.trans hs

/-- The input regularity certificate directly dominates the parameter envelope fed into it. -/
theorem tPhiC_L_ge_theta (η : ℝ) {Θ : ℝ} (hΘ : 0 ≤ Θ) (T : ℕ) :
    Θ + 1 ≤ (tPhiC 2 η Θ T).L := by
  have ha : Θ + 1 ≤ (qLip 2 (qPar Θ)).L := by
    simp only [qLip, qComp, qPar, zero_add, pow_one]
    linarith
  have ha0 : 0 ≤ (qLip 2 (qPar Θ)).L := (by linarith : 0 ≤ Θ + 1).trans ha
  have hv := one_le_tV_L (by norm_num : (1 : ℝ) ≤ 2) hΘ η T
    (zero_le_one.trans (tH2_L_one_le 2 η Θ T T))
  have hb : 1 ≤ (qBdd 2 (tH2 2 η Θ T T)).L := by
    simp only [qBdd]
    linarith [tH2_L_one_le 2 η Θ T T]
  have hav : (qLip 2 (qPar Θ)).L ≤
      (qLip 2 (qPar Θ)).L * (tV 2 η Θ T (tH2 2 η Θ T T)).L := le_mul_of_one_le_right ha0 hv
  have hav0 : 0 ≤ (qLip 2 (qPar Θ)).L * (tV 2 η Θ T (tH2 2 η Θ T T)).L := ha0.trans hav
  have havb := le_mul_of_one_le_right hav0 hb
  have hd : Θ + 1 ≤ (tD2 2 η Θ T).L := by
    dsimp only [tD2, qMul]
    nlinarith
  exact hd.trans ((le_max_right _ _).trans (le_max_right _ _))

#print axioms trainingThetaBound_step_lower
#print axioms trainingThetaBound_double_exponential

end TensorEngine.RatesGen

namespace TensorEngine.LongTraining

open RatesGen

/-- The actual width budget dominates the exact parameter-bound recursion at its final stage. -/
theorem trainingWidthBudget_ge_theta (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) :
    trainingThetaBound η (trainingPivotFloor act dact dl η T) T
      (cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T))
      (Programs.GenX.tK T) ≤ trainingWidthBudget act dact dl 2 η T := by
  have h := trainingRate_A_ge_tPhiC (by norm_num : (1 : ℝ) ≤ 2) act dact dl η T
  dsimp only at h
  have hΘ := trainingThetaBound_nonneg η (trainingPivotFloor act dact dl η T) T
    (cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T))
    (Programs.GenX.tK T)
  exact (le_add_of_nonneg_right (by norm_num : (0 : ℝ) ≤ 1)).trans
    ((tPhiC_L_ge_theta η hΘ T).trans (h.trans (trainingWidthBudget_ge_A act dact dl 2 η T)))

/-- A lower bound on the actual κ=2 budget, at any constant learning rate.
With K = 2 + (2T+3)(T+1), its double-logarithm is at least order T⁴ log T. -/
theorem trainingWidthBudget_parameter_lower (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) :
    2 ^ ((T + 2) ^ (((Programs.GenX.tK T - 1) * Programs.GenX.tK T) / 2)) ≤
      trainingWidthBudget act dact dl 2 η T := by
  have hK : 1 ≤ Programs.GenX.tK T := by unfold Programs.GenX.tK; omega
  have h := trainingThetaBound_double_exponential η (trainingPivotFloor act dact dl η T) T
    (cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T))
    (Programs.GenX.tK T - 1)
  rw [Nat.sub_add_cancel hK] at h
  have hfinal := h.trans (trainingWidthBudget_ge_theta act dact dl η T)
  exact_mod_cast hfinal

/-- Exact logarithmic constraint on the actual constant-rate certified horizon. -/
theorem trainingHorizon_parameter_log_bound (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ}
    (hn : trainingWidthBudget act dact dl 2 η 0 ≤ n) :
    let H := trainingHorizon act dact dl 2 (fun _ => η) n
    ((Programs.GenX.tK H - 1) * Programs.GenX.tK H / 2) * Nat.log 2 (H + 2) ≤
      Nat.log 2 (Nat.log 2 n) := by
  let H := trainingHorizon act dact dl 2 (fun _ => η) n
  let E := (Programs.GenX.tK H - 1) * Programs.GenX.tK H / 2
  have hB : trainingWidthBudget act dact dl 2 η H ≤ n :=
    Nat.findGreatest_spec (P := fun T => trainingWidthBudget act dact dl 2 η T ≤ n) (Nat.zero_le n) hn
  have hlarge := (trainingWidthBudget_parameter_lower act dact dl η H).trans hB
  have hlog : (H + 2) ^ E ≤ Nat.log 2 n := Nat.le_log_of_pow_le (by decide : 1 < 2) hlarge
  have hbase := Nat.pow_log_le_self 2 (show H + 2 ≠ 0 by omega)
  have hpow : 2 ^ (Nat.log 2 (H + 2) * E) ≤ (H + 2) ^ E := by
    rw [pow_mul]
    gcongr
  have hloglog := Nat.le_log_of_pow_le (by decide : 1 < 2) (hpow.trans hlog)
  change E * Nat.log 2 (H + 2) ≤ Nat.log 2 (Nat.log 2 n)
  simpa only [Nat.mul_comm] using hloglog

lemma training_stages_triangular_ge_fourth (T : ℕ) :
    T ^ 4 ≤ (Programs.GenX.tK T - 1) * Programs.GenX.tK T / 2 := by
  have heq : Programs.GenX.tK T - 1 = 1 + (2 * T + 3) * (T + 1) := by
    unfold Programs.GenX.tK Programs.GenX.bsz
    omega
  rw [heq]
  apply (Nat.le_div_iff_mul_le (by decide : 0 < 2)).mpr
  unfold Programs.GenX.tK Programs.GenX.bsz
  nlinarith [Nat.zero_le (T ^ 3), Nat.zero_le (T ^ 4)]

/-- The actual certificate horizon satisfies H⁴ log₂(H+2) ≤ log₂ log₂ n. -/
theorem trainingHorizon_fourth_log_bound (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ}
    (hn : trainingWidthBudget act dact dl 2 η 0 ≤ n) :
    let H := trainingHorizon act dact dl 2 (fun _ => η) n
    H ^ 4 * Nat.log 2 (H + 2) ≤ Nat.log 2 (Nat.log 2 n) := by
  let H := trainingHorizon act dact dl 2 (fun _ => η) n
  exact (Nat.mul_le_mul_right (Nat.log 2 (H + 2)) (training_stages_triangular_ge_fourth H)).trans
    (trainingHorizon_parameter_log_bound act dact dl η hn)

#print axioms trainingHorizon_parameter_log_bound
#print axioms trainingHorizon_fourth_log_bound
#print axioms trainingWidthBudget_ge_theta
#print axioms trainingWidthBudget_parameter_lower

end TensorEngine.LongTraining
