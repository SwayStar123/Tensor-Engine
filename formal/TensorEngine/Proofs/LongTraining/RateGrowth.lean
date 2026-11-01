/- Growth of the actual regularity certificate used by `netsor_mlp_t_steps_rate`. -/
import TensorEngine.Proofs.RatesGeneral.Defs

noncomputable section

namespace TensorEngine.RatesGen

/-- Even at unit coefficients, the first-layer certificate squares at every training step. -/
theorem tH1_unit_square {T : ℕ} (hT : 1 ≤ T) {Θ : ℝ} (hΘ : 0 ≤ Θ) (t : ℕ) :
    2 * (tH1 1 1 Θ T t).L ^ 2 ≤ (tH1 1 1 Θ T (t + 1)).L := by
  have hL : 0 ≤ (tH1 1 1 Θ T t).L := by
    induction t with
    | zero => norm_num [tH1, qCoord]
    | succ t ih => exact ih.trans (le_max_left _ _)
  have hT' : (1 : ℝ) ≤ T := by exact_mod_cast hT
  have hprod : (tH1 1 1 Θ T t).L ≤
      (T : ℝ) * ((Θ + 1) * (1 + 2 * (tH1 1 1 Θ T t).L)) := by
    have h1 : (tH1 1 1 Θ T t).L ≤ 1 + 2 * (tH1 1 1 Θ T t).L := by linarith
    have h2 : 1 + 2 * (tH1 1 1 Θ T t).L ≤
        (Θ + 1) * (1 + 2 * (tH1 1 1 Θ T t).L) := by nlinarith
    exact (h1.trans h2).trans (by nlinarith)
  apply le_trans _ (le_max_right _ _)
  simp only [qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord,
    abs_one, zero_add, pow_one, one_mul]
  nlinarith

/-- A double-exponential lower bound on the inherited training regularity constant. -/
theorem tH1_unit_double_exponential {T : ℕ} (hT : 1 ≤ T) {Θ : ℝ} (hΘ : 0 ≤ Θ) (t : ℕ) :
    (2 : ℝ) ^ (2 ^ t) ≤ 2 * (tH1 1 1 Θ T t).L := by
  induction t with
  | zero => norm_num [tH1, qCoord]
  | succ t ih =>
      have h := tH1_unit_square hT hΘ t
      have hn : 0 ≤ (tH1 1 1 Θ T t).L := by nlinarith [pow_pos (by norm_num : (0 : ℝ) < 2) (2 ^ t)]
      have hp : (2 : ℝ) ^ (2 ^ (t + 1)) = ((2 : ℝ) ^ (2 ^ t)) ^ 2 := by
        rw [pow_succ (2 : ℕ), pow_mul]
      rw [hp]
      nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 2) (2 ^ t)]

/-- The actual program-input certificate already contains the double exponential;
    this is a bound on the certificate, not on the network error. -/
theorem tPhiC_unit_double_exponential {T : ℕ} (hT : 1 ≤ T) {Θ : ℝ} (hΘ : 0 ≤ Θ) :
    (2 : ℝ) ^ (2 ^ (T + 1)) ≤ (tPhiC 1 1 Θ T).L := by
  have h := tH1_unit_double_exponential hT hΘ (T + 1)
  apply le_trans _ (le_max_right _ _)
  apply le_trans _ (le_max_left _ _)
  simp only [qLip, qComp, zero_add, pow_one, one_mul]
  linarith

#print axioms tH1_unit_square
#print axioms tH1_unit_double_exponential
#print axioms tPhiC_unit_double_exponential

end TensorEngine.RatesGen
