/- Gaussian row moments for the linear TrainWitness, used in the SP comparison. -/
import TensorEngine.Proofs.RatesGeneral.Train
import TensorEngine.Proofs.RatesGeneral.TrainWitness

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer.SP

open Programs Programs.GenX RatesGen Limits

private lemma linear_reg (Θ : ℝ) :
    PhiReg (Ph 1 1) (fun _ => tPhiC 1 1 Θ 1) Θ 12 ∧
      PhiReg (Ps 1 1) (fun _ => tPsiC 1 1 Θ 1) Θ 12 := by
  have ha : ∀ x y : ℝ, |lAct x - lAct y| ≤ 1 * |x - y| := by simp [lAct]
  have hd : ∀ x y : ℝ, |lDact x - lDact y| ≤ 1 * |x - y| := by simp [lDact]
  have hl : ∀ x y : ℝ, |lDl 1 x - lDl 1 y| ≤ 1 * |x - y| := by simp [lDl]
  exact (netsor_mlp_t_steps_rate (η := 1) (T := 1) (lam := 1) ha hd hl
    (by norm_num [lAct]) (by norm_num [lDact]) (by norm_num [lDl])).1 Θ

private theorem witness_test_cvp (f : (Fin 12 → ℝ) → ℝ) (L : ℝ) (p : ℕ)
    (hf : PseudoLipschitz f L p) (h0 : |f 0| ≤ L) :
    CvP (fun n => matsLaw 13 n)
      (fun n Ws => (∑ i, f (tG lAct lDact (lDl 1) 1 1 Ws i)) / n)
      (∫ ξ, f (zG Mt Tt (fun _ => 1) (Ph 1 1) 12 (Th 1 1 12) ξ) ∂stdPi 12) := by
  have hpiv := netsor_mlp_t_steps_rate_witness_pivotOK 1 1 (by norm_num) (by norm_num)
  have hb := (netsor_mlp_t_steps_rate_witness_hyps 1 1 (by norm_num) (by norm_num)).2.1
  norm_num at hpiv hb
  have h := (netsor_master_rate Mt Tt (fun _ => 1) (Ph 1 1) (Ps 1 1) 12
    (fun _ => tPhiC 1 1 3 1) (fun _ => tPsiC 1 1 3 1) 1 3
    (linear_reg 3).1 (linear_reg 3).2 (by norm_num) hpiv hb).1 f L p hf h0
  let R := rTest (fun _ => 1) (fun _ => tPhiC 1 1 3 1) (fun _ => tPsiC 1 1 3 1)
    1 3 (cMax (cls Mt Tt) 12) 12 L p
  refine CvP.of_le (fun ε n => ENNReal.ofReal (R.A / (n * ε ^ 2) + R.B / n))
    (fun ε hε => ?_) (fun ε hε => ?_)
  · have hA : Tendsto (fun n : ℕ => R.A / (n * ε ^ 2)) atTop (𝓝 0) := by
      convert tendsto_const_div_atTop_nhds_zero_nat (R.A / ε ^ 2) using 1
      funext n
      ring
    simpa using ENNReal.tendsto_ofReal (hA.add (tendsto_const_div_atTop_nhds_zero_nat R.B))
  · filter_upwards [eventually_ge_atTop 1] with n hn
    exact h n hn ε hε

lemma row_sq_cvp (j : Fin 12) (hj : (j : ℕ) ≠ 8) :
    CvP (fun n => matsLaw 13 n)
      (fun n Ws => (∑ i, tG lAct lDact (lDl 1) 1 1 Ws i j ^ 2) / n) 1 := by
  have hf : PseudoLipschitz (fun e : Fin 12 → ℝ => e j ^ 2) 2 1 := by
    simpa [pow_two, show (1 : ℝ) + 1 = 2 by norm_num] using Programs.PseudoLipschitz.mul' (pseudoLipschitz_coord j) (pseudoLipschitz_coord j)
  have h := witness_test_cvp (fun e => e j ^ 2) 2 1 hf (by norm_num)
  have hz (ξ : Fin 12 → ℝ) : zG Mt Tt (fun _ => 1) (Ph 1 1) 12 (Th 1 1 12) ξ j = ξ j := by
    have h := z_val (η := 1) (by norm_num : (1 : ℝ) ≠ 0)
      (good_th (η := 1) (by norm_num : (1 : ℝ) ≠ 0) 12 le_rfl) j.isLt j.isLt ξ
    by_cases h6 : j = 6
    · subst j
      simpa [eg, Zv] using h
    · have hj6 : (j : ℕ) ≠ 6 := fun he => h6 (Fin.ext he)
      simpa [eg, j.isLt, Zv, hj, hj6] using h
  have hi : (∫ ξ, zG Mt Tt (fun _ => 1) (Ph 1 1) 12 (Th 1 1 12) ξ j ^ 2 ∂stdPi 12) = 1 := by
    simp_rw [hz, pow_two]
    simpa using integral_coord_mul 12 j j
  exact h.congr_lim hi

/-- The initialized μP output is the average product of the two initial independent rows. -/
theorem initial_product_cvp :
    CvP (fun n => matsLaw 13 n)
      (fun n Ws => (∑ i, tG lAct lDact (lDl 1) 1 1 Ws i (1 : Fin 12) *
        tG lAct lDact (lDl 1) 1 1 Ws i (3 : Fin 12)) / n) 0 := by
  have hf : PseudoLipschitz (fun e : Fin 12 → ℝ => e 1 * e 3) 2 1 := by
    simpa [show (1 : ℝ) + 1 = 2 by norm_num] using Programs.PseudoLipschitz.mul'
      (pseudoLipschitz_coord (1 : Fin 12)) (pseudoLipschitz_coord (3 : Fin 12))
  have h := witness_test_cvp (fun e => e 1 * e 3) 2 1 hf (by norm_num)
  have hz1 (ξ : Fin 12 → ℝ) : zG Mt Tt (fun _ => 1) (Ph 1 1) 12 (Th 1 1 12) ξ 1 = ξ 1 := by
    simpa [eg] using z_first (good_th (η := 1) (by norm_num : (1 : ℝ) ≠ 0) 12 le_rfl)
      (by norm_num : 1 < 12) (by norm_num) (by norm_num) (by norm_num) ξ
  have hz3 (ξ : Fin 12 → ℝ) : zG Mt Tt (fun _ => 1) (Ph 1 1) 12 (Th 1 1 12) ξ 3 = ξ 3 := by
    simpa [eg] using z_first (good_th (η := 1) (by norm_num : (1 : ℝ) ≠ 0) 12 le_rfl)
      (by norm_num : 3 < 12) (by norm_num) (by norm_num) (by norm_num) ξ
  apply h.congr_lim
  simp_rw [hz1, hz3]
  norm_num [integral_coord_mul]

end TensorEngine.LearningRateTransfer.SP

#print axioms TensorEngine.LearningRateTransfer.SP.row_sq_cvp

#print axioms TensorEngine.LearningRateTransfer.SP.initial_product_cvp
