/- Exact Gaussian initialization of the executed MLP with nonzero constant features. -/
import TensorEngine.Proofs.Programs.General.X.MlpTExec
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

lemma readout_init_eq (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ}
    (Ws : Idx (tK T + 1) n → ℝ) (i : Fin n) :
    (tState act dact dl η T Ws 0).2.2 i =
      (∑ j, blk Ws ⟨2, by have := tK_ge T; omega⟩ i j) * (1 / Real.sqrt n) := by
  have hk : 1 < tK T := by have := tK_ge T; omega
  change tRw act dact dl η T Ws i 1 = _
  simp only [tRw, eg, dite_eq_left hk]
  rw [tG_col act dact dl η T Ws hk i, tMat_one]
  have ht : tTr T 1 = false := by simp [tTr]
  rw [ht]
  simp only [Bool.false_eq_true, ite_false, Ops.linear_apply, tPhi_lt_two _ _ _ _ _ (k := 1) (by norm_num), mul_one]

/-- Actual output at initialization, as a linear functional of the Gaussian matrices. -/
def initOutput (dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ}
    (Ws : Idx (tK T + 1) n → ℝ) : ℝ :=
  netOut (fun _ => 1) (tState (fun _ => 1) dact dl η T Ws 0).2.1
    (tState (fun _ => 1) dact dl η T Ws 0).1
    (tState (fun _ => 1) dact dl η T Ws 0).2.2 ![1, 0]

lemma initOutput_eq (dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ}
    (Ws : Idx (tK T + 1) n → ℝ) :
    initOutput dact dl η T Ws =
      ∑ k, Ws k * (if k.1 = (⟨2, by have := tK_ge T; omega⟩ : Fin (tK T + 1))
        then 1 / (Real.sqrt n * n) else 0) := by
  classical
  unfold initOutput
  rw [netOut_apply]
  simp only [mul_one, readout_init_eq]
  rw [Fintype.sum_prod_type]
  simp_rw [Fintype.sum_prod_type, mul_ite, mul_zero]
  rw [Finset.sum_eq_single (⟨2, by have := tK_ge T; omega⟩ : Fin (tK T + 1))
    (fun b _ hb => by simp [hb]) (by simp)]
  simp only [ite_true, blk]
  rw [← Finset.sum_mul]
  simp_rw [← Finset.sum_mul]
  simp only [one_div, mul_inv_rev]
  ring

lemma initOutput_coeff_sq (T : ℕ) {n : ℕ} (hn : 0 < n) :
    (∑ k : Idx (tK T + 1) n,
      (if k.1 = (⟨2, by have := tK_ge T; omega⟩ : Fin (tK T + 1))
        then 1 / (Real.sqrt n * n) else 0) ^ 2) = 1 / (n : ℝ) := by
  classical
  let w : Fin (tK T + 1) := ⟨2, by have := tK_ge T; omega⟩
  rw [Fintype.sum_prod_type]
  simp_rw [Fintype.sum_prod_type]
  simp only [ite_pow, zero_pow two_ne_zero]
  rw [Finset.sum_eq_single w (fun b _ hb => by simp [w] at hb; simp [hb]) (by simp)]
  simp only [w, ite_true, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  field_simp
  nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ n by positivity)]

/-- The finite-width executed output has variance exactly `1 / n`, at every horizon. -/
theorem initOutput_law (dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ} (hn : 0 < n) :
    (matsLaw (tK T + 1) n).map (initOutput dact dl η T) =
      gaussianReal 0 (1 / (n : ℝ)).toNNReal := by
  classical
  let w : Fin (tK T + 1) := ⟨2, by have := tK_ge T; omega⟩
  let c : Idx (tK T + 1) n → ℝ := fun k =>
    if k.1 = w then 1 / (Real.sqrt n * n) else 0
  have hfun : initOutput dact dl η T = fun Ws => ∑ k, Ws k * c k := by
    funext Ws
    exact initOutput_eq dact dl η T Ws
  have hc : ∑ k, c k ^ 2 = 1 / (n : ℝ) := initOutput_coeff_sq T hn
  rw [hfun, matsLaw, Programs.Stab.map_sum_gaussian, hc]

/-- An explicit, horizon-independent tail for the actual initialized network. -/
theorem initOutput_tail (dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ} (hn : 0 < n)
    {ε : ℝ} (hε : 0 < ε) :
    matsLaw (tK T + 1) n {Ws | ε ≤ |initOutput dact dl η T Ws|} ≤
      ENNReal.ofReal (1 / ((n : ℝ) * ε ^ 2)) := by
  have hmeas : Measurable (initOutput dact dl η T (n := n)) := by
    change Measurable fun Ws => initOutput dact dl η T Ws
    simp_rw [initOutput_eq]
    fun_prop
  have hset : MeasurableSet {x : ℝ | ε ≤ |x|} :=
    measurableSet_le measurable_const measurable_id.abs
  have hcheb := meas_ge_le_variance_div_sq
    (memLp_id_gaussianReal (μ := 0) (v := (1 / (n : ℝ)).toNNReal) (2 : NNReal)) hε
  simp only [variance_id_gaussianReal, id_eq, integral_id_gaussianReal, sub_zero] at hcheb
  rw [Real.coe_toNNReal (1 / (n : ℝ)) (by positivity), div_div] at hcheb
  calc
    matsLaw (tK T + 1) n {Ws | ε ≤ |initOutput dact dl η T Ws|} =
        ((matsLaw (tK T + 1) n).map (initOutput dact dl η T)) {x | ε ≤ |x|} :=
      (Measure.map_apply hmeas hset).symm
    _ = gaussianReal 0 (1 / (n : ℝ)).toNNReal {x | ε ≤ |x|} := by
      rw [initOutput_law dact dl η T hn]
    _ ≤ _ := hcheb

#print axioms initOutput_law
#print axioms initOutput_tail

end TensorEngine.LongTraining
