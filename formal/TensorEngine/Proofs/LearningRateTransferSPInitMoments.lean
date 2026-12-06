/- The Gaussian initialization moments in canonical SP coordinates. -/
import TensorEngine.Proofs.LearningRateTransferSPCubic
import TensorEngine.Proofs.LearningRateTransferSPMoments
import TensorEngine.Proofs.LearningRateTransferSPGaussian

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SP

open Programs Programs.GenX RatesGen

def initA {n : ℕ} (Ws : Idx 13 n → ℝ) : Fin n → Fin n → ℝ :=
  fun i j => blk Ws 0 i j / Real.sqrt n

def initU {n : ℕ} (Ws : Idx 13 n → ℝ) : Fin n → ℝ := gaussianColumn Ws 1

def initV {n : ℕ} (Ws : Idx 13 n → ℝ) : Fin n → ℝ :=
  fun i => gaussianColumn Ws 2 i / Real.sqrt n

lemma initU_eq_row {n : ℕ} (Ws : Idx 13 n → ℝ) (i : Fin n) :
    initU Ws i = tG lAct lDact (lDl 1) 1 1 Ws i (0 : Fin 12) := by
  have h := filterG_col lAct lDact (lDl 1) 1 (LinearFilter.sgd 1) (LinearFilter.sgd 1) (LinearFilter.sgd 1) Ws (by norm_num [tK, bsz] : 0 < tK 1) i
  simpa [initU, gaussianColumn, tMat, tTr, isW, posOf, stepOf, tPhi, filterPhi, bsz, tK] using h.symm

lemma initReadout_eq_row {n : ℕ} (Ws : Idx 13 n → ℝ) (i : Fin n) :
    gaussianColumn Ws 2 i = tG lAct lDact (lDl 1) 1 1 Ws i (1 : Fin 12) := by
  have h := filterG_col lAct lDact (lDl 1) 1 (LinearFilter.sgd 1) (LinearFilter.sgd 1) (LinearFilter.sgd 1) Ws (by norm_num [tK, bsz] : 1 < tK 1) i
  simpa [gaussianColumn, tMat, tTr, isW, posOf, stepOf, tPhi, filterPhi, bsz, tK] using h.symm

lemma init_forward_eq_row {n : ℕ} (Ws : Idx 13 n → ℝ) (i : Fin n) :
    forward (initA Ws) (initU Ws) i = tG lAct lDact (lDl 1) 1 1 Ws i (3 : Fin 12) := by
  have h := filterG_fIdx lAct lDact (lDl 1) 1 (LinearFilter.sgd 1) (LinearFilter.sgd 1) (LinearFilter.sgd 1) Ws (t := 0) (by omega) i
  simp only [h1F_zero, lAct] at h
  have hrow0 (j : Fin n) : tRw lAct lDact (lDl 1) 1 1 Ws j 0 = initU Ws j := by
    rw [initU_eq_row]
    rfl
  simp only [hrow0] at h
  change tG lAct lDact (lDl 1) 1 1 Ws i (3 : Fin 12) = _ at h
  rw [h]
  simp only [forward, initA, div_mul_eq_mul_div, ← Finset.sum_div, mul_one_div]
  rfl

lemma initV_norm_eq {n : ℕ} (Ws : Idx 13 n → ℝ) :
    normSq (initV Ws) = (∑ i, tG lAct lDact (lDl 1) 1 1 Ws i (1 : Fin 12) ^ 2) / n := by
  simp only [normSq, initV, div_pow, Real.sq_sqrt (Nat.cast_nonneg n),
    initReadout_eq_row, Finset.sum_div]

/-- The input norm has the prescribed SP initialization scale. -/
theorem initU_norm_cvp :
    CvP (fun n => matsLaw 13 n) (fun n Ws => normSq (initU Ws) / n) 1 := by
  convert row_sq_cvp 0 (by norm_num) using 1
  simp only [normSq, initU_eq_row]

/-- The canonical SP readout has asymptotic squared norm one. -/
theorem initV_norm_cvp :
    CvP (fun n => matsLaw 13 n) (fun _ Ws => normSq (initV Ws)) 1 := by
  convert row_sq_cvp 1 (by norm_num) using 1
  simp only [initV_norm_eq]

/-- The initialized hidden features have asymptotic mean square one. -/
theorem initA_norm_cvp :
    CvP (fun n => matsLaw 13 n) (fun n Ws => normSq (forward (initA Ws) (initU Ws)) / n) 1 := by
  convert row_sq_cvp 3 (by norm_num) using 1
  simp only [normSq, init_forward_eq_row]

lemma init_forward_eq_linear {n : ℕ} (Ws : Idx 13 n → ℝ) :
    forward (initA Ws) (initU Ws) = Ops.linear (1 / Real.sqrt n) (blk Ws 0) (gaussianColumn Ws 1) := by
  funext i
  simp only [forward, initA, initU, Ops.linear_apply, div_mul_eq_mul_div, ← Finset.sum_div, mul_one_div]

lemma init_norm_eq_meanSquare {n : ℕ} (Ws : Idx 13 n → ℝ) :
    normSq (forward (initA Ws) (initU Ws)) / n =
      Ops.meanSquare n (Ops.linear (1 / Real.sqrt n) (blk Ws 0) (gaussianColumn Ws 1)) := by
  rw [init_forward_eq_linear, Ops.meanSquare_eq]
  rfl

lemma init_output_eq {n : ℕ} (Ws : Idx 13 n → ℝ) :
    output (initA Ws) (initU Ws) (initV Ws) = gaussianInitOutput (gaussianArrays 0 1 2 Ws) := rfl

lemma init_output_scaled_sq_eq {n : ℕ} (Ws : Idx 13 n → ℝ) :
    output (initA Ws) (initU Ws) (initV Ws) ^ 2 / n =
      ((∑ i, tG lAct lDact (lDl 1) 1 1 Ws i (1 : Fin 12) *
        tG lAct lDact (lDl 1) 1 1 Ws i (3 : Fin 12)) / n) ^ 2 := by
  by_cases hn : n = 0
  · subst n
    simp
  have hnpos := Nat.pos_of_ne_zero hn
  rw [init_output_eq, gaussianInitOutput_eq hnpos]
  dsimp only [gaussianArrays]
  rw [← init_forward_eq_linear]
  simp only [initReadout_eq_row, init_forward_eq_row, div_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
  ring

/-- A vanishing scaled SP output square, needed for the small interpolation root. -/
theorem initOutput_sq_cvp :
    CvP (fun n => matsLaw 13 n)
      (fun n Ws => output (initA Ws) (initU Ws) (initV Ws) ^ 2 / n) 0 := by
  have h := initial_product_cvp.mul initial_product_cvp
  simpa only [mul_zero, ← pow_two, ← init_output_scaled_sq_eq, zero_pow (by decide : 2 ≠ 0)] using h

end TensorEngine.LearningRateTransfer.SP

#print axioms TensorEngine.LearningRateTransfer.SP.initU_norm_cvp
#print axioms TensorEngine.LearningRateTransfer.SP.initV_norm_cvp
#print axioms TensorEngine.LearningRateTransfer.SP.initA_norm_cvp

#print axioms TensorEngine.LearningRateTransfer.SP.initOutput_sq_cvp
