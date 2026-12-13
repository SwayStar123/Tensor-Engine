/- Layout facts of the program of `Construction.lean`: which instruction hosts what. -/
import TensorEngine.Proofs.NormAdam.Construction

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

variable {T : ℕ}

lemma isW_fI (t : ℕ) : IsW (fI t) := by unfold IsW fI; omega
lemma isW_bI (t : ℕ) : IsW (bI t) := by unfold IsW bI; omega
lemma aMat_fI (t : ℕ) : aMat T (fI t) = 0 := by
  unfold aMat
  rw [ite_eq_left (isW_fI t)]

lemma aMat_bI (t : ℕ) : aMat T (bI t) = 0 := by
  unfold aMat
  rw [ite_eq_left (isW_bI t)]

lemma aTr_fI (t : ℕ) : aTr (fI t) = false := by unfold aTr fI; simp; omega
lemma aTr_bI (t : ℕ) : aTr (bI t) = true := by unfold aTr bI; simp; omega
lemma muI_lt_K {t : ℕ} (h : t ≤ T) : muI t < K T := by unfold muI K; omega
lemma fI_lt_K {t : ℕ} (h : t ≤ T) : fI t < K T := by unfold fI K; omega
lemma oI_lt_K {t : ℕ} (h : t ≤ T) : oI t < K T := by unfold oI K; omega
lemma bI_lt_K {t : ℕ} (h : t < T) : bI t < K T := by unfold bI K; omega
lemma tauI_lt_K {t : ℕ} (h : t < T) : tauI t < K T := by unfold tauI K; omega

variable (c : Cfg) (t : ℕ) (u z : ℕ → ℝ)

lemma phiRow_fI : phiRow c (fI t) u z = x1 c u z t := by
  unfold phiRow fI
  rw [ite_eq_left (by omega)]
  congr 1
  omega

lemma phiRow_bI : phiRow c (bI t) u z = dd c u z t := by
  unfold phiRow bI
  rw [ite_eq_right (by omega), ite_eq_left (by omega)]
  congr 1
  omega

lemma psiRow_muI : psiRow c (muI t) u z = aa c u z t ^ 2 := by
  unfold psiRow muI
  rw [ite_eq_left (by omega), show (3 + 5 * t - 3) / 5 = t by omega]

lemma psiRow_oI : psiRow c (oI t) u z = vv c u z t * c.act (h2 c u z t) := by
  unfold psiRow oI
  rw [ite_eq_right (by omega), ite_eq_left (by omega), show (5 + 5 * t - 3) / 5 = t by omega]

lemma psiRow_tauI : psiRow c (tauI t) u z = gm c u z t * dx c u z t * aa c u z t := by
  unfold psiRow tauI
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), show (7 + 5 * t - 3) / 5 = t by omega]

end TensorEngine.Programs.NormAdamExec
