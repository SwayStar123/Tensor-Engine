/- Monotonicity of the training certificates in their declared regularity data. -/
import TensorEngine.Proofs.RatesGeneral.RegQ
import TensorEngine.Proofs.LongTraining.RateGrowth

noncomputable section

namespace TensorEngine.RatesGen

lemma tH1_L_one_le (κ η Θ : ℝ) (T t : ℕ) : 1 ≤ (tH1 κ η Θ T t).L := by
  induction t with
  | zero => exact le_rfl
  | succ t ih => exact ih.trans (le_max_left _ _)

lemma tH2_L_one_le (κ η Θ : ℝ) (T t : ℕ) : 1 ≤ (tH2 κ η Θ T t).L := by
  induction t with
  | zero => exact le_rfl
  | succ t ih => exact ih.trans (le_max_left _ _)

/-- The training horizon and coefficients can all be enlarged in the first-layer certificate. -/
theorem tH1_mono {κ κ' η η' Θ Θ' : ℝ} {T T' : ℕ}
    (hκ0 : 0 ≤ κ) (hκ : κ ≤ κ') (hη : |η| ≤ |η'|)
    (hΘ0 : 0 ≤ Θ) (hΘ : Θ ≤ Θ') (hT : T ≤ T') (t : ℕ) :
    tH1 κ η Θ T t ≤ tH1 κ' η' Θ' T' t := by
  induction t with
  | zero => exact ⟨le_rfl, le_rfl, le_rfl⟩
  | succ t ih =>
      have hx0 : 0 ≤ (tH1 κ η Θ T t).L := (by norm_num : (0 : ℝ) ≤ 1).trans (tH1_L_one_le _ _ _ _ _)
      have hκ0' := hκ0.trans hκ
      have hΘ0' := hΘ0.trans hΘ
      have hx0' : 0 ≤ (tH1 κ' η' Θ' T' t).L := hx0.trans ih.1
      have hT' : (T : ℝ) ≤ T' := by exact_mod_cast hT
      obtain ⟨hx, hp, hg⟩ := ih
      rw [tH1, tH1]
      refine ⟨?_, ?_, ?_⟩
      · dsimp only [qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
        gcongr
      · dsimp only [qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
        gcongr
      · dsimp only [qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
        gcongr

lemma tV_mono {κ κ' η η' Θ Θ' : ℝ} {T T' : ℕ} {x x' : QC}
    (hκ0 : 0 ≤ κ) (hκ : κ ≤ κ') (hη : |η| ≤ |η'|)
    (hΘ0 : 0 ≤ Θ) (hΘ : Θ ≤ Θ') (hT : T ≤ T')
    (hx0 : 0 ≤ x.L) (hx : x ≤ x') : tV κ η Θ T x ≤ tV κ' η' Θ' T' x' := by
  have hκ0' := hκ0.trans hκ
  have hΘ0' := hΘ0.trans hΘ
  have hx0' := hx0.trans hx.1
  have hT' : (T : ℝ) ≤ T' := by exact_mod_cast hT
  obtain ⟨hx, hp, hg⟩ := hx
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
    gcongr
  · dsimp only [tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
    gcongr
  · dsimp only [tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
    gcongr

theorem tH2_mono {κ κ' η η' Θ Θ' : ℝ} {T T' : ℕ}
    (hκ0 : 0 ≤ κ) (hκ : κ ≤ κ') (hη : |η| ≤ |η'|)
    (hΘ0 : 0 ≤ Θ) (hΘ : Θ ≤ Θ') (hT : T ≤ T') (t : ℕ) :
    tH2 κ η Θ T t ≤ tH2 κ' η' Θ' T' t := by
  induction t with
  | zero => exact ⟨le_rfl, le_rfl, le_rfl⟩
  | succ t ih =>
      have hx0 : 0 ≤ (tH2 κ η Θ T t).L := (by norm_num : (0 : ℝ) ≤ 1).trans (tH2_L_one_le _ _ _ _ _)
      have hκ0' := hκ0.trans hκ
      have hΘ0' := hΘ0.trans hΘ
      have hx0' : 0 ≤ (tH2 κ' η' Θ' T' t).L := hx0.trans ih.1
      have hT' : (T : ℝ) ≤ T' := by exact_mod_cast hT
      obtain ⟨hx, hp, hg⟩ := ih
      rw [tH2, tH2]
      refine ⟨?_, ?_, ?_⟩
      · dsimp only [tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
        gcongr
      · dsimp only [tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
        gcongr
      · dsimp only [tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
        gcongr

lemma tH1_mono_time (κ η Θ : ℝ) (T : ℕ) {t s : ℕ} (h : t ≤ s) :
    tH1 κ η Θ T t ≤ tH1 κ η Θ T s := by
  induction s, h using Nat.le_induction with
  | base => exact ⟨le_rfl, le_rfl, le_rfl⟩
  | succ s hs ih => exact QC.le_trans ih (le_qMax_left _ _)

lemma tH2_mono_time (κ η Θ : ℝ) (T : ℕ) {t s : ℕ} (h : t ≤ s) :
    tH2 κ η Θ T t ≤ tH2 κ η Θ T s := by
  induction s, h using Nat.le_induction with
  | base => exact ⟨le_rfl, le_rfl, le_rfl⟩
  | succ s hs ih => exact QC.le_trans ih (le_qMax_left _ _)

lemma tD2_mono {κ κ' η η' Θ Θ' : ℝ} {T T' : ℕ}
    (hκ0 : 0 ≤ κ) (hκ : κ ≤ κ') (hη : |η| ≤ |η'|)
    (hΘ0 : 0 ≤ Θ) (hΘ : Θ ≤ Θ') (hT : T ≤ T') :
    tD2 κ η Θ T ≤ tD2 κ' η' Θ' T' := by
  have hx := QC.le_trans (tH2_mono hκ0 hκ hη hΘ0 hΘ hT T) (tH2_mono_time κ' η' Θ' T' hT)
  have hx0 : 0 ≤ (tH2 κ η Θ T T).L := (by norm_num : (0 : ℝ) ≤ 1).trans (tH2_L_one_le _ _ _ _ _)
  have hκ0' := hκ0.trans hκ
  have hΘ0' := hΘ0.trans hΘ
  have hx0' := hx0.trans hx.1
  have hT' : (T : ℝ) ≤ T' := by exact_mod_cast hT
  obtain ⟨hx, hp, hg⟩ := hx
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [tD2, tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
    gcongr
  · dsimp only [tD2, tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
    gcongr
  · dsimp only [tD2, tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
    gcongr

/-- Componentwise monotonicity for the exact input certificate used by the training rate. -/
theorem tPhiC_mono {κ κ' η η' Θ Θ' : ℝ} {T T' : ℕ}
    (hκ0 : 0 ≤ κ) (hκ : κ ≤ κ') (hη : |η| ≤ |η'|)
    (hΘ0 : 0 ≤ Θ) (hΘ : Θ ≤ Θ') (hT : T ≤ T') :
    tPhiC κ η Θ T ≤ tPhiC κ' η' Θ' T' := by
  have hx := QC.le_trans (tH1_mono hκ0 hκ hη hΘ0 hΘ hT (T + 1))
    (tH1_mono_time κ' η' Θ' T' (Nat.add_le_add_right hT 1))
  have hd := tD2_mono hκ0 hκ hη hΘ0 hΘ hT
  have hx0 : 0 ≤ (tH1 κ η Θ T (T + 1)).L :=
    (by norm_num : (0 : ℝ) ≤ 1).trans (tH1_L_one_le _ _ _ _ _)
  have hκ0' := hκ0.trans hκ
  have hx0' := hx0.trans hx.1
  obtain ⟨hx, hp, hg⟩ := hx
  obtain ⟨hdL, hdp, hdg⟩ := hd
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [tPhiC, qMax, qLip, qComp]
    gcongr
  · dsimp only [tPhiC, qMax, qLip, qComp]
    gcongr
  · dsimp only [tPhiC, qMax, qLip, qComp]
    gcongr

/-- Componentwise monotonicity for the exact moment certificate used by the training rate. -/
theorem tPsiC_mono {κ κ' η η' Θ Θ' : ℝ} {T T' : ℕ}
    (hκ0 : 0 ≤ κ) (hκ : κ ≤ κ') (hη : |η| ≤ |η'|)
    (hΘ0 : 0 ≤ Θ) (hΘ : Θ ≤ Θ') (hT : T ≤ T') :
    tPsiC κ η Θ T ≤ tPsiC κ' η' Θ' T' := by
  have hx := QC.le_trans (tH1_mono hκ0 hκ hη hΘ0 hΘ hT (T + 1))
    (tH1_mono_time κ' η' Θ' T' (Nat.add_le_add_right hT 1))
  have hy := QC.le_trans (tH2_mono hκ0 hκ hη hΘ0 hΘ hT T)
    (tH2_mono_time κ' η' Θ' T' hT)
  have hx0 : 0 ≤ (tH1 κ η Θ T (T + 1)).L :=
    (by norm_num : (0 : ℝ) ≤ 1).trans (tH1_L_one_le _ _ _ _ _)
  have hy0 : 0 ≤ (tH2 κ η Θ T T).L := (by norm_num : (0 : ℝ) ≤ 1).trans (tH2_L_one_le _ _ _ _ _)
  have hκ0' := hκ0.trans hκ
  have hΘ0' := hΘ0.trans hΘ
  have hx0' := hx0.trans hx.1
  have hy0' := hy0.trans hy.1
  have hT' : (T : ℝ) ≤ T' := by exact_mod_cast hT
  obtain ⟨hx, hp, hg⟩ := hx
  obtain ⟨hy, hyp, hyg⟩ := hy
  refine ⟨?_, ?_, ?_⟩
  · dsimp only [tPsiC, tD2, tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
    gcongr
  · dsimp only [tPsiC, tD2, tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
    gcongr
  · dsimp only [tPsiC, tD2, tV, qMax, qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord]
    gcongr

/-- The unit lower bound transfers to the actual κ=2, η=1 input certificate. -/
theorem tPhiC_two_double_exponential {T : ℕ} (hT : 1 ≤ T) {Θ : ℝ} (hΘ : 0 ≤ Θ) :
    (2 : ℝ) ^ (2 ^ (T + 1)) ≤ (tPhiC 2 1 Θ T).L :=
  (tPhiC_unit_double_exponential hT hΘ).trans
    (tPhiC_mono (by norm_num : (0 : ℝ) ≤ 1) (by norm_num : (1 : ℝ) ≤ 2)
      (le_rfl : |(1 : ℝ)| ≤ |(1 : ℝ)|) hΘ le_rfl le_rfl).1

/-- Every fixed nonzero learning rate eventually enters the same certificate-squaring regime.
The threshold concerns the horizon parameter in the certificate, not an assumption on a path. -/
theorem tH1_fixed_rate_square {η Θ : ℝ} {T : ℕ}
    (hTη : 1 ≤ (T : ℝ) * η ^ 2) (hΘ : 0 ≤ Θ) (t : ℕ) :
    2 * (tH1 1 η Θ T t).L ^ 2 ≤ (tH1 1 η Θ T (t + 1)).L := by
  let L := (tH1 1 η Θ T t).L
  have hL : 0 ≤ L := (by norm_num : (0 : ℝ) ≤ 1).trans (tH1_L_one_le _ _ _ _ _)
  have hE : 1 ≤ (T : ℝ) * |η| ^ 2 := by simpa only [sq_abs] using hTη
  have hP : L ≤ 2 * (Θ + 1) * (1 + 2 * L) := by nlinarith [mul_nonneg hΘ hL]
  have hQ : L ≤ ((T : ℝ) * |η| ^ 2) * (2 * (Θ + 1) * (1 + 2 * L)) :=
    hP.trans (le_mul_of_one_le_left (by positivity) hE)
  have hA : L ≤ |η| * (1 + |η| * ((T : ℝ) * (2 * (Θ + 1) * (1 + 2 * L)))) := by
    nlinarith [abs_nonneg η]
  apply le_trans _ (le_max_right _ _)
  simp only [qAdd, qMul, qSmul, qSum, qPar, qLip, qComp, qBdd, qCoord,
    zero_add, pow_one, one_mul]
  change 2 * L ^ 2 ≤ L + 2 * (|η| * (1 + |η| * ((T : ℝ) *
    (2 * (Θ + 1) * (1 + 2 * L))))) * (1 + L)
  nlinarith [mul_le_mul hA (show L ≤ 1 + L by linarith) hL (hL.trans hA)]

theorem tH1_fixed_rate_double_exponential {η Θ : ℝ} {T : ℕ}
    (hTη : 1 ≤ (T : ℝ) * η ^ 2) (hΘ : 0 ≤ Θ) (t : ℕ) :
    (2 : ℝ) ^ (2 ^ t) ≤ 2 * (tH1 1 η Θ T t).L := by
  induction t with
  | zero => norm_num [tH1, qCoord]
  | succ t ih =>
      have h := tH1_fixed_rate_square hTη hΘ t
      have hn : 0 ≤ (tH1 1 η Θ T t).L :=
        (by norm_num : (0 : ℝ) ≤ 1).trans (tH1_L_one_le _ _ _ _ _)
      have hp : (2 : ℝ) ^ (2 ^ (t + 1)) = ((2 : ℝ) ^ (2 ^ t)) ^ 2 := by
        rw [pow_succ (2 : ℕ), pow_mul]
      rw [hp]
      nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 2) (2 ^ t)]

/-- For any fixed nonzero learning rate, all horizons with `T η² ≥ 1` have at least
this double-exponential input-certificate constant, including the actual `κ = 2` case. -/
theorem tPhiC_fixed_rate_double_exponential {κ η Θ : ℝ} {T : ℕ}
    (hκ : 1 ≤ κ) (hTη : 1 ≤ (T : ℝ) * η ^ 2) (hΘ : 0 ≤ Θ) :
    (2 : ℝ) ^ (2 ^ (T + 1)) ≤ (tPhiC κ η Θ T).L := by
  have h := tH1_fixed_rate_double_exponential hTη hΘ (T + 1)
  have hu : (2 : ℝ) ^ (2 ^ (T + 1)) ≤ (tPhiC 1 η Θ T).L := by
    apply le_trans _ (le_max_right _ _)
    apply le_trans _ (le_max_left _ _)
    simp only [qLip, qComp, zero_add, pow_one, one_mul]
    linarith
  exact hu.trans (tPhiC_mono (by norm_num : (0 : ℝ) ≤ 1) hκ le_rfl hΘ le_rfl le_rfl).1

#print axioms tPhiC_fixed_rate_double_exponential
#print axioms tPhiC_mono
#print axioms tPsiC_mono
#print axioms tPhiC_two_double_exponential

end TensorEngine.RatesGen
