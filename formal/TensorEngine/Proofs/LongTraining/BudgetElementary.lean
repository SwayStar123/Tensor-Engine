/- Elementary normalization of the actual training-width majorant. -/
import TensorEngine.Proofs.LongTraining.BudgetTrainingUpper

noncomputable section

set_option maxRecDepth 4096

namespace TensorEngine.RatesGen

def doublePow (e : ℕ) : ℝ := (2 : ℝ) ^ (2 ^ e)

lemma doublePow_two_le (e : ℕ) : 2 ≤ doublePow e := by
  exact le_self_pow₀ (by norm_num) (by positivity)

lemma doublePow_mono {e f : ℕ} (h : e ≤ f) : doublePow e ≤ doublePow f :=
  pow_le_pow_right₀ (by norm_num) (Nat.pow_le_pow_right (by decide) h)

lemma doublePow_succ (e : ℕ) : doublePow (e + 1) = doublePow e ^ 2 := by
  unfold doublePow
  rw [Nat.pow_succ, pow_mul]

lemma doublePow_sum {x y : ℝ} {e : ℕ} (hx : x ≤ doublePow e) (hy : y ≤ doublePow e) :
    x + y ≤ doublePow (e + 1) := by
  rw [doublePow_succ]
  have h := doublePow_two_le e
  nlinarith

lemma doublePow_product {x y : ℝ} {e : ℕ} (hx0 : 0 ≤ x) (hy0 : 0 ≤ y)
    (hx : x ≤ doublePow e) (hy : y ≤ doublePow e) :
    x * y ≤ doublePow (e + 1) := by
  rw [doublePow_succ, pow_two]
  exact mul_le_mul hx hy hy0 (by linarith [doublePow_two_le e])

lemma doublePow_power {x : ℝ} {e p n : ℕ} (hx0 : 0 ≤ x)
    (hx : x ≤ doublePow e) (hn : n ≤ 2 ^ p) :
    x ^ n ≤ doublePow (e + p) := by
  calc
    _ ≤ doublePow e ^ n := pow_le_pow_left₀ hx0 hx n
    _ ≤ doublePow e ^ (2 ^ p) := pow_le_pow_right₀ (by linarith [doublePow_two_le e]) hn
    _ = doublePow (e + p) := by simp only [doublePow, ← pow_mul, Nat.pow_add]

lemma pow_le_doublePow (e : ℕ) : (2 : ℝ) ^ e ≤ doublePow e :=
  pow_le_pow_right₀ (by norm_num) (Nat.le_of_lt (Nat.lt_pow_self (by decide : 1 < 2)))

lemma gaussianMomentUpper_doublePow {m q e : ℕ}
    (hm : m + 1 ≤ 2 ^ e) (hq : q + 1 ≤ 2 ^ e) :
    gaussianMomentUpper m q ≤ doublePow (2 * e + 4) := by
  have hmr : (m : ℝ) + 1 ≤ (2 : ℝ) ^ e := by exact_mod_cast hm
  have hqr : (q : ℝ) + 1 ≤ (2 : ℝ) ^ e := by exact_mod_cast hq
  have he : e ≤ 2 ^ e := Nat.le_of_lt (Nat.lt_pow_self (by decide : 1 < 2))
  have h1 : ((m : ℝ) + 1) ^ (q + 1) ≤ doublePow (2 * e) := by
    calc
      _ ≤ ((2 : ℝ) ^ e) ^ (2 ^ e) :=
        (pow_le_pow_left₀ (by positivity) hmr _).trans
          (pow_le_pow_right₀ (one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)) hq)
      _ = (2 : ℝ) ^ (e * 2 ^ e) := (pow_mul _ _ _).symm
      _ ≤ (2 : ℝ) ^ (2 ^ e * 2 ^ e) := pow_le_pow_right₀ (by norm_num) (Nat.mul_le_mul_right _ he)
      _ = doublePow (2 * e) := by rw [← Nat.pow_add]; congr 2; omega
  have h2 : ((q : ℝ) + 1) ^ q ≤ doublePow (2 * e) := by
    calc
      _ ≤ ((2 : ℝ) ^ e) ^ (2 ^ e) :=
        (pow_le_pow_left₀ (by positivity) hqr _).trans
          (pow_le_pow_right₀ (one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)) (by omega))
      _ = (2 : ℝ) ^ (e * 2 ^ e) := (pow_mul _ _ _).symm
      _ ≤ (2 : ℝ) ^ (2 ^ e * 2 ^ e) := pow_le_pow_right₀ (by norm_num) (Nat.mul_le_mul_right _ he)
      _ = doublePow (2 * e) := by rw [← Nat.pow_add]; congr 2; omega
  have hp := doublePow_product (by positivity) (by positivity) h1 h2
  have h4 : (4 : ℝ) ≤ doublePow (2 * e + 1) := by
    have h := doublePow_two_le (2 * e)
    rw [doublePow_succ]
    nlinarith
  have hfin := doublePow_product (by norm_num : (0 : ℝ) ≤ 4) (by positivity)
    h4 hp
  have hfin' : gaussianMomentUpper m q ≤ doublePow (2 * e + 1 + 1) := by
    simpa only [gaussianMomentUpper, mul_assoc] using hfin
  exact hfin'.trans (doublePow_mono (by omega))

def horizonLog (T : ℕ) : ℕ := Nat.log 2 (T + 2) + 1
def horizonSmallExponent (T : ℕ) : ℕ := (T + 1) ^ 2 * horizonLog T
def horizonExponent (T : ℕ) : ℕ := (T + 1) ^ 4 * horizonLog T

lemma horizon_exponents_pos (T : ℕ) :
    1 ≤ horizonLog T ∧ 1 ≤ horizonSmallExponent T ∧ 1 ≤ horizonExponent T := by
  have h1 : 1 ≤ T + 1 := by omega
  have h2 : 1 ≤ horizonLog T := by unfold horizonLog; omega
  exact ⟨h2, Nat.one_le_iff_ne_zero.mpr (by unfold horizonSmallExponent; positivity),
    Nat.one_le_iff_ne_zero.mpr (by unfold horizonExponent; positivity)⟩

lemma horizon_small_le (T : ℕ) : horizonSmallExponent T ≤ horizonExponent T := by
  apply Nat.mul_le_mul_right
  exact Nat.pow_le_pow_right (by omega) (by omega)

lemma horizon_sq_le (T : ℕ) : (T + 1) ^ 2 ≤ horizonSmallExponent T := by
  have h := (horizon_exponents_pos T).1
  unfold horizonSmallExponent
  nlinarith

lemma trainingK_bound (T : ℕ) : Programs.GenX.tK T ≤ 5 * (T + 1) ^ 2 := by
  unfold Programs.GenX.tK Programs.GenX.bsz
  nlinarith

lemma cMax_le_size {N : ℕ} (cl : ℕ → Fin N) (K : ℕ) : cMax cl K ≤ K := by
  apply Finset.sup_le
  intro k hk
  exact (Finset.card_filter_le _ _).trans (by simp)

lemma training_degree_power (T : ℕ) : trainingEnvelopeDegree T + 1 ≤ 2 ^ (8 * horizonSmallExponent T) := by
  have hp : 1 ≤ 4 ^ (T + 2) := one_le_pow₀ (by decide : 1 ≤ 4)
  have hs := horizon_sq_le T
  calc
    _ ≤ 4 * 4 ^ (T + 2) := by unfold trainingEnvelopeDegree; omega
    _ = 2 ^ (2 * T + 6) := by
      rw [show (4 : ℕ) = 2 ^ 2 by norm_num, ← Nat.pow_mul, ← Nat.pow_add]
      congr 1
      omega
    _ ≤ 2 ^ (8 * horizonSmallExponent T) := Nat.pow_le_pow_right (by decide) (by nlinarith)

lemma training_degree_base_power (T : ℕ) : 100 * (T + 3) ≤ 2 ^ (10 * horizonLog T) := by
  have hl := (horizon_exponents_pos T).1
  have ht : T + 2 ≤ 2 ^ horizonLog T := by
    exact Nat.le_of_lt (Nat.lt_pow_succ_log_self (by decide : 1 < 2) (T + 2))
  calc
    _ ≤ 2 ^ 8 * (T + 2) := by norm_num; omega
    _ ≤ 2 ^ 8 * 2 ^ horizonLog T := Nat.mul_le_mul_left _ ht
    _ = 2 ^ (8 + horizonLog T) := (Nat.pow_add _ _ _).symm
    _ ≤ 2 ^ (10 * horizonLog T) := Nat.pow_le_pow_right (by decide) (by omega)

/-- The sharp integrand envelope has a single-exponential exponent of order T² log T. -/
theorem trainingIntegrandDegree_power (T : ℕ) :
    trainingIntegrandDegree T (Programs.GenX.tK T) ≤ 2 ^ (100 * horizonSmallExponent T) := by
  have hd := training_degree_power T
  have hb := training_degree_base_power T
  have hK := trainingK_bound T
  have hs1 : 1 ≤ (T + 1) ^ 2 := one_le_pow₀ (by omega)
  calc
    _ ≤ 2 ^ (8 * horizonSmallExponent T) *
        (2 ^ (10 * horizonLog T)) ^ (8 * (T + 1) ^ 2) := by
      change (trainingEnvelopeDegree T + 1) * (100 * (T + 3)) ^ (Programs.GenX.tK T + 3) ≤ _
      exact Nat.mul_le_mul hd ((Nat.pow_le_pow_left hb _).trans
        (Nat.pow_le_pow_right (one_le_pow₀ (by decide : 1 ≤ 2)) (by omega)))
    _ = 2 ^ (88 * horizonSmallExponent T) := by
      rw [← Nat.pow_mul, ← Nat.pow_add]
      congr 1
      unfold horizonSmallExponent
      ring
    _ ≤ 2 ^ (100 * horizonSmallExponent T) := Nat.pow_le_pow_right (by decide) (by omega)

/-- The parameter-envelope exponent is at most exp(O(T⁴ log T)). -/
theorem trainingThetaExponent_power (T : ℕ) :
    (4 * trainingIntegrandDegree T (Programs.GenX.tK T) + 10) ^ (Programs.GenX.tK T + 1) ≤
      2 ^ (1024 * horizonExponent T) := by
  let F := trainingIntegrandDegree T (Programs.GenX.tK T)
  have hF := trainingIntegrandDegree_power T
  have hF1 : 1 ≤ F := by
    change 1 ≤ (trainingEnvelopeDegree T + 1) * (100 * (T + 3)) ^ (Programs.GenX.tK T + 3)
    exact Nat.one_le_iff_ne_zero.mpr (Nat.mul_ne_zero (Nat.succ_ne_zero _)
      (pow_ne_zero _ (by omega)))
  have hS := (horizon_exponents_pos T).2.1
  have hbase : 4 * F + 10 ≤ 2 ^ (104 * horizonSmallExponent T) := by
    calc
      _ ≤ 16 * F := by omega
      _ ≤ 2 ^ 4 * 2 ^ (100 * horizonSmallExponent T) := by norm_num; omega
      _ = 2 ^ (4 + 100 * horizonSmallExponent T) := (Nat.pow_add _ _ _).symm
      _ ≤ _ := Nat.pow_le_pow_right (by decide) (by omega)
  have hK : Programs.GenX.tK T + 1 ≤ 6 * (T + 1) ^ 2 := by
    have := trainingK_bound T
    have : 1 ≤ (T + 1) ^ 2 := one_le_pow₀ (by omega)
    omega
  calc
    _ ≤ (2 ^ (104 * horizonSmallExponent T)) ^ (6 * (T + 1) ^ 2) :=
      (Nat.pow_le_pow_left hbase _).trans
        (Nat.pow_le_pow_right (one_le_pow₀ (by decide : 1 ≤ 2)) hK)
    _ = 2 ^ (624 * horizonExponent T) := by
      rw [← Nat.pow_mul]
      congr 1
      unfold horizonExponent horizonSmallExponent
      ring
    _ ≤ _ := Nat.pow_le_pow_right (by decide) (by omega)

lemma trainingK_power (T : ℕ) : Programs.GenX.tK T + 2 ≤ 2 ^ (8 * horizonSmallExponent T) := by
  have hK := trainingK_bound T
  have hs := horizon_sq_le T
  have hs1 : 1 ≤ (T + 1) ^ 2 := one_le_pow₀ (by omega)
  calc
    _ ≤ 8 * (T + 1) ^ 2 := by omega
    _ ≤ 2 ^ (8 * (T + 1) ^ 2) := Nat.le_of_lt (Nat.lt_pow_self (by decide : 1 < 2))
    _ ≤ _ := Nat.pow_le_pow_right (by decide) (by omega)

lemma trainingIntegrandDegree_add_power (T : ℕ) :
    4 * trainingIntegrandDegree T (Programs.GenX.tK T) + 1 ≤ 2 ^ (104 * horizonSmallExponent T) := by
  have hF := trainingIntegrandDegree_power T
  have hS := (horizon_exponents_pos T).2.1
  have hp : 1 ≤ 2 ^ (100 * horizonSmallExponent T) := one_le_pow₀ (by decide : 1 ≤ 2)
  calc
    _ ≤ 2 ^ 3 * 2 ^ (100 * horizonSmallExponent T) := by norm_num; omega
    _ = 2 ^ (3 + 100 * horizonSmallExponent T) := (Nat.pow_add _ _ _).symm
    _ ≤ _ := Nat.pow_le_pow_right (by decide) (by omega)

lemma trainingGaussianMoment_doublePow (T : ℕ) :
    gaussianMomentUpper (Programs.GenX.tK T + 1)
        (4 * trainingIntegrandDegree T (Programs.GenX.tK T)) ≤
      doublePow (212 * horizonSmallExponent T) := by
  have hK := (trainingK_power T).trans (Nat.pow_le_pow_right (by decide : 1 ≤ 2)
    (show 8 * horizonSmallExponent T ≤ 104 * horizonSmallExponent T by omega))
  have h := gaussianMomentUpper_doublePow hK (trainingIntegrandDegree_add_power T)
  exact h.trans (doublePow_mono (by have := (horizon_exponents_pos T).2.1; omega))

lemma trainingGaussianMoment_small_doublePow (T : ℕ) :
    gaussianMomentUpper (Programs.GenX.tK T) (trainingIntegrandDegree T (Programs.GenX.tK T)) ≤
      doublePow (212 * horizonSmallExponent T) := by
  have hK : Programs.GenX.tK T + 1 ≤ 2 ^ (104 * horizonSmallExponent T) :=
    (Nat.le_succ _).trans ((trainingK_power T).trans
      (Nat.pow_le_pow_right (by decide : 1 ≤ 2) (by omega)))
  have hF : trainingIntegrandDegree T (Programs.GenX.tK T) + 1 ≤ 2 ^ (104 * horizonSmallExponent T) :=
    (by omega : trainingIntegrandDegree T (Programs.GenX.tK T) + 1 ≤
      4 * trainingIntegrandDegree T (Programs.GenX.tK T) + 1).trans (trainingIntegrandDegree_add_power T)
  exact (gaussianMomentUpper_doublePow hK hF).trans (doublePow_mono
    (by have := (horizon_exponents_pos T).2.1; omega))

lemma trainingRegularityBase_one_doublePow (T : ℕ) :
    trainingRegularityBase 1 0 T ≤ doublePow (20 * horizonSmallExponent T) := by
  have hs := horizon_sq_le T
  have hS := (horizon_exponents_pos T).2.1
  have hn : 65536 * (T + 1) ^ 2 ≤ 2 ^ (20 * horizonSmallExponent T) := by
    calc
      _ ≤ 2 ^ 16 * 2 ^ ((T + 1) ^ 2) := by
        norm_num
        exact Nat.le_of_lt (Nat.lt_pow_self (by decide : 1 < 2))
      _ = 2 ^ (16 + (T + 1) ^ 2) := (Nat.pow_add _ _ _).symm
      _ ≤ _ := Nat.pow_le_pow_right (by decide) (by omega)
  have hr : trainingRegularityBase 1 0 T ≤ (2 : ℝ) ^ (20 * horizonSmallExponent T) := by
    have heq : trainingRegularityBase 1 0 T = ((65536 * (T + 1) ^ 2 : ℕ) : ℝ) := by
      simp only [trainingRegularityBase, abs_one, zero_add, one_pow]
      push_cast
      ring
    rw [heq]
    exact_mod_cast hn
  exact hr.trans (pow_le_doublePow _)

lemma doublePow_sum_six {x₁ x₂ x₃ x₄ x₅ x₆ : ℝ} {e : ℕ}
    (h₁ : x₁ ≤ doublePow e) (h₂ : x₂ ≤ doublePow e) (h₃ : x₃ ≤ doublePow e)
    (h₄ : x₄ ≤ doublePow e) (h₅ : x₅ ≤ doublePow e) (h₆ : x₆ ≤ doublePow e) :
    x₁ + x₂ + x₃ + x₄ + x₅ + x₆ ≤ doublePow (e + 5) := by
  have h12 := doublePow_sum h₁ h₂
  have h123 := doublePow_sum h12 (h₃.trans (doublePow_mono (by omega : e ≤ e + 1)))
  have h1234 := doublePow_sum h123 (h₄.trans (doublePow_mono (by omega : e ≤ e + 1 + 1)))
  have h12345 := doublePow_sum h1234 (h₅.trans (doublePow_mono (by omega : e ≤ e + 1 + 1 + 1)))
  exact doublePow_sum h12345 (h₆.trans (doublePow_mono (by omega : e ≤ e + 1 + 1 + 1 + 1)))

lemma trainingEnvelopeBase_doublePow {lam : ℝ} {c : ℕ} (T : ℕ)
    (hlam : |lam⁻¹| ≤ doublePow (c * (T + 1) ^ 2)) :
    trainingEnvelopeBase 1 lam T (Programs.GenX.tK T)
        (cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T)) ≤
      doublePow ((305 + c) * horizonSmallExponent T) := by
  let E := (300 + c) * horizonSmallExponent T
  have hS := (horizon_exponents_pos T).2.1
  have hs := horizon_sq_le T
  have h3 : (3 : ℝ) ≤ doublePow E := by
    have : (3 : ℝ) ≤ doublePow 2 := by norm_num [doublePow]
    exact this.trans (doublePow_mono (by dsimp [E]; nlinarith))
  have hKN := trainingK_power T
  have hKr : (Programs.GenX.tK T : ℝ) ≤ doublePow E := by
    have h : (Programs.GenX.tK T : ℝ) ≤ (2 : ℝ) ^ (8 * horizonSmallExponent T) := by
      exact_mod_cast (by omega : Programs.GenX.tK T ≤ 2 ^ (8 * horizonSmallExponent T))
    exact h.trans ((pow_le_doublePow _).trans (doublePow_mono (by dsimp [E]; nlinarith)))
  have hcmr : (cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T))
      (Programs.GenX.tK T) : ℝ) ≤ doublePow E := by
    have hcm : (cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T))
        (Programs.GenX.tK T) : ℝ) ≤ (Programs.GenX.tK T : ℝ) := by
      exact_mod_cast cMax_le_size (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) (Programs.GenX.tK T)
    exact hcm.trans hKr
  have hlam' := hlam.trans (doublePow_mono (show c * (T + 1) ^ 2 ≤ E by dsimp [E]; nlinarith))
  have hA := (trainingRegularityBase_one_doublePow T).trans
    (doublePow_mono (show 20 * horizonSmallExponent T ≤ E by dsimp [E]; nlinarith))
  have hG := (trainingGaussianMoment_small_doublePow T).trans
    (doublePow_mono (show 212 * horizonSmallExponent T ≤ E by dsimp [E]; nlinarith))
  exact (doublePow_sum_six h3 hKr hcmr hlam' hA hG).trans
    (doublePow_mono (by dsimp [E]; nlinarith))

lemma trainingRateExponent_power (T : ℕ) :
    64 * (Programs.GenX.tK T + 1) ^ 2 ≤ 2 ^ (32 * horizonExponent T) := by
  have hK : Programs.GenX.tK T + 1 ≤ 2 ^ (8 * horizonSmallExponent T) :=
    (Nat.le_succ _).trans (trainingK_power T)
  have hS := (horizon_exponents_pos T).2.1
  have hSV := horizon_small_le T
  calc
    _ ≤ 2 ^ 6 * (2 ^ (8 * horizonSmallExponent T)) ^ 2 := by
      norm_num
      exact Nat.pow_le_pow_left hK 2
    _ = 2 ^ (6 + 16 * horizonSmallExponent T) := by rw [← Nat.pow_mul, ← Nat.pow_add]; congr 1; omega
    _ ≤ _ := Nat.pow_le_pow_right (by decide) (by omega)

theorem trainingCoefficientUpper_doublePow {lam : ℝ} {c : ℕ} (T : ℕ)
    (hlam : |lam⁻¹| ≤ doublePow (c * (T + 1) ^ 2)) :
    let K := Programs.GenX.tK T
    let cm := cMax (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T)) K
    let b := trainingEnvelopeBase 1 lam T K cm
    trainingCoefficientUpper b T K ≤ doublePow ((1700 + c) * horizonExponent T) := by
  intro K cm b
  let F := trainingIntegrandDegree T K
  let U := parameterThetaUpper b F K
  have hb : 3 ≤ b := (trainingEnvelopeBase_bounds 1 lam T K cm).1
  have hb0 : 0 ≤ b := by linarith
  have hU0 : 0 ≤ U := by dsimp [U, parameterThetaUpper]; positivity
  have hS := (horizon_exponents_pos T).2.1
  have hV := (horizon_exponents_pos T).2.2
  have hSV := horizon_small_le T
  have hbase := trainingEnvelopeBase_doublePow T hlam
  have hbase' : b ≤ doublePow ((1400 + c) * horizonExponent T) := hbase.trans
    (doublePow_mono (by nlinarith only [hV, hSV, Nat.mul_le_mul_left (305 + c) hSV, Nat.zero_le (c * horizonExponent T)]))
  have hU : U ≤ doublePow ((1400 + c) * horizonExponent T) := by
    have h := doublePow_power hb0 hbase (trainingThetaExponent_power T)
    exact h.trans (doublePow_mono (by nlinarith only [hV, hSV, Nat.mul_le_mul_left (305 + c) hSV, Nat.zero_le (c * horizonExponent T)]))
  have hF := trainingIntegrandDegree_power T
  let E := (1600 + c) * horizonExponent T
  have h16 : (16 : ℝ) ≤ doublePow E := by
    have h : (16 : ℝ) ≤ doublePow 2 := by norm_num [doublePow]
    exact h.trans (doublePow_mono (by dsimp [E]; nlinarith only [hS, hV, hSV, Nat.zero_le c, Nat.zero_le (c * horizonExponent T)]))
  have hbaseE := hbase'.trans (doublePow_mono
    (show (1400 + c) * horizonExponent T ≤ E by dsimp [E]; nlinarith only [hS, hV, hSV, Nat.zero_le c, Nat.zero_le (c * horizonExponent T)]))
  have hUE := hU.trans (doublePow_mono
    (show (1400 + c) * horizonExponent T ≤ E by dsimp [E]; nlinarith only [hS, hV, hSV, Nat.zero_le c, Nat.zero_le (c * horizonExponent T)]))
  have hBU : (b * U) ^ F ≤ doublePow E := by
    have h := doublePow_power (mul_nonneg hb0 hU0) (doublePow_product hb0 hU0 hbase' hU) hF
    exact h.trans (doublePow_mono (by dsimp [E]; nlinarith only [hS, hV, hSV, Nat.zero_le c, Nat.zero_le (c * horizonExponent T)]))
  have h16F : (16 : ℝ) ^ F ≤ doublePow E := by
    have h := doublePow_power (by norm_num : (0 : ℝ) ≤ 16)
      (by norm_num [doublePow] : (16 : ℝ) ≤ doublePow 2) hF
    exact h.trans (doublePow_mono (by dsimp [E]; nlinarith only [hS, hV, hSV, Nat.zero_le c, Nat.zero_le (c * horizonExponent T)]))
  have hG : gaussianMomentUpper (K + 1) (4 * F) ≤ doublePow E :=
    (trainingGaussianMoment_doublePow T).trans (doublePow_mono (by dsimp [E]; nlinarith only [hS, hV, hSV, Nat.zero_le c, Nat.zero_le (c * horizonExponent T)]))
  have hM : parameterRateUpperBase b F K ≤ doublePow ((1605 + c) * horizonExponent T) := by
    exact (doublePow_sum_six h16 hbaseE hUE hBU h16F hG).trans
      (doublePow_mono (by dsimp [E]; nlinarith only [hS, hV, hSV, Nat.zero_le c, Nat.zero_le (c * horizonExponent T)]))
  have hM0 : 0 ≤ parameterRateUpperBase b F K := by
    dsimp only [parameterRateUpperBase]
    have hG0 := gaussianMomentUpper_nonneg (K + 1) (4 * F)
    change 0 ≤ 16 + b + U + (b * U) ^ F + 16 ^ F + _
    exact add_nonneg (add_nonneg (add_nonneg (add_nonneg (add_nonneg (by norm_num) hb0) hU0)
      (pow_nonneg (mul_nonneg hb0 hU0) F)) (pow_nonneg (by norm_num) F)) hG0
  exact (doublePow_power hM0 hM (trainingRateExponent_power T)).trans
    (doublePow_mono (by nlinarith only [hV, Nat.zero_le (c * horizonExponent T)]))

#print axioms trainingIntegrandDegree_power
#print axioms trainingThetaExponent_power
#print axioms trainingCoefficientUpper_doublePow

end TensorEngine.RatesGen

namespace TensorEngine.LongTraining

open RatesGen Programs Programs.GenX

lemma parameterWidthUpper_doublePow {b : ℝ} {F T K e : ℕ}
    (hQ0 : 0 ≤ parameterCoefficientUpper b F K)
    (hQ : parameterCoefficientUpper b F K ≤ doublePow e)
    (hT : ((T : ℝ) + 1) ^ 2 ≤ doublePow e) :
    (parameterWidthUpper b F T K : ℝ) ≤ doublePow (e + 4) := by
  let Q := parameterCoefficientUpper b F K
  let S := ((T : ℝ) + 1) ^ 2
  have hS0 : 0 ≤ S := sq_nonneg _
  have hQS : Q * S ≤ doublePow (e + 1) := doublePow_product hQ0 hS0 hQ hT
  have hinner : Q * S + Q ≤ doublePow (e + 2) := doublePow_sum hQS
    (hQ.trans (doublePow_mono (by omega)))
  have hinner0 : 0 ≤ Q * S + Q := by positivity
  have hx : S * (Q * S + Q) ≤ doublePow (e + 3) :=
    doublePow_product hS0 hinner0 (hT.trans (doublePow_mono (by omega))) hinner
  have hx0 : 0 ≤ S * (Q * S + Q) := mul_nonneg hS0 hinner0
  have hc := (Nat.ceil_lt_add_one hx0).le
  have hsum := doublePow_sum hx (doublePow_two_le (e + 3))
  unfold parameterWidthUpper
  push_cast
  change (⌈S * (Q * S + Q)⌉₊ : ℝ) + 1 ≤ _
  linarith

/-- Normalized quartic-logarithmic certificate bound at the fixed learning rate one.
The sole model-specific input is the explicit quantitative pivot estimate. -/
theorem trainingWidthBudget_quartic_log_upper (act dact dl : ℝ → ℝ) {c : ℕ} (T : ℕ)
    (hpivot : (trainingPivotFloor act dact dl 1 T)⁻¹ ≤ doublePow (c * (T + 1) ^ 2)) :
    trainingWidthBudget act dact dl 2 1 T ≤
      2 ^ (2 ^ ((4096 + c) * (T + 1) ^ 4 * (Nat.log 2 (T + 2) + 1))) := by
  let lam := trainingPivotFloor act dact dl 1 T
  let K := tK T
  let cm := cMax (cls (tMat T) (tTr T)) K
  let b := trainingEnvelopeBase 1 lam T K cm
  let F := trainingIntegrandDegree T K
  have hlam : 0 < lam := trainingPivotFloor_pos _ _ _ _ _
  have habs : |lam⁻¹| ≤ doublePow (c * (T + 1) ^ 2) := by
    rw [abs_of_pos (inv_pos.mpr hlam)]
    exact hpivot
  have hb : 0 ≤ b := le_trans (by norm_num : (0 : ℝ) ≤ 3)
    (trainingEnvelopeBase_bounds 1 lam T K cm).1
  have hQ0 : 0 ≤ parameterCoefficientUpper b F K := by
    unfold parameterCoefficientUpper parameterRateUpperBase parameterThetaUpper
    have hG0 := gaussianMomentUpper_nonneg (K + 1) (4 * F)
    positivity
  have hQ := trainingCoefficientUpper_doublePow T habs
  have hV := (horizon_exponents_pos T).2.2
  have hs := (horizon_sq_le T).trans (horizon_small_le T)
  have hT : ((T : ℝ) + 1) ^ 2 ≤ doublePow ((1700 + c) * horizonExponent T) := by
    have hn : (T + 1) ^ 2 ≤ 2 ^ (horizonExponent T) := hs.trans
      (Nat.le_of_lt (Nat.lt_pow_self (by decide : 1 < 2)))
    have hr : ((T : ℝ) + 1) ^ 2 ≤ (2 : ℝ) ^ horizonExponent T := by exact_mod_cast hn
    exact hr.trans ((pow_le_doublePow _).trans (doublePow_mono (by nlinarith)))
  have hwidth := parameterWidthUpper_doublePow hQ0 hQ hT
  have hactual : trainingWidthBudget act dact dl 2 1 T ≤ parameterWidthUpper b F T K :=
    trainingWidthBudget_elementary_upper act dact dl 1 T
  have hactualCast : (trainingWidthBudget act dact dl 2 1 T : ℝ) ≤ (parameterWidthUpper b F T K : ℝ) := by
    exact_mod_cast hactual
  have hactualR : (trainingWidthBudget act dact dl 2 1 T : ℝ) ≤
      doublePow ((4096 + c) * horizonExponent T) :=
    hactualCast.trans (hwidth.trans (doublePow_mono (by nlinarith)))
  unfold doublePow horizonExponent horizonLog at hactualR
  have hfinal : trainingWidthBudget act dact dl 2 1 T ≤
      2 ^ (2 ^ ((4096 + c) * ((T + 1) ^ 4 * (Nat.log 2 (T + 2) + 1)))) := by
    exact_mod_cast hactualR
  simpa only [Nat.mul_assoc] using hfinal

#print axioms trainingWidthBudget_quartic_log_upper

end TensorEngine.LongTraining
