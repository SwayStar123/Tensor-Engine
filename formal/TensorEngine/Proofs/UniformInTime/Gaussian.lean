import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Stability.OpNorm

/-! Exact Gaussian moments for the engine's backward-vector initialization estimate. -/

open MeasureTheory ProbabilityTheory Filter TensorEngine.Programs
open scoped BigOperators

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

private lemma gaussian_mgf_deriv (v : ℝ) (p : ℝ → ℝ) (hp : Differentiable ℝ p) :
    deriv (fun t => p t * Real.exp (v * t ^ 2 / 2)) =
      fun t => (deriv p t + v * t * p t) * Real.exp (v * t ^ 2 / 2) := by
  funext t
  rw [deriv_fun_mul (hp t) (by fun_prop), _root_.deriv_exp (by fun_prop)]
  simp (disch := fun_prop) only [deriv_div_const, deriv_fun_mul, deriv_const, deriv_fun_pow,
    deriv_id'']
  ring

private lemma gaussian_mgf_moments (v : ℝ) :
    iteratedDeriv 4 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) 0 = 3 * v ^ 2 ∧
    iteratedDeriv 8 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) 0 = 105 * v ^ 4 := by
  have e0 : iteratedDeriv 0 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      (fun t => 1 * Real.exp (v * t ^ 2 / 2)) := by simp
  have e1 : iteratedDeriv 1 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      (fun t => (v * t) * Real.exp (v * t ^ 2 / 2)) := by
    rw [iteratedDeriv_succ, e0, gaussian_mgf_deriv v _ (by fun_prop)]
    funext t
    simp only [deriv_const]
    ring
  have e2 : iteratedDeriv 2 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      (fun t => (v + v ^ 2 * t ^ 2) * Real.exp (v * t ^ 2 / 2)) := by
    rw [iteratedDeriv_succ, e1, gaussian_mgf_deriv v _ (by fun_prop)]
    funext t
    simp only [deriv_const_mul_id]
    ring
  have e3 : iteratedDeriv 3 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      (fun t => (3 * v ^ 2 * t + v ^ 3 * t ^ 3) * Real.exp (v * t ^ 2 / 2)) := by
    rw [iteratedDeriv_succ, e2, gaussian_mgf_deriv v _ (by fun_prop)]
    funext t
    simp (disch := fun_prop) only [deriv_fun_add, deriv_fun_mul, deriv_const, deriv_fun_pow,
      deriv_id'']
    ring
  have e4 : iteratedDeriv 4 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      (fun t => (3 * v ^ 2 + 6 * v ^ 3 * t ^ 2 + v ^ 4 * t ^ 4) * Real.exp (v * t ^ 2 / 2)) := by
    rw [iteratedDeriv_succ, e3, gaussian_mgf_deriv v _ (by fun_prop)]
    funext t
    simp (disch := fun_prop) only [deriv_fun_add, deriv_fun_mul, deriv_const_mul_id, deriv_const, deriv_fun_pow,
      deriv_id'']
    ring
  have e5 : iteratedDeriv 5 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      (fun t => (15 * v ^ 3 * t + 10 * v ^ 4 * t ^ 3 + v ^ 5 * t ^ 5) * Real.exp (v * t ^ 2 / 2)) := by
    rw [iteratedDeriv_succ, e4, gaussian_mgf_deriv v _ (by fun_prop)]
    funext t
    simp (disch := fun_prop) only [deriv_fun_add, deriv_fun_mul, deriv_const, deriv_fun_pow,
      deriv_id'']
    ring
  have e6 : iteratedDeriv 6 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      (fun t => (15 * v ^ 3 + 45 * v ^ 4 * t ^ 2 + 15 * v ^ 5 * t ^ 4 + v ^ 6 * t ^ 6) * Real.exp (v * t ^ 2 / 2)) := by
    rw [iteratedDeriv_succ, e5, gaussian_mgf_deriv v _ (by fun_prop)]
    funext t
    simp (disch := fun_prop) only [deriv_fun_add, deriv_fun_mul, deriv_const_mul_id, deriv_const, deriv_fun_pow,
      deriv_id'']
    ring
  have e7 : iteratedDeriv 7 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      (fun t => (105 * v ^ 4 * t + 105 * v ^ 5 * t ^ 3 + 21 * v ^ 6 * t ^ 5 + v ^ 7 * t ^ 7) *
        Real.exp (v * t ^ 2 / 2)) := by
    rw [iteratedDeriv_succ, e6, gaussian_mgf_deriv v _ (by fun_prop)]
    funext t
    simp (disch := fun_prop) only [deriv_fun_add, deriv_fun_mul, deriv_const, deriv_fun_pow,
      deriv_id'']
    ring
  have e8 : iteratedDeriv 8 (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) =
      (fun t => (105 * v ^ 4 + 420 * v ^ 5 * t ^ 2 + 210 * v ^ 6 * t ^ 4 + 28 * v ^ 7 * t ^ 6 +
        v ^ 8 * t ^ 8) * Real.exp (v * t ^ 2 / 2)) := by
    rw [iteratedDeriv_succ, e7, gaussian_mgf_deriv v _ (by fun_prop)]
    funext t
    simp (disch := fun_prop) only [deriv_fun_add, deriv_fun_mul, deriv_const_mul_id, deriv_const, deriv_fun_pow,
      deriv_id'']
    ring
  rw [e4, e8]
  norm_num

/-- Scalar centered Gaussian fourth and eighth moments, including zero variance. -/
theorem gaussian_moments (v : NNReal) :
    (∫ x : ℝ, x ^ 4 ∂gaussianReal 0 v) = 3 * (v : ℝ) ^ 2 ∧
    (∫ x : ℝ, x ^ 8 ∂gaussianReal 0 v) = 105 * (v : ℝ) ^ 4 := by
  have h4 := iteratedDeriv_mgf_zero (X := fun x : ℝ => x) (μ := gaussianReal 0 v) (by simp) 4
  have h8 := iteratedDeriv_mgf_zero (X := fun x : ℝ => x) (μ := gaussianReal 0 v) (by simp) 8
  simp only [mgf_fun_id_gaussianReal, zero_mul, zero_add] at h4 h8
  exact ⟨h4.symm.trans (gaussian_mgf_moments v).1, h8.symm.trans (gaussian_mgf_moments v).2⟩

lemma gaussian_pow_integrable (v : NNReal) (k : ℕ) :
    Integrable (fun x : ℝ => x ^ k) (gaussianReal 0 v) := by
  have hi := (memLp_id_gaussianReal (μ := 0) (v := v) k).integrable_norm_pow' (p := k)
  exact hi.mono' (by fun_prop) (Eventually.of_forall fun x => by simp)

/-- Every scalar Gaussian power is square integrable. -/
lemma gaussian_pow_memLp (v : NNReal) (k : ℕ) :
    MemLp (fun x : ℝ => x ^ k) 2 (gaussianReal 0 v) := by
  apply (memLp_two_iff_integrable_sq (by fun_prop)).mpr
  simpa only [← pow_mul] using gaussian_pow_integrable v (k * 2)

/-- A scalar Gaussian linear form in the independent initialization coordinates. -/
def gaussianDot (c : Fin n → ℝ) (a : Fin n → ℝ) : ℝ := ∑ i, a i * c i

@[fun_prop] private lemma measurable_gaussianDot (c : Fin n → ℝ) : Measurable (gaussianDot c) := by
  unfold gaussianDot
  fun_prop

private lemma gaussianDot_pow_integrable (c : Fin n → ℝ) (k : ℕ) :
    Integrable (fun a => gaussianDot c a ^ k) (stdPi n) := by
  have hj := gaussian_pow_integrable (∑ i, c i ^ 2).toNNReal k
  rw [← Stab.map_sum_gaussian c] at hj
  exact hj.comp_measurable (measurable_gaussianDot c)

private lemma gaussianDot_fourth_memLp (c : Fin n → ℝ) :
    MemLp (fun a => gaussianDot c a ^ 4) 2 (stdPi n) := by
  apply (memLp_two_iff_integrable_sq (by fun_prop)).mpr
  simpa only [← pow_mul] using gaussianDot_pow_integrable c 8

private lemma gaussianDot_moments (c : Fin n → ℝ) :
    (∫ a, gaussianDot c a ^ 4 ∂stdPi n) = 3 * (∑ i, c i ^ 2) ^ 2 ∧
    (∫ a, gaussianDot c a ^ 8 ∂stdPi n) = 105 * (∑ i, c i ^ 2) ^ 4 := by
  have hv : ((∑ i, c i ^ 2).toNNReal : ℝ) = ∑ i, c i ^ 2 :=
    Real.coe_toNNReal _ (by positivity)
  have h4 := (gaussian_moments (∑ i, c i ^ 2).toNNReal).1
  have h8 := (gaussian_moments (∑ i, c i ^ 2).toNNReal).2
  rw [hv, ← Stab.map_sum_gaussian c] at h4 h8
  change (∫ x : ℝ, x ^ 4 ∂(stdPi n).map (gaussianDot c)) = _ at h4
  change (∫ x : ℝ, x ^ 8 ∂(stdPi n).map (gaussianDot c)) = _ at h8
  rw [integral_map (measurable_gaussianDot c).aemeasurable (by fun_prop)] at h4 h8
  exact ⟨h4, h8⟩

/-- Polarization gives the exact covariance of fourth powers of Gaussian linear forms. -/
theorem gaussianDot_fourth_covariance (c d : Fin n → ℝ) :
    cov[fun a => gaussianDot c a ^ 4, fun a => gaussianDot d a ^ 4; stdPi n] =
      72 * (∑ i, c i ^ 2) * (∑ i, d i ^ 2) * (∑ i, c i * d i) ^ 2 +
        24 * (∑ i, c i * d i) ^ 4 := by
  let s : Fin 8 → ℝ := ![1, 1, 2, 2, 1, 1, 1, 0]
  let t : Fin 8 → ℝ := ![1, -1, 1, -1, 2, -2, 0, 1]
  let l : Fin 8 → ℝ := ![68, 68, -1, -1, -1, -1, 378, 378]
  let Q (j : Fin 8) (i : Fin n) := s j * c i + t j * d i
  have hlin (j : Fin 8) (a : Fin n → ℝ) :
      gaussianDot (Q j) a = s j * gaussianDot c a + t j * gaussianDot d a := by
    simp only [gaussianDot, Q, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hsq (j : Fin 8) : (∑ i, Q j i ^ 2) =
      s j ^ 2 * (∑ i, c i ^ 2) + 2 * s j * t j * (∑ i, c i * d i) +
        t j ^ 2 * (∑ i, d i ^ 2) := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib, Q]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hpoly (a : Fin n → ℝ) : (∑ j, l j * gaussianDot (Q j) a ^ 8) =
      5040 * (gaussianDot c a ^ 4 * gaussianDot d a ^ 4) := by
    simp only [hlin]
    simp [Fin.sum_univ_succ, s, t, l]
    ring
  have hi : (∫ a, ∑ j, l j * gaussianDot (Q j) a ^ 8 ∂stdPi n) =
      ∑ j, l j * (105 * (∑ i, Q j i ^ 2) ^ 4) := by
    rw [integral_finsetSum _ (fun j _ => (gaussianDot_pow_integrable (Q j) 8).const_mul (l j))]
    simp only [integral_const_mul, (gaussianDot_moments _).2]
  simp_rw [hpoly] at hi
  rw [integral_const_mul] at hi
  simp only [hsq] at hi
  simp [Fin.sum_univ_succ, s, t, l] at hi
  rw [covariance_eq_sub (gaussianDot_fourth_memLp c) (gaussianDot_fourth_memLp d),
    (gaussianDot_moments c).1, (gaussianDot_moments d).1]
  simp only [Pi.mul_apply]
  linear_combination hi / 5040

private lemma covariance_square_sum (C : Fin n → Fin n → ℝ) :
    (∑ j, ∑ k, (∑ i, C j i * C k i) ^ 2) =
      ∑ i, ∑ l, (∑ j, C j i * C j l) ^ 2 := by
  simp only [pow_two, Finset.sum_mul_sum]
  calc
    _ = ∑ j, ∑ i, ∑ k, ∑ l, (C j i * C k i) * (C j l * C k l) := by
      apply Finset.sum_congr rfl
      intro j _
      rw [Finset.sum_comm]
    _ = ∑ i, ∑ j, ∑ k, ∑ l, (C j i * C k i) * (C j l * C k l) := Finset.sum_comm
    _ = ∑ i, ∑ j, ∑ l, ∑ k, (C j i * C k i) * (C j l * C k l) := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      rw [Finset.sum_comm]
    _ = ∑ i, ∑ l, ∑ j, ∑ k, (C j i * C k i) * (C j l * C k l) := by
      apply Finset.sum_congr rfl
      intro i _
      rw [Finset.sum_comm]
    _ = _ := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro l _
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      ring

/-- A bounded conditional covariance gives fourth-norm concentration without row conditioning. -/
theorem gaussian_fourth_average_bad_le (hn : 0 < n) (C : Fin n → Fin n → ℝ)
    (hC : ∀ v : Fin n → ℝ, (∑ i, (∑ j, C j i * v j) ^ 2) ≤ 64 * ∑ j, v j ^ 2) :
    stdPi n {a | (16 : ℝ) ^ 4 < (∑ j, gaussianDot (C j) a ^ 4) / n} ≤
      ENNReal.ofReal (96 / (169 * n)) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hd (j : Fin n) : (∑ i, C j i ^ 2) ≤ 64 := by
    simpa [Pi.single_apply, mul_ite] using hC (Pi.single j 1)
  have hdn (j : Fin n) : 0 ≤ ∑ i, C j i ^ 2 := by positivity
  have hs : (∑ j, ∑ k, (∑ i, C j i * C k i) ^ 2) ≤ 64 ^ 2 * n := by
    rw [covariance_square_sum]
    calc
      _ ≤ ∑ l, 64 * ∑ j, C j l ^ 2 := by
        rw [Finset.sum_comm]
        exact Finset.sum_le_sum fun l _ => hC (fun j => C j l)
      _ = 64 * ∑ j, ∑ l, C j l ^ 2 := by
        rw [← Finset.mul_sum, Finset.sum_comm]
      _ ≤ 64 * ∑ _ : Fin n, (64 : ℝ) := by
        exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => hd j) (by norm_num)
      _ = _ := by
        simp
        ring
  have hc (j k : Fin n) :
      cov[fun a => gaussianDot (C j) a ^ 4, fun a => gaussianDot (C k) a ^ 4; stdPi n] ≤
        96 * 64 ^ 2 * (∑ i, C j i * C k i) ^ 2 := by
    rw [gaussianDot_fourth_covariance]
    have hp : (∑ i, C j i ^ 2) * (∑ i, C k i ^ 2) ≤ (64 : ℝ) ^ 2 := by
      calc
        _ ≤ 64 * 64 := mul_le_mul (hd j) (hd k) (hdn k) (by norm_num)
        _ = _ := by norm_num
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (C j) (C k)
    nlinarith [mul_le_mul_of_nonneg_right hp (sq_nonneg (∑ i, C j i * C k i)),
      mul_le_mul_of_nonneg_right (hcs.trans hp) (sq_nonneg (∑ i, C j i * C k i))]
  let F (a : Fin n → ℝ) := (∑ j, gaussianDot (C j) a ^ 4) / n
  have hm : MemLp F 2 (stdPi n) :=
    by
      simpa only [F, div_eq_mul_inv] using
        (memLp_finsetSum Finset.univ (fun j _ => gaussianDot_fourth_memLp (C j))).mul_const
          (n : ℝ)⁻¹
  have hmean : (∫ a, F a ∂stdPi n) ≤ 12288 := by
    dsimp [F]
    rw [integral_div, integral_finsetSum _ (fun j _ => gaussianDot_pow_integrable (C j) 4)]
    simp only [(gaussianDot_moments _).1]
    apply (div_le_iff₀ hn').mpr
    calc
      _ ≤ ∑ _ : Fin n, (12288 : ℝ) := by
        apply Finset.sum_le_sum
        intro j _
        nlinarith [hd j, hdn j]
      _ = _ := by
        simp
        ring
  have hvar : Var[F; stdPi n] ≤ 96 * 64 ^ 4 / n := by
    have he : F = fun a => (∑ j, gaussianDot (C j) a ^ 4) * (n : ℝ)⁻¹ := by
      ext a
      simp [F, div_eq_mul_inv]
    rw [he, variance_mul_const, variance_fun_sum (fun j => gaussianDot_fourth_memLp (C j))]
    have hh : (∑ j, ∑ k,
        cov[fun a => gaussianDot (C j) a ^ 4, fun a => gaussianDot (C k) a ^ 4; stdPi n]) ≤
        96 * 64 ^ 4 * n := by
      calc
        _ ≤ ∑ j, ∑ k, 96 * 64 ^ 2 * (∑ i, C j i * C k i) ^ 2 :=
          Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun k _ => hc j k
        _ = 96 * 64 ^ 2 * (∑ j, ∑ k, (∑ i, C j i * C k i) ^ 2) := by
          simp only [Finset.mul_sum]
        _ ≤ 96 * 64 ^ 2 * (64 ^ 2 * n) := mul_le_mul_of_nonneg_left hs (by norm_num)
        _ = _ := by ring
    calc
      _ ≤ (96 * 64 ^ 4 * n) * (n : ℝ)⁻¹ ^ 2 :=
        mul_le_mul_of_nonneg_right hh (sq_nonneg _)
      _ = 96 * 64 ^ 4 / (n : ℝ) := by field_simp
  have hb := meas_ge_le_variance_div_sq hm (by norm_num : (0 : ℝ) < 53248)
  apply (measure_mono ?_).trans (hb.trans ?_)
  · intro a ha
    change (53248 : ℝ) ≤ |F a - ∫ a, F a ∂stdPi n|
    exact (le_abs_self _).trans' (by
      change (16 : ℝ) ^ 4 < F a at ha
      norm_num at ha
      linarith)
  · apply ENNReal.ofReal_le_ofReal
    calc
      _ ≤ (96 * 64 ^ 4 / n) / (53248 : ℝ) ^ 2 :=
        div_le_div_of_nonneg_right hvar (by norm_num)
      _ = _ := by ring

lemma gaussian_square_mean : (∫ v : ℝ, v ^ 2 ∂gaussianReal 0 1) = 1 := by
  have hh := variance_eq_sub (memLp_id_gaussianReal (μ := 0) (v := 1) 2)
  simpa only [variance_id_gaussianReal, NNReal.coe_one, Pi.pow_apply, id_eq,
    integral_id_gaussianReal, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sub_zero] using hh.symm

lemma gaussian_square_variance : Var[fun v : ℝ => v ^ 2; gaussianReal 0 1] = 2 := by
  rw [variance_eq_sub (gaussian_pow_memLp 1 2)]
  simp only [Pi.pow_apply, ← pow_mul, (gaussian_moments 1).1, gaussian_square_mean]
  norm_num


private lemma gaussianDot_square_memLp (c : Fin n → ℝ) :
    MemLp (fun a => gaussianDot c a ^ 2) 2 (stdPi n) := by
  apply (memLp_two_iff_integrable_sq (by fun_prop)).mpr
  simpa only [← pow_mul] using gaussianDot_pow_integrable c 4

private lemma gaussianDot_square_mean (c : Fin n → ℝ) :
    (∫ a, gaussianDot c a ^ 2 ∂stdPi n) = ∑ i, c i ^ 2 := by
  have hv : ((∑ i, c i ^ 2).toNNReal : ℝ) = ∑ i, c i ^ 2 :=
    Real.coe_toNNReal _ (by positivity)
  have he := variance_eq_sub
    (memLp_id_gaussianReal (μ := 0) (v := (∑ i, c i ^ 2).toNNReal) 2)
  simp only [variance_id_gaussianReal, integral_id_gaussianReal, Pi.pow_apply, id_eq,
    zero_pow (by norm_num : (2 : ℕ) ≠ 0), sub_zero, hv] at he
  rw [← Stab.map_sum_gaussian c] at he
  rw [integral_map (show Measurable (fun w : Fin n → ℝ => ∑ k, w k * c k) by fun_prop).aemeasurable
    (by fun_prop)] at he
  exact he.symm

private lemma gaussianDot_square_covariance (c d : Fin n → ℝ) :
    cov[fun a => gaussianDot c a ^ 2, fun a => gaussianDot d a ^ 2; stdPi n] =
      2 * (∑ i, c i * d i) ^ 2 := by
  have hplus (a : Fin n → ℝ) : gaussianDot (c + d) a = gaussianDot c a + gaussianDot d a := by
    simp [gaussianDot, mul_add, Finset.sum_add_distrib]
  have hminus (a : Fin n → ℝ) : gaussianDot (c - d) a = gaussianDot c a - gaussianDot d a := by
    simp [gaussianDot, mul_sub, Finset.sum_sub_distrib]
  have hpoly (a : Fin n → ℝ) :
      gaussianDot (c + d) a ^ 4 + gaussianDot (c - d) a ^ 4 -
        2 * gaussianDot c a ^ 4 - 2 * gaussianDot d a ^ 4 =
          12 * (gaussianDot c a ^ 2 * gaussianDot d a ^ 2) := by
    rw [hplus, hminus]
    ring
  have hi := congrArg (fun f : (Fin n → ℝ) → ℝ => ∫ a, f a ∂stdPi n) (funext hpoly)
  have hL : Integrable (fun a => gaussianDot (c + d) a ^ 4 + gaussianDot (c - d) a ^ 4 -
      2 * gaussianDot c a ^ 4) (stdPi n) :=
    ((gaussianDot_pow_integrable (c + d) 4).add (gaussianDot_pow_integrable (c - d) 4)).sub
      ((gaussianDot_pow_integrable c 4).const_mul 2)
  have hA : Integrable (fun a => gaussianDot (c + d) a ^ 4 + gaussianDot (c - d) a ^ 4) (stdPi n) :=
    (gaussianDot_pow_integrable (c + d) 4).add (gaussianDot_pow_integrable (c - d) 4)
  rw [integral_sub hL ((gaussianDot_pow_integrable d 4).const_mul 2),
    integral_sub hA ((gaussianDot_pow_integrable c 4).const_mul 2),
    integral_add (gaussianDot_pow_integrable (c + d) 4) (gaussianDot_pow_integrable (c - d) 4)] at hi
  simp only [integral_const_mul, (gaussianDot_moments _).1] at hi
  have hp : (∑ i, (c + d) i ^ 2) = (∑ i, c i ^ 2) + 2 * (∑ i, c i * d i) + ∑ i, d i ^ 2 := by
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib, Pi.add_apply]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hm : (∑ i, (c - d) i ^ 2) = (∑ i, c i ^ 2) - 2 * (∑ i, c i * d i) + ∑ i, d i ^ 2 := by
    simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, Pi.sub_apply]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [hp, hm] at hi
  rw [covariance_eq_sub (gaussianDot_square_memLp c) (gaussianDot_square_memLp d),
    gaussianDot_square_mean, gaussianDot_square_mean]
  simp only [Pi.mul_apply]
  linear_combination -hi / 12

/-- A bounded covariance operator gives a quantitative lower-tail estimate for Gaussian quadratic energy. -/
theorem gaussian_square_average_bad_le (hn : 0 < n) (C : Fin n → Fin n → ℝ)
    (hC : ∀ v : Fin n → ℝ, (∑ i, (∑ j, C j i * v j) ^ 2) ≤ 64 * ∑ j, v j ^ 2)
    {δ : ℝ} (hδ : 0 < δ) :
    stdPi n {a | δ ≤ |(∑ j, gaussianDot (C j) a ^ 2) / n - (∑ j, ∑ i, C j i ^ 2) / n|} ≤
      ENNReal.ofReal (8192 / (n * δ ^ 2)) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hd (j : Fin n) : (∑ i, C j i ^ 2) ≤ 64 := by
    simpa [Pi.single_apply, mul_ite] using hC (Pi.single j 1)
  have hs : (∑ j, ∑ k, (∑ i, C j i * C k i) ^ 2) ≤ 64 ^ 2 * n := by
    rw [covariance_square_sum]
    calc
      _ ≤ ∑ l, 64 * ∑ j, C j l ^ 2 := by
        rw [Finset.sum_comm]
        exact Finset.sum_le_sum fun l _ => hC (fun j => C j l)
      _ = 64 * ∑ j, ∑ l, C j l ^ 2 := by rw [← Finset.mul_sum, Finset.sum_comm]
      _ ≤ 64 * ∑ _ : Fin n, (64 : ℝ) :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => hd j) (by norm_num)
      _ = _ := by
        simp
        ring
  let F (a : Fin n → ℝ) := (∑ j, gaussianDot (C j) a ^ 2) / n
  have hmem : MemLp F 2 (stdPi n) := by
    simpa only [F, div_eq_mul_inv] using
      (memLp_finsetSum Finset.univ (fun j _ => gaussianDot_square_memLp (C j))).mul_const (n : ℝ)⁻¹
  have hmean : (∫ a, F a ∂stdPi n) = (∑ j, ∑ i, C j i ^ 2) / n := by
    dsimp [F]
    rw [integral_div, integral_finsetSum _ (fun j _ => gaussianDot_pow_integrable (C j) 2)]
    simp only [gaussianDot_square_mean]
  have hvar : Var[F; stdPi n] ≤ 8192 / n := by
    change Var[fun a => (∑ j, gaussianDot (C j) a ^ 2) * (n : ℝ)⁻¹; stdPi n] ≤ _
    rw [variance_mul_const, variance_fun_sum (fun j => gaussianDot_square_memLp (C j))]
    simp only [gaussianDot_square_covariance, ← Finset.mul_sum]
    calc
      _ ≤ (2 * (64 ^ 2 * n)) * (n : ℝ)⁻¹ ^ 2 := by gcongr
      _ = _ := by
        field_simp
        ring
  have hb := meas_ge_le_variance_div_sq hmem hδ
  rw [hmean] at hb
  exact hb.trans (ENNReal.ofReal_le_ofReal (by
    calc
      _ ≤ (8192 / n) / δ ^ 2 := div_le_div_of_nonneg_right hvar (sq_nonneg _)
      _ = _ := by ring))


end

end TensorEngine.UniformInTime.Tanh
