/- Even moments of a shifted Gaussian vector (a derivative-free recurrence): for g ~ N(0, I_n) and
   S = |z + a g|², M_j = E S^j satisfies M_(j+1) ≤ (|z|² + 2a²(n + 2j)) M_j (`shiftMoment_succ_le`): write
   S^(j+1) = Σ_i z_i Y_i S^j + a Σ_i g_i Y_i S^j (Y = z + a g), bound the first sum by (|z|² S^j + S^(j+1))/2 and
   evaluate the second by Stein's identity on Y_i S^j. Hence M_k ≤ (|z|² + 2a²(n + 2k))^k (`gauss_shift_even`). -/
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.TrainedDeep.InitMoments

open MeasureTheory Finset

namespace TensorEngine.Rules.TrainedDeep

variable {n : ℕ}

lemma continuous_sumSq : Continuous (Ops.sumSq n : (Fin n → ℝ) → ℝ) := by
  rw [show (Ops.sumSq n : (Fin n → ℝ) → ℝ) = fun x => ∑ i, x i ^ 2 from funext (Ops.sumSq_eq n)]
  fun_prop

lemma sumSq_shift (z g : Fin n → ℝ) (a : ℝ) : Ops.sumSq n (z + a • g) = ∑ i, (z i + a * g i) ^ 2 := by
  simp [Ops.sumSq_eq]

/-- The growth bound w = (n + 1)(1 + ‖z‖ + |a|)²(1 + ‖g‖)² ≥ 1 of 1 + ‖g‖, |z + a g|² and each (z_i + a g_i)². -/
lemma shift_growth (z g : Fin n → ℝ) (a : ℝ) :
    1 ≤ (n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2 ∧ 1 + ‖g‖ ≤ (n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2 ∧
      Ops.sumSq n (z + a • g) ≤ (n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2 ∧
      ∀ i, (z i + a * g i) ^ 2 ≤ (n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2 := by
  have hc : 1 ≤ 1 + ‖z‖ + |a| := by linarith [norm_nonneg z, abs_nonneg a]
  have hT : 1 ≤ 1 + ‖g‖ := le_add_of_nonneg_right (norm_nonneg g)
  have hn : (1 : ℝ) ≤ n + 1 := le_add_of_nonneg_left n.cast_nonneg
  have hcT : 1 ≤ (1 + ‖z‖ + |a|) * (1 + ‖g‖) := one_le_mul_of_one_le_of_one_le hc hT
  have hw : ((1 + ‖z‖ + |a|) * (1 + ‖g‖)) ^ 2 ≤ (n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2 := by
    rw [mul_pow, mul_assoc]
    exact le_mul_of_one_le_left (by positivity) hn
  have hY : ∀ i, |z i + a * g i| ≤ (1 + ‖z‖ + |a|) * (1 + ‖g‖) := fun i => by
    have hz : |z i| ≤ ‖z‖ := by simpa using norm_le_pi_norm z i
    have hg : |g i| ≤ ‖g‖ := by simpa using norm_le_pi_norm g i
    calc |z i + a * g i| ≤ |z i| + |a| * |g i| := (abs_add_le _ _).trans_eq (by rw [abs_mul])
      _ ≤ _ := by nlinarith [norm_nonneg z, norm_nonneg g, abs_nonneg a, abs_nonneg (g i), abs_nonneg (z i)]
  have hY2 : ∀ i, (z i + a * g i) ^ 2 ≤ ((1 + ‖z‖ + |a|) * (1 + ‖g‖)) ^ 2 := fun i =>
    sq_le_sq' (abs_le.1 (hY i)).1 (abs_le.1 (hY i)).2
  refine ⟨(one_le_pow₀ hcT).trans hw, ?_, ?_, fun i => (hY2 i).trans hw⟩
  · calc 1 + ‖g‖ ≤ (1 + ‖z‖ + |a|) * (1 + ‖g‖) := le_mul_of_one_le_left (by linarith) hc
      _ ≤ ((1 + ‖z‖ + |a|) * (1 + ‖g‖)) ^ 2 := by nlinarith
      _ ≤ _ := hw
  · rw [sumSq_shift]
    calc ∑ i, (z i + a * g i) ^ 2 ≤ ∑ _i : Fin n, ((1 + ‖z‖ + |a|) * (1 + ‖g‖)) ^ 2 :=
          sum_le_sum fun i _ => hY2 i
      _ = n * ((1 + ‖z‖ + |a|) * (1 + ‖g‖)) ^ 2 := by simp
      _ ≤ _ := by
        rw [mul_pow, ← mul_assoc]
        gcongr
        linarith

lemma continuous_shift (z : Fin n → ℝ) (a : ℝ) : Continuous fun g : Fin n → ℝ => Ops.sumSq n (z + a • g) :=
  continuous_sumSq.comp (by fun_prop)

/-- The terms of the recurrence are bounded by powers of w (`shift_growth`). -/
lemma shift_terms (z g : Fin n → ℝ) (a : ℝ) (j : ℕ) (i : Fin n) :
    |g i| ≤ (n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2 ∧
      |z i + a * g i| * Ops.sumSq n (z + a • g) ^ j ≤ ((n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2) ^ (j + 1) ∧
      (z i + a * g i) ^ 2 * Ops.sumSq n (z + a • g) ^ (j - 1)
        ≤ ((n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2) ^ (j + 1) ∧
      Ops.sumSq n (z + a • g) ^ j ≤ ((n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2) ^ (j + 1) := by
  obtain ⟨w1, hwT, hwS, hwY⟩ := shift_growth z g a
  set w := (n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2
  have hS0 := Ops.sumSq_nonneg n (z + a • g)
  have hSj : Ops.sumSq n (z + a • g) ^ j ≤ w ^ j := pow_le_pow_left₀ hS0 hwS j
  have hYw : |z i + a * g i| ≤ w := by
    nlinarith [sq_abs (z i + a * g i), sq_nonneg (|z i + a * g i| - 1), hwY i]
  have hS1 : Ops.sumSq n (z + a • g) ^ (j - 1) ≤ w ^ j :=
    (pow_le_pow_left₀ hS0 hwS _).trans (pow_le_pow_right₀ w1 (Nat.sub_le j 1))
  refine ⟨?_, (mul_le_mul hYw hSj (pow_nonneg hS0 j) (by linarith)).trans_eq (pow_succ' w j).symm,
    (mul_le_mul (hwY i) hS1 (pow_nonneg hS0 _) (by linarith)).trans_eq (pow_succ' w j).symm,
    hSj.trans (pow_le_pow_right₀ w1 j.le_succ)⟩
  have hg : |g i| ≤ ‖g‖ := by simpa using norm_le_pi_norm g i
  linarith

/-- A continuous function bounded by K w^m (w as in `shift_growth`) is integrable under N(0, I_n). -/
lemma integrable_of_shift_growth (z : Fin n → ℝ) (a : ℝ) {f : (Fin n → ℝ) → ℝ} (hf : Continuous f) {K : ℝ} {m : ℕ}
    (h : ∀ g, |f g| ≤ K * ((n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2) ^ m) :
    Integrable f (Programs.stdPi n) :=
  Programs.integrable_stdPi_of_growth hf.aestronglyMeasurable (C := K * ((n + 1) * (1 + ‖z‖ + |a|) ^ 2) ^ m)
    (r := 2 * m) fun g => (h g).trans_eq (by
      rw [mul_pow, ← pow_mul]
      ring)

/-- Stein's identity on f_i = Y_i S^j (Y = z + a g, S = |Y|²): E[g_i f_i] = E[∂_i f_i] = a E[2j Y_i² S^(j-1) + S^j]. -/
lemma stein_shift (z : Fin n → ℝ) (a : ℝ) (j : ℕ) (i : Fin n) :
    Integrable (fun g => a * (2 * j * ((z i + a * g i) ^ 2 * Ops.sumSq n (z + a • g) ^ (j - 1))
        + Ops.sumSq n (z + a • g) ^ j))
      (Programs.stdPi n) ∧
    ∫ g, g i * ((z i + a * g i) * Ops.sumSq n (z + a • g) ^ j) ∂Programs.stdPi n =
      ∫ g, a * (2 * j * ((z i + a * g i) ^ 2 * Ops.sumSq n (z + a • g) ^ (j - 1)) + Ops.sumSq n (z + a • g) ^ j)
        ∂Programs.stdPi n := by
  have hY : ∀ l (g : Fin n → ℝ),
      HasFDerivAt (fun g : Fin n → ℝ => z l + a * g l) (a • ContinuousLinearMap.proj l) g :=
    fun l g => ((hasFDerivAt_apply (𝕜 := ℝ) (F' := fun _ : Fin n => ℝ) l g).const_mul a).const_add (z l)
  have hS : ∀ g : Fin n → ℝ, HasFDerivAt (fun g => Ops.sumSq n (z + a • g))
      (∑ l, (2 • (z l + a * g l) ^ (2 - 1)) • a • ContinuousLinearMap.proj l) g := fun g => by
    simp_rw [sumSq_shift]
    exact HasFDerivAt.fun_sum fun l _ => (hY l g).pow 2
  obtain ⟨F, hF, hev⟩ : ∃ F : (Fin n → ℝ) → (Fin n → ℝ) →L[ℝ] ℝ,
      (∀ g, HasFDerivAt (fun g => (z i + a * g i) * Ops.sumSq n (z + a • g) ^ j) (F g) g) ∧
      ∀ g, F g (Pi.single i 1) =
        a * (2 * j * ((z i + a * g i) ^ 2 * Ops.sumSq n (z + a • g) ^ (j - 1)) + Ops.sumSq n (z + a • g) ^ j) :=
    ⟨_, fun g => (hY i g).fun_mul ((hS g).pow j),
      fun g => by
        simp [Pi.single_apply, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff]
        ring⟩
  have hb : ∀ {f : (Fin n → ℝ) → ℝ}, (∀ g, |f g| ≤ (1 + |a|) * (1 + 2 * j)
      * ((n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2) ^ (j + 1)) →
      ∀ g, |f g| ≤ (1 + |a|) * (1 + 2 * j) * ((n + 1) * (1 + ‖z‖ + |a|) ^ 2) ^ (j + 1) * (1 + ‖g‖) ^ (2 * (j + 1)) :=
    fun h g => (h g).trans_eq (by
      rw [mul_pow, ← pow_mul]
      ring)
  have hj : (0 : ℝ) ≤ j := j.cast_nonneg
  have hC : 1 ≤ (1 + |a|) * (1 + 2 * j) :=
    one_le_mul_of_one_le_of_one_le (by linarith [abs_nonneg a]) (by linarith)
  have hfb : ∀ g : Fin n → ℝ, |(z i + a * g i) * Ops.sumSq n (z + a • g) ^ j| ≤ (1 + |a|) * (1 + 2 * j)
      * ((n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2) ^ (j + 1) := fun g => by
    obtain ⟨-, hf, -, -⟩ := shift_terms z g a j i
    rw [abs_mul, abs_of_nonneg (pow_nonneg (Ops.sumSq_nonneg n _) j)]
    exact hf.trans (le_mul_of_one_le_left (by positivity) hC)
  have hdb : ∀ g : Fin n → ℝ,
      |a * (2 * j * ((z i + a * g i) ^ 2 * Ops.sumSq n (z + a • g) ^ (j - 1)) + Ops.sumSq n (z + a • g) ^ j)|
        ≤ (1 + |a|) * (1 + 2 * j) * ((n + 1) * (1 + ‖z‖ + |a|) ^ 2 * (1 + ‖g‖) ^ 2) ^ (j + 1) := fun g => by
    obtain ⟨-, -, hY2, hSj⟩ := shift_terms z g a j i
    have hS0 := Ops.sumSq_nonneg n (z + a • g)
    rw [abs_mul, abs_of_nonneg (add_nonneg (mul_nonneg (by positivity)
      (mul_nonneg (sq_nonneg _) (pow_nonneg hS0 _))) (pow_nonneg hS0 j))]
    refine (mul_le_mul (by linarith [abs_nonneg a] : |a| ≤ 1 + |a|) (?_ : _ ≤ (1 + 2 * (j : ℝ)) * _) (by positivity)
      (by positivity)).trans_eq (mul_assoc _ _ _).symm
    nlinarith [mul_le_mul_of_nonneg_left hY2 (by positivity : (0 : ℝ) ≤ 2 * j)]
  have hSc := continuous_shift z a
  exact ⟨Programs.integrable_stdPi_of_growth (by fun_prop : Continuous _).aestronglyMeasurable (hb hdb),
    (Programs.stein_stdPi i hF (hb hfb) (hb fun g => (congrArg (fun x => |x|) (hev g)).trans_le (hdb g))).trans
      (by simp only [hev])⟩

/-- `shiftMoment_succ_le`'s pointwise step: S^(j+1) ≤ (|z|² S^j + S^(j+1))/2 + a Σ_i g_i Y_i S^j. -/
lemma shiftPow_succ_le (z g : Fin n → ℝ) (a : ℝ) (j : ℕ) :
    Ops.sumSq n (z + a • g) ^ (j + 1)
      ≤ (Ops.sumSq n z * Ops.sumSq n (z + a • g) ^ j + Ops.sumSq n (z + a • g) ^ (j + 1)) / 2
      + a * ∑ i, g i * ((z i + a * g i) * Ops.sumSq n (z + a • g) ^ j) := by
  have hsplit : Ops.sumSq n (z + a • g) ^ (j + 1) = (∑ i, z i * (z i + a * g i)) * Ops.sumSq n (z + a • g) ^ j
      + a * ∑ i, g i * ((z i + a * g i) * Ops.sumSq n (z + a • g) ^ j) := by
    rw [pow_succ']
    nth_rewrite 1 [sumSq_shift]
    rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hzY : ∑ i, z i * (z i + a * g i) ≤ (Ops.sumSq n z + Ops.sumSq n (z + a • g)) / 2 := by
    rw [sumSq_shift, Ops.sumSq_eq, ← Finset.sum_add_distrib, Finset.sum_div]
    exact Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (z i - (z i + a * g i))]
  have h := mul_le_mul_of_nonneg_right hzY (pow_nonneg (Ops.sumSq_nonneg n (z + a • g)) j)
  rw [hsplit]
  nlinarith [pow_succ' (Ops.sumSq n (z + a • g)) j]

lemma integrable_shiftPow (z : Fin n → ℝ) (a : ℝ) (k : ℕ) :
    Integrable (fun g => Ops.sumSq n (z + a • g) ^ k) (Programs.stdPi n) :=
  integrable_of_shift_growth z a ((continuous_shift z a).pow k) (K := 1) (m := k) fun g => by
    rw [one_mul, abs_of_nonneg (pow_nonneg (Ops.sumSq_nonneg n _) k)]
    exact pow_le_pow_left₀ (Ops.sumSq_nonneg n _) (shift_growth z g a).2.2.1 k

/-- **The moment recurrence**: E S^(j+1) ≤ (|z|² + 2a²(n + 2j)) E S^j for S = |z + a g|², g ~ N(0, I_n). -/
theorem shiftMoment_succ_le (z : Fin n → ℝ) (a : ℝ) (j : ℕ) :
    ∫ g, Ops.sumSq n (z + a • g) ^ (j + 1) ∂Programs.stdPi n
      ≤ (Ops.sumSq n z + 2 * a ^ 2 * ((n : ℝ) + 2 * j)) * ∫ g, Ops.sumSq n (z + a • g) ^ j ∂Programs.stdPi n := by
  have hpow := integrable_shiftPow z a
  have hSc := continuous_shift z a
  have hgf : ∀ i, Integrable (fun g => g i * ((z i + a * g i) * Ops.sumSq n (z + a • g) ^ j)) (Programs.stdPi n) :=
    fun i => integrable_of_shift_growth z a (by fun_prop) (K := 1) (m := j + 2) fun g => by
      obtain ⟨hg, hf, -, -⟩ := shift_terms z g a j i
      rw [one_mul, abs_mul, abs_mul, abs_of_nonneg (pow_nonneg (Ops.sumSq_nonneg n _) j)]
      exact (mul_le_mul hg hf (mul_nonneg (abs_nonneg _) (pow_nonneg (Ops.sumSq_nonneg n _) j))
        (by positivity)).trans_eq
        (pow_succ' _ (j + 1)).symm
  have hstein : ∑ i, ∫ g, g i * ((z i + a * g i) * Ops.sumSq n (z + a • g) ^ j) ∂Programs.stdPi n
      = a * ((n : ℝ) + 2 * j) * ∫ g, Ops.sumSq n (z + a • g) ^ j ∂Programs.stdPi n := by
    rw [Finset.sum_congr rfl fun i _ => (stein_shift z a j i).2,
      ← integral_finsetSum _ fun i _ => (stein_shift z a j i).1, ← integral_const_mul]
    refine integral_congr_ae (ae_of_all _ fun g => ?_)
    have hjS : (j : ℝ) * (Ops.sumSq n (z + a • g) ^ (j - 1) * Ops.sumSq n (z + a • g))
        = j * Ops.sumSq n (z + a • g) ^ j := by
      cases j with
      | zero => simp
      | succ k => rw [Nat.add_sub_cancel, ← pow_succ]
    simp only [mul_add, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, ← sumSq_shift,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    linear_combination 2 * a * hjS
  have i1 : Integrable (fun g => Ops.sumSq n z * Ops.sumSq n (z + a • g) ^ j + Ops.sumSq n (z + a • g) ^ (j + 1))
      (Programs.stdPi n) := ((hpow j).const_mul _).add (hpow (j + 1))
  have i2 : Integrable (fun g => a * ∑ i, g i * ((z i + a * g i) * Ops.sumSq n (z + a • g) ^ j)) (Programs.stdPi n) :=
    (integrable_finsetSum _ fun i _ => hgf i).const_mul a
  have h := integral_mono (hpow (j + 1)) ((i1.div_const 2).add i2) (shiftPow_succ_le z · a j)
  simp only [Pi.add_apply] at h
  rw [integral_add (i1.div_const 2) i2, integral_div, integral_add ((hpow j).const_mul _) (hpow (j + 1)),
    integral_const_mul, integral_const_mul, integral_finsetSum _ fun i _ => hgf i, hstein] at h
  linarith

/-- For g ~ N(0, I_n), E |z + a g|^(2k) ≤ (|z|² + 2a²(n + 2k))^k (and the moment is finite). -/
theorem gauss_shift_even (z : Fin n → ℝ) (a : ℝ) (k : ℕ) :
    Integrable (fun g => Ops.sumSq n (z + a • g) ^ k) (Programs.stdPi n) ∧
      ∫ g, Ops.sumSq n (z + a • g) ^ k ∂Programs.stdPi n ≤ (Ops.sumSq n z + 2 * a ^ 2 * ((n : ℝ) + 2 * k)) ^ k := by
  refine ⟨integrable_shiftPow z a k, ?_⟩
  induction k with
  | zero => simp
  | succ k ih =>
    have hc : 0 ≤ Ops.sumSq n z + 2 * a ^ 2 * ((n : ℝ) + 2 * k) := add_nonneg (Ops.sumSq_nonneg n z) (by positivity)
    have hmono : Ops.sumSq n z + 2 * a ^ 2 * ((n : ℝ) + 2 * k)
        ≤ Ops.sumSq n z + 2 * a ^ 2 * ((n : ℝ) + 2 * (k + 1 : ℕ)) := by
      push_cast
      nlinarith [sq_nonneg a]
    calc ∫ g, Ops.sumSq n (z + a • g) ^ (k + 1) ∂Programs.stdPi n
        ≤ (Ops.sumSq n z + 2 * a ^ 2 * ((n : ℝ) + 2 * k)) * (Ops.sumSq n z + 2 * a ^ 2 * ((n : ℝ) + 2 * k)) ^ k :=
          (shiftMoment_succ_le z a k).trans (mul_le_mul_of_nonneg_left ih hc)
      _ ≤ _ := (pow_succ' _ _).symm.trans_le (pow_le_pow_left₀ hc hmono _)

end TensorEngine.Rules.TrainedDeep
