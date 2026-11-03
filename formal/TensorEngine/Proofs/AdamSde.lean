/- Proofs for `tensor_engine/claims/adam_sde.py`: one coordinate of the Adam step under iid N(0, 1) gradient
   innovations, for general weight rows (helpers in `AdamSde/`), and its identification with the executed
   `Ops.adamUpdate`. -/
import TensorEngine.Generated.AdamSde
import TensorEngine.Proofs.AdamSde.Early
import TensorEngine.Proofs.AdamSde.Efree
import TensorEngine.Proofs.AdamSde.Fourth
import TensorEngine.Proofs.AdamSde.Lambda
import TensorEngine.Proofs.AdamSde.NegMoment
import TensorEngine.Proofs.AdamSde.Shift
import TensorEngine.Proofs.AdamSdeLimit.Columns

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open AdamSde

theorem adam_sde_scale_invariance_identity_holds : adam_sde_scale_invariance_identity := by
  intro n a c ξ f s e hs
  have hx : ∀ k, f + s * ξ k = s * (f / s + ξ k) := fun k => by field_simp
  simp_rw [hx, mul_pow]
  have h1 : ∑ k, a k * (s * (f / s + ξ k)) = s * ∑ k, a k * (f / s + ξ k) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by ring
  have h2 : ∑ k, c k * (s ^ 2 * (f / s + ξ k) ^ 2) = s ^ 2 * ∑ k, c k * (f / s + ξ k) ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by ring
  rw [h1, h2, Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq hs.le,
    show s * Real.sqrt (∑ k, c k * (f / s + ξ k) ^ 2) + e * s
      = s * (Real.sqrt (∑ k, c k * (f / s + ξ k) ^ 2) + e) by ring,
    mul_div_mul_left _ _ hs.ne']

theorem adam_sde_centring_identity_holds : adam_sde_centring_identity := by
  intro Ω _ _ n μ _ ξ a c e h1 hs hind hlaw he u
  have hmeas : ∀ r, Measurable fun x : Fin n → ℝ => upd a c e (fun k => r + x k) := fun r =>
    (measurable_upd a c e).comp (by fun_prop)
  have hint : ∀ r, ∫ ω, u r ω = ∫ x, upd a c e (fun k => r + x k) ∂Measure.pi μ := fun r =>
    integral_vec hind hlaw (hmeas r)
  have hodd : ∀ r, ∫ ω, u (-r) ω = -∫ ω, u r ω := fun r => by
    rw [hint, hint, ← integral_flip hs (fun _ => True), ← integral_neg]
    congr 1
    funext x
    simp only [upd, flip_apply, ite_true, ← neg_div]
    congr 1
    · rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun k _ => by ring
    · congr 2
      exact Finset.sum_congr rfl fun k _ => by ring
  refine ⟨fun r => integrable_vec hind hlaw (integrable_upd_shift_pi h1 a c he r), hodd, ?_⟩
  have h := hodd 0
  rw [neg_zero] at h
  linarith

theorem adam_sde_cross_covariance_identity_holds : adam_sde_cross_covariance_identity := by
  intro Ω _ _ n μ _ ξ a₁ c₁ a₂ c₂ e h2 hs hind hlaw he ψ u
  have h1 := integrable_id_of_sq h2
  set β : (Fin n → ℝ) → (Fin n → ℝ) → Fin n → (Fin n → ℝ) → ℝ := fun a c k y => a k * psi c e y
  have hβm : ∀ a c k, Measurable (β a c k) := fun a c k => (measurable_psi c e).const_mul _
  have hβb : ∀ a c k y, |β a c k y| ≤ (∑ j, |a j|) * (1 / e) := fun a c k y => by
    rw [abs_mul]
    exact mul_le_mul (Finset.single_le_sum (fun j _ => abs_nonneg (a j)) (Finset.mem_univ k))
      (abs_psi_le c he y) (abs_nonneg _) (Finset.sum_nonneg fun j _ => abs_nonneg _)
  set G : (Fin n → ℝ) → (Fin n → ℝ) → (Fin n → ℝ) → ℝ := fun a c x => ∑ k, x k * β a c k (sqv x)
  have hGm : ∀ a c, Measurable (G a c) := fun a c => Finset.measurable_sum _ fun k _ =>
    (measurable_pi_apply k).mul ((hβm a c k).comp measurable_sqv)
  have hu : ∀ a c, u a c = fun ω => G a c (fun k => ξ k ω) := fun a c => by
    funext ω
    simp only [u, ψ, G, β, psi, sqv, Finset.sum_mul]
    exact Finset.sum_congr rfl fun k _ => by ring
  have hcov : covariance (u a₁ c₁) (u a₂ c₂) volume =
      ∑ k, a₁ k * a₂ k * ∫ ω, ξ k ω ^ 2 * ψ c₁ ω * ψ c₂ ω := by
    rw [hu, hu, (hasLaw_vec hind hlaw).covariance_fun_comp (hGm a₁ c₁).aemeasurable (hGm a₂ c₂).aemeasurable,
      covariance, integral_odd_sum hs h1 _ (hβm a₁ c₁) (hβb a₁ c₁), integral_odd_sum hs h1 _ (hβm a₂ c₂) (hβb a₂ c₂)]
    simp only [sub_zero]
    rw [integral_odd_mul hs h2 _ _ (hβm a₁ c₁) (hβm a₂ c₂) (hβb a₁ c₁) (hβb a₂ c₂)]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hv : ∫ ω, ξ k ω ^ 2 * ψ c₁ ω * ψ c₂ ω =
        ∫ x, x k ^ 2 * psi c₁ e (sqv x) * psi c₂ e (sqv x) ∂Measure.pi fun _ : Fin n => μ :=
      integral_vec hind hlaw (F := fun x => x k ^ 2 * psi c₁ e (sqv x) * psi c₂ e (sqv x))
        ((((measurable_pi_apply k).pow_const 2).mul ((measurable_psi c₁ e).comp measurable_sqv)).mul
          ((measurable_psi c₂ e).comp measurable_sqv))
    rw [hv, ← integral_const_mul]
    congr 1
    funext x
    simp only [β]
    ring
  refine ⟨fun φ B i j hφ hB hij => ?_, hcov, fun hnn => ?_⟩
  · refine ⟨integrable_vec hind hlaw (F := fun x => x i * x j * φ (sqv x))
      (integrable_coord_mul h2 (φ := fun x => φ (sqv x)) (hφ.comp measurable_sqv) (fun x => hB _) i j), ?_⟩
    exact (integral_vec hind hlaw (F := fun x => x i * x j * φ (sqv x))
      (((measurable_pi_apply i).mul (measurable_pi_apply j)).mul (hφ.comp measurable_sqv))).trans
      (integral_cross hs φ hij)
  · rw [hcov]
    refine Finset.sum_nonneg fun k _ => mul_nonneg (hnn k) (integral_nonneg fun ω => ?_)
    have h1 : 0 ≤ ψ c₁ ω := by simp only [ψ]; positivity
    have h2 : 0 ≤ ψ c₂ ω := by simp only [ψ]; positivity
    positivity

theorem adam_sde_susceptibility_identity_holds : adam_sde_susceptibility_identity := by
  intro Ω _ _ n ξ a c e hind hlaw he u
  have hshift : ∀ r, Measurable fun (x : Fin n → ℝ) (k : Fin n) => x k + r := fun r => by fun_prop
  have hR : (fun r => ∫ ω, u r ω) = fun r => ∫ x, upd a c e (fun k => x k + r) ∂γ n :=
    funext fun r => integral_step_vec hind hlaw a c e r
  have hD : ∀ r, ∫ ω, u r ω * ∑ k, ξ k ω = ∫ x, upd a c e (fun k => x k + r) * ∑ k, x k ∂γ n := fun r => by
    rw [← integral_vec hind hlaw (F := fun x => upd a c e (fun k => x k + r) * ∑ k, x k)
      (((measurable_upd a c e).comp (hshift r)).mul (by fun_prop : Measurable fun x : Fin n → ℝ => ∑ k, x k))]
    congr 1
    funext ω
    simp only [u, upd, add_comm]
  refine ⟨fun r => ?_, ?_⟩
  · rw [hR, hD]
    exact hasDerivAt_R a c he r
  · have h := hasDerivAt_R a c he (n := n) 0
    simp only [add_zero] at h
    rw [hR]
    convert h using 1
    rw [integral_upd_mul_sum a c he]
    refine Finset.sum_congr rfl fun k _ => ?_
    congr 1
    exact integral_vec hind hlaw (F := fun x => x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e)) (by fun_prop)

/-- J = E D(ξ): the susceptibility is the mean pathwise derivative (both are R'(0)). -/
lemma susceptibility_eq_stepD {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    {ξ : Fin n → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) (gaussianReal 0 1)) {a c : Fin n → ℝ}
    {e : ℝ} (he : 0 < e) (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0) (ha : ∑ k, a k = 1)
    (hc : ∑ k, c k = 1) :
    ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e) =
      ∫ x, stepD a c e (fun k => x k + 0) ∂γ n := by
  have hR : (fun r => ∫ ω, (∑ k, a k * (r + ξ k ω)) / (Real.sqrt (∑ k, c k * (r + ξ k ω) ^ 2) + e)) =
      fun r => ∫ x, upd a c e (fun k => x k + r) ∂γ n := funext (integral_step_vec hind hlaw a c e)
  have hder := hasDerivAt_mean he hc0 hac ha hc 0
  rw [← hR] at hder
  exact (adam_sde_susceptibility_identity_holds n ξ a c e hind hlaw he).2.unique hder

theorem adam_sde_linear_response_identity_holds : adam_sde_linear_response_identity := by
  intro Ω _ _ n ξ a c e hind hlaw he hc0 hac ha hc u J r
  have hR : ∀ r, ∫ ω, u r ω = ∫ x, upd a c e (fun k => x k + r) ∂γ n := integral_step_vec hind hlaw a c e
  have hu0 : ∫ ω, u 0 ω = 0 := (adam_sde_centring_identity_holds n (fun _ => N1) ξ a c e
    (fun _ => by simpa using integrable_pow_gauss 1) (fun _ => gauss_symm) hind hlaw he).2.2
  have hJ : J = ∫ x, stepD a c e (fun k => x k + 0) ∂γ n := susceptibility_eq_stepD hind hlaw he hc0 hac ha hc
  have h := response_bound he hc0 hac ha hc 0 r
  rw [← hR 0, hu0, ← hJ] at h
  simp only [add_zero, sub_zero] at h
  rwa [← hR r, mul_comm r] at h

theorem adam_sde_susceptibility_bounds_identity_holds : adam_sde_susceptibility_bounds_identity := by
  intro Ω _ _ n ξ a c e hind hlaw he ha0 hc0 ha hc J
  set I : Fin n → ℝ := fun k => ∫ x, x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e) ∂γ n
  have hJ : J = ∑ k, a k * I k := Finset.sum_congr rfl fun k _ => by
    congr 1
    exact integral_vec hind hlaw (F := fun x => x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e)) (by fun_prop)
  have hb := fun k => suscept_bounds c hc0 hc he k
  set C := Real.sqrt 6 * Real.sqrt (∑ k, c k ^ 2) / (e * (1 + e))
  rw [hJ]
  refine ⟨Finset.sum_le_sum fun k _ => ?_, ?_, ?_, fun hac => ?_⟩
  · rw [div_eq_mul_one_div]
    exact mul_le_mul_of_nonneg_left (hb k).1 (ha0 k)
  · calc ∑ k, a k * I k ≤ ∑ k, a k * (1 / e) :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hb k).2.1 (ha0 k)
      _ = 1 / e := by rw [← Finset.sum_mul, ha, one_mul]
  · have hs : ∑ k, a k * I k - 1 / (1 + e) = ∑ k, a k * (I k - 1 / (1 + e)) := by
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, ha, one_mul]
    rw [hs]
    calc |∑ k, a k * (I k - 1 / (1 + e))| ≤ ∑ k, |a k * (I k - 1 / (1 + e))| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ k, a k * C := Finset.sum_le_sum fun k _ => by
          rw [abs_mul, abs_of_nonneg (ha0 k)]
          exact mul_le_mul_of_nonneg_left (hb k).2.2 (ha0 k)
      _ = C := by rw [← Finset.sum_mul, ha, one_mul]
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    by_cases hk : c k = 0
    · simp [hac k hk, hk]
    · calc a k * I k ≤ a k * (Real.sqrt (2 / Real.pi) / Real.sqrt (c k)) :=
            mul_le_mul_of_nonneg_left (suscept_upper c hc0 he (lt_of_le_of_ne (hc0 k) (Ne.symm hk))) (ha0 k)
        _ = Real.sqrt (2 / Real.pi) * (a k / Real.sqrt (c k)) := by ring

theorem adam_sde_denominator_second_moment_identity_holds : adam_sde_denominator_second_moment_identity := by
  intro Ω _ _ n ξ c r hind hlaw hc V
  have h2 : ∫ ω, (V ω - (1 + r ^ 2)) ^ 2 = (2 + 4 * r ^ 2) * ∑ k, c k ^ 2 := by
    rw [integral_vec hind hlaw (F := fun x => (∑ k, c k * (r + x k) ^ 2 - (1 + r ^ 2)) ^ 2) (by fun_prop),
      integral_V_sq c hc r]
  refine ⟨h2, ?_⟩
  have hr : 0 < 1 + r ^ 2 := by positivity
  have hn : ∀ ω, (V ω / (1 + r ^ 2) - 1) ^ 2 = (V ω - (1 + r ^ 2)) ^ 2 / (1 + r ^ 2) ^ 2 := fun ω => by
    field_simp
  simp_rw [hn]
  rw [integral_div, h2, div_le_iff₀ (by positivity)]
  have hs : 0 ≤ ∑ k, c k ^ 2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  nlinarith [mul_nonneg hs (pow_nonneg (sq_nonneg r) 2)]

theorem adam_sde_denominator_fourth_moment_identity_holds : adam_sde_denominator_fourth_moment_identity := by
  intro Ω _ _ n ξ c r hind hlaw hc V
  have h4 : ∫ ω, (V ω - (1 + r ^ 2)) ^ 4 =
      48 * (1 + 4 * r ^ 2) * ∑ k, c k ^ 4 + 12 * (1 + 2 * r ^ 2) ^ 2 * (∑ k, c k ^ 2) ^ 2 := by
    rw [integral_vec hind hlaw (F := fun x => (∑ k, c k * (r + x k) ^ 2 - (1 + r ^ 2)) ^ 4) (by fun_prop),
      integral_V_four c hc r]
  refine ⟨h4, ?_⟩
  have hr : 0 < 1 + r ^ 2 := by positivity
  have hn : ∀ ω, (V ω / (1 + r ^ 2) - 1) ^ 4 = (V ω - (1 + r ^ 2)) ^ 4 / (1 + r ^ 2) ^ 4 := fun ω => by
    field_simp
  simp_rw [hn]
  rw [integral_div, h4, div_le_iff₀ (by positivity)]
  have h4s : 0 ≤ ∑ k, c k ^ 4 := Finset.sum_nonneg fun k _ => by positivity
  have h2s : 0 ≤ (∑ k, c k ^ 2) ^ 2 := sq_nonneg _
  have hr2 := sq_nonneg r
  have a1 : 1 + 4 * r ^ 2 ≤ (1 + r ^ 2) ^ 4 := by nlinarith [pow_nonneg hr2 2, pow_nonneg hr2 3, pow_nonneg hr2 4]
  have a2 : (1 + 2 * r ^ 2) ^ 2 ≤ (1 + r ^ 2) ^ 4 := by
    nlinarith [pow_nonneg hr2 2, pow_nonneg hr2 3, pow_nonneg hr2 4]
  nlinarith [mul_le_mul_of_nonneg_left a1 h4s, mul_le_mul_of_nonneg_left a2 h2s]

theorem adam_sde_denominator_window_identity_holds : adam_sde_denominator_window_identity := by
  intro Ω _ _ n K ξ c r lam hind hlaw hc hlam V
  have hset : {ω | ∃ t, lam ≤ |V t ω / (1 + r ^ 2) - 1|} =
      ⋃ t, {ω | lam ^ 4 ≤ (V t ω / (1 + r ^ 2) - 1) ^ 4} := by
    ext ω
    simp only [Set.mem_ofPred_eq, Set.mem_iUnion]
    refine exists_congr fun t => ?_
    rw [show (V t ω / (1 + r ^ 2) - 1) ^ 4 = |V t ω / (1 + r ^ 2) - 1| ^ 4 by
      rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, pow_mul, sq_abs]]
    exact (pow_le_pow_iff_left₀ hlam.le (abs_nonneg _) (by norm_num)).symm
  rw [hset]
  refine (measureReal_iUnion_fintype_le _).trans (Finset.sum_le_sum fun t _ => ?_)
  have hr : 0 < 1 + r ^ 2 := by positivity
  have hint : Integrable (fun ω => (V t ω / (1 + r ^ 2) - 1) ^ 4) := by
    have hV : ∀ x : Fin n → ℝ, ((∑ k, c t k * (r + x k) ^ 2) / (1 + r ^ 2) - 1) ^ 4 =
        (∑ k, c t k * wfun r (x k)) ^ 4 / (1 + r ^ 2) ^ 4 := fun x => by
      rw [← sum_c_wfun (c t) (hc t) r x]
      field_simp
    exact integrable_vec hind hlaw (F := fun x => ((∑ k, c t k * (r + x k) ^ 2) / (1 + r ^ 2) - 1) ^ 4)
      (by simp_rw [hV]; exact (integrable_V_four (c t) r).div_const _)
  have hm := mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun ω => by
    simp only [Pi.zero_apply]
    rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul]
    positivity) hint (lam ^ 4)
  have hb := (adam_sde_denominator_fourth_moment_identity_holds n ξ (c t) r hind hlaw (hc t)).2
  rw [le_div_iff₀ (by positivity), mul_comm]
  exact hm.trans hb

theorem adam_sde_executed_tie_identity_holds : adam_sde_executed_tie_identity := by
  intro K b1 b2 f s e ξ hb10 hb11 hb20 hb21 hs a c
  refine ⟨emaRow_nonneg hb10 hb11, sum_emaRow hb10 hb11, emaRow_nonneg hb20 hb21, sum_emaRow hb20 hb21,
    fun hb2 t k h => emaRow_eq_zero hb2 hb21 t k h, fun t => ?_⟩
  show _ = (∑ k, emaRow b1 t k * (f / s + ξ ((k : ℕ) + 1))) /
    (Real.sqrt (∑ k, emaRow b2 t k * (f / s + ξ ((k : ℕ) + 1)) ^ 2) + e)
  rw [Ops.adamUpdate_eq, sum_emaRow_mul b1 t (fun j => f / s + ξ j),
    sum_emaRow_mul b2 t (fun j => (f / s + ξ j) ^ 2)]
  exact adam_sde_scale_invariance_identity_holds _ _ _ _ f s e hs

theorem adam_sde_ema_rho_identity_holds : adam_sde_ema_rho_identity := fun _ _ hb0 hb1 ht =>
  sum_emaWeight_sq hb0 hb1 ht

theorem adam_sde_ema_lambda_identity_holds : adam_sde_ema_lambda_identity := by
  intro K b1 b2 t hb10 hb11 hb20 hb21 a c
  have hn : 1 ≤ (t : ℕ) + 1 := by omega
  have h1 : ∑ k, a k ^ 2 / c k =
      ∑ k ∈ Finset.Icc 1 ((t : ℕ) + 1), Ops.emaWeight b1 ((t : ℕ) + 1) k ^ 2 / Ops.emaWeight b2 ((t : ℕ) + 1) k := by
    rw [← sum_window t fun k => Ops.emaWeight b1 ((t : ℕ) + 1) k ^ 2 / Ops.emaWeight b2 ((t : ℕ) + 1) k]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [a, c]
    split_ifs <;> simp
  have h2 : ∑ k, a k / Real.sqrt (c k) =
      ∑ k ∈ Finset.Icc 1 ((t : ℕ) + 1),
        Ops.emaWeight b1 ((t : ℕ) + 1) k / Real.sqrt (Ops.emaWeight b2 ((t : ℕ) + 1) k) := by
    rw [← sum_window t fun k => Ops.emaWeight b1 ((t : ℕ) + 1) k / Real.sqrt (Ops.emaWeight b2 ((t : ℕ) + 1) k)]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [a, c]
    split_ifs <;> simp
  rw [h1, h2]
  obtain ⟨l1, l2⟩ := ema_lambda_sq hb10 hb11 hb20 hb21 hn
  obtain ⟨q1, q2⟩ := ema_lambda_sqrt hb10 hb11 hb20 hb21 hn
  rw [Nat.cast_succ] at l2 q2
  exact ⟨l1, l2, q1, q2⟩

theorem adam_sde_var_m_lower_identity_holds : adam_sde_var_m_lower_identity := by
  intro n K a ha
  have hW : ∑ k, ∑ t, a t k = K := by
    rw [Finset.sum_comm]
    simp [ha]
  refine ⟨hW, ?_⟩
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin n => (1 : ℝ)) (fun k => ∑ t, a t k)
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at hcs
  rw [hW] at hcs
  exact hcs

theorem adam_sde_integrated_covariance_identity_holds : adam_sde_integrated_covariance_identity := by
  intro Ω _ _ n K ξ a c e hind hlaw he ha hc0 hc ψ S M W
  obtain ⟨hVS', hVM'⟩ := variance_steps (c := c) hind hlaw ha he
  have hVS : variance S volume = _ := hVS'
  have hVM : variance M volume = ∑ k, W k ^ 2 := hVM'
  have hcb := fun k => coord_bounds ha hc0 hc he k
  have hW0 : ∀ k, 0 ≤ W k := fun k => colW_nonneg ha k
  refine ⟨hVM, ?_, ?_, ?_, ?_, fun hac => ?_⟩
  · rw [hVS]
    exact Finset.sum_le_sum fun k _ => (hcb k).1
  · rw [hVS, Finset.sum_div]
    refine Finset.sum_le_sum fun k _ => le_trans ?_ (hcb k).1
    rw [← div_pow]
    refine pow_le_pow_left₀ (div_nonneg (hW0 k) (by positivity)) ?_ 2
    simp only [W, Finset.sum_div]
    refine Finset.sum_le_sum fun t _ => div_le_div_of_nonneg_left (ha t k) (by positivity) ?_
    have hle : c t k ≤ 1 := (hc t) ▸ Finset.single_le_sum (fun l _ => hc0 t l) (Finset.mem_univ k)
    linarith [Real.sqrt_le_sqrt (show 1 + 2 * c t k ≤ 3 by linarith)]
  · rw [hVS, Finset.sum_div]
    exact Finset.sum_le_sum fun k _ => (hcb k).2.1
  · rw [hVS, Finset.sum_div, ← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun k _ => (hcb k).2.2).trans_eq ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [show W k = colW a k from rfl, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun t _ => by ring
  · rw [hVS]
    exact Finset.sum_le_sum fun k _ => coord_upper ha hc0 he hac k

theorem adam_sde_neg_moment_identity_holds : adam_sde_neg_moment_identity := by
  intro Ω _ _ n ξ c cs r m p hind hlaw hc0 hcs hp hm hS V
  have hF : Measurable fun x : Fin n → ℝ => 1 / (∑ k, c k * (r + x k) ^ 2) ^ p := by fun_prop
  obtain ⟨hi, hle⟩ := neg_moment hc0 hcs hp hm hS r
  exact ⟨integrable_vec hind hlaw hi, (integral_vec hind hlaw hF).trans_le hle⟩

theorem adam_sde_linear_response_uniform_identity_holds : adam_sde_linear_response_uniform_identity := by
  intro Ω _ _ n ξ a c e K hind hlaw he ha0 hc0 hac ha hc hK hV u J r
  have hR : ∀ r, ∫ ω, u r ω = ∫ x, upd a c e (fun k => x k + r) ∂γ n := integral_step_vec hind hlaw a c e
  have hu0 : ∫ ω, u 0 ω = 0 := (adam_sde_centring_identity_holds n (fun _ => N1) ξ a c e
    (fun _ => by simpa using integrable_pow_gauss 1) (fun _ => gauss_symm) hind hlaw he).2.2
  have hJ : J = ∫ x, stepD a c e (fun k => x k + 0) ∂γ n := susceptibility_eq_stepD hind hlaw he hc0 hac ha hc
  have hVc : NegMomentLine c 1 K := fun s hs => by
    have hF : Measurable fun x : Fin n → ℝ => 1 / ∑ k, c k * (s + x k) ^ 2 := by fun_prop
    obtain ⟨hi, hle⟩ := hV s hs
    simpa only [pow_one] using
      (⟨integrable_of_vec hind hlaw hF hi, (integral_vec hind hlaw hF).symm.trans_le hle⟩ : _ ∧ _)
  have hJe : |J| ≤ 1 / e := by
    rw [abs_of_nonneg (Finset.sum_nonneg fun k _ => mul_nonneg (ha0 k) (integral_nonneg fun ω => by positivity))]
    exact (adam_sde_susceptibility_bounds_identity_holds n ξ a c e hind hlaw he ha0 hc0 ha hc).2.1
  rcases le_or_gt |r| 1 with hr | hr
  · have h := response_uniform he hc0 hac ha0 ha hc hK hVc hr
    rw [← hR 0, hu0, ← hJ, ← hR r, sub_zero, mul_comm r] at h
    exact h.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (sq_nonneg r))
  · have hu := abs_mean_upd_le (c := c) he ha0 ha r
    rw [← hR r] at hu
    have hr2 : 1 + 2 * |r| ≤ 3 * r ^ 2 := by nlinarith [sq_abs r]
    calc |(∫ ω, u r ω) - J * r| ≤ |∫ ω, u r ω| + |J| * |r| := (abs_sub _ _).trans_eq (by rw [abs_mul])
      _ ≤ (1 + |r|) / e + 1 / e * |r| := add_le_add hu (mul_le_mul_of_nonneg_right hJe (abs_nonneg r))
      _ = (1 + 2 * |r|) / e := by ring
      _ ≤ 3 / e * r ^ 2 := by
          rw [div_mul_eq_mul_div]
          exact div_le_div_of_nonneg_right hr2 he.le
      _ ≤ _ := mul_le_mul_of_nonneg_right (le_max_right _ _) (sq_nonneg r)

/-- The shipped β2 window as a Gaussian vector: ξ_{k+1}, k < K. -/
lemma iid_window {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {ξ : ℕ → Ω → ℝ}
    (hind : iIndepFun ξ) (hlaw : ∀ j, HasLaw (ξ j) (gaussianReal 0 1)) (K : ℕ) :
    iIndepFun (fun k : Fin K => ξ ((k : ℕ) + 1)) ∧ ∀ k : Fin K, HasLaw (ξ ((k : ℕ) + 1)) (gaussianReal 0 1) :=
  ⟨hind.precomp fun i j h => Fin.ext (by simpa using h), fun k => hlaw _⟩

theorem adam_sde_ema_linear_response_identity_holds : adam_sde_ema_linear_response_identity := by
  intro Ω _ _ ξ K b1 b2 bmin e t hind hlaw hb10 hb11 hm0 hmb hb21 he ht a c KV
  have hb20 : 0 < b2 := hm0.trans_le hmb
  obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
  have hKV : 3 * Real.exp (1 / b2) / b2 ^ 2 ≤ KV := by
    have h1 : Real.exp (1 / b2) ≤ Real.exp (1 / bmin) := Real.exp_le_exp.2 (one_div_le_one_div_of_le hm0 hmb)
    have h2 : bmin ^ 2 ≤ b2 ^ 2 := pow_le_pow_left₀ hm0.le hmb 2
    calc 3 * Real.exp (1 / b2) / b2 ^ 2 ≤ 3 * Real.exp (1 / bmin) / b2 ^ 2 := by gcongr
      _ ≤ KV := div_le_div_of_nonneg_left (by positivity) (by positivity) h2
  have hneg : ∀ r, Integrable (fun ω => 1 / ∑ k, c k * (r + ξ ((k : ℕ) + 1) ω) ^ 2) ∧
      ∫ ω, 1 / ∑ k, c k * (r + ξ ((k : ℕ) + 1) ω) ^ 2 ≤ KV := fun r => by
    have hF : Measurable fun x : Fin K → ℝ => 1 / ∑ k, emaRow b2 t k * (r + x k) ^ 2 := by fun_prop
    obtain ⟨hi, hle⟩ := ema_neg_moment hb20 hb21 le_rfl t (by omega) r
    simp only [pow_one] at hi hle
    refine ⟨integrable_vec hindζ hlawζ hi, ((integral_vec hindζ hlawζ hF).trans_le (hle.trans_eq ?_)).trans hKV⟩
    norm_num
  refine ⟨hneg, ?_⟩
  exact adam_sde_linear_response_uniform_identity_holds K (fun k ω => ξ ((k : ℕ) + 1) ω) a c e KV hindζ hlawζ he
    (emaRow_nonneg hb10 hb11 t) (emaRow_nonneg hb20.le hb21 t) (emaRow_eq_zero hb20 hb21 t)
    (sum_emaRow hb10 hb11 t) (sum_emaRow hb20.le hb21 t) (lt_of_lt_of_le (by positivity) hKV)
    fun s _ => hneg s

theorem adam_sde_ema_neg_moment_identity_holds : adam_sde_ema_neg_moment_identity := by
  intro Ω _ _ ξ b2 bmin p hind hlaw hm0 hb2 hp c Kp K t ht s
  obtain ⟨hmb, hb21⟩ := hb2 K
  obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
  have hF : Measurable fun x : Fin K → ℝ => 1 / (∑ k, emaRow (b2 K) t k * (s + x k) ^ 2) ^ p := by fun_prop
  obtain ⟨hi, hle⟩ := ema_neg_moment (hm0.trans_le hmb) hb21 hp t ht s
  have hK : ((2 * p + 1) * Real.exp (1 / b2 K) / b2 K ^ (2 * p)) ^ p / ∏ i ∈ Finset.range p, (2 * (i : ℝ) + 1)
      ≤ Kp := by
    have := hm0.trans_le hmb
    have : 0 < ∏ i ∈ Finset.range p, (2 * (i : ℝ) + 1) := Finset.prod_pos fun i _ => by positivity
    show _ ≤ ((2 * p + 1) * Real.exp (1 / bmin) / bmin ^ (2 * p)) ^ p / ∏ i ∈ Finset.range p, (2 * (i : ℝ) + 1)
    gcongr
  exact ⟨integrable_vec hindζ hlawζ hi, ((integral_vec hindζ hlawζ hF).trans_le hle).trans hK⟩

/-- J = Σ_k a_k E[ξ_k² ψ] ≤ √(3K₁) when E[1/V] ≤ K₁ at r = 0 (`sq_mul_psi_pow_le` at j = 1). -/
lemma suscept_le_efree {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    {ξ : Fin n → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) (gaussianReal 0 1)) {a c : Fin n → ℝ}
    {e : ℝ} (he : 0 < e) (ha0 : ∀ k, 0 ≤ a k) (hc0 : ∀ k, 0 ≤ c k) (hac : ∀ k, c k = 0 → a k = 0)
    (ha : ∑ k, a k = 1) {K₁ : ℝ} (hK₁ : 0 < K₁) (hi : Integrable (fun ω => 1 / ∑ k, c k * ξ k ω ^ 2))
    (hle : ∫ ω, 1 / ∑ k, c k * ξ k ω ^ 2 ≤ K₁) :
    ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e) ≤ Real.sqrt (3 * K₁) := by
  have hF : Measurable fun x : Fin n → ℝ => 1 / (∑ l, c l * x l ^ 2) ^ 1 := by fun_prop
  have hVi : Integrable (fun x : Fin n → ℝ => 1 / (∑ l, c l * x l ^ 2) ^ 1) (γ n) :=
    integrable_of_vec hind hlaw hF (by simpa only [pow_one] using hi)
  have hVK : ∫ x, 1 / (∑ l, c l * x l ^ 2) ^ 1 ∂γ n ≤ K₁ :=
    (integral_vec hind hlaw hF).symm.trans_le (by simpa only [pow_one] using hle)
  calc ∑ k, a k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e)
      ≤ ∑ k, a k * Real.sqrt (3 * K₁) := Finset.sum_le_sum fun k _ => by
        by_cases hk : c k = 0
        · simp [hac k hk]
        refine mul_le_mul_of_nonneg_left ?_ (ha0 k)
        have hI : ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c l * ξ l ω ^ 2) + e) =
            ∫ x, x k ^ 2 * psi c e (sqv x) ^ 1 ∂γ n := by
          refine Eq.trans ?_ (integral_vec hind hlaw (F := fun x => x k ^ 2 * psi c e (sqv x) ^ 1) (by
            unfold psi sqv
            fun_prop))
          congr 1
          funext ω
          simp only [psi, sqv, pow_one, mul_one_div]
        rw [hI]
        exact sq_mul_psi_pow_le hc0 he (lt_of_le_of_ne (hc0 k) (Ne.symm hk)) 1 hK₁ hVi hVK
    _ = Real.sqrt (3 * K₁) := by rw [← Finset.sum_mul, ha, one_mul]

theorem adam_sde_linear_response_efree_identity_holds : adam_sde_linear_response_efree_identity := by
  intro Ω _ _ n ξ a c e K₁ K₃ hind hlaw he ha0 hc0 hac ha hc hK₁ hK₃ hV₁ hV₃ u J
  have line : ∀ (p : ℕ) (Kp : ℝ), (∀ s, |s| ≤ 1 → Integrable (fun ω => 1 / (∑ k, c k * (s + ξ k ω) ^ 2) ^ p) ∧
      ∫ ω, 1 / (∑ k, c k * (s + ξ k ω) ^ 2) ^ p ≤ Kp) → NegMomentLine c p Kp := fun p Kp h s hs => by
    have hF : Measurable fun x : Fin n → ℝ => 1 / (∑ k, c k * (s + x k) ^ 2) ^ p := by fun_prop
    obtain ⟨hi, hle⟩ := h s hs
    exact ⟨integrable_of_vec hind hlaw hF hi, (integral_vec hind hlaw hF).symm.trans_le hle⟩
  have h₁ : NegMomentLine c 1 K₁ := line 1 K₁ fun s hs => by simpa only [pow_one] using hV₁ s hs
  have h₃ : NegMomentLine c 3 K₃ := line 3 K₃ hV₃
  refine ⟨?_, fun r hr => ?_⟩
  · obtain ⟨hi, hle⟩ := hV₁ 0 (by simp)
    simp only [zero_add] at hi hle
    exact suscept_le_efree hind hlaw he ha0 hc0 hac ha hK₁ hi hle
  · have hR : ∀ r, ∫ ω, u r ω = ∫ x, upd a c e (fun k => x k + r) ∂γ n := integral_step_vec hind hlaw a c e
    have hu0 : ∫ ω, u 0 ω = 0 := (adam_sde_centring_identity_holds n (fun _ => N1) ξ a c e
      (fun _ => by simpa using integrable_pow_gauss 1) (fun _ => gauss_symm) hind hlaw he).2.2
    have hJ : J = ∫ x, stepD a c e (fun k => x k + 0) ∂γ n := susceptibility_eq_stepD hind hlaw he hc0 hac ha hc
    have h := response_efree he hc0 hac ha0 ha hc hK₁.le hK₃ h₁ h₃ hr
    rwa [← hR 0, hu0, ← hJ, ← hR r, sub_zero, mul_comm r] at h

theorem adam_sde_ema_linear_response_efree_identity_holds : adam_sde_ema_linear_response_efree_identity := by
  intro Ω _ _ ξ b1 b2 bmin e hind hlaw he hm0 hb a c K₁ K₃ J
  have hb2 : ∀ K, bmin ≤ b2 K ∧ b2 K < 1 := fun K => ⟨(hb K).2.2.1, (hb K).2.2.2⟩
  have hK₁ : 0 < K₁ := by positivity
  have hK₃ : 0 < K₃ := by positivity
  -- the shipped β2 window's negative moments at p = 1, 3
  have hneg₁ : ∀ (K : ℕ) (t : Fin K), 2 ≤ (t : ℕ) → ∀ s : ℝ,
      Integrable (fun ω => 1 / ∑ k, c K t k * (s + ξ ((k : ℕ) + 1) ω) ^ 2) ∧
        ∫ ω, 1 / ∑ k, c K t k * (s + ξ ((k : ℕ) + 1) ω) ^ 2 ≤ K₁ := fun K t ht s => by
    obtain ⟨hi, hle⟩ := adam_sde_ema_neg_moment_identity_holds ξ b2 bmin 1 hind hlaw hm0 hb2 le_rfl K t ht s
    simp only [pow_one] at hi hle
    exact ⟨hi, hle.trans_eq (by show _ = 3 * Real.exp (1 / bmin) / bmin ^ 2; norm_num)⟩
  have hneg₃ : ∀ (K : ℕ) (t : Fin K), 6 ≤ (t : ℕ) → ∀ s : ℝ,
      Integrable (fun ω => 1 / (∑ k, c K t k * (s + ξ ((k : ℕ) + 1) ω) ^ 2) ^ 3) ∧
        ∫ ω, 1 / (∑ k, c K t k * (s + ξ ((k : ℕ) + 1) ω) ^ 2) ^ 3 ≤ K₃ := fun K t ht s => by
    obtain ⟨hi, hle⟩ := adam_sde_ema_neg_moment_identity_holds ξ b2 bmin 3 hind hlaw hm0 hb2 (by norm_num) K t ht s
    exact ⟨hi, hle.trans_eq (by
      show _ = (7 * Real.exp (1 / bmin) / bmin ^ 6) ^ 3 / 15
      simp only [Finset.prod_range_succ, Finset.prod_range_zero]
      norm_num)⟩
  have hrows : ∀ K (t : Fin K), (∀ k, 0 ≤ a K t k) ∧ (∀ k, 0 ≤ c K t k) ∧ (∀ k, c K t k = 0 → a K t k = 0) ∧
      ∑ k, a K t k = 1 ∧ ∑ k, c K t k = 1 := fun K t => by
    obtain ⟨hb10, hb11, hmb, hb21⟩ := hb K
    have hb20 : 0 < b2 K := hm0.trans_le hmb
    exact ⟨emaRow_nonneg hb10 hb11 t, emaRow_nonneg hb20.le hb21 t, emaRow_eq_zero hb20 hb21 t,
      sum_emaRow hb10 hb11 t, sum_emaRow hb20.le hb21 t⟩
  refine ⟨fun K t ht => ?_, fun K t ht r hr => ?_⟩
  · obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
    obtain ⟨ha0, hc0, hac, ha, -⟩ := hrows K t
    obtain ⟨hi, hle⟩ := hneg₁ K t ht 0
    simp only [zero_add] at hi hle
    exact suscept_le_efree hindζ hlawζ he ha0 hc0 hac ha hK₁ hi hle
  · obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
    obtain ⟨ha0, hc0, hac, ha, hc⟩ := hrows K t
    exact (adam_sde_linear_response_efree_identity_holds K (fun k ω => ξ ((k : ℕ) + 1) ω) (a K t) (c K t) e K₁ K₃
      hindζ hlawζ he ha0 hc0 hac ha hc hK₁ hK₃ (fun s _ => hneg₁ K t (by omega) s) (fun s _ => hneg₃ K t ht s)).2 r hr

theorem adam_sde_integrated_covariance_efree_identity_holds : adam_sde_integrated_covariance_efree_identity := by
  intro Ω _ _ n K ξ a c e K₂ t₀ hind hlaw he hK₂ ha hc0 hac hV ψ S W
  obtain ⟨hVS, -⟩ := variance_steps (c := c) hind hlaw ha he
  have hVS' : variance S volume = _ := hVS
  refine ⟨memLp_steps hind hlaw ha he, ?_⟩
  set q := Real.sqrt (Real.sqrt (3 * K₂))
  have hq : 0 < q := Real.sqrt_pos.2 (Real.sqrt_pos.2 (by positivity))
  set E : Fin n → ℝ := fun k => ∑ t : Fin K, if (t : ℕ) < t₀ then a t k / Real.sqrt (c t k) else 0
  -- the L² bound of |ξ_k| ψ_t: 1/√c_tk early, (3K₂)^{1/4} late
  set β : Fin n → Fin K → ℝ := fun k t =>
    if (t : ℕ) < t₀ then (if 0 < c t k then 1 / Real.sqrt (c t k) else 1) else q
  have hβ : ∀ k t, 0 < β k t := fun k t => by
    simp only [β]
    split_ifs with h1 h2
    · exact one_div_pos.2 (Real.sqrt_pos.2 h2)
    · exact one_pos
    · exact hq
  have hT : ∀ k, ∫ x, x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) ∂γ n ≤ (q * W k + E k) ^ 2 :=
    fun k => by
    refine (coord_le_of_sq ha he k (hβ k) fun t => ?_).trans (pow_le_pow_left₀
      (Finset.sum_nonneg fun t _ => mul_nonneg (ha t k) (hβ k t).le) ?_ 2)
    · by_cases hat : a t k = 0
      · simp [hat]
      have hct : 0 < c t k := lt_of_le_of_ne (hc0 t k) fun h => hat (hac t k h.symm)
      refine mul_le_mul_of_nonneg_left ?_ (ha t k)
      by_cases ht : (t : ℕ) < t₀
      · simp only [β, ht, hct, ↓reduceIte]
        rw [div_pow, one_pow, Real.sq_sqrt (hc0 t k)]
        calc ∫ x, x k ^ 2 * psi (c t) e (sqv x) ^ 2 ∂γ n ≤ ∫ _, 1 / c t k ∂γ n :=
              integral_mono (integrable_sq_mul_bdd k (((measurable_psi _ _).comp measurable_sqv).pow_const 2)
                (B := (1 / e) ^ 2) fun x => by
                  rw [abs_pow]
                  exact pow_le_pow_left₀ (abs_nonneg _) (abs_psi_le _ he _) 2) (integrable_const _) fun x => by
                calc x k ^ 2 * psi (c t) e (sqv x) ^ 2 = (|x k| * psi (c t) e (sqv x)) ^ 2 := by
                      rw [mul_pow, sq_abs]
                  _ ≤ (1 / Real.sqrt (c t k)) ^ 2 := pow_le_pow_left₀
                      (mul_nonneg (abs_nonneg _) (psi_pos _ he _).le) (abs_mul_psi_le (c t) (hc0 t) he hct x) 2
                  _ = 1 / c t k := by rw [div_pow, one_pow, Real.sq_sqrt (hc0 t k)]
          _ = 1 / c t k := by simp
      · simp only [β, ht, ↓reduceIte]
        rw [Real.sq_sqrt (Real.sqrt_nonneg _)]
        obtain ⟨hi, hle⟩ := hV t (not_lt.1 ht)
        have hF : Measurable fun x : Fin n → ℝ => 1 / (∑ l, c t l * x l ^ 2) ^ 2 := by fun_prop
        exact sq_mul_psi_pow_le (hc0 t) he hct 2 hK₂ (integrable_of_vec hind hlaw hF hi)
          ((integral_vec hind hlaw hF).symm.trans_le hle)
    · simp only [W, E, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun t _ => ?_
      have hqa : 0 ≤ q * a t k := mul_nonneg hq.le (ha t k)
      by_cases ht : (t : ℕ) < t₀
      · simp only [β, ht, ↓reduceIte]
        split_ifs with hct
        · rw [mul_one_div]
          linarith
        · simp [hac t k (le_antisymm (not_lt.1 hct) (hc0 t k))]
      · simp only [β, ht, ↓reduceIte]
        linarith [mul_comm (a t k) q]
  rw [hVS']
  calc Real.sqrt (∑ k, ∫ x, x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) ∂γ n)
      ≤ Real.sqrt (∑ k, (q * W k + E k) ^ 2) := Real.sqrt_le_sqrt (Finset.sum_le_sum fun k _ => hT k)
    _ ≤ Real.sqrt (∑ k, (q * W k) ^ 2) + Real.sqrt (∑ k, E k ^ 2) := sqrt_sum_add_sq_le _ _ _
    _ = q * Real.sqrt (∑ k, W k ^ 2) + Real.sqrt (∑ k, E k ^ 2) := by
        simp_rw [mul_pow]
        rw [← Finset.mul_sum, Real.sqrt_mul (sq_nonneg q), Real.sqrt_sq hq.le]

/-- Σ_k (Σ_{t < 4} a_tk/√c_tk)² ≤ (8/(β_min √β_min))² for the shipped rows: the weights of steps ≤ 4 are
    ≥ β2³/4 (`emaWeight_ge`). -/
lemma ema_early_sum_le {b1 b2 bmin : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hm0 : 0 < bmin) (hmb : bmin ≤ b2)
    (hb21 : b2 < 1) (K : ℕ) :
    Real.sqrt (∑ k : Fin K, (∑ t : Fin K, if (t : ℕ) < 4 then emaRow b1 t k / Real.sqrt (emaRow b2 t k) else 0) ^ 2)
      ≤ 8 / (bmin * Real.sqrt bmin) := by
  set B := 2 / (bmin * Real.sqrt bmin)
  have hB : 0 ≤ B := by positivity
  have hsb : 0 < bmin * Real.sqrt bmin := by positivity
  -- one early row: Σ_k a_tk/√c_tk ≤ B
  have hrow : ∀ t : Fin K, (t : ℕ) < 4 → ∑ k, emaRow b1 t k / Real.sqrt (emaRow b2 t k) ≤ B := fun t ht => by
    calc ∑ k, emaRow b1 t k / Real.sqrt (emaRow b2 t k) ≤ ∑ k, emaRow b1 t k * B := Finset.sum_le_sum fun k _ => by
          by_cases hk : k ≤ t
          · have hc : bmin ^ 3 / 4 ≤ emaRow b2 t k := by
              simp only [emaRow, hk, ↓reduceIte]
              refine le_trans ?_ (emaWeight_ge (hm0.le.trans hmb) hb21 (Fin.le_def.1 hk))
              have h3 : bmin ^ 3 ≤ b2 ^ (t : ℕ) := (pow_le_pow_left₀ hm0.le hmb 3).trans
                (pow_le_pow_of_le_one (hm0.le.trans hmb) hb21.le (by omega))
              have h4 : ((t : ℕ) : ℝ) + 1 ≤ 4 := by
                have : ((t : ℕ) : ℝ) ≤ 3 := by exact_mod_cast (by omega : (t : ℕ) ≤ 3)
                linarith
              calc bmin ^ 3 / 4 ≤ b2 ^ (t : ℕ) / 4 := by gcongr
                _ ≤ b2 ^ (t : ℕ) / ((t : ℕ) + 1) :=
                  div_le_div_of_nonneg_left (pow_nonneg (hm0.le.trans hmb) _) (by positivity) h4
            have hsq : bmin * Real.sqrt bmin / 2 ≤ Real.sqrt (emaRow b2 t k) := by
              rw [show bmin * Real.sqrt bmin / 2 = Real.sqrt (bmin ^ 3 / 4) by
                rw [Real.sqrt_div' _ (by norm_num : (0 : ℝ) ≤ 4), show (4 : ℝ) = 2 ^ 2 by norm_num,
                  Real.sqrt_sq (by norm_num), pow_succ, Real.sqrt_mul (by positivity), Real.sqrt_sq hm0.le]]
              exact Real.sqrt_le_sqrt hc
            rw [div_eq_mul_one_div]
            refine mul_le_mul_of_nonneg_left ?_ (emaRow_nonneg hb10 hb11 t k)
            simp only [B]
            rw [one_div_le (by linarith [hsq]) (by positivity)]
            linarith
          · simp [emaRow, hk]
      _ = B := by rw [← Finset.sum_mul, sum_emaRow hb10 hb11 t, one_mul]
  set E : Fin K → ℝ := fun k => ∑ t : Fin K, if (t : ℕ) < 4 then emaRow b1 t k / Real.sqrt (emaRow b2 t k) else 0
  have hE0 : ∀ k, 0 ≤ E k := fun k => Finset.sum_nonneg fun t _ => by
    split_ifs
    · exact div_nonneg (emaRow_nonneg hb10 hb11 t k) (Real.sqrt_nonneg _)
    · exact le_rfl
  -- Σ_k E_k ≤ 4B: at most four early rows
  have hsum : ∑ k, E k ≤ 4 * B := by
    simp only [E]
    rw [Finset.sum_comm]
    calc ∑ t : Fin K, ∑ k, (if (t : ℕ) < 4 then emaRow b1 t k / Real.sqrt (emaRow b2 t k) else 0)
        ≤ ∑ t : Fin K, if (t : ℕ) < 4 then B else 0 := Finset.sum_le_sum fun t _ => by
          split_ifs with ht
          · exact hrow t ht
          · simp
      _ = (Finset.univ.filter fun t : Fin K => (t : ℕ) < 4).card * B := by
          rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
      _ ≤ 4 * B := by
          refine mul_le_mul_of_nonneg_right ?_ hB
          have hc : (Finset.univ.filter fun t : Fin K => (t : ℕ) < 4).card ≤ (Finset.range 4).card :=
            Finset.card_le_card_of_injOn (fun t => (t : ℕ)) (fun t ht => by
              simpa using (Finset.mem_filter.1 ht).2) (Fin.val_injective.injOn)
          rw [Finset.card_range] at hc
          exact_mod_cast hc
  have hsq : ∑ k, E k ^ 2 ≤ (∑ k, E k) ^ 2 := by
    rw [sq (∑ k, E k), Finset.sum_mul]
    exact Finset.sum_le_sum fun k _ => by
      rw [sq]
      exact mul_le_mul_of_nonneg_left (Finset.single_le_sum (fun j _ => hE0 j) (Finset.mem_univ k)) (hE0 k)
  calc Real.sqrt (∑ k, E k ^ 2) ≤ Real.sqrt ((4 * B) ^ 2) :=
        Real.sqrt_le_sqrt (hsq.trans (pow_le_pow_left₀ (Finset.sum_nonneg fun k _ => hE0 k) hsum 2))
    _ = 8 / (bmin * Real.sqrt bmin) := by
        rw [Real.sqrt_sq (by positivity)]
        simp only [B]
        ring

theorem adam_sde_ema_integrated_covariance_efree_identity_holds :
    adam_sde_ema_integrated_covariance_efree_identity := by
  intro Ω _ _ ξ b1 b2 bmin e hind hlaw he hm0 hb a c K₂ S K
  obtain ⟨hb10, hb11, hmb, hb21⟩ := hb K
  have hb20 : 0 < b2 K := hm0.trans_le hmb
  obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
  have hK₂ : 0 < K₂ := by positivity
  have hV : ∀ t : Fin K, 4 ≤ (t : ℕ) →
      Integrable (fun ω => 1 / (∑ k, c K t k * ξ ((k : ℕ) + 1) ω ^ 2) ^ 2) ∧
        ∫ ω, 1 / (∑ k, c K t k * ξ ((k : ℕ) + 1) ω ^ 2) ^ 2 ≤ K₂ := fun t ht => by
    obtain ⟨hi, hle⟩ := adam_sde_ema_neg_moment_identity_holds ξ b2 bmin 2 hind hlaw hm0
      (fun K => ⟨(hb K).2.2.1, (hb K).2.2.2⟩) (by norm_num) K t ht 0
    simp only [zero_add] at hi hle
    exact ⟨hi, hle.trans_eq (by
      show _ = (5 * Real.exp (1 / bmin) / bmin ^ 4) ^ 2 / 3
      simp only [Finset.prod_range_succ, Finset.prod_range_zero]
      norm_num)⟩
  have h := adam_sde_integrated_covariance_efree_identity_holds K K (fun k ω => ξ ((k : ℕ) + 1) ω) (a K) (c K) e K₂ 4
    hindζ hlawζ he hK₂ (fun t => emaRow_nonneg hb10 hb11 t) (fun t => emaRow_nonneg hb20.le hb21 t)
    (fun t => emaRow_eq_zero hb20 hb21 t) hV
  have hS : S K = fun ω => ∑ t : Fin K, (∑ k, a K t k * ξ ((k : ℕ) + 1) ω) *
      (1 / (Real.sqrt (∑ k, c K t k * ξ ((k : ℕ) + 1) ω ^ 2) + e)) := by
    funext ω
    exact Finset.sum_congr rfl fun t _ => div_eq_mul_one_div _ _
  rw [hS]
  exact ⟨h.1, h.2.trans (add_le_add (mul_le_mul_of_nonneg_left
    (Real.sqrt_le_sqrt (AdamSdeLimit.sum_colW_sq hb10 hb11 K)) (Real.sqrt_nonneg _))
    (ema_early_sum_le hb10 hb11 hm0 hmb hb21 K))⟩

end TensorEngine
