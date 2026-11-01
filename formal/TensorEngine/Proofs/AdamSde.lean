/- Proofs for `tensor_engine/claims/adam_sde.py`: one coordinate of the Adam step under iid N(0, 1) gradient
   innovations, for general weight rows (helpers in `AdamSde/`), and its identification with the executed
   `Ops.adamUpdate`. -/
import TensorEngine.Generated.AdamSde
import TensorEngine.Proofs.AdamSde.Bounds
import TensorEngine.Proofs.AdamSde.Fourth
import TensorEngine.Proofs.AdamSde.Lambda
import TensorEngine.Proofs.AdamSde.Response
import TensorEngine.Proofs.AdamSde.Shift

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
  have hint : ∀ r, ∫ ω, u r ω = ∫ x, upd a c e (fun k => r + x k) ∂Measure.pi fun _ : Fin n => μ := fun r =>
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
  refine ⟨fun r => integrable_vec hind hlaw (integrable_upd_shift h1 a c he r), hodd, ?_⟩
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

theorem adam_sde_linear_response_identity_holds : adam_sde_linear_response_identity := by
  intro Ω _ _ n ξ a c e hind hlaw he hc0 hac ha hc u J r
  have h1 : Integrable (fun y : ℝ => y) N1 := by simpa using integrable_pow_gauss 1
  have hR : ∀ r, ∫ ω, u r ω = ∫ x, upd a c e (fun k => x k + r) ∂γ n := integral_step_vec hind hlaw a c e
  have hu0 : ∫ ω, u 0 ω = 0 := (adam_sde_centring_identity_holds n N1 ξ a c e h1 gauss_symm hind hlaw he).2.2
  have hbound : ∀ s, |(∫ ω, u s ω) - (∫ ω, u 0 ω) - s * ∫ x, stepD a c e x ∂γ n| ≤
      (1 + 2 * Real.sqrt (∑ k, a k ^ 2 / c k)) / e ^ 2 * s ^ 2 := fun s => by
    rw [hR s, hR 0]
    simpa using response_bound he hc0 hac ha hc 0 s
  have hder : HasDerivAt (fun r => ∫ ω, u r ω) (∫ x, stepD a c e x ∂γ n) 0 :=
    hasDerivAt_of_sq_bound hbound
  have hJ : J = ∫ x, stepD a c e x ∂γ n :=
    (adam_sde_susceptibility_identity_holds n ξ a c e hind hlaw he).2.unique hder
  have h := hbound r
  rw [hu0, sub_zero, ← hJ] at h
  rwa [mul_comm J]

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
  have hX := hasLaw_vec hind hlaw
  -- Var of a centred form Σ_k ξ_k β_k(ξ²) is Σ_k E[x_k² β_k²]
  have hvar : ∀ (β : Fin n → (Fin n → ℝ) → ℝ), (∀ k, Measurable (β k)) → ∀ Mb : ℝ, (∀ k y, |β k y| ≤ Mb) →
      variance (fun ω => ∑ k, ξ k ω * β k (sqv fun j => ξ j ω)) volume =
        ∑ k, ∫ x, x k ^ 2 * (β k (sqv x) * β k (sqv x)) ∂γ n := by
    intro β hβ Mb hMb
    have hF : Measurable fun x : Fin n → ℝ => ∑ k, x k * β k (sqv x) :=
      Finset.measurable_sum _ fun k _ => (measurable_pi_apply k).mul ((hβ k).comp measurable_sqv)
    have h0 : ∫ ω, ∑ k, ξ k ω * β k (sqv fun j => ξ j ω) = 0 := by
      rw [integral_vec hind hlaw hF]
      exact integral_odd_sum gauss_symm (by simpa using integrable_pow_gauss 1) β hβ hMb
    rw [variance_of_integral_eq_zero (X := fun ω => ∑ k, ξ k ω * β k (sqv fun j => ξ j ω))
      (hF.comp_aemeasurable hX.aemeasurable) h0,
      integral_vec hind hlaw (F := fun x => (∑ k, x k * β k (sqv x)) ^ 2) (hF.pow_const 2)]
    simp_rw [sq (∑ k, _ * _)]
    exact integral_odd_mul gauss_symm (integrable_pow_gauss 2) β β hβ hβ hMb hMb
  have hS : S = fun ω => ∑ k, ξ k ω * coefB a c e k (sqv fun j => ξ j ω) := by
    funext ω
    simp only [S, ψ, coefB, psi, sqv, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun t _ => by ring
  have hM : M = fun ω => ∑ k, ξ k ω * (fun _ : Fin n → ℝ => colW a k) (sqv fun j => ξ j ω) := by
    funext ω
    simp only [M, colW, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun t _ => by ring
  have hbW : ∀ k (y : Fin n → ℝ), |(fun _ : Fin n → ℝ => colW a k) y| ≤ ∑ j, colW a j := fun k y => by
    rw [abs_of_nonneg (colW_nonneg ha k)]
    exact Finset.single_le_sum (fun j _ => colW_nonneg ha j) (Finset.mem_univ k)
  have hVS : variance S volume =
      ∑ k, ∫ x, x k ^ 2 * (coefB a c e k (sqv x) * coefB a c e k (sqv x)) ∂γ n := by
    rw [hS]
    exact hvar _ (fun k => measurable_coefB k) _ (fun k y => abs_coefB_le ha he k y)
  have hVM : variance M volume = ∑ k, W k ^ 2 := by
    rw [hM, hvar (fun k _ => colW a k) (fun k => measurable_const) _ hbW]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [integral_mul_const, integral_coord_sq]
    simp only [W, colW]
    ring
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

end TensorEngine
