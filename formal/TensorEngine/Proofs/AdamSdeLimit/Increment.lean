/- The horizon increment S(r) = Σ_t u_t(r) of K Adam steps under iid N(0, 1) innovations, for general rows
   (`claims/adam_sde_limit.py`): its mean from the susceptibility bounds and a remainder bound L r² per step, its
   standard deviation at r = 0 from the integrated covariance and K ≤ Σ W² ≤ V K, and at r from the pathwise
   Lipschitz bound, |√Var S(r) − √Var S(0)| ≤ r K (1 + e)/e². -/
import TensorEngine.Proofs.AdamSde
import TensorEngine.Proofs.AdamSdeLimit.Lipschitz
import TensorEngine.Proofs.AdamSdeLimit.Variance
import Mathlib.Algebra.Order.Chebyshev

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSdeLimit

open AdamSde

variable {K : ℕ}

/-- Step t at shift r as a function of the innovations x. -/
def stepAt (a c : Fin K → Fin K → ℝ) (e r : ℝ) (t : Fin K) (x : Fin K → ℝ) : ℝ :=
  (∑ k, a t k * (r + x k)) / (Real.sqrt (∑ k, c t k * (r + x k) ^ 2) + e)

/-- The horizon increment S(r) = Σ_t u_t(r). -/
def incr (a c : Fin K → Fin K → ℝ) (e r : ℝ) (x : Fin K → ℝ) : ℝ := ∑ t, stepAt a c e r t x

lemma measurable_incr (a c : Fin K → Fin K → ℝ) (e r : ℝ) : Measurable (incr a c e r) := by
  unfold incr stepAt
  fun_prop

/-- Σ_t (A + B Σ_k a_tk x_k²): the integrable envelope of the squared increments. -/
def quad (a : Fin K → Fin K → ℝ) (A B : ℝ) (x : Fin K → ℝ) : ℝ := ∑ t, (A + B * ∑ k, a t k * x k ^ 2)

lemma integrable_quad_row (a : Fin K → Fin K → ℝ) (A B : ℝ) (t : Fin K) :
    Integrable (fun x : Fin K → ℝ => A + B * ∑ k, a t k * x k ^ 2) (γ K) :=
  (integrable_const A).add
    ((integrable_finsetSum _ fun k _ => (integrable_coord_pow k 2).const_mul (a t k)).const_mul B)

lemma integrable_quad (a : Fin K → Fin K → ℝ) (A B : ℝ) : Integrable (quad a A B) (γ K) :=
  integrable_finsetSum _ fun t _ => integrable_quad_row a A B t

lemma integral_quad (a : Fin K → Fin K → ℝ) (ha : ∀ t, ∑ k, a t k = 1) (A B : ℝ) :
    ∫ x, quad a A B x ∂γ K = K * (A + B) := by
  unfold quad
  rw [integral_finsetSum _ fun t _ => integrable_quad_row a A B t]
  have ht : ∀ t, ∫ x, (A + B * ∑ k, a t k * x k ^ 2) ∂γ K = A + B := fun t => by
    rw [integral_add (integrable_const A)
      ((integrable_finsetSum _ fun k _ => (integrable_coord_pow k 2).const_mul (a t k)).const_mul B),
      integral_const, integral_const_mul,
      integral_finsetSum _ fun k _ => (integrable_coord_pow k 2).const_mul (a t k)]
    simp only [integral_const_mul, integral_coord_sq, mul_one, ha t, probReal_univ, smul_eq_mul, one_mul]
  simp only [ht, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- (Σ_k a_k x_k)² ≤ Σ_k a_k x_k² for a nonnegative unit-sum row. -/
lemma sq_mix_le {a : Fin K → ℝ} (ha0 : ∀ k, 0 ≤ a k) (ha : ∑ k, a k = 1) (x : Fin K → ℝ) :
    (∑ k, a k * x k) ^ 2 ≤ ∑ k, a k * x k ^ 2 := by
  have h := abs_sum_le_lambda a a x ha0 fun k h => h
  have h1 : ∑ k, a k ^ 2 / a k = 1 := by
    rw [← ha]
    refine Finset.sum_congr rfl fun k _ => ?_
    rcases eq_or_ne (a k) 0 with h0 | h0
    · simp [h0]
    · field_simp
  rw [h1, Real.sqrt_one, one_mul] at h
  have hn : 0 ≤ ∑ k, a k * x k ^ 2 := Finset.sum_nonneg fun k _ => mul_nonneg (ha0 k) (sq_nonneg _)
  calc (∑ k, a k * x k) ^ 2 = |∑ k, a k * x k| ^ 2 := (sq_abs _).symm
    _ ≤ Real.sqrt (∑ k, a k * x k ^ 2) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h 2
    _ = ∑ k, a k * x k ^ 2 := Real.sq_sqrt hn

variable {a c : Fin K → Fin K → ℝ} {e : ℝ}

/-- (Σ_t y_t)² ≤ K Σ_t y_t². -/
lemma sq_sum_le (y : Fin K → ℝ) : (∑ t, y t) ^ 2 ≤ K * ∑ t, y t ^ 2 := by
  simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := y)

lemma incr_zero_sq_le (ha0 : ∀ t k, 0 ≤ a t k) (ha : ∀ t, ∑ k, a t k = 1) (he : 0 < e) (x : Fin K → ℝ) :
    incr a c e 0 x ^ 2 ≤ K * quad a 0 (1 / e ^ 2) x := by
  refine (sq_sum_le _).trans (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => ?_) (Nat.cast_nonneg K))
  have hq := Real.sqrt_nonneg (∑ k, c t k * x k ^ 2)
  have h1 : |stepAt a c e 0 t x| ≤ |∑ k, a t k * x k| / e := by
    unfold stepAt
    simp only [zero_add]
    rw [abs_div, abs_of_pos (by positivity : 0 < Real.sqrt (∑ k, c t k * x k ^ 2) + e)]
    exact div_le_div_of_nonneg_left (abs_nonneg _) he (by linarith)
  have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
  rw [sq_abs, div_pow, sq_abs] at h2
  calc stepAt a c e 0 t x ^ 2 ≤ (∑ k, a t k * x k) ^ 2 / e ^ 2 := h2
    _ ≤ (∑ k, a t k * x k ^ 2) / e ^ 2 := div_le_div_of_nonneg_right (sq_mix_le (ha0 t) (ha t) x) (by positivity)
    _ = 0 + 1 / e ^ 2 * ∑ k, a t k * x k ^ 2 := by ring

lemma incr_sub_sq_le (ha0 : ∀ t k, 0 ≤ a t k) (ha : ∀ t, ∑ k, a t k = 1) (hc0 : ∀ t k, 0 ≤ c t k)
    (hc : ∀ t, ∑ k, c t k = 1) (he : 0 < e) (r : ℝ) (x : Fin K → ℝ) :
    (incr a c e r x - incr a c e 0 x) ^ 2 ≤
      r ^ 2 * (K * quad a (1 / e ^ 2 + 1 / e ^ 3) (1 / e ^ 3 + 1 / e ^ 4) x) := by
  let y : Fin K → ℝ := fun t => 1 / e + |∑ k, a t k * x k| / e ^ 2
  have hΔ : |incr a c e r x - incr a c e 0 x| ≤ |r| * ∑ t, y t := by
    unfold incr
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun t _ => ?_)
    have := step_shift_sub_le (ha t) (hc0 t) (hc t) he x r
    simpa only [stepAt, zero_add] using this
  have hy : ∀ t, y t ^ 2 ≤ 1 / e ^ 2 + 1 / e ^ 3 + (1 / e ^ 3 + 1 / e ^ 4) * ∑ k, a t k * x k ^ 2 := fun t => by
    have hm := sq_mix_le (ha0 t) (ha t) x
    set m := ∑ k, a t k * x k
    have h2 : 2 * |m| ≤ 1 + m ^ 2 := by nlinarith [sq_nonneg (|m| - 1), sq_abs m]
    have hexp : y t ^ 2 = 1 / e ^ 2 + (2 * |m|) * (1 / e ^ 3) + m ^ 2 * (1 / e ^ 4) := by
      simp only [y]
      rw [← sq_abs m]
      field_simp
      ring
    have h3 : 0 < 1 / e ^ 3 := by positivity
    have h4 : 0 < 1 / e ^ 4 := by positivity
    rw [hexp]
    nlinarith [mul_le_mul_of_nonneg_right h2 h3.le, mul_le_mul_of_nonneg_right hm h4.le,
      mul_le_mul_of_nonneg_right hm h3.le]
  have hy0 : 0 ≤ ∑ t, y t := Finset.sum_nonneg fun t _ => by positivity
  calc (incr a c e r x - incr a c e 0 x) ^ 2 = |incr a c e r x - incr a c e 0 x| ^ 2 := (sq_abs _).symm
    _ ≤ (|r| * ∑ t, y t) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hΔ 2
    _ = r ^ 2 * (∑ t, y t) ^ 2 := by rw [mul_pow, sq_abs]
    _ ≤ r ^ 2 * (K * ∑ t, y t ^ 2) := mul_le_mul_of_nonneg_left (sq_sum_le y) (sq_nonneg r)
    _ ≤ r ^ 2 * (K * quad a (1 / e ^ 2 + 1 / e ^ 3) (1 / e ^ 3 + 1 / e ^ 4) x) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => (hy t).trans_eq
          (by ring)) (Nat.cast_nonneg K)) (sq_nonneg r)

/-- J_t = Σ_k a_tk E[ξ_k² / (√(Σ c_t ξ²) + e)], the susceptibility of step t. -/
def suscept {Ω : Type*} [MeasureSpace Ω] (ξ : Fin K → Ω → ℝ) (a c : Fin K → Fin K → ℝ) (e : ℝ) (t : Fin K) : ℝ :=
  ∑ k, a t k * ∫ ω, ξ k ω ^ 2 / (Real.sqrt (∑ l, c t l * ξ l ω ^ 2) + e)

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {ξ : Fin K → Ω → ℝ}

/-- The mean of S(r), r ≥ 0, from 1/(√3 + e) ≤ J_t ≤ 1/e and a remainder |E u_t(r) − J_t r| ≤ L r². -/
theorem incr_mean_bounds (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) N1) (he : 0 < e)
    (ha0 : ∀ t k, 0 ≤ a t k) (ha : ∀ t, ∑ k, a t k = 1) (hc0 : ∀ t k, 0 ≤ c t k) (hc : ∀ t, ∑ k, c t k = 1)
    {L r : ℝ} (hr : 0 ≤ r)
    (hL : ∀ t, |(∫ ω, stepAt a c e r t fun k => ξ k ω) - suscept ξ a c e t * r| ≤ L * r ^ 2) :
    K * r / (Real.sqrt 3 + e) - K * L * r ^ 2 ≤ ∫ ω, incr a c e r (fun k => ξ k ω) ∧
      ∫ ω, incr a c e r (fun k => ξ k ω) ≤ K * r / e + K * L * r ^ 2 := by
  have h1 : Integrable (fun y : ℝ => y) N1 := by simpa using integrable_pow_gauss 1
  have hint : ∀ t, Integrable fun ω => stepAt a c e r t fun k => ξ k ω := fun t =>
    (adam_sde_centring_identity_holds K N1 ξ (a t) (c t) e h1 gauss_symm hind hlaw he).1 r
  have hJ : ∀ t, 1 / (Real.sqrt 3 + e) ≤ suscept ξ a c e t ∧ suscept ξ a c e t ≤ 1 / e := fun t => by
    have h := adam_sde_susceptibility_bounds_identity_holds K ξ (a t) (c t) e hind hlaw he (ha0 t) (hc0 t)
      (ha t) (hc t)
    refine ⟨le_trans ?_ h.1, h.2.1⟩
    calc 1 / (Real.sqrt 3 + e) = ∑ k, a t k * (1 / (Real.sqrt 3 + e)) := by rw [← Finset.sum_mul, ha t, one_mul]
      _ ≤ ∑ k, a t k / (Real.sqrt (1 + 2 * c t k) + e) := Finset.sum_le_sum fun k _ => by
        rw [div_eq_mul_one_div (a t k)]
        refine mul_le_mul_of_nonneg_left (one_div_le_one_div_of_le (by positivity) ?_) (ha0 t k)
        have hle : c t k ≤ 1 := (hc t) ▸ Finset.single_le_sum (fun l _ => hc0 t l) (Finset.mem_univ k)
        linarith [Real.sqrt_le_sqrt (show 1 + 2 * c t k ≤ 3 by linarith)]
  have hS : ∫ ω, incr a c e r (fun k => ξ k ω) = ∑ t, ∫ ω, stepAt a c e r t fun k => ξ k ω :=
    integral_finsetSum _ fun t _ => hint t
  have hcard : ∀ y : ℝ, ∑ _t : Fin K, y = K * y := fun y => by simp
  rw [hS]
  constructor
  · calc K * r / (Real.sqrt 3 + e) - K * L * r ^ 2 = ∑ _t : Fin K, (1 / (Real.sqrt 3 + e) * r - L * r ^ 2) := by
          rw [hcard]; ring
      _ ≤ _ := Finset.sum_le_sum fun t _ => by
          have := (abs_le.1 (hL t)).1
          nlinarith [mul_le_mul_of_nonneg_right (hJ t).1 hr]
  · calc _ ≤ ∑ _t : Fin K, (1 / e * r + L * r ^ 2) := Finset.sum_le_sum fun t _ => by
          have := (abs_le.1 (hL t)).2
          nlinarith [mul_le_mul_of_nonneg_right (hJ t).2 hr]
      _ = K * r / e + K * L * r ^ 2 := by rw [hcard]; ring

/-- The standard deviation of S(r), r ≥ 0: within r K (1 + e)/e² of that of S(0), which is between √K/(√3 + e) and
    √(V K)/e when K ≤ Σ_k W_k² ≤ V K. -/
theorem incr_sd_bounds (hind : iIndepFun ξ) (hlaw : ∀ k, HasLaw (ξ k) N1) (he : 0 < e)
    (ha0 : ∀ t k, 0 ≤ a t k) (ha : ∀ t, ∑ k, a t k = 1) (hc0 : ∀ t k, 0 ≤ c t k) (hc : ∀ t, ∑ k, c t k = 1)
    {V : ℝ} (hV : 0 ≤ V) (hWl : (K : ℝ) ≤ ∑ k, (∑ t, a t k) ^ 2) (hW : ∑ k, (∑ t, a t k) ^ 2 ≤ V * K)
    {r : ℝ} (hr : 0 ≤ r) :
    Real.sqrt K / (Real.sqrt 3 + e) - r * K * ((1 + e) / e ^ 2) ≤
        Real.sqrt Var[fun ω => incr a c e r (fun k => ξ k ω)] ∧
      Real.sqrt Var[fun ω => incr a c e r (fun k => ξ k ω)] ≤
        Real.sqrt V * Real.sqrt K / e + r * K * ((1 + e) / e ^ 2) := by
  have hvec : AEMeasurable (fun ω (k : Fin K) => ξ k ω) := (hasLaw_vec hind hlaw).aemeasurable
  set S0 : Ω → ℝ := fun ω => incr a c e 0 (fun k => ξ k ω)
  set D : Ω → ℝ := fun ω => incr a c e r (fun k => ξ k ω) - incr a c e 0 (fun k => ξ k ω)
  have hm0 : AEStronglyMeasurable S0 := ((measurable_incr a c e 0).comp_aemeasurable hvec).aestronglyMeasurable
  have hmD : AEStronglyMeasurable D :=
    (((measurable_incr a c e r).sub (measurable_incr a c e 0)).comp_aemeasurable hvec).aestronglyMeasurable
  have hg : ∀ A B : ℝ, Integrable fun ω => quad a A B (fun k => ξ k ω) := fun A B =>
    integrable_vec hind hlaw (integrable_quad a A B)
  have hS0sq : Integrable fun ω => S0 ω ^ 2 :=
    ((hg 0 (1 / e ^ 2)).const_mul K).mono' (hm0.pow 2) (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact incr_zero_sq_le ha0 ha he _)
  have hDsq : Integrable fun ω => D ω ^ 2 :=
    (((hg _ _).const_mul K).const_mul (r ^ 2)).mono' (hmD.pow 2) (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact incr_sub_sq_le ha0 ha hc0 hc he r _)
  have hS0 : MemLp S0 2 := (memLp_two_iff_integrable_sq hm0).2 hS0sq
  have hD : MemLp D 2 := (memLp_two_iff_integrable_sq hmD).2 hDsq
  set Lr := r * K * ((1 + e) / e ^ 2)
  have hLr : 0 ≤ Lr := by positivity
  have hVD : Var[D] ≤ Lr ^ 2 := by
    refine (variance_le_expectation_sq hmD).trans ?_
    have hint : ∫ ω, (D ^ 2) ω ≤ ∫ ω, r ^ 2 * (K * quad a (1 / e ^ 2 + 1 / e ^ 3) (1 / e ^ 3 + 1 / e ^ 4)
        (fun k => ξ k ω)) :=
      integral_mono hDsq (((hg _ _).const_mul K).const_mul (r ^ 2)) fun ω =>
        incr_sub_sq_le ha0 ha hc0 hc he r _
    refine hint.trans_eq ?_
    rw [integral_const_mul, integral_const_mul,
      integral_vec hind hlaw (F := quad a (1 / e ^ 2 + 1 / e ^ 3) (1 / e ^ 3 + 1 / e ^ 4)) (by unfold quad; fun_prop),
      integral_quad a ha]
    simp only [Lr]
    field_simp
    ring
  have hsdD : Real.sqrt Var[D] ≤ Lr := by
    calc Real.sqrt Var[D] ≤ Real.sqrt (Lr ^ 2) := Real.sqrt_le_sqrt hVD
      _ = Lr := Real.sqrt_sq hLr
  have hsplit : (fun ω => incr a c e r (fun k => ξ k ω)) = fun ω => S0 ω + D ω := funext fun ω => by
    simp only [S0, D]
    ring
  have key := abs_sqrt_variance_add_sub_le hS0 hD
  rw [← hsplit] at key
  have hIC := adam_sde_integrated_covariance_identity_holds K K ξ a c e hind hlaw he ha0 hc0 hc
  dsimp only at hIC
  have hS0eq : S0 = fun ω => ∑ t, (∑ k, a t k * ξ k ω) * (1 / (Real.sqrt (∑ k, c t k * ξ k ω ^ 2) + e)) :=
    funext fun ω => by
      simp only [S0, incr, stepAt, zero_add]
      exact Finset.sum_congr rfl fun t _ => div_eq_mul_one_div _ _
  rw [← hS0eq] at hIC
  obtain ⟨-, -, hlow, hup, -⟩ := hIC
  have hW0 : 0 ≤ ∑ k, (∑ t, a t k) ^ 2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  have h3e : 0 < Real.sqrt 3 + e := by positivity
  have hsd0l : Real.sqrt K / (Real.sqrt 3 + e) ≤ Real.sqrt Var[S0] := by
    calc Real.sqrt K / (Real.sqrt 3 + e) ≤ Real.sqrt (∑ k, (∑ t, a t k) ^ 2) / (Real.sqrt 3 + e) :=
          div_le_div_of_nonneg_right (Real.sqrt_le_sqrt hWl) h3e.le
      _ = Real.sqrt ((∑ k, (∑ t, a t k) ^ 2) / (Real.sqrt 3 + e) ^ 2) := by
          rw [Real.sqrt_div' _ (sq_nonneg _), Real.sqrt_sq h3e.le]
      _ ≤ Real.sqrt Var[S0] := Real.sqrt_le_sqrt hlow
  have hsd0u : Real.sqrt Var[S0] ≤ Real.sqrt V * Real.sqrt K / e := by
    calc Real.sqrt Var[S0] ≤ Real.sqrt ((∑ k, (∑ t, a t k) ^ 2) / e ^ 2) := Real.sqrt_le_sqrt hup
      _ = Real.sqrt (∑ k, (∑ t, a t k) ^ 2) / e := by rw [Real.sqrt_div' _ (sq_nonneg _), Real.sqrt_sq he.le]
      _ ≤ Real.sqrt (V * K) / e := div_le_div_of_nonneg_right (Real.sqrt_le_sqrt hW) he.le
      _ = Real.sqrt V * Real.sqrt K / e := by rw [Real.sqrt_mul hV]
  have k1 := (abs_le.1 key).1
  have k2 := (abs_le.1 key).2
  exact ⟨by linarith, by linarith⟩

end TensorEngine.AdamSdeLimit
