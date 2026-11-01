/- The e-free limit of the executed Adam step on the shipped rows (`claims/adam_sde_limit.py`,
   `adam_sde_limit_classes`): for every φ ≥ 0, e > 0 and β2(K) ≥ bmin, with r = φ/√K → 0, eventually in K
   φ√K/(2(√3 + e)) ≤ E S_K ≤ (√(3K₁) + 1) φ√K and K/(4(√3 + e)²) ≤ Var S_K ≤ (24√(3K₂) + 4φ²(2K₁ + 10 + 4K₃/3) + 1) K.
   Steps t + 1 ≥ 7 carry the negative moments of `adam_sde_ema_neg_moment`; steps 1–6 have weights ≥ bmin⁵/6, so
   Σ a²/c ≤ 6/bmin⁵ and |u_t| ≤ √(6/bmin⁵) pathwise (`Efree.lean`'s t₀ = 6, Λ₂ = 6/bmin⁵). -/
import TensorEngine.Proofs.AdamSde
import TensorEngine.Proofs.AdamSdeLimit.Efree

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.AdamSdeLimit

open AdamSde

/-! ### The shipped rows -/

lemma emaRow_pos {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {K : ℕ} {t l : Fin K} (hl : l ≤ t) : 0 < emaRow b t l := by
  simp only [emaRow, hl, ↓reduceIte]
  exact lt_of_lt_of_le (by positivity) (emaWeight_ge hb0.le hb1 (Fin.le_iff_val_le_val.1 hl))

/-- From step 2 on, every coordinate k has another one with positive β2 weight. -/
lemma emaRow_spread {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {K : ℕ} {t : Fin K} (ht : 1 ≤ (t : ℕ)) (k : Fin K) :
    ∃ l, l ≠ k ∧ 0 < emaRow b t l := by
  by_cases hk : (k : ℕ) = 0
  · refine ⟨⟨1, by omega⟩, fun h => ?_, emaRow_pos hb0 hb1 (Fin.le_iff_val_le_val.2 ht)⟩
    have := congrArg Fin.val h
    simp only at this
    omega
  · refine ⟨⟨0, by omega⟩, fun h => hk (by rw [← h]), emaRow_pos hb0 hb1 (Fin.le_iff_val_le_val.2 (Nat.zero_le _))⟩

/-- Λ_t² = Σ_k a_k²/c_k ≤ (t + 1)/β2^t at step t + 1 (weights ≥ β2^t/(t + 1)), every β1. -/
lemma lambda_sq_le {b1 b2 : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) {K : ℕ}
    (t : Fin K) : ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ ((t : ℕ) + 1) / b2 ^ (t : ℕ) := by
  set B : ℝ := ((t : ℕ) + 1) / b2 ^ (t : ℕ)
  calc ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ ∑ k, B * emaRow b1 t k := Finset.sum_le_sum fun k _ => by
        have ha0 := emaRow_nonneg hb10 hb11 t k
        have ha1 : emaRow b1 t k ≤ 1 :=
          (sum_emaRow hb10 hb11 t) ▸ Finset.single_le_sum (fun l _ => emaRow_nonneg hb10 hb11 t l) (Finset.mem_univ k)
        by_cases hk : k ≤ t
        · have hc : b2 ^ (t : ℕ) / ((t : ℕ) + 1) ≤ emaRow b2 t k := by
            simp only [emaRow, hk, ↓reduceIte]
            exact emaWeight_ge hb20.le hb21 (Fin.le_iff_val_le_val.1 hk)
          calc emaRow b1 t k ^ 2 / emaRow b2 t k ≤ emaRow b1 t k ^ 2 / (b2 ^ (t : ℕ) / ((t : ℕ) + 1)) :=
                div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) hc
            _ = B * emaRow b1 t k ^ 2 := by simp only [B]; field_simp
            _ ≤ B * emaRow b1 t k := mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
        · simp [emaRow, hk]
    _ = B := by rw [← Finset.mul_sum, sum_emaRow hb10 hb11 t, mul_one]

/-- Steps 1–6: Λ_t² ≤ 6/bmin⁵. -/
lemma lambda_sq_early_le {b1 b2 bmin : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hm0 : 0 < bmin) (hmb : bmin ≤ b2)
    (hb21 : b2 < 1) {K : ℕ} (t : Fin K) (ht : (t : ℕ) < 6) :
    ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ 6 / bmin ^ 5 := by
  refine (lambda_sq_le hb10 hb11 (hm0.trans_le hmb) hb21 t).trans (div_le_div₀ (by norm_num) ?_ (by positivity) ?_)
  · exact_mod_cast (by omega : (t : ℕ) + 1 ≤ 6)
  · exact (pow_le_pow_of_le_one hm0.le (hmb.trans hb21.le) (by omega : (t : ℕ) ≤ 5)).trans
      (pow_le_pow_left₀ hm0.le hmb _)

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {ξ : ℕ → Ω → ℝ}

/-- `adam_sde_ema_neg_moment` on the canonical window. -/
lemma ema_negMomentLine (hind : iIndepFun ξ) (hlaw : ∀ j, HasLaw (ξ j) N1) {b2 : ℕ → ℝ} {bmin : ℝ}
    (hm0 : 0 < bmin) (hb2 : ∀ K, bmin ≤ b2 K ∧ b2 K < 1) {p : ℕ} (hp : 1 ≤ p) {K : ℕ} (t : Fin K)
    (ht : 2 * p ≤ (t : ℕ)) :
    NegMomentLine (emaRow (b2 K) t) p
      (((p : ℝ) * (2 * p + 1) * Real.exp (1 / bmin) / bmin ^ (2 * p)) ^ p / (p - 1).factorial) := fun s _ => by
  obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
  have hF : Measurable fun x : Fin K → ℝ => 1 / (∑ k, emaRow (b2 K) t k * (s + x k) ^ 2) ^ p := by fun_prop
  obtain ⟨hi, hle⟩ := adam_sde_ema_neg_moment_identity_holds ξ b2 bmin p hind hlaw hm0 hb2 hp K t ht s
  exact ⟨integrable_of_vec hindζ hlawζ hF hi, (integral_vec hindζ hlawζ hF).symm.trans_le hle⟩

lemma variance_vec {n : ℕ} {ζ : Fin n → Ω → ℝ} (hind : iIndepFun ζ) (hlaw : ∀ k, HasLaw (ζ k) N1)
    {F : (Fin n → ℝ) → ℝ} (hF : Measurable F) : variance (fun ω => F (fun k => ζ k ω)) volume = Var[F; γ n] := by
  have hX := hasLaw_vec hind hlaw
  rw [show γ n = (volume : Measure Ω).map (fun ω k => ζ k ω) from hX.map_eq.symm,
    variance_map (by rw [hX.map_eq]; exact hF.aemeasurable) hX.aemeasurable]
  rfl

/-! ### Drift -/

/-- E S(r) for 0 ≤ r ≤ 1: steps t + 1 ≥ 7 within L r² of J_t r ∈ [r/(√3 + e), J r], steps 1–6 within ±√Λ₂. -/
lemma ema_mean_bounds (hind : iIndepFun ξ) (hlaw : ∀ j, HasLaw (ξ j) N1) {b1 b2 bmin e : ℝ} (hb10 : 0 ≤ b1)
    (hb11 : b1 < 1) (hm0 : 0 < bmin) (hmb : bmin ≤ b2) (hb21 : b2 < 1) (he : 0 < e) {K : ℕ} {r Jm L : ℝ}
    (hr0 : 0 ≤ r) (hJm : 0 ≤ Jm) (hL : 0 ≤ L)
    (hJ : ∀ t : Fin K, 6 ≤ (t : ℕ) →
      ∑ k, emaRow b1 t k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 / (Real.sqrt (∑ l, emaRow b2 t l * ξ ((l : ℕ) + 1) ω ^ 2) + e)
        ≤ Jm)
    (hrem : ∀ t : Fin K, 6 ≤ (t : ℕ) →
      |(∫ ω, stepAt (emaRow b1) (emaRow b2) e r t (fun k => ξ ((k : ℕ) + 1) ω)) -
        (∑ k, emaRow b1 t k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 /
          (Real.sqrt (∑ l, emaRow b2 t l * ξ ((l : ℕ) + 1) ω ^ 2) + e)) * r| ≤ L * r ^ 2) :
    K * (r / (Real.sqrt 3 + e) - L * r ^ 2) - 6 * (r / (Real.sqrt 3 + e) + Real.sqrt (6 / bmin ^ 5)) ≤
        ∫ ω, incr (emaRow b1) (emaRow b2) e r (fun k : Fin K => ξ ((k : ℕ) + 1) ω) ∧
      ∫ ω, incr (emaRow b1) (emaRow b2) e r (fun k : Fin K => ξ ((k : ℕ) + 1) ω) ≤
        K * (Jm * r + L * r ^ 2) + 6 * Real.sqrt (6 / bmin ^ 5) := by
  obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
  have hb20 : 0 < b2 := hm0.trans_le hmb
  set Λ := Real.sqrt (6 / bmin ^ 5)
  set ψ3 := 1 / (Real.sqrt 3 + e)
  have hψ3 : 0 ≤ ψ3 := by positivity
  set R : Fin K → ℝ := fun t => ∫ ω, stepAt (emaRow b1) (emaRow b2) e r t (fun k => ξ ((k : ℕ) + 1) ω)
  have h1 : Integrable (fun y : ℝ => y) N1 := by simpa using integrable_pow_gauss 1
  have hint : ∀ t, Integrable fun ω => stepAt (emaRow b1) (emaRow b2) e r t (fun k => ξ ((k : ℕ) + 1) ω) :=
    fun t => (adam_sde_centring_identity_holds K N1 (fun k ω => ξ ((k : ℕ) + 1) ω) (emaRow b1 t) (emaRow b2 t) e h1
      gauss_symm hindζ hlawζ he).1 r
  have hS : ∫ ω, incr (emaRow b1) (emaRow b2) e r (fun k : Fin K => ξ ((k : ℕ) + 1) ω) = ∑ t, R t :=
    integral_finsetSum _ fun t _ => hint t
  have hearly : ∀ t : Fin K, (t : ℕ) < 6 → |R t| ≤ Λ := fun t ht => by
    have hb : ∀ ω, ‖stepAt (emaRow b1) (emaRow b2) e r t (fun k => ξ ((k : ℕ) + 1) ω)‖ ≤ Λ := fun ω => by
      rw [Real.norm_eq_abs, stepAt_eq]
      exact (abs_upd_le_lambda (emaRow_nonneg hb20.le hb21 t) (fun k h => emaRow_eq_zero hb20 hb21 t k h) he _).trans
        (Real.sqrt_le_sqrt (lambda_sq_early_le hb10 hb11 hm0 hmb hb21 t ht))
    simpa using norm_integral_le_of_norm_le_const (μ := volume) (Filter.Eventually.of_forall hb)
  have hJlow : ∀ t : Fin K, ψ3 ≤
      ∑ k, emaRow b1 t k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 / (Real.sqrt (∑ l, emaRow b2 t l * ξ ((l : ℕ) + 1) ω ^ 2) + e) :=
    fun t => by
    have h := adam_sde_susceptibility_bounds_identity_holds K (fun k ω => ξ ((k : ℕ) + 1) ω) (emaRow b1 t)
      (emaRow b2 t) e hindζ hlawζ he (emaRow_nonneg hb10 hb11 t) (emaRow_nonneg hb20.le hb21 t)
      (sum_emaRow hb10 hb11 t) (sum_emaRow hb20.le hb21 t)
    refine le_trans ?_ h.1
    calc ψ3 = ∑ k, emaRow b1 t k * ψ3 := by rw [← Finset.sum_mul, sum_emaRow hb10 hb11 t, one_mul]
      _ ≤ ∑ k, emaRow b1 t k / (Real.sqrt (1 + 2 * emaRow b2 t k) + e) := Finset.sum_le_sum fun k _ => by
          rw [div_eq_mul_one_div (emaRow b1 t k)]
          refine mul_le_mul_of_nonneg_left (one_div_le_one_div_of_le (by positivity) ?_) (emaRow_nonneg hb10 hb11 t k)
          have hle : emaRow b2 t k ≤ 1 := (sum_emaRow hb20.le hb21 t) ▸
            Finset.single_le_sum (fun l _ => emaRow_nonneg hb20.le hb21 t l) (Finset.mem_univ k)
          linarith [Real.sqrt_le_sqrt (show 1 + 2 * emaRow b2 t k ≤ 3 by linarith)]
  have hLr : 0 ≤ L * r ^ 2 := by positivity
  have hΛ : 0 ≤ Λ := Real.sqrt_nonneg _
  have hlow : ∀ t : Fin K, ψ3 * r - L * r ^ 2 - (if (t : ℕ) < 6 then ψ3 * r + Λ else 0) ≤ R t := fun t => by
    by_cases ht : (t : ℕ) < 6
    · simp only [ht, ↓reduceIte]
      linarith [(abs_le.1 (hearly t ht)).1]
    · simp only [ht, ↓reduceIte]
      have := (abs_le.1 (hrem t (by omega))).1
      nlinarith [mul_le_mul_of_nonneg_right (hJlow t) hr0]
  have hup : ∀ t : Fin K, R t ≤ Jm * r + L * r ^ 2 + (if (t : ℕ) < 6 then Λ else 0) := fun t => by
    by_cases ht : (t : ℕ) < 6
    · simp only [ht, ↓reduceIte]
      have := (abs_le.1 (hearly t ht)).2
      nlinarith [mul_nonneg hJm hr0]
    · simp only [ht, ↓reduceIte]
      have := (abs_le.1 (hrem t (by omega))).2
      nlinarith [mul_le_mul_of_nonneg_right (hJ t (by omega)) hr0]
  have e1 := sum_early_le (K := K) 6 (X := ψ3 * r + Λ) (by positivity)
  have e2 := sum_early_le (K := K) 6 hΛ
  have hcard : ∀ y : ℝ, ∑ _t : Fin K, y = K * y := fun y => by simp
  have l1 := Finset.sum_le_sum fun t (_ : t ∈ Finset.univ) => hlow t
  have l2 := Finset.sum_le_sum fun t (_ : t ∈ Finset.univ) => hup t
  rw [Finset.sum_sub_distrib, hcard] at l1
  rw [Finset.sum_add_distrib, hcard] at l2
  rw [hS]
  push_cast at e1 e2
  constructor
  · simp only [ψ3, div_eq_mul_one_div r] at l1 e1 ⊢
    linarith
  · linarith

end TensorEngine.AdamSdeLimit
