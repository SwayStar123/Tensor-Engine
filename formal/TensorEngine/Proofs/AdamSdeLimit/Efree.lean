/- Var S_K(r) = Θ(K) for |r| ≤ 1 with constants free of e (`claims/adam_sde_limit.py`, D4), for general rows on the
   canonical space: steps t ≥ t₀ have E[1/V(s)] ≤ K₁, E[1/V(s)³] ≤ K₃ for |s| ≤ 1, steps t < t₀ have
   Σ a²/c ≤ Λ₂ (so |u_t| ≤ √Λ₂ pathwise).
   Lower: Var S(r) ≥ Cov(S(r), M)²/Var M, M = Σ_k W_k ξ_k, Var M = Σ W²; Cov(S(0), M) ≥ Σ W²/(√3 + e) (sign flips and
   Jensen per row), late steps move Cov by at most |r| Σ_k W_k (a_tk K₁ + c_tk (320 + 9K₃/8)) (`Step.lean`), early ones
   by at most 2√Λ₂ E|M| ≤ 2√Λ₂ √(Σ W²).
   Upper: Var S(r) ≤ 2 Var S(0) + 2 E(S(r) − S(0))², and E(S(r) − S(0))² ≤ 2K² r² (2K₁ + 10 + 4K₃/3) + 8 t₀² Λ₂
   (`TwoPoint.lean`). -/
import TensorEngine.Proofs.AdamSde.Bounds
import TensorEngine.Proofs.AdamSdeLimit.Increment
import TensorEngine.Proofs.AdamSdeLimit.Step
import TensorEngine.Proofs.AdamSdeLimit.TwoPoint
import TensorEngine.Proofs.AdamSdeLimit.Variance

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSdeLimit

open AdamSde

section Row

variable {n : ℕ}

lemma integrable_lin (W : Fin n → ℝ) : Integrable (fun x : Fin n → ℝ => ∑ k, W k * x k) (γ n) :=
  integrable_finsetSum _ fun k _ => (by simpa using integrable_coord_pow k 1 : Integrable (fun x : Fin n → ℝ =>
    x k) (γ n)).const_mul (W k)

/-- E(Σ_k W_k ξ_k)² = Σ W². -/
lemma integral_lin_sq (W : Fin n → ℝ) : ∫ x, (∑ k, W k * x k) ^ 2 ∂γ n = ∑ k, W k ^ 2 := by
  have h := integral_odd_mul gauss_symm (integrable_pow_gauss 2) (fun k _ => W k) (fun k _ => W k)
    (fun _ => measurable_const) (fun _ => measurable_const) (M := ∑ j, |W j|) (M' := ∑ j, |W j|)
    (fun k _ => Finset.single_le_sum (f := fun j => |W j|) (fun j _ => abs_nonneg _) (Finset.mem_univ k))
    (fun k _ => Finset.single_le_sum (f := fun j => |W j|) (fun j _ => abs_nonneg _) (Finset.mem_univ k))
  have hl : ∀ x : Fin n → ℝ, (∑ k, W k * x k) ^ 2 = (∑ k, x k * W k) * (∑ l, x l * W l) := fun x => by
    rw [sq]
    congr 1 <;> exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  simp_rw [hl]
  refine h.trans (Finset.sum_congr rfl fun k _ => ?_)
  rw [show (fun x : Fin n → ℝ => x k ^ 2 * (W k * W k)) = fun x => W k ^ 2 * x k ^ 2 by funext x; ring,
    integral_const_mul, integral_coord_sq, mul_one]

lemma integral_lin (W : Fin n → ℝ) : ∫ x, ∑ k, W k * x k ∂γ n = 0 := by
  rw [integral_finsetSum _ fun k _ => (by simpa using integrable_coord_pow k 1 : Integrable (fun x : Fin n → ℝ =>
    x k) (γ n)).const_mul (W k)]
  refine Finset.sum_eq_zero fun k _ => ?_
  rw [integral_const_mul, (integral_coord k (f := fun y => y) measurable_id).trans moment1, mul_zero]

/-- E|Σ_k W_k ξ_k| ≤ √(Σ W²). -/
lemma integral_abs_lin_le (W : Fin n → ℝ) : ∫ x, |∑ k, W k * x k| ∂γ n ≤ Real.sqrt (∑ k, W k ^ 2) := by
  set S := ∑ k, W k ^ 2
  have hS : 0 ≤ S := Finset.sum_nonneg fun k _ => sq_nonneg _
  rcases hS.eq_or_lt with h0 | hpos
  · have hW : ∀ k, W k = 0 := fun k => by
      have := (Finset.sum_eq_zero_iff_of_nonneg fun k _ => sq_nonneg (W k)).1 h0.symm k (Finset.mem_univ k)
      exact pow_eq_zero_iff (n := 2) (by norm_num) |>.1 this
    simp [hW]
  set lam := Real.sqrt S
  have hl : 0 < lam := Real.sqrt_pos.2 hpos
  have hpt : ∀ x : Fin n → ℝ, |∑ k, W k * x k| ≤ ((∑ k, W k * x k) ^ 2 / lam + lam) / 2 := fun x => by
    have h2 : 2 * lam * |∑ k, W k * x k| ≤ (∑ k, W k * x k) ^ 2 + lam ^ 2 := by
      nlinarith [sq_nonneg (|∑ k, W k * x k| - lam), sq_abs (∑ k, W k * x k)]
    have he : ((∑ k, W k * x k) ^ 2 / lam + lam) / 2 = ((∑ k, W k * x k) ^ 2 + lam ^ 2) / (2 * lam) := by
      field_simp
    rw [he, le_div_iff₀ (by positivity)]
    linarith
  have hsq : Integrable (fun x : Fin n → ℝ => (∑ k, W k * x k) ^ 2) (γ n) := by
    refine Integrable.mono' (g := fun x => (∑ k, W k ^ 2) * ∑ k, x k ^ 2)
      ((integrable_finsetSum _ fun k _ => integrable_coord_pow k 2).const_mul _)
      ((integrable_lin W).aestronglyMeasurable.pow 2)
      (Filter.Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  calc ∫ x, |∑ k, W k * x k| ∂γ n ≤ ∫ x, ((∑ k, W k * x k) ^ 2 / lam + lam) / 2 ∂γ n :=
        integral_mono (integrable_lin W).abs (((hsq.div_const lam).add (integrable_const lam)).div_const 2) hpt
    _ = (S / lam + lam) / 2 := by
        rw [integral_div, integral_add (hsq.div_const lam) (integrable_const lam), integral_div, integral_lin_sq,
          integral_const, probReal_univ, one_smul]
    _ = lam := by
        have : S = lam ^ 2 := (Real.sq_sqrt hS).symm
        rw [this]
        field_simp
        ring

variable {a c : Fin n → ℝ} {e : ℝ}

lemma upd_mul_lin (W : Fin n → ℝ) (s : ℝ) (x : Fin n → ℝ) :
    upd a c e (fun l => x l + s) * ∑ k, W k * x k = ∑ k, W k * (x k * upd a c e (fun l => x l + s)) := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

lemma integrable_upd_mul_lin (hc0 : ∀ l, 0 ≤ c l) (hac : ∀ l, c l = 0 → a l = 0) (he : 0 < e)
    (W : Fin n → ℝ) (s : ℝ) :
    Integrable (fun x : Fin n → ℝ => upd a c e (fun l => x l + s) * ∑ k, W k * x k) (γ n) := by
  simp_rw [upd_mul_lin]
  exact integrable_finsetSum _ fun k _ => (integrable_coord_mul_upd hc0 hac he k s).const_mul (W k)

/-- E[u(ξ + s𝟙) Σ_k W_k ξ_k] = Σ_k W_k E[ξ_k u(ξ + s𝟙)]. -/
lemma integral_upd_mul_lin (hc0 : ∀ l, 0 ≤ c l) (hac : ∀ l, c l = 0 → a l = 0) (he : 0 < e)
    (W : Fin n → ℝ) (s : ℝ) :
    ∫ x, upd a c e (fun l => x l + s) * ∑ k, W k * x k ∂γ n =
      ∑ k, W k * ∫ x, x k * upd a c e (fun l => x l + s) ∂γ n := by
  simp_rw [upd_mul_lin]
  rw [integral_finsetSum _ fun k _ => (integrable_coord_mul_upd hc0 hac he k s).const_mul (W k)]
  simp_rw [integral_const_mul]

/-- A late step moves E[u M] by at most |r| Σ_k W_k (a_k K₁ + c_k (320 + 9K₃/8)). -/
lemma cov_shift_late (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1) (hc0 : ∀ l, 0 ≤ c l) (hc : ∑ l, c l = 1)
    (hac : ∀ l, c l = 0 → a l = 0) (he : 0 < e) (hl : ∀ k, ∃ l, l ≠ k ∧ 0 < c l) {K1 K3 : ℝ}
    (h1 : NegMomentLine c 1 K1) (h3 : NegMomentLine c 3 K3) {W : Fin n → ℝ} (hW : ∀ k, 0 ≤ W k) {r : ℝ} (hr : |r| ≤ 1) :
    ∫ x, upd a c e (fun l => x l + 0) * ∑ k, W k * x k ∂γ n -
        |r| * ∑ k, W k * (a k * K1 + c k * (320 + 9 / 8 * K3)) ≤
      ∫ x, upd a c e (fun l => x l + r) * ∑ k, W k * x k ∂γ n := by
  rw [integral_upd_mul_lin hc0 hac he, integral_upd_mul_lin hc0 hac he, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun k _ => ?_
  have hb := coord_increment_le ha0 ha hc0 hc hac he (hl k) h1 h3 hr
  have e0 : ∫ x, x k * upd a c e (fun l => x l + 0) ∂γ n = ∫ x, x k * upd a c e x ∂γ n := by simp
  rw [e0]
  have := mul_le_mul_of_nonneg_left (show ∫ x, x k * upd a c e x ∂γ n - |r| * (a k * K1 + c k * (320 + 9 / 8 * K3)) ≤
    ∫ x, x k * upd a c e (fun l => x l + r) ∂γ n by linarith [(abs_le.1 hb).1]) (hW k)
  linarith

/-- An early step (Σ a²/c ≤ Λ₂) moves E[u M] by at most 2 √Λ₂ E|M|. -/
lemma cov_shift_early (hc0 : ∀ l, 0 ≤ c l) (hac : ∀ l, c l = 0 → a l = 0) (he : 0 < e) {Λ2 : ℝ}
    (hΛ : ∑ l, a l ^ 2 / c l ≤ Λ2) (W : Fin n → ℝ) (r : ℝ) :
    ∫ x, upd a c e (fun l => x l + 0) * ∑ k, W k * x k ∂γ n -
        2 * Real.sqrt Λ2 * ∫ x, |∑ k, W k * x k| ∂γ n ≤
      ∫ x, upd a c e (fun l => x l + r) * ∑ k, W k * x k ∂γ n := by
  have i0 := integrable_upd_mul_lin hc0 hac he W 0
  have ir := integrable_upd_mul_lin hc0 hac he W r
  have hsq : Real.sqrt (∑ l, a l ^ 2 / c l) ≤ Real.sqrt Λ2 := Real.sqrt_le_sqrt hΛ
  have hreal : ∀ u1 u0 m s L : ℝ, |u1| ≤ s → |u0| ≤ s → s ≤ L → -(2 * L * |m|) ≤ u1 * m - u0 * m := by
    intro u1 u0 m s L h1 h0 hL
    have h3 : |u1 - u0| ≤ 2 * L := by linarith [abs_sub u1 u0]
    have h4 : |(u1 - u0) * m| ≤ 2 * L * |m| := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right h3 (abs_nonneg _)
    linarith [neg_abs_le ((u1 - u0) * m), show u1 * m - u0 * m = (u1 - u0) * m by ring]
  have hpt : ∀ x : Fin n → ℝ, -(2 * Real.sqrt Λ2 * |∑ k, W k * x k|) ≤
      upd a c e (fun l => x l + r) * ∑ k, W k * x k - upd a c e (fun l => x l + 0) * ∑ k, W k * x k := fun x =>
    hreal _ _ _ _ _ (abs_upd_le_lambda hc0 hac he _) (abs_upd_le_lambda hc0 hac he _) hsq
  set F : (Fin n → ℝ) → ℝ := fun x => upd a c e (fun l => x l + r) * ∑ k, W k * x k
  set F0 : (Fin n → ℝ) → ℝ := fun x => upd a c e (fun l => x l + 0) * ∑ k, W k * x k
  set Ml : (Fin n → ℝ) → ℝ := fun x => 2 * Real.sqrt Λ2 * |∑ k, W k * x k|
  have iM : Integrable (fun x => -Ml x) (γ n) := ((integrable_lin W).abs.const_mul (2 * Real.sqrt Λ2)).neg
  have iD : Integrable (fun x => F x - F0 x) (γ n) := ir.sub i0
  have hmono : ∫ x, -Ml x ∂γ n ≤ ∫ x, (F x - F0 x) ∂γ n := integral_mono iM iD hpt
  rw [integral_neg, integral_sub ir i0] at hmono
  have hMl : ∫ x, Ml x ∂γ n = 2 * Real.sqrt Λ2 * ∫ x, |∑ k, W k * x k| ∂γ n := integral_const_mul _ _
  linarith

/-- E[u(ξ) M] ≥ Σ_k a_k W_k/(√3 + e) for W ≥ 0 (sign flips: E[u M] = Σ_k a_k W_k E[ξ_k² ψ]; Jensen per k). -/
lemma cov_zero_row (ha0 : ∀ l, 0 ≤ a l) (hc0 : ∀ l, 0 ≤ c l) (hc : ∑ l, c l = 1) (he : 0 < e)
    {W : Fin n → ℝ} (hW : ∀ k, 0 ≤ W k) :
    ∑ k, a k * W k / (Real.sqrt 3 + e) ≤ ∫ x, upd a c e (fun l => x l + 0) * ∑ k, W k * x k ∂γ n := by
  have hu : ∀ x : Fin n → ℝ, upd a c e (fun l => x l + 0) * ∑ k, W k * x k =
      (∑ k, x k * (fun k y => a k * psi c e y) k (sqv x)) * (∑ l, x l * (fun l (_ : Fin n → ℝ) => W l) l (sqv x)) :=
    fun x => by
    simp only [add_zero, upd, psi, sqv]
    congr 1
    · rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun k _ => by ring
    · exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  simp_rw [hu]
  rw [integral_odd_mul gauss_symm (integrable_pow_gauss 2) _ _ (fun k => (measurable_psi c e).const_mul _)
    (fun _ => measurable_const) (M := ∑ j, |a j| * (1 / e)) (M' := ∑ j, |W j|)
    (fun k y => by
      rw [abs_mul]
      exact (mul_le_mul_of_nonneg_left (abs_psi_le c he y) (abs_nonneg _)).trans
        (Finset.single_le_sum (f := fun j => |a j| * (1 / e)) (fun j _ => by positivity) (Finset.mem_univ k)))
    (fun k _ => Finset.single_le_sum (f := fun j => |W j|) (fun j _ => abs_nonneg _) (Finset.mem_univ k))]
  refine Finset.sum_le_sum fun k _ => ?_
  have hI := (suscept_bounds c hc0 hc he k).1
  have hck : c k ≤ 1 := hc ▸ Finset.single_le_sum (fun l _ => hc0 l) (Finset.mem_univ k)
  have h3 : 1 / (Real.sqrt 3 + e) ≤ 1 / (Real.sqrt (1 + 2 * c k) + e) :=
    one_div_le_one_div_of_le (by positivity) (by linarith [Real.sqrt_le_sqrt (show 1 + 2 * c k ≤ 3 by linarith)])
  have heq : ∫ x, x k ^ 2 * ((fun k y => a k * psi c e y) k (sqv x) * (fun l (_ : Fin n → ℝ) => W l) k (sqv x)) ∂γ n =
      a k * W k * ∫ x, x k ^ 2 / (Real.sqrt (∑ l, c l * x l ^ 2) + e) ∂γ n := by
    rw [← integral_const_mul]
    congr 1
    funext x
    simp only [psi, sqv]
    ring
  rw [heq, div_eq_mul_one_div]
  exact mul_le_mul_of_nonneg_left (h3.trans hI) (mul_nonneg (ha0 k) (hW k))

end Row

section Rows

variable {K : ℕ} {a c : Fin K → Fin K → ℝ} {e : ℝ}

lemma stepAt_eq (a c : Fin K → Fin K → ℝ) (e r : ℝ) (t : Fin K) (x : Fin K → ℝ) :
    stepAt a c e r t x = upd (a t) (c t) e (fun l => x l + r) := by
  unfold stepAt upd
  simp only [add_comm r]

/-- At most t₀ indices t : Fin K have t < t₀. -/
lemma sum_early_le (t0 : ℕ) {X : ℝ} (hX : 0 ≤ X) :
    ∑ t : Fin K, (if (t : ℕ) < t0 then X else 0) ≤ t0 * X := by
  rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
  refine mul_le_mul_of_nonneg_right ?_ hX
  have : (Finset.univ.filter fun t : Fin K => (t : ℕ) < t0).card ≤ t0 := by
    refine (Finset.card_le_card_of_injOn (fun t : Fin K => (t : ℕ)) (fun t ht => ?_)
      (fun t _ s _ h => Fin.ext h)).trans (Finset.card_range t0).le
    simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq] at ht
    simpa using ht
  exact_mod_cast this

/-- |S(r)| ≤ Σ_t Λ_t pathwise: S(r) is bounded, so in L². -/
lemma memLp_incr (hc0 : ∀ t k, 0 ≤ c t k) (hac : ∀ t k, c t k = 0 → a t k = 0) (he : 0 < e) (r : ℝ) :
    MemLp (incr a c e r) 2 (γ K) :=
  MemLp.of_bound (measurable_incr a c e r).aestronglyMeasurable (∑ t, Real.sqrt (∑ k, a t k ^ 2 / c t k))
    (Filter.Eventually.of_forall fun x => by
      rw [Real.norm_eq_abs]
      unfold incr
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun t _ => ?_)
      rw [stepAt_eq]
      exact abs_upd_le_lambda (hc0 t) (hac t) he _)

lemma memLp_lin (W : Fin K → ℝ) : MemLp (fun x : Fin K → ℝ => ∑ k, W k * x k) 2 (γ K) :=
  memLp_finsetSum _ fun k _ => ((memLp_two_iff_integrable_sq (measurable_pi_apply k).aestronglyMeasurable).2
    (integrable_coord_pow k 2)).const_mul (W k)

/-- Cov(S(r), M)² ≤ Var S(r) Var M, M = Σ_k W_k ξ_k, Var M = Σ W². -/
lemma cov_sq_le (hc0 : ∀ t k, 0 ≤ c t k) (hac : ∀ t k, c t k = 0 → a t k = 0) (he : 0 < e) (r : ℝ) :
    (∫ x, incr a c e r x * ∑ k, (∑ t, a t k) * x k ∂γ K) ^ 2 ≤
      Var[incr a c e r; γ K] * ∑ k, (∑ t, a t k) ^ 2 := by
  set W : Fin K → ℝ := fun k => ∑ t, a t k
  have hX := memLp_incr hc0 hac he r (a := a)
  have hY := memLp_lin W
  have hEM0 : ∫ x, ∑ k, W k * x k ∂γ K = 0 := integral_lin W
  have hVM : Var[fun x : Fin K → ℝ => ∑ k, W k * x k; γ K] = ∑ k, W k ^ 2 := by
    rw [variance_of_integral_eq_zero hY.aemeasurable hEM0, integral_lin_sq]
  have hsq := covariance_sq_le hX hY
  rwa [covariance_eq_sub hX hY, hEM0, mul_zero, sub_zero, hVM] at hsq

/-- The covariance of S(r) with M = Σ_k W_k ξ_k, free of e: at least
    Σ W²/(√3 + e) − |r| (K₁ Σ W² + (320 + 9K₃/8) Σ_k W_k W^c_k) − 2 t₀ √Λ₂ √(Σ W²). -/
theorem cov_lower (ha0 : ∀ t k, 0 ≤ a t k) (ha : ∀ t, ∑ k, a t k = 1) (hc0 : ∀ t k, 0 ≤ c t k)
    (hc : ∀ t, ∑ k, c t k = 1) (hac : ∀ t k, c t k = 0 → a t k = 0) (he : 0 < e) {t0 : ℕ} {Λ2 K1 K3 : ℝ}
    (hK1 : 0 ≤ K1) (hK3 : 0 ≤ K3)
    (hlate : ∀ t : Fin K, t0 ≤ (t : ℕ) →
      (∀ k, ∃ l, l ≠ k ∧ 0 < c t l) ∧ NegMomentLine (c t) 1 K1 ∧ NegMomentLine (c t) 3 K3)
    (hearly : ∀ t : Fin K, (t : ℕ) < t0 → ∑ k, a t k ^ 2 / c t k ≤ Λ2) {r : ℝ} (hr : |r| ≤ 1) :
    (∑ k, (∑ t, a t k) ^ 2) / (Real.sqrt 3 + e) -
        |r| * (K1 * ∑ k, (∑ t, a t k) ^ 2 + (320 + 9 / 8 * K3) * ∑ k, (∑ t, a t k) * ∑ t, c t k) -
        2 * t0 * Real.sqrt Λ2 * Real.sqrt (∑ k, (∑ t, a t k) ^ 2) ≤
      ∫ x, incr a c e r x * ∑ k, (∑ t, a t k) * x k ∂γ K := by
  set W : Fin K → ℝ := fun k => ∑ t, a t k
  have hW : ∀ k, 0 ≤ W k := fun k => Finset.sum_nonneg fun t _ => ha0 t k
  set B := 320 + 9 / 8 * K3
  have hB : 0 ≤ B := by positivity
  set EM := ∫ x, |∑ k, W k * x k| ∂γ K
  have hEM : 0 ≤ EM := integral_nonneg fun x => abs_nonneg _
  have hsplit : ∫ x, incr a c e r x * ∑ k, W k * x k ∂γ K =
      ∑ t, ∫ x, upd (a t) (c t) e (fun l => x l + r) * ∑ k, W k * x k ∂γ K := by
    simp only [incr, stepAt_eq, Finset.sum_mul]
    exact integral_finsetSum _ fun t _ => integrable_upd_mul_lin (hc0 t) (hac t) he W r
  set late : Fin K → ℝ := fun t => |r| * ∑ k, W k * (a t k * K1 + c t k * B)
  have hlate0 : ∀ t, 0 ≤ late t := fun t => mul_nonneg (abs_nonneg r) (Finset.sum_nonneg fun k _ =>
    mul_nonneg (hW k) (add_nonneg (mul_nonneg (ha0 t k) hK1) (mul_nonneg (hc0 t k) hB)))
  have hstep : ∀ t, ∫ x, upd (a t) (c t) e (fun l => x l + 0) * ∑ k, W k * x k ∂γ K -
      (late t + if (t : ℕ) < t0 then 2 * Real.sqrt Λ2 * EM else 0) ≤
      ∫ x, upd (a t) (c t) e (fun l => x l + r) * ∑ k, W k * x k ∂γ K := fun t => by
    by_cases ht : (t : ℕ) < t0
    · have := cov_shift_early (hc0 t) (hac t) he (hearly t ht) W r
      simp only [ht, ↓reduceIte]
      linarith [hlate0 t]
    · obtain ⟨hl, h1, h3⟩ := hlate t (by omega)
      have := cov_shift_late (ha0 t) (ha t) (hc0 t) (hc t) (hac t) he hl h1 h3 hW hr
      simp only [ht, ↓reduceIte]
      linarith
  have hzero : (∑ k, W k ^ 2) / (Real.sqrt 3 + e) ≤
      ∑ t, ∫ x, upd (a t) (c t) e (fun l => x l + 0) * ∑ k, W k * x k ∂γ K := by
    calc (∑ k, W k ^ 2) / (Real.sqrt 3 + e) = ∑ t, ∑ k, a t k * W k / (Real.sqrt 3 + e) := by
          rw [Finset.sum_comm, Finset.sum_div]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [← Finset.sum_div, ← Finset.sum_mul]
          show W k ^ 2 / _ = W k * W k / _
          ring
      _ ≤ _ := Finset.sum_le_sum fun t _ => cov_zero_row (ha0 t) (hc0 t) (hc t) he hW
  have hlatesum : ∑ t, late t = |r| * (K1 * ∑ k, W k ^ 2 + B * ∑ k, W k * ∑ t, c t k) := by
    simp only [late, ← Finset.mul_sum]
    congr 1
    rw [Finset.sum_comm, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
    ring
  have hearlysum := sum_early_le (K := K) t0 (X := 2 * Real.sqrt Λ2 * EM) (by positivity)
  have hEMle : 2 * t0 * Real.sqrt Λ2 * EM ≤ 2 * t0 * Real.sqrt Λ2 * Real.sqrt (∑ k, W k ^ 2) :=
    mul_le_mul_of_nonneg_left (integral_abs_lin_le W) (by positivity)
  have hsum := Finset.sum_le_sum fun t (_ : t ∈ Finset.univ) => hstep t
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, hlatesum] at hsum
  rw [hsplit]
  nlinarith

/-- Var S(r) ≥ C²/Σ W² for the covariance lower bound C ≥ 0 of `cov_lower`. -/
theorem var_lower (ha0 : ∀ t k, 0 ≤ a t k) (ha : ∀ t, ∑ k, a t k = 1) (hc0 : ∀ t k, 0 ≤ c t k)
    (hc : ∀ t, ∑ k, c t k = 1) (hac : ∀ t k, c t k = 0 → a t k = 0) (he : 0 < e) {t0 : ℕ} {Λ2 K1 K3 : ℝ}
    (hK1 : 0 ≤ K1) (hK3 : 0 ≤ K3)
    (hlate : ∀ t : Fin K, t0 ≤ (t : ℕ) →
      (∀ k, ∃ l, l ≠ k ∧ 0 < c t l) ∧ NegMomentLine (c t) 1 K1 ∧ NegMomentLine (c t) 3 K3)
    (hearly : ∀ t : Fin K, (t : ℕ) < t0 → ∑ k, a t k ^ 2 / c t k ≤ Λ2) {r : ℝ} (hr : |r| ≤ 1)
    (hC : 0 ≤ (∑ k, (∑ t, a t k) ^ 2) / (Real.sqrt 3 + e) -
        |r| * (K1 * ∑ k, (∑ t, a t k) ^ 2 + (320 + 9 / 8 * K3) * ∑ k, (∑ t, a t k) * ∑ t, c t k) -
        2 * t0 * Real.sqrt Λ2 * Real.sqrt (∑ k, (∑ t, a t k) ^ 2)) :
    ((∑ k, (∑ t, a t k) ^ 2) / (Real.sqrt 3 + e) -
        |r| * (K1 * ∑ k, (∑ t, a t k) ^ 2 + (320 + 9 / 8 * K3) * ∑ k, (∑ t, a t k) * ∑ t, c t k) -
        2 * t0 * Real.sqrt Λ2 * Real.sqrt (∑ k, (∑ t, a t k) ^ 2)) ^ 2 ≤
      Var[incr a c e r; γ K] * ∑ k, (∑ t, a t k) ^ 2 := by
  exact (pow_le_pow_left₀ hC (cov_lower ha0 ha hc0 hc hac he hK1 hK3 hlate hearly hr) 2).trans
    (cov_sq_le hc0 hac he r)

/-- Var S(0) ≥ Σ W²/(√3 + e)² for every K and every row, early ones included: Cov(S(0), M) ≥ Σ W²/(√3 + e)
    (`cov_zero_row`). -/
theorem var_zero_lower (ha0 : ∀ t k, 0 ≤ a t k) (hc0 : ∀ t k, 0 ≤ c t k) (hc : ∀ t, ∑ k, c t k = 1)
    (hac : ∀ t k, c t k = 0 → a t k = 0) (he : 0 < e) :
    (∑ k, (∑ t, a t k) ^ 2) / (Real.sqrt 3 + e) ^ 2 ≤ Var[incr a c e 0; γ K] := by
  set W : Fin K → ℝ := fun k => ∑ t, a t k
  have hW : ∀ k, 0 ≤ W k := fun k => Finset.sum_nonneg fun t _ => ha0 t k
  have hsplit : ∫ x, incr a c e 0 x * ∑ k, W k * x k ∂γ K =
      ∑ t, ∫ x, upd (a t) (c t) e (fun l => x l + 0) * ∑ k, W k * x k ∂γ K := by
    simp only [incr, stepAt_eq, Finset.sum_mul]
    exact integral_finsetSum _ fun t _ => integrable_upd_mul_lin (hc0 t) (hac t) he W 0
  have hcov : (∑ k, W k ^ 2) / (Real.sqrt 3 + e) ≤ ∫ x, incr a c e 0 x * ∑ k, W k * x k ∂γ K := by
    rw [hsplit]
    calc (∑ k, W k ^ 2) / (Real.sqrt 3 + e) = ∑ t, ∑ k, a t k * W k / (Real.sqrt 3 + e) := by
          rw [Finset.sum_comm, Finset.sum_div]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [← Finset.sum_div, ← Finset.sum_mul]
          show W k ^ 2 / _ = W k * W k / _
          ring
      _ ≤ _ := Finset.sum_le_sum fun t _ => cov_zero_row (ha0 t) (hc0 t) (hc t) he hW
  have hSW : 0 ≤ ∑ k, W k ^ 2 := Finset.sum_nonneg fun k _ => sq_nonneg _
  have hsq := (pow_le_pow_left₀ (by positivity) hcov 2).trans (cov_sq_le hc0 hac he 0)
  rcases hSW.eq_or_lt with h0 | hpos
  · rw [← h0, zero_div]
    exact variance_nonneg _ _
  · rw [div_pow, div_le_iff₀ (by positivity)] at hsq
    rw [div_le_iff₀ (by positivity)]
    nlinarith

/-- Var S(r) ≤ 2 Var S(0) + 2 (2K² r² (2K₁ + 10 + 4K₃/3) + 8 t₀² Λ₂), free of e. -/
theorem var_upper (ha0 : ∀ t k, 0 ≤ a t k) (ha : ∀ t, ∑ k, a t k = 1) (hc0 : ∀ t k, 0 ≤ c t k)
    (hc : ∀ t, ∑ k, c t k = 1) (hac : ∀ t k, c t k = 0 → a t k = 0) (he : 0 < e) {t0 : ℕ} {Λ2 K1 K3 : ℝ}
    (hΛ0 : 0 ≤ Λ2) (hK1 : 0 ≤ K1) (hK3 : 0 ≤ K3)
    (hlate : ∀ t : Fin K, t0 ≤ (t : ℕ) → NegMomentLine (c t) 1 K1 ∧ NegMomentLine (c t) 3 K3)
    (hearly : ∀ t : Fin K, (t : ℕ) < t0 → ∑ k, a t k ^ 2 / c t k ≤ Λ2) {r : ℝ} (hr : |r| ≤ 1) :
    Var[incr a c e r; γ K] ≤
      2 * Var[incr a c e 0; γ K] + 2 * (2 * K ^ 2 * r ^ 2 * (2 * K1 + 10 + 4 / 3 * K3) + 8 * t0 ^ 2 * Λ2) := by
  set B2 := 2 * K1 + 10 + 4 / 3 * K3
  have hB2 : 0 ≤ B2 := by positivity
  set Δ : Fin K → (Fin K → ℝ) → ℝ := fun t x => upd (a t) (c t) e (fun l => r + x l) - upd (a t) (c t) e x
  set D : (Fin K → ℝ) → ℝ := fun x => incr a c e r x - incr a c e 0 x
  have hD : ∀ x, D x = ∑ t, Δ t x := fun x => by
    simp only [D, Δ, incr, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    simp [stepAt, upd]
  have hΛt : ∀ t : Fin K, (t : ℕ) < t0 → ∀ x, |Δ t x| ≤ 2 * Real.sqrt Λ2 := fun t ht x => by
    have hs := Real.sqrt_le_sqrt (hearly t ht)
    have h1 := abs_upd_le_lambda (hc0 t) (hac t) he (fun l => r + x l)
    have h2 := abs_upd_le_lambda (hc0 t) (hac t) he x
    simp only [Δ]
    linarith [abs_sub (upd (a t) (c t) e (fun l => r + x l)) (upd (a t) (c t) e x)]
  set G : (Fin K → ℝ) → ℝ := fun x =>
    2 * K * ∑ t : Fin K, (if (t : ℕ) < t0 then 0 else Δ t x ^ 2) + 8 * t0 ^ 2 * Λ2
  have hpt : ∀ x, D x ^ 2 ≤ G x := fun x => by
    set A := ∑ t : Fin K, (if (t : ℕ) < t0 then 0 else Δ t x)
    set Bx := ∑ t : Fin K, (if (t : ℕ) < t0 then Δ t x else 0)
    have hAB : D x = A + Bx := by
      rw [hD, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs <;> ring
    have hA : A ^ 2 ≤ K * ∑ t : Fin K, (if (t : ℕ) < t0 then 0 else Δ t x ^ 2) := by
      refine (sq_sum_le _).trans_eq ?_
      congr 1
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs <;> ring
    have hB : |Bx| ≤ t0 * (2 * Real.sqrt Λ2) := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun t _ => ?_).trans
        (sum_early_le t0 (by positivity)))
      split_ifs with ht
      · exact hΛt t ht x
      · simp
    have hB2' : Bx ^ 2 ≤ 4 * t0 ^ 2 * Λ2 := by
      have := pow_le_pow_left₀ (abs_nonneg _) hB 2
      rw [sq_abs, mul_pow, mul_pow, Real.sq_sqrt hΛ0] at this
      linarith
    rw [hAB]
    simp only [G]
    nlinarith [sq_nonneg (A - Bx)]
  have hiΔ : ∀ t : Fin K, ¬ (t : ℕ) < t0 → Integrable (fun x => Δ t x ^ 2) (γ K) ∧
      ∫ x, Δ t x ^ 2 ∂γ K ≤ r ^ 2 * B2 := fun t ht => by
    obtain ⟨h1, h3⟩ := hlate t (by omega)
    exact integral_sq_upd_shift_sub_le (ha0 t) (ha t) (hc0 t) (hc t) he h1 h3 hr
  have hite : ∀ t : Fin K, Integrable (fun x => if (t : ℕ) < t0 then 0 else Δ t x ^ 2) (γ K) := fun t => by
    by_cases ht : (t : ℕ) < t0
    · simp only [ht, ite_true]
      exact integrable_const 0
    · simp only [ht, ite_false]
      exact (hiΔ t ht).1
  have hG : Integrable G (γ K) := ((integrable_finsetSum _ fun t _ => hite t).const_mul _).add (integrable_const _)
  have hGint : ∫ x, G x ∂γ K ≤ 2 * K ^ 2 * r ^ 2 * B2 + 8 * t0 ^ 2 * Λ2 := by
    simp only [G]
    rw [integral_add ((integrable_finsetSum _ fun t _ => hite t).const_mul _) (integrable_const _),
      integral_const_mul, integral_finsetSum _ fun t _ => hite t, integral_const, probReal_univ, one_smul]
    have hs : ∑ t : Fin K, ∫ x, (if (t : ℕ) < t0 then 0 else Δ t x ^ 2) ∂γ K ≤ K * (r ^ 2 * B2) := by
      calc ∑ t : Fin K, ∫ x, (if (t : ℕ) < t0 then 0 else Δ t x ^ 2) ∂γ K ≤ ∑ _t : Fin K, r ^ 2 * B2 :=
            Finset.sum_le_sum fun t _ => by
              by_cases ht : (t : ℕ) < t0
              · simp only [ht, ite_true, integral_zero]
                positivity
              · simp only [ht, ite_false]
                exact (hiΔ t ht).2
        _ = K * (r ^ 2 * B2) := by simp
    have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
    nlinarith [mul_le_mul_of_nonneg_left hs (by positivity : (0 : ℝ) ≤ 2 * K)]
  have hX0 := memLp_incr hc0 hac he 0 (a := a)
  have hXr := memLp_incr hc0 hac he r (a := a)
  have hDm : MemLp D 2 (γ K) := hXr.sub hX0
  have hVD : Var[D; γ K] ≤ 2 * K ^ 2 * r ^ 2 * B2 + 8 * t0 ^ 2 * Λ2 := by
    refine (variance_le_expectation_sq hDm.aestronglyMeasurable).trans ?_
    exact (integral_mono (hDm.integrable_sq) hG hpt).trans hGint
  have hsplitX : incr a c e r = fun x => incr a c e 0 x + D x := funext fun x => by simp only [D]; ring
  have key := abs_sqrt_variance_add_sub_le hX0 hDm
  rw [← hsplitX] at key
  have hv0 := variance_nonneg (incr a c e 0) (γ K)
  have hvD := variance_nonneg D (γ K)
  have hvr := variance_nonneg (incr a c e r) (γ K)
  have hup : Real.sqrt Var[incr a c e r; γ K] ≤ Real.sqrt Var[incr a c e 0; γ K] + Real.sqrt Var[D; γ K] := by
    linarith [(abs_le.1 key).2]
  have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hup 2
  rw [Real.sq_sqrt hvr, add_sq, Real.sq_sqrt hv0, Real.sq_sqrt hvD] at hsq
  nlinarith [sq_nonneg (Real.sqrt Var[incr a c e 0; γ K] - Real.sqrt Var[D; γ K]), Real.sq_sqrt hv0,
    Real.sq_sqrt hvD]

end Rows

end TensorEngine.AdamSdeLimit
