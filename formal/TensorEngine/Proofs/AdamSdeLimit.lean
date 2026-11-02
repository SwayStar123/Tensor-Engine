/- Proofs for `tensor_engine/claims/adam_sde_limit.py`: the batch / duration exponents of the executed Adam step from
   the AdamSde claims (helpers in `AdamSdeLimit/`). Sketch of `adam_sde_limit_classes`, r = φ/√K ≤ 1:
   - Drift (`ema_mean_bounds`): steps t + 1 ≥ 7 are within L r² of J_t r, J_t ∈ [1/(√3 + e), √(3K₁)]
     (adam_sde_ema_linear_response_efree), steps 1–6 within ±√Λ (|u_t| ≤ √(Σ a²/c), Σ a²/c ≤ 6/bmin⁵); K r = φ√K.
   - Diffusion lower (D4): Var S ≥ Cov(S, M)²/Var M for M = Σ_k W_k ξ_k, Var M = Σ W² ∈ [K, 6K]
     (adam_sde_limit_column_sums). Cov(S(0), M) ≥ Σ W²/(√3 + e) (sign flips, Jensen; this alone gives the φ = 0
     bound for every K). Each step t + 1 ≥ 7 moves E[ξ_k u_t] by at most |r| (a_tk K₁ + c_tk (320 + 9K₃/8)):
     one-coordinate Gaussian integration by parts on the line derivative, whose ξ_k-slope is
     ≤ a_k/V + c_k (polynomial + (9/8)/V³) for every e (`Coord.lean`, `Slope.lean`, `Step.lean`); summed with
     Σ_k W_k W^c_k ≤ √(Σ W²) √(6K), Cov moves by ≤ √6 B φ √(Σ W²). Steps 1–6 move it by ≤ 12 √Λ √(Σ W²).
   - Diffusion upper: √Var S(r) ≤ √Var S(0) + ‖S(r) − S(0)‖₂, Var S(0) from
     adam_sde_ema_integrated_covariance_efree, E(u_t(r) − u_t(0))² ≤ r² (2K₁ + 10 + 4K₃/3) for t + 1 ≥ 7. -/
import TensorEngine.Generated.AdamSdeLimit
import TensorEngine.Proofs.AdamSdeLimit.Classes
import TensorEngine.Proofs.AdamSdeLimit.Executed
import TensorEngine.Proofs.AdamSdeLimit.Rates

open MeasureTheory ProbabilityTheory Filter

namespace TensorEngine

open AdamSde AdamSdeLimit

theorem adam_sde_limit_column_sums_identity_holds : adam_sde_limit_column_sums_identity := by
  intro K b hb0 hb1 a
  refine ⟨fun k => ?_, colW_sq_bounds hb0 hb1 K⟩
  have hh : hsum K k = ∑ t : Fin K, if k ≤ t then 1 / ((t : ℝ) + 1) else 0 := by
    rw [hsum, ← Fin.sum_univ_eq_sum_range (fun t => if (k : ℕ) ≤ t then 1 / ((t : ℝ) + 1) else 0)]
    simp only [Fin.le_iff_val_le_val]
  rw [← hh]
  exact colW_le hb0 hb1 k

/-- V ≤ 2x² + 2y² from √V ≤ x + y. -/
lemma le_two_sq_add_of_sqrt_le {V x y : ℝ} (hV : 0 ≤ V) (h : Real.sqrt V ≤ x + y) : V ≤ 2 * x ^ 2 + 2 * y ^ 2 := by
  have h2 := pow_le_pow_left₀ (Real.sqrt_nonneg V) h 2
  rw [Real.sq_sqrt hV] at h2
  nlinarith [sq_nonneg (x - y)]

/-- The explicit bounds of `adam_sde_limit_classes`, every K ≥ φ². -/
theorem adam_sde_limit_classes_identity_holds : adam_sde_limit_classes_identity := by
  intro Ω _ _ ξ b1 b2 s e φ bmin hind hlaw he hφ hm0 hb S K₁ K₂ K₃ L B Λ
  have hbb : ∀ K, 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1 := fun K =>
    ⟨(hb K).1, (hb K).2.1, (hb K).2.2.1, (hb K).2.2.2.1⟩
  have hb2 : ∀ K, bmin ≤ b2 K ∧ b2 K < 1 := fun K => ⟨(hb K).2.2.1, (hb K).2.2.2.1⟩
  have hK₁ : 0 ≤ K₁ := by positivity
  have hK₃ : 0 ≤ K₃ := by positivity
  have hΛ : 0 ≤ Λ := by positivity
  have hL : 0 ≤ L := by positivity
  have h3e : 0 < Real.sqrt 3 + e := by positivity
  have h3e1 : 1 ≤ Real.sqrt 3 + e := by
    have : (1 : ℝ) ≤ Real.sqrt 3 := by rw [Real.le_sqrt (by norm_num) (by norm_num)]; norm_num
    linarith
  have hS : ∀ K, S K = fun ω =>
      incr (emaRow (b1 K)) (emaRow (b2 K)) e (φ / Real.sqrt K) (fun k : Fin K => ξ ((k : ℕ) + 1) ω) :=
    fun K => funext fun ω => executed_eq_incr (hb K).1 (hb K).2.1 (hm0.le.trans (hb K).2.2.1) (hb K).2.2.2.1
      (hb K).2.2.2.2 K (fun j => ξ j ω)
  have hvar : ∀ (K : ℕ) (r : ℝ), variance (fun ω => incr (emaRow (b1 K)) (emaRow (b2 K)) e r
      (fun k : Fin K => ξ ((k : ℕ) + 1) ω)) volume = Var[incr (emaRow (b1 K)) (emaRow (b2 K)) e r; γ K] :=
    fun K r => variance_vec (iid_window hind hlaw K).1 (iid_window hind hlaw K).2 (measurable_incr _ _ e r)
  have hneg1 : ∀ K (t : Fin K), 2 ≤ (t : ℕ) → NegMomentLine (emaRow (b2 K) t) 1 K₁ := fun K t ht s hs => by
    have h := ema_negMomentLine hind hlaw hm0 hb2 le_rfl t (by omega) s hs
    exact ⟨h.1, h.2.trans_eq (by show _ = 3 * Real.exp (1 / bmin) / bmin ^ 2; norm_num)⟩
  have hneg3 : ∀ K (t : Fin K), 6 ≤ (t : ℕ) → NegMomentLine (emaRow (b2 K) t) 3 K₃ := fun K t ht s hs => by
    have h := ema_negMomentLine hind hlaw hm0 hb2 (p := 3) (by norm_num) t (by omega) s hs
    exact ⟨h.1, h.2.trans_eq (by
      show _ = (7 * Real.exp (1 / bmin) / bmin ^ 6) ^ 3 / 15
      simp only [Finset.prod_range_succ, Finset.prod_range_zero]
      norm_num)⟩
  have hefree := adam_sde_ema_linear_response_efree_identity_holds ξ b1 b2 bmin e hind hlaw he hm0 hbb
  -- r = φ/√K ∈ [0, 1] once K ≥ φ²
  have hr : ∀ K : ℕ, φ ^ 2 ≤ K → 0 ≤ φ / Real.sqrt K ∧ |φ / Real.sqrt K| ≤ 1 := fun K hK => by
    have h0 : 0 ≤ φ / Real.sqrt K := div_nonneg hφ (Real.sqrt_nonneg _)
    refine ⟨h0, ?_⟩
    rw [abs_of_nonneg h0]
    have hφK : φ ≤ Real.sqrt K := Real.le_sqrt_of_sq_le hK
    rcases (Real.sqrt_nonneg (K : ℝ)).eq_or_lt with h | h
    · rw [← h, div_zero]
      norm_num
    · exact (div_le_one h).2 hφK
  refine ⟨fun K hK => ?_, fun K hK => ?_, fun hφ0 K => ?_⟩
  · -- drift
    obtain ⟨hr0, hr1⟩ := hr K hK
    obtain ⟨hb10, hb11, hmb, hb21, -⟩ := hb K
    have hm := ema_mean_bounds hind hlaw hb10 hb11 hm0 hmb hb21 he (K := K) hr0 (Real.sqrt_nonneg (3 * K₁)) hL
      (fun t ht => hefree.1 K t (by omega)) (fun t ht => hefree.2 K t ht _ hr1)
    rw [← hS K, show Real.sqrt (6 / bmin ^ 5) = Real.sqrt Λ from rfl] at hm
    set r := φ / Real.sqrt K
    have hKr := nat_mul_div_sqrt K φ
    have hLK : (K : ℝ) * (L * r ^ 2) ≤ L * φ ^ 2 := by
      rw [show (K : ℝ) * (L * r ^ 2) = L * (K * r ^ 2) by ring]
      exact mul_le_mul_of_nonneg_left (nat_mul_div_sqrt_sq K φ) hL
    have hrle : r / (Real.sqrt 3 + e) ≤ 1 := (div_le_one h3e).2 ((abs_le.1 hr1).2.trans h3e1)
    constructor
    · have e1 : (K : ℝ) * (r / (Real.sqrt 3 + e) - L * r ^ 2) =
          φ * Real.sqrt K / (Real.sqrt 3 + e) - K * (L * r ^ 2) := by
        rw [mul_sub, ← hKr]
        ring
      linarith [hm.1]
    · have e1 : (K : ℝ) * (Real.sqrt (3 * K₁) * r + L * r ^ 2) =
          Real.sqrt (3 * K₁) * φ * Real.sqrt K + K * (L * r ^ 2) := by
        rw [mul_add, show (K : ℝ) * (Real.sqrt (3 * K₁) * r) = Real.sqrt (3 * K₁) * (K * r) by ring, hKr]
        ring
      linarith [hm.2]
  · -- diffusion
    obtain ⟨hr0, hr1⟩ := hr K hK
    obtain ⟨hb10, hb11, hmb, hb21, -⟩ := hb K
    have hb20 : 0 < b2 K := hm0.trans_le hmb
    set r := φ / Real.sqrt K
    rw [hS K, hvar]
    have ha0 := fun t => emaRow_nonneg hb10 hb11 (K := K) t
    have hc0 := fun t => emaRow_nonneg hb20.le hb21 (K := K) t
    have hac : ∀ t k : Fin K, emaRow (b2 K) t k = 0 → emaRow (b1 K) t k = 0 := fun t k h =>
      emaRow_eq_zero hb20 hb21 t k h
    have hearly : ∀ t : Fin K, (t : ℕ) < 6 → ∑ k, emaRow (b1 K) t k ^ 2 / emaRow (b2 K) t k ≤ Λ := fun t ht =>
      lambda_sq_early_le hb10 hb11 hm0 hmb hb21 t ht
    obtain ⟨hW1, hW6⟩ := colW_sq_bounds hb10 hb11 K
    obtain ⟨-, hWc6⟩ := colW_sq_bounds hb20.le hb21 K
    set SW := ∑ k : Fin K, (∑ t, emaRow (b1 K) t k) ^ 2
    set SWc := ∑ k : Fin K, (∑ t, emaRow (b1 K) t k) * ∑ t, emaRow (b2 K) t k
    have hSW0 : 0 ≤ SW := Finset.sum_nonneg fun k _ => sq_nonneg _
    have hSWc : SWc ≤ Real.sqrt SW * Real.sqrt (6 * K) :=
      (Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans
        (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hWc6) (Real.sqrt_nonneg _))
    constructor
    · -- lower: Var S ≥ Cov(S, M)²/Var M
      set y := Real.sqrt K / (Real.sqrt 3 + e) - Real.sqrt 6 * B * φ - 12 * Real.sqrt Λ
      rcases le_or_gt y 0 with hy | hy
      · exact hy.trans (Real.sqrt_nonneg _)
      have hsK : 0 < Real.sqrt K := by
        have : 0 ≤ Real.sqrt 6 * B * φ + 12 * Real.sqrt Λ := by positivity
        have : 0 < Real.sqrt K / (Real.sqrt 3 + e) := by linarith
        exact (div_pos_iff_of_pos_right h3e).1 this
      have hKr : Real.sqrt K * r = φ := by
        simp only [r]
        field_simp
      have hqSW : Real.sqrt K ≤ Real.sqrt SW := Real.sqrt_le_sqrt hW1
      have hSWq : Real.sqrt SW * Real.sqrt SW = SW := Real.mul_self_sqrt hSW0
      have hSW6 : SW ≤ Real.sqrt SW * Real.sqrt (6 * K) :=
        hSWq.symm.le.trans (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hW6) (Real.sqrt_nonneg _))
      have h6K : Real.sqrt (6 * K) = Real.sqrt 6 * Real.sqrt K := Real.sqrt_mul (by norm_num) _
      set B' := 320 + 9 / 8 * K₃
      have hB' : 0 ≤ B' := by positivity
      have hBB : B = K₁ + B' := by simp only [B, B']; ring
      -- the penalty r (K₁ SW + B' SWc) ≤ √6 B φ √SW
      have hpen : r * (K₁ * SW + B' * SWc) ≤ Real.sqrt 6 * B * φ * Real.sqrt SW := by
        have h1 : K₁ * SW + B' * SWc ≤ (K₁ + B') * (Real.sqrt SW * Real.sqrt (6 * K)) := by
          nlinarith [mul_le_mul_of_nonneg_left hSW6 hK₁, mul_le_mul_of_nonneg_left hSWc hB']
        calc r * (K₁ * SW + B' * SWc) ≤ r * ((K₁ + B') * (Real.sqrt SW * Real.sqrt (6 * K))) :=
              mul_le_mul_of_nonneg_left h1 hr0
          _ = Real.sqrt 6 * B * (Real.sqrt K * r) * Real.sqrt SW := by rw [h6K, hBB]; ring
          _ = Real.sqrt 6 * B * φ * Real.sqrt SW := by rw [hKr]
      have hC : y * Real.sqrt SW ≤ SW / (Real.sqrt 3 + e) - |r| * (K₁ * SW + B' * SWc) -
          2 * ((6 : ℕ) : ℝ) * Real.sqrt Λ * Real.sqrt SW := by
        rw [abs_of_nonneg hr0]
        have h1 : Real.sqrt K / (Real.sqrt 3 + e) * Real.sqrt SW ≤ SW / (Real.sqrt 3 + e) := by
          rw [div_mul_eq_mul_div]
          exact div_le_div_of_nonneg_right ((mul_le_mul_of_nonneg_right hqSW (Real.sqrt_nonneg _)).trans
            hSWq.le) h3e.le
        have : y * Real.sqrt SW = Real.sqrt K / (Real.sqrt 3 + e) * Real.sqrt SW -
            Real.sqrt 6 * B * φ * Real.sqrt SW - 12 * Real.sqrt Λ * Real.sqrt SW := by simp only [y]; ring
        push_cast
        linarith
      have hC0 : 0 ≤ y * Real.sqrt SW := mul_nonneg hy.le (Real.sqrt_nonneg _)
      have hvl := var_lower (K := K) (a := emaRow (b1 K)) (c := emaRow (b2 K)) (r := r) ha0
        (fun t => sum_emaRow hb10 hb11 t) hc0 (fun t => sum_emaRow hb20.le hb21 t) hac he (t0 := 6) hK₁ hK₃
        (fun t ht => ⟨fun k => emaRow_spread hb20 hb21 (by omega) k, hneg1 K t (by omega), hneg3 K t ht⟩)
        hearly hr1 (hC0.trans hC)
      have hsq := (pow_le_pow_left₀ hC0 hC 2).trans hvl
      have hSWpos : 0 < SW := lt_of_lt_of_le (Real.sqrt_pos.1 hsK) hW1
      rw [mul_pow, Real.sq_sqrt hSW0] at hsq
      exact Real.le_sqrt_of_sq_le (le_of_mul_le_mul_right hsq hSWpos)
    · -- upper: Var S(r) ≤ 2 Var S(0) + 2 E(S(r) − S(0))², Var S(0) from the e-free integrated covariance
      have hvu := var_upper (K := K) (a := emaRow (b1 K)) (c := emaRow (b2 K)) (r := r) ha0
        (fun t => sum_emaRow hb10 hb11 t) hc0 (fun t => sum_emaRow hb20.le hb21 t) hac he (t0 := 6) hΛ hK₁ hK₃
        (fun t ht => ⟨hneg1 K t (by omega), hneg3 K t ht⟩) hearly hr1
      have hcov := (adam_sde_ema_integrated_covariance_efree_identity_holds ξ b1 b2 bmin e hind hlaw he hm0 hbb K).2
      set Bc := 8 / (bmin * Real.sqrt bmin)
      have hBc : Bc ^ 2 = 64 / bmin ^ 3 := by
        simp only [Bc]
        rw [div_pow, mul_pow, Real.sq_sqrt hm0.le]
        ring
      have h0 : Var[incr (emaRow (b1 K)) (emaRow (b2 K)) e 0; γ K] ≤ 12 * Real.sqrt (3 * K₂) * K + 2 * Bc ^ 2 := by
        rw [← hvar K 0]
        have hv0 := variance_nonneg (fun ω => incr (emaRow (b1 K)) (emaRow (b2 K)) e 0
          (fun k : Fin K => ξ ((k : ℕ) + 1) ω)) volume
        have heq : (fun ω => incr (emaRow (b1 K)) (emaRow (b2 K)) e 0 (fun k : Fin K => ξ ((k : ℕ) + 1) ω)) =
            fun ω => ∑ t : Fin K, (∑ k, emaRow (b1 K) t k * ξ ((k : ℕ) + 1) ω) /
              (Real.sqrt (∑ k, emaRow (b2 K) t k * ξ ((k : ℕ) + 1) ω ^ 2) + e) := funext fun ω => by
          simp [incr, stepAt]
        rw [heq] at hv0 ⊢
        have hc : Real.sqrt (variance (fun ω => ∑ t : Fin K,
            (∑ k, emaRow (b1 K) t k * ξ ((k : ℕ) + 1) ω) /
              (Real.sqrt (∑ k, emaRow (b2 K) t k * ξ ((k : ℕ) + 1) ω ^ 2) + e)) volume) ≤
            Real.sqrt (Real.sqrt (3 * K₂)) * Real.sqrt (6 * K) + Bc := hcov
        refine (le_two_sq_add_of_sqrt_le hv0 hc).trans_eq ?_
        rw [mul_pow, Real.sq_sqrt (Real.sqrt_nonneg _), Real.sq_sqrt (by positivity)]
        ring
      have hK2r : (K : ℝ) ^ 2 * r ^ 2 ≤ K * φ ^ 2 := by
        rw [show (K : ℝ) ^ 2 * r ^ 2 = K * (K * r ^ 2) by ring]
        exact mul_le_mul_of_nonneg_left (nat_mul_div_sqrt_sq K φ) (Nat.cast_nonneg K)
      set B2 := 2 * K₁ + 10 + 4 / 3 * K₃
      have hB2 : 0 ≤ B2 := by positivity
      have h36 : ((6 : ℕ) : ℝ) ^ 2 = 36 := by norm_num
      rw [h36] at hvu
      have hm := mul_le_mul_of_nonneg_right hK2r hB2
      have hΛe : Λ = 6 / bmin ^ 5 := rfl
      have hΛ5 : 576 * Λ = 3456 / bmin ^ 5 := by rw [hΛe]; ring
      have hBc3 : 4 * Bc ^ 2 = 256 / bmin ^ 3 := by rw [hBc]; ring
      nlinarith
  · -- φ = 0: Var S(0) ≥ Σ W²/(√3 + e)² ≥ K/(√3 + e)²
    obtain ⟨hb10, hb11, hmb, hb21, -⟩ := hb K
    have hb20 : 0 < b2 K := hm0.trans_le hmb
    rw [hS K, hφ0, zero_div, hvar]
    exact (div_le_div_of_nonneg_right (colW_sq_bounds hb10 hb11 K).1 (by positivity)).trans
      (var_zero_lower (fun t => emaRow_nonneg hb10 hb11 t) (fun t => emaRow_nonneg hb20.le hb21 t)
        (fun t => sum_emaRow hb20.le hb21 t) (fun t k h => emaRow_eq_zero hb20 hb21 t k h) he)

/-- √K ≥ X eventually. -/
lemma eventually_sqrt_ge (X : ℝ) : ∀ᶠ K : ℕ in atTop, X ≤ Real.sqrt K :=
  (eventually_ge_atTop ⌈X ^ 2⌉₊).mono fun K hK =>
    Real.le_sqrt_of_sq_le (le_trans (Nat.le_ceil _) (by exact_mod_cast hK))

/-- The exponent reading of `adam_sde_limit_classes`: drift (φ > 0) and diffusion (every φ ≥ 0) are Θ(1) iff
    γ = 1/2, from the explicit bounds once √K exceeds their thresholds. -/
theorem adam_sde_limit_classes_scaling_holds : adam_sde_limit_classes_scaling := by
  intro Ω _ _ ξ b1 b2 s e φ bmin hind hlaw he hφ hm0 hb S η0 γ hη0 η
  have hB := adam_sde_limit_classes_identity_holds ξ b1 b2 s e φ bmin hind hlaw he hφ hm0 hb
  dsimp only at hB
  set K₁ := 3 * Real.exp (1 / bmin) / bmin ^ 2
  set K₂ := (5 * Real.exp (1 / bmin) / bmin ^ 4) ^ 2 / 3
  set K₃ := (7 * Real.exp (1 / bmin) / bmin ^ 6) ^ 3 / 15
  set L := K₁ + 2 * Real.sqrt (2 * K₃)
  set B := K₁ + 320 + 9 / 8 * K₃
  set Λ := 6 / bmin ^ 5
  have hL : 0 ≤ L := by positivity
  have hΛ : 0 ≤ Real.sqrt Λ := Real.sqrt_nonneg _
  have h3e : 0 < Real.sqrt 3 + e := by positivity
  have hsqrt : ∀ K : ℕ, Real.sqrt K = (K : ℝ) ^ ((1 : ℝ) / 2) := fun K => Real.sqrt_eq_rpow _
  have hφK : ∀ᶠ K : ℕ in atTop, φ ^ 2 ≤ K :=
    (eventually_ge_atTop ⌈φ ^ 2⌉₊).mono fun K hK => le_trans (Nat.le_ceil _) (by exact_mod_cast hK)
  constructor
  · intro hφ0
    set C0 := L * φ ^ 2 + 6 * (1 + Real.sqrt Λ)
    set C1 := L * φ ^ 2 + 6 * Real.sqrt Λ
    have hx : ∀ᶠ K : ℕ in atTop, η0 * (φ / (2 * (Real.sqrt 3 + e))) * (K : ℝ) ^ ((1 : ℝ) / 2) ≤
        η0 * ∫ ω, S K ω ∧ η0 * ∫ ω, S K ω ≤ η0 * (Real.sqrt (3 * K₁) * φ + C1) * (K : ℝ) ^ ((1 : ℝ) / 2) := by
      filter_upwards [hφK, eventually_sqrt_ge (2 * (Real.sqrt 3 + e) * C0 / φ), eventually_sqrt_ge 1]
        with K hK hK0 hK1
      obtain ⟨hlo, hhi⟩ := hB.1 K hK
      rw [← hsqrt, mul_assoc, mul_assoc]
      refine ⟨mul_le_mul_of_nonneg_left ?_ hη0.le, mul_le_mul_of_nonneg_left ?_ hη0.le⟩
      · have : 2 * (Real.sqrt 3 + e) * C0 ≤ φ * Real.sqrt K := by
          rwa [div_le_iff₀ hφ0, mul_comm (Real.sqrt K)] at hK0
        have h2 : C0 ≤ φ * Real.sqrt K / (2 * (Real.sqrt 3 + e)) := by
          rw [le_div_iff₀ (by positivity)]
          linarith
        have h3 : φ / (2 * (Real.sqrt 3 + e)) * Real.sqrt K =
            φ * Real.sqrt K / (Real.sqrt 3 + e) - φ * Real.sqrt K / (2 * (Real.sqrt 3 + e)) := by
          field_simp
          ring
        simp only [C0] at h2
        linarith
      · have : C1 ≤ C1 * Real.sqrt K := le_mul_of_one_le_right (by positivity) hK1
        nlinarith
    have heq : ∀ K : ℕ, η K * ∫ ω, S K ω = (K : ℝ) ^ (-γ) * (η0 * ∫ ω, S K ω) := fun K => by
      simp only [η]
      ring
    simp only [heq]
    exact theta_iff (by positivity) hx γ
  · set C := 24 * Real.sqrt (3 * K₂) + 4 * φ ^ 2 * (2 * K₁ + 10 + 4 / 3 * K₃) + 256 / bmin ^ 3 + 3456 / bmin ^ 5
    set D := Real.sqrt 6 * B * φ + 12 * Real.sqrt Λ
    have hD : 0 ≤ D := by positivity
    have hx : ∀ᶠ K : ℕ in atTop, η0 ^ 2 * (1 / (4 * (Real.sqrt 3 + e) ^ 2)) * (K : ℝ) ^ (1 : ℝ) ≤
        η0 ^ 2 * variance (S K) volume ∧ η0 ^ 2 * variance (S K) volume ≤ η0 ^ 2 * C * (K : ℝ) ^ (1 : ℝ) := by
      filter_upwards [hφK, eventually_sqrt_ge (2 * (Real.sqrt 3 + e) * D), eventually_ge_atTop 1]
        with K hK hK0 hK1
      obtain ⟨hlo, hhi⟩ := hB.2.1 K hK
      rw [Real.rpow_one, mul_assoc, mul_assoc]
      have hK1' : (1 : ℝ) ≤ K := by exact_mod_cast hK1
      refine ⟨mul_le_mul_of_nonneg_left ?_ (sq_nonneg η0), mul_le_mul_of_nonneg_left ?_ (sq_nonneg η0)⟩
      · -- √Var ≥ √K/(√3 + e) − D ≥ √K/(2(√3 + e))
        have h1 : D ≤ Real.sqrt K / (2 * (Real.sqrt 3 + e)) := by
          rw [le_div_iff₀ (by positivity)]
          linarith
        have h2 : Real.sqrt K / (2 * (Real.sqrt 3 + e)) ≤ Real.sqrt (variance (S K) volume) := by
          have : Real.sqrt K / (Real.sqrt 3 + e) = 2 * (Real.sqrt K / (2 * (Real.sqrt 3 + e))) := by field_simp
          simp only [D] at h1
          linarith
        have h3 := pow_le_pow_left₀ (by positivity) h2 2
        rw [Real.sq_sqrt (variance_nonneg _ _), div_pow, Real.sq_sqrt (Nat.cast_nonneg K)] at h3
        calc 1 / (4 * (Real.sqrt 3 + e) ^ 2) * (K : ℝ) = K / (2 * (Real.sqrt 3 + e)) ^ 2 := by ring
          _ ≤ _ := h3
      · have h0 : 0 ≤ 256 / bmin ^ 3 + 3456 / bmin ^ 5 := by positivity
        have : 256 / bmin ^ 3 + 3456 / bmin ^ 5 ≤ (256 / bmin ^ 3 + 3456 / bmin ^ 5) * K :=
          le_mul_of_one_le_right h0 hK1'
        simp only [C]
        nlinarith
    have heq : ∀ K : ℕ, η K ^ 2 * variance (S K) volume =
        (K : ℝ) ^ (-(2 * γ)) * (η0 ^ 2 * variance (S K) volume) := fun K => by
      have : ((K : ℝ) ^ (-γ)) ^ 2 = (K : ℝ) ^ (-(2 * γ)) := by
        rw [← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg K)]
        ring_nf
      simp only [η, mul_pow, this]
      ring
    simp only [heq]
    rw [theta_iff (by positivity) hx (2 * γ)]
    constructor <;> intro h <;> linarith

theorem adam_sde_limit_decay_identity_holds : adam_sde_limit_decay_identity := fun _ _ hl hK =>
  retention_bounds hl hK

theorem adam_sde_limit_decay_scaling_holds : adam_sde_limit_decay_scaling := fun _ γ hc =>
  retention_iff hc γ

end TensorEngine
