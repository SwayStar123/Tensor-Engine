/- Proofs for `tensor_engine/claims/adam_sde_limit.py`: the batch / duration exponents of the executed Adam step from
   the AdamSde claims (helpers in `AdamSdeLimit/`). -/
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

/-- The two-sided bounds of `adam_sde_limit_classes`, eventually in K, for the executed increment. -/
theorem adam_sde_limit_classes_identity_holds : adam_sde_limit_classes_identity := by
  intro Ω _ _ ξ b1 b2 s e φ bmin hind hlaw he hφ hm0 hb S K₁ K₂ K₃
  have hbb : ∀ K, 0 ≤ b1 K ∧ b1 K < 1 ∧ bmin ≤ b2 K ∧ b2 K < 1 := fun K =>
    ⟨(hb K).1, (hb K).2.1, (hb K).2.2.1, (hb K).2.2.2.1⟩
  have hb2 : ∀ K, bmin ≤ b2 K ∧ b2 K < 1 := fun K => ⟨(hb K).2.2.1, (hb K).2.2.2.1⟩
  have hK₁ : 0 ≤ K₁ := by positivity
  have hK₃ : 0 ≤ K₃ := by positivity
  set Λ2 : ℝ := 6 / bmin ^ 5
  have hΛ2 : 0 ≤ Λ2 := by positivity
  set L := K₁ + 2 * Real.sqrt (2 * K₃)
  have hL : 0 ≤ L := by positivity
  set B2 := 2 * K₁ + 10 + 4 / 3 * K₃
  have hB2 : 0 ≤ B2 := by positivity
  have h3e : 0 < Real.sqrt 3 + e := by positivity
  have h3e1 : 1 ≤ Real.sqrt 3 + e := by
    have : (1 : ℝ) ≤ Real.sqrt 3 := by rw [Real.le_sqrt (by norm_num) (by norm_num)]; norm_num
    linarith
  have hS : ∀ K, S K = fun ω =>
      incr (emaRow (b1 K)) (emaRow (b2 K)) e (φ / Real.sqrt K) (fun k : Fin K => ξ ((k : ℕ) + 1) ω) :=
    fun K => funext fun ω => executed_eq_incr (hb K).1 (hb K).2.1 (hm0.le.trans (hb K).2.2.1) (hb K).2.2.2.1
      (hb K).2.2.2.2 K (fun j => ξ j ω)
  have hneg1 : ∀ K (t : Fin K), 2 ≤ (t : ℕ) → NegMomentLine (emaRow (b2 K) t) 1 K₁ := fun K t ht s hs => by
    have h := ema_negMomentLine hind hlaw hm0 hb2 le_rfl t (by omega) s hs
    exact ⟨h.1, h.2.trans_eq (by show _ = 3 * Real.exp (1 / bmin) / bmin ^ 2; norm_num)⟩
  have hneg3 : ∀ K (t : Fin K), 6 ≤ (t : ℕ) → NegMomentLine (emaRow (b2 K) t) 3 K₃ := fun K t ht s hs => by
    have h := ema_negMomentLine hind hlaw hm0 hb2 (p := 3) (by norm_num) t (by omega) s hs
    exact ⟨h.1, h.2.trans_eq (by show _ = (21 * Real.exp (1 / bmin) / bmin ^ 6) ^ 3 / 2; norm_num)⟩
  have hefree := adam_sde_ema_linear_response_efree_identity_holds ξ b1 b2 bmin e hind hlaw he hm0 hbb
  have hsqK : ∀ K : ℕ, Real.sqrt K ^ 2 = K := fun K => Real.sq_sqrt (Nat.cast_nonneg K)
  -- r = φ/√K ∈ [0, 1] once K ≥ φ²
  have hr : ∀ K : ℕ, ⌈φ ^ 2⌉₊ ≤ K → 0 ≤ φ / Real.sqrt K ∧ |φ / Real.sqrt K| ≤ 1 := fun K hK => by
    have h0 : 0 ≤ φ / Real.sqrt K := div_nonneg hφ (Real.sqrt_nonneg _)
    refine ⟨h0, ?_⟩
    rw [abs_of_nonneg h0]
    have hφK : φ ≤ Real.sqrt K := Real.le_sqrt_of_sq_le (le_trans (Nat.le_ceil _) (by exact_mod_cast hK))
    rcases (Real.sqrt_nonneg (K : ℝ)).eq_or_lt with h | h
    · rw [← h, div_zero]
      norm_num
    · exact (div_le_one h).2 hφK
  have hsqrt_ge : ∀ (X : ℝ) (K : ℕ), ⌈X ^ 2⌉₊ ≤ K → X ≤ Real.sqrt K := fun X K hK =>
    Real.le_sqrt_of_sq_le (le_trans (Nat.le_ceil _) (by exact_mod_cast hK))
  refine ⟨fun hφ0 => ?_, ?_⟩
  · -- drift
    set T := 2 * (Real.sqrt 3 + e) * (L * φ ^ 2 + 6 + 6 * Real.sqrt Λ2) / φ
    filter_upwards [eventually_ge_atTop ⌈φ ^ 2⌉₊, eventually_ge_atTop ⌈T ^ 2⌉₊] with K hK1 hK2
    obtain ⟨hr0, hr1⟩ := hr K hK1
    obtain ⟨hb10, hb11, hmb, hb21, -⟩ := hb K
    have hm := ema_mean_bounds hind hlaw hb10 hb11 hm0 hmb hb21 he (K := K) hr0 (Real.sqrt_nonneg (3 * K₁)) hL
      (fun t ht => hefree.1 K t (by omega)) (fun t ht => hefree.2 K t ht _ hr1)
    rw [← hS K, show Real.sqrt (6 / bmin ^ 5) = Real.sqrt Λ2 from rfl] at hm
    set r := φ / Real.sqrt K
    have hKr := nat_mul_div_sqrt K φ
    have hKr2 := nat_mul_div_sqrt_sq K φ
    have hT := hsqrt_ge T K hK2
    have hrle : r / (Real.sqrt 3 + e) ≤ 1 := (div_le_one h3e).2 ((abs_le.1 hr1).2.trans h3e1)
    have hφT : 2 * (Real.sqrt 3 + e) * (L * φ ^ 2 + 6 + 6 * Real.sqrt Λ2) ≤ φ * Real.sqrt K := by
      have := mul_le_mul_of_nonneg_left hT hφ0.le
      simp only [T] at this
      rwa [mul_div_cancel₀ _ hφ0.ne'] at this
    have hLK : (K : ℝ) * (L * r ^ 2) ≤ L * φ ^ 2 := by
      rw [show (K : ℝ) * (L * r ^ 2) = L * (K * r ^ 2) by ring]
      exact mul_le_mul_of_nonneg_left hKr2 hL
    have hsΛ := Real.sqrt_nonneg Λ2
    have hmid : L * φ ^ 2 + 6 + 6 * Real.sqrt Λ2 ≤ φ * Real.sqrt K / (2 * (Real.sqrt 3 + e)) := by
      rw [le_div_iff₀ (by positivity)]
      linarith
    have hmid' : L * φ ^ 2 + 6 + 6 * Real.sqrt Λ2 ≤ φ * Real.sqrt K := by
      have : L * φ ^ 2 + 6 + 6 * Real.sqrt Λ2 ≤ 2 * (Real.sqrt 3 + e) * (L * φ ^ 2 + 6 + 6 * Real.sqrt Λ2) :=
        le_mul_of_one_le_left (by positivity) (by linarith)
      linarith
    constructor
    · have e1 : (K : ℝ) * (r / (Real.sqrt 3 + e) - L * r ^ 2) =
          φ * Real.sqrt K / (Real.sqrt 3 + e) - K * (L * r ^ 2) := by
        rw [mul_sub, ← hKr]
        ring
      have e3 : φ * Real.sqrt K / (Real.sqrt 3 + e) = 2 * (φ * Real.sqrt K / (2 * (Real.sqrt 3 + e))) := by
        field_simp
      linarith [hm.1]
    · have e1 : (K : ℝ) * (Real.sqrt (3 * K₁) * r + L * r ^ 2) =
          Real.sqrt (3 * K₁) * (φ * Real.sqrt K) + K * (L * r ^ 2) := by
        rw [mul_add, ← hKr]
        ring
      have e2 : (Real.sqrt (3 * K₁) + 1) * φ * Real.sqrt K = Real.sqrt (3 * K₁) * (φ * Real.sqrt K) +
          φ * Real.sqrt K := by ring
      linarith [hm.2]
  · -- diffusion
    set B := 156 + 3 * K₃
    set X := 2 * (Real.sqrt 3 + e) * (6 * (K₁ + B) * φ + 12 * Real.sqrt Λ2 * Real.sqrt 6)
    set Bc := 8 / (bmin * Real.sqrt bmin)
    filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop ⌈φ ^ 2⌉₊, eventually_ge_atTop ⌈X ^ 2⌉₊,
      eventually_ge_atTop ⌈4 * Bc ^ 2 + 576 * Λ2⌉₊] with K hK0 hK1 hK2 hK3
    obtain ⟨hr0, hr1⟩ := hr K hK1
    obtain ⟨hb10, hb11, hmb, hb21, -⟩ := hb K
    have hb20 : 0 < b2 K := hm0.trans_le hmb
    obtain ⟨hindζ, hlawζ⟩ := iid_window hind hlaw K
    set r := φ / Real.sqrt K
    have hvar : ∀ r', variance (fun ω => incr (emaRow (b1 K)) (emaRow (b2 K)) e r' (fun k : Fin K => ξ ((k : ℕ) + 1) ω))
        volume = Var[incr (emaRow (b1 K)) (emaRow (b2 K)) e r'; γ K] := fun r' =>
      variance_vec hindζ hlawζ (measurable_incr _ _ e r')
    rw [hS K, hvar]
    have ha0 := fun t => emaRow_nonneg hb10 hb11 (K := K) t
    have hc0 := fun t => emaRow_nonneg hb20.le hb21 (K := K) t
    have hac : ∀ t k : Fin K, emaRow (b2 K) t k = 0 → emaRow (b1 K) t k = 0 := fun t k h =>
      emaRow_eq_zero hb20 hb21 t k h
    have hearly : ∀ t : Fin K, (t : ℕ) < 6 → ∑ k, emaRow (b1 K) t k ^ 2 / emaRow (b2 K) t k ≤ Λ2 := fun t ht =>
      lambda_sq_early_le hb10 hb11 hm0 hmb hb21 t ht
    have hKpos : (0 : ℝ) < K := by exact_mod_cast hK0
    obtain ⟨hW1, hW6⟩ := colW_sq_bounds hb10 hb11 K
    obtain ⟨-, hWc6⟩ := colW_sq_bounds hb20.le hb21 K
    set SW := ∑ k : Fin K, (∑ t, emaRow (b1 K) t k) ^ 2
    set SWc := ∑ k : Fin K, (∑ t, emaRow (b1 K) t k) * ∑ t, emaRow (b2 K) t k
    have hSWc : SWc ≤ 6 * K := by
      refine (Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans ?_
      calc Real.sqrt SW * Real.sqrt (∑ k : Fin K, (∑ t, emaRow (b2 K) t k) ^ 2) ≤
            Real.sqrt (6 * K) * Real.sqrt (6 * K) :=
            mul_le_mul (Real.sqrt_le_sqrt hW6) (Real.sqrt_le_sqrt hWc6) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
        _ = 6 * K := Real.mul_self_sqrt (by positivity)
    have hSWpos : 0 < SW := lt_of_lt_of_le hKpos hW1
    constructor
    · -- lower: Var S ≥ Cov(S, M)²/Var M
      have hKr := nat_mul_div_sqrt K φ
      have hq := hsqrt_ge X K hK2
      set q := Real.sqrt (K : ℝ)
      have hq2 : q ^ 2 = K := hsqK K
      have hsSW : Real.sqrt SW ≤ Real.sqrt 6 * q := by
        rw [← Real.sqrt_mul (by norm_num)]
        exact Real.sqrt_le_sqrt hW6
      have hpen : r * (K₁ * SW + B * SWc) + 2 * ((6 : ℕ) : ℝ) * Real.sqrt Λ2 * Real.sqrt SW ≤
          SW / (2 * (Real.sqrt 3 + e)) := by
        have h1 : r * (K₁ * SW + B * SWc) ≤ 6 * (K₁ + B) * φ * q := by
          have : K₁ * SW + B * SWc ≤ (K₁ + B) * (6 * K) := by
            have := add_le_add (mul_le_mul_of_nonneg_left hW6 hK₁)
              (mul_le_mul_of_nonneg_left hSWc (by positivity : (0 : ℝ) ≤ B))
            linarith
          calc r * (K₁ * SW + B * SWc) ≤ r * ((K₁ + B) * (6 * K)) := mul_le_mul_of_nonneg_left this hr0
            _ = 6 * (K₁ + B) * ((K : ℝ) * r) := by ring
            _ = 6 * (K₁ + B) * φ * q := by rw [hKr]; ring
        have h2 : 2 * ((6 : ℕ) : ℝ) * Real.sqrt Λ2 * Real.sqrt SW ≤ 12 * Real.sqrt Λ2 * Real.sqrt 6 * q := by
          push_cast
          nlinarith [mul_le_mul_of_nonneg_left hsSW (by positivity : (0 : ℝ) ≤ 12 * Real.sqrt Λ2)]
        have h3 : X * q ≤ q * q := mul_le_mul_of_nonneg_right hq (Real.sqrt_nonneg _)
        have h4 : (6 * (K₁ + B) * φ + 12 * Real.sqrt Λ2 * Real.sqrt 6) * q ≤ K / (2 * (Real.sqrt 3 + e)) := by
          rw [le_div_iff₀ (by positivity), ← hq2]
          simp only [X] at h3
          nlinarith
        have h5 : (K : ℝ) / (2 * (Real.sqrt 3 + e)) ≤ SW / (2 * (Real.sqrt 3 + e)) :=
          div_le_div_of_nonneg_right hW1 (by positivity)
        push_cast at h2 ⊢
        linarith
      have hC : SW / (2 * (Real.sqrt 3 + e)) ≤ SW / (Real.sqrt 3 + e) - |r| * (K₁ * SW + B * SWc) -
          2 * ((6 : ℕ) : ℝ) * Real.sqrt Λ2 * Real.sqrt SW := by
        rw [abs_of_nonneg hr0]
        have : SW / (Real.sqrt 3 + e) = 2 * (SW / (2 * (Real.sqrt 3 + e))) := by field_simp
        linarith
      have hC0 : 0 ≤ SW / (2 * (Real.sqrt 3 + e)) := by positivity
      have hvl := var_lower (K := K) (a := emaRow (b1 K)) (c := emaRow (b2 K)) (r := r) ha0 (fun t => sum_emaRow hb10 hb11 t) hc0 (fun t => sum_emaRow hb20.le hb21 t) hac he
        (t0 := 6) hK₁ hK₃ (fun t ht => ⟨fun k => emaRow_spread hb20 hb21 (by omega) k, hneg1 K t (by omega),
          hneg3 K t ht⟩) hearly hr1 (hC0.trans hC)
      have hsq := (pow_le_pow_left₀ hC0 hC 2).trans hvl
      have hdiv : SW / (4 * (Real.sqrt 3 + e) ^ 2) * SW ≤ Var[incr (emaRow (b1 K)) (emaRow (b2 K)) e r; γ K] * SW := by
        have : (SW / (2 * (Real.sqrt 3 + e))) ^ 2 = SW / (4 * (Real.sqrt 3 + e) ^ 2) * SW := by field_simp; ring
        rwa [← this]
      exact (div_le_div_of_nonneg_right hW1 (by positivity)).trans (le_of_mul_le_mul_right hdiv hSWpos)
    · -- upper: Var S(r) ≤ 2 Var S(0) + 2 E(S(r) − S(0))², Var S(0) from the e-free integrated covariance
      have hvu := var_upper (K := K) (a := emaRow (b1 K)) (c := emaRow (b2 K)) (r := r) ha0 (fun t => sum_emaRow hb10 hb11 t) hc0 (fun t => sum_emaRow hb20.le hb21 t) hac he
        (t0 := 6) hΛ2 hK₁ hK₃ (fun t ht => ⟨hneg1 K t (by omega), hneg3 K t ht⟩) hearly hr1
      have hcov := adam_sde_ema_integrated_covariance_efree_identity_holds ξ b1 b2 bmin e hind hlaw he hm0 hbb K
      have h0 : Var[incr (emaRow (b1 K)) (emaRow (b2 K)) e 0; γ K] ≤ 12 * Real.sqrt (3 * K₂) * K + 2 * Bc ^ 2 := by
        rw [← hvar 0]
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
      have hK3' : 4 * Bc ^ 2 + 576 * Λ2 ≤ K := (Nat.le_ceil _).trans (Nat.cast_le.2 hK3)
      have h36 : ((6 : ℕ) : ℝ) ^ 2 = 36 := by norm_num
      rw [h36] at hvu
      have hm := mul_le_mul_of_nonneg_right hK2r hB2
      have hB2e : B2 = 2 * K₁ + 10 + 4 / 3 * K₃ := rfl
      rw [← hB2e] at hvu
      linarith

/-- The exponent reading of `adam_sde_limit_classes`: drift (φ > 0) and diffusion (every φ ≥ 0) are Θ(1) iff
    γ = 1/2. -/
theorem adam_sde_limit_classes_scaling_holds : adam_sde_limit_classes_scaling := by
  intro Ω _ _ ξ b1 b2 s e φ bmin hind hlaw he hφ hm0 hb S η0 γ hη0 η
  have hB := adam_sde_limit_classes_identity_holds ξ b1 b2 s e φ bmin hind hlaw he hφ hm0 hb
  dsimp only at hB
  have hsqrt : ∀ K : ℕ, Real.sqrt K = (K : ℝ) ^ ((1 : ℝ) / 2) := fun K => Real.sqrt_eq_rpow _
  constructor
  · intro hφ0
    set b := (Real.sqrt (3 * (3 * Real.exp (1 / bmin) / bmin ^ 2)) + 1) * φ
    have hx : ∀ᶠ K : ℕ in atTop, η0 * (φ / (2 * (Real.sqrt 3 + e))) * (K : ℝ) ^ ((1 : ℝ) / 2) ≤
        η0 * ∫ ω, S K ω ∧ η0 * ∫ ω, S K ω ≤ η0 * b * (K : ℝ) ^ ((1 : ℝ) / 2) := (hB.1 hφ0).mono fun K hK => by
      rw [← hsqrt, mul_assoc, mul_assoc]
      refine ⟨mul_le_mul_of_nonneg_left (le_of_eq_of_le (by ring) hK.1) hη0.le,
        mul_le_mul_of_nonneg_left (hK.2.trans_eq (by simp only [b]; try ring)) hη0.le⟩
    have heq : ∀ K : ℕ, η K * ∫ ω, S K ω = (K : ℝ) ^ (-γ) * (η0 * ∫ ω, S K ω) := fun K => by
      simp only [η]
      ring
    simp only [heq]
    exact theta_iff (by positivity) hx γ
  · set C := 24 * Real.sqrt (3 * (10 * Real.exp (1 / bmin) / bmin ^ 4) ^ 2) +
      4 * φ ^ 2 * (2 * (3 * Real.exp (1 / bmin) / bmin ^ 2) + 10 + 4 / 3 * ((21 * Real.exp (1 / bmin) / bmin ^ 6) ^ 3 / 2))
      + 1
    have hx : ∀ᶠ K : ℕ in atTop, η0 ^ 2 * (1 / (4 * (Real.sqrt 3 + e) ^ 2)) * (K : ℝ) ^ (1 : ℝ) ≤
        η0 ^ 2 * variance (S K) volume ∧ η0 ^ 2 * variance (S K) volume ≤ η0 ^ 2 * C * (K : ℝ) ^ (1 : ℝ) :=
      hB.2.mono fun K hK => by
      rw [Real.rpow_one, mul_assoc, mul_assoc]
      exact ⟨mul_le_mul_of_nonneg_left (le_of_eq_of_le (by ring) hK.1) (sq_nonneg η0),
        mul_le_mul_of_nonneg_left hK.2 (sq_nonneg η0)⟩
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
