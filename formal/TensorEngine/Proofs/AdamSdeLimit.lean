/- Proofs for `tensor_engine/claims/adam_sde_limit.py`: the batch / duration exponents of the executed Adam step from
   the AdamSde claims (helpers in `AdamSdeLimit/`). -/
import TensorEngine.Generated.AdamSdeLimit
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

/-- The remainder of one step from `adam_sde_linear_response`, with Λ² ≤ B. -/
lemma remainder_of_lambda {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {ξ : ℕ → Ω → ℝ} (hind : iIndepFun ξ) (hlaw : ∀ j, HasLaw (ξ j) N1) {b1 b2 e B : ℝ} (hb10 : 0 ≤ b1)
    (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) (he : 0 < e) {K : ℕ} (t : Fin K)
    (hΛ : ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ B) (r : ℝ) :
    |(∫ ω, (∑ k, emaRow b1 t k * (r + ξ ((k : ℕ) + 1) ω)) /
        (Real.sqrt (∑ k, emaRow b2 t k * (r + ξ ((k : ℕ) + 1) ω) ^ 2) + e)) -
      (∑ k, emaRow b1 t k * ∫ ω, ξ ((k : ℕ) + 1) ω ^ 2 /
        (Real.sqrt (∑ l, emaRow b2 t l * ξ ((l : ℕ) + 1) ω ^ 2) + e)) * r|
      ≤ (1 + 2 * Real.sqrt B) / e ^ 2 * r ^ 2 := by
  have h := adam_sde_linear_response_identity_holds K (fun k : Fin K => ξ ((k : ℕ) + 1)) (fun k => emaRow b1 t k)
    (fun k => emaRow b2 t k) e (hind.precomp fun i j h => Fin.ext (by simpa using h)) (fun k => hlaw _) he
    (emaRow_nonneg hb20.le hb21 t) (fun k h => emaRow_eq_zero hb20 hb21 t k h) (sum_emaRow hb10 hb11 t)
    (sum_emaRow hb20.le hb21 t) r
  refine h.trans (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right ?_ (by positivity)) (sq_nonneg r))
  linarith [Real.sqrt_le_sqrt hΛ]

theorem adam_sde_limit_fixed_identity_holds : adam_sde_limit_fixed_identity := by
  intro Ω _ _ ξ s b1 b2 e φ hind hlaw he hφ hb10 hlt hb21 hs a c L S
  have hb20 : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hlt
  have hb11 : b1 < 1 := by nlinarith
  have hrem : ∀ (K : ℕ) (t : Fin K) (r : ℝ), _ := fun K t r =>
    remainder_of_lambda hind hlaw hb10 hb11 hb20 hb21 he t
      ((adam_sde_ema_lambda_identity_holds K b1 b2 t hb10 hb11 hb20 hb21).1 hlt) r
  have hL0 : 0 ≤ L := by positivity
  exact ⟨hrem, fun K => executed_bounds hind hlaw hb10 hb11 hb20 hb21 (hs K) he hφ hL0 K fun t => hrem K t _⟩

theorem adam_sde_limit_lr_identity_holds : adam_sde_limit_lr_identity := by
  intro Ω _ _ ξ b1 b2 s e φ bmin L hind hlaw he hφ hbmin hb a c hrem S L' K
  obtain ⟨hb10, hb11, hb2min, hb21, hsK⟩ := hb K
  have hb20 : 0 < b2 K := lt_of_lt_of_le hbmin hb2min
  have hearly : 0 ≤ (1 + 2 * Real.sqrt (2 / bmin)) / e ^ 2 := by positivity
  refine executed_bounds hind hlaw hb10 hb11 hb20 hb21 hsK he hφ (le_max_of_le_right hearly) K fun t => ?_
  by_cases ht : 2 ≤ (t : ℕ)
  · exact (hrem K t ht _).trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (sq_nonneg _))
  · have hΛ : ∑ k, emaRow (b1 K) t k ^ 2 / emaRow (b2 K) t k ≤ 2 / bmin :=
      (lambda_sq_early hb10 hb11 hb20 hb21 t (by omega)).trans (div_le_div_of_nonneg_left (by norm_num) hbmin hb2min)
    exact (remainder_of_lambda hind hlaw hb10 hb11 hb20 hb21 he t hΛ _).trans
      (mul_le_mul_of_nonneg_right (le_max_right _ _) (sq_nonneg _))

theorem adam_sde_limit_lr_scaling_holds : adam_sde_limit_lr_scaling := by
  intro Ω _ _ ξ b1 b2 s e φ bmin L hind hlaw he hφ hbmin hb a c hrem S η0 γ hη0 η
  have hB := adam_sde_limit_lr_identity_holds ξ b1 b2 s e φ bmin L hind hlaw he hφ hbmin hb hrem
  dsimp only at hB
  set L' := max L ((1 + 2 * Real.sqrt (2 / bmin)) / e ^ 2)
  have hL' : 0 ≤ L' := le_max_of_le_right (by positivity)
  have h3e : 0 < Real.sqrt 3 + e := by positivity
  have hsqrt : ∀ K : ℕ, Real.sqrt K = (K : ℝ) ^ ((1 : ℝ) / 2) := fun K => Real.sqrt_eq_rpow _
  constructor
  · -- drift: φ√K / (2(√3 + e)) ≤ E S_K ≤ (φ/e + L'φ²) √K eventually
    intro hφ0
    have hx : ∀ᶠ K : ℕ in atTop, η0 * (φ / (2 * (Real.sqrt 3 + e))) * (K : ℝ) ^ ((1 : ℝ) / 2) ≤ η0 * ∫ ω, S K ω ∧
        η0 * ∫ ω, S K ω ≤ η0 * (φ / e + L' * φ ^ 2) * (K : ℝ) ^ ((1 : ℝ) / 2) := by
      filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop ⌈(2 * (Real.sqrt 3 + e) * L' * φ) ^ 2⌉₊]
        with K hK1 hK2
      have hs1 : 1 ≤ Real.sqrt K := Real.one_le_sqrt.2 (by exact_mod_cast hK1)
      have hs2 : 2 * (Real.sqrt 3 + e) * L' * φ ≤ Real.sqrt K :=
        Real.le_sqrt_of_sq_le (le_trans (Nat.le_ceil _) (by exact_mod_cast hK2))
      rw [← hsqrt, mul_assoc, mul_assoc]
      obtain ⟨h1, h2, -, -⟩ := hB K
      constructor
      · refine mul_le_mul_of_nonneg_left (le_trans ?_ h1) hη0.le
        have : L' * φ ^ 2 ≤ φ * Real.sqrt K / (2 * (Real.sqrt 3 + e)) := by
          rw [le_div_iff₀ (by positivity)]
          nlinarith [mul_le_mul_of_nonneg_left hs2 hφ0.le]
        have e1 : φ / (2 * (Real.sqrt 3 + e)) * Real.sqrt K =
            φ * Real.sqrt K / (Real.sqrt 3 + e) - φ * Real.sqrt K / (2 * (Real.sqrt 3 + e)) := by
          field_simp
          ring
        linarith
      · refine mul_le_mul_of_nonneg_left (h2.trans ?_) hη0.le
        have : L' * φ ^ 2 ≤ L' * φ ^ 2 * Real.sqrt K := le_mul_of_one_le_right (by positivity) hs1
        have e1 : (φ / e + L' * φ ^ 2) * Real.sqrt K = φ * Real.sqrt K / e + L' * φ ^ 2 * Real.sqrt K := by ring
        linarith
    have heq : ∀ K : ℕ, η K * ∫ ω, S K ω = (K : ℝ) ^ (-γ) * (η0 * ∫ ω, S K ω) := fun K => by
      simp only [η]
      ring
    simp only [heq]
    exact theta_iff (by positivity) hx γ
  · -- diffusion: α² K ≤ Var S_K ≤ β² K
    intro hφ1
    set α := 1 / (Real.sqrt 3 + e) - (1 + e) / e ^ 2 * φ
    set β := Real.sqrt 6 / e + (1 + e) / e ^ 2 * φ
    have hα : 0 < α := by
      have : (1 + e) / e ^ 2 * φ < 1 / (Real.sqrt 3 + e) := by
        rw [lt_div_iff₀ h3e]
        have := (lt_div_iff₀ (by positivity)).1 hφ1
        calc (1 + e) / e ^ 2 * φ * (Real.sqrt 3 + e) = φ * ((Real.sqrt 3 + e) * (1 + e)) / e ^ 2 := by ring
          _ < 1 := by rw [div_lt_one (by positivity)]; linarith
      simp only [α]
      linarith
    have hx : ∀ᶠ K : ℕ in atTop, η0 ^ 2 * α ^ 2 * (K : ℝ) ^ (1 : ℝ) ≤ η0 ^ 2 * variance (S K) volume ∧
        η0 ^ 2 * variance (S K) volume ≤ η0 ^ 2 * β ^ 2 * (K : ℝ) ^ (1 : ℝ) := Eventually.of_forall fun K => by
      obtain ⟨-, -, h3, h4⟩ := hB K
      have hv := variance_nonneg (S K) volume
      have hK := Real.sq_sqrt (Nat.cast_nonneg K : (0 : ℝ) ≤ K)
      have l := pow_le_pow_left₀ (by positivity) h3 2
      have u := pow_le_pow_left₀ (Real.sqrt_nonneg _) h4 2
      rw [Real.sq_sqrt hv, mul_pow, hK, mul_comm] at l u
      rw [Real.rpow_one, mul_assoc, mul_assoc]
      exact ⟨mul_le_mul_of_nonneg_left l (sq_nonneg η0), mul_le_mul_of_nonneg_left u (sq_nonneg η0)⟩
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
