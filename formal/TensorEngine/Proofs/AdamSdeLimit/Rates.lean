/- The exponent identifications of `claims/adam_sde_limit.py`, as real analysis over K → ∞: a sequence that is
   Θ(K^p) times K^(−q) stays in a compact subset of (0, ∞) iff q = p; the retention (1 − λ_K)^K of a per-step decay
   λ_K = c K^(−γ) stays in a compact subset of (0, 1) iff γ = 1. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.SpecialFunctions.Exp

open Filter Topology

namespace TensorEngine.AdamSdeLimit

lemma rpow_neg_mul_rpow {K : ℝ} (hK : 0 < K) (p q : ℝ) : K ^ (-q) * K ^ p = K ^ (p - q) := by
  rw [← Real.rpow_add hK]
  ring_nf

lemma tendsto_nat_rpow_atTop {p : ℝ} (hp : 0 < p) : Tendsto (fun K : ℕ => (K : ℝ) ^ p) atTop atTop :=
  (tendsto_rpow_atTop hp).comp tendsto_natCast_atTop_atTop

lemma tendsto_nat_rpow_zero {p : ℝ} (hp : p < 0) : Tendsto (fun K : ℕ => (K : ℝ) ^ p) atTop (𝓝 0) := by
  have := (tendsto_rpow_neg_atTop (y := -p) (by linarith)).comp tendsto_natCast_atTop_atTop
  simpa [Function.comp_def] using this

/-- If A K^p ≤ x_K ≤ B K^p eventually (A > 0), then K^(−q) x_K is eventually in some [m, M] ⊂ (0, ∞) iff q = p. -/
lemma theta_iff {x : ℕ → ℝ} {A B p : ℝ} (hA : 0 < A)
    (hx : ∀ᶠ K : ℕ in atTop, A * (K : ℝ) ^ p ≤ x K ∧ x K ≤ B * (K : ℝ) ^ p) (q : ℝ) :
    (∃ m M : ℝ, 0 < m ∧ ∀ᶠ K : ℕ in atTop, m ≤ (K : ℝ) ^ (-q) * x K ∧ (K : ℝ) ^ (-q) * x K ≤ M) ↔ q = p := by
  have hpos : ∀ᶠ K : ℕ in atTop, (0 : ℝ) < K := (eventually_gt_atTop 0).mono fun K hK => by exact_mod_cast hK
  have hlow : ∀ᶠ K : ℕ in atTop, A * (K : ℝ) ^ (p - q) ≤ (K : ℝ) ^ (-q) * x K :=
    (hx.and hpos).mono fun K ⟨⟨h1, _⟩, hK⟩ => by
      rw [← rpow_neg_mul_rpow hK, mul_left_comm]
      exact mul_le_mul_of_nonneg_left h1 (Real.rpow_nonneg hK.le _)
  have hup : ∀ᶠ K : ℕ in atTop, (K : ℝ) ^ (-q) * x K ≤ B * (K : ℝ) ^ (p - q) :=
    (hx.and hpos).mono fun K ⟨⟨_, h2⟩, hK⟩ => by
      rw [← rpow_neg_mul_rpow hK, mul_left_comm]
      exact mul_le_mul_of_nonneg_left h2 (Real.rpow_nonneg hK.le _)
  constructor
  · rintro ⟨m, M, hm, hev⟩
    by_contra hqp
    rcases lt_or_gt_of_ne hqp with h | h
    · have ht := (tendsto_nat_rpow_atTop (p := p - q) (by linarith)).const_mul_atTop hA
      obtain ⟨K, hK⟩ := ((ht.eventually_gt_atTop M).and (hlow.and hev)).exists
      linarith [hK.2.1, hK.2.2.2]
    · have ht := (tendsto_nat_rpow_zero (p := p - q) (by linarith)).const_mul B
      rw [mul_zero] at ht
      obtain ⟨K, hK⟩ := ((ht.eventually (gt_mem_nhds hm)).and (hup.and hev)).exists
      linarith [hK.2.1, hK.2.2.1]
  · rintro rfl
    refine ⟨A, B, hA, (hlow.and hup).mono fun K ⟨h1, h2⟩ => ?_⟩
    simp only [sub_self, Real.rpow_zero, mul_one] at h1 h2
    exact ⟨h1, h2⟩

/-- Retention of a decay ℓ/K per step over K steps: e^(−2ℓ) ≤ (1 − ℓ/K)^K ≤ e^(−ℓ) when 2ℓ ≤ K. -/
lemma retention_bounds {l : ℝ} (hl : 0 ≤ l) {K : ℕ} (hK : 2 * l ≤ K) :
    Real.exp (-(2 * l)) ≤ (1 - l / K) ^ K ∧ (1 - l / K) ^ K ≤ Real.exp (-l) := by
  rcases Nat.eq_zero_or_pos K with rfl | hK0
  · have : l = 0 := by push_cast at hK; linarith
    simp [this]
  have hKr : (0 : ℝ) < K := by exact_mod_cast hK0
  set x := l / K
  have hx0 : 0 ≤ x := div_nonneg hl hKr.le
  have hx1 : x ≤ 1 / 2 := by rw [div_le_iff₀ hKr]; linarith
  have hxK : (K : ℝ) * x = l := by simp only [x]; field_simp
  constructor
  · have h1 : Real.exp (-(2 * x)) ≤ 1 - x := by
      have he := Real.add_one_le_exp (2 * x)
      have hpos := Real.exp_pos (-(2 * x))
      have hmul : Real.exp (-(2 * x)) * Real.exp (2 * x) = 1 := by rw [← Real.exp_add]; simp
      nlinarith
    calc Real.exp (-(2 * l)) = Real.exp (-(2 * x)) ^ K := by rw [← Real.exp_nat_mul, ← hxK]; ring_nf
      _ ≤ (1 - x) ^ K := pow_le_pow_left₀ (Real.exp_pos _).le h1 K
  · have h1 : 1 - x ≤ Real.exp (-x) := by linarith [Real.add_one_le_exp (-x)]
    calc (1 - x) ^ K ≤ Real.exp (-x) ^ K := pow_le_pow_left₀ (by linarith) h1 K
      _ = Real.exp (-l) := by rw [← Real.exp_nat_mul, ← hxK]; ring_nf

/-- For odd K, (1 − λ)^K ≤ e^(−λK) whatever the sign of 1 − λ. -/
lemma pow_le_exp_of_odd {lam : ℝ} {K : ℕ} (hK : Odd K) : (1 - lam) ^ K ≤ Real.exp (-(lam * K)) := by
  rcases le_or_gt 0 (1 - lam) with h | h
  · calc (1 - lam) ^ K ≤ Real.exp (-lam) ^ K :=
          pow_le_pow_left₀ h (by linarith [Real.add_one_le_exp (-lam)]) K
      _ = Real.exp (-(lam * K)) := by rw [← Real.exp_nat_mul]; ring_nf
  · exact (hK.pow_nonpos h.le).trans (Real.exp_pos _).le

/-- The retention (1 − λ_K)^K of λ_K = c K^(−γ) is eventually in some [m, M] ⊂ (0, 1) iff γ = 1. -/
lemma retention_iff {c : ℝ} (hc : 0 < c) (γ : ℝ) :
    (∃ m M : ℝ, 0 < m ∧ M < 1 ∧ ∀ᶠ K : ℕ in atTop,
      m ≤ (1 - c * (K : ℝ) ^ (-γ)) ^ K ∧ (1 - c * (K : ℝ) ^ (-γ)) ^ K ≤ M) ↔ γ = 1 := by
  have hpos : ∀ᶠ K : ℕ in atTop, (0 : ℝ) < K := (eventually_gt_atTop 0).mono fun K hK => by exact_mod_cast hK
  have hprod : ∀ᶠ K : ℕ in atTop, c * (K : ℝ) ^ (-γ) * K = c * (K : ℝ) ^ (1 - γ) := hpos.mono fun K hK => by
    rw [show (1 : ℝ) - γ = -γ + 1 by ring, Real.rpow_add hK, Real.rpow_one, mul_assoc]
  constructor
  · rintro ⟨m, M, hm, hM, hev⟩
    by_contra hγ
    rcases lt_or_gt_of_ne hγ with h | h
    · have ht : Tendsto (fun K : ℕ => c * (K : ℝ) ^ (1 - γ)) atTop atTop :=
        (tendsto_nat_rpow_atTop (by linarith)).const_mul_atTop hc
      have hexp : ∀ᶠ K : ℕ in atTop, Real.exp (-(c * (K : ℝ) ^ (-γ) * K)) < m :=
        ((ht.eventually_gt_atTop (-Real.log m)).and hprod).mono fun K ⟨h1, h2⟩ => by
          rw [h2]
          calc Real.exp (-(c * (K : ℝ) ^ (1 - γ))) < Real.exp (Real.log m) := Real.exp_lt_exp.2 (by linarith)
            _ = m := Real.exp_log hm
      obtain ⟨N, hN⟩ := (hexp.and hev).exists_forall_of_atTop
      have hK := hN (2 * N + 1) (by omega)
      have hodd := pow_le_exp_of_odd (lam := c * ((2 * N + 1 : ℕ) : ℝ) ^ (-γ)) (K := 2 * N + 1) ⟨N, rfl⟩
      linarith [hK.1, hK.2.1]
    · have ht : Tendsto (fun K : ℕ => c * (K : ℝ) ^ (1 - γ)) atTop (𝓝 0) := by
        simpa using (tendsto_nat_rpow_zero (p := 1 - γ) (by linarith)).const_mul c
      have hsmall : ∀ᶠ K : ℕ in atTop, c * (K : ℝ) ^ (1 - γ) < min (1 - M) 1 :=
        ht.eventually (gt_mem_nhds (lt_min (by linarith) one_pos))
      have hone : ∀ᶠ K : ℕ in atTop, (1 : ℝ) ≤ K := (eventually_ge_atTop 1).mono fun K hK => by exact_mod_cast hK
      obtain ⟨K, h1, h2, h3, ⟨-, h4⟩, h5⟩ := (hsmall.and (hprod.and (hone.and (hev.and hpos)))).exists
      set lam := c * (K : ℝ) ^ (-γ)
      have hlam0 : 0 ≤ lam := mul_nonneg hc.le (Real.rpow_nonneg h5.le _)
      have hlamK : lam * K < 1 - M := by rw [h2]; exact lt_of_lt_of_le h1 (min_le_left _ _)
      have hlam1 : lam * K < 1 := by rw [h2]; exact lt_of_lt_of_le h1 (min_le_right _ _)
      have hb := one_add_mul_le_pow (a := -lam) (by nlinarith) K
      rw [show 1 + -lam = 1 - lam by ring, show (K : ℝ) * -lam = -(lam * K) by ring] at hb
      linarith
  · rintro rfl
    refine ⟨Real.exp (-(2 * c)), Real.exp (-c), Real.exp_pos _, Real.exp_lt_one_iff.2 (by linarith), ?_⟩
    filter_upwards [eventually_ge_atTop ⌈2 * c⌉₊, hpos] with K hK hKpos
    rw [Real.rpow_neg_one, ← div_eq_mul_inv]
    exact retention_bounds hc.le (Nat.ceil_le.1 hK)

end TensorEngine.AdamSdeLimit
