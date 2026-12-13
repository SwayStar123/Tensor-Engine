/- The executed Shampoo step at total exponent e on gradients diagonal in a common basis is, per entry,
   m̂ / (v̂ + ε)^e (claim `power_direction_bound`). Against the history's largest gradient M it is at most
   `powerBound` · M^(1 - 2e) at every step count when e ≤ 1/2 and β₁ < β₂^e; against its smallest μ, Adam's constant
   times μ^(1 - 2e) when e ≥ 1/2 and β₁² < β₂; one gradient followed by zeros grows it like (β₁/β₂^e)^t. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecificLimits.Basic
import TensorEngine.Proofs.UpdateActions.AdamSharp

namespace TensorEngine.Rules.Actions

/-- The executed Shampoo step's entry at total exponent e with fresh roots on gradients diagonal in a common basis
    (`calculus.Kronecker.execute`: ε added to the bias-corrected statistics before the inverse roots). -/
noncomputable def powerDir (b1 b2 ε e : ℝ) (g : ℕ → ℝ) (t : ℕ) : ℝ :=
  mom1 b1 g t / (1 - b1 ^ t) / (mom2 b2 g t / (1 - b2 ^ t) + ε) ^ e

/-- Its constant against the largest gradient (β₁ < β₂^e): (1 - β₁) / ((1 - β₁/β₂^e)(1 - β₂)^e); `adamBound` at e = 1/2. -/
noncomputable def powerBound (b1 b2 e : ℝ) : ℝ := (1 - b1) / ((1 - b1 / b2 ^ e) * (1 - b2) ^ e)

/-- At β₁ = β₂ = 0 Adam's step is g / (|g| + ε) of the latest gradient. -/
theorem adamDir_zero_zero (ε : ℝ) (g : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) :
    adamDir 0 0 ε g t = g (t - 1) / (|g (t - 1)| + ε) := by
  obtain ⟨s, rfl⟩ : ∃ s, t = s + 1 := ⟨t - 1, by omega⟩
  simp [adamDir, mom1, mom2, Real.sqrt_sq_eq_abs]

/-- … so it is at most 1 (also at t = 0, where Lean reads 0 / 0 as 0): `adamBound 0 0`, for (b)'s β₂ = 0. -/
theorem abs_adamDir_zero_le_one {ε : ℝ} (hε : 0 ≤ ε) (g : ℕ → ℝ) (t : ℕ) : |adamDir 0 0 ε g t| ≤ 1 := by
  rcases Nat.eq_zero_or_pos t with rfl | ht
  · simp [adamDir, mom1]
  · rw [adamDir_zero_zero ε g ht, abs_div, abs_of_nonneg (add_nonneg (abs_nonneg _) hε)]
    exact div_le_one_of_le₀ (le_add_of_nonneg_right hε) (add_nonneg (abs_nonneg _) hε)

private theorem rpow_pow_swap {x : ℝ} (hx : 0 ≤ x) (e : ℝ) (n : ℕ) : (x ^ n) ^ e = (x ^ e) ^ n := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hx, mul_comm, Real.rpow_mul hx, Real.rpow_natCast]

/-- |g| ≤ M^(1 - 2e) (g²)^e for |g| ≤ M and e ≤ 1/2. -/
private theorem abs_le_peak {g M e : ℝ} (hg : |g| ≤ M) (he : e ≤ 1 / 2) :
    |g| ≤ M ^ (1 - 2 * e) * (g ^ 2) ^ e := by
  have ha := abs_nonneg g
  have hsplit : |g| = |g| ^ (1 - 2 * e) * |g| ^ (2 * e) := by
    rw [← Real.rpow_add' ha (by norm_num), show 1 - 2 * e + 2 * e = (1 : ℝ) by ring, Real.rpow_one]
  have hsq : |g| ^ (2 * e) = (g ^ 2) ^ e := by
    rw [Real.rpow_mul ha, show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast, sq_abs]
  rw [hsplit, hsq]
  exact mul_le_mul_of_nonneg_right (Real.rpow_le_rpow ha hg (by linarith)) (Real.rpow_nonneg (sq_nonneg g) e)

private theorem powerBound_nonneg {b1 b2 e : ℝ} (hb1 : b1 < 1) (hb2 : b2 < 1) (hr : b1 / b2 ^ e < 1) :
    0 ≤ powerBound b1 b2 e :=
  div_nonneg (by linarith) (mul_nonneg (by linarith) (Real.rpow_nonneg (by linarith) e))

theorem powerDir_zero (b1 b2 ε e : ℝ) (g : ℕ → ℝ) : powerDir b1 b2 ε e g 0 = 0 := by
  simp [powerDir, mom1]

/-- **Against the largest gradient (e ≤ 1/2, β₁ < β₂^e): the step is at most `powerBound` · M^(1 - 2e) at every count.** -/
theorem abs_powerDir_le_peak {b1 b2 ε e M : ℝ} (he0 : 0 < e) (he : e ≤ 1 / 2) (hb1 : 0 ≤ b1) (hb20 : 0 < b2)
    (hb2 : b2 < 1) (hr : b1 < b2 ^ e) (hε : 0 ≤ ε) {g : ℕ → ℝ} (hg : ∀ k, |g k| ≤ M) (t : ℕ) :
    |powerDir b1 b2 ε e g t| ≤ powerBound b1 b2 e * M ^ (1 - 2 * e) := by
  have hM : 0 ≤ M := (abs_nonneg _).trans (hg 0)
  have hq0 : 0 < b2 ^ e := Real.rpow_pos_of_pos hb20 e
  have hq1 : b2 ^ e < 1 := Real.rpow_lt_one hb20.le hb2 he0
  set r := b1 / b2 ^ e with hrdef
  have hr0 : 0 ≤ r := div_nonneg hb1 hq0.le
  have hr1 : r < 1 := (div_lt_one hq0).2 hr
  have hb1r : b1 ≤ r := le_div_self hb1 hq0 hq1.le
  have hb11 : b1 < 1 := lt_of_lt_of_le hr hq1.le
  have hB0 := powerBound_nonneg hb11 hb2 hr1
  have hRHS : 0 ≤ powerBound b1 b2 e * M ^ (1 - 2 * e) := mul_nonneg hB0 (Real.rpow_nonneg hM _)
  rcases t with _ | n
  · rw [powerDir_zero, abs_zero]
    exact hRHS
  have hD : 0 < 1 - b2 ^ (n + 1) := sub_pos.2 (pow_lt_one₀ hb20.le hb2 (by omega))
  have hD1 : 1 - b2 ^ (n + 1) ≤ 1 := by linarith [pow_nonneg hb20.le (n + 1)]
  have hDb : 0 < 1 - b1 ^ (n + 1) := sub_pos.2 (pow_lt_one₀ hb1 hb11 (by omega))
  set V := mom2 b2 g (n + 1) / (1 - b2 ^ (n + 1)) + ε with hVdef
  have hv0 : 0 ≤ mom2 b2 g (n + 1) := by
    rw [mom2_eq]
    exact Finset.sum_nonneg fun k _ => mul_nonneg (mul_nonneg (by linarith) (pow_nonneg hb20.le _)) (sq_nonneg _)
  have hvV : mom2 b2 g (n + 1) ≤ V := by
    have : mom2 b2 g (n + 1) ≤ mom2 b2 g (n + 1) / (1 - b2 ^ (n + 1)) := by
      rw [le_div_iff₀ hD]
      exact mul_le_of_le_one_right hv0 hD1
    linarith
  have hV0 : 0 ≤ V := hv0.trans hvV
  have hc : 0 < 1 - b2 := by linarith
  -- each term: b1^j |g_k| ≤ M^(1-2e) (V/(1-b2))^e r^j, j = n - k
  have hterm : ∀ k ∈ Finset.range (n + 1),
      |(1 - b1) * b1 ^ (n + 1 - 1 - k) * g k|
        ≤ (1 - b1) * (M ^ (1 - 2 * e) * (V / (1 - b2)) ^ e) * r ^ (n - k) := by
    intro k hk
    rw [show n + 1 - 1 - k = n - k by omega, abs_mul, abs_of_nonneg (mul_nonneg (by linarith) (pow_nonneg hb1 _))]
    have hpos : 0 < b2 ^ (n - k) := pow_pos hb20 _
    have hsq : g k ^ 2 ≤ V / (1 - b2) / b2 ^ (n - k) := by
      rw [le_div_iff₀ hpos, le_div_iff₀ hc]
      refine le_trans ?_ hvV
      rw [mom2_eq]
      have := Finset.single_le_sum (f := fun k => (1 - b2) * b2 ^ (n + 1 - 1 - k) * g k ^ 2)
        (fun i _ => mul_nonneg (mul_nonneg hc.le (pow_nonneg hb20.le _)) (sq_nonneg _)) hk
      simp only [show n + 1 - 1 - k = n - k by omega] at this
      linarith
    have hge : (g k ^ 2) ^ e ≤ (V / (1 - b2)) ^ e / (b2 ^ e) ^ (n - k) := by
      rw [← rpow_pow_swap hb20.le, ← Real.div_rpow (div_nonneg hV0 hc.le) hpos.le]
      exact Real.rpow_le_rpow (sq_nonneg _) hsq he0.le
    have habs := abs_le_peak (hg k) he
    have hrj : b1 ^ (n - k) * ((V / (1 - b2)) ^ e / (b2 ^ e) ^ (n - k)) = (V / (1 - b2)) ^ e * r ^ (n - k) := by
      rw [hrdef, div_pow]
      field_simp
    calc (1 - b1) * b1 ^ (n - k) * |g k|
        ≤ (1 - b1) * b1 ^ (n - k) * (M ^ (1 - 2 * e) * ((V / (1 - b2)) ^ e / (b2 ^ e) ^ (n - k))) :=
          mul_le_mul_of_nonneg_left (habs.trans (mul_le_mul_of_nonneg_left hge (Real.rpow_nonneg hM _)))
            (mul_nonneg (by linarith) (pow_nonneg hb1 _))
      _ = (1 - b1) * (M ^ (1 - 2 * e) * (b1 ^ (n - k) * ((V / (1 - b2)) ^ e / (b2 ^ e) ^ (n - k)))) := by ring
      _ = _ := by rw [hrj]; ring
  have hgeom : (∑ k ∈ Finset.range (n + 1), r ^ (n - k)) * (1 - r) ≤ 1 - b1 ^ (n + 1) := by
    rw [show (∑ k ∈ Finset.range (n + 1), r ^ (n - k)) = ∑ k ∈ Finset.range (n + 1), r ^ k from
      Finset.sum_range_reflect (fun k => r ^ k) (n + 1), geom_sum_mul_neg]
    linarith [pow_le_pow_left₀ hb1 hb1r (n + 1)]
  have hm : |mom1 b1 g (n + 1)|
      ≤ (1 - b1) * (M ^ (1 - 2 * e) * (V / (1 - b2)) ^ e) * ((1 - b1 ^ (n + 1)) / (1 - r)) := by
    rw [mom1_eq]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum hterm).trans ?_)
    rw [← Finset.mul_sum]
    exact mul_le_mul_of_nonneg_left ((le_div_iff₀ (by linarith)).2 hgeom)
      (mul_nonneg (by linarith) (mul_nonneg (Real.rpow_nonneg hM _) (Real.rpow_nonneg (div_nonneg hV0 hc.le) _)))
  have hdir : powerDir b1 b2 ε e g (n + 1) = mom1 b1 g (n + 1) / (1 - b1 ^ (n + 1)) / V ^ e := rfl
  rw [hdir, abs_div, abs_div, abs_of_pos hDb, abs_of_nonneg (Real.rpow_nonneg hV0 e)]
  rcases hV0.eq_or_lt with hV | hV
  · rw [← hV, Real.zero_rpow he0.ne', div_zero]
    exact hRHS
  have hVe : 0 < V ^ e := Real.rpow_pos_of_pos hV e
  rw [div_div, div_le_iff₀ (mul_pos hDb hVe)]
  have hsplit : (V / (1 - b2)) ^ e = V ^ e / (1 - b2) ^ e := Real.div_rpow hV0 hc.le e
  have hce : 0 < (1 - b2) ^ e := Real.rpow_pos_of_pos hc e
  have hr1' : 1 - r ≠ 0 := (sub_pos.2 hr1).ne'
  have hpb : powerBound b1 b2 e * ((1 - r) * (1 - b2) ^ e) = 1 - b1 := by
    unfold powerBound
    rw [← hrdef]
    field_simp
  calc |mom1 b1 g (n + 1)|
      ≤ (1 - b1) * (M ^ (1 - 2 * e) * (V / (1 - b2)) ^ e) * ((1 - b1 ^ (n + 1)) / (1 - r)) := hm
    _ = powerBound b1 b2 e * M ^ (1 - 2 * e) * ((1 - b1 ^ (n + 1)) * V ^ e) := by
        rw [hsplit, ← hpb]
        field_simp

/-- At β₁ = β₂ = 0 the step is g / (g² + ε)^e, at most M^(1 - 2e) for e ≤ 1/2 (`powerBound 0 0 e` = 1). -/
theorem abs_powerDir_zero_le_peak {ε e M : ℝ} (he0 : 0 < e) (he : e ≤ 1 / 2) (hε : 0 ≤ ε) {g : ℕ → ℝ}
    (hg : ∀ k, |g k| ≤ M) (t : ℕ) : |powerDir 0 0 ε e g t| ≤ powerBound 0 0 e * M ^ (1 - 2 * e) := by
  have hM : 0 ≤ M := (abs_nonneg _).trans (hg 0)
  have h1 : powerBound 0 0 e = 1 := by simp [powerBound]
  rw [h1, one_mul]
  rcases t with _ | n
  · rw [powerDir_zero, abs_zero]
    exact Real.rpow_nonneg hM _
  have hV : 0 ≤ g n ^ 2 + ε := add_nonneg (sq_nonneg _) hε
  have hdir : powerDir 0 0 ε e g (n + 1) = g n / (g n ^ 2 + ε) ^ e := by
    simp [powerDir, mom1, mom2]
  rw [hdir, abs_div, abs_of_nonneg (Real.rpow_nonneg hV e)]
  rcases (Real.rpow_nonneg hV e).eq_or_lt with h | h
  · rw [← h, div_zero]
    exact Real.rpow_nonneg hM _
  rw [div_le_iff₀ h]
  exact (abs_le_peak (hg n) he).trans (mul_le_mul_of_nonneg_left
    (Real.rpow_le_rpow (sq_nonneg _) (le_add_of_nonneg_right hε) he0.le) (Real.rpow_nonneg hM _))

/-- The second moment is at least (1 - β₂^t) μ² when every gradient is at least μ in size. -/
private theorem floor_le_mom2 {b2 μ : ℝ} (hb20 : 0 ≤ b2) (hb2 : b2 < 1) {g : ℕ → ℝ} (hg : ∀ k, μ ≤ |g k|)
    (hμ : 0 ≤ μ) (t : ℕ) : (1 - b2 ^ t) * μ ^ 2 ≤ mom2 b2 g t := by
  induction t with
  | zero => simp [mom2]
  | succ s ih =>
    have hgs : μ ^ 2 ≤ g s ^ 2 := by
      rw [← sq_abs (g s)]
      exact pow_le_pow_left₀ hμ (hg s) 2
    rw [mom2, pow_succ]
    nlinarith [mul_le_mul_of_nonneg_left ih hb20, mul_le_mul_of_nonneg_left hgs (show 0 ≤ 1 - b2 by linarith)]

/-- **Against the smallest gradient (e ≥ 1/2): the step is at most Adam's bound B times μ^(1 - 2e).** -/
theorem abs_powerDir_le_floor {b1 b2 ε e μ B : ℝ} (he : 1 / 2 ≤ e) (hb20 : 0 ≤ b2) (hb2 : b2 < 1) (hε : 0 ≤ ε)
    (hμ : 0 < μ) {g : ℕ → ℝ} (hg : ∀ k, μ ≤ |g k|) (hB : 0 ≤ B) (t : ℕ)
    (hA : |adamDir b1 b2 0 g t| ≤ B) : |powerDir b1 b2 ε e g t| ≤ B * μ ^ (1 - 2 * e) := by
  rcases t with _ | n
  · rw [powerDir_zero, abs_zero]
    exact mul_nonneg hB (Real.rpow_nonneg hμ.le _)
  have hD : 0 < 1 - b2 ^ (n + 1) := sub_pos.2 (pow_lt_one₀ hb20 hb2 (by omega))
  set v := mom2 b2 g (n + 1) / (1 - b2 ^ (n + 1)) with hvdef
  have hvμ : μ ^ 2 ≤ v := by
    rw [hvdef, le_div_iff₀ hD, mul_comm]
    exact floor_le_mom2 hb20 hb2 hg hμ.le (n + 1)
  have hv : 0 < v := lt_of_lt_of_le (pow_pos hμ 2) hvμ
  have hV : 0 < v + ε := by linarith
  set mh := mom1 b1 g (n + 1) / (1 - b1 ^ (n + 1)) with hmh
  have hA' : |mh| / Real.sqrt v ≤ B := by
    have : adamDir b1 b2 0 g (n + 1) = mh / Real.sqrt v := by simp [adamDir, hmh, hvdef]
    rwa [this, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)] at hA
  have hsplit : (v + ε) ^ e = Real.sqrt (v + ε) * (v + ε) ^ (e - 1 / 2) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_add hV]
    ring_nf
  have hlow : μ ^ (2 * e - 1) ≤ (v + ε) ^ (e - 1 / 2) := by
    have : μ ^ (2 * e - 1) = (μ ^ 2) ^ (e - 1 / 2) := by
      rw [show (μ ^ 2) = μ ^ ((2 : ℕ) : ℝ) by rw [Real.rpow_natCast], ← Real.rpow_mul hμ.le]
      ring_nf
    rw [this]
    exact Real.rpow_le_rpow (sq_nonneg _) (by linarith) (by linarith)
  have hμe : 0 < μ ^ (2 * e - 1) := Real.rpow_pos_of_pos hμ _
  have hneg : μ ^ (1 - 2 * e) = (μ ^ (2 * e - 1))⁻¹ := by
    rw [← Real.rpow_neg hμ.le]
    ring_nf
  have hsq : Real.sqrt v ≤ Real.sqrt (v + ε) := Real.sqrt_le_sqrt (by linarith)
  have hsv : 0 < Real.sqrt v := Real.sqrt_pos.2 hv
  have hdir : powerDir b1 b2 ε e g (n + 1) = mh / (v + ε) ^ e := rfl
  rw [hdir, abs_div, abs_of_pos (Real.rpow_pos_of_pos hV e), hsplit, hneg, ← div_eq_mul_inv]
  calc |mh| / (Real.sqrt (v + ε) * (v + ε) ^ (e - 1 / 2))
      ≤ |mh| / (Real.sqrt v * μ ^ (2 * e - 1)) :=
        div_le_div_of_nonneg_left (abs_nonneg _) (mul_pos hsv hμe) (mul_le_mul hsq hlow hμe.le (Real.sqrt_nonneg _))
    _ = |mh| / Real.sqrt v / μ ^ (2 * e - 1) := by rw [div_div]
    _ ≤ B / μ ^ (2 * e - 1) := div_le_div_of_nonneg_right hA' hμe.le

/-- **β₁ > β₂^e: one gradient followed by zeros grows the step like (β₁/β₂^e)^t** (ε = 0; any e > 0). -/
theorem powerDir_unbounded {b1 b2 e : ℝ} (he0 : 0 < e) (hb20 : 0 < b2) (hb2 : b2 < 1) (hr : b2 ^ e < b1)
    (hb1 : b1 < 1) (M : ℝ) : ∃ t : ℕ, M < powerDir b1 b2 0 e (fun k => if k = 0 then 1 else 0) t := by
  set g : ℕ → ℝ := fun k => if k = 0 then 1 else 0 with hg
  have hq0 : 0 < b2 ^ e := Real.rpow_pos_of_pos hb20 e
  have hb10 : 0 < b1 := hq0.trans hr
  have hc1 : 0 < 1 - b1 := by linarith
  have hro : 1 < b1 / b2 ^ e := (one_lt_div hq0).2 hr
  obtain ⟨n, hn⟩ := pow_unbounded_of_one_lt (M / (1 - b1)) hro
  refine ⟨n + 1, ?_⟩
  have hm1 : mom1 b1 g (n + 1) = (1 - b1) * b1 ^ n := by
    rw [mom1_eq, Finset.sum_eq_single 0 (fun k _ hk => by simp [hg, hk]) (by simp)]
    simp [hg]
  have hm2 : mom2 b2 g (n + 1) = (1 - b2) * b2 ^ n := by
    rw [mom2_eq, Finset.sum_eq_single 0 (fun k _ hk => by simp [hg, hk]) (by simp)]
    simp [hg]
  have hDb : 0 < 1 - b1 ^ (n + 1) := sub_pos.2 (pow_lt_one₀ hb10.le hb1 (by omega))
  have hD : 0 < 1 - b2 ^ (n + 1) := sub_pos.2 (pow_lt_one₀ hb20.le hb2 (by omega))
  have hx0 : 0 < (1 - b2) * b2 ^ n / (1 - b2 ^ (n + 1)) := div_pos (mul_pos (by linarith) (pow_pos hb20 n)) hD
  have hx : (1 - b2) * b2 ^ n / (1 - b2 ^ (n + 1)) ≤ b2 ^ n := by
    rw [div_le_iff₀ hD, mul_comm]
    exact mul_le_mul_of_nonneg_left (by linarith [pow_le_of_le_one hb20.le hb2.le (show n + 1 ≠ 0 by omega)])
      (pow_nonneg hb20.le n)
  have hden : ((1 - b2) * b2 ^ n / (1 - b2 ^ (n + 1))) ^ e ≤ (b2 ^ e) ^ n := by
    rw [← rpow_pow_swap hb20.le]
    exact Real.rpow_le_rpow hx0.le hx he0.le
  have hdpos := Real.rpow_pos_of_pos hx0 e
  have hnum : (1 - b1) * b1 ^ n ≤ (1 - b1) * b1 ^ n / (1 - b1 ^ (n + 1)) := by
    rw [le_div_iff₀ hDb]
    exact mul_le_of_le_one_right (mul_nonneg hc1.le (pow_nonneg hb10.le n)) (by linarith [pow_nonneg hb10.le (n + 1)])
  have hlow : (1 - b1) * (b1 / b2 ^ e) ^ n ≤ powerDir b1 b2 0 e g (n + 1) := by
    have hdir : powerDir b1 b2 0 e g (n + 1)
        = (1 - b1) * b1 ^ n / (1 - b1 ^ (n + 1)) / ((1 - b2) * b2 ^ n / (1 - b2 ^ (n + 1))) ^ e := by
      simp only [powerDir, hm1, hm2, add_zero]
    rw [hdir, div_pow, ← mul_div_assoc]
    calc (1 - b1) * b1 ^ n / (b2 ^ e) ^ n
        ≤ (1 - b1) * b1 ^ n / ((1 - b2) * b2 ^ n / (1 - b2 ^ (n + 1))) ^ e :=
          div_le_div_of_nonneg_left (mul_nonneg hc1.le (pow_nonneg hb10.le n)) hdpos hden
      _ ≤ _ := div_le_div_of_nonneg_right hnum hdpos.le
  rw [div_lt_iff₀ hc1] at hn
  linarith

end TensorEngine.Rules.Actions
