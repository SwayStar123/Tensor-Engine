/- Real arithmetic of the induction step: monotone constants, ratio and scale errors, and the budget polynomial. -/
import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.Programs.Measurable.Moments

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {k : ℕ}

/-- A constant times a power of the size is monotone in the constant and the exponent. -/
lemma mono_pow {ρ b B : ℝ} {a c : ℕ} (hρ : 1 ≤ ρ) (hb : 0 ≤ b) (hB : b ≤ B) (hc : a ≤ c) :
    b * ρ ^ a ≤ B * ρ ^ c :=
  mul_le_mul hB (pow_le_pow_right₀ hρ hc) (by positivity) (hb.trans hB)

/-- The ratio of two close empirical averages, against a regression coefficient with the population identity. -/
lemma ratio_err {ER Ne N0 P De s Q m : ℝ} (hP : 0 < P) (hQ : Q ≤ P / 2) (hD : |De - P| ≤ Q)
    (hs : P * s = ER * N0) (hn : |ER * Ne - ER * N0| ≤ m) :
    |ER * Ne / De - s| ≤ 2 / P * (m + |s| * Q) := by
  have hDge : P / 2 ≤ De := by linarith [(abs_le.mp hD).1]
  have hDp : 0 < De := lt_of_lt_of_le (half_pos hP) hDge
  have hm : 0 ≤ m := (abs_nonneg _).trans hn
  have hQ0 : 0 ≤ Q := (abs_nonneg _).trans hD
  have e : ER * Ne / De - s = ((ER * Ne - ER * N0) + s * (P - De)) / De := by
    field_simp
    linear_combination -hs
  rw [e, abs_div, abs_of_pos hDp]
  have hnum : |(ER * Ne - ER * N0) + s * (P - De)| ≤ m + |s| * Q := by
    refine (abs_add_le _ _).trans (add_le_add hn ?_)
    rw [abs_mul, abs_sub_comm]
    exact mul_le_mul_of_nonneg_left hD (abs_nonneg _)
  calc _ ≤ (m + |s| * Q) / De := div_le_div_of_nonneg_right hnum hDp.le
    _ ≤ (m + |s| * Q) / (P / 2) :=
        div_le_div_of_nonneg_left (by positivity) (half_pos hP) hDge
    _ = _ := by field_simp

/-- A nonnegative test bounded by a polynomial has population bounded by the moments. -/
lemma integral_le_moment {μ : Measure (Row k)} (hμ : PolyMoments μ) {f : Row k → ℝ} {A : ℝ} {q : ℕ}
    (hf0 : ∀ u, 0 ≤ f u) (hf : ∀ u, f u ≤ A * (1 + ‖u‖) ^ q) :
    ∫ u, f u ∂μ ≤ A * ∫ u, (1 + ‖u‖) ^ q ∂μ := by
  rw [← integral_const_mul]
  exact integral_mono_of_nonneg (ae_of_all _ hf0) ((hμ q).const_mul A) (ae_of_all _ hf)

/-- A moment bound with constant `B` and exponent `c` absorbs one with `b`, `c'` and an added 1. -/
lemma moment_bound {a b B : ℝ} {c c' : ℕ} (ha : 1 ≤ a) (hb : 0 ≤ b) (hB : b + 1 ≤ B) (hc : c' ≤ c) :
    b * a ^ c' + 1 / 2 ≤ B * a ^ c := by
  have h1 : 1 ≤ a ^ c := one_le_pow₀ ha
  have h2 : b * a ^ c' ≤ b * a ^ c := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ ha hc) hb
  have h3 := mul_le_mul_of_nonneg_right hB (zero_le_one.trans h1)
  nlinarith

/-- The fitted scale, from the closeness of its square to the pivot. -/
lemma scale_fields {a Q E Pk s B Bp ε : ℝ} {c cp : ℕ} (hρ : 1 ≤ a) (hs0 : 0 ≤ s) (hsc : s ^ 2 = E)
    (hP0 : 0 ≤ Pk) (hEq : |E - Pk| ≤ Q) (hQ0 : 0 ≤ Q) (hsm : a * Q ≤ 1 / 2) (hQB : Q ≤ B * a ^ c * ε)
    (hone : 0 < Pk → 1 ≤ a * Pk) (hdead : Pk = 0 → s = 0) (hPk : Pk ≤ Bp * a ^ cp) (hBp0 : 0 ≤ Bp) (hBp : Bp + 2 ≤ B)
      (hcp : cp ≤ c)
    (hc1 : 1 ≤ c) :
    |s ^ 2 - Pk| ≤ B * a ^ c * ε ∧ (0 < s ↔ 0 < Pk) ∧ s ≤ B * a ^ c ∧ (0 < s → (B * a ^ c)⁻¹ ≤ s) := by
  have hQh : Q ≤ 1 / 2 := by nlinarith
  have hlive : 0 < Pk → 1 / 2 ≤ a * E := fun hp => by
    have := mul_le_mul_of_nonneg_left (show Pk - Q ≤ E by linarith [(abs_le.mp hEq).1]) (zero_le_one.trans hρ)
    nlinarith [hone hp]
  have hpos : 0 < s ↔ 0 < Pk := by
    refine ⟨fun hs => ?_, fun hp => ?_⟩
    · by_contra hnp
      exact hs.ne' (hdead (le_antisymm (not_lt.mp hnp) hP0))
    · have := hlive hp
      by_contra hne
      have h0 : s = 0 := le_antisymm (not_lt.mp hne) hs0
      rw [h0] at hsc
      nlinarith
  have hac : 1 ≤ a ^ c := one_le_pow₀ hρ
  have hpc : 1 ≤ a ^ cp := one_le_pow₀ hρ
  have hBc : 2 * a ≤ B * a ^ c := by
    have e : a ≤ a ^ c := by
      calc a = a ^ 1 := (pow_one a).symm
        _ ≤ a ^ c := pow_le_pow_right₀ hρ hc1
    nlinarith
  refine ⟨by rw [hsc]; exact hEq.trans hQB, hpos, ?_, fun hs => ?_⟩
  · have hE : E ≤ Bp * a ^ cp + Q := by linarith [(abs_le.mp hEq).2]
    have := moment_bound hρ (b := Bp + 1) (B := B) (by linarith) (by linarith) hcp
    nlinarith [sq_nonneg (s - 1 / 2)]
  · have hl := hlive (hpos.mp hs)
    rw [inv_eq_one_div, div_le_iff₀ (by nlinarith)]
    rcases le_or_gt 1 s with h1 | h1
    · nlinarith
    · have : s ^ 2 ≤ s := by nlinarith
      nlinarith

/-- A local-error budget `S` and a parameter distance `d ≤ ε Dd ρ^cd` bound the test error by a multiple of `ε`. -/
lemma err_le {a ε d S Be Bs Dd P : ℝ} {ce cd cs : ℕ} (ha : 1 ≤ a) (hP : 0 ≤ P) (hBe : 0 ≤ Be) (hDd : 0 ≤ Dd)
    (hε : 0 ≤ ε) (hd : d ≤ ε * (Dd * a ^ cd)) (hS : S ≤ ε) (hB : Be ≤ Bs) (hce : ce ≤ cs) :
    S + P * (Be * a ^ ce) * d ≤ ε * ((1 + P * Bs * Dd) * a ^ (cs + cd)) := by
  have h0 : 0 ≤ a := zero_le_one.trans ha
  have h1 : 1 ≤ a ^ (cs + cd) := one_le_pow₀ ha
  have e1 : a ^ ce * a ^ cd ≤ a ^ (cs + cd) := by
    rw [← pow_add]
    exact pow_le_pow_right₀ ha (by omega)
  have hBs : 0 ≤ Bs := hBe.trans hB
  calc S + P * (Be * a ^ ce) * d ≤ ε + P * (Be * a ^ ce) * (ε * (Dd * a ^ cd)) :=
        add_le_add hS (mul_le_mul_of_nonneg_left hd (by positivity))
    _ = ε + ε * (P * Be * Dd * (a ^ ce * a ^ cd)) := by ring
    _ ≤ ε + ε * (P * Bs * Dd * a ^ (cs + cd)) := by
        gcongr
    _ ≤ ε * ((1 + P * Bs * Dd) * a ^ (cs + cd)) := by nlinarith [mul_nonneg hε (sub_nonneg.mpr h1)]

lemma budget_poly {a : ℝ} (ha : 1 ≤ a) (k : ℕ) :
    (k : ℝ) * k * k * (1 + k * k * (a + 1)) ^ (2 * k) ≤ (k * k * k * (1 + 2 * k * k) ^ (2 * k)) * a ^ (2 * k) := by
  have h0 : (0 : ℝ) ≤ (k : ℝ) * k := by positivity
  have e : 1 + (k : ℝ) * k * (a + 1) ≤ (1 + 2 * k * k) * a := by nlinarith
  calc (k : ℝ) * k * k * (1 + k * k * (a + 1)) ^ (2 * k) ≤ k * k * k * ((1 + 2 * k * k) * a) ^ (2 * k) := by
        gcongr
    _ = _ := by rw [mul_pow]; ring

/-- The cross-moment version of `err_le`, with the floor term of the read-path budget. -/
lemma cross_err {a ε d Sg ER r0 f Be Bs Dd P K1 W : ℝ} {ce cd cs k2 : ℕ} (ha : 1 ≤ a) (hP : 0 ≤ P) (hBe : 0 ≤ Be)
    (hDd : 0 ≤ Dd) (hε : 0 ≤ ε) (hd : d ≤ ε * (Dd * a ^ cd)) (hr0 : 0 ≤ r0) (hf : 0 ≤ f) (hS : ER * Sg ≤ ε * f)
    (hB : Be ≤ Bs) (hce : ce ≤ cs) (hK1 : 0 ≤ K1) (hW : W ≤ K1 * a ^ k2) (hW0 : 0 ≤ W) :
    ER * Sg + P * (Be * a ^ ce) * d * (r0 + W * f) ≤
      ε * ((1 + P * Bs * Dd * (1 + K1)) * a ^ (cs + cd + k2)) * (r0 + f) := by
  have h0 : 0 ≤ a := zero_le_one.trans ha
  have h1 : 1 ≤ a ^ k2 := one_le_pow₀ ha
  have hT : 1 ≤ a ^ (cs + cd + k2) := one_le_pow₀ ha
  have hBs : 0 ≤ Bs := hBe.trans hB
  have hsum : r0 + W * f ≤ (1 + K1) * a ^ k2 * (r0 + f) := by
    have e1 : r0 ≤ a ^ k2 * r0 := le_mul_of_one_le_left hr0 h1
    have e2 : W * f ≤ K1 * a ^ k2 * f := mul_le_mul_of_nonneg_right hW hf
    nlinarith [mul_nonneg (pow_nonneg h0 k2) hf, mul_nonneg (mul_nonneg hK1 (pow_nonneg h0 k2)) hr0]
  have e3 : a ^ ce * a ^ cd * a ^ k2 ≤ a ^ (cs + cd + k2) := by
    rw [← pow_add, ← pow_add]
    exact pow_le_pow_right₀ ha (by omega)
  have p2 : P * (Be * a ^ ce) * d * (r0 + W * f) ≤
      P * (Be * a ^ ce) * (ε * (Dd * a ^ cd)) * ((1 + K1) * a ^ k2 * (r0 + f)) :=
    mul_le_mul (mul_le_mul_of_nonneg_left hd (by positivity)) hsum (by positivity) (by positivity)
  have p3 : P * (Be * a ^ ce) * (ε * (Dd * a ^ cd)) * ((1 + K1) * a ^ k2 * (r0 + f)) ≤
      ε * (P * Bs * Dd * (1 + K1)) * a ^ (cs + cd + k2) * (r0 + f) := by
    calc _ = ε * (P * Be * Dd * (1 + K1)) * (a ^ ce * a ^ cd * a ^ k2) * (r0 + f) := by ring
      _ ≤ _ := by gcongr
  have p1 : ER * Sg ≤ ε * a ^ (cs + cd + k2) * (r0 + f) :=
    hS.trans (by
      have : f ≤ a ^ (cs + cd + k2) * (r0 + f) := by nlinarith
      nlinarith [mul_le_mul_of_nonneg_left this hε])
  calc _ ≤ ε * a ^ (cs + cd + k2) * (r0 + f) + ε * (P * Bs * Dd * (1 + K1)) * a ^ (cs + cd + k2) * (r0 + f) :=
        add_le_add p1 (p2.trans p3)
    _ = _ := by ring

end TensorEngine.DyckTracking
