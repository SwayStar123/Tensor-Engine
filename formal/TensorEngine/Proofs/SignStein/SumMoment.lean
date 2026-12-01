/- Second moment of a sign update's row action y = Σ_j Z_j (Z_j = x_j sign G_j): the exact law E y² = n + n(n-1)μ²
   for independent pairs (claim `sign_response_sum`), and the bounds of claim `sign_sum_second_moment`. -/
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Moments.Variance
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.UpdatesBasic

open MeasureTheory ProbabilityTheory

namespace TensorEngine.SignStein

/-- Σ_j Σ_k [j ≠ k] c = n(n-1)c. -/
lemma offdiag_const {n : ℕ} (c : ℝ) : ∑ j : Fin n, ∑ k : Fin n, (if j = k then 0 else c) = n * (n - 1) * c := by
  have h : ∀ j k : Fin n, (if j = k then 0 else c) = c - (if j = k then c else 0) := fun j k => by
    split_ifs <;> ring
  simp_rw [h, Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, if_true, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- The square of a sum of pairwise independent L² terms: diagonal second moments plus off-diagonal mean products. -/
lemma sq_sum_expand {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    (Z : Fin n → Ω → ℝ) (hZ : ∀ j, MemLp (Z j) 2) (hind : ∀ j k, j ≠ k → IndepFun (Z j) (Z k)) :
    ∫ ω, (∑ j, Z j ω) ^ 2
      = ∑ j, (∫ ω, Z j ω ^ 2) + ∑ j, ∑ k, (if j = k then 0 else (∫ ω, Z j ω) * ∫ ω, Z k ω) := by
  have hint : ∀ j k, Integrable (fun ω => Z j ω * Z k ω) := fun j k => (hZ j).integrable_mul (hZ k)
  have e1 : ∫ ω, (∑ j, Z j ω) ^ 2 = ∑ j, ∑ k, ∫ ω, Z j ω * Z k ω := by
    simp_rw [sq, Finset.sum_mul_sum]
    rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun k _ => hint j k]
    exact Finset.sum_congr rfl fun j _ => integral_finsetSum _ fun k _ => hint j k
  have e2 : ∀ j k, ∫ ω, Z j ω * Z k ω
      = (if j = k then (∫ ω, Z j ω ^ 2) else 0) + (if j = k then 0 else (∫ ω, Z j ω) * ∫ ω, Z k ω) := by
    intro j k
    by_cases h : j = k
    · subst h
      simp only [if_true, add_zero, sq]
    · simp only [h, if_false, zero_add]
      exact (hind j k h).integral_fun_mul_eq_mul_integral (hZ j).aestronglyMeasurable (hZ k).aestronglyMeasurable
  rw [e1, Finset.sum_congr rfl fun j _ => (Finset.sum_congr rfl fun k _ => e2 j k).trans Finset.sum_add_distrib,
    Finset.sum_add_distrib]
  congr 1
  exact Finset.sum_congr rfl fun j _ => by simp

/-- The same expansion as centred second moments plus the square of the mean. -/
lemma sq_sum_eq_var_add_mean {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    (Z : Fin n → Ω → ℝ) (hZ : ∀ j, MemLp (Z j) 2) (hind : ∀ j k, j ≠ k → IndepFun (Z j) (Z k)) :
    ∫ ω, (∑ j, Z j ω) ^ 2 = ∑ j, ((∫ ω, Z j ω ^ 2) - (∫ ω, Z j ω) ^ 2) + (∑ j, ∫ ω, Z j ω) ^ 2 := by
  rw [sq_sum_expand Z hZ hind]
  have h : ∀ j k, (if j = k then 0 else (∫ ω, Z j ω) * ∫ ω, Z k ω)
      = (∫ ω, Z j ω) * (∫ ω, Z k ω) - (if j = k then (∫ ω, Z j ω) * ∫ ω, Z k ω else 0) := fun j k => by
    split_ifs <;> ring
  simp_rw [h, Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, if_true, ← Finset.sum_mul_sum, sq]
  ring

/-- Pairwise independent L² terms with E Z_j² = 1 and E Z_j = μ: E (Σ Z_j)² = n + n(n-1)μ². -/
lemma sum_sq_of_moments {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    (Z : Fin n → Ω → ℝ) (μ : ℝ) (hZ : ∀ j, MemLp (Z j) 2) (hind : ∀ j k, j ≠ k → IndepFun (Z j) (Z k))
    (h2 : ∀ j, ∫ ω, Z j ω ^ 2 = 1) (hμ : ∀ j, ∫ ω, Z j ω = μ) :
    ∫ ω, (∑ j, Z j ω) ^ 2 = n + n * (n - 1) * μ ^ 2 := by
  rw [sq_sum_expand Z hZ hind]
  simp only [h2, hμ, ← sq, offdiag_const, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_one]

/-- x sign G is L², and E (x sign G)² = E x² when G ≠ 0 a.s. -/
lemma sign_term {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (X G : Ω → ℝ)
    (hX : MemLp X 2) (hG : AEMeasurable G) (h0 : ∀ᵐ ω, G ω ≠ 0) :
    MemLp (fun ω => X ω * Real.sign (G ω)) 2 ∧ ∫ ω, (X ω * Real.sign (G ω)) ^ 2 = ∫ ω, X ω ^ 2 := by
  have hm : AEStronglyMeasurable (fun ω => X ω * Real.sign (G ω)) volume :=
    hX.aestronglyMeasurable.mul (Updates.measurable_real_sign.comp_aemeasurable hG).aestronglyMeasurable
  refine ⟨hX.of_le hm (ae_of_all _ fun ω => ?_), integral_congr_ae (h0.mono fun ω h => ?_)⟩
  · simp only [Real.norm_eq_abs, abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) (Updates.abs_real_sign_le_one _)
  · simp only [mul_pow, Updates.real_sign_sq_of_ne_zero h, mul_one]

/-- A response is at most 1: (E x sign G)² ≤ E (x sign G)² = E x² = 1. -/
lemma response_sq_le_one {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (X G : Ω → ℝ)
    (hX : MemLp X 2) (hG : AEMeasurable G) (h2 : ∫ ω, X ω ^ 2 = 1) (h0 : ∀ᵐ ω, G ω ≠ 0) :
    (∫ ω, X ω * Real.sign (G ω)) ^ 2 ≤ 1 := by
  obtain ⟨hZ, hZ2⟩ := sign_term X G hX hG h0
  have hvar := variance_nonneg (fun ω => X ω * Real.sign (G ω)) volume
  rw [variance_eq_sub hZ] at hvar
  simp only [Pi.pow_apply] at hvar
  linarith

/-- **Exact response law**: independent pairs (x_j, G_j), E x_j² = 1, G_j ≠ 0 a.s., common response μ = E x_j sign G_j:
    E (Σ_j x_j sign G_j)² = n + n(n-1)μ². -/
theorem response_sum {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (X G : Fin n → Ω → ℝ) (μ : ℝ)
    (hX : ∀ j, MemLp (X j) 2) (hG : ∀ j, AEMeasurable (G j))
    (hind : ∀ j k, j ≠ k → IndepFun (fun ω => (X j ω, G j ω)) (fun ω => (X k ω, G k ω)))
    (h2 : ∀ j, ∫ ω, X j ω ^ 2 = 1) (h0 : ∀ j, ∀ᵐ ω, G j ω ≠ 0)
    (hμ : ∀ j, ∫ ω, X j ω * Real.sign (G j ω) = μ) :
    ∫ ω, (∑ j, X j ω * Real.sign (G j ω)) ^ 2 = n + n * (n - 1) * μ ^ 2 := by
  set Z : Fin n → Ω → ℝ := fun j ω => X j ω * Real.sign (G j ω) with hZdef
  have hZ : ∀ j, MemLp (Z j) 2 := fun j => (sign_term (X j) (G j) (hX j) (hG j) (h0 j)).1
  have hindZ : ∀ j k, j ≠ k → IndepFun (Z j) (Z k) := fun j k h =>
    (hind j k h).comp (φ := fun p : ℝ × ℝ => p.1 * Real.sign p.2) (ψ := fun p : ℝ × ℝ => p.1 * Real.sign p.2)
      (measurable_fst.mul (Updates.measurable_real_sign.comp measurable_snd))
      (measurable_fst.mul (Updates.measurable_real_sign.comp measurable_snd))
  have h2Z : ∀ j, ∫ ω, Z j ω ^ 2 = 1 := fun j => (sign_term (X j) (G j) (hX j) (hG j) (h0 j)).2.trans (h2 j)
  exact sum_sq_of_moments Z μ hZ hindZ h2Z hμ

/-- **Second moment, independent terms** (eq. (2)): τ ≤ E Z_j² ≤ 1 and aligned means aρ ≤ s E Z_j ≤ bρ. -/
theorem second_moment {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (Z : Fin n → Ω → ℝ) (s τ a b ρ : ℝ)
    (hZ : ∀ j, MemLp (Z j) 2) (hind : ∀ j k, j ≠ k → IndepFun (Z j) (Z k)) (hs : s ^ 2 = 1) (ha : 0 ≤ a)
    (hρ : 0 ≤ ρ) (h2 : ∀ j, τ ≤ ∫ ω, Z j ω ^ 2 ∧ ∫ ω, Z j ω ^ 2 ≤ 1)
    (hμ : ∀ j, a * ρ ≤ s * ∫ ω, Z j ω ∧ s * ∫ ω, Z j ω ≤ b * ρ) :
    τ * n + a ^ 2 * (n * (n - 1)) * ρ ^ 2 ≤ ∫ ω, (∑ j, Z j ω) ^ 2 ∧
      ∫ ω, (∑ j, Z j ω) ^ 2 ≤ n + b ^ 2 * (n * (n - 1)) * ρ ^ 2 := by
  rw [sq_sum_expand Z hZ hind]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hd : τ * n ≤ ∑ j, ∫ ω, Z j ω ^ 2 ∧ ∑ j, ∫ ω, Z j ω ^ 2 ≤ n := by
    constructor
    · calc τ * n = ∑ _j : Fin n, τ := by simp; ring
        _ ≤ _ := Finset.sum_le_sum fun j _ => (h2 j).1
    · calc ∑ j, ∫ ω, Z j ω ^ 2 ≤ ∑ _j : Fin n, (1 : ℝ) := Finset.sum_le_sum fun j _ => (h2 j).2
        _ = n := by simp
  have hprod : ∀ j k, (∫ ω, Z j ω) * ∫ ω, Z k ω = (s * ∫ ω, Z j ω) * (s * ∫ ω, Z k ω) := fun j k => by
    linear_combination (-(∫ ω, Z j ω) * ∫ ω, Z k ω) * hs
  have ht : ∀ j, 0 ≤ s * ∫ ω, Z j ω := fun j => (mul_nonneg ha hρ).trans (hμ j).1
  have ho : (a * ρ) ^ 2 * (n * (n - 1)) ≤ ∑ j, ∑ k, (if j = k then 0 else (∫ ω, Z j ω) * ∫ ω, Z k ω) ∧
      ∑ j, ∑ k, (if j = k then 0 else (∫ ω, Z j ω) * ∫ ω, Z k ω) ≤ (b * ρ) ^ 2 * (n * (n - 1)) := by
    constructor
    · calc (a * ρ) ^ 2 * (n * (n - 1)) = ∑ j : Fin n, ∑ k : Fin n, (if j = k then 0 else (a * ρ) ^ 2) := by
            rw [offdiag_const]; ring
        _ ≤ _ := Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun k _ => by
            split_ifs
            · exact le_rfl
            · rw [hprod, sq]
              exact mul_le_mul (hμ j).1 (hμ k).1 (mul_nonneg ha hρ) (ht j)
    · calc _ ≤ ∑ j : Fin n, ∑ k : Fin n, (if j = k then 0 else (b * ρ) ^ 2) :=
            Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun k _ => by
              split_ifs
              · exact le_rfl
              · rw [hprod, sq]
                exact mul_le_mul (hμ j).2 (hμ k).2 (ht k) ((ht j).trans (hμ j).2)
        _ = _ := by rw [offdiag_const]; ring
  have ea : (a * ρ) ^ 2 * (n * (n - 1)) = a ^ 2 * (n * (n - 1)) * ρ ^ 2 := by ring
  have eb : (b * ρ) ^ 2 * (n * (n - 1)) = b ^ 2 * (n * (n - 1)) * ρ ^ 2 := by ring
  constructor
  · linarith [hd.1, ho.1]
  · linarith [hd.2, ho.2]

/-- The bounds of `second_moment` in units of the rule's prediction D = n + n²ρ² (ρ² ≤ 1). -/
theorem second_moment_diluted (n : ℕ) (τ a b ρ H : ℝ) (hτ : 0 ≤ τ) (hρ : ρ ^ 2 ≤ 1)
    (hlo : τ * n + a ^ 2 * (n * (n - 1)) * ρ ^ 2 ≤ H) (hhi : H ≤ n + b ^ 2 * (n * (n - 1)) * ρ ^ 2) :
    min (τ / 2) (a ^ 2) * (n + n ^ 2 * ρ ^ 2) ≤ H ∧ H ≤ max 1 (b ^ 2) * (n + n ^ 2 * ρ ^ 2) := by
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hn1 : (0 : ℝ) ≤ n * (n - 1) := by
    rcases Nat.eq_zero_or_pos n with h | h
    · simp [h]
    · have : (1 : ℝ) ≤ n := by exact_mod_cast h
      nlinarith
  have hr : 0 ≤ ρ ^ 2 := sq_nonneg ρ
  have hm1 : min (τ / 2) (a ^ 2) ≤ τ / 2 := min_le_left _ _
  have hm2 : min (τ / 2) (a ^ 2) ≤ a ^ 2 := min_le_right _ _
  have hM1 : 1 ≤ max 1 (b ^ 2) := le_max_left _ _
  have hM2 : b ^ 2 ≤ max 1 (b ^ 2) := le_max_right _ _
  have hsplit : (n : ℝ) ^ 2 * ρ ^ 2 = n * ρ ^ 2 + n * (n - 1) * ρ ^ 2 := by ring
  have hk : 0 ≤ (n : ℝ) * (n - 1) * ρ ^ 2 := mul_nonneg hn1 hr
  constructor
  · rw [hsplit]
    have e1 : min (τ / 2) (a ^ 2) * (n * ρ ^ 2) ≤ τ / 2 * n := by
      rcases le_or_gt 0 (min (τ / 2) (a ^ 2)) with h | h
      · calc min (τ / 2) (a ^ 2) * (n * ρ ^ 2) ≤ min (τ / 2) (a ^ 2) * n :=
              mul_le_mul_of_nonneg_left (by nlinarith) h
          _ ≤ τ / 2 * n := mul_le_mul_of_nonneg_right hm1 hn
      · nlinarith [mul_nonneg hn hr]
    have e2 : min (τ / 2) (a ^ 2) * n ≤ τ / 2 * n := mul_le_mul_of_nonneg_right hm1 hn
    have e3 : min (τ / 2) (a ^ 2) * (n * (n - 1) * ρ ^ 2) ≤ a ^ 2 * (n * (n - 1) * ρ ^ 2) :=
      mul_le_mul_of_nonneg_right hm2 hk
    nlinarith
  · have e1 : (n : ℝ) ≤ max 1 (b ^ 2) * n := by nlinarith
    have e2 : b ^ 2 * (n * (n - 1)) * ρ ^ 2 ≤ max 1 (b ^ 2) * (n * (n - 1) * ρ ^ 2) := by
      nlinarith [mul_le_mul_of_nonneg_right hM2 hk]
    have e3 : 0 ≤ max 1 (b ^ 2) * (n * ρ ^ 2) := mul_nonneg (by linarith) (mul_nonneg hn hr)
    nlinarith

/-- **Without independence**: n²a²ρ² ≤ E y² ≤ n². -/
theorem second_moment_dependent {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (Z : Fin n → Ω → ℝ) (s a ρ : ℝ)
    (hZ : ∀ j, MemLp (Z j) 2) (hs : s ^ 2 = 1) (ha : 0 ≤ a) (hρ : 0 ≤ ρ)
    (h2 : ∀ j, ∫ ω, Z j ω ^ 2 ≤ 1) (hμ : ∀ j, a * ρ ≤ s * ∫ ω, Z j ω) :
    (n : ℝ) ^ 2 * a ^ 2 * ρ ^ 2 ≤ ∫ ω, (∑ j, Z j ω) ^ 2 ∧ ∫ ω, (∑ j, Z j ω) ^ 2 ≤ (n : ℝ) ^ 2 := by
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hy : MemLp (fun ω => ∑ j, Z j ω) 2 := memLp_finset_sum _ fun j _ => hZ j
  have hmean : ∫ ω, ∑ j, Z j ω = ∑ j, ∫ ω, Z j ω :=
    integral_finsetSum _ fun j _ => (hZ j).integrable one_le_two
  constructor
  · have hvar := variance_nonneg (fun ω => ∑ j, Z j ω) volume
    rw [variance_eq_sub hy] at hvar
    have hsq : (∫ ω, ∑ j, Z j ω) ^ 2 ≤ ∫ ω, (∑ j, Z j ω) ^ 2 := by
      simp only [Pi.pow_apply] at hvar
      linarith
    have hlow : n * (a * ρ) ≤ s * ∫ ω, ∑ j, Z j ω := by
      rw [hmean, Finset.mul_sum]
      calc (n : ℝ) * (a * ρ) = ∑ _j : Fin n, a * ρ := by simp
        _ ≤ _ := Finset.sum_le_sum fun j _ => hμ j
    have h0 : 0 ≤ n * (a * ρ) := mul_nonneg hn (mul_nonneg ha hρ)
    have : (n * (a * ρ)) ^ 2 ≤ (s * ∫ ω, ∑ j, Z j ω) ^ 2 := pow_le_pow_left₀ h0 hlow 2
    rw [mul_pow s, hs, one_mul] at this
    nlinarith
  · have hpt : ∀ ω, (∑ j, Z j ω) ^ 2 ≤ n * ∑ j, Z j ω ^ 2 := fun ω => by
      simpa using (sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun j => Z j ω))
    have hi2 : ∀ j, Integrable (fun ω => Z j ω ^ 2) := fun j => (hZ j).integrable_sq
    calc ∫ ω, (∑ j, Z j ω) ^ 2 ≤ ∫ ω, (n : ℝ) * ∑ j, Z j ω ^ 2 :=
          integral_mono hy.integrable_sq ((integrable_finsetSum _ fun j _ => hi2 j).const_mul _) hpt
      _ = n * ∑ j, ∫ ω, Z j ω ^ 2 := by rw [integral_const_mul, integral_finsetSum _ fun j _ => hi2 j]
      _ ≤ n * ∑ _j : Fin n, (1 : ℝ) := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => h2 j) hn
      _ = (n : ℝ) ^ 2 := by simp; ring

end TensorEngine.SignStein
