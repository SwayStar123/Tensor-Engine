/- High-probability noncancellation in the coherent regime n/P_eff ≥ 4/(a²δ) (claim `sign_sum_coherent`, eq. (5)). -/
import Mathlib.Probability.Moments.Variance
import TensorEngine.Proofs.SignStein.SumMoment

open MeasureTheory ProbabilityTheory

namespace TensorEngine.SignStein

/-- Chebyshev about E y (|E y| ≥ a n ρ, Var y ≤ n): Pr(y² ≥ a² D / 8) ≥ 1 - δ. -/
theorem coherent {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    {n : ℕ} (Z : Fin n → Ω → ℝ) (s a ρ δ : ℝ)
    (hZ : ∀ j, MemLp (Z j) 2) (hind : ∀ j k, j ≠ k → IndepFun (Z j) (Z k)) (hs : s ^ 2 = 1)
    (ha : 0 < a) (ha1 : a ≤ 1) (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hρ : 0 ≤ ρ)
    (h2 : ∀ j, ∫ ω, Z j ω ^ 2 ≤ 1) (hμ : ∀ j, a * ρ ≤ s * ∫ ω, Z j ω)
    (hcoh : 4 ≤ a ^ 2 * δ * (n * ρ ^ 2)) :
    1 - δ ≤ volume.real {ω | a ^ 2 / 8 * (n + n ^ 2 * ρ ^ 2) ≤ (∑ j, Z j ω) ^ 2} := by
  set y : Ω → ℝ := fun ω => ∑ j, Z j ω with hydef
  have hy : MemLp y 2 := memLp_finset_sum _ fun j _ => hZ j
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hmean : ∫ ω, y ω = ∑ j, ∫ ω, Z j ω := integral_finsetSum _ fun j _ => (hZ j).integrable one_le_two
  set M := ∫ ω, y ω with hM
  -- Var y ≤ n
  have hvar : variance y volume ≤ n := by
    rw [variance_def' hy]
    have e := sq_sum_eq_var_add_mean Z hZ hind
    have h1 : ∫ ω, (y ^ 2) ω = ∫ ω, (∑ j, Z j ω) ^ 2 := rfl
    rw [h1, e, ← hmean]
    have : ∑ j, (∫ ω, Z j ω ^ 2 - (∫ ω, Z j ω) ^ 2) ≤ ∑ _j : Fin n, (1 : ℝ) :=
      Finset.sum_le_sum fun j _ => by nlinarith [h2 j, sq_nonneg (∫ ω, Z j ω)]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at this
    linarith
  -- |M| ≥ n a ρ > 0
  have hlow : n * (a * ρ) ≤ s * M := by
    rw [hM, hmean, Finset.mul_sum]
    calc (n : ℝ) * (a * ρ) = ∑ _j : Fin n, a * ρ := by simp
      _ ≤ _ := Finset.sum_le_sum fun j _ => hμ j
  have hnr : 0 < n * ρ ^ 2 := by
    have : 0 < a ^ 2 * δ := by positivity
    by_contra h
    push_neg at h
    nlinarith
  have hnr1 : 1 ≤ n * ρ ^ 2 := by
    have : a ^ 2 * δ ≤ 1 := by
      have : a ^ 2 ≤ 1 := by nlinarith
      nlinarith
    nlinarith
  have hρpos : 0 < ρ := by
    rcases hρ.lt_or_eq with h | h
    · exact h
    · rw [← h] at hnr; simp at hnr
  have hnpos : 0 < (n : ℝ) := by
    rcases hn.lt_or_eq with h | h
    · exact h
    · rw [← h] at hnr; simp at hnr
  have hl0 : 0 < n * (a * ρ) := by positivity
  have hM2 : (n * (a * ρ)) ^ 2 ≤ M ^ 2 := by
    have := pow_le_pow_left₀ hl0.le hlow 2
    rwa [mul_pow s, hs, one_mul] at this
  have hMpos : 0 < |M| := by
    have : 0 < M ^ 2 := lt_of_lt_of_le (by positivity) hM2
    exact abs_pos.2 (fun h => by simp [h] at this)
  -- Chebyshev at |M| / 2
  have hc : 0 < |M| / 2 := by positivity
  have hcheb := meas_ge_le_variance_div_sq hy hc
  set bad := {ω | |M| / 2 ≤ |y ω - ∫ ω', y ω'|} with hbad
  have hbadr : volume.real bad ≤ δ := by
    have hq : 0 ≤ variance y volume / (|M| / 2) ^ 2 := div_nonneg (variance_nonneg _ _) (by positivity)
    have h1 : volume.real bad ≤ variance y volume / (|M| / 2) ^ 2 := ENNReal.toReal_le_of_le_ofReal hq hcheb
    have h2 : variance y volume / (|M| / 2) ^ 2 ≤ δ := by
      rw [div_le_iff₀ (by positivity), div_pow, sq_abs]
      have : (n : ℝ) ≤ δ * (M ^ 2 / 2 ^ 2) := by
        have : 4 * n ≤ δ * (n * (a * ρ)) ^ 2 := by nlinarith
        nlinarith
      linarith
    linarith
  -- off the bad set, y² ≥ M²/4 ≥ a² D / 8
  have hgood : badᶜ ⊆ {ω | a ^ 2 / 8 * (n + n ^ 2 * ρ ^ 2) ≤ (∑ j, Z j ω) ^ 2} := by
    intro ω hω
    simp only [hbad, Set.mem_compl_iff, Set.mem_setOf_eq, not_le] at hω
    show a ^ 2 / 8 * (n + n ^ 2 * ρ ^ 2) ≤ y ω ^ 2
    have h1 : |M| - |y ω| ≤ |y ω - M| := by
      rw [abs_sub_comm]; exact abs_sub_abs_le_abs_sub M (y ω)
    have h2 : |M| / 2 ≤ |y ω| := by rw [← hM] at hω; linarith
    have h3 : (|M| / 2) ^ 2 ≤ |y ω| ^ 2 := pow_le_pow_left₀ hc.le h2 2
    rw [sq_abs, div_pow, sq_abs] at h3
    have h4 : a ^ 2 / 8 * (n + n ^ 2 * ρ ^ 2) ≤ (n * (a * ρ)) ^ 2 / 4 := by
      have : (n : ℝ) ≤ n ^ 2 * ρ ^ 2 := by nlinarith
      have : 0 ≤ a ^ 2 := sq_nonneg a
      nlinarith
    nlinarith
  have hu : (1 : ℝ) ≤ volume.real {ω | a ^ 2 / 8 * (n + n ^ 2 * ρ ^ 2) ≤ (∑ j, Z j ω) ^ 2} + volume.real bad := by
    calc (1 : ℝ) = volume.real (Set.univ : Set Ω) := by simp
      _ ≤ volume.real ({ω | a ^ 2 / 8 * (n + n ^ 2 * ρ ^ 2) ≤ (∑ j, Z j ω) ^ 2} ∪ bad) :=
          measureReal_mono (fun ω _ => by
            by_cases h : ω ∈ bad
            · exact Or.inr h
            · exact Or.inl (hgood h))
      _ ≤ _ := measureReal_union_le _ _
  linarith

end TensorEngine.SignStein
