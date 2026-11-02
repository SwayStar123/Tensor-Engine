/- From smooth to pseudo-Lipschitz tests (task 41), abstractly. Suppose the row averages of every C³ compactly supported
   test converge in probability to the integral of the test against the limit law (the law of `Zlim` under ρ, all
   moments finite), and the row moments (1/n) Σ_i (1 + ‖row_i‖)^q are bounded in probability for every q. Then every
   pseudo-Lipschitz test (every degree) converges to its integral against the limit law. Route: the smooth cutoff
   approximation `exists_smooth_cutoff` with parameters chosen from the tightness bounds and the limit moments. -/
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Approx

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

/-- Convergence in probability from approximations whose gap is small with probability close to 1. -/
lemma cvp_of_approx {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}
    {Xψ : ∀ n, Ω n → ℝ} {c : ℝ}
    (h : ∀ ε > 0, ∀ δ : ENNReal, 0 < δ → ∃ (Xg : ∀ n, Ω n → ℝ) (cg : ℝ), CvP P Xg cg ∧ |cg - c| < ε ∧
        ∀ᶠ n in atTop, P n {ω | ε ≤ |Xψ n ω - Xg n ω|} ≤ δ) :
    CvP P Xψ c := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  have hε3 : 0 < ε / 3 := by positivity
  obtain ⟨Xg, cg, hg, hcg, hev⟩ := h (ε / 3) hε3 (δ / 2) (ENNReal.half_pos hδ.ne')
  filter_upwards [hev, (tendsto_order.1 (hg (ε / 3) hε3)).2 (δ / 2) (ENNReal.half_pos hδ.ne')] with n h1 h2
  calc P n {ω | ε ≤ |Xψ n ω - c|}
      ≤ P n ({ω | ε / 3 ≤ |Xψ n ω - Xg n ω|} ∪ {ω | ε / 3 ≤ |Xg n ω - cg|}) := by
        refine measure_mono fun ω hω => ?_
        by_contra hc
        simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc hω
        have := abs_sub_le (Xψ n ω) (Xg n ω) c
        have h3 := abs_sub_le (Xg n ω) cg c
        linarith [hc.1, hc.2, hω]
    _ ≤ δ / 2 + δ / 2 := (measure_union_le _ _).trans (add_le_add h1 h2.le)
    _ = δ := ENNReal.add_halves δ

/-- The constants of `cvp_pl_of_smooth`: `t a W ≤ ε / 4` once `t ≤ ε / (4 (a + 1) W)`. -/
private lemma mul_mul_le_quarter {t a W ε : ℝ} (ha : 0 ≤ a) (hW : 0 < W) (hε : 0 < ε)
    (ht : t ≤ ε / (4 * (a + 1) * W)) : t * a * W ≤ ε / 4 := by
  calc t * a * W ≤ ε / (4 * (a + 1) * W) * a * W := by gcongr
    _ = ε / 4 * (a / (a + 1)) := by field_simp
    _ ≤ ε / 4 * 1 := by
        gcongr
        rw [div_le_one (by positivity)]
        linarith
    _ = ε / 4 := mul_one _

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)} {k : ℕ}

/-- **Smooth to pseudo-Lipschitz.** -/
theorem cvp_pl_of_smooth {E : Type*} [MeasurableSpace E] {ρ : Measure E} [IsProbabilityMeasure ρ]
    {Zlim : E → Fin k → ℝ} (hZ : Measurable Zlim) (hρ : ∀ q : ℕ, Integrable (fun e => (1 + ‖Zlim e‖) ^ q) ρ)
    (row : ∀ n, Ω n → Fin n → Fin k → ℝ)
    (htight : ∀ q : ℕ, Tight P (fun n ω => (∑ i, (1 + ‖row n ω i‖) ^ q) / n))
    (hsmooth : ∀ g : (Fin k → ℝ) → ℝ, ContDiff ℝ 3 g → HasCompactSupport g →
      CvP P (fun n ω => (∑ i, g (row n ω i)) / n) (∫ e, g (Zlim e) ∂ρ))
    {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) :
    CvP P (fun n ω => (∑ i, ψ (row n ω i)) / n) (∫ e, ψ (Zlim e) ∂ρ) := by
  refine cvp_of_approx fun ε hε δ hδ => ?_
  obtain ⟨B1, hB1⟩ := htight p (δ / 2) (ENNReal.half_pos hδ.ne')
  obtain ⟨B2, hB2⟩ := htight (p + 2) (δ / 2) (ENNReal.half_pos hδ.ne')
  set m1 := ∫ e, (1 + ‖Zlim e‖) ^ p ∂ρ with hm1
  set m2 := ∫ e, (1 + ‖Zlim e‖) ^ (p + 2) ∂ρ with hm2
  have hm1' : 0 ≤ m1 := integral_nonneg fun e => by positivity
  have hm2' : 0 ≤ m2 := integral_nonneg fun e => by positivity
  set a₁ := |L| * 2 ^ p with ha₁
  set a₂ := |ψ 0| + |L| + |L| * 2 ^ p with ha₂
  have ha₁0 : 0 ≤ a₁ := by positivity
  have ha₂0 : 0 ≤ a₂ := by positivity
  set W1 := |B1| + m1 + 1 with hW1
  set W2 := |B2| + m2 + 1 with hW2
  have hW1' : 0 < W1 := by positivity
  have hW2' : 0 < W2 := by positivity
  set δ' := min 1 (ε / (4 * (a₁ + 1) * W1)) with hδ'
  set R := 4 * (a₂ + 1) * W2 / ε with hR
  have hδ'0 : 0 < δ' := lt_min one_pos (by positivity)
  have hR0 : 0 < R := by positivity
  have hδa : δ' * a₁ * W1 ≤ ε / 4 := mul_mul_le_quarter ha₁0 hW1' hε (min_le_right _ _)
  have hRa : a₂ / R * W2 ≤ ε / 4 := by
    have : a₂ / R = ε / (4 * (a₂ + 1) * W2) * a₂ := by
      rw [hR]
      field_simp
    rw [this]
    exact mul_mul_le_quarter ha₂0 hW2' hε le_rfl
  obtain ⟨g, hg3, hgs, hbd⟩ := exists_smooth_cutoff hψ hδ'0 (min_le_left _ _) hR0
  refine ⟨fun n ω => (∑ i, g (row n ω i)) / n, ∫ e, g (Zlim e) ∂ρ, hsmooth g hg3 hgs, ?_, ?_⟩
  · -- the limit gap
    have hψi : Integrable (fun e => ψ (Zlim e)) ρ := by
      refine ((hρ (p + 1)).const_mul (|ψ 0| + |L|)).mono' (hψ.continuous.measurable.comp hZ).aestronglyMeasurable
        (ae_of_all _ fun e => ?_)
      simpa [Real.norm_eq_abs] using hψ.growth (Zlim e)
    obtain ⟨C0, hC0⟩ := hg3.continuous.bounded_above_of_compact_support hgs
    have hgi : Integrable (fun e => g (Zlim e)) ρ :=
      Integrable.of_bound ((hg3.continuous.measurable.comp hZ).aestronglyMeasurable) C0
        (ae_of_all _ fun e => hC0 _)
    have hbi1 := hρ p
    have hbi2 := hρ (p + 2)
    have hdiff : |∫ e, g (Zlim e) ∂ρ - ∫ e, ψ (Zlim e) ∂ρ| ≤ δ' * a₁ * m1 + a₂ / R * m2 := by
      rw [← integral_sub hgi hψi]
      refine abs_integral_le_integral_abs.trans ?_
      have hup : Integrable (fun e => δ' * a₁ * (1 + ‖Zlim e‖) ^ p + a₂ / R * (1 + ‖Zlim e‖) ^ (p + 2)) ρ :=
        (hbi1.const_mul _).add (hbi2.const_mul _)
      refine (integral_mono_of_nonneg (ae_of_all _ fun e => abs_nonneg _) hup
        (ae_of_all _ fun e => ?_)).trans (le_of_eq ?_)
      · show |g (Zlim e) - ψ (Zlim e)| ≤ _
        rw [abs_sub_comm]
        refine (hbd (Zlim e)).trans (le_of_eq ?_)
        ring
      · rw [integral_add (hbi1.const_mul _) (hbi2.const_mul _), integral_const_mul, integral_const_mul]
    have : δ' * a₁ * m1 ≤ ε / 4 := by
      calc δ' * a₁ * m1 ≤ δ' * a₁ * W1 := by gcongr; linarith [abs_nonneg B1]
        _ ≤ ε / 4 := hδa
    have : a₂ / R * m2 ≤ ε / 4 := by
      calc a₂ / R * m2 ≤ a₂ / R * W2 := by gcongr; linarith [abs_nonneg B2]
        _ ≤ ε / 4 := hRa
    linarith
  · filter_upwards [hB1, hB2] with n h1 h2
    refine le_trans (measure_mono fun ω hω => ?_)
      ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc hω
    obtain ⟨hc1, hc2⟩ := hc
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp at hω
      linarith
    have hnR : (0 : ℝ) < n := Nat.cast_pos.2 hn
    have hsum : |(∑ i, ψ (row n ω i)) / n - (∑ i, g (row n ω i)) / n|
        ≤ δ' * a₁ * ((∑ i, (1 + ‖row n ω i‖) ^ p) / n) + a₂ / R * ((∑ i, (1 + ‖row n ω i‖) ^ (p + 2)) / n) := by
      rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, Nat.abs_cast, div_le_iff₀ hnR]
      calc |∑ i, (ψ (row n ω i) - g (row n ω i))| ≤ ∑ i, |ψ (row n ω i) - g (row n ω i)| :=
            Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ i, (δ' * a₁ * (1 + ‖row n ω i‖) ^ p + a₂ / R * (1 + ‖row n ω i‖) ^ (p + 2)) :=
            Finset.sum_le_sum fun i _ => (hbd _).trans (le_of_eq (by ring))
        _ = _ := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
            field_simp
    have e1 : δ' * a₁ * ((∑ i, (1 + ‖row n ω i‖) ^ p) / n) ≤ δ' * a₁ * W1 := by
      gcongr
      linarith [le_abs_self B1, hm1']
    have e2 : a₂ / R * ((∑ i, (1 + ‖row n ω i‖) ^ (p + 2)) / n) ≤ a₂ / R * W2 := by
      gcongr
      linarith [le_abs_self B2, hm2']
    linarith

end TensorEngine.Programs.Univ
