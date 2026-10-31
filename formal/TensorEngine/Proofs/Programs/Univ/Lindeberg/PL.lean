/- Lindeberg replacement (task 41), step 8: `lindeberg_sum_pl`. For a pseudo-Lipschitz test function ψ on ℝ^B and
   weights X_n with Σ_j ‖X_n j‖³ → 0 and Σ_j ‖X_n j‖² bounded, E ψ(Σ_j w_j X_n j) over iid μ and over iid N(0, 1)
   weights differ by o(1). Route: approximate ψ by a C^∞ compactly supported g (`exists_smooth_cutoff`), whose
   third derivative is bounded (so `lindeberg_sum` applies with p = 0), and bound E |ψ - g| by the sub-Gaussian
   moments of the weighted sum (`moment_wsum`), uniformly in n. -/
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Approx
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Sum

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {B : ℕ}

/-- E |ψ - g| of the weighted sum, from the pointwise bound of `exists_smooth_cutoff` and the moments. -/
lemma integral_abs_sub_le {n : ℕ} {ν : Fin n → Measure ℝ} [∀ i, IsProbabilityMeasure (ν i)] {c : NNReal}
    (hν : ∀ i, HasSubgaussianMGF id c (ν i)) {ψ g : (Fin B → ℝ) → ℝ}
    {p : ℕ} {a₁ a₂ δ R Λ : ℝ} (ha₁ : 0 ≤ a₁) (ha₂ : 0 ≤ a₂) (hδ : 0 ≤ δ) (hR : 0 < R)
    (hbd : ∀ u, |ψ u - g u| ≤ δ * a₁ * (1 + ‖u‖) ^ p + a₂ / R * (1 + ‖u‖) ^ (p + 2))
    (X : Fin n → Fin B → ℝ) (hX : ∑ j, ‖X j‖ ^ 2 ≤ Λ) :
    ∫ w, |ψ (wsum X w) - g (wsum X w)| ∂Measure.pi ν
      ≤ δ * (a₁ * (momentConst B p c * (1 + Λ) ^ p))
        + a₂ / R * (momentConst B (p + 2) c * (1 + Λ) ^ (p + 2)) := by
  obtain ⟨hi₁, hm₁⟩ := moment_wsum hν p X
  obtain ⟨hi₂, hm₂⟩ := moment_wsum hν (p + 2) X
  have hK₁ : 0 ≤ momentConst B p c := momentConst_nonneg _ _ _
  have hK₂ : 0 ≤ momentConst B (p + 2) c := momentConst_nonneg _ _ _
  have hS : 0 ≤ ∑ j, ‖X j‖ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  refine (integral_mono_of_nonneg (ae_of_all _ fun w => abs_nonneg _)
    ((hi₁.const_mul (δ * a₁)).add (hi₂.const_mul (a₂ / R))) (ae_of_all _ fun w => hbd (wsum X w))).trans ?_
  simp only [Pi.add_apply]
  rw [integral_add (hi₁.const_mul _) (hi₂.const_mul _), integral_const_mul, integral_const_mul]
  have h1 : (1 + ∑ j, ‖X j‖ ^ 2) ^ p ≤ (1 + Λ) ^ p := pow_le_pow_left₀ (by linarith) (by linarith) p
  have h2 : (1 + ∑ j, ‖X j‖ ^ 2) ^ (p + 2) ≤ (1 + Λ) ^ (p + 2) :=
    pow_le_pow_left₀ (by linarith) (by linarith) _
  have e1 := hm₁.trans (mul_le_mul_of_nonneg_left h1 hK₁)
  have e2 := hm₂.trans (mul_le_mul_of_nonneg_left h2 hK₂)
  have hc1 : 0 ≤ δ * a₁ := by positivity
  have hc2 : 0 ≤ a₂ / R := by positivity
  calc δ * a₁ * ∫ w, (1 + ‖wsum X w‖) ^ p ∂Measure.pi ν + a₂ / R * ∫ w, (1 + ‖wsum X w‖) ^ (p + 2) ∂Measure.pi ν
      ≤ δ * a₁ * (momentConst B p c * (1 + Λ) ^ p) + a₂ / R * (momentConst B (p + 2) c * (1 + Λ) ^ (p + 2)) := by
        gcongr
    _ = _ := by ring

/-- **Lindeberg replacement for pseudo-Lipschitz test functions** (limit form). -/
theorem lindeberg_sum_pl (B : ℕ) {μ : Measure ℝ} (hstd : Std μ) (hsub : SubG μ)
    {ψ : (Fin B → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p)
    (X : (n : ℕ) → Fin n → Fin B → ℝ) (hX3 : Tendsto (fun n => ∑ j, ‖X n j‖ ^ 3) atTop (𝓝 0))
    (hX2 : ∃ Λ, ∀ n, ∑ j, ‖X n j‖ ^ 2 ≤ Λ) :
    Tendsto (fun n => ∫ w, ψ (fun b => ∑ j, w j * X n j b) ∂Measure.pi (fun _ : Fin n => μ)
        - ∫ w, ψ (fun b => ∑ j, w j * X n j b) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1))
      atTop (𝓝 0) := by
  have := hstd.prob
  obtain ⟨cμ, hcμ⟩ := hsub
  obtain ⟨cγ, hcγ⟩ := subG_gaussian
  set c : NNReal := cμ + cγ with hc
  have hμc : HasSubgaussianMGF id c μ := hasSubgaussianMGF_mono le_self_add hcμ
  have hγc : HasSubgaussianMGF id c (gaussianReal 0 1) := hasSubgaussianMGF_mono le_add_self hcγ
  obtain ⟨Λ₀, hΛ₀⟩ := hX2
  set Λ := max Λ₀ 0 with hΛ
  have hX2' : ∀ n, ∑ j, ‖X n j‖ ^ 2 ≤ Λ := fun n => (hΛ₀ n).trans (le_max_left _ _)
  have hΛ0 : 0 ≤ Λ := le_max_right _ _
  obtain ⟨K₀, hK₀, hLind⟩ := lindeberg_sum B 0 hstd ⟨cμ, hcμ⟩
  set a₁ := |L| * 2 ^ p with ha₁
  set a₂ := |ψ 0| + |L| + |L| * 2 ^ p with ha₂
  set M₁ := a₁ * (momentConst B p c * (1 + Λ) ^ p) with hM₁
  set M₂ := momentConst B (p + 2) c * (1 + Λ) ^ (p + 2) with hM₂
  have ha₁0 : 0 ≤ a₁ := by positivity
  have ha₂0 : 0 ≤ a₂ := by positivity
  have hM₁0 : 0 ≤ M₁ := by
    have := momentConst_nonneg B p c
    positivity
  have hM₂0 : 0 ≤ a₂ * M₂ := by
    have := momentConst_nonneg B (p + 2) c
    positivity
  rw [Metric.tendsto_nhds]
  intro ε hε
  set δ := min 1 (ε / (8 * (M₁ + 1))) with hδ
  set R := 8 * (a₂ * M₂ + 1) / ε with hR
  have hδ0 : 0 < δ := by positivity
  have hR0 : 0 < R := by positivity
  have hδM : δ * M₁ ≤ ε / 8 := by
    calc δ * M₁ ≤ ε / (8 * (M₁ + 1)) * M₁ := by
          gcongr
          exact min_le_right _ _
      _ ≤ ε / 8 := by
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith
  have hRM : a₂ / R * M₂ ≤ ε / 8 := by
    rw [hR, div_div_eq_mul_div, div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
    have : 0 < a₂ * M₂ + 1 := by linarith
    nlinarith
  obtain ⟨g, hg3, hgcs, hbd⟩ := exists_smooth_cutoff hψ hδ0 (min_le_left _ _) hR0
  obtain ⟨C₃, hC₃⟩ := (hg3.continuous_iteratedFDeriv le_rfl).bounded_above_of_compact_support
    (hgcs.iteratedFDeriv 3)
  obtain ⟨C₀, hC₀⟩ := hg3.continuous.bounded_above_of_compact_support hgcs
  have hev : ∀ᶠ n in atTop, K₀ * C₃ * ∑ j, ‖X n j‖ ^ 3 < ε / 2 := by
    have := hX3.const_mul (K₀ * C₃)
    rw [mul_zero] at this
    exact this.eventually (gt_mem_nhds (by linarith))
  filter_upwards [hev] with n hn
  rw [Real.dist_eq, sub_zero]
  have hlaw : ∀ (ν : Measure ℝ) [IsProbabilityMeasure ν], HasSubgaussianMGF id c ν →
      |∫ w, ψ (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => ν)
        - ∫ w, g (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => ν)| ≤ ε / 4 := by
    intro ν _ hν
    have hν' : ∀ _ : Fin n, HasSubgaussianMGF id c ν := fun _ => hν
    have hiψ := integrable_comp_wsum (ν := fun _ : Fin n => ν) hν' (pl_continuous hψ) (pl_growth hψ) (X n)
    have hig := integrable_comp_wsum (ν := fun _ : Fin n => ν) hν' hg3.continuous
      (A := C₀) (q := 0) (fun u => by simpa using hC₀ u) (X n)
    rw [← integral_sub hiψ hig]
    refine abs_integral_le_integral_abs.trans ((integral_abs_sub_le hν' ha₁0 ha₂0 hδ0.le hR0 hbd (X n)
      (hX2' n)).trans ?_)
    change δ * M₁ + a₂ / R * M₂ ≤ ε / 4
    linarith
  have hmid : |(∫ w, g (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => μ))
      - ∫ w, g (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1)|
      ≤ K₀ * C₃ * ∑ j, ‖X n j‖ ^ 3 := by
    have := hLind hg3 (C := C₃) (fun u => by simpa using hC₃ u) n (X n)
    simp only [pow_zero, mul_one] at this
    exact this
  show |(∫ w, ψ (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => μ))
    - ∫ w, ψ (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1)| < ε
  have h1 := abs_sub_le (∫ w, ψ (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => μ))
    (∫ w, g (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => μ))
    (∫ w, ψ (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1))
  have h2 := abs_sub_le (∫ w, g (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => μ))
    (∫ w, g (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1))
    (∫ w, ψ (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1))
  have h3 := hlaw μ hμc
  have h4 := hlaw (gaussianReal 0 1) hγc
  rw [abs_sub_comm (∫ w, g (wsum (X n) w) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1))] at h2
  linarith

end TensorEngine.Programs.Univ
