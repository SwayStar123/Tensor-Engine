/- Lindeberg replacement (task 41), step 6: `lindeberg_sum`. For a standardised sub-Gaussian law μ and a C³ test
   function ψ on ℝ^B with ‖D³ψ‖ ≤ C (1 + ‖u‖)^p, the expectations of ψ(Σ_j w_j X_j) over iid μ and iid N(0, 1) weights
   differ by at most K C (1 + Σ_j ‖X_j‖²)^p Σ_j ‖X_j‖³ (K depends only on B, p, μ; sup norm on ℝ^B). Proof: telescoping
   over the hybrid laws (first j entries ~ μ, the rest Gaussian) with `swap_coord`. -/
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Swap

open MeasureTheory ProbabilityTheory

noncomputable instance (μ : Measure ℝ) [IsProbabilityMeasure μ] {n : ℕ} (j : ℕ) (i : Fin n) :
    IsProbabilityMeasure (hybrid μ j i) := by
  unfold hybrid
  split_ifs <;> infer_instance

/-- **Lindeberg replacement for weighted sums of iid vectors.** The exponent of (1 + Σ_j ‖X_j‖²) is p. -/
theorem lindeberg_sum (B p : ℕ) {μ : Measure ℝ} (hstd : Std μ) (hsub : SubG μ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ {ψ : (Fin B → ℝ) → ℝ} {C : ℝ}, ContDiff ℝ 3 ψ →
      (∀ u, ‖iteratedFDeriv ℝ 3 ψ u‖ ≤ C * (1 + ‖u‖) ^ p) → ∀ (n : ℕ) (X : Fin n → Fin B → ℝ),
      |∫ w, ψ (fun b => ∑ j, w j * X j b) ∂Measure.pi (fun _ : Fin n => μ)
        - ∫ w, ψ (fun b => ∑ j, w j * X j b) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1)|
        ≤ K * C * (1 + ∑ j, ‖X j‖ ^ 2) ^ p * ∑ j, ‖X j‖ ^ 3 := by
  haveI := hstd.prob
  obtain ⟨cμ, hcμ⟩ := hsub
  obtain ⟨cγ, hcγ⟩ := subG_gaussian
  set c : NNReal := cμ + cγ with hc
  have hμc : HasSubgaussianMGF id c μ := hasSubgaussianMGF_mono le_self_add hcμ
  have hγc : HasSubgaussianMGF id c (gaussianReal 0 1) := hasSubgaussianMGF_mono le_add_self hcγ
  have hhyb : ∀ {n : ℕ} (j : ℕ) (i : Fin n), HasSubgaussianMGF id c (hybrid μ j i) := fun j i => by
    unfold hybrid
    split_ifs
    exacts [hμc, hγc]
  set Tμ := ∫ x, tailWeight p x ∂μ
  set Tγ := ∫ x, tailWeight p x ∂gaussianReal 0 1
  have hTμ : 0 ≤ Tμ := integral_nonneg fun x => by unfold tailWeight; positivity
  have hTγ : 0 ≤ Tγ := integral_nonneg fun x => by unfold tailWeight; positivity
  have hKc : 0 ≤ momentConst B p c := by unfold momentConst; positivity
  refine ⟨(Tμ + Tγ) / 6 * (2 ^ p * (momentConst B p c + 1)), by positivity, fun {ψ C} hψ hC n X => ?_⟩
  have hC0 := nonneg_of_deriv_bound hC
  set F : ℕ → ℝ := fun j => ∫ w, ψ (wsum X w) ∂Measure.pi (hybrid μ j) with hF
  have hFn : F n = ∫ w, ψ (wsum X w) ∂Measure.pi (fun _ : Fin n => μ) := by
    simp only [hF, hybrid]
    congr 2
    funext i
    simp [i.2]
  have hF0 : F 0 = ∫ w, ψ (wsum X w) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1) := by
    simp [hF, hybrid]
  have hstep : ∀ j ∈ Finset.range n, |F (j + 1) - F j| ≤
      (Tμ + Tγ) / 6 * (2 ^ p * (momentConst B p c + 1)) * C * (1 + ∑ i, ‖X i‖ ^ 2) ^ p *
        (if h : j < n then ‖X ⟨j, h⟩‖ ^ 3 else 0) := by
    intro j hj
    have hjn := Finset.mem_range.1 hj
    rw [dif_pos hjn]
    have := swap_coord hψ hC (ν₁ := hybrid μ (j + 1)) (ν₂ := hybrid μ j) (hhyb (j + 1)) (hhyb j) ⟨j, hjn⟩
      (fun i hi => by
        have : i.val ≠ j := fun h => hi (Fin.ext h)
        unfold hybrid
        have : (i.val < j + 1) ↔ (i.val < j) := by omega
        simp only [this])
      (by simp [hybrid, hstd.mean, integral_id_gaussianReal]) (by
        simp [hybrid]
        rw [hstd.var]
        sorry) X
    sorry
  sorry

end TensorEngine.Programs.Univ
