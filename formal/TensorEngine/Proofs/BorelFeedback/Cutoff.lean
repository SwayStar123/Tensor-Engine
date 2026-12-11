-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Envelope

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments)

variable {d e l : ℕ} {ν : Measure (Row d)} {θ : Row l}

/-- Explicit cutoff envelope of Lemma 1.3. -/
def cutoff {d e : ℕ} (A : Row d →L[ℝ] Row e) (C : ℝ) (p : ℕ) (D : ℝ → Row d → ℝ)
    (δ : ℝ) (u : Row d) : ℝ :=
  D (Real.sqrt δ) u +
    if (Real.sqrt δ)⁻¹ < ‖u‖ then 2 * C * (2 + ‖A‖) ^ p * (1 + ‖u‖) ^ p else 0

/-- The moving tail cutoff contributes a uniformly dominated term of vanishing mean. -/
lemma cutoff_envelope {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : PolyMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) := by
  sorry

/-- On the small-row set apply oscillation; on its complement use the joint growth bound. -/
lemma cutoff_pointwise {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) :
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u := by
  sorry

lemma cutoff_bound {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : PolyMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) ∧
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u :=
  ⟨cutoff_envelope hm h, cutoff_pointwise h⟩

lemma cutoff_comp_growth {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D)
    (B : Row l → (Row d →L[ℝ] Row e)) (hB : Measurable B) (hc : ContinuousAt B θ) :
    LocalPoly (fun x => F ((x.1,B x.2 x.1),x.2)) θ := by
  sorry

lemma cutoff_comp_envelope {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) (hm : PolyMoments ν)
    (B : Row l → (Row d →L[ℝ] Row e)) (hc : ContinuousAt B θ) (heq : B θ = A) :
    ∃ r₁ D', Envelope ν r₁ D' ∧ MeasurableSet N ∧ ν N = 0 ∧
      ∀ r, 0 < r → r ≤ r₁ → ∀ u ∉ N, ∀ t, ‖t - θ‖ ≤ r →
        |F ((u,B t u),t) - F ((u,A u),θ)| ≤ D' r u := by
  sorry

lemma h1_of_cutoff {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) (hm : PolyMoments ν)
    (B : Row l → (Row d →L[ℝ] Row e)) (hB : Measurable B) (hcont : ContinuousAt B θ) (heq : B θ = A) :
    H1 ν θ (fun x => F ((x.1,B x.2 x.1),x.2)) := by
  refine ⟨cutoff_comp_growth h B hB hcont, ?_⟩
  obtain ⟨r, D', he, hN, h0, hbound⟩ := cutoff_comp_envelope h hm B hcont heq
  exact ⟨r, D', he, N, hN, h0, by simpa only [heq] using hbound⟩

/-- Lemma 1.3: corrected cutoff radius; part (2) also requires Borel dependence of the linear map. -/
theorem borel_feedback_cutoff {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : PolyMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    (Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) ∧
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u) ∧
    ∀ B : Row l → (Row d →L[ℝ] Row e), Measurable B → ContinuousAt B θ → B θ = A →
      H1 ν θ (fun x => F ((x.1,B x.2 x.1),x.2)) :=
  ⟨cutoff_bound hm h, h1_of_cutoff h hm⟩

end TensorEngine.BorelFeedback
