-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Envelope

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments)

variable {d e l : ℕ} {ν : Measure (Row d)} {θ : Row l}

lemma envelope_rpow (hm : PolyMoments ν) {r₀ : ℝ} {D : ℝ → Row d → ℝ} (hD : Envelope ν r₀ D)
    (q : ℝ) (hq : 1 ≤ q) :
    Tendsto (fun r => ∫ u, (D r u) ^ q ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
  sorry

/-- The zero envelope needs no integrability assumptions on the reference measure. -/
lemma zeroEnvelope (ν : Measure (Row d)) {r₀ : ℝ} (hr : 0 < r₀) :
    Envelope ν r₀ (fun _ _ => 0) where
  positive := hr
  bound := ⟨0, 0, fun _ _ _ => ⟨measurable_const, fun _ => by simp⟩⟩
  integrable := fun _ _ _ => integrable_zero _ _ _
  vanishes := by
    simpa using (tendsto_const_nhds : Tendsto (fun _ : ℝ => (0 : ℝ)) (𝓝[Set.Ioi 0] 0) (𝓝 0))

lemma h1_const (ν : Measure (Row d)) (θ : Row l) (c : ℝ) : H1 ν θ (fun _ => c) := by
  refine ⟨⟨measurable_const, 1, zero_lt_one, |c|, 0, ?_⟩, ?_⟩
  · intro u t ht
    simp
  · refine ⟨1, (fun _ _ => 0), zeroEnvelope ν zero_lt_one, ∅, MeasurableSet.empty, measure_empty, ?_⟩
    intro r hr hle u hu t ht
    simp

lemma h1_linear {F G : Row d × Row l → ℝ} (hf : H1 ν θ F) (hg : H1 ν θ G) (a b : ℝ) :
    H1 ν θ (fun x => a * F x + b * G x) := by
  sorry

lemma h1_product (hm : PolyMoments ν) {F G : Row d × Row l → ℝ} (hf : H1 ν θ F) (hg : H1 ν θ G) :
    H1 ν θ (fun x => F x * G x) := by
  sorry

lemma h1_algebra (hm : PolyMoments ν) : ObservableAlgebra (H1 ν θ) :=
  ⟨h1_const ν θ, fun _ _ hf hg => ⟨h1_linear hf hg, h1_product hm hf hg⟩⟩

lemma oscillation_const (A : Row d →L[ℝ] Row e) (c : ℝ) : H2b ν A θ (fun _ => c) := by
  refine ⟨1, |c|, 0, ∅, (fun _ _ => 0),
    ⟨measurable_const, zeroEnvelope ν zero_lt_one, MeasurableSet.empty, measure_empty, ?_, ?_⟩⟩
  · intro u v t ht
    simp
  · intro r hr hle u hu v t hv ht
    simp

lemma oscillation_linear {A : Row d →L[ℝ] Row e} {F G : (Row d × Row e) × Row l → ℝ}
    (hf : H2b ν A θ F) (hg : H2b ν A θ G) (a b : ℝ) :
    H2b ν A θ (fun x => a * F x + b * G x) := by
  sorry

lemma oscillation_product (hm : PolyMoments ν) {A : Row d →L[ℝ] Row e}
    {F G : (Row d × Row e) × Row l → ℝ} (hf : H2b ν A θ F) (hg : H2b ν A θ G) :
    H2b ν A θ (fun x => F x * G x) := by
  sorry

lemma oscillation_algebra (hm : PolyMoments ν) (A : Row d →L[ℝ] Row e) :
    ObservableAlgebra (H2b ν A θ) :=
  ⟨oscillation_const A, fun _ _ hf hg => ⟨oscillation_linear hf hg, oscillation_product hm hf hg⟩⟩

/-- Lemma 1.1: interpolation at real exponents and algebra closure for both envelopes. -/
theorem borel_feedback_interpolation (hm : PolyMoments ν) (A : Row d →L[ℝ] Row e) :
    (∀ r₀ D, Envelope ν r₀ D → ∀ q : ℝ, 1 ≤ q →
      Tendsto (fun r => ∫ u, (D r u) ^ q ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0)) ∧
    ObservableAlgebra (H1 ν θ) ∧ ObservableAlgebra (H2b ν A θ) :=
  ⟨fun _ _ h => envelope_rpow hm h, h1_algebra hm, oscillation_algebra hm A⟩

end TensorEngine.BorelFeedback
