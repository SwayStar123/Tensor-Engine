import TensorEngine.Proofs.Programs.Resampling.ClassARegularity
import TensorEngine.Proofs.Programs.Resampling.ExternalOsc

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open NonSmooth Finset

/-- TP III parameter control and regularity at the limit parameter imply joint local regularity and polynomial row growth. -/
theorem localRegAt_of_paramControl {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    {m₀ : Fin a → ℝ} {z : (Fin a → ℝ) → Fin a → ℝ}
    (hm : Measurable (Function.uncurry f)) (hctrl : ParamControl f m₀)
    (hF : RegAt (f m₀) z) : LocalRegAt f m₀ z := by
  obtain ⟨g, C, q, hg0, hg, hC, hdom⟩ := hctrl
  obtain ⟨⟨B, r, hB, hbound⟩, hcont⟩ := hF
  refine ⟨hm, ?_, ?_⟩
  · have happ : Continuous fun p : (Fin a → ℝ) × (Fin a → ℝ) => Fin.append p.1 p.2 := by
      refine continuous_pi fun i => Fin.addCases (fun b => ?_) (fun c => ?_) i
      · simpa only [Function.comp_def, Fin.append_left] using (continuous_apply b).comp continuous_fst
      · simpa only [Function.comp_def, Fin.append_right] using (continuous_apply c).comp continuous_snd
    filter_upwards [hcont] with ξ hξ
    have hs := continuousAt_stacked_of_paramCtrl hg0 hg
      (fun u => show |C * (1 + ‖u‖)^q| ≤ C * (1 + ‖u‖)^q by rw [abs_of_nonneg (by positivity)])
      hdom hξ
    have heq : (stacked f ∘ fun p : (Fin a → ℝ) × (Fin a → ℝ) => Fin.append p.1 p.2)
        = Function.uncurry f := by
      funext p
      exact stacked_append f p.1 p.2
    rw [← heq]
    exact hs.comp (x := (m₀, z ξ)) happ.continuousAt
  · have hgsmall : ∀ᶠ m in 𝓝 m₀, |g m| < 1 := by
      exact hg.abs.eventually_lt continuousAt_const (by simp [hg0])
    obtain ⟨δ, hδ, hball⟩ := Metric.eventually_nhds_iff.1 (hdom.and hgsmall)
    refine ⟨δ / 2, by positivity, C + B, max q r, by positivity, ?_⟩
    intro m u hu
    have hnear : dist m m₀ < δ := by rw [dist_eq_norm]; linarith
    obtain ⟨hd, hs⟩ := hball hnear
    have hg1 : g m ≤ 1 := (le_abs_self _).trans hs.le
    have hdiff := (hd u).trans (mul_le_of_le_one_left (by positivity) hg1)
    calc
      |f m u| ≤ |f m u - f m₀ u| + |f m₀ u| := by
        simpa only [sub_add_cancel] using abs_add_le (f m u - f m₀ u) (f m₀ u)
      _ ≤ C * (1 + ‖u‖)^q + B * (1 + ‖u‖)^r := add_le_add hdiff (hbound u)
      _ ≤ (C + B) * (1 + ‖u‖)^(max q r) := by
        rw [add_mul]
        exact add_le_add (bnd_mono u hC le_rfl (le_max_left _ _))
          (bnd_mono u hB le_rfl (le_max_right _ _))

end TensorEngine.Programs.GenX.ParamControlled
