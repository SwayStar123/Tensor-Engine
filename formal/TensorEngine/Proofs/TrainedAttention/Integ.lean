/- Truncated expectations: integrating a pointwise bound that holds on an event E (the trained theorems' operator-norm
   event). Only the bounding functions need to be integrable. -/
import TensorEngine.MathSubset
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.Typeclasses.Probability

open MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

variable {α : Type*} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)]

theorem integral_indicator_const_le (E : Set α) (hE : MeasurableSet E) (b : ℝ) (hb : 0 ≤ b) :
    (∫ ω, E.indicator (fun _ => b) ω) ≤ b := by
  rw [integral_indicator_const b hE]
  have h1 : (volume : Measure α).real E ≤ 1 := measureReal_le_one
  simp only [smul_eq_mul]
  nlinarith [measureReal_nonneg (μ := (volume : Measure α)) (s := E)]

/-- **A pointwise bound on E, integrated**: f ≤ a1 g1 + a2 g2 + b on E (f ≥ 0, a1, a2, b ≥ 0, the truncations of g1,
    g2 integrable) gives E[1_E f] ≤ a1 E[1_E g1] + a2 E[1_E g2] + b. -/
theorem tE_le2 (E : Set α) (hE : MeasurableSet E) (f g1 g2 : α → ℝ) (a1 a2 b : ℝ) (ha1 : 0 ≤ a1) (ha2 : 0 ≤ a2)
    (hb : 0 ≤ b) (hf0 : ∀ ω, 0 ≤ f ω) (hg1 : Integrable (E.indicator g1)) (hg2 : Integrable (E.indicator g2))
    (h : ∀ ω ∈ E, f ω ≤ a1 * g1 ω + a2 * g2 ω + b) :
    (∫ ω, E.indicator f ω) ≤ a1 * (∫ ω, E.indicator g1 ω) + a2 * (∫ ω, E.indicator g2 ω) + b := by
  have hA : Integrable (fun ω => a1 * E.indicator g1 ω + a2 * E.indicator g2 ω) :=
    (hg1.const_mul a1).add (hg2.const_mul a2)
  have hB : Integrable (fun ω => E.indicator (fun _ => b) ω) := (integrable_const b).indicator hE
  have hI : Integrable (fun ω => a1 * E.indicator g1 ω + a2 * E.indicator g2 ω + E.indicator (fun _ => b) ω) :=
    hA.add hB
  have hpt : ∀ ω, E.indicator f ω ≤ a1 * E.indicator g1 ω + a2 * E.indicator g2 ω + E.indicator (fun _ => b) ω := by
    intro ω
    by_cases hω : ω ∈ E
    · simp only [Set.indicator_of_mem hω]
      exact h ω hω
    · simp only [Set.indicator_of_notMem hω, mul_zero, add_zero, le_refl]
  have h1 := integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun ω _ => hf0 ω) ω) hI
    (ae_of_all _ hpt)
  have e1 : (∫ ω, (a1 * E.indicator g1 ω + a2 * E.indicator g2 ω + E.indicator (fun _ => b) ω))
      = (∫ ω, (a1 * E.indicator g1 ω + a2 * E.indicator g2 ω)) + ∫ ω, E.indicator (fun _ => b) ω :=
    integral_add hA hB
  have e2 : (∫ ω, (a1 * E.indicator g1 ω + a2 * E.indicator g2 ω))
      = a1 * (∫ ω, E.indicator g1 ω) + a2 * (∫ ω, E.indicator g2 ω) := by
    rw [integral_add (hg1.const_mul a1) (hg2.const_mul a2), integral_const_mul, integral_const_mul]
  have h2 := integral_indicator_const_le E hE b hb
  linarith

/-- One bounding function. -/
theorem tE_le1 (E : Set α) (hE : MeasurableSet E) (f g : α → ℝ) (a b : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hf0 : ∀ ω, 0 ≤ f ω) (hg : Integrable (E.indicator g)) (h : ∀ ω ∈ E, f ω ≤ a * g ω + b) :
    (∫ ω, E.indicator f ω) ≤ a * (∫ ω, E.indicator g ω) + b := by
  have := tE_le2 E hE f g g a 0 b ha le_rfl hb hf0 hg hg
    (fun ω hω => by simpa only [zero_mul, add_zero] using h ω hω)
  linarith

/-- A constant bound. -/
theorem tE_le0 (E : Set α) (hE : MeasurableSet E) (f : α → ℝ) (b : ℝ) (hb : 0 ≤ b) (hf0 : ∀ ω, 0 ≤ f ω)
    (h : ∀ ω ∈ E, f ω ≤ b) : (∫ ω, E.indicator f ω) ≤ b := by
  have hg : Integrable (E.indicator (fun _ => (0 : ℝ))) := by
    change Integrable (E.indicator (0 : α → ℝ))
    rw [Set.indicator_zero']
    exact integrable_zero α ℝ volume
  have := tE_le1 E hE f (fun _ => 0) 0 b le_rfl hb hf0 hg
    (fun ω hω => by simpa only [zero_mul, zero_add] using h ω hω)
  linarith

/-- The relative-or-saturated reading, integrated: f ≤ γ min(a g, c) + m on E gives
    E[1_E f] ≤ γ min(a E[1_E g], c) + m. -/
theorem tE_le_min (E : Set α) (hE : MeasurableSet E) (f g : α → ℝ) (γ a c m : ℝ) (hγ : 0 ≤ γ) (ha : 0 ≤ a)
    (hc : 0 ≤ c) (hm : 0 ≤ m) (hf0 : ∀ ω, 0 ≤ f ω) (hg : Integrable (E.indicator g))
    (h : ∀ ω ∈ E, f ω ≤ γ * min (a * g ω) c + m) :
    (∫ ω, E.indicator f ω) ≤ γ * min (a * ∫ ω, E.indicator g ω) c + m := by
  have h1 := tE_le1 E hE f g (γ * a) m (mul_nonneg hγ ha) hm hf0 hg (fun ω hω => by
    have := h ω hω
    have : γ * min (a * g ω) c ≤ γ * (a * g ω) := mul_le_mul_of_nonneg_left (min_le_left _ _) hγ
    linarith)
  have h2 := tE_le0 E hE f (γ * c + m) (by positivity) hf0 (fun ω hω => by
    have := h ω hω
    have : γ * min (a * g ω) c ≤ γ * c := mul_le_mul_of_nonneg_left (min_le_right _ _) hγ
    linarith)
  have e : γ * a * (∫ ω, E.indicator g ω) = γ * (a * ∫ ω, E.indicator g ω) := by ring
  rw [e] at h1
  rcases le_total (a * ∫ ω, E.indicator g ω) c with hle | hle
  · rw [min_eq_left hle]; linarith
  · rw [min_eq_right hle]; linarith

omit [IsProbabilityMeasure (volume : Measure α)] in
theorem tE_nonneg (E : Set α) (f : α → ℝ) (hf0 : ∀ ω, 0 ≤ f ω) : 0 ≤ ∫ ω, E.indicator f ω :=
  integral_nonneg fun ω => Set.indicator_nonneg (fun ω _ => hf0 ω) ω

end TensorEngine.Rules.TrainedAttn
