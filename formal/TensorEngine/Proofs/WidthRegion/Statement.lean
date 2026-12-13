import TensorEngine.Proofs.WidthRegion.Law

open MeasureTheory ProbabilityTheory
open scoped ENNReal
open TensorEngine.Programs (stdG stdPi)

noncomputable section

namespace TensorEngine.WidthRegion

/-- A Borel function of polynomial growth. -/
def PolyBdd (f : ℝ → ℝ) : Prop := Measurable f ∧ ∃ C : ℝ, ∃ p : ℕ, ∀ t, |f t| ≤ C * (1 + |t|) ^ p

/-- The moving centre of the class-b average at ratio γ = √(a/b): E v(γ E[Z h(Z)] + √(E h(Z)²) G). -/
def centre (h v : ℝ → ℝ) (γ : ℝ) : ℝ :=
  ∫ x, v x ∂gaussianReal (γ * ∫ t, t * h t ∂gaussianReal 0 1) (∫ t, h t ^ 2 ∂gaussianReal 0 1).toNNReal

/-- Probability that the class-a average of f misses its centre E f(G) by ε. -/
def missA (a b : ℕ) (f : ℝ → ℝ) (ε : ℝ) : ℝ≥0∞ :=
  stdG (Fin a × Fin b) {ω | ε ≤ |(∑ i, f (firstUse b ω i)) / a - ∫ t, f t ∂gaussianReal 0 1|}

/-- Probability that the class-b average of v misses its moving centre by ε. -/
def missB (a b : ℕ) (h v : ℝ → ℝ) (ε : ℝ) : ℝ≥0∞ :=
  stdG (Fin a × Fin b)
    {ω | ε ≤ |(∑ j, v (secondUse h ω j)) / b - centre h v (√((a : ℝ) / b))|}

/-- The class-b miss probability in the exact conditional model: g, z iid standard. -/
lemma missB_eq {a b : ℕ} (ha : 0 < a) (hb : 0 < b) {h v : ℝ → ℝ} (hh : Measurable h) (hv : Measurable v) (ε : ℝ) :
    missB a b h v ε = ((stdPi a).prod (stdPi b))
      {p | ε ≤ |(∑ j, v (mixture h p.1 p.2 j)) / b - centre h v (√((a : ℝ) / b))|} := by
  let S : Set ((Fin a → ℝ) × (Fin b → ℝ)) :=
    {q | ε ≤ |(∑ j, v (q.2 j)) / b - centre h v (√((a : ℝ) / b))|}
  have hS : MeasurableSet S := by
    refine measurableSet_le measurable_const (continuous_abs.measurable.comp ?_)
    fun_prop
  have hmeas : Measurable (fun ω : Fin a × Fin b → ℝ => (firstUse b ω, secondUse h ω)) :=
    measurable_firstUse.prodMk (measurable_secondUse hh)
  have hmeas' : Measurable (fun p : (Fin a → ℝ) × (Fin b → ℝ) => (p.1, mixture h p.1 p.2)) := by
    unfold mixture meanProd meanSq
    fun_prop
  have h1 : ((stdG (Fin a × Fin b)).map (fun ω => (firstUse b ω, secondUse h ω))) S =
      (((stdPi a).prod (stdPi b)).map (fun p => (p.1, mixture h p.1 p.2))) S := by
    rw [two_use_law ha hb hh]
  rw [Measure.map_apply hmeas hS, Measure.map_apply hmeas' hS] at h1
  exact h1

end TensorEngine.WidthRegion
