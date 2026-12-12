/- A law of large numbers for row averages evaluated at random parameters. -/
import TensorEngine.Proofs.Programs.Rate.CvI

open MeasureTheory Filter Topology Finset
open scoped ENNReal

namespace TensorEngine.Rate

/-- A bad average requires a distant parameter, a large envelope average or a bad reference average. -/
lemma envelope_bad_subset {Ω X Θ : Type*} [SeminormedAddCommGroup Θ] {F : Θ → X → ℝ} {θ₀ : Θ}
    {D : X → ℝ} {δ d ε c : ℝ} (hdom : ∀ θ x, ‖θ - θ₀‖ ≤ δ → |F θ x - F θ₀ x| ≤ D x)
    (hd : d ≤ ε / 3) {n : ℕ} (R : Ω → Fin n → X) (θ : Ω → Θ) :
    {ω | ε ≤ |(∑ i, F (θ ω) (R ω i)) / n - c|} ⊆ {ω | δ ≤ ‖θ ω - θ₀‖} ∪
      ({ω | ε / 3 ≤ |(∑ i, D (R ω i)) / n - d|} ∪ {ω | ε / 3 ≤ |(∑ i, F θ₀ (R ω i)) / n - c|}) := by
  intro ω hω
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc hω
  obtain ⟨hθ, hD, hF⟩ := hc
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hdiff : |(∑ i, F (θ ω) (R ω i)) / n - (∑ i, F θ₀ (R ω i)) / n| ≤ (∑ i, D (R ω i)) / n := by
    rw [← sub_div, abs_div, abs_of_nonneg hn, ← sum_sub_distrib]
    exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
      (sum_le_sum fun i _ => hdom (θ ω) (R ω i) hθ.le)) hn
  have htri := abs_sub_le ((∑ i, F (θ ω) (R ω i)) / n) ((∑ i, F θ₀ (R ω i)) / n) c
  linarith only [hω, htri, hdiff, hd, (abs_lt.mp hD).2, hF]

/-- **The parametric LLN.** Near θ₀ the change of each row is dominated by Dⱼ.
    If the averages at θ₀ and of each Dⱼ converge, and the envelope limits vanish as j → ∞,
    substitution of a parameter converging to θ₀ preserves the limit. -/
theorem lln_envelope {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X Θ : Type*} [SeminormedAddCommGroup Θ] {F : Θ → X → ℝ} {θ₀ : Θ} {D : ℕ → X → ℝ}
    (hdom : ∀ (j : ℕ) θ x, ‖θ - θ₀‖ ≤ 1 / ((j : ℝ) + 1) → |F θ x - F θ₀ x| ≤ D j x)
    {d : ℕ → ℝ} (hd : Tendsto d atTop (𝓝 0)) (R : ∀ n, Ω n → Fin n → X) (θ : ∀ n, Ω n → Θ) {c : ℝ}
    (h₀ : CvI I μ (fun n ω => (∑ i, F θ₀ (R n ω i)) / n) c)
    (hD : ∀ j, CvI I μ (fun n ω => (∑ i, D j (R n ω i)) / n) (d j))
    (hθ : ∀ δ > 0, I fun n => μ n {ω | δ ≤ ‖θ n ω - θ₀‖}) :
    CvI I μ (fun n ω => (∑ i, F (θ n ω) (R n ω i)) / n) c := by
  intro ε hε
  have ht : 0 < ε / 3 := by positivity
  obtain ⟨j, hj⟩ := (hd.eventually (gt_mem_nhds ht)).exists
  have hδ : (0 : ℝ) < 1 / ((j : ℝ) + 1) := by positivity
  refine hI.mono (fun n => ?_) (hI.add (hθ _ hδ) (hI.add (hD j _ ht) (h₀ _ ht)))
  exact (measure_mono (envelope_bad_subset (hdom j) (le_of_lt hj) (R n) (θ n))).trans
    ((measure_union_le _ _).trans (add_le_add le_rfl (measure_union_le _ _)))

end TensorEngine.Rate
