/- A law of large numbers for row averages evaluated at random parameters. -/
import TensorEngine.Proofs.Programs.Rate.CvI

open MeasureTheory Filter Topology Finset
open scoped ENNReal

namespace TensorEngine.Rate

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
  obtain ⟨j, hj⟩ := (hd.eventually (gt_mem_nhds (by linarith : (0 : ℝ) < ε / 4))).exists
  have hδ : (0 : ℝ) < 1 / ((j : ℝ) + 1) := by positivity
  set E1 : ∀ n, Set (Ω n) := fun n => {E | 1 / ((j : ℝ) + 1) ≤ ‖θ n E - θ₀‖}
  set E2 : ∀ n, Set (Ω n) := fun n => {E | ε / 4 ≤ |(∑ i, D j (R n E i)) / n - d j|}
  set E3 : ∀ n, Set (Ω n) := fun n => {E | ε / 2 ≤ |(∑ i, F θ₀ (R n E i)) / n - c|}
  have hsub : ∀ n, {E : Ω n | ε ≤ |(∑ i, F (θ n E) (R n E i)) / n - c|} ⊆ E1 n ∪ E2 n ∪ E3 n := by
    intro n E hE
    by_contra hcon
    simp only [Set.mem_union, not_or, E1, E2, E3, Set.mem_ofPred_eq, not_le] at hcon
    obtain ⟨⟨h1, h2⟩, h3⟩ := hcon
    simp only [Set.mem_ofPred_eq] at hE
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hdiff : |(∑ i, F (θ n E) (R n E i)) / n - (∑ i, F θ₀ (R n E i)) / n| ≤ (∑ i, D j (R n E i)) / n := by
      rw [← sub_div, abs_div, abs_of_nonneg hn, ← sum_sub_distrib]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
        (sum_le_sum fun i _ => hdom j (θ n E) (R n E i) h1.le)) hn
    have hDavg : (∑ i, D j (R n E i)) / n < d j + ε / 4 := by
      have := (abs_lt.mp h2).2
      linarith
    have := abs_sub_le ((∑ i, F (θ n E) (R n E i)) / n) ((∑ i, F θ₀ (R n E i)) / n) c
    linarith
  refine hI.mono (fun n => ?_) (hI.add (hI.add (hθ _ hδ) (hD j (ε / 4) (by linarith))) (h₀ _ (half_pos hε)))
  exact (measure_mono (μ := μ n) (hsub n)).trans ((measure_union_le _ _).trans
    (add_le_add (measure_union_le _ _) le_rfl))

end TensorEngine.Rate
