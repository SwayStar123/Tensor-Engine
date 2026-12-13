/- A law of large numbers for row averages evaluated at random parameters. -/
import TensorEngine.Proofs.Programs.Rate.CvI

open MeasureTheory Filter Topology Finset
open scoped ENNReal

namespace TensorEngine.Rate

/-- Rows within D of reference rows move the average by at most the average of D. -/
lemma abs_avg_sub_le_add {n : ℕ} {f g D : Fin n → ℝ} (h : ∀ i, |f i - g i| ≤ D i) (c : ℝ) :
    |(∑ i, f i) / n - c| ≤ (∑ i, D i) / n + |(∑ i, g i) / n - c| := by
  refine (abs_sub_le _ ((∑ i, g i) / n) _).trans (add_le_add_left ?_ _)
  rw [← sub_div, abs_div, abs_of_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n), ← sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => h i)) (Nat.cast_nonneg n)

/-- A bad average requires a distant parameter, a large envelope average or a bad reference average. -/
lemma envelope_bad_subset {Ω X Θ : Type*} [SeminormedAddCommGroup Θ] {F : Θ → X → ℝ} {θ₀ : Θ}
    {D : X → ℝ} {δ d ε c : ℝ} (hdom : ∀ θ x, ‖θ - θ₀‖ ≤ δ → |F θ x - F θ₀ x| ≤ D x)
    (hd : d ≤ ε / 3) {n : ℕ} (R : Ω → Fin n → X) (θ : Ω → Θ) :
    {ω | ε ≤ |(∑ i, F (θ ω) (R ω i)) / n - c|} ⊆ {ω | δ ≤ ‖θ ω - θ₀‖} ∪
      ({ω | ε / 3 ≤ |(∑ i, D (R ω i)) / n - d|} ∪ {ω | ε / 3 ≤ |(∑ i, F θ₀ (R ω i)) / n - c|}) := by
  intro ω hω
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc hω
  have h := abs_avg_sub_le_add (fun i => hdom (θ ω) (R ω i) hc.1.le) c
  linarith only [hω, h, hd, (abs_lt.mp hc.2.1).2, hc.2.2]

/-- **The parametric LLN.** Near θ₀ the change of each row is dominated by Dⱼ.
    If the averages at θ₀ and of each Dⱼ converge, and the envelope limits vanish as j → ∞,
    substitution of a parameter converging to θ₀ preserves the limit. -/
theorem lln_envelope {ι : Type*} {I : (ι → ℝ≥0∞) → Prop} (hI : RateClosed I)
    {Ω : ι → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X Θ : Type*} [SeminormedAddCommGroup Θ] {F : Θ → X → ℝ} {θ₀ : Θ} {D : ℕ → X → ℝ}
    (hdom : ∀ (j : ℕ) θ x, ‖θ - θ₀‖ ≤ 1 / ((j : ℝ) + 1) → |F θ x - F θ₀ x| ≤ D j x)
    {d : ℕ → ℝ} (hd : Tendsto d atTop (𝓝 0)) {N : ι → ℕ} (R : ∀ n, Ω n → Fin (N n) → X) (θ : ∀ n, Ω n → Θ) {c : ℝ}
    (h₀ : CvI I μ (fun n ω => (∑ i, F θ₀ (R n ω i)) / N n) c)
    (hD : ∀ j, CvI I μ (fun n ω => (∑ i, D j (R n ω i)) / N n) (d j))
    (hθ : ∀ δ > 0, I fun n => μ n {ω | δ ≤ ‖θ n ω - θ₀‖}) :
    CvI I μ (fun n ω => (∑ i, F (θ n ω) (R n ω i)) / N n) c := by
  refine .of_approx hI fun ε hε => ?_
  obtain ⟨j, hj⟩ := (hd.eventually (gt_mem_nhds hε)).exists
  refine ⟨_, _, d j + 0, hθ (1 / ((j : ℝ) + 1)) (by positivity), (hD j).add hI h₀.abs_sub, by simpa using hj,
    fun n ω hω => abs_avg_sub_le_add (fun i => hdom j _ _ (not_le.1 hω).le) c⟩

end TensorEngine.Rate
