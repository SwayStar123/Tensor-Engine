/- Controlled functions (gap G5a, for `netsor_controlled_master_rate`).

   f is controlled if |f(u)| ≤ A e^{B‖u‖^β} for some A, B and 0 < β < 2 (TP1's controlled class with exponent
   2 − ε, 0 < ε < 2). A bound at β₀ gives one at every β ∈ [β₀, 2) (r^β₀ ≤ 1 + r^β, `Controlled.exists_bound`), so
   controlled functions contain the constants, ‖u‖ and e^{D‖u‖^β} and are closed under sums and products ((6.1)). -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Real

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- |f(u)| ≤ A e^{B‖u‖^β} with 0 < β < 2. -/
def Controlled {k : ℕ} (f : (Fin k → ℝ) → ℝ) : Prop :=
  ∃ A B β : ℝ, 0 < β ∧ β < 2 ∧ ∀ u, |f u| ≤ A * exp (B * ‖u‖ ^ β)

/-- r^β₀ ≤ 1 + r^β for r ≥ 0 and 0 ≤ β₀ ≤ β. -/
lemma rpow_le_one_add_rpow {r β₀ β : ℝ} (hr : 0 ≤ r) (h0 : 0 ≤ β₀) (h : β₀ ≤ β) : r ^ β₀ ≤ 1 + r ^ β := by
  rcases le_total r 1 with h1 | h1
  · linarith [rpow_le_one hr h1 h0, rpow_nonneg hr β]
  · linarith [rpow_le_rpow_of_exponent_le h1 h]

variable {k : ℕ} {f g : (Fin k → ℝ) → ℝ}

/-- A controlled bound with A, B ≥ 0 at every β ∈ [β₀, 2). -/
lemma Controlled.exists_bound (hf : Controlled f) : ∃ β₀ : ℝ, 0 < β₀ ∧ β₀ < 2 ∧
    ∀ β, β₀ ≤ β → ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧ ∀ u, |f u| ≤ A * exp (B * ‖u‖ ^ β) := by
  obtain ⟨A, B, β₀, h0, h2, h⟩ := hf
  have hA : 0 ≤ A := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (h 0)) (exp_pos _)
  refine ⟨β₀, h0, h2, fun β hβ => ⟨A * exp (max B 0), max B 0, by positivity, le_max_right _ _, fun u => ?_⟩⟩
  have hr := rpow_le_one_add_rpow (norm_nonneg u) h0.le hβ
  refine (h u).trans ?_
  rw [mul_assoc, ← exp_add]
  gcongr
  nlinarith [mul_le_mul_of_nonneg_left hr (le_max_right B 0), le_max_left B 0, rpow_nonneg (norm_nonneg u) β₀]

lemma Controlled.of_abs_le (hg : Controlled g) (h : ∀ u, |f u| ≤ |g u|) : Controlled f := by
  obtain ⟨A, B, β, h0, h2, hb⟩ := hg
  exact ⟨A, B, β, h0, h2, fun u => (h u).trans (hb u)⟩

lemma controlled_const (c : ℝ) : Controlled fun _ : Fin k → ℝ => c :=
  ⟨|c|, 0, 1, one_pos, one_lt_two, fun u => by simp⟩

lemma controlled_norm : Controlled fun u : Fin k → ℝ => ‖u‖ :=
  ⟨1, 1, 1, one_pos, one_lt_two, fun u => by
    rw [abs_norm, rpow_one, one_mul, one_mul]
    linarith [add_one_le_exp ‖u‖]⟩

lemma controlled_exp (D : ℝ) {β : ℝ} (h0 : 0 < β) (h2 : β < 2) : Controlled fun u : Fin k → ℝ => exp (D * ‖u‖ ^ β) :=
  ⟨1, D, β, h0, h2, fun u => by rw [abs_of_pos (exp_pos _), one_mul]⟩

/-- Two controlled bounds at a common exponent. -/
lemma Controlled.exists_bound₂ (hf : Controlled f) (hg : Controlled g) :
    ∃ β : ℝ, 0 < β ∧ β < 2 ∧ ∃ A B A' B' : ℝ, 0 ≤ A ∧ 0 ≤ B ∧ 0 ≤ A' ∧ 0 ≤ B' ∧
      ∀ u, |f u| ≤ A * exp (B * ‖u‖ ^ β) ∧ |g u| ≤ A' * exp (B' * ‖u‖ ^ β) := by
  obtain ⟨β₁, h1, h1', hb₁⟩ := hf.exists_bound
  obtain ⟨β₂, h2, h2', hb₂⟩ := hg.exists_bound
  obtain ⟨A, B, hA, hB, hf⟩ := hb₁ (max β₁ β₂) (le_max_left _ _)
  obtain ⟨A', B', hA', hB', hg⟩ := hb₂ (max β₁ β₂) (le_max_right _ _)
  exact ⟨max β₁ β₂, lt_max_of_lt_left h1, max_lt h1' h2', A, B, A', B', hA, hB, hA', hB', fun u => ⟨hf u, hg u⟩⟩

lemma Controlled.add (hf : Controlled f) (hg : Controlled g) : Controlled fun u => f u + g u := by
  obtain ⟨β, h0, h2, A, B, A', B', hA, hB, hA', hB', h⟩ := hf.exists_bound₂ hg
  refine ⟨A + A', B + B', β, h0, h2, fun u => (abs_add_le _ _).trans ?_⟩
  have hr := rpow_nonneg (norm_nonneg u) β
  have e1 : exp (B * ‖u‖ ^ β) ≤ exp ((B + B') * ‖u‖ ^ β) := exp_le_exp.2 (by nlinarith)
  have e2 : exp (B' * ‖u‖ ^ β) ≤ exp ((B + B') * ‖u‖ ^ β) := exp_le_exp.2 (by nlinarith)
  nlinarith [(h u).1, (h u).2, mul_le_mul_of_nonneg_left e1 hA, mul_le_mul_of_nonneg_left e2 hA']

lemma Controlled.mul (hf : Controlled f) (hg : Controlled g) : Controlled fun u => f u * g u := by
  obtain ⟨β, h0, h2, A, B, A', B', hA, hB, hA', hB', h⟩ := hf.exists_bound₂ hg
  refine ⟨A * A', B + B', β, h0, h2, fun u => ?_⟩
  rw [abs_mul, add_mul, exp_add, mul_mul_mul_comm]
  exact mul_le_mul (h u).1 (h u).2 (abs_nonneg _) (by positivity)

/-- f ∘ r is controlled for a controlled f and ‖r(u)‖ ≤ ‖u‖. -/
lemma Controlled.comp {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : Controlled f) (r : (Fin k → ℝ) → Fin m → ℝ)
    (hr : ∀ u, ‖r u‖ ≤ ‖u‖) : Controlled fun u => f (r u) := by
  obtain ⟨β, h0, h2, hb⟩ := hf.exists_bound
  obtain ⟨A, B, hA, hB, h⟩ := hb β le_rfl
  exact ⟨A, B, β, h0, h2, fun u => (h (r u)).trans (by
    gcongr
    exact hr u)⟩

end TensorEngine.Programs.Measurable
