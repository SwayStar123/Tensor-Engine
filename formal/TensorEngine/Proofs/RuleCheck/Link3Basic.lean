/- The part of `Proofs/RuleCheck/Link3.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal
import TensorEngine.Proofs.RuleCheck.ForwardBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

section Semantics

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- The quantity of a random tensor: its expected mean square, along the ray. -/
noncomputable def EQ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) :
    ℝ → ℝ :=
  fun N => ∫ ω, Ops.meanSquare (n N) (X N ω)

/-- The tensor's mean square is integrable at every N (its quantity is a real expectation). -/
def MsInt (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) : Prop :=
  ∀ N, Integrable (fun ω => Ops.meanSquare (n N) (X N ω))

theorem EQ_nonneg (n : ℝ → ℕ) (X : ∀ N, Ω N → Fin (n N) → ℝ) : Nonneg (EQ Ω n X) :=
  fun _ _ => integral_nonneg fun _ => Ops.meanSquare_nonneg _ _

/-- Integrating a pointwise bound: only the bound needs to be integrable. -/
theorem E_le {α : Type} [MeasureSpace α] {f g : α → ℝ} (hf : ∀ ω, 0 ≤ f ω) (hg : Integrable g)
    (h : ∀ ω, f ω ≤ g ω) : ∫ ω, f ω ≤ ∫ ω, g ω :=
  integral_mono_of_nonneg (ae_of_all _ hf) hg (ae_of_all _ h)

/-- A pointwise bound ms(F) ≤ K (ms X + ms Y) gives E ms(F) ≤ K (E ms X + E ms Y). -/
theorem EQ_le_two {n m : ℝ → ℕ} (F : ∀ N, Ω N → Fin (m N) → ℝ) (X Y : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) (hY : MsInt Ω n Y) (K : ℝ) (hK : 0 ≤ K)
    (N : ℝ) (h : ∀ ω, Ops.meanSquare (m N) (F N ω) ≤ K * (Ops.meanSquare (n N) (X N ω) + Ops.meanSquare (n N) (Y N ω))) :
    EQ Ω m F N ≤ K * (EQ Ω n X N + EQ Ω n Y N) := by
  unfold EQ
  rw [← integral_add (hX N) (hY N), ← integral_const_mul]
  exact E_le (fun _ => Ops.meanSquare_nonneg _ _) (((hX N).add (hY N)).const_mul K) h

/-- A pointwise bound ms(F) ≤ K ms X gives E ms(F) ≤ K E ms X. -/
theorem EQ_le_one {n m : ℝ → ℕ} (F : ∀ N, Ω N → Fin (m N) → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ)
    (hX : MsInt Ω n X) (K : ℝ) (N : ℝ)
    (h : ∀ ω, Ops.meanSquare (m N) (F N ω) ≤ K * Ops.meanSquare (n N) (X N ω)) : EQ Ω m F N ≤ K * EQ Ω n X N := by
  unfold EQ
  rw [← integral_const_mul]
  exact E_le (fun _ => Ops.meanSquare_nonneg _ _) ((hX N).const_mul K) h

/-- A pointwise identity ms(F) = c ms X gives E ms(F) = c E ms X (no integrability needed). -/
theorem EQ_eq_mul {n m : ℝ → ℕ} (F : ∀ N, Ω N → Fin (m N) → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (c : ℝ → ℝ)
    (N : ℝ) (h : ∀ ω, Ops.meanSquare (m N) (F N ω) = c N * Ops.meanSquare (n N) (X N ω)) :
    EQ Ω m F N = c N * EQ Ω n X N := by
  unfold EQ
  rw [← integral_const_mul]
  exact integral_congr_ae (ae_of_all _ h)

/-- A pointwise bound ms(F) ≤ c (a constant) gives E ms(F) ≤ c on a probability space. -/
theorem EQ_le_const [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {m : ℝ → ℕ}
    (F : ∀ N, Ω N → Fin (m N) → ℝ) (c : ℝ) (N : ℝ) (h : ∀ ω, Ops.meanSquare (m N) (F N ω) ≤ c) :
    EQ Ω m F N ≤ c := by
  unfold EQ
  calc ∫ ω, Ops.meanSquare (m N) (F N ω) ≤ ∫ _ : Ω N, c :=
        E_le (fun _ => Ops.meanSquare_nonneg _ _) (integrable_const c) h
    _ = c := by simp

end Semantics

/-! Sizes: a count n : ℝ → ℕ is an integer for every N, so it is of order N^e only up to constants
    (`SizeTheta`: c1 N^e ≤ n(N) ≤ c2 N^e), never an exact power. The per-op theorems read a size as the exact real
    power N^e; the ratio ρ(N) = n(N) / N^e (between two positive constants, `sizeRatio`) is absorbed into the
    quantity multiplying the count, or the bound that points the right way is used. -/

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- The mean square of a constant vector is at most the constant's square. -/
theorem meanSquare_const_le (n : ℕ) (c : ℝ) : Ops.meanSquare n (fun _ : Fin n => c) ≤ c ^ 2 := by
  rw [Ops.meanSquare_eq]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rcases Nat.eq_zero_or_pos n with h0 | h0
  · simp [h0]; positivity
  · rw [mul_div_assoc, mul_comm, div_mul_cancel₀ _ (by exact_mod_cast h0.ne')]

/-- A pointwise bound ms(F) ≤ K (ms X + c) gives E ms(F) ≤ K (E ms X + c) on a probability space. -/
theorem EQ_le_add_const [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {n m : ℝ → ℕ}
    (F : ∀ N, Ω N → Fin (m N) → ℝ) (X : ∀ N, Ω N → Fin (n N) → ℝ) (hX : MsInt Ω n X) (K c : ℝ) (hK : 0 ≤ K)
    (N : ℝ) (h : ∀ ω, Ops.meanSquare (m N) (F N ω) ≤ K * (Ops.meanSquare (n N) (X N ω) + c)) :
    EQ Ω m F N ≤ K * (EQ Ω n X N + c) := by
  unfold EQ
  have hc : ∫ _ : Ω N, c = c := by simp
  rw [← hc, ← integral_add (hX N) (integrable_const c), ← integral_const_mul]
  exact E_le (fun _ => Ops.meanSquare_nonneg _ _) (((hX N).add (integrable_const c)).const_mul K) h

/-- The bound R = Σ|x_i| on the entries (a claim's hypothesis "every |x_i| ≤ R" holds with it). -/
theorem abs_le_sum_abs {n : ℕ} (x : Fin n → ℝ) (i : Fin n) : |x i| ≤ ∑ j, |x j| :=
  Finset.single_le_sum (f := fun j => |x j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ i)

end TensorEngine.Rules
