/- Uniform vector and scalar moment tables for jointly pseudo-Lipschitz feedback on balanced profiles. -/
import TensorEngine.Proofs.Programs.ClipMom.FeedbackDefect

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom.FeedbackCase

open VardimReal

variable {C : Type} [DecidableEq C] {T J p : ℕ} {L B R : ℝ}

local notation "Case" => FeedbackCase C T J p L B R

/-- Integrating the scalar growth estimate uses only the preceding vector table. -/
theorem scalar_table {M : ℕ → ℕ → ℝ} {k : ℕ} (hk : k < T)
    (hM : PrefixBounds (fun z : Case => specRun z.spec z.width) k M) (q : ℕ) :
    ∃ B' : ℝ, ∀ z : Case, ∫⁻ W, ENNReal.ofReal (|outMoment z.spec z.width W k| ^ q) ∂law z.spec z.width ≤
      ENNReal.ofReal B' := by
  obtain ⟨A, m, hA, hs⟩ := scalar_growth (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R) q
  -- Taking absolute values gives a nonnegative majorant even for signed table entries.
  refine ⟨A * (1 + ∑ b : Fin k, |M b m|), fun z => ?_⟩
  refine (lintegral_mono fun W => ENNReal.ofReal_le_ofReal (hs z k hk W)).trans (lintegral_ofReal_mul_le hA ?_)
  have hmeas (b : Fin k) : Measurable fun W => empMoment z.spec z.width W b m :=
    measurable_empMoment_of z.width (fun _ hj => z.regular.continuous_input hj)
      (fun _ hj => z.regular.continuous_moment hj) (b.isLt.trans hk) m
  -- Expand the nonnegative budget so each integral matches an entry of the prefix table.
  have hsplit (W : WIdx z.spec z.width → ℝ) : ENNReal.ofReal (z.vectorBudget W k m) =
      1 + ∑ b : Fin k, ENNReal.ofReal (empMoment z.spec z.width W b m) := by
    rw [vectorBudget, ENNReal.ofReal_add zero_le_one (sum_nonneg fun (b : Fin k) _ => empMoment_nonneg z.width W b m),
      ENNReal.ofReal_one, ENNReal.ofReal_sum_of_nonneg fun (b : Fin k) _ => empMoment_nonneg z.width W b m]
  simp_rw [hsplit]
  rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
    lintegral_finsetSum univ fun b _ => (hmeas b).ennreal_ofReal,
    ENNReal.ofReal_add zero_le_one (sum_nonneg fun (b : Fin k) _ => abs_nonneg (M b m)), ENNReal.ofReal_one,
    ENNReal.ofReal_sum_of_nonneg fun (b : Fin k) _ => abs_nonneg (M b m)]
  exact add_le_add (le_refl (1 : ℝ≥0∞)) (sum_le_sum fun (b : Fin k) _ =>
    (hM z b b.isLt m).trans (ENNReal.ofReal_le_ofReal (le_abs_self _)))

/-- The moment tables combine the profile column table (`profile_moment_tables`) with the scalar growth bound. -/
theorem moment_tables :
    ∃ Mv Ms : ℕ → ℕ → ℝ, ∀ (z : Case) k, k < T → ∀ q : ℕ,
      (∫⁻ W, ENNReal.ofReal (empMoment z.spec z.width W k q) ∂law z.spec z.width ≤ ENNReal.ofReal (Mv k q)) ∧
      ∫⁻ W, ENNReal.ofReal (|outMoment z.spec z.width W k| ^ q) ∂law z.spec z.width ≤ ENNReal.ofReal (Ms k q) := by
  obtain ⟨Λ, d, D, m, hc⟩ := clipping (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  choose! Mv hv using profile_moment_tables (fun z : Case => z.balanced) (fun z => z.matrices) hc
  have hs (k : ℕ) (hk : k < T) (q : ℕ) := scalar_table (C := C) (J := J) (p := p) (L := L) (B := B) (R := R)
    hk (M := Mv) (fun z b hb r => hv b (hb.trans hk) r z) q
  choose! Ms hMs using hs
  exact ⟨Mv, Ms, fun z k hk q => ⟨hv k hk q z, hMs k hk q z⟩⟩

#print axioms moment_tables

end TensorEngine.Programs.ClipMom.FeedbackCase
