import TensorEngine.Proofs.Programs.Outer.MomBdd

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterAS

open Limits (PLn)

/-- Arguments of an OuterNonlin after fixing its initial scalars. -/
abbrev Slots (k r : ℕ) := (Fin (k + k) → ℝ) × (Fin r → Fin (k + k) → ℝ)

/-- Outer kernels can read the initial scalars at every instruction. -/
structure ScalarKernels (d : ℕ) where
  order : ℕ → ℕ
  kernel : (Fin d → ℝ) → Outer.Kern order
  regular : ∀ k, ∃ (L : ℝ) (p : ℕ),
    PLn (fun x : (Fin d → ℝ) × Slots k (order k) => kernel x.1 k x.2.1 x.2.2) L p

/-- Matrix encoding used by the Gaussian concentration estimates. -/
structure ScalarProgram (M d : ℕ) extends ScalarKernels d where
  mat : ℕ → Fin M
  tr : ℕ → Bool
  scale : ℕ → ℝ

variable {M d : ℕ} (P : ScalarProgram M d)

/-- The same scalar draw is used for every read in this execution. -/
abbrev ScalarProgram.rows (K : ℕ) (c : Fin d → ℝ) :=
  Outer.exRows P.mat P.tr P.scale P.order (P.kernel c) K

/-- An empirical PL readout includes Avg of any vector by coordinate projection. -/
def ScalarProgram.avg {K : ℕ} (f : (Fin (K + K) → ℝ) → ℝ) (c : Fin d → ℝ) (n : ℕ)
    (W : Idx M n → ℝ) : ℝ := (∑ i, f (P.rows K c n W i)) / n

/-- The integration uses the ket of the program at the deterministic limiting scalars. -/
def ScalarProgram.ketAvg {K : ℕ} (f : (Fin (K + K) → ℝ) → ℝ) (c : Fin d → ℝ) : ℝ :=
  ∫ ξ, f (Outer.ket P.mat P.tr P.scale P.order (P.kernel c) K K ξ) ∂stdPi K

/-- Avg of an executed register is a coordinate test of the full row. -/
theorem avg_register {K : ℕ} (b : Fin K) (c : Fin d → ℝ) (n : ℕ) (W : Idx M n → ℝ) :
    P.avg (K := K) (fun u => u (Fin.natAdd K b)) c n W =
      (∑ i, Outer.reg P.order (P.kernel c) (Outer.exG P.mat P.tr P.scale P.order (P.kernel c) n K W) b i) / n := by
  simp only [ScalarProgram.avg, ScalarProgram.rows, Outer.exRows, Outer.row, Fin.append_right]

/-- Freezing a scalar in a cube gives common growth and PL constants at each line. -/
theorem kernel_bounds_on_cube (k : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    ∃ (A L : ℝ) (p : ℕ), 0 ≤ L ∧ ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      |P.kernel c k 0 0| ≤ A ∧
      PLn (fun x : Slots k (P.order k) => P.kernel c k x.1 x.2) L p := by
  sorry

theorem kernPL_at (c : Fin d → ℝ) : Outer.KernPL P.order (P.kernel c) := by
  intro k
  obtain ⟨_, L, p, _, h⟩ := kernel_bounds_on_cube P k (norm_nonneg c)
  exact ⟨L, p, (h c le_rfl).2⟩

end TensorEngine.Programs.OuterAS
