import TensorEngine.Proofs.Programs.Outer.Master
import TensorEngine.Proofs.Programs.OuterRate.Complete

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

abbrev Rows (n k : ℕ) := Fin n → Fin k → ℝ
abbrev Input (M d n : ℕ) := (Idx M n → ℝ) × (Fin d → ℝ)

/-- An Outer program whose kernels can also read the finite tuple of initial scalars. -/
structure ScalarProgram (M d : ℕ) where
  mat : ℕ → Fin M
  tr : ℕ → Bool
  σ : ℕ → ℝ
  order : ℕ → ℕ
  kernel : (Fin d → ℝ) → Outer.Kern order
  kernel_pl : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PLn
    (fun q : (Fin d → ℝ) × ((Fin (k + k) → ℝ) × Rows (order k) (k + k)) =>
      kernel q.1 k q.2.1 q.2.2) L p

variable {M d : ℕ} (P : ScalarProgram M d)

/-- The Gaussian matrix marginal leaves the joint law of the initial scalars unrestricted. -/
def GaussianInputs (μ : ∀ n, Measure (Input M d n)) : Prop :=
  ∀ n, (μ n).map Prod.fst = matsLaw M n

abbrev ScalarProgram.executedRows (k n : ℕ) (x : Input M d n) :=
  Outer.exRows P.mat P.tr P.σ P.order (P.kernel x.2) k n x.1

abbrev ScalarProgram.shadowRows (K k n : ℕ) (x : Input M d n) :=
  Outer.frRows P.mat P.tr P.σ P.order (P.kernel 0) K k n x.1

abbrev ScalarProgram.ketRow (K k : ℕ) :=
  Outer.ket P.mat P.tr P.σ P.order (P.kernel 0) K k

/-- One array of innovations drives every prefix of the same joint ket trace. -/
def ScalarProgram.ketPrefix {K k n : ℕ} (hk : k ≤ K) (E : Rows n K) : Rows n (k + k) :=
  fun i => P.ketRow K k (fun j => E i (Fin.castLE hk j))

abbrev CoupledInput (M d K n : ℕ) := Input M d n × Rows n K

/-- Both marginals of a coupling of the original input and a Gaussian innovation array. -/
structure DriverCoupling {K : ℕ} (μ : ∀ n, Measure (Input M d n))
    (γ : ∀ n, Measure (CoupledInput M d K n)) : Prop where
  input : ∀ n, (γ n).map Prod.fst = μ n
  driver : ∀ n, (γ n).map Prod.snd = Limits.weightLaw n K

/-- Fixing the initial scalar tuple at its ket value gives the repo's frozen-program hypothesis. -/
theorem ScalarProgram.zeroKernPL : Outer.KernPL P.order (P.kernel 0) := by
  intro k
  obtain ⟨L, p, h⟩ := P.kernel_pl k
  refine ⟨L, p, fun x y => ?_⟩
  have hn (v : (Fin (k + k) → ℝ) × Rows (P.order k) (k + k)) :
      ‖((0 : Fin d → ℝ), v)‖ = ‖v‖ := by
    rw [Prod.norm_def, norm_zero, max_eq_right (norm_nonneg v)]
  have hd : ((0 : Fin d → ℝ), x) - (0, y) = (0, x - y) := Prod.ext (sub_self _) rfl
  simpa only [hd, hn] using h (0, x) (0, y)

/-- Keep the scalar argument measurable while descending through earlier registers. -/
theorem ScalarProgram.measurable_scalar_reg (a b n : ℕ) :
    Measurable (fun v : (Fin d → ℝ) × Rows n a => Outer.reg P.order (P.kernel v.1) v.2 b) := by
  sorry

/-- Joint measurability also covers scalar inputs dependent on the matrices. -/
theorem ScalarProgram.measurable_executedRows (k n : ℕ) : Measurable (P.executedRows k n) := by
  sorry

end TensorEngine.Programs.OuterRate
