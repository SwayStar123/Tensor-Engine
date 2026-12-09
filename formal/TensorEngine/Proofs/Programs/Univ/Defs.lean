/- Universality of the Tensor Programs master theorem beyond Gaussian initialization (task 41): definitions.
   Literature: `docs/papers/nongaussian_tp.md`.

   Width n, M square n × n matrices whose entries are drawn from a law on ℝ (mean 0, variance 1), used with the
   factor 1/√n exactly as in the Gaussian theorems (`gvarsT`, `gvarsR`). The Gaussian law is `iidLaw (gaussianReal 0
   1) = matsLaw` (by rfl). -/
import Mathlib.Probability.Moments.SubGaussian
import TensorEngine.Proofs.Programs.General.Defs
import TensorEngine.Proofs.Programs.Transpose.Defs

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ}

/-- Independent entries, entry e ~ ν e (the hybrid laws of a Lindeberg swap). -/
def prodLaw {n : ℕ} (ν : Idx M n → Measure ℝ) : Measure (Idx M n → ℝ) := Measure.pi ν

/-- M independent n × n matrices with iid entries ~ μ. -/
def iidLaw (μ : Measure ℝ) (M n : ℕ) : Measure (Idx M n → ℝ) := Measure.pi fun _ => μ

instance {n : ℕ} {ν : Idx M n → Measure ℝ} [∀ e, IsProbabilityMeasure (ν e)] : IsProbabilityMeasure (prodLaw ν) := by
  unfold prodLaw
  infer_instance

instance (μ : Measure ℝ) [IsProbabilityMeasure μ] (M n : ℕ) : IsProbabilityMeasure (iidLaw μ M n) := by
  unfold iidLaw
  infer_instance

/-- A standardised entry law: probability, mean 0, variance 1 (the Gaussian's first two moments). -/
structure Std (μ : Measure ℝ) : Prop where
  prob : IsProbabilityMeasure μ
  int : Integrable (fun x => x ^ 2) μ
  mean : ∫ x, x ∂μ = 0
  var : ∫ x, x ^ 2 ∂μ = 1

/-- Sub-Gaussian entries (every bounded mean-zero law and N(0, 1) are; every moment is then finite). -/
def SubG (μ : Measure ℝ) : Prop := ∃ c : NNReal, HasSubgaussianMGF id c μ

/-- The entry class of Golikov–Yang's Setup J.2: mean 0, variance ≤ 1 (so closed under shrinking the entries) and
    every absolute moment bounded by m. -/
structure InClass (m : ℕ → ℝ) (ν : Measure ℝ) : Prop where
  prob : IsProbabilityMeasure ν
  mean : ∫ x, x ∂ν = 0
  var_le : ∫ x, x ^ 2 ∂ν ≤ 1
  mom : ∀ k : ℕ, Integrable (fun x => |x| ^ k) ν ∧ ∫ x, |x| ^ k ∂ν ≤ m k

theorem isProbabilityMeasure_prodLaw {n : ℕ} {m : ℕ → ℝ} {ν : Idx M n → Measure ℝ} (hν : ∀ e, InClass m (ν e)) :
    IsProbabilityMeasure (prodLaw ν) :=
  have : ∀ e, IsProbabilityMeasure (ν e) := fun e => (hν e).prob
  inferInstance

/-- C^∞ with every iterated derivative polynomially bounded (Golikov–Yang Def. 3.5): tanh, sigmoid, GELU, SiLU,
    softplus, polynomials. -/
def PolySmooth {k : ℕ} (f : (Fin k → ℝ) → ℝ) : Prop :=
  ContDiff ℝ ∞ f ∧ ∀ r : ℕ, ∃ (C : ℝ) (p : ℕ), ∀ u, ‖iteratedFDeriv ℝ r f u‖ ≤ C * (1 + ‖u‖) ^ p

/-- C^∞ functions sharing one polynomial bound per derivative order (one profile, nongaussian_tp Def J.1(3b)). -/
def PolySmoothFam {α : Type*} {k : ℕ} (f : α → (Fin k → ℝ) → ℝ) : Prop :=
  (∀ t, ContDiff ℝ ∞ (f t)) ∧
    ∀ r : ℕ, ∃ (C : ℝ) (p : ℕ), ∀ t u, ‖iteratedFDeriv ℝ r (f t) u‖ ≤ C * (1 + ‖u‖) ^ p

theorem PolySmooth.fam {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PolySmooth f) (α : Type*) :
    PolySmoothFam (fun _ : α => f) :=
  ⟨fun _ => hf.1, fun r => let ⟨C, p, hC⟩ := hf.2 r; ⟨C, p, fun _ => hC⟩⟩

theorem PolySmoothFam.apply {α : Type*} {k : ℕ} {f : α → (Fin k → ℝ) → ℝ} (hf : PolySmoothFam f) (t : α) :
    PolySmooth (f t) :=
  ⟨hf.1 t, fun r => let ⟨C, p, hC⟩ := hf.2 r; ⟨C, p, hC t⟩⟩

/-- The conclusion of the general NETSOR⊤ master theorem (`netsorGen_master_free`) under the matrix laws P: the
    test average converges in probability to its expectation under the GAUSSIAN limit (`zG`, `thetaStarG`). -/
def MasterConcl (P : (n : ℕ) → Measure (Idx M n → ℝ)) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → Tendsto (fun n => P n {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n
      - ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0)

end TensorEngine.Programs.Univ
