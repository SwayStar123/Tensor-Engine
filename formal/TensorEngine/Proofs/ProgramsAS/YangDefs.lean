/- Yang's rank stability (`assm:asRankStab`) for a NETSOR⊤+ program, stated over a coupling of the widths. -/
import Mathlib.LinearAlgebra.Matrix.Rank
import TensorEngine.Proofs.Programs.General.X.MDefs

open MeasureTheory Filter

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx cls)
open Programs.GenX (xin xM gvarsT gramG thetaStarG)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Yang's rank stability (TP3 `assm:asRankStab`, "rank ℋ = rank{Z^h : h ∈ ℋ} almost surely for large n") for the
    inputs of the uses before K under a coupling W of the widths: for every u < K and every set T of uses t ≤ u of
    the class of u, almost surely for all large n the n × |T| matrix of the executed inputs (x̃^t)_(t ∈ T) has the
    rank of the limit Gram matrix (E Z^a Z^b)_(a,b ∈ T) of their limits (the rank of {Z^h}). -/
def YangRankStable {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (K : ℕ) : Prop :=
  ∀ u < K, ∀ T : Finset ℕ, (∀ t ∈ T, t ≤ u ∧ cls mat tr t = cls mat tr u) →
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop,
      (Matrix.of fun (j : Fin n) (t : T) => xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u (W n ω)) t j).rank
        = (Matrix.of fun a b : T => gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) a b).rank

end TensorEngine.ProgramsAS
