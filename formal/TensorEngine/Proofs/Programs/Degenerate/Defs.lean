/- Degenerate NETSOR⊤+ programs (round 3): definitions the claims are stated about.

   The master theorem of round 2 (`netsor_moment_master_theorem`) assumed `GenX.NonDegenerateG`: every limit pivot
   that a later use of the same matrix divides by is nonzero. It fails on natural programs (an input repeated, x
   and −x, a zero input, a moment that vanishes in the limit times a vector). The limit formula
   (`GenX.thetaStarG`, `cholRec` with 0⁻¹ = 0, λ_k = (L_kk)⁻¹ only for a use whose matrix is used again) is still
   right there (checked numerically). This directory removes the hypothesis:
   * `RankStableG K` (Yang's rank stability, in probability, only for the pivots the proof divides by): a use whose
     limit pivot is zero has a zero EMPIRICAL pivot (its input is exactly in the span of the earlier inputs of its
     class) with probability → 1. Strictly weaker than `NonDegenerateG` (which excludes zero limit pivots).
   * `MomentFree φ`: the inputs do not read the moments (general NETSOR⊤; the moments may still be computed and
     converge). For such programs a zero limit pivot forces an EXACT linear relation between the inputs at every
     width (`Degenerate/Rank.lean`), so `RankStableG` holds: no hypothesis remains. More generally it suffices that
     the uses with a zero limit pivot, and the earlier uses of their classes, do not read the moments
     (`DegMomentFree`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MDefs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The empirical pivot of use u of the executed program at width n: the Gram-Schmidt residual norm of the input
    of u against the inputs of the earlier uses of its class (`cholRec` u u of the inputs' empirical Gram matrix);
    zero iff the input of u is in the span of those earlier inputs. -/
def empPivot (n u : ℕ) (Ws : Idx M n → ℝ) : ℝ :=
  cholRec (cls mat tr) (empGram (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n u Ws)) u u

/-- Rank stability (in probability) for the pivots the proof divides by: every use u of a matrix that is used again
    before K, whose limit pivot is zero, has a zero empirical pivot with probability → 1. Vacuous under
    `NonDegenerateG`; implied by `MomentFree φ` (`rankStableG_of_momentFree`). -/
def RankStableG (K : ℕ) : Prop :=
  ∀ u j, u < j → j < K → mat u = mat j →
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0 →
    Tendsto (fun n => matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0}) atTop (𝓝 0)

/-- The inputs do not read the moments: φ_a(m; u) = φ_a(m'; u) (general NETSOR⊤; moments may still be outputs). -/
def MomentFree : Prop := ∀ a (m m' u : Fin a → ℝ), φ a m u = φ a m' u

/-- The input of instruction a does not read the moments. -/
def MomentFreeAt (a : ℕ) : Prop := ∀ m m' u : Fin a → ℝ, φ a m u = φ a m' u

/-- Every use u < K whose limit pivot is zero, and every earlier use of its class, has an input that does not read
    the moments (the other inputs may). Implied by `MomentFree φ`. -/
def DegMomentFree (K : ℕ) : Prop :=
  ∀ u < K, cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0 →
    MomentFreeAt φ u ∧ ∀ s < u, cls mat tr s = cls mat tr u → MomentFreeAt φ s

lemma degMomentFree_of_momentFree (h : MomentFree φ) (K : ℕ) : DegMomentFree mat tr σ φ ψ K :=
  fun _ _ _ => ⟨h _, fun s _ _ => h s⟩

end TensorEngine.Programs.GenX
