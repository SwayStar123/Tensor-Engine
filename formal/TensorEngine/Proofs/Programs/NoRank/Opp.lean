/- NETSOR⊤+ with transposes: rank stability is needed only where a later use of the opposite orientation reads the
   Gram-Schmidt directions.

   The 2r-th moment of g^k is bounded once ⟨x̃^k, x̃^k⟩_n and the moments of the opposite-class directions t < k are
   (`StableDeg.gvar_mom_bdd`), and a direction's moments are bounded once its class's inputs' moments and inverse
   empirical pivots are (`StableDeg.gsDir_mom_bdd`, 0⁻¹ = 0). Under `RankStableOpp` every inverse pivot read this way
   is bounded: a nonzero limit pivot is the limit of the empirical one (the prefix obeys the master theorem by
   induction, `close_of_momBdd`), a zero limit pivot has a zero empirical pivot with probability → 1. Rank
   instability is allowed at every use that no later opposite use reads; programs without transposes and rank-stable
   programs are special cases. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Master

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Rank stability at the uses followed (before K) by a use of the opposite orientation of their matrix: such a use
    with a zero limit pivot has a zero empirical pivot with probability → 1. -/
def RankStableOpp (K : ℕ) : Prop :=
  ∀ u j, u < j → j < K → mat u = mat j → tr u ≠ tr j →
    cholRec (cls mat tr) (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u)) u u = 0 →
    Tendsto (fun n => matsLaw M n {Ws | GenX.empPivot mat tr σ φ ψ n u Ws ≠ 0}) atTop (𝓝 0)

lemma rankStableOpp_of_rankStableG {K : ℕ} (h : GenX.RankStableG mat tr σ φ ψ K) : RankStableOpp mat tr σ φ ψ K :=
  fun u j huj hjK hm _ h0 => h u j huj hjK hm h0

lemma rankStableOpp_of_noTr {K : ℕ} (htr : ∀ k < K, tr k = false) : RankStableOpp mat tr σ φ ψ K :=
  fun u j huj hjK _ hne _ => absurd ((htr u (huj.trans hjK)).trans (htr j hjK).symm) hne

/-- **Bounded moments under `RankStableOpp`.** -/
theorem momBdd_of_rankStableOpp (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ)
    (hRS : RankStableOpp mat tr σ φ ψ K) : MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  sorry

/-- **NETSOR⊤+ master theorem at every degree and every moment, rank stability only where an opposite use reads the
    directions.** -/
theorem master_rankStableOpp (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ)
    (hRS : RankStableOpp mat tr σ φ ψ K) :
    (∀ p : ℕ, StableDeg.ConvDeg p (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
        (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K))) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n)
      (fun n Ws => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b) (GenX.momStar mat tr σ φ ψ K b) :=
  master_of_momBdd mat tr σ φ ψ hφ hψ K (momBdd_of_rankStableOpp mat tr σ φ ψ hφ hψ K hRS)

end TensorEngine.Programs.NoRank
