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
import TensorEngine.Proofs.Programs.NoRank.Forward
import TensorEngine.Proofs.Programs.NoRank.Master
import TensorEngine.Proofs.Programs.NoRank.Pivot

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
  have hX := GenX.meas_xM σ hφ hψ
  refine momBdd_of_cols mat tr le_rfl _ fun c hcK r => ?_
  -- strong induction over the column c: the moments of the earlier columns are bounded
  obtain ⟨c, hc⟩ := c
  clear hcK
  induction c using Nat.strong_induction_on generalizing r with
  | _ c ih =>
  have hB : ∀ J ≤ c, MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n J Ws) := fun J hJ =>
    momBdd_of_cols mat tr (hJ.trans hc.le) _ fun k hk r => ih k (hk.trans_le hJ) r k.isLt
  -- every earlier pivot of the opposite class of c is nonzero in the limit or has a zero empirical pivot w.h.p.
  have hOpp : ∀ v < c, cls mat tr v = oppClass mat tr c →
      cholRec (cls mat tr) (GenX.gramG mat tr σ φ v (GenX.thetaStarG mat tr σ φ ψ K v)) v v ≠ 0 ∨
        Tendsto (fun n => matsLaw M n {Ws | GenX.empPivot mat tr σ φ ψ n v Ws ≠ 0}) atTop (𝓝 0) := by
    intro v hv hcv
    obtain ⟨hm, htr⟩ := (GenX.cls_eq_opp_iff mat tr).1 hcv
    by_cases h0 : cholRec (cls mat tr) (GenX.gramG mat tr σ φ v (GenX.thetaStarG mat tr σ φ ψ K v)) v v = 0
    · exact Or.inr (hRS v c hv hc hm htr h0)
    · exact Or.inl h0
  refine StableDeg.gvar_mom_bdd mat tr hX hc r ?_ fun t ht hct => ?_
  · refine Tight.mono (Eventually.of_forall fun n Ws => le_of_eq ?_) (tight_ms_xin (σ := σ) hφ hψ (hB c le_rfl))
    rw [GenX.xin_gvarsT_stage mat tr _ le_rfl hc.le Ws]
    simp [ip, Stab.ms, sq]
  · refine StableDeg.gsDir_mom_bdd (x := fun n Ws => GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws))
      (cls mat tr) t r (fun u hu hcu => ?_) fun u hu hcu => ?_
    · have huc : u ≤ c := (hu.trans ht.le)
      have hx : ∀ n (Ws : Idx M n → ℝ), GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) u
          = GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n u Ws) u := fun n Ws =>
        GenX.xin_gvarsT_stage mat tr _ le_rfl (huc.trans hc.le) Ws
      refine ⟨Tight.mono (Eventually.of_forall fun n Ws => le_of_eq (by rw [hx])) (tight_mom_xin (σ := σ) hφ hψ (hB u huc) (2 * r)),
        Tight.mono (Eventually.of_forall fun n Ws => le_of_eq ?_) (tight_ms_xin (σ := σ) hφ hψ (hB u huc))⟩
      rw [hx]
      simp [ip, Stab.ms, sq]
    · have huc : u < c := lt_of_le_of_lt hu ht
      have hnrm : ∀ n (Ws : Idx M n → ℝ), gsNrm (cls mat tr) (GenX.xin (GenX.xM σ φ ψ)
          (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)) u = GenX.empPivot mat tr σ φ ψ n u Ws := fun n Ws => by
        rw [GenX.nrm_eq_chol mat tr σ φ ψ, GenX.empPivot_stage mat tr σ φ ψ (huc.le.trans hc.le) Ws]
      have hcu' : cls mat tr u = oppClass mat tr c := hcu.trans hct
      refine Tight.mono (Eventually.of_forall fun n Ws => le_of_eq (by rw [hnrm])) ?_
      exact bddInProb_inv_empPivot mat tr σ hφ hψ (huc.le.trans hc.le) (hB u huc.le)
        (fun v hv hcv => hOpp v (hv.trans huc) (hcv.trans hcu')) (hOpp u huc hcu')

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
