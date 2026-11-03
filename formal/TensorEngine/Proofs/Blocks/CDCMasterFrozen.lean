/- Rank-stable NETSOR+ on commensurate CDC dimensions, with actual limiting moments frozen.
   The frozen scalar maps are derived from the original program; neither their moments nor
   their Gaussian-plus-regression limit is assumed as a hypothesis. -/
import TensorEngine.Proofs.Blocks.CDCMaster
import TensorEngine.Proofs.Blocks.CDCFrozen

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- Freezing at the original embedded limit moments gives the same class law, now identified
    by the moment-free Gaussian-plus-regression characterization. -/
theorem classLimit_eq_frozen_canonical (hφ : JointPL S.φ) (hψ : JointPL S.ψ)
    (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    classLimit S K c f =
      ∫ ξ, f (canonicalClassRow (frozen S K) (frozen_blockPL S hφ hψ K) K c ξ)
        ∂stdPi (K * (D * D)) := by
  rw [← classLimit_frozen S K c f]
  exact classLimit_eq_canonical (frozen S K) (frozen_blockPL S hφ hψ K)
    (momentFree_blocks (frozen_momentFree S K)) K c f hf

/-- The frozen constants satisfy the scalar moment recursion of the identified canonical law.
    No moment values are supplied as assumptions. -/
theorem limitMoment_eq_frozen_canonical (hφ : JointPL S.φ) (hψ : JointPL S.ψ)
    {K k : ℕ} (hk : k < K) :
    limitMoment S K k =
      ∫ ξ, S.ψ k (fun t => limitMoment S K t)
        (fun t => canonicalClassRow (frozen S K) (frozen_blockPL S hφ hψ K) K
          (S.momentClass k) ξ (Fin.castLE hk.le t)) ∂stdPi (K * (D * D)) := by
  rw [limitMoment_eq_classLimit S (blockPL_of_jointPL hφ hψ) hk]
  apply classLimit_eq_frozen_canonical S hφ hψ K (S.momentClass k)
  obtain ⟨L, p, h⟩ := hψ.pl_moments k (fun t => limitMoment S K t)
  have hp := pl_comp_lin h (fun r : Fin K → ℝ => fun t : Fin k => r (Fin.castLE hk.le t))
    1 le_rfl rfl (fun r r' => by
      simpa only [one_mul] using norm_sub_comp_le (fun t : Fin k => Fin.castLE hk.le t) r r')
  exact ⟨_, _, hp⟩

/-- **Rank-stable NETSOR+ master theorem on a fixed commensurate dimension ray.** Actual
    scalar moment feedback is allowed; the limit is the proved canonical law of the program
    frozen at its own limiting moments. The rank-stability assumption is for the original
    embedded program, not an assumed VarDim limit. -/
theorem netsor_plus_master_vardim_commensurate
    (hφ : JointPL S.φ) (hψ : JointPL S.ψ) (K : ℕ)
    (hRS : RankStableG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks)
      (eψ S.blocks) (K * (D * D)))
    (c : C) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    CvP (fun m => (denseLaw S.blocks m).map (classRows S m K c))
      (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ))
      (∫ ξ, f (canonicalClassRow (frozen S K) (frozen_blockPL S hφ hψ K) K c ξ)
        ∂stdPi (K * (D * D))) := by
  rw [← classLimit_eq_frozen_canonical S hφ hψ K c f hf]
  exact classRows_master_stable (blockPL_of_jointPL hφ hψ) K hRS c f hf

#print axioms classLimit_eq_frozen_canonical
#print axioms limitMoment_eq_frozen_canonical
#print axioms netsor_plus_master_vardim_commensurate

end TensorEngine.Blocks.CDC
