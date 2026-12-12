import TensorEngine.Proofs.RankFree.LipConcentration
import TensorEngine.Proofs.RankFree.LipNet
import TensorEngine.Proofs.RankFree.Reduction

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

/-- Fast rank-free convergence for locally Lipschitz gates and continuous scalar maps. -/
theorem local_joint_lip_rate (hφ : P.gatePL 0) (hψ : ∃ p, P.scalarCont p) :
    P.momBdd .fast Set.univ K ∧ P.zdotSumMom .fast ∧ P.allDegree Rate.FastRate := by
  have hc : P.gateCont (fun _ => 1) := fun k hk => local_pl_hcont (hφ k hk)
  have hm := all_degree_program_mixed P ⟨_, hc⟩ hψ
  obtain ⟨ρ, hρ, C, hC, hLip⟩ := lip_common_cube P hφ
  obtain ⟨B, hB, hdet⟩ := fixed_lipschitz_on_op P hρ hC hLip hm
  have hsingle := fixed_concentration P hρ hB (fun n hn k hk a ha W hW V hV =>
    let h := hdet n hn (k + 1) hk a a ha ha W hW V hV k (Nat.lt_succ_self k)
    ⟨h.1, h.2.1⟩)
  have hunif := uniform_cube_moments P hρ hB hsingle (fun n hn k hk a b ha hb W hW =>
    (hdet n hn (k + 1) hk a b ha hb W hW W hW k (Nat.lt_succ_self k)).2.2)
  have hb := (transfer_prefix P .fast Set.univ hm fun k hk hp _ _ =>
    add_col_moments P .fast Set.univ k hp.2.2 fun _ =>
      substitute_empirical_scalars P hρ hk hp.2.1 (hunif k hk) hm).2.2
  have hred := all_degree_reduction P .fast ⟨_, hc⟩ hψ
  exact ⟨hb, hred.2.mp hb, hred.1.mpr hb⟩

end TensorEngine.Programs.RankFree
