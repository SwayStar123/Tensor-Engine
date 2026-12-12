import TensorEngine.Proofs.RankFree.PLIdentification
import TensorEngine.Proofs.RankFree.PLTail
import TensorEngine.Proofs.RankFree.Reduction

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Local joint PL convergence, conditional on global joint PL stretched-exponential tails. -/
theorem local_joint_pl_rate (p : ℕ) (hφ : P.gatePL p) (hψ : P.scalarPL p)
    (hTails : ∀ Q : Program M K L, Q.globalPL p → GlobalPLTails Q p) :
    (∀ k < K, ∀ r > 0, Stretched (min (beta K p p) (beta K p (2 * r - 1))) fun n =>
      matsLaw M n {W | (∫ u, |eg u k| ^ (2 * r) ∂P.law K) + 1 < mom (2 * r) (GenX.colOf (P.rows K n W) k)}) ∧
    P.momBdd .fast Set.univ K ∧ P.zdotSumMom .fast ∧ P.allDegree Rate.FastRate := by
  obtain ⟨ρ, hρ, hg⟩ := clamp_global P p hφ hψ
  let Q := P.clamped ρ
  obtain ⟨hy, hys⟩ := yang_regression_limit Q p hg K le_rfl
  obtain ⟨hμ, hθ⟩ := clamp_population P ρ hρ hφ hψ
  obtain ⟨hs, hm⟩ := hTails Q hg
  have ht := unclamp_tails P p hρ Q rfl
    (fun _ hn W => clamped_exec_agrees P hρ hφ hψ hn W)
    (fun l => by rw [← hθ K le_rfl l, ← hys l]; exact hs l ρ hρ)
    (fun k hk r hr => by
      rw [← hμ K le_rfl, ← moment_yang_to_law Q p hg hy k r]
      exact hm k hk r hr)
  have hb := stretched_moments_fast P p ht
  obtain ⟨hcφ, hcψ⟩ := pl_program_hcont P p hφ hψ
  have hred := all_degree_reduction P .fast ⟨_, hcφ⟩ ⟨_, hcψ⟩
  exact ⟨ht, hb, hred.2.mp hb, hred.1.mpr hb⟩

end TensorEngine.Programs.RankFree
