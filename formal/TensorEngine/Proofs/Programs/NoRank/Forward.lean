/- Programs that use each matrix in one orientation (e.g. no transposes): bounded moments with no rank hypothesis.

   The opposite class is empty, so `StableDeg.gvar_mom_bdd` (exact resampling) bounds every moment of the G-var g^k
   by the input mean square ms(x̃^k) alone: bounded input mean squares give bounded moments of every order
   (`momBdd_oneOrientation`, any measurable input map). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.NoRank.PLMoments
import TensorEngine.Proofs.Programs.General.X.MMom
import TensorEngine.Proofs.Programs.Stability.Transfer
import TensorEngine.Proofs.StableDegree.Moments.GVar

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open Limits (PseudoLipschitz)

/-- Row by row, ‖v‖^q ≤ 1 + Σ_k |v_k|^(2(q+1)), so moments of a row norm are bounded by those of its coordinates. -/
lemma avg_norm_pow_le {n K : ℕ} (G : Fin n → Fin K → ℝ) (q : ℕ) :
    (∑ i, ‖G i‖ ^ q) / n ≤ 1 + ∑ k, StableDeg.mom (2 * (q + 1)) fun i => G i k := by
  have row : ∀ i, ‖G i‖ ^ q ≤ 1 + ∑ k, |G i k| ^ (2 * (q + 1)) := by
    intro i
    have hs : 0 ≤ ∑ k, |G i k| ^ (2 * (q + 1)) := sum_nonneg fun k _ => by positivity
    by_cases h : ‖G i‖ ≤ 1
    · linarith [pow_le_one₀ (norm_nonneg (G i)) h (n := q)]
    · push Not at h
      have h1 : ‖G i‖ ^ q ≤ ‖G i‖ ^ (2 * (q + 1)) := pow_le_pow_right₀ h.le (by omega)
      linarith [Stab.norm_pow_le_sum (G i) (m := 2 * (q + 1)) (by omega)]
  calc (∑ i, ‖G i‖ ^ q) / n ≤ (∑ i, (1 + ∑ k, |G i k| ^ (2 * (q + 1)))) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => row i) (Nat.cast_nonneg n)
    _ = (n : ℝ) / n + ∑ k, StableDeg.mom (2 * (q + 1)) fun i => G i k := by
        rw [sum_add_distrib, sum_comm, add_div]
        simp [StableDeg.mom, sum_div]
    _ ≤ 1 + ∑ k, StableDeg.mom (2 * (q + 1)) fun i => G i k := by
        gcongr
        exact div_self_le_one _

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- Bounded moments of every order of the first columns of the stage-K array give bounded moments of the stage-J
    array, J ≤ K, every order. -/
lemma momBdd_of_cols {K J : ℕ} (hJ : J ≤ K) (X : GenX.InMap)
    (h : ∀ c : Fin K, (c : ℕ) < J → ∀ r, Stab.BddInProb fun n Ws =>
      StableDeg.mom (2 * r) fun i => GenX.gvarsT mat tr X n K Ws i c) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr X n J Ws) := by
  intro q
  have hcol : ∀ k : Fin J, Stab.BddInProb fun n Ws =>
      StableDeg.mom (2 * (q + 1)) fun i => GenX.gvarsT mat tr X n J Ws i k := by
    intro k
    refine (h (Fin.castLE hJ k) k.isLt (q + 1)).mono (Eventually.of_forall fun n Ws => le_of_eq ?_)
    congr 1
    funext i
    exact (congrFun (congrFun (GenX.gvarsT_restrictD mat tr X hJ Ws) i) k).symm
  exact ((tight_const (1 : ℝ)).add (Tight.sum _ fun k _ => hcol k)).mono
    (Eventually.of_forall fun n Ws => avg_norm_pow_le (GenX.gvarsT mat tr X n J Ws) q)

/-- **One orientation per matrix: bounded input mean squares give bounded moments of every order**, for any
    measurable input map (moments, outer events, anything), with no pivot or rank hypothesis. -/
theorem momBdd_oneOrientation (X : GenX.InMap) (hX : GenX.Meas X) (K : ℕ)
    (hone : ∀ u j, u < j → j < K → mat u = mat j → tr u = tr j)
    (hin : ∀ k < K, Stab.BddInProb (fun n Ws => Stab.ms (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k))) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr X n K Ws) := by
  refine momBdd_of_cols mat tr le_rfl X fun k _ r => ?_
  refine StableDeg.gvar_mom_bdd mat tr hX k.isLt r ?_ fun t ht hc => ?_
  · refine Tight.mono (Eventually.of_forall fun n Ws => le_of_eq ?_) (hin k k.isLt)
    rw [GenX.xin_gvarsT_stage mat tr X le_rfl k.isLt.le Ws]
    simp [ip, Stab.ms, sq]
  · obtain ⟨hm, hne⟩ := (GenX.cls_eq_opp_iff mat tr).1 hc
    exact absurd (hone t k ht k.isLt hm) hne

end TensorEngine.Programs.NoRank
