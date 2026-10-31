/- Programs without transposes (NETSOR⊤+ with matrix reuse, forward uses only): bounded moments with no rank
   hypothesis.

   With no transposed use the opposite class is empty, so `StableDeg.gvar_mom_bdd` (exact resampling) bounds every
   moment of the G-var g^k by the input mean square ms(x̃^k) alone: bounded input mean squares give bounded
   moments of every order (`momBdd_noTr`). With jointly pseudo-Lipschitz φ, ψ the input mean squares are bounded by
   the earlier moments (`NoRank/PLMoments.lean`), so by induction over instructions (`momBdd_noTr_jointPL`). -/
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

/-- **No transposes: bounded input mean squares give bounded moments of every order**, for any measurable input map
    (moments, outer events, anything), with no pivot or rank hypothesis. -/
theorem momBdd_noTr (X : GenX.InMap) (hX : GenX.Meas X) (K : ℕ) (htr : ∀ k < K, tr k = false)
    (hin : ∀ k < K, Stab.BddInProb (fun n Ws => Stab.ms (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k))) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr X n K Ws) := by
  refine momBdd_of_cols mat tr le_rfl X fun k _ r => ?_
  refine StableDeg.gvar_mom_bdd mat tr hX k.isLt r ?_ fun t ht hc => ?_
  · refine Tight.mono (Eventually.of_forall fun n Ws => le_of_eq ?_) (hin k k.isLt)
    rw [GenX.xin_gvarsT_stage mat tr X le_rfl k.isLt.le Ws]
    simp [ip, Stab.ms, sq]
  · exact absurd ((GenX.cls_eq_opp_iff mat tr).1 hc).2 (by simp [htr t (ht.trans k.isLt), htr k k.isLt])

variable (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- No transposes, jointly pseudo-Lipschitz φ, ψ: bounded moments of every order. -/
theorem momBdd_noTr_jointPL (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) (htr : ∀ k < K, tr k = false) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  have hX := GenX.meas_xM σ hφ hψ
  suffices h : ∀ J ≤ K, (∀ k < J, Stab.BddInProb fun n Ws =>
      Stab.ms (GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) k)) ∧
      MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n J Ws) from (h K le_rfl).2
  intro J
  induction J with
  | zero =>
      exact fun _ => ⟨fun k hk => absurd hk (Nat.not_lt_zero k),
        momBdd_noTr mat tr _ hX 0 (fun k hk => absurd hk (Nat.not_lt_zero k)) fun k hk => absurd hk (Nat.not_lt_zero k)⟩
  | succ J ih =>
      intro hJ
      obtain ⟨hin, hB⟩ := ih (Nat.le_of_succ_le hJ)
      have hin' : ∀ k < J + 1, Stab.BddInProb fun n Ws =>
          Stab.ms (GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) k) := by
        intro k hk
        rcases Nat.lt_succ_iff_lt_or_eq.1 hk with h | rfl
        · exact hin k h
        · exact tight_ms_xin hφ hψ hB
      exact ⟨hin', momBdd_noTr mat tr _ hX (J + 1) (fun k hk => htr k (lt_of_lt_of_le hk hJ)) hin'⟩

end TensorEngine.Programs.NoRank
