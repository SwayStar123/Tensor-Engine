/- NETSOR⊤+ without rank stability: the executed program stays close to its frozen program.

   `close_of_momBdd` is `GenX.frozen_close_upto` with the stability of `MsStab` / `AvgStab` replaced by joint
   stability along arrays with tight tails (`msToZero_jointPL`): the frozen arrays have tight tails of every order
   because they obey the master theorem at every degree, the executed ones by bounded moments. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.NoRank.JointStab
import TensorEngine.Proofs.StableDegree.Upgrade

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open GenX (Good JointPL)
open StableDeg (WeakTailUI)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The arrays that obey the master theorem at every degree have tight tails of every order. -/
lemma weakTailUI_of_good {k j : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}
    {Z : (Fin j → ℝ) → Fin k → ℝ} (hG : Good G Z) (q : ℕ) : WeakTailUI (q + 1) G :=
  StableDeg.weakTailUI_of_tailUI
    (StableDeg.tailUI_of_convDeg hG.1 q fun f L hf ε hε => hG.2 f L q hf ε hε)

/-- Bounded moments give tight tails of every order. -/
lemma weakTailUI_of_momBdd {k : ℕ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ} (hB : MomBdd G) (q : ℕ) :
    WeakTailUI (q + 1) G :=
  StableDeg.weakTailUI_of_bdd_moment (hB (2 * (q + 1)))

/-- Bounded moments pass to the first c columns. -/
lemma momBdd_restrict {k c : ℕ} (h : c ≤ k) {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ} (hB : MomBdd G) :
    MomBdd (fun n Ws i (b : Fin c) => G n Ws i (Fin.castLE h b)) := fun q =>
  Tight.mono (Eventually.of_forall fun n Ws => div_le_div_of_nonneg_right (sum_le_sum fun i _ =>
    pow_le_pow_left₀ (norm_nonneg _) ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun b =>
      norm_le_pi_norm (G n Ws i) (Fin.castLE h b)) q) (Nat.cast_nonneg n)) (hB q)

/-- Bounded moments of the stage-K array give those of every earlier stage; the input map may depend on the matrices. -/
lemma momBdd_stage (X : ∀ n, (Idx M n → ℝ) → GenX.InMap) {K J : ℕ} (hJ : J ≤ K)
    (hB : MomBdd (fun n Ws => GenX.gvarsT mat tr (X n Ws) n K Ws)) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr (X n Ws) n J Ws) := by
  have e : (fun n (Ws : Idx M n → ℝ) i (b : Fin J) => GenX.gvarsT mat tr (X n Ws) n K Ws i (Fin.castLE hJ b))
      = fun n Ws => GenX.gvarsT mat tr (X n Ws) n J Ws :=
    funext fun n => funext fun Ws => GenX.gvarsT_restrictD mat tr (X n Ws) hJ Ws
  exact e ▸ momBdd_restrict hJ hB

/-- **The executed program stays close to its frozen program** when its moments are bounded: every G-var column is
    close in mean square, and every moment converges to its limit. -/
theorem close_of_momBdd (hφ : JointPL φ) (hψ : JointPL ψ) {K k0 : ℕ} (hk0 : k0 ≤ K)
    (hB : MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k0 Ws)) :
    (∀ c : Fin k0, Stab.MsToZero (fun n Ws i =>
      GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k0 Ws i c
        - GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k0 Ws i c)) ∧
    ∀ b ≤ k0, CvP (fun n => matsLaw M n) (fun n Ws => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k0 Ws) b)
      (GenX.momStar mat tr σ φ ψ K b) := by
  have hφF : JointPL (GenX.phiFrozen mat tr σ φ ψ K) := GenX.jointPL_phiFrozen_of mat tr σ hφ
  have hGood : ∀ k ≤ K, Good (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (GenX.zG mat tr σ φ k (GenX.thetaStarG mat tr σ φ ψ K k)) := fun k hk =>
    GenX.good_frozen_of_jointPL mat tr σ hψ hφF hk
  have hBk : ∀ k ≤ k0, MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) := fun k hk =>
    momBdd_stage mat tr (fun _ _ => _) hk hB
  refine GenX.frozen_close_upto mat tr σ (fun _ _ => φ) (fun _ _ => ψ) (Stab.opNormBound_holds M) hk0
    (fun b hb => GenX.frozen_mom_lln mat tr σ (hGood b (hb.trans hk0))
      (LocPL.of_pl (hψ.pl_moments b _).choose_spec.choose_spec))
    (fun k hk m cols hm => ?_) fun b hb m cols hm => ?_
  · obtain ⟨L, p, hpl⟩ := hφ k
    exact msToZero_jointPL hpl cols hm (weakTailUI_of_good (hGood k (hk.le.trans hk0)) (2 * p + 1))
      (weakTailUI_of_momBdd (hBk k hk.le) (2 * p + 1))
  · obtain ⟨L, p, hpl⟩ := hψ b
    exact cvp_avg_jointPL hpl cols hm (weakTailUI_of_good (hGood b (hb.trans hk0)) (2 * p + 1))
      (weakTailUI_of_momBdd (hBk b hb) (2 * p + 1))

end TensorEngine.Programs.NoRank
