/- NETSOR⊤+ without rank stability: the executed program stays close to its frozen program.

   `close_of_momBdd`: for jointly pseudo-Lipschitz φ, ψ and executed G-vars with bounded moments, every G-var column
   (up to any stage k0 ≤ K, bounded moments needed only up to k0) is within o(1) of the frozen program's in mean
   square, and every moment converges to its limit. The induction
   over instructions is that of `GenX.frozen_close`, with the stability of `MsStab` / `AvgStab` replaced by joint
   stability along arrays with tight tails (`msToZero_jointPL`): the frozen arrays have tight tails of every order
   because they obey the master theorem at every degree, the executed ones by bounded moments. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.JointStab
import TensorEngine.Proofs.Programs.Degenerate.Frozen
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
  have hBk : ∀ k ≤ k0, MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) := fun k hk => by
    have e : (fun n (Ws : Idx M n → ℝ) i (b : Fin k) => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k0 Ws i (Fin.castLE hk b))
        = fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws :=
      funext fun n => funext fun Ws => GenX.gvarsT_restrictD mat tr (GenX.xM σ φ ψ) hk Ws
    exact e ▸ momBdd_restrict hk hB
  -- the moments of the executed program converge when its G-vars stay close to the frozen ones
  have hmom : ∀ k ≤ k0, (∀ c : Fin k, Stab.MsToZero (fun n Ws i =>
        GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws i c
          - GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws i c)) →
      ∀ b ≤ k, CvP (fun n => matsLaw M n) (fun n Ws => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) b)
        (GenX.momStar mat tr σ φ ψ K b) := by
    intro k hk hcols b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
    intro hb
    have hrP : ∀ n (Ws : Idx M n → ℝ), (fun i (c : Fin b) =>
        GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws i (Fin.castLE hb c))
        = GenX.gvarsT mat tr (GenX.xM σ φ ψ) n b Ws := fun n Ws => GenX.gvarsT_restrictD mat tr (GenX.xM σ φ ψ) hb Ws
    have hrF : ∀ n (Ws : Idx M n → ℝ), (fun i (c : Fin b) =>
        GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws i (Fin.castLE hb c))
        = GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n b Ws := fun n Ws =>
      GenX.gvarsT_restrictD mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) hb Ws
    have colsb : ∀ c : Fin b, Stab.MsToZero (fun n Ws i =>
        GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n b Ws i c
          - GenX.gvarsT mat tr (GenX.xM σ φ ψ) n b Ws i c) := by
      intro c
      have he : (fun n (Ws : Idx M n → ℝ) i => GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n b Ws i c
            - GenX.gvarsT mat tr (GenX.xM σ φ ψ) n b Ws i c)
          = fun n Ws i => GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws i (Fin.castLE hb c)
            - GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws i (Fin.castLE hb c) := by
        funext n Ws i
        rw [← congrFun (congrFun (hrF n Ws) i) c, ← congrFun (congrFun (hrP n Ws) i) c]
      rw [he]
      exact hcols _
    have hm : ∀ c : Fin b, CvP (fun n => matsLaw M n)
        (fun n Ws => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) c)
        (GenX.momStar mat tr σ φ ψ K c) := fun c => ih c c.isLt (c.isLt.le.trans hb)
    obtain ⟨L, p, hpl⟩ := hψ b
    have hA := cvp_avg_jointPL hpl (m := fun n Ws (c : Fin b) => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) c)
      (m0 := fun c : Fin b => GenX.momStar mat tr σ φ ψ K c) colsb hm
      (weakTailUI_of_good (hGood b ((hb.trans hk).trans hk0)) (2 * p + 1)) (weakTailUI_of_momBdd (hBk b (hb.trans hk)) (2 * p + 1))
    refine CvP.congr_lim (zero_add _) (CvP.congr (fun n Ws => ?_) (hA.add (GenX.frozen_mom_lln mat tr σ
      (hGood b ((hb.trans hk).trans hk0)) (LocPL.of_pl (hψ.pl_moments b _).choose_spec.choose_spec))))
    rw [sub_add_cancel, GenX.momF_eq, dif_pos hb]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    rw [← congrFun (hrP n Ws) i]
  -- stability: every G-var of the executed program stays close to the frozen one
  have hcl := Stab.gvars_msClose' mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) (GenX.xM σ φ ψ) k0
    (fun k hk hs => by
      have cols := Stab.cols_restrict mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) (GenX.xM σ φ ψ) hk.le hs
      have hm := hmom k hk.le cols
      obtain ⟨L, p, hpl⟩ := hφ k
      have h := msToZero_jointPL hpl (m := fun n Ws (c : Fin k) => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) c)
        (m0 := fun c : Fin k => GenX.momStar mat tr σ φ ψ K c) cols (fun c => hm c c.isLt.le)
        (weakTailUI_of_good (hGood k (hk.le.trans hk0)) (2 * p + 1)) (weakTailUI_of_momBdd (hBk k hk.le) (2 * p + 1))
      refine Stab.msToZero_of_le (c := σ k ^ 2) (fun n Ws => le_of_eq ?_) h
      unfold Stab.ms
      rw [mul_div_assoc', mul_sum]
      congr 1
      refine sum_congr rfl fun j _ => ?_
      have e1 : GenX.xin (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ)
          (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k j
          = σ k * φ k (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c)
            (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws j) := by
        rw [GenX.xin_xM σ _ ψ _ le_rfl j]
        simp only [GenX.phiFrozen, if_pos (hk.trans_le hk0)]
        rfl
      have e2 : GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) k j
          = σ k * φ k (fun c : Fin k => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) c)
            (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws j) := by
        rw [GenX.xin_xM σ φ ψ _ le_rfl j]
        rfl
      show (GenX.xin (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ)
          (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k
          - GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n k Ws) k) j ^ 2 = _
      rw [Pi.sub_apply, e1, e2]
      ring)
  exact ⟨hcl, fun b hb => hmom k0 le_rfl hcl b hb⟩

end TensorEngine.Programs.NoRank
