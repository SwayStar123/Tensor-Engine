/- Random initial scalars, the limit (P67 §8, Theorem 2 second half): if θ_n → θ° in probability (θ° deterministic,
   no rate, any dependence on the matrices), the program executed at θ_n has the limits of the program at θ°. The
   executed G-vars have bounded moments (`momBdd_random_scalars`); by induction over instructions they stay close in
   mean square to the frozen program at θ° (`scalar_close_random`): the coefficient vectors (θ_n, m) converge to
   (θ°, m*), and a jointly pseudo-Lipschitz map is stable along arrays with tight tails (`NoRank.msToZero_jointPL`,
   `cvp_avg_jointPL`), the matrices shared and the input maps chosen after seeing them
   (`LearningRateTransfer.random_lr_gvars_msClose`). The frozen program obeys the master theorem at θ°, so every
   pseudo-Lipschitz test, every jointly pseudo-Lipschitz test of ((scalars, moments), row) and every moment converge
   (`master_random_scalars`). -/
import TensorEngine.Proofs.LearningRateTransfer.RandomLrFrozen
import TensorEngine.Proofs.ProgramsAS.ScalarTight

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx matsLaw stdPi CvP Tight)
open Programs.GenX (gvarsT xM xin momF momStar zG thetaStarG phiFrozen JointPL)
open Programs.NoRank (stacked MomBdd)
open Limits (PseudoLipschitz)

/-- Coordinatewise convergence of (θ_n, m_n) from that of θ_n and m_n. -/
lemma cvp_append {M r k : ℕ} {θ : ∀ n, (Idx M n → ℝ) → Fin r → ℝ} {θ0 : Fin r → ℝ}
    {m : ∀ n, (Idx M n → ℝ) → Fin k → ℝ} {m0 : Fin k → ℝ}
    (hθ : ∀ i, CvP (fun n => matsLaw M n) (fun n W => θ n W i) (θ0 i))
    (hm : ∀ c, CvP (fun n => matsLaw M n) (fun n W => m n W c) (m0 c)) :
    ∀ b : Fin (r + k), CvP (fun n => matsLaw M n) (fun n W => Fin.append (θ n W) (m n W) b) (Fin.append θ0 m0 b) :=
  fun b => Fin.addCases (fun i => by simpa using hθ i) (fun c => by simpa using hm c) b

/-- Convergence in probability makes the scalars tight. -/
lemma tight_of_cvp {M r : ℕ} {θ : ∀ n, (Idx M n → ℝ) → Fin r → ℝ} {θ0 : Fin r → ℝ}
    (hθ : ∀ i, CvP (fun n => matsLaw M n) (fun n W => θ n W i) (θ0 i)) :
    Tight (fun n => matsLaw M n) fun n W => ‖θ n W‖ := by
  have h := Programs.GenX.cvp_comp_vec (c := fun v => ‖v - θ0‖) hθ (by fun_prop)
  simp only [sub_self, norm_zero] at h
  refine Tight.mono (Eventually.of_forall fun n W => ?_)
    ((Programs.Stab.bddInProb_of_tendsto 0 h).add (Programs.tight_const ‖θ0‖))
  linarith [norm_le_insert' (θ n W) θ0]

variable {M r : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- **The program at random scalars θ_n → θ° stays close to the frozen program at θ°**: every G-var column is close
in mean square and every moment converges to the limit moment of the program at θ°. -/
theorem scalar_close_random (hφ : JointPLS φ) (hψ : JointPLS ψ) (K : ℕ) {θ : ∀ n, (Idx M n → ℝ) → Fin r → ℝ}
    {θ0 : Fin r → ℝ} (hθ : ∀ i, CvP (fun n => matsLaw M n) (fun n W => θ n W i) (θ0 i)) :
    (∀ s : Fin K, Programs.Stab.MsToZero (fun n W i =>
      gvarsT mat tr (xM σ (phiFrozen mat tr σ (atS φ θ0) (atS ψ θ0) K) (atS ψ θ0)) n K W i s
        - gS mat tr σ φ ψ (θ n W) n K W i s)) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n) (fun n W => momF (atS ψ (θ n W)) (gS mat tr σ φ ψ (θ n W) n K W) b)
      (momStar mat tr σ (atS φ θ0) (atS ψ θ0) K b) := by
  let φ0 := atS φ θ0
  let ψ0 := atS ψ θ0
  let XF : Programs.GenX.InMap := xM σ (phiFrozen mat tr σ φ0 ψ0 K) ψ0
  let XP : ∀ n, (Idx M n → ℝ) → Programs.GenX.InMap := fun n W => xM σ (atS φ (θ n W)) (atS ψ (θ n W))
  have hφ0 : JointPL φ0 := Programs.NoRank.jointPL_atS hφ θ0
  have hψ0 : JointPL ψ0 := Programs.NoRank.jointPL_atS hψ θ0
  have hGF : ∀ k ≤ K, Programs.GenX.Good (fun n W => gvarsT mat tr XF n k W)
      (zG mat tr σ φ0 k (thetaStarG mat tr σ φ0 ψ0 K k)) :=
    fun k hk => Programs.GenX.good_frozen_of_jointPL mat tr σ hψ0 (Programs.GenX.jointPL_phiFrozen_of mat tr σ hφ0) hk
  have hψL : ∀ b ≤ K, CvP (fun n => matsLaw M n)
      (fun n W => (∑ i, ψ0 b (fun c : Fin b => momStar mat tr σ φ0 ψ0 K c) (gvarsT mat tr XF n b W i)) / n)
      (momStar mat tr σ φ0 ψ0 K b) :=
    fun b hb => Programs.GenX.frozen_mom_lln mat tr σ (hGF b hb)
      (Programs.LocPL.of_pl (hψ0.pl_moments b _).choose_spec.choose_spec)
  have hB := momBdd_random_scalars mat tr σ hφ hψ K (tight_of_cvp hθ)
  have hBk : ∀ k ≤ K, MomBdd (fun n W => gvarsT mat tr (XP n W) n k W) := fun k hk => by
    have e : (fun n (W : Idx M n → ℝ) i (b : Fin k) => gvarsT mat tr (XP n W) n K W i (Fin.castLE hk b))
        = fun n W => gvarsT mat tr (XP n W) n k W :=
      funext fun n => funext fun W => Programs.GenX.gvarsT_restrictD mat tr (XP n W) hk W
    exact e ▸ Programs.NoRank.momBdd_restrict hk hB
  have hmom : ∀ k ≤ K, (∀ c : Fin k, Programs.Stab.MsToZero (fun n W i =>
      gvarsT mat tr XF n k W i c - gvarsT mat tr (XP n W) n k W i c)) →
      ∀ b ≤ k, CvP (fun n => matsLaw M n) (fun n W => momF (atS ψ (θ n W)) (gvarsT mat tr (XP n W) n k W) b)
        (momStar mat tr σ φ0 ψ0 K b) := by
    intro k hk hcols b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
      intro hb
      have hrP : ∀ n (W : Idx M n → ℝ),
          (fun i (c : Fin b) => gvarsT mat tr (XP n W) n k W i (Fin.castLE hb c)) = gvarsT mat tr (XP n W) n b W :=
        fun n W => Programs.GenX.gvarsT_restrictD mat tr (XP n W) hb W
      have colsb := LearningRateTransfer.random_lr_cols_restrict mat tr (fun _ _ => XF) XP hb
        (fun s _ => hcols s)
      have hm : ∀ c : Fin b, CvP (fun n => matsLaw M n)
          (fun n W => momF (atS ψ (θ n W)) (gvarsT mat tr (XP n W) n k W) c)
          (momStar mat tr σ φ0 ψ0 K c) := fun c => ih c c.isLt (c.isLt.le.trans hb)
      obtain ⟨L, p, hpl⟩ := hψ b
      have hA := Programs.NoRank.cvp_avg_jointPL (h := joinS ψ b) hpl colsb (cvp_append hθ hm)
        (Programs.NoRank.weakTailUI_of_good (hGF b (hb.trans hk)) (2 * p + 1))
        (Programs.NoRank.weakTailUI_of_momBdd (hBk b (hb.trans hk)) (2 * p + 1))
      refine CvP.congr_lim (zero_add _) (CvP.congr (fun n W => ?_) (hA.add (hψL b (hb.trans hk))))
      simp only [joinS_append]
      rw [sub_add_cancel, Programs.GenX.momF_eq, dite_eq_left hb]
      congr 1
      refine sum_congr rfl fun i _ => ?_
      rw [← congrFun (hrP n W) i]
  have hcl := LearningRateTransfer.random_lr_gvars_msClose mat tr (fun _ _ => XF) XP K (fun k hk hs => by
    have cols := LearningRateTransfer.random_lr_cols_restrict mat tr (fun _ _ => XF) XP hk.le hs
    have hm := hmom k hk.le cols
    obtain ⟨L, p, hpl⟩ := hφ k
    have h := Programs.NoRank.msToZero_jointPL (h := joinS φ k) hpl cols
      (cvp_append hθ fun c => hm c c.isLt.le)
      (Programs.NoRank.weakTailUI_of_good (hGF k hk.le) (2 * p + 1))
      (Programs.NoRank.weakTailUI_of_momBdd (hBk k hk.le) (2 * p + 1))
    refine Programs.Stab.msToZero_of_le (c := σ k ^ 2) (fun n W => le_of_eq ?_) h
    unfold Programs.Stab.ms
    rw [mul_div_assoc', mul_sum]
    congr 1
    refine sum_congr rfl fun j _ => ?_
    have e1 : xin XF (gvarsT mat tr XF n k W) k j =
        σ k * φ0 k (fun c : Fin k => momStar mat tr σ φ0 ψ0 K c) (gvarsT mat tr XF n k W j) := by
      rw [Programs.GenX.xin_xM σ _ ψ0 _ le_rfl j]
      simp only [phiFrozen, ite_eq_left hk]
      rfl
    have e2 : xin (XP n W) (gvarsT mat tr (XP n W) n k W) k j =
        σ k * atS φ (θ n W) k (fun c : Fin k => momF (atS ψ (θ n W)) (gvarsT mat tr (XP n W) n k W) c)
          (gvarsT mat tr (XP n W) n k W j) := by
      rw [Programs.GenX.xin_xM σ _ _ _ le_rfl j]
      rfl
    change (xin XF (gvarsT mat tr XF n k W) k - xin (XP n W) (gvarsT mat tr (XP n W) n k W) k) j ^ 2 = _
    rw [Pi.sub_apply, e1, e2]
    simp only [joinS_append, φ0]
    ring)
  exact ⟨hcl, fun b hb => hmom K le_rfl hcl b hb⟩

/-- **NETSOR⊤+ master theorem with random initial scalars θ_n → θ° in probability** (P67 Theorem 2, §8; no rate, any
dependence on the matrices, no rank hypothesis): at every degree, every pseudo-Lipschitz test, every jointly
pseudo-Lipschitz test of ((scalars, moments), row) and every moment converge to the limits of the program at θ°. -/
theorem master_random_scalars (hφ : JointPLS φ) (hψ : JointPLS ψ) (K : ℕ) {θ : ∀ n, (Idx M n → ℝ) → Fin r → ℝ}
    {θ0 : Fin r → ℝ} (hθ : ∀ i, CvP (fun n => matsLaw M n) (fun n W => θ n W i) (θ0 i)) :
    (∀ p : ℕ, Programs.StableDeg.ConvDeg p (fun n W => gS mat tr σ φ ψ (θ n W) n K W)
        (zG mat tr σ (atS φ θ0) K (thetaStarG mat tr σ (atS φ θ0) (atS ψ θ0) K K))) ∧
    (∀ (h : (Fin (r + K) → ℝ) → (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz (stacked h) L p →
      CvP (fun n => matsLaw M n)
        (fun n W => (∑ i, h (coefS ψ (θ n W) (gS mat tr σ φ ψ (θ n W) n K W)) (gS mat tr σ φ ψ (θ n W) n K W i)) / n)
        (∫ ξ, h (Fin.append θ0 fun c => momStar mat tr σ (atS φ θ0) (atS ψ θ0) K c)
          (zG mat tr σ (atS φ θ0) K (thetaStarG mat tr σ (atS φ θ0) (atS ψ θ0) K K) ξ) ∂(stdPi K))) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n) (fun n W => momF (atS ψ (θ n W)) (gS mat tr σ φ ψ (θ n W) n K W) b)
      (momStar mat tr σ (atS φ θ0) (atS ψ θ0) K b) := by
  obtain ⟨hcl, hm⟩ := scalar_close_random mat tr σ hφ hψ K hθ
  have hB := momBdd_random_scalars mat tr σ hφ hψ K (tight_of_cvp hθ)
  have hG := Programs.GenX.good_frozen_of_jointPL mat tr σ (Programs.NoRank.jointPL_atS hψ θ0)
    (Programs.GenX.jointPL_phiFrozen_of mat tr σ (Programs.NoRank.jointPL_atS hφ θ0)) (le_refl K)
  refine ⟨fun p => Programs.StableDeg.convDeg_of_weakTailUI hG.1 (fun f L hf ε hε => ?_) p
    (Programs.NoRank.weakTailUI_of_momBdd hB p), fun h L p hh => ?_, hm⟩
  · exact Programs.Stab.avg_limit_transfer _ _ hcl _
      (hG.2 (fun u => ‖u‖ ^ 2) 1 1 Programs.Stab.pseudoLipschitz_normSq) hf _ (hG.2 f L 1 hf) ε hε
  · have h1 := Programs.NoRank.cvp_avg_jointPL hh hcl
      (m := fun n W => coefS ψ (θ n W) (gS mat tr σ φ ψ (θ n W) n K W))
      (cvp_append hθ fun b => hm b b.isLt.le) (Programs.NoRank.weakTailUI_of_good hG (2 * p + 1))
      (Programs.NoRank.weakTailUI_of_momBdd hB (2 * p + 1))
    have h2 := hG.2 _ _ p (pl_freeze hh (Fin.append θ0 fun c => momStar mat tr σ (atS φ θ0) (atS ψ θ0) K c))
    exact ((h1.add h2).congr_lim (zero_add _)).congr fun n W => sub_add_cancel _ _

#print axioms scalar_close_random
#print axioms master_random_scalars

end TensorEngine.ProgramsAS
