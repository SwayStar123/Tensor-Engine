/- Random initial scalars, the limit (P67 §8, Theorem 2 second half): if θ_n → θ° in probability (θ° deterministic,
   no rate, any dependence on the matrices), the program executed at θ_n has the limits of the program at θ°. The
   executed G-vars have bounded moments (`momBdd_random_scalars`); by induction over instructions they stay close in
   mean square to the frozen program at θ° (`scalar_close_random`, the instance of `GenX.frozen_close_upto` whose
   executed program reads θ_n(W)): the coefficient vectors (θ_n, m) converge to (θ°, m*), and a jointly
   pseudo-Lipschitz map is stable along arrays with tight tails (`msToZero_jointPL`, `cvp_avg_jointPL`). The frozen
   program obeys the master theorem at θ°, so every pseudo-Lipschitz test, every jointly pseudo-Lipschitz test of
   ((scalars, moments), row) and every moment converge (`master_random_scalars`). -/
import TensorEngine.Proofs.Programs.NoRank.Close
import TensorEngine.Proofs.Programs.NoRank.ScalarTight

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open ProgramsAS (atS joinS joinS_append JointPLS gS coefS pl_freeze)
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
  have h := GenX.cvp_comp_vec (c := fun v => ‖v - θ0‖) hθ (by fun_prop)
  simp only [sub_self, norm_zero] at h
  refine Tight.mono (Eventually.of_forall fun n W => ?_)
    ((Stab.bddInProb_of_tendsto 0 h).add (Programs.tight_const ‖θ0‖))
  linarith [norm_le_insert' (θ n W) θ0]

variable {M r : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- **The program at random scalars θ_n → θ° stays close to the frozen program at θ°**: every G-var column is close
in mean square and every moment converges to the limit moment of the program at θ°. -/
theorem scalar_close_random (hφ : JointPLS φ) (hψ : JointPLS ψ) (K : ℕ) {θ : ∀ n, (Idx M n → ℝ) → Fin r → ℝ}
    {θ0 : Fin r → ℝ} (hθ : ∀ i, CvP (fun n => matsLaw M n) (fun n W => θ n W i) (θ0 i)) :
    (∀ s : Fin K, Stab.MsToZero (fun n W i =>
      GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ (atS φ θ0) (atS ψ θ0) K) (atS ψ θ0)) n K W i s
        - gS mat tr σ φ ψ (θ n W) n K W i s)) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n) (fun n W => GenX.momF (atS ψ (θ n W)) (gS mat tr σ φ ψ (θ n W) n K W) b)
      (GenX.momStar mat tr σ (atS φ θ0) (atS ψ θ0) K b) := by
  have hφ0 := jointPL_atS hφ θ0
  have hψ0 := jointPL_atS hψ θ0
  have hGF : ∀ k ≤ K, GenX.Good
      (fun n W => GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ (atS φ θ0) (atS ψ θ0) K) (atS ψ θ0)) n k W) (GenX.zG mat tr σ (atS φ θ0) k (GenX.thetaStarG mat tr σ (atS φ θ0) (atS ψ θ0) K k)) :=
    fun k hk => GenX.good_frozen_of_jointPL mat tr σ hψ0 (GenX.jointPL_phiFrozen_of mat tr σ hφ0) hk
  have hB := momBdd_random_scalars mat tr σ hφ hψ K (tight_of_cvp hθ)
  refine GenX.frozen_close_upto mat tr σ (fun n W => atS φ (θ n W)) (fun n W => atS ψ (θ n W))
    (Stab.opNormBound_holds M) le_rfl
    (fun b hb => GenX.frozen_mom_lln mat tr σ (hGF b hb) (LocPL.of_pl (hψ0.pl_moments b _).choose_spec.choose_spec))
    (fun k hk m cols hm => ?_) fun b hb m cols hm => ?_
  · obtain ⟨L, p, hpl⟩ := hφ k
    simpa only [joinS_append] using msToZero_jointPL (h := joinS φ k) hpl cols (cvp_append hθ hm)
      (weakTailUI_of_good (hGF k hk.le) (2 * p + 1))
      (weakTailUI_of_momBdd (momBdd_stage mat tr _ hk.le hB) (2 * p + 1))
  · obtain ⟨L, p, hpl⟩ := hψ b
    simpa only [joinS_append] using cvp_avg_jointPL (h := joinS ψ b) hpl cols (cvp_append hθ hm)
      (weakTailUI_of_good (hGF b hb) (2 * p + 1)) (weakTailUI_of_momBdd (momBdd_stage mat tr _ hb hB) (2 * p + 1))

/-- **NETSOR⊤+ master theorem with random initial scalars θ_n → θ° in probability** (P67 Theorem 2, §8; no rate, any
dependence on the matrices, no rank hypothesis): at every degree, every pseudo-Lipschitz test, every jointly
pseudo-Lipschitz test of ((scalars, moments), row) and every moment converge to the limits of the program at θ°. -/
theorem master_random_scalars (hφ : JointPLS φ) (hψ : JointPLS ψ) (K : ℕ) {θ : ∀ n, (Idx M n → ℝ) → Fin r → ℝ}
    {θ0 : Fin r → ℝ} (hθ : ∀ i, CvP (fun n => matsLaw M n) (fun n W => θ n W i) (θ0 i)) :
    (∀ p : ℕ, StableDeg.ConvDeg p (fun n W => gS mat tr σ φ ψ (θ n W) n K W)
        (GenX.zG mat tr σ (atS φ θ0) K (GenX.thetaStarG mat tr σ (atS φ θ0) (atS ψ θ0) K K))) ∧
    (∀ (h : (Fin (r + K) → ℝ) → (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz (stacked h) L p →
      CvP (fun n => matsLaw M n)
        (fun n W => (∑ i, h (coefS ψ (θ n W) (gS mat tr σ φ ψ (θ n W) n K W)) (gS mat tr σ φ ψ (θ n W) n K W i)) / n)
        (∫ ξ, h (Fin.append θ0 fun c => GenX.momStar mat tr σ (atS φ θ0) (atS ψ θ0) K c)
          (GenX.zG mat tr σ (atS φ θ0) K (GenX.thetaStarG mat tr σ (atS φ θ0) (atS ψ θ0) K K) ξ) ∂(stdPi K))) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n) (fun n W => GenX.momF (atS ψ (θ n W)) (gS mat tr σ φ ψ (θ n W) n K W) b)
      (GenX.momStar mat tr σ (atS φ θ0) (atS ψ θ0) K b) := by
  obtain ⟨hcl, hm⟩ := scalar_close_random mat tr σ hφ hψ K hθ
  have hB := momBdd_random_scalars mat tr σ hφ hψ K (tight_of_cvp hθ)
  have hG := GenX.good_frozen_of_jointPL mat tr σ (jointPL_atS hψ θ0)
    (GenX.jointPL_phiFrozen_of mat tr σ (jointPL_atS hφ θ0)) (le_refl K)
  refine ⟨fun p => StableDeg.convDeg_of_weakTailUI hG.1 (fun f L hf ε hε => ?_) p
    (weakTailUI_of_momBdd hB p), fun h L p hh => ?_, hm⟩
  · exact Stab.avg_limit_transfer _ _ hcl _
      (hG.2 (fun u => ‖u‖ ^ 2) 1 1 Stab.pseudoLipschitz_normSq) hf _ (hG.2 f L 1 hf) ε hε
  · have h1 := cvp_avg_jointPL hh hcl
      (m := fun n W => coefS ψ (θ n W) (gS mat tr σ φ ψ (θ n W) n K W))
      (cvp_append hθ fun b => hm b b.isLt.le) (weakTailUI_of_good hG (2 * p + 1))
      (weakTailUI_of_momBdd hB (2 * p + 1))
    have h2 := hG.2 _ _ p (pl_freeze hh (Fin.append θ0 fun c => GenX.momStar mat tr σ (atS φ θ0) (atS ψ θ0) K c))
    exact ((h1.add h2).congr_lim (zero_add _)).congr fun n W => sub_add_cancel _ _

#print axioms scalar_close_random
#print axioms master_random_scalars

end TensorEngine.Programs.NoRank
