/- NETSOR⊤+ without rank stability: the empirical pivots of a bounded-moment prefix.

   When the stage-u executed array has bounded moments, the executed program is close to the frozen one
   (`close_of_momBdd`), so the empirical Gram matrix of the inputs of the first u uses converges to the limit Gram
   matrix (`empGram_cvp`: averages of a jointly pseudo-Lipschitz product of two inputs along close arrays,
   `cvp_avg_jointPL`, and the frozen array's master theorem). The empirical pivot of use u then converges to the
   limit pivot as soon as every earlier pivot of its class is nonzero in the limit or zero with probability → 1
   (`empPivot_cvp`, `cholRec_cvp_deg`), and its inverse is bounded in probability (`bddInProb_inv_empPivot`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.NoRank.Close

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open GenX (Plx plx_const plx_coord JointPL)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The input σ_a φ_a(m_(<a); u_(<a)) of use a ≤ u, as a pseudo-Lipschitz function of the stacked (m, u). -/
lemma plx_inp_stacked (hφ : JointPL φ) {a u : ℕ} (ha : a ≤ u) :
    Plx (stacked fun (m z : Fin u → ℝ) =>
      σ a * φ a (fun b : Fin a => m (Fin.castLE ha b)) (fun c : Fin a => z (Fin.castLE ha c))) := by
  obtain ⟨L, p, hpl⟩ := hφ a
  have hP := LocPL.comp_pl hpl (Θ := ℝ) (θ₀ := 0) (F := fun j _ v => (Fin.append
    (fun b : Fin a => v (Fin.castAdd u (Fin.castLE ha b))) (fun c : Fin a => v (Fin.natAdd u (Fin.castLE ha c)))
      : Fin (a + a) → ℝ) j) fun j => by
    refine Fin.addCases (fun b => ?_) (fun c => ?_) j
    · simp only [Fin.append_left]
      exact plx_coord _
    · simp only [Fin.append_right]
      exact plx_coord _
  simpa only [Fin.append_left, Fin.append_right] using (plx_const (σ a)).mul hP

/-- The input σ_a φ_a(m0_(<a); u_(<a)) of use a ≤ u at fixed moments, as a pseudo-Lipschitz function of the row. -/
lemma plx_inp (hφ : JointPL φ) {a u : ℕ} (ha : a ≤ u) (m0 : Fin u → ℝ) :
    Plx fun z : Fin u → ℝ => σ a * φ a (fun b : Fin a => m0 (Fin.castLE ha b)) (fun c : Fin a => z (Fin.castLE ha c)) := by
  obtain ⟨L, p, hpl⟩ := hφ.pl_moments a (fun b : Fin a => m0 (Fin.castLE ha b))
  exact (plx_const (σ a)).mul (LocPL.comp_pl hpl (F := fun c _ z => z (Fin.castLE ha c)) fun c => plx_coord _)

variable {φ ψ}

/-- **The empirical Gram matrix of a bounded-moment prefix converges to the limit Gram matrix.** -/
lemma empGram_cvp (hφ : JointPL φ) (hψ : JointPL ψ) {K u : ℕ} (hu : u ≤ K)
    (hB : MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n u Ws)) (a b : ℕ) :
    CvP (fun n => matsLaw M n)
      (fun n Ws => GenX.empGram (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n u Ws) a b)
      (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) a b) := by
  by_cases hab : a ≤ u ∧ b ≤ u
  swap
  · have hz : ∀ c, ¬ c ≤ u → ∀ n (Ws : Idx M n → ℝ), GenX.xin (GenX.xM σ φ ψ)
        (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n u Ws) c = 0 := fun c hc n Ws => by
      simp [GenX.xin, hc]
    have hz' : ∀ c, ¬ c ≤ u → ∀ v : Fin u → ℝ,
        GenX.inpM σ φ (GenX.thetaStarG mat tr σ φ ψ K u) u c v = 0 := fun c hc v => by
      simp [GenX.inpM, hc]
    rw [not_and_or] at hab
    have hlim : GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) a b = 0 := by
      unfold GenX.gramG
      rcases hab with h | h
      · simp [hz' a h]
      · simp [hz' b h]
    rw [hlim]
    refine CvP.congr (fun n Ws => ?_) (CvP.const 0)
    unfold GenX.empGram ip
    rcases hab with h | h
    · simp [hz a h]
    · simp [hz b h]
  obtain ⟨ha, hb⟩ := hab
  obtain ⟨hcl, hm⟩ := close_of_momBdd mat tr σ φ ψ hφ hψ hu hB
  have hφF : JointPL (GenX.phiFrozen mat tr σ φ ψ K) := GenX.jointPL_phiFrozen_of mat tr σ hφ
  have hG := GenX.good_frozen_of_jointPL mat tr σ hψ hφF hu
  set m0 : Fin u → ℝ := fun c => GenX.momStar mat tr σ φ ψ K c with hm0
  set h : (Fin u → ℝ) → (Fin u → ℝ) → ℝ := fun m z =>
    (σ a * φ a (fun c : Fin a => m (Fin.castLE ha c)) (fun c : Fin a => z (Fin.castLE ha c))) *
      (σ b * φ b (fun c : Fin b => m (Fin.castLE hb c)) (fun c : Fin b => z (Fin.castLE hb c))) with hh
  obtain ⟨L, p, hpl⟩ := ((plx_inp_stacked σ φ hφ ha).mul (plx_inp_stacked σ φ hφ hb)).pl
  obtain ⟨L0, p0, hpl0⟩ := ((plx_inp σ φ hφ ha m0).mul (plx_inp σ φ hφ hb m0)).pl
  have hA := cvp_avg_jointPL (h := h) hpl (m := fun n Ws (c : Fin u) =>
    GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n u Ws) c) (m0 := m0) hcl (fun c => hm c c.isLt.le)
    (weakTailUI_of_good hG (2 * p + 1)) (weakTailUI_of_momBdd hB (2 * p + 1))
  have hF : CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, h m0
      (GenX.gvarsT mat tr (GenX.xM σ (GenX.phiFrozen mat tr σ φ ψ K) ψ) n u Ws i)) / n)
      (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u) a b) := by
    refine CvP.congr_lim ?_ (hG.2 (h m0) L0 p0 hpl0)
    unfold GenX.gramG
    congr 1
    funext ξ
    simp only [GenX.inpM, dif_pos ha, dif_pos hb, hh]
    congr 3 <;> funext c <;> exact (GenX.pg_star4_eq mat tr σ φ ψ (K := K) (k := u)
      (lt_of_lt_of_le c.isLt (by first | exact ha | exact hb))).symm
  refine CvP.congr_lim (zero_add _) (CvP.congr (fun n Ws => ?_) (hA.add hF))
  rw [sub_add_cancel]
  unfold GenX.empGram ip
  refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
  rw [GenX.xin_xM σ φ ψ _ ha, GenX.xin_xM σ φ ψ _ hb]
  rfl

/-- **The empirical pivot of use u converges to the limit pivot** when the stage-u array has bounded moments and
    every earlier pivot of its class is nonzero in the limit or zero with probability → 1. -/
lemma empPivot_cvp (hφ : JointPL φ) (hψ : JointPL ψ) {K u : ℕ} (hu : u ≤ K)
    (hB : MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n u Ws))
    (hOK : ∀ v < u, cls mat tr v = cls mat tr u →
      cholRec (cls mat tr) (GenX.gramG mat tr σ φ v (GenX.thetaStarG mat tr σ φ ψ K v)) v v ≠ 0 ∨
        Tendsto (fun n => matsLaw M n {Ws | GenX.empPivot mat tr σ φ ψ n v Ws ≠ 0}) atTop (𝓝 0)) :
    CvP (fun n => matsLaw M n) (fun n Ws => GenX.empPivot mat tr σ φ ψ n u Ws)
      (cholRec (cls mat tr) (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u)) u u) := by
  refine cholRec_cvp_deg (μ := fun n => matsLaw M n) (cls mat tr)
    (fun n Ws => GenX.empGram (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n u Ws))
    (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u)) (empGram_cvp mat tr σ hφ hψ hu hB) u
    (fun v hv hc => ?_) u
  rw [cholRec_congr (cls mat tr) v (fun c d hc hd => GenX.gramGM_stage mat tr σ hφ hv.le hc hd) v]
  simp only [GenX.empPivot_stage mat tr σ φ ψ hv.le]
  exact hOK v hv hc

/-- **The inverse empirical pivot is bounded in probability**, under the hypotheses of `empPivot_cvp` and when the
    pivot of use u itself is nonzero in the limit or zero with probability → 1. -/
lemma bddInProb_inv_empPivot (hφ : JointPL φ) (hψ : JointPL ψ) {K u : ℕ} (hu : u ≤ K)
    (hB : MomBdd (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n u Ws))
    (hOK : ∀ v < u, cls mat tr v = cls mat tr u →
      cholRec (cls mat tr) (GenX.gramG mat tr σ φ v (GenX.thetaStarG mat tr σ φ ψ K v)) v v ≠ 0 ∨
        Tendsto (fun n => matsLaw M n {Ws | GenX.empPivot mat tr σ φ ψ n v Ws ≠ 0}) atTop (𝓝 0))
    (hu0 : cholRec (cls mat tr) (GenX.gramG mat tr σ φ u (GenX.thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 ∨
        Tendsto (fun n => matsLaw M n {Ws | GenX.empPivot mat tr σ φ ψ n u Ws ≠ 0}) atTop (𝓝 0)) :
    Stab.BddInProb fun n Ws => (GenX.empPivot mat tr σ φ ψ n u Ws)⁻¹ :=
  Stab.bddInProb_of_tendsto _ (inv_pivot_cvp_deg (empPivot_cvp mat tr σ hφ hψ hu hB hOK) hu0)

end TensorEngine.Programs.NoRank
