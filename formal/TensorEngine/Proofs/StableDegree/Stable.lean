/- Degree p test functions in the stable master theorem (round 4).

   `GenX.netsorGenM_master_frozen` (round 3) gives, with no rank hypothesis, convergence of every degree-1 average of the
   executed NETSOR⊤+ program (growth ‖u‖², so ms and inner products included). Here: degree p is equivalent to
   empirical uniform integrability of the (p+1)-th powers of the executed program's rows (`stable_master_degree`),
   which holds automatically when the program is rank stable (`tailUI_of_rankStable`, from
   `GenX.netsorGenM_master_deg`) and is the one extra hypothesis otherwise. Applied to T μP SGD steps of the MLP
   (`mlpT_degree`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Frozen
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlp
import TensorEngine.Proofs.Programs.General.X.MlpT
import TensorEngine.Proofs.StableDegree.Upgrade

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- **Degree p in the stable master theorem.** Under the hypotheses of `GenX.netsorGenM_master_frozen` (mean-square
    stable inputs, stable moment averages; no rank hypothesis), averages of every pseudo-Lipschitz test function of
    degree p of the executed program's G-vars converge in probability to the limit row map's expectation if and only
    if the (p+1)-th powers of the executed rows are empirically uniformly integrable in probability. -/
theorem stable_master_degree (hψ : GenX.JointPL ψ) {K : ℕ}
    (hφS : ∀ k < K, GenX.MsStab (φ k) (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, GenX.AvgStab (ψ b) (fun c : Fin b => GenX.momStar mat tr σ φ ψ K c)) (p : ℕ) :
    ConvDeg p (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
        (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K))
      ↔ TailUI (p + 1) (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  have hZ := (GenX.good_frozen mat tr σ hψ hφS (le_refl K)).1
  have h1 : ConvDeg 1 (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
      (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K)) :=
    fun f L hf ε hε => (GenX.netsorGenM_master_frozen mat tr σ hψ hφS hψS).1 f L hf ε hε
  exact ⟨fun h => tailUI_of_convDeg hZ p h, fun h => convDeg_of_tailUI hZ h1 p h⟩

/-- Degree 0 is contained in degree 1. -/
lemma pl_zero_to_one {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 0) :
    PseudoLipschitz f |L| 1 := fun u u' => by
  refine (Limits.PseudoLipschitz.abs_const hf u u').trans ?_
  have hs : (1 : ℝ) ≤ 1 + ‖u‖ + ‖u'‖ := by linarith [norm_nonneg u, norm_nonneg u']
  have := mul_nonneg (abs_nonneg L) (norm_nonneg (u - u'))
  rw [pow_zero, pow_one]
  nlinarith

/-- Under the hypotheses of the stable theorem, `TailUI (p+1)` is automatic for p ≤ 1 (round 3's degree 1 and the
    converse of the upgrade). -/
theorem tailUI_of_stable_le_one (hψ : GenX.JointPL ψ) {K : ℕ}
    (hφS : ∀ k < K, GenX.MsStab (φ k) (fun c : Fin k => GenX.momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, GenX.AvgStab (ψ b) (fun c : Fin b => GenX.momStar mat tr σ φ ψ K c)) {p : ℕ} (hp : p ≤ 1) :
    TailUI (p + 1) (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  have h1 : ConvDeg 1 (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws)
      (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K)) :=
    fun f L hf ε hε => (GenX.netsorGenM_master_frozen mat tr σ hψ hφS hψS).1 f L hf ε hε
  interval_cases p
  · refine (stable_master_degree mat tr σ φ ψ hψ hφS hψS 0).1 ?_
    exact fun f L hf ε hε => h1 f |L| (pl_zero_to_one hf) ε hε
  · exact (stable_master_degree mat tr σ φ ψ hψ hφS hψS 1).1 h1

/-- Degree-p convergence of a rank-stable program (the all-degree `GenX.netsorGenM_master_deg`), so TailUI of every order. -/
theorem tailUI_of_rankStable (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) (hRS : GenX.RankStableG mat tr σ φ ψ K) (p : ℕ) :
    TailUI (p + 1) (fun n Ws => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) := by
  have hOK := GenX.pivotsOK_of_rankStable mat tr σ hRS K
  have hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz
      (fun ξ => GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ c) L p := fun c => by
    obtain ⟨L, p, h⟩ := (GenX.locPL_stGM mat tr σ φ hφ K (GenX.thetaStarG mat tr σ φ ψ K K) c 0).pl_at
    exact ⟨L, p, h⟩
  exact tailUI_of_convDeg hZ p fun f L hf ε hε => GenX.netsorGenM_master_deg mat tr σ hφ hψ le_rfl hOK f L p hf ε hε

/-- **T μP SGD steps of the MLP, degree p.** The hypotheses of `GenX.mlpT_limit_free` (act, act', ℓ' Lipschitz, act'
    bounded; no pivot hypothesis): degree-p averages of the program's G-vars converge if and only if the (p+1)-th
    powers of the executed rows are empirically uniformly integrable. -/
theorem mlpT_degree {act dact dl : ℝ → ℝ} {B : ℝ} (ha : GenX.Lip act) (hd : GenX.Lip dact)
    (hB : ∀ x, |dact x| ≤ B) (hl : GenX.Lip dl) (η : ℝ) (T : ℕ) (p : ℕ) :
    ConvDeg p (fun n Ws => GenX.gvarsT (GenX.tMat T) (GenX.tTr T)
        (GenX.xM (fun _ => 1) (GenX.tPhi act dact dl η T) (GenX.tPsi act dact dl η T)) n (GenX.tK T) Ws)
        (GenX.zG (GenX.tMat T) (GenX.tTr T) (fun _ => 1) (GenX.tPhi act dact dl η T) (GenX.tK T)
          (GenX.thetaStarG (GenX.tMat T) (GenX.tTr T) (fun _ => 1) (GenX.tPhi act dact dl η T)
            (GenX.tPsi act dact dl η T) (GenX.tK T) (GenX.tK T)))
      ↔ TailUI (p + 1) (fun n Ws => GenX.gvarsT (GenX.tMat T) (GenX.tTr T)
        (GenX.xM (fun _ => 1) (GenX.tPhi act dact dl η T) (GenX.tPsi act dact dl η T)) n (GenX.tK T) Ws) :=
  stable_master_degree (GenX.tMat T) (GenX.tTr T) (fun _ => 1) (GenX.tPhi act dact dl η T)
    (GenX.tPsi act dact dl η T) (GenX.jointPL_tPsi (act := act) (dact := dact) (dl := dl) (η := η) (T := T) ha hd hl)
    (K := GenX.tK T) (fun _ _ => GenX.msStab_tPhi ha hd hB hl.continuous η T _)
    (fun _ _ => GenX.avgStab_tPsi ha hd hB hl.continuous η T _) p

end TensorEngine.Programs.StableDeg
