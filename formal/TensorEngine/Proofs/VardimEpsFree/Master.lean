import TensorEngine.Proofs.VardimEpsFree.Localization
import TensorEngine.Proofs.Programs.Muon.Limit
import TensorEngine.Proofs.Programs.Univ.Layered.Tail

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] {T : ℕ}

/-- P71 (6.4) permits any positive real power of the executed vector. -/
def empiricalAbsPower (S : Spec C) (N : C → ℕ) (W : WIdx S N → ℝ) (k : ℕ) (q : ℝ) : ℝ :=
  (∑ i, |outVec S N W k i| ^ q) / N (S.outputClass k)

theorem empiricalAbsPower_le_rowAverage (S : Spec C) (N : C → ℕ) (W : WIdx S N → ℝ)
    (k : Fin T) {q : ℝ} (hq : 0 < q) :
    empiricalAbsPower S N W k q ≤ empiricalAverage S N (execute S N W T) (S.outputClass k)
      (fun u => (1 + ‖u‖) ^ (⌈q⌉₊ + 1)) := by
  sorry

/-- P71 Thm 2 tests the executed CDC rows against the original program frozen at its own scalar limits. -/
structure FixedRatioFeedbackLimit (S : Spec C) (T : ℕ) (ρ : C → ℝ) (n : ℕ → C → ℕ) : Prop where
  average : ∀ (c : C) (ψ : (Fin T → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ}, Limits.PseudoLipschitz ψ Lψ pψ →
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ)
      ((S.freeze (S.alpha ρ)).realLimit ρ c ψ)
  moment : ∀ b < T, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (S.alpha ρ b)
  tight : ∀ k < T, ∀ q : ℝ, 0 < q → Tight (fun m => law S (n m)) (fun m W => empiricalAbsPower S (n m) W k q)

variable [Fintype C] {S : Spec C} {ρ : C → ℝ} {r L : ℝ} {p : ℕ} {ν : ℕ → ℕ} {n : ℕ → C → ℕ}

/-- P71 Thm 2 gives the rank-free fixed-ratio probability form of TP III thm:PLNetsorT+MasterTheoremVarDim [A:366-379]. -/
theorem local_feedback_master_real_ratios (P : LocalFeedbackPLProgram S T (S.alpha ρ) r L p)
    (hρ : ∀ c, 0 < ρ c) (hν : Tendsto ν atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) :
    FixedRatioFeedbackLimit S T ρ n := by
  let α := S.alpha ρ
  let Q := S.projectMoments α r
  obtain ⟨hQ, hexit, heq⟩ := localize_moment_feedback P hρ hν hn
  have hcenter (b : ℕ) : projectMoment (α b) r (Q.alpha ρ b) = α b := by
    rw [alpha_projectMoments S ρ P.radius_pos.le b]
    change projectMoment (α b) r (α b) = α b
    apply projectMoment_of_mem
    simpa only [sub_self, abs_zero] using P.radius_pos.le
  have havg (c : C) (ψ : (Fin T → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
      CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ)
        ((S.freeze α).realLimit ρ c ψ) := by
    have hstar := cvp_of_reference_width Q (fun N W => empiricalAverage Q N (execute Q N W T) c ψ)
      ((Q.freeze (Q.alpha ρ)).realLimit ρ c ψ) hρ
      (fun N hN => (netsor_plus_master_vardim_real_feedback_pl Q hQ ρ hρ c ψ hψ N hN).1) hν hn
    have hlim := realLimit_projectMoments_freeze S α (Q.alpha ρ) α r ρ (fun b _ => hcenter b) c ψ
    apply GenX.Muon.cvp_of_eq_on (hstar.congr_lim hlim) hexit
    intro m W hW
    exact congrArg (fun G => empiricalAverage S (n m) G c ψ) (heq m W hW).1
  refine ⟨havg, fun b hb => ?_, fun k hk q hq => ?_⟩
  · exact GenX.Muon.cvp_of_eq_on (projected_outMoment_cvp P hρ hν hn b hb) hexit
      (fun m W hW => (heq m W hW).2 b hb)
  · have h := havg (S.outputClass k) _ (Limits.pseudoLipschitz_one_add_norm_pow (k := T) ⌈q⌉₊)
    exact Tight.mono (Eventually.of_forall fun m W => empiricalAbsPower_le_rowAverage S (n m) W ⟨k, hk⟩ hq)
      (Programs.Univ.cvp_tight h)

#print axioms local_feedback_master_real_ratios

end TensorEngine.VardimReal
