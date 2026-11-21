import TensorEngine.Proofs.VardimEpsFree.Localization
import TensorEngine.Proofs.VardimEpsFree.Vectors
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

/-- The power uses the scaled nonlinear vector actually passed to the matrix. -/
def empiricalInputAbsPower (S : Spec C) (N : C → ℕ) (W : WIdx S N → ℝ) (k : ℕ) (q : ℝ) : ℝ :=
  (∑ i : Fin (N (S.inputClass k)), |input S N (execute S N W k) i| ^ q) / N (S.inputClass k)

theorem empiricalAbsPower_le_stackedAverage (S : Spec C) (N : C → ℕ) (W : WIdx S N → ℝ)
    (k : Fin T) {q : ℝ} (hq : 0 < q) :
    empiricalAbsPower S N W k q ≤ stackedAverage (T := T) S N W (S.outputClass k)
      (fun u => (1 + ‖u‖) ^ (⌈q⌉₊ + 1)) ∧
    empiricalInputAbsPower S N W k q ≤ stackedAverage (T := T) S N W (S.inputClass k)
      (fun u => (1 + ‖u‖) ^ (⌈q⌉₊ + 1)) := by
  sorry

/-- P71 Thm 2 tests the executed CDC rows against the original program frozen at its own scalar limits. -/
structure FixedRatioFeedbackLimit (S : Spec C) (T : ℕ) (ρ : C → ℝ) (n : ℕ → C → ℕ) : Prop where
  average : ∀ (c : C) (ψ : (Fin (T + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ}, Limits.PseudoLipschitz ψ Lψ pψ →
    CvP (fun m => law S (n m)) (fun m W => stackedAverage S (n m) W c ψ)
      ((S.freeze (S.alpha ρ)).realLimit ρ c (fun u => ψ (stackedRow S c (S.alpha ρ) u)))
  moment : ∀ b < T, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (S.alpha ρ b)
  tight : ∀ k < T, ∀ q : ℝ, 0 < q →
    Tight (fun m => law S (n m)) (fun m W => empiricalAbsPower S (n m) W k q) ∧
    Tight (fun m => law S (n m)) (fun m W => empiricalInputAbsPower S (n m) W k q)

variable [Fintype C] {S : Spec C} {ρ : C → ℝ} {r L : ℝ} {p : ℕ} {ν : ℕ → ℕ} {n : ℕ → C → ℕ}

/-- P71 Thm 2 gives PL-test convergence in probability for the Gaussian `Spec` with G9a's frozen limit.
    See TP III `setup:netsortVarDim` [A:311] and [A:366–379]. Identification with `defn:ZVarDim` [A:321] is open in G3. -/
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
  have havg (c : C) (ψ : (Fin (T + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ}
      (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
      CvP (fun m => law S (n m)) (fun m W => stackedAverage S (n m) W c ψ)
        ((S.freeze α).realLimit ρ c (fun u => ψ (stackedRow S c α u))) := by
    let test (u : Fin T → ℝ) := ψ (stackedRow Q c (Q.alpha ρ) u)
    have hstar := cvp_of_reference_width Q (fun N W => stackedAverage Q N W c ψ)
      ((Q.freeze (Q.alpha ρ)).realLimit ρ c test) hρ
      (fun N hN => stackedAverage_cvp hQ ρ hρ c hψ N hN) hν hn
    have htest : test = fun u => ψ (stackedRow S c α u) :=
      funext fun u => congrArg ψ (stackedRow_projectMoments S α (Q.alpha ρ) α r
        (fun b _ => hcenter b) c u)
    have hlim := (realLimit_projectMoments_freeze S α (Q.alpha ρ) α r ρ (fun b _ => hcenter b) c test).trans
      (congrArg (fun f => (S.freeze α).realLimit ρ c f) htest)
    apply GenX.Muon.cvp_of_eq_on (hstar.congr_lim hlim) hexit
    intro m W hW
    obtain ⟨hG, hm⟩ := heq m W hW
    have hread : ∀ b < T, projectMoment (α b) r (outMoment Q (n m) W b) = outMoment S (n m) W b :=
      fun b hb => (projectMoment_of_mem (hW b hb).le).trans (hm b hb).symm
    have htestW : (fun u : Fin T → ℝ => ψ (stackedRow Q c (outMoment Q (n m) W) u)) =
        fun u => ψ (stackedRow S c (outMoment S (n m) W) u) :=
      funext fun u => congrArg ψ (stackedRow_projectMoments S α _ _ r hread c u)
    change empiricalAverage S (n m) (execute S (n m) W T) c _ =
      empiricalAverage S (n m) (execute Q (n m) W T) c _
    rw [hG, htestW]
  refine ⟨havg, fun b hb => ?_, fun k hk q hq => ?_⟩
  · exact GenX.Muon.cvp_of_eq_on (projected_outMoment_cvp P hρ hν hn b hb) hexit
      (fun m W hW => (heq m W hW).2 b hb)
  · have h (c : C) := Programs.Univ.cvp_tight
      (havg c _ (Limits.pseudoLipschitz_one_add_norm_pow (k := T + T) ⌈q⌉₊))
    have hle (m : ℕ) (W : WIdx S (n m) → ℝ) := empiricalAbsPower_le_stackedAverage S (n m) W ⟨k, hk⟩ hq
    exact ⟨Tight.mono (Eventually.of_forall fun m W => (hle m W).1) (h (S.outputClass k)),
      Tight.mono (Eventually.of_forall fun m W => (hle m W).2) (h (S.inputClass k))⟩

#print axioms local_feedback_master_real_ratios

end TensorEngine.VardimReal
