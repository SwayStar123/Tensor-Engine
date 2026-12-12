import TensorEngine.Proofs.Programs.Degenerate.Bridge

open MeasureTheory

noncomputable section

namespace TensorEngine.Rate

open Programs Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {I : (ℕ → ENNReal) → Prop}

lemma rankStableI_of_nonDegenerate {K : ℕ} (h : NonDegenerateG mat tr σ φ ψ K) : RankStableI I mat tr σ φ ψ K :=
  fun u j huj hjK hm h0 => absurd h0 (h u j huj hjK hm)

lemma rankStableI_of_degMomentFree (hI : I fun _ => 0) (hφ : JointPL φ) (hψ : JointPL ψ) {K : ℕ}
    (hMF : DegMomentFree mat tr σ φ ψ K) : RankStableI I mat tr σ φ ψ K := by
  intro u j huj hjK _ h0
  obtain ⟨β, hβ⟩ := exact_of_momentFree mat tr σ hφ hψ hMF u (huj.trans hjK) h0
  refine (congrArg I (funext fun n => ?_)).mpr hI
  have he : {Ws : Idx M n → ℝ | empPivot mat tr σ φ ψ n u Ws ≠ 0} = ∅ := by
    ext Ws
    simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_not]
    exact empPivot_eq_zero_of_rel mat tr σ φ ψ Ws β (hβ n Ws)
  rw [he, measure_empty]

lemma rankStableG_of_rankStableI {s : ℕ} (hI : RateIdeal I s) {K : ℕ} (h : RankStableI I mat tr σ φ ψ K) :
    RankStableG mat tr σ φ ψ K :=
  fun u j huj hjK hm h0 => hI.null (h u j huj hjK hm h0)

/-- **General NETSOR⊤ master theorem at every polynomial order** for pseudo-Lipschitz φ and ψ. -/
theorem netsor_general_master_fast {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (K : ℕ) {ψ : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : Limits.PseudoLipschitz ψ L p) (ε : ℝ) (hε : 0 < ε) :
    FastRate fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n
      - ∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)|} := by
  have hφ' := jointPL_phiMF φ hφ
  have hOK := pivotsOKI_of_rankStableI mat tr σ
    (rankStableI_of_degMomentFree (I := FastRate) mat tr σ FastRate.zero hφ' jointPL_psi0
      (degMomentFree_of_momentFree mat tr σ _ _ (momentFree_phiMF φ) K)) K
  simp_rw [gvarsT_eq_genX mat tr σ φ, zG_eq_genX mat tr σ φ K]
  exact netsorGenM_master_fast mat tr σ hφ' jointPL_psi0 le_rfl hOK ψ L p hψ ε hε

/-- **General NETSOR⊤ master theorem at rate n⁻²** for pseudo-Lipschitz φ and ψ. -/
theorem netsor_general_master_invSq {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (K : ℕ) {ψ : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hψ : Limits.PseudoLipschitz ψ L p) (ε : ℝ) (hε : 0 < ε) :
    InvSqRate fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n
      - ∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)|} :=
  (netsor_general_master_fast mat tr σ hφ K hψ ε hε).invSqRate

end TensorEngine.Rate
