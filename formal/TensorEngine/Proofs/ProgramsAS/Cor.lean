/- Corollaries of the rate-ideal master theorem: NETSOR⊤+ with bad events in a rate ideal and almost surely
   (`netsor_moment_master_rate`), the general NETSOR⊤ master theorem almost surely at rate n⁻²
   (`netsor_general_master_as`) and for BP-like programs with TP2's Gaussian limit (`netsor_bplike_master_as`),
   and one SGD step / T SGD steps of an MLP with rate n⁻² and a.s. (`netsor_mlp_sgd_step_rate`,
   `netsor_mlp_t_steps_as`), stated as the generated claims. Rate n⁻² gives complete convergence (`invSq_summable`),
   hence a.s. under every coupling of the widths (`ae_tendsto_of_summable`). -/
import TensorEngine.Generated.ProgramsAS
import TensorEngine.Proofs.Programs.Degenerate.BPLike
import TensorEngine.Proofs.Programs.Degenerate.Kernel
import TensorEngine.Proofs.Programs.Rate.Rank
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Rate

section Helpers

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
  {X : ∀ n, Ω n → ℝ} {c : ℝ}

/-- Bad events of probability O(n⁻²) at every ε have a finite sum. -/
theorem summable_of_invSq (h : ∀ ε > 0, InvSqRate fun n => μ n {x | ε ≤ |X n x - c|}) :
    ∀ ε > 0, ∑' n, μ n {x | ε ≤ |X n x - c|} ≠ ⊤ :=
  fun ε hε => invSq_summable (fun _ => prob_le_one) (h ε hε)

/-- A.s. convergence under any coupling from bad events of probability O(n⁻²). -/
theorem ae_tendsto_of_invSq (h : ∀ ε > 0, InvSqRate fun n => μ n {x | ε ≤ |X n x - c|})
    {Ω' : Type*} [MeasurableSpace Ω'] (P : Measure Ω') (W : ∀ n, Ω' → Ω n) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = μ n) : ∀ᵐ ω ∂P, Tendsto (fun n => X n (W n ω)) atTop (𝓝 c) :=
  ae_tendsto_of_summable (summable_of_invSq h) P W hW hlaw

/-- The same simultaneously for the finitely many indices b ≤ K. -/
theorem ae_all_tendsto_of_invSq {K : ℕ} {X : ℕ → ∀ n, Ω n → ℝ} {c : ℕ → ℝ}
    (h : ∀ b ≤ K, ∀ ε > 0, InvSqRate fun n => μ n {x | ε ≤ |X b n x - c b|})
    {Ω' : Type*} [MeasurableSpace Ω'] (P : Measure Ω') (W : ∀ n, Ω' → Ω n) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = μ n) : ∀ᵐ ω ∂P, ∀ b ≤ K, Tendsto (fun n => X b n (W n ω)) atTop (𝓝 (c b)) := by
  refine ae_all_iff.2 fun b => ?_
  by_cases hb : b ≤ K
  · exact (ae_tendsto_of_invSq (h b hb) P W hW hlaw).mono fun ω h _ => h
  · exact Eventually.of_forall fun ω h => absurd h hb

end Helpers

open Programs.GenX (mlpMat mlpTr mlpPhi mlpPsi xM gvarsT thetaStarG zG momF pg tK tMat tTr tPhi tPsi jointPL_mlpPhi
  jointPL_mlpPsi mlp_nonDegenerate jointPL_tPhi jointPL_tPsi mlpT_nonDegenerate)

/-- NETSOR⊤+ with bad events in a rate ideal. -/
theorem netsor_moment_master_rate : netsor_moment_master_rate_identity := by
  intro M mat tr σ φ ψ hφ hψ K
  refine ⟨fun I hI hR => ⟨fun f L p hf ε hε => ?_, fun b hb ε hε => ?_⟩, fun hR Ω _ P W hW hlaw => ?_⟩
  · exact netsorGenM_master_I mat tr σ hI hφ hψ le_rfl (pivotsOKI_of_rankStableI mat tr σ hR K) f L p hf ε hε
  · exact netsorGenM_moments_I mat tr σ hI hφ hψ K (pivotsOKI_of_rankStableI mat tr σ hR K) hb ε hε
  · have hS := rateIdeal_summableRate
    have hOK := pivotsOKI_of_rankStableI mat tr σ hR K
    refine ⟨fun f L p hf => ae_tendsto_of_summable (μ := fun n => Programs.matsLaw M n)
      (X := fun n Ws => (∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n) (fun ε hε => ?_) P W hW hlaw, ?_⟩
    · exact netsorGenM_master_I mat tr σ hS hφ hψ le_rfl hOK f L p hf ε hε
    · refine ae_all_iff.2 fun b => ?_
      by_cases hb : b ≤ K
      · refine (ae_tendsto_of_summable (μ := fun n => Programs.matsLaw M n)
          (X := fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b) (fun ε hε => ?_) P W hW hlaw).mono
          fun ω h _ => h
        exact netsorGenM_moments_I mat tr σ hS hφ hψ K hOK hb ε hε
      · exact Eventually.of_forall fun ω h => absurd h hb

/-- **General NETSOR⊤ master theorem, almost surely at rate n⁻².** -/
theorem netsor_general_master_as : TensorEngine.netsor_general_master_as_identity := by
  intro M mat tr σ φ hφ K ψ L p hψ
  have hMF := Programs.momentFree_phiMF φ
  have hφ' := Programs.jointPL_phiMF φ hφ
  have hOK := pivotsOKI_of_rankStableI mat tr σ
    (rankStableI_of_degMomentFree (I := InvSqRate) mat tr σ rateIdeal_invSqRate hφ' Programs.jointPL_psi0
      (Programs.GenX.degMomentFree_of_momentFree mat tr σ _ _ hMF K)) K
  have h : ∀ ε > 0, InvSqRate fun n => Programs.matsLaw M n {Ws | ε ≤ |(∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n
      - ∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ) ∂(Programs.stdPi K)|} := by
    intro ε hε
    have := netsorGenM_master_I mat tr σ rateIdeal_invSqRate hφ' Programs.jointPL_psi0 le_rfl hOK ψ L p hψ ε hε
    simp_rw [Programs.gvarsT_eq_genX mat tr σ φ, Programs.zG_eq_genX mat tr σ φ K]
    exact this
  exact ⟨h, fun P W hW hlaw => ae_tendsto_of_invSq (μ := fun n => Programs.matsLaw M n)
    (X := fun n Ws => (∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n) h P W hW hlaw⟩

/-- **TP2's BP-like NETSOR⊤ master theorem, almost surely at rate n⁻²**: no Ż terms, Gaussian limit. -/
theorem netsor_bplike_master_as : TensorEngine.netsor_bplike_master_as_identity := by
  intro M mat tr σ φ rd hφ K hBP
  have hz := Programs.zG_bplike mat tr σ φ rd hφ hBP
  refine ⟨fun s t => (Programs.thetaStarG_cfree mat tr σ φ rd hφ hBP K le_rfl s t).2,
    Programs.limit_kernel_free (Programs.cls mat tr) σ φ hφ K, fun ψ L p hψ => ?_⟩
  have h := netsor_general_master_as mat tr σ φ hφ K ψ L p hψ
  simp only [hz] at h
  exact h

/-- **One μP SGD step of an MLP, rate n⁻² and almost surely.** -/
theorem netsor_mlp_sgd_step_rate : TensorEngine.netsor_mlp_sgd_step_rate_identity := by
  intro act dact dl ρ s η ha hd hl hact hdact hdl
  have hφ := jointPL_mlpPhi ρ s η ha hd hl
  have hψ := jointPL_mlpPsi ρ s η ha hd hl
  have hOK := pivotsOKI_of_rankStableI (I := InvSqRate) _ _ _
    (rankStableI_of_nonDegenerate _ _ _ (mlp_nonDegenerate ρ s η ha hd hl hact hdact hdl)) 7
  have h1 := fun f L p hf => netsorGenM_master_I _ _ _ rateIdeal_invSqRate hφ hψ le_rfl hOK f L p hf
  have h2 := fun b hb => netsorGenM_moments_I _ _ _ rateIdeal_invSqRate hφ hψ 7 hOK (b := b) hb
  exact ⟨h1, h2, fun P W hW hlaw => ⟨fun f L p hf => ae_tendsto_of_invSq (μ := fun n => Programs.matsLaw 5 n)
    (h1 f L p hf) P W hW hlaw, ae_all_tendsto_of_invSq (K := 7) (μ := fun n => Programs.matsLaw 5 n) h2 P W hW hlaw⟩⟩

/-- **T μP SGD steps of an MLP, rate n⁻² and almost surely.** -/
theorem netsor_mlp_t_steps_as : TensorEngine.netsor_mlp_t_steps_as_identity := by
  intro act dact dl η T ha hd hl hη hinj hdact hdact2 hdl hbd
  have hφ := jointPL_tPhi (η := η) (T := T) ha hd hl
  have hψ := jointPL_tPsi (η := η) (T := T) ha hd hl
  have hOK := pivotsOKI_of_rankStableI (I := InvSqRate) (tMat T) (tTr T) (fun _ => 1)
    (rankStableI_of_nonDegenerate (tMat T) (tTr T) (fun _ => 1) (mlpT_nonDegenerate ha hd hl hη hinj hdact hdact2 hdl hbd)) (tK T)
  have h1 := fun f L p hf => netsorGenM_master_I (tMat T) (tTr T) (fun _ => 1) rateIdeal_invSqRate hφ hψ le_rfl hOK f L p hf
  have h2 := fun b hb => netsorGenM_moments_I (tMat T) (tTr T) (fun _ => 1) rateIdeal_invSqRate hφ hψ (tK T) hOK (b := b) hb
  exact ⟨h1, h2, fun P W hW hlaw => ⟨fun f L p hf => ae_tendsto_of_invSq (μ := fun n => Programs.matsLaw (tK T + 1) n)
    (h1 f L p hf) P W hW hlaw,
    ae_all_tendsto_of_invSq (K := tK T) (μ := fun n => Programs.matsLaw (tK T + 1) n) h2 P W hW hlaw⟩⟩

end TensorEngine.ProgramsAS
