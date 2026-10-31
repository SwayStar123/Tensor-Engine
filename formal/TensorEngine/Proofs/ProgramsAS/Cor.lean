/- Corollaries of the rate-ideal master theorem: the general NETSOR⊤ master theorem almost surely at rate n⁻²
   (`netsor_general_master_as`), and one SGD step / T SGD steps of an MLP with rate n⁻² and a.s. (`netsor_mlp_sgd_step_rate`,
   `netsor_mlp_t_steps_rate`). Rate n⁻² gives complete convergence (`invSq_summable`), hence a.s. under every coupling
   of the widths (`ae_tendsto_of_summable`). -/
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.General.X.MlpT
import TensorEngine.Proofs.ProgramsAS.Master
import TensorEngine.Proofs.ProgramsAS.Rank

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

section Helpers

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
  {X : ∀ n, Ω n → ℝ} {c : ℝ}

/-- Bad events of probability O(n⁻²) at every ε are summable. -/
theorem ae_of_invSq (h : ∀ ε > 0, InvSqRate fun n => μ n {x | ε ≤ |X n x - c|}) :
    ∀ ε > 0, ∑' n, μ n {x | ε ≤ |X n x - c|} ≠ ⊤ :=
  fun ε hε => invSq_summable (fun _ => prob_le_one) (h ε hε)

/-- A.s. convergence under any coupling from bad events of probability O(n⁻²). -/
theorem ae_tendsto_of_invSq (h : ∀ ε > 0, InvSqRate fun n => μ n {x | ε ≤ |X n x - c|})
    {Ω' : Type*} [MeasurableSpace Ω'] (P : Measure Ω') (W : ∀ n, Ω' → Ω n) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = μ n) : ∀ᵐ ω ∂P, Tendsto (fun n => X n (W n ω)) atTop (𝓝 c) :=
  ae_tendsto_of_summable (ae_of_invSq h) P W hW hlaw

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

/-- **General NETSOR⊤ master theorem, almost surely at rate n⁻²** (the statement of
    `netsor_general_master_as_identity`). -/
theorem netsor_general_master_as :
  ∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
    (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
    ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
      (∀ (ε : ℝ), 0 < ε → ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
        Programs.matsLaw M n {Ws | ε ≤ |(∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n
            - ∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ) ∂(Programs.stdPi K)|}
          ≤ C / (n : ENNReal) ^ 2) ∧
      (∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),
      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw M n) →
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n => (∑ i, ψ (Programs.gvarsT mat tr σ φ n K (W n ω) i)) / n) Filter.atTop
          (nhds (∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ) ∂(Programs.stdPi K)))) := by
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

/-- **One μP SGD step of an MLP, rate n⁻² and almost surely** (the statement of `netsor_mlp_sgd_step_rate_identity`). -/
theorem netsor_mlp_sgd_step_rate :
  ∀ (act dact dl : ℝ → ℝ) (ρ s η : ℝ), Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl →
    (∃ x, act x ≠ 0) → (∃ y, dact y ≠ 0) → dl 0 ≠ 0 →
    (∀ (f : (Fin 7 → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
      ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
        Programs.matsLaw 5 n {Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT Programs.GenX.mlpMat Programs.GenX.mlpTr (Programs.GenX.xM (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η)) n 7 Ws i)) / n
        - ∫ ξ, f (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) 7
          (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 7) ξ)
          ∂(Programs.stdPi 7)|} ≤ C / (n : ENNReal) ^ 2) ∧
    (∀ b ≤ 7, ∀ (ε : ℝ), 0 < ε →
      ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
        Programs.matsLaw 5 n {Ws | ε ≤ |Programs.GenX.momF (Programs.GenX.mlpPsi act dact dl ρ s η)
          (Programs.GenX.gvarsT Programs.GenX.mlpMat Programs.GenX.mlpTr (Programs.GenX.xM (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η)) n 7 Ws) b
        - ∫ ξ, (Programs.GenX.mlpPsi act dact dl ρ s η) b
          (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 b) 4 c c)
          (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) b (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 b) ξ)
          ∂(Programs.stdPi b)|} ≤ C / (n : ENNReal) ^ 2) ∧
    (∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx 5 n → ℝ),
      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw 5 n) →
      (∀ (f : (Fin 7 → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n => (∑ i, f (Programs.GenX.gvarsT Programs.GenX.mlpMat Programs.GenX.mlpTr (Programs.GenX.xM (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η)) n 7 (W n ω) i)) / n) Filter.atTop
          (nhds (∫ ξ, f (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) 7
          (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 7) ξ)
          ∂(Programs.stdPi 7)))) ∧
      ∀ᵐ ω ∂P, ∀ b ≤ 7, Filter.Tendsto (fun n => Programs.GenX.momF (Programs.GenX.mlpPsi act dact dl ρ s η)
          (Programs.GenX.gvarsT Programs.GenX.mlpMat Programs.GenX.mlpTr (Programs.GenX.xM (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η)) n 7 (W n ω)) b) Filter.atTop
        (nhds (∫ ξ, (Programs.GenX.mlpPsi act dact dl ρ s η) b
          (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 b) 4 c c)
          (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) b (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 b) ξ)
          ∂(Programs.stdPi b)))) := by
  intro act dact dl ρ s η ha hd hl hact hdact hdl
  have hφ := jointPL_mlpPhi ρ s η ha hd hl
  have hψ := jointPL_mlpPsi ρ s η ha hd hl
  have hOK := pivotsOKI_of_rankStableI (I := InvSqRate) _ _ _
    (rankStableI_of_nonDegenerate _ _ _ (mlp_nonDegenerate ρ s η ha hd hl hact hdact hdl)) 7
  have h1 := fun f L p hf => netsorGenM_master_I _ _ _ rateIdeal_invSqRate hφ hψ le_rfl hOK f L p hf
  have h2 := fun b hb => netsorGenM_moments_I _ _ _ rateIdeal_invSqRate hφ hψ 7 hOK (b := b) hb
  exact ⟨h1, h2, fun P W hW hlaw => ⟨fun f L p hf => ae_tendsto_of_invSq (μ := fun n => Programs.matsLaw 5 n)
    (h1 f L p hf) P W hW hlaw, ae_all_tendsto_of_invSq (K := 7) (μ := fun n => Programs.matsLaw 5 n) h2 P W hW hlaw⟩⟩

/-- **T μP SGD steps of an MLP, rate n⁻² and almost surely** (the statement of `netsor_mlp_t_steps_rate_identity`). -/
theorem netsor_mlp_t_steps_rate :
  ∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ),
    Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → η ≠ 0 → Function.Injective act →
    (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ f, dl f ≠ 0) → (∃ B, ∀ x, |act x| ≤ B) →
    (∀ (f : (Fin (Programs.GenX.tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
      ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
        Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T) (Programs.GenX.xM (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)) n (Programs.GenX.tK T) Ws i)) / n
        - ∫ ξ, f (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tK T)
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.tK T)) ξ)
          ∂(Programs.stdPi (Programs.GenX.tK T))|} ≤ C / (n : ENNReal) ^ 2) ∧
    (∀ b ≤ (Programs.GenX.tK T), ∀ (ε : ℝ), 0 < ε →
      ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
        Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |Programs.GenX.momF (Programs.GenX.tPsi act dact dl η T)
          (Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T) (Programs.GenX.xM (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)) n (Programs.GenX.tK T) Ws) b
        - ∫ ξ, (Programs.GenX.tPsi act dact dl η T) b
          (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) b) 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) b (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) b) ξ)
          ∂(Programs.stdPi b)|} ≤ C / (n : ENNReal) ^ 2) ∧
    (∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx (Programs.GenX.tK T + 1) n → ℝ),
      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw (Programs.GenX.tK T + 1) n) →
      (∀ (f : (Fin (Programs.GenX.tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n => (∑ i, f (Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T) (Programs.GenX.xM (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)) n (Programs.GenX.tK T) (W n ω) i)) / n) Filter.atTop
          (nhds (∫ ξ, f (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tK T)
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.tK T)) ξ)
          ∂(Programs.stdPi (Programs.GenX.tK T))))) ∧
      ∀ᵐ ω ∂P, ∀ b ≤ (Programs.GenX.tK T), Filter.Tendsto (fun n => Programs.GenX.momF (Programs.GenX.tPsi act dact dl η T)
          (Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T) (Programs.GenX.xM (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)) n (Programs.GenX.tK T) (W n ω)) b) Filter.atTop
        (nhds (∫ ξ, (Programs.GenX.tPsi act dact dl η T) b
          (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) b) 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) b (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) b) ξ)
          ∂(Programs.stdPi b)))) := by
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
