/- Proofs of the generated claim statements of area ProgramsMeasurable (`Generated/ProgramsMeasurable.lean`, from
   `tensor_engine/claims/programs_measurable.py`): P76 Theorems A and B (`Programs/Measurable/Master.lean`), a.s.
   under any coupling by first Borel–Cantelli (`ProgramsAS.ae_tendsto_of_summable`), the PL identification of the
   limit (`PLLimit.lean`), zero, rank and Gram stability (`RankStability.lean`, `GramStability.lean`), the witnesses
   (`Witness.lean`, `WitnessCtrl.lean`, `WitnessLimit.lean`), TP3's Z (`Identify.lean`), with initial vectors
   (`TPCor/BorelZInit.lean`) and TP1's / TP2's Gaussian forms with input G-vars (`TPCor/BorelMaster.lean`). -/
import TensorEngine.Generated.ProgramsMeasurable
import TensorEngine.Proofs.BorelFeedback.Identification
import TensorEngine.Proofs.BorelFeedback.Selector
import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.BorelFeedback.Gaussian
import TensorEngine.Proofs.BorelFeedback.Transfer
import TensorEngine.Proofs.BorelFeedback.Rank
import TensorEngine.Proofs.BorelFeedback.Modes
import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra
import TensorEngine.Proofs.BorelFeedback.Cutoff
import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.Programs.Measurable.GramStability
import TensorEngine.Proofs.TPCor.BorelMaster
import TensorEngine.Proofs.TPCor.BorelZInit

namespace TensorEngine

open MeasureTheory

/-- The n⁻² rate gives a.s. convergence under any coupling of the widths. -/
lemma Programs.Measurable.as_of_rate {M : ℕ} {X : ∀ n, (Programs.Idx M n → ℝ) → ℝ} {c : ℝ}
    (h : ∀ ε, 0 < ε → Rate.InvSqRate fun n => Programs.matsLaw M n {Ws | ε ≤ |X n Ws - c|})
    {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = Programs.matsLaw M n) :
    ∀ᵐ ω ∂P, Filter.Tendsto (fun n => X n (W n ω)) Filter.atTop (nhds c) :=
  ProgramsAS.ae_tendsto_of_summable (μ := fun n => Programs.matsLaw M n) (X := X)
    (fun ε hε => Rate.invSq_summable (fun _ => prob_le_one) (h ε hε)) P W hW hlaw

theorem netsor_measurable_master_rate_identity_holds : netsor_measurable_master_rate_identity := by
  intro M mat tr σ φ hφm hφ K
  refine ⟨Programs.Measurable.limLaw_eq_map_zRow hφm K, fun ψ hψm hψ => ?_⟩
  have h := fun ε (hε : 0 < ε) => Programs.Measurable.netsor_measurable_master_rate (mat := mat) (tr := tr)
    (σ := σ) hφm hφ hψm hψ hε
  exact ⟨(Programs.Measurable.polyClass hφm hφ).integrable hψm hψ, h,
    fun P W hW hlaw => Programs.Measurable.as_of_rate (fun ε hε => (h ε hε).invSqRate) P W hW hlaw⟩

theorem netsor_measurable_pl_limit_identity_holds : netsor_measurable_pl_limit_identity :=
  fun _ _ _ _ hφ K => ⟨fun _ _ _ hψ => Programs.Measurable.integral_limLaw_eq_zG hφ hψ,
    Programs.Measurable.limLaw_eq_map_zG hφ K⟩

theorem netsor_measurable_rank_stability_identity_holds : netsor_measurable_rank_stability_identity :=
  fun _ _ _ _ hφm hφ K => ⟨fun s => Programs.Measurable.netsor_measurable_zero_stability hφm hφ K s,
    fun _ hf _ _ P W hW hlaw => Programs.Measurable.netsor_measurable_rank_stability hφm hφ hf P W hW hlaw⟩

theorem netsor_measurable_gram_rank_stability_identity_holds : netsor_measurable_gram_rank_stability_identity :=
  fun _ _ _ _ hφm hφ _ _ _ hψm hψ =>
    ⟨fun s => Programs.Measurable.netsor_measurable_gram_rank_stability_rate hφm hφ hψm hψ s,
      fun P W hW hlaw => Programs.Measurable.netsor_measurable_gram_rank_stability hφm hφ hψm hψ P W hW hlaw⟩

theorem netsor_measurable_witness_identity_holds : netsor_measurable_witness_identity := by
  obtain ⟨hm, hb, hψm, hψb, hpl, hc⟩ := Programs.Measurable.witness_hyps
  obtain ⟨-, -, hd, hmean⟩ := Programs.Measurable.witness_stein
  exact ⟨hm, hb, hψm, hψb, hpl, hc, fun _ hε => Programs.Measurable.witness_rate hε, hmean ▸ hd⟩

theorem netsor_controlled_master_rate_identity_holds : netsor_controlled_master_rate_identity := by
  intro M mat tr σ φ h1 hφm hφ K ψ hψm hψ
  have h := fun ε (hε : 0 < ε) => Programs.Measurable.netsor_controlled_master_rate (mat := mat) (tr := tr)
    (σ := σ) h1 hφm hφ hψm hψ hε
  exact ⟨(Programs.Measurable.ctrlClass h1 hφm hφ).integrable hψm hψ, h,
    fun P W hW hlaw => Programs.Measurable.as_of_rate (fun ε hε => (h ε hε).invSqRate) P W hW hlaw⟩

theorem netsor_controlled_witness_identity_holds : netsor_controlled_witness_identity := by
  obtain ⟨hm, hb, hψm, hψb, hpφ, hpψ⟩ := Programs.Measurable.witnessCtrl_hyps
  exact ⟨fun _ _ _ => rfl, hm, hb, hψm, hψb, hpφ, hpψ, fun _ hε => Programs.Measurable.witnessCtrl_rate hε,
    Programs.Measurable.witnessCtrl_innovation.2⟩

theorem netsor_measurable_zdot_identification_identity_holds : netsor_measurable_zdot_identification_identity :=
  fun _ _ _ _ _ _ _ hφm hφ K => Programs.IV.zdot_identification_iv hφm hφ K

theorem netsor_measurable_master_tp3_identity_holds : netsor_measurable_master_tp3_identity := by
  intro M d mat tr σ φ μ S _ hφm hφ K ψ hψm hψ
  obtain ⟨hint, h⟩ := Programs.IV.master_zRowV (mat := mat) (tr := tr) (σ := σ) (μ := μ) (S := S) hφm hφ hψm hψ
  exact ⟨hint, h, fun P q hq hlaw => ProgramsAS.ae_tendsto_of_summable (μ := fun n => Programs.IV.ivLaw M n μ S)
    (fun ε hε => Rate.invSq_summable (fun _ => prob_le_one) (h ε hε)) P q hq hlaw⟩

theorem zdot_ae_derivative_counterexample_identity_holds : zdot_ae_derivative_counterexample_identity := by
  obtain ⟨hd, hz, hr, hpos⟩ := Programs.Measurable.zdot_ae_derivative_counterexample
  exact ⟨hd, hz, hr, fun P W hW hlaw => Programs.Measurable.as_of_rate (fun ε hε => (hr ε hε).invSqRate) P W hW hlaw,
    hpos⟩

theorem netsor_controlled_gaussian_limit_identity_holds : netsor_controlled_gaussian_limit_identity := by
  intro M d mat tr σ φ μ S K h1 hS hm hφ
  obtain ⟨hv, hx, hg⟩ := TPCor.RowProgram.gaussian_cov mat tr σ φ hm μ S hS hφ
  refine ⟨Programs.IV.zBP_affine _ _ _ _ _ _ K, hv, hx,
    fun s t => (hg s t).trans (if_congr ⟨And.left, fun h => ⟨h, h1 s t h⟩⟩ rfl rfl),
    fun ψ hψm hψ => TPCor.RowProgram.gaussian_limit mat tr σ φ hm μ S hS hψm hψ ?_⟩
  let P := TPCor.RowProgram.ofIV mat tr σ φ hm μ S hS
  have hP (k : ℕ) : ∀ i < k, ∀ j < k, P.mat i = P.mat j → P.tr i = P.tr j :=
    fun i _ j _ h => h1 i j (Fin.castSucc_injective _ h)
  rw [← P.regressionMean_eq hψm (P.forward_row_law (hP K) hφ)]
  exact P.controlled_test_rate (fun i j => P.encOriented (hP (i + j + 1)) i (by omega) j (by omega))
    (fun _ _ => rfl) hφ hψm hψ

theorem netsor_bplike_gaussian_limit_identity_holds : netsor_bplike_gaussian_limit_identity := by
  intro M d mat tr σ φ μ S ro K hS hm hφ hμ hro hBP
  have hc := fun j (hj : j < K) => TPCor.RowProgram.polynomial_controlled (hφ j hj)
  obtain ⟨hv, hx, hg⟩ := TPCor.RowProgram.gaussian_cov mat tr σ φ hm μ S hS hc
  refine ⟨Programs.IV.zBP_affine _ _ _ _ _ _ K, hv, hx, hg, fun ψ hψm hψ =>
    TPCor.RowProgram.gaussian_limit mat tr σ φ hm μ S hS hψm (TPCor.RowProgram.polynomial_controlled hψ) ?_⟩
  let P := TPCor.RowProgram.ofIV mat tr σ φ hm μ S hS
  rw [← P.regressionMean_eq hψm (P.backprop_row_law hφ ⟨hμ, hro, hBP⟩)]
  exact P.polynomial_test_rate hφ hψm hψ

theorem borel_feedback_identification_identity_holds : borel_feedback_identification_identity := by
  intro M L K P h
  exact BorelFeedback.borel_feedback_identification h

theorem borel_feedback_selector_identity_holds : borel_feedback_selector_identity :=
  BorelFeedback.borel_feedback_selector

theorem borel_feedback_master_identity_holds : borel_feedback_master_identity :=
  @BorelFeedback.borel_feedback_master

theorem borel_feedback_constant_identity_holds : borel_feedback_constant_identity :=
  @BorelFeedback.borel_feedback_constant

theorem borel_feedback_relation_identity_holds : borel_feedback_relation_identity :=
  @BorelFeedback.borel_feedback_relation

theorem borel_feedback_prefix_rank_identity_holds : borel_feedback_prefix_rank_identity :=
  @BorelFeedback.borel_feedback_prefix_rank

theorem borel_feedback_hybrid_identity_holds : borel_feedback_hybrid_identity :=
  @BorelFeedback.borel_feedback_hybrid

theorem borel_feedback_smoothing_identity_holds : borel_feedback_smoothing_identity :=
  @BorelFeedback.borel_feedback_smoothing

theorem borel_feedback_transfer_identity_holds : borel_feedback_transfer_identity :=
  @BorelFeedback.borel_feedback_transfer

theorem borel_feedback_rank_stability_identity_holds : borel_feedback_rank_stability_identity :=
  @BorelFeedback.borel_feedback_rank_stability

theorem borel_feedback_modes_identity_holds : borel_feedback_modes_identity :=
  @BorelFeedback.borel_feedback_modes

theorem borel_feedback_modes_constant_identity_holds : borel_feedback_modes_constant_identity :=
  @BorelFeedback.borel_feedback_modes_constant

theorem borel_feedback_interpolation_identity_holds : borel_feedback_interpolation_identity :=
  @BorelFeedback.borel_feedback_interpolation

theorem borel_feedback_cutoff_identity_holds : borel_feedback_cutoff_identity :=
  @BorelFeedback.borel_feedback_cutoff

theorem vardim_null_ratio_invariance_identity_holds : vardim_null_ratio_invariance_identity :=
  @BorelFeedback.VarDim.vardim_null_ratio_invariance

theorem vardim_local_prefix_event_identity_holds : vardim_local_prefix_event_identity :=
  @BorelFeedback.VarDim.vardim_local_prefix_event

theorem vardim_class_factor_identity_holds : vardim_class_factor_identity :=
  @BorelFeedback.VarDim.vardim_class_factor

theorem vardim_borel_rank_box_identity_holds : vardim_borel_rank_box_identity :=
  @BorelFeedback.VarDim.vardim_borel_rank_box

theorem vardim_feedback_local_identity_holds : vardim_feedback_local_identity :=
  @BorelFeedback.VarDim.vardim_feedback_local

theorem vardim_hybrid_local_identity_holds : vardim_hybrid_local_identity :=
  @BorelFeedback.VarDim.vardim_hybrid_local

theorem vardim_rank_local_identity_holds : vardim_rank_local_identity :=
  @BorelFeedback.VarDim.vardim_rank_local

theorem vardim_feedback_box_identity_holds : vardim_feedback_box_identity :=
  @BorelFeedback.VarDim.vardim_feedback_box

theorem vardim_hybrid_box_identity_holds : vardim_hybrid_box_identity :=
  @BorelFeedback.VarDim.vardim_hybrid_box

theorem vardim_feedback_rank_box_identity_holds : vardim_feedback_rank_box_identity :=
  @BorelFeedback.VarDim.vardim_feedback_rank_box

theorem vardim_dominating_rank_rigidity_identity_holds : vardim_dominating_rank_rigidity_identity :=
  @BorelFeedback.VarDim.vardim_dominating_rank_rigidity

theorem vardim_rankfree_box_identity_holds : vardim_rankfree_box_identity :=
  @BorelFeedback.VarDim.vardim_rankfree_box

theorem vardim_directed_moment_free_identity_holds : vardim_directed_moment_free_identity :=
  @BorelFeedback.VarDim.vardim_directed_moment_free

theorem vardim_directed_rankfree_identity_holds : vardim_directed_rankfree_identity :=
  @BorelFeedback.VarDim.vardim_directed_rankfree

theorem vardim_initial_scalars_identity_holds : vardim_initial_scalars_identity :=
  @BorelFeedback.VarDim.vardim_initial_scalars

theorem vardim_convention_i_directed_identity_holds : vardim_convention_i_directed_identity :=
  @BorelFeedback.VarDim.vardim_conventionI_directed

theorem vardim_feedback_ratio_modes_identity_holds : vardim_feedback_ratio_modes_identity :=
  @BorelFeedback.VarDim.vardim_feedback_ratio_modes

theorem vardim_rank_box_identity_holds : vardim_rank_box_identity :=
  @BorelFeedback.VarDim.vardim_rank_box

theorem vardim_controlled_forward_identity_holds : vardim_controlled_forward_identity :=
  @BorelFeedback.VarDim.vardim_controlled_forward

theorem vardim_directed_feedback_identity_holds : vardim_directed_feedback_identity :=
  @BorelFeedback.VarDim.vardim_directed_feedback

end TensorEngine
