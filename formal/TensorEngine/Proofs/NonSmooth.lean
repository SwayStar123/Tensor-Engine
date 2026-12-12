/- Proofs of the generated claim statements of area NonSmooth (`TensorEngine/Generated/NonSmooth.lean`, generated
   from `tensor_engine/claims/nonsmooth.py`). One `<claim>_identity_holds` per claim; the work is in
   `Proofs/Programs/NonSmooth/` `Proofs/Programs/Resampling/` and `Proofs/ParamControlled/`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.NonSmooth
import TensorEngine.Proofs.ParamControlled.NoRank
import TensorEngine.Proofs.Programs.NonSmooth.FrozenPW
import TensorEngine.Proofs.Programs.NonSmooth.RankPWExample
import TensorEngine.Proofs.Programs.NonSmooth.TrainPiv
import TensorEngine.Proofs.Programs.NonSmooth.TrainThm

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Programs.GenX.NonSmooth in
theorem nonsmooth_no_atom_identity_holds : nonsmooth_no_atom_identity :=
  ⟨fun j _ hS h => stdPi_null_of_affine j hS h,
   fun j _ hκ h _ hN hN0 => stdPi_preimage_null_of_affine j hκ h hN hN0,
   fun mat tr σ φ hφ _ θ j hpiv _ hN hN0 => zG_noAtom mat tr σ φ hφ θ j hpiv hN hN0⟩

open Programs.GenX.NonSmooth in
theorem netsor_piecewise_master_theorem_identity_holds : netsor_piecewise_master_theorem_identity := by
  intro M mat tr σ eφ eψ hφ hψ K hRS hKO
  refine ⟨fun f hf hfk ε hε => netsorPW_master_pw mat tr σ hφ hψ K hRS hKO f hf hfk ε hε,
    fun f L p hf ε hε => netsorPW_master mat tr σ hφ hψ K hRS hKO f L p hf ε hε,
    fun b hb ε hε => netsorPW_moments mat tr σ hφ hψ K hRS hKO hb ε hε⟩

open Programs.GenX.NonSmooth in
theorem netsor_piecewise_rank_stable_identity_holds : netsor_piecewise_rank_stable_identity :=
  ⟨fun _ _ _ _ _ hφ hψ _ hKO hMF => rankStableG_pw hφ hψ hKO hMF, rankStableG_pw_ae⟩

open Programs.GenX.NonSmooth in
theorem netsor_piecewise_master_frozen_identity_holds : netsor_piecewise_master_frozen_identity :=
  fun _ _ _ _ _ _ hφ hψ hKO hφS hψS => netsorPW_master_frozen hφ hψ hKO hφS hψS

open Programs.GenX.NonSmooth in
theorem netsor_gia_diagonal_limit_identity_holds : netsor_gia_diagonal_limit_identity := by
  intro M mat tr σ φ K ℓ hcls hℓ hgia
  exact ⟨zG_star_diag mat tr σ φ ℓ hcls hℓ hgia, fun c hc => pivot_star_diag mat tr σ φ ℓ hcls hℓ hgia hc⟩

open Programs.GenX.NonSmooth in
theorem netsor_relu_mlp_init_identity_holds : netsor_relu_mlp_init_identity := by
  intro D s0 σw hs0 hσ
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := mlp_relu_init D hs0 hσ
  exact ⟨h1, h2, h3, h4, h5, h6, fun c ε hε => mlp_relu_init_ms D hs0 hσ c ε hε,
    fun c ε hε => mlp_relu_init_active D hs0 hσ c ε hε⟩

open Programs.GenX.NonSmooth in
theorem netsor_relu_mlp_t_steps_identity_holds : netsor_relu_mlp_t_steps_identity := by
  intro dl η T hl hdl hη
  have hND := relu_t_nonDegenerate (T := T) hl hη hdl
  have hlast := relu_t_last_pivot (T := T) hl hη hdl
  obtain ⟨-, -, -, h4⟩ := relu_t_steps_out hl hη hND
  obtain ⟨h1, h2, h3⟩ := relu_t_steps_full hl hη hND hlast
  exact ⟨hND, hlast, pwFun_tPhiE dl η T, pwFun_tPsiE dl η T, h1, h2, h3, h4⟩

open Programs.GenX.NonSmooth Programs.GenX.ParamControlled in
theorem netsor_param_controlled_master_identity_holds : netsor_param_controlled_master_identity := by
  refine ⟨?_, @continuousAt_stacked_of_paramCtrl,
    fun mat tr σ _ _ hφ hψ _ hKO => classA_of_pw mat tr σ hφ hψ hKO⟩
  intro M mat tr σ φ ψ K hA hRS
  let p : Spec M := ⟨mat, tr, σ, φ, ψ, K⟩
  have hRank : p.rank Rate.ProbRate := hRS
  have hP : p.pivots Rate.ProbRate K := Rate.pivotsOKI_of_rankStableI mat tr σ hRank K
  have hStage := global_stage_prob.1 p hA K le_rfl hP
  exact ⟨fun f hfm hf ε hε => hStage.2.1 f hfm hf ε hε,
    fun b hb ε hε => hStage.1 b hb ε hε⟩

theorem netsor_pc_master_identity_holds : netsor_pc_master_identity :=
  @Programs.GenX.ParamControlled.master

theorem netsor_pc_uniform_stage_off_rank_identity_holds : netsor_pc_uniform_stage_off_rank_identity := by
  intro M l e s he k hk
  have h := Programs.GenX.ParamControlled.uniform_stage_off_rank (order := s) e he k hk
  simp only [Programs.GenX.ParamControlled.UniformStageOff, Programs.GenX.ParamControlled.UniformOff,
    sub_zero, abs_of_nonneg (norm_nonneg _)] at h
  exact h

theorem netsor_pc_global_stage_prob_identity_holds : netsor_pc_global_stage_prob_identity :=
  @Programs.GenX.ParamControlled.global_stage_prob

theorem netsor_pc_global_stage_rate_identity_holds : netsor_pc_global_stage_rate_identity :=
  fun hI => Programs.GenX.ParamControlled.global_stage_rate hI

theorem netsor_pc_clamp_reduction_identity_holds : netsor_pc_clamp_reduction_identity :=
  fun {_} p {_} hI _ => Programs.GenX.ParamControlled.clamp_reduction p hI

theorem netsor_pc_local_master_prob_identity_holds : netsor_pc_local_master_prob_identity :=
  @Programs.GenX.ParamControlled.local_master_prob

theorem netsor_pc_local_master_rate_identity_holds : netsor_pc_local_master_rate_identity :=
  fun {_} p {_} hI => Programs.GenX.ParamControlled.local_master_rate p hI

theorem netsor_pc_frozen_star_bridge_identity_holds : netsor_pc_frozen_star_bridge_identity :=
  @Programs.GenX.ParamControlled.frozen_star_bridge

theorem netsor_pc_zg_eq_zrow_ae_identity_holds : netsor_pc_zg_eq_zrow_ae_identity :=
  @Programs.GenX.ParamControlled.zG_eq_zRow_ae

theorem netsor_pc_limlaw_frozen_eq_map_zg_identity_holds : netsor_pc_limlaw_frozen_eq_map_zg_identity :=
  @Programs.GenX.ParamControlled.limLaw_frozen_eq_map_zG

theorem netsor_pc_uniform_off_rank_identity_holds : netsor_pc_uniform_off_rank_identity :=
  fun {_ _} e => Programs.GenX.ParamControlled.uniform_off_rank (order := 2) e

theorem netsor_pc_independent_off_rank_identity_holds : netsor_pc_independent_off_rank_identity := by
  unfold netsor_pc_independent_off_rank_identity
  intro Ω _ P _ M l e W Θ he hm hi f hf ε hε
  exact Programs.GenX.ParamControlled.independent_off_rank e W Θ he hm hi f hf ε hε

theorem netsor_pc_external_test_transfer_identity_holds : netsor_pc_external_test_transfer_identity := by
  unfold netsor_pc_external_test_transfer_identity
  intro Ω _ P _ k l I d hI f hMom hf
  exact Programs.GenX.ParamControlled.external_test_transfer d hI f hMom hf

theorem netsor_pc_internal_independent_rate_identity_holds : netsor_pc_internal_independent_rate_identity := by
  unfold netsor_pc_internal_independent_rate_identity
  intro Ω _ P _ M l e W Θ I he hI hm hi hΘ hR
  exact Programs.GenX.ParamControlled.internal_independent_rate e W Θ he hI hm hi hΘ hR

theorem netsor_pc_internal_moments_rate_identity_holds : netsor_pc_internal_moments_rate_identity := by
  unfold netsor_pc_internal_moments_rate_identity
  intro M l e I he hI H hm hH hR
  exact Programs.GenX.ParamControlled.internal_moments_rate e he hI H hm hH hR

theorem netsor_pc_rankstablei_of_degmomentfree_a_identity_holds : netsor_pc_rankstablei_of_degmomentfree_a_identity :=
  fun {_} p {_ _} hI => Programs.GenX.ParamControlled.rankStableI_of_degMomentFree_A p hI

theorem netsor_pc_rankstablei_invsq_of_degmomentfree_a_identity_holds :
    netsor_pc_rankstablei_invsq_of_degmomentfree_a_identity :=
  fun {_} p => Programs.GenX.ParamControlled.rankStableI_of_degMomentFree_A p Rate.rateIdeal_invSqRate

theorem netsor_pc_internal_independent_as_identity_holds : netsor_pc_internal_independent_as_identity := by
  unfold netsor_pc_internal_independent_as_identity
  intro Ω _ P _ M l e W Θ he hm hi hΘ hR
  exact Programs.GenX.ParamControlled.internal_independent_as e W Θ he hm hi hΘ hR

theorem netsor_pc_external_readout_as_identity_holds : netsor_pc_external_readout_as_identity := by
  unfold netsor_pc_external_readout_as_identity
  intro Ω _ P _ M l p W Θ θ₀ hA hΘ hR
  exact Programs.GenX.ParamControlled.external_readout_as p W Θ θ₀ hA hΘ hR

theorem netsor_pc_pivot_zero_of_ranks_a_identity_holds : netsor_pc_pivot_zero_of_ranks_a_identity :=
  @Programs.GenX.ParamControlled.pivot_zero_of_ranks_A

theorem netsor_pc_yang_probability_identity_holds : netsor_pc_yang_probability_identity := by
  unfold netsor_pc_yang_probability_identity
  intro Ω _ P _ M p W hA hY
  exact Programs.GenX.ParamControlled.yang_probability p W hA hY

theorem netsor_pc_yang_product_modes_identity_holds : netsor_pc_yang_product_modes_identity :=
  @Programs.GenX.ParamControlled.yang_product_modes

theorem netsor_pc_goodbad_split_mixed_identity_holds : netsor_pc_goodbad_split_mixed_identity :=
  @Programs.GenX.ParamControlled.goodBad_split_mixed

theorem netsor_pc_mombdd_characterization_identity_holds : netsor_pc_mombdd_characterization_identity :=
  @Programs.GenX.ParamControlled.momBdd_characterization

theorem netsor_pc_opposite_master_identity_holds : netsor_pc_opposite_master_identity :=
  @Programs.GenX.ParamControlled.opposite_master

theorem netsor_pc_mixed_master_identity_holds : netsor_pc_mixed_master_identity :=
  @Programs.GenX.ParamControlled.mixed_master

theorem netsor_pc_linquad_master_identity_holds : netsor_pc_linquad_master_identity :=
  @Programs.GenX.ParamControlled.linQuad_master

theorem netsor_pc_driven_mixed_master_identity_holds : netsor_pc_driven_mixed_master_identity :=
  @Programs.GenX.ParamControlled.driven_mixed_master

end TensorEngine
