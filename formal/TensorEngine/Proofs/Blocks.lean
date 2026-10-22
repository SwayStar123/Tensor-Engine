/- Proofs of the generated claim statements of area Blocks (`TensorEngine/Generated/Blocks.lean`, generated from
   `tensor_engine/claims/blocks.py`). One `<claim>_identity_holds` per claim;
   `TensorEngine/Axioms/Blocks.lean` checks they use no `sorry`.

   The lemmas (`Proofs/Blocks/`): `Defs` (block programs: dimension classes, fixed-size coordinate blocks, the
   dense executed program), `Embed` (the exact embedding into the square NETSOR⊤+ program of `Programs.GenX`: D²
   square instructions per block instruction, assembled by summing over the input channels), `PL`
   (pseudo-Lipschitz transport), `Meas` (measurability), `Law` (the dense weights are a marginal of the embedded
   iid family), `Block` (the resampling law, the master theorem and the moments). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.Blocks
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Blocks.Witness
import TensorEngine.Proofs.Blocks.Moe
import TensorEngine.Proofs.Blocks.AttnWitness
import TensorEngine.Proofs.Blocks.FixedKV
import TensorEngine.Proofs.Blocks.Backward
import TensorEngine.Proofs.Blocks.TrainWit
import TensorEngine.Proofs.Blocks.MoeGroup
import TensorEngine.Proofs.Blocks.ClassExp
import TensorEngine.Proofs.Blocks.GqaWit
import TensorEngine.Proofs.Blocks.MqaG
import TensorEngine.Proofs.Blocks.RandStream
import TensorEngine.Proofs.Blocks.TrainExec
import TensorEngine.Proofs.Blocks.TrainWit2
import TensorEngine.Proofs.Blocks.TrainAllExec
import TensorEngine.Proofs.Blocks.TrainGrad
import TensorEngine.Proofs.Blocks.RandOut
import TensorEngine.Proofs.Blocks.GqaG
import TensorEngine.Proofs.Blocks.MoeShared
import TensorEngine.Proofs.Blocks.MoeWit
import TensorEngine.Proofs.Blocks.StatPw
import TensorEngine.Proofs.Blocks.MoeTrainAE

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem block_embedding_exact_identity_holds : block_embedding_exact_identity := by
  intro D S m Ws k
  exact Blocks.emb_eq_dense S m Ws k

theorem block_resample_law_identity_holds : block_resample_law_identity := by
  intro D S h m K
  exact Blocks.block_resample_law S h m K

theorem block_master_theorem_identity_holds : block_master_theorem_identity := by
  intro D S hPL K hRS f hf ε hε
  exact Blocks.block_master S hPL K hRS f hf ε hε

theorem block_moments_identity_holds : block_moments_identity := by
  intro D S hPL K hRS b hb ε hε
  exact Blocks.block_moments S hPL K hRS hb ε hε

theorem block_master_free_identity_holds : block_master_free_identity := by
  intro D S hPL hMF K f hf ε hε
  exact Blocks.block_master_free S hPL hMF K f hf ε hε

theorem block_square_case_identity_holds : block_square_case_identity := by
  intro M mat tr σ φ ψ
  exact ⟨⟨Blocks.square_eMat mat tr σ φ ψ, Blocks.square_eTr mat tr σ φ ψ, Blocks.square_eσ mat tr σ φ ψ,
    Blocks.square_eφ mat tr σ φ ψ, Blocks.square_eψ mat tr σ φ ψ⟩,
    fun hφ hψ K hRS => Blocks.square_master mat tr σ φ ψ hφ hψ K hRS,
    fun hφ hψ n k => Blocks.square_resample_law mat tr σ φ ψ hφ hψ n k⟩

theorem block_zdot_ratio_identity_holds : block_zdot_ratio_identity := by
  intro d hd
  exact ⟨Blocks.expSpec_blockPL d hd, Blocks.expSpec_momentFree d hd,
    fun m hm Wd => Blocks.exp_avg d m hd hm Wd, fun m hm => Blocks.exp_concentration d m hd hm,
    fun ε hε => Blocks.exp_avg_tendsto d hd ε hε, Blocks.exp_blockLimit d hd⟩

theorem block_attention_heads_identity_holds : block_attention_heads_identity := by
  intro S g dh τ hS hg hdh
  exact ⟨Blocks.headsSpec_blockPL S g dh τ hS hg hdh, Blocks.headsSpec_momentFree S g dh τ hS hg hdh,
    fun K f hf ε hε => Blocks.block_master_free _ (Blocks.headsSpec_blockPL S g dh τ hS hg hdh)
      (Blocks.headsSpec_momentFree S g dh τ hS hg hdh) K f hf ε hε⟩

theorem block_moe_experts_identity_holds : block_moe_experts_identity := by
  intro ds df act gate hds hdf Ca Cg hCa hCg ha hg
  exact ⟨Blocks.moeSpec_blockPL ds df act gate hds hdf Ca Cg hCa hCg ha hg,
    Blocks.moeSpec_momentFree ds df act gate hds hdf,
    fun K f hf ε hε => Blocks.block_master_free _ (Blocks.moeSpec_blockPL ds df act gate hds hdf Ca Cg hCa hCg ha hg)
      (Blocks.moeSpec_momentFree ds df act gate hds hdf) K f hf ε hε⟩

theorem block_attention_witness_identity_holds : block_attention_witness_identity := by
  intro dh hdh τ hτ
  refine ⟨Blocks.attnWit_blockPL dh hdh, Blocks.attnWit_momentFree dh hdh, Blocks.attnWit_limit_pos dh hdh hτ,
    fun ε hε => Blocks.block_master_free _ (Blocks.attnWit_blockPL dh hdh) (Blocks.attnWit_momentFree dh hdh) 6 _
      (Blocks.plx_attnTest dh τ) ε hε⟩

theorem block_mqa_conditional_limit_identity_holds : block_mqa_conditional_limit_identity := by
  intro dh hdh
  refine ⟨fun S hS B hB ε hε => Blocks.mqa_cvp_bounded hdh S hS hB hε, fun τ hτ => ⟨Blocks.condMean_not_ae_const hdh hτ, Blocks.mqa_no_deterministic_limit hdh hτ⟩⟩

theorem block_attention_backward_identity_holds : block_attention_backward_identity := by
  intro S g dh τ hS hg hdh
  exact ⟨Blocks.backSpec_blockPL S g dh τ hS hg hdh, Blocks.backSpec_momentFree S g dh τ hS hg hdh,
    fun K f hf ε hε => Blocks.block_master_free _ (Blocks.backSpec_blockPL S g dh τ hS hg hdh)
      (Blocks.backSpec_momentFree S g dh τ hS hg hdh) K f hf ε hε⟩

theorem block_zdot_stein_identity_holds : block_zdot_stein_identity := by
  intro D S hS K k t htk hc
  have hφ := Blocks.jointPL_eφ S hS
  exact ⟨Programs.GenX.zdotStar_eq_cov (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eψ S) hφ htk hc,
    fun hφd => Programs.GenX.zdotGM_stein (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eψ S) hφ hφd htk hc⟩

theorem block_train_exec_identity_holds : block_train_exec_identity := by
  intro S dh T τ η ys hdh m Wd hm t ht
  exact Blocks.train_exec hdh T τ η ys Wd hm t ht

theorem block_train_limit_identity_holds : block_train_limit_identity := by
  intro S dh T τ η ys hdh
  exact Blocks.train_exec_limit hdh T τ η ys

theorem block_train_all_one_identity_holds : block_train_all_one_identity := by
  intro S dh τ η ys hdh
  obtain ⟨h1, h2, h3⟩ := Blocks.train_all_exec_limit S dh τ η ys hdh
  refine ⟨fun m Wd hm => ⟨(Blocks.all_exec_moments hm).2, fun j => ?_⟩, h1, h2, h3⟩
  rw [(Blocks.all_exec_moments hm).2]
  exact Blocks.all_exec_state hm _ (fun p => Blocks.aExMom_f S dh τ η ys hdh Wd 2 p) (Blocks.aExMom_R S dh τ η ys hdh Wd 2)
    (fun p' p => Blocks.aExMom_G1 S dh τ η ys hdh Wd p' p) j

theorem block_train_grad_identity_holds : block_train_grad_identity :=
  ⟨fun _ _ _ τ ys W D => Blocks.aStep_grad τ ys W D, fun _ _ _ τ ys x W D => Blocks.eStep_grad τ ys x W D⟩

theorem block_train_witness_identity_holds : block_train_witness_identity := by
  intro S dh T hdh hS hSd τ η ys
  exact ⟨fun p => Blocks.twMom1_f0 hdh hS hSd T τ η ys p,
    fun hη hy => Blocks.twit_value_positive hdh hS hSd T τ η ys hη hy,
    fun hS2 hη hτ hy => Blocks.twit_attn_positive hdh hS hSd T τ η ys hS2 hη hτ hy⟩

theorem block_moe_group_softmax_identity_holds : block_moe_group_softmax_identity := by
  intro ds df N act hds hdf hN Ca hCa ha
  exact ⟨Blocks.moeGroupSpec_blockPL ds df N act hds hdf hN Ca hCa ha, Blocks.moeGroupSpec_momentFree ds df N act hds hdf hN,
    fun K f hf ε hε => Blocks.block_master_free _ (Blocks.moeGroupSpec_blockPL ds df N act hds hdf hN Ca hCa ha)
      (Blocks.moeGroupSpec_momentFree ds df N act hds hdf hN) K f hf ε hε⟩

theorem block_moe_normalised_gate_identity_holds : block_moe_normalised_gate_identity := by
  intro ds df act gate hds hdf Ca Cg hCa hCg ha hg c hM
  exact Blocks.moe_norm_energy ds df act gate hds hdf Ca Cg hCa hCg ha hg c hM

theorem block_class_zdot_identity_holds : block_class_zdot_identity := by
  intro D S m W t k K htK hkK hmat htf hkt
  exact ⟨Blocks.class_adjoint m W htK hkK hmat htf hkt,
    fun hPL hMF => Blocks.class_zdot_limit hPL hMF htK hkK hmat htf hkt⟩

theorem block_class_zdot_recursion_identity_holds : block_class_zdot_recursion_identity := by
  refine ⟨Blocks.ClassZdotRect.projection_add_residual, ?_, ?_⟩
  · intro k T f L p hf rhoIn rhoOut hIn hOut
    exact Blocks.ClassZdotRect.zdot_bessel T hf hIn hOut
  · intro k t f L p hf hind rhoIn rhoOut
    exact Blocks.ClassZdotRect.zdot_eq_zero_of_independent t hf hind rhoIn rhoOut

theorem block_class_zdot_ray_identity_holds : block_class_zdot_ray_identity := by
  intro ι _ l nIn nOut base q rhoIn rhoOut qStar hIn hOut hq hbase hnIn hp
  exact Blocks.ClassZdotRect.coefficient_tendsto l nIn nOut base q rhoIn rhoOut qStar hIn hOut hq hbase hnIn hp

theorem block_class_zdot_ray_witness_identity_holds : block_class_zdot_ray_witness_identity :=
  Blocks.ClassZdotRect.two_class_gaussian_witness

theorem block_class_zdot_expansion_identity_holds : block_class_zdot_expansion_identity := by
  intro d hd act Ca hCa ha
  exact ⟨Blocks.class_exp_zdot d hd act Ca hCa ha,
    fun act' hder hb => Blocks.class_exp_zdot_stein d hd act Ca hCa ha act' hder hb,
    Blocks.class_exp_zdot_id d hd,
    fun m hm j => Blocks.ea_engine_mean d hd m hm j⟩

theorem block_gqa_witness_identity_holds : block_gqa_witness_identity := by
  intro dh hdh τ hτ
  exact Blocks.gqa_witness hdh hτ

theorem block_mqa_key_groups_identity_holds : block_mqa_key_groups_identity := by
  intro dh hdh G hG
  exact ⟨fun S hS B hB ε hε => Blocks.mqaG_cvp hdh hG S hS hB hε,
    fun τ hτ => Blocks.mqaG_no_deterministic_limit hdh hG hτ⟩

theorem block_random_stream_identity_holds : block_random_stream_identity := by
  intro dh hdh τ
  refine ⟨fun ε hε => ?_, ?_, fun hτ => ?_⟩
  · rw [← Blocks.rs_attention_limit hdh τ]
    exact Blocks.block_master_free (Blocks.trainSpec 2 dh (by omega)) (Blocks.trainSpec_blockPL 2 dh (by omega))
      (Blocks.trainSpec_momentFree 2 dh (by omega)) 9 (Blocks.rsStat dh τ)
      (Blocks.plx_attnH τ) ε hε
  · exact Blocks.rs_attention_limit hdh τ
  · exact Blocks.rs_attention_limit_pos hdh hτ

theorem block_random_stream_general_identity_holds : block_random_stream_general_identity := by
  intro S d dh τ xh hdh H hH B hB0 hB hPL
  exact ⟨Blocks.rg_block_limit S d dh τ xh hdh H hH hB0 hB hPL,
    Blocks.rg_block_limit_gauss S d dh τ xh hdh H hH hB0 hB hPL⟩

theorem block_random_kernel_identity_holds : block_random_kernel_identity := by
  intro S dh τ hdh K hK
  exact Blocks.rg_kernel_limit S dh τ hdh K hK

theorem block_random_out_identity_holds : block_random_out_identity := by
  intro S d dh τ xh hdh H hH B hB0 hB hPL
  exact ⟨Blocks.rg_out_limit S d dh τ xh hdh H hH hB0 hB hPL, Blocks.Ko_posSemidef,
    fun p q => Blocks.gramO_cvp p q⟩

theorem block_gqa_groups_identity_holds : block_gqa_groups_identity := by
  intro g dh hdh hg τ hτ h0 a b hab
  exact Blocks.gqaG_witness hdh hg hτ h0 a b hab

theorem block_master_piecewise_identity_holds : block_master_piecewise_identity := by
  intro D S P K
  exact ⟨Blocks.pwFun_eE P, fun hKO => Blocks.kinksOK_of_block P hKO,
    fun hRS hKO f hf hfk ε hε => Blocks.block_master_pw S P K hRS hKO f hf hfk ε hε⟩

theorem block_single_use_identity_holds : block_single_use_identity := by
  refine ⟨fun S K h hΨ => ⟨Blocks.singleUse_rankStable h, Blocks.zG_singleUse h hΨ⟩, ?_⟩
  intro D ℓ n t e e' hne hj hℓ
  exact Blocks.diag_noTie ℓ t e e' hne hj hℓ

theorem block_topk_gates_identity_holds : block_topk_gates_identity := by
  refine ⟨fun k lg e v => Blocks.eval_selE k lg e v, fun k h lg e v => Blocks.eval_gateE k h lg e v,
    fun A e r r' => Blocks.normGate_lip Real.exp Real.exp_pos zero_le_one Blocks.log_exp_lip A e r r',
    fun A e r r' => Blocks.normGate_lip Blocks.sigm Blocks.sigm_pos zero_le_one Blocks.log_sigm_lip A e r r',
    fun w C hC hw A e r r' => Blocks.plainGate_lip w hC hw A e r r'⟩

theorem block_moe_topk_identity_holds : block_moe_topk_identity := by
  intro ds df N kk h act hds hh Ca hCa ha
  exact ⟨Blocks.moeTop_kinks ds df N kk hds hh Ca hCa ha, fun e e' hne => Blocks.moeTop_noTie ds df N kk h act hds e e' hne,
    fun f hf hfk ε hε => Blocks.moe_topk_limit ds df N kk hds hh Ca hCa ha f hf hfk ε hε⟩

theorem block_moe_topk_witness_identity_holds : block_moe_topk_witness_identity := by
  intro ds df N kk h act hds hh Ca hCa ha hk1 hkN e0
  exact Blocks.moe_topk_witness ds df N kk hds hh Ca hCa ha hk1 hkN e0

theorem block_moe_shared_router_identity_holds : block_moe_shared_router_identity := by
  refine ⟨fun hF B hB m hm ε hε => Blocks.sr_cond_limit hF hB hm hε, fun hk1 hkN e0 hd =>
    Blocks.sr_condMean_not_ae_const hk1 hkN e0 hd, fun hk1 hkN e0 hd => Blocks.sr_no_deterministic_limit hk1 hkN e0 hd⟩

theorem block_moe_expert_witness_identity_holds : block_moe_expert_witness_identity := by
  intro ds df act gate hds hdf Ca Cg hCa hCg ha hg hg0 ha0
  exact Blocks.moe_expert_witness ds df hds hdf Ca Cg hCa hCg ha hg hg0 ha0

theorem block_master_stat_piecewise_identity_holds : block_master_stat_piecewise_identity := by
  intro D S P K N hRS hKO Fh hF μs hFk Mm hMm hμ
  exact Blocks.block_master_stat_pw S P K N hRS hKO Fh hF μs hFk Mm hMm hμ

theorem block_moe_train_step_identity_holds : block_moe_train_step_identity := by
  intro ds df N kk η ys act act' hds hdf Ca Cd hCa ha hact0 hCd hd
  exact ⟨fun μv => Blocks.mt_r1_noTie kk η ys act hds hdf hCa ha hact0 μv,
    Blocks.moe_train_f1_limit kk η ys hds hdf hCa ha hact0 hCd hd,
    fun e0 => Blocks.moe_train_sel_limit kk η ys hds hdf hCa ha hact0 e0⟩

theorem block_moe_train_exec_identity_holds : block_moe_train_exec_identity := by
  intro ds df N kk η ys act act' hds
  refine ⟨fun m Wd hm => ⟨fun j e => Blocks.mt_exec_r1 kk η ys act act' hds Wd hm j e,
    fun hN => Blocks.mt_exec_f1 kk η ys act act' hds Wd hm hN⟩, ?_⟩
  intro hdf hN Ca Cd hCa ha hact0 hCd hd
  exact ⟨Blocks.moe_train_exec_f1 kk η ys hds hdf hN hCa ha hact0 hCd hd,
    fun e0 => Blocks.moe_train_exec_sel kk η ys hds hdf hCa ha hact0 e0⟩

theorem block_moe_train_grad_identity_holds : block_moe_train_grad_identity := by
  refine ⟨fun kk η ys act act' x W => Blocks.mxStep_eq kk η ys act act' x W, ?_, ?_⟩
  · intro m ds df N kk ys act act' x W D hnt hact
    exact Blocks.mxStep_grad kk ys act act' x D hnt hact
  · intro ds df N hds m kk ys act act' hm hact
    exact Blocks.moe_step_grad_ae hds kk ys hm hact

end TensorEngine
