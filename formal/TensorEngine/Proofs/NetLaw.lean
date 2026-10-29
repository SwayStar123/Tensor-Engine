import TensorEngine.Generated.NetLaw
import TensorEngine.Proofs.AdamBatch.Rank
import TensorEngine.Proofs.AdamRelu.Momentum
import TensorEngine.Proofs.NetLaw.NormAdam
import TensorEngine.Proofs.NetLaw.Sgd
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit
import TensorEngine.Proofs.Programs.NonSmooth.TrainThm

namespace TensorEngine

open MeasureTheory

theorem network_unused_input_column_identity_holds : network_unused_input_column_identity := by
  intro act dact dl η n W U v z
  refine ⟨?_, ?_, Programs.GenX.netOut_replace_second act W U v z⟩
  · intro i
    simp [Programs.GenX.netGradU]
  · intro i
    simp [Programs.GenX.netStepU, Programs.GenX.netGradU]

theorem network_unused_input_column_run_identity_holds : network_unused_input_column_run_identity := by
  intro act dact dl η n W U v z t
  have h := Programs.GenX.sgdRun_replace_second act dact dl η W U v z t
  refine ⟨h.1, h.2, ?_⟩
  exact Programs.GenX.sgdRun_out_replace_second act dact dl η W U v z t

theorem adam_network_unused_input_column_run_identity_holds :
    adam_network_unused_input_column_run_identity := by
  intro c n θ z t
  have h := Programs.AdamMlp.run_replace_second c θ z t
  exact ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1,
    h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2.1,
    h.2.2.2.2.2.2.2.2.1, Programs.AdamMlp.run_out_replace_second c θ z t⟩

theorem network_initial_weights_joint_law_identity_holds : network_initial_weights_joint_law_identity := by
  intro M n w₀ w₁ w₂ h₀₁ h₀₂ h₁₂
  exact Programs.GenX.matsLaw_map_two_columns_blk w₀ w₁ w₂ h₀₁ h₀₂ h₁₂

theorem network_program_initial_columns_identity_holds : network_program_initial_columns_identity := by
  intro act dact dl η T n Ws
  exact ⟨Programs.GenX.tG_zero_eq_gaussianColumn act dact dl η T n Ws,
    Programs.GenX.tG_one_eq_gaussianColumn act dact dl η T n Ws⟩

theorem network_law_event_transport_identity_holds : network_law_event_transport_identity := by
  intro α β _ _ μ ν f hf hmap E hE
  rw [← hmap, Measure.map_apply hf hE]

theorem network_sgd_bad_event_measurable_identity_holds : network_sgd_bad_event_measurable_identity := by
  intro act dact dl ha hd hl η c ε n t
  exact Programs.GenX.measurableSet_sgdRun_bad act dact dl ha hd hl η c ε t

theorem network_initial_weights_with_unused_column_identity_holds :
    network_initial_weights_with_unused_column_identity := by
  intro M n w₀ w₁ w₂ w₃ h₀₁ h₀₂ h₀₃ h₁₂ h₁₃ h₂₃
  exact Programs.GenX.matsLaw_map_three_columns_blk w₀ w₁ w₂ w₃
    h₀₁ h₀₂ h₀₃ h₁₂ h₁₃ h₂₃

theorem netsor_mlp_t_steps_network_law_identity_holds :
    netsor_mlp_t_steps_network_law_identity := by
  intro act dact dl η T ha hd hl ⟨B, hB⟩ t ht
  exact Programs.GenX.sgd_out_limit_netLaw act dact dl ha.continuous.measurable hd.continuous.measurable
    hl.continuous.measurable η T t (Programs.GenX.tExec_out_limit_free ha hd hB hl (η := η) (T := T) ht)

open Programs.GenX.NonSmooth in
theorem netsor_relu_mlp_t_steps_network_law_identity_holds :
    netsor_relu_mlp_t_steps_network_law_identity := by
  intro dl η T hl hdl hη t ht
  have hND := relu_t_nonDegenerate (T := T) hl hη hdl
  exact Programs.GenX.sgd_out_limit_netLaw Ops.relu heav dl (by unfold Ops.relu; fun_prop) measurable_heav
    hl.continuous.measurable η T t ((relu_t_steps_out hl hη hND).2.2.2 t ht)

theorem adam_mlp_t_steps_network_law_identity_holds : adam_mlp_t_steps_network_law_identity := by
  intro c T hc hP
  have hRS := Programs.AdamMlp.rankStable_of_pivots hc T (Programs.AdamMlp.outerPL_star T hc).1
    (Programs.AdamMlp.outerPL_star T hc).2 hP
  exact ⟨fun t ht => Programs.AdamMlp.adam_out_limit_netLaw hc hRS ht,
    fun sel hsel f L hf => Programs.AdamMlp.adam_avg_limit_netLaw hc hRS sel hsel hf⟩

theorem adam_mlp_tanh_network_law_identity_holds : adam_mlp_tanh_network_law_identity := by
  intro η β₁ β₂ e0 T hη hb0 hb1 hb2 hb2' he c
  have hc := Programs.AdamMlp.reg_tanhCfg (η := η) (β₁ := β₁) hb2 hb2' he
  have hRS := Programs.AdamMlp.rankStable_tanhCfg T hη hb0 hb1 hb2 hb2' he
  exact ⟨fun t ht => Programs.AdamMlp.adam_out_limit_netLaw hc hRS ht,
    fun sel hsel f L hf => Programs.AdamMlp.adam_avg_limit_netLaw hc hRS sel hsel hf⟩

theorem norm_mlp_adam_t_steps_network_law_identity_holds : norm_mlp_adam_t_steps_network_law_identity := by
  intro c T hc hP
  have hRS := Programs.NormAdamExec.rankStable_of_pivots hc T (Programs.NormAdamExec.outerPL_star T hc).1
    (Programs.NormAdamExec.outerPL_star T hc).2 hP
  exact ⟨fun t ht => Programs.NormAdamExec.norm_adam_out_limit_netLaw hc hRS ht,
    fun sel hsel f L hf => Programs.NormAdamExec.norm_adam_avg_limit_netLaw hc hRS sel hsel hf⟩

theorem norm_mlp_adam_tanh_network_law_identity_holds : norm_mlp_adam_tanh_network_law_identity := by
  intro η β₁ β₂ εA εN γ ηG T hη hγ hb0 hb1 hb2 hb2' hεA hεN c
  have hc := Programs.NormAdamExec.reg_tanhCfg (η := η) (β₁ := β₁) (γ := γ) (ηG := ηG) hb2 hb2' hεA hεN
  have hRS := Programs.NormAdamExec.rankStable_tanhCfg (ηG := ηG) T hη hγ hb0 hb1 hb2 hb2' hεA hεN
  exact ⟨fun t ht => Programs.NormAdamExec.norm_adam_out_limit_netLaw hc hRS ht,
    fun sel hsel f L hf => Programs.NormAdamExec.norm_adam_avg_limit_netLaw hc hRS sel hsel hf⟩

theorem norm_mlp_adam_eps0_network_law_identity_holds : norm_mlp_adam_eps0_network_law_identity := by
  intro c T hc hε hact hP
  obtain ⟨δ, hδ, hμ, hout, havg⟩ := Programs.NormAdamExec.norm_adam_eps0_limit hc hε hact T hP
  have ha := (Programs.GenX.Lip.continuous hc.act).measurable
  have hd := (Programs.GenX.Lip.continuous hc.dact).measurable
  have hl := (Programs.GenX.Lip.continuous hc.dl).measurable
  exact ⟨δ, hδ, hμ, fun t ht => Programs.NormAdamExec.out_netLaw ha hd hl (hout t ht),
    fun sel hsel f L hf => Programs.NormAdamExec.avg_netLaw ha hd hl sel hf.continuous (havg sel hsel hf)⟩

theorem norm_mlp_adam_tanh_eps0_network_law_identity_holds : norm_mlp_adam_tanh_eps0_network_law_identity := by
  intro η β₁ β₂ εA εN γ ηG T hη hγ hb0 hb1 hb2 hb2' hεA hεN c
  obtain ⟨hinj, hd, hd2, hdl, -⟩ := Programs.GenX.tanh_logistic_T_hyps
  have hc : Programs.AdamMlp.Reg c.adam := Programs.AdamMlp.reg_tanhCfg hb2 hb2' hεA
  exact norm_mlp_adam_eps0_network_law_identity_holds c T hc hεN
    ⟨1, 1 / 2, by norm_num, fun _ hy => Programs.NormAdamExec.half_le_abs_tanh hy⟩
    (Programs.NormAdamExec.allPivots_clip hc hεN T hη hγ (Or.inr ⟨0, Real.tanh_zero⟩) hinj hd hd2 hdl hb0 hb1)

theorem norm_mlp_t_steps_network_law_identity_holds : norm_mlp_t_steps_network_law_identity := by
  intro act dact dl η γ ε T ha hd ⟨B, hB⟩ hl hε t ht
  exact Programs.NormNet.normNet_limits_netLaw ha hd hB hl hε η γ T ht

theorem norm_mlp_tanh_network_law_identity_holds : norm_mlp_tanh_network_law_identity := by
  obtain ⟨-, -, hl1, hl2, hl3, -, -, -⟩ := Programs.GenX.tanh_logistic_hyps
  intro η γ ε T hε t ht
  refine (Programs.NormNet.normNet_limits_netLaw hl1 hl2 (B := 1) (fun x => ?_) hl3 hε η γ T ht).1
  have := Programs.GenX.tanh_sq_le_one x
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg (Real.tanh x)]

open Programs.GenX.NonSmooth in
theorem adam_relu_t_steps_network_law_identity_holds : adam_relu_t_steps_network_law_identity := by
  refine ⟨fun dl η β₁ β₂ ε T hl hne hη hb0 hb1 hb2 hb2' hε => ?_,
    Programs.GenX.lip_dlogistic, Programs.GenX.tanh_logistic_T_hyps.2.2.2.1⟩
  intro c
  obtain ⟨hout, havg⟩ := Programs.AdamRelu.relu_adam_limit_momentum hl hne hη hb0 hb1 hb2 hb2' hε T
  have hr : Measurable (Ops.relu : ℝ → ℝ) := by unfold Ops.relu; fun_prop
  have hd := hl.continuous.measurable
  exact ⟨fun t ht => Programs.AdamMlp.out_netLaw hr measurable_heav hd (hout t ht),
    fun sel hsel f L hf => Programs.AdamMlp.avg_netLaw hr measurable_heav hd sel hf.continuous
      (havg sel hsel f L hf)⟩

theorem batch_mlp_t_steps_network_law_identity_holds : batch_mlp_t_steps_network_law_identity := by
  intro c ha hd ⟨B, hB⟩ hl t ht b hb
  exact ⟨BatchLimit.Cfg.out_limit_netLawD ha hd hB hl ht hb,
    fun φ hφ => BatchLimit.Cfg.avg_limit_netLawD ha hd hB hl ht hb hφ⟩

theorem batch_relu_mlp_t_steps_network_law_identity_holds : batch_relu_mlp_t_steps_network_law_identity := by
  intro c hact hdact hl hND hKO t ht b hb
  exact BatchLimit.Cfg.relu_out_limit_netLawD hact hdact hl hND hKO ht hb

theorem adam_batch_network_law_identity_holds : adam_batch_network_law_identity := by
  intro d c T hc hP
  have hRS := Programs.AdamBatch.rankStable_of_pivots hc T (Programs.AdamBatch.outerPL_star T hc).1
    (Programs.AdamBatch.outerPL_star T hc).2 hP
  exact ⟨fun t ht b hb => Programs.AdamBatch.adam_batch_out_netLaw hc hRS ht hb,
    fun sel hsel hselB f L hf => Programs.AdamBatch.adam_batch_avg_netLaw hc hRS sel hsel hselB hf⟩

theorem muon_batch_network_law_identity_holds : muon_batch_network_law_identity := by
  intro C μ ks act dact dl η lam ε0 hB hin ha hd hl hε hη hdact hdact2 hdl hbd hμ t ht b hb
  exact ⟨Programs.GenX.MuonBatch.muon_batch_out_netLaw ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ ht hb,
    fun k φ hφ => Programs.GenX.MuonBatch.muon_batch_avg_netLaw ha hd hl hε hB hin hη hdact hdact2 hdl hbd hμ ht hb
      k hφ⟩

theorem muon_mlp_t_steps_network_law_identity_holds : muon_mlp_t_steps_network_law_identity := by
  refine ⟨?_, ?_⟩
  swap
  · obtain ⟨hinj, hd, hd2, hdl, hbd⟩ := Programs.GenX.tanh_logistic_T_hyps
    exact ⟨Programs.GenX.lip_tanh, Programs.GenX.lip_dtanh, Programs.GenX.lip_dlogistic, hinj, hd, hd2, hdl, hbd⟩
  intro T μ ks act dact dl η lam ε0 ha hd hl hε hη hinj hdact hdact2 hdl hbd hμ t ht
  exact Programs.GenX.Muon.muon_out_limit_netLaw μ ks act dact dl η lam ε0 ha hd hl hε hη hinj hdact hdact2 hdl hbd
    hμ ht

end TensorEngine
