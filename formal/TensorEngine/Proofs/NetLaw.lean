import TensorEngine.Generated.NetLaw
import TensorEngine.Proofs.AdamRelu.Momentum
import TensorEngine.Proofs.NetLaw.AdamBatchRelu
import TensorEngine.Proofs.NetLaw.AdamDegree
import TensorEngine.Proofs.NetLaw.MuonEps0
import TensorEngine.Proofs.NetLaw.NormAdamRelu
import TensorEngine.Proofs.NetLaw.ReluFresh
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
    hl.continuous.measurable η T t (Programs.GenX.matsLaw_readsNet _)
    (Programs.GenX.tExec_out_limit_free ha hd hB hl (η := η) (T := T) ht)

open Programs.GenX.NonSmooth in
theorem netsor_relu_mlp_t_steps_network_law_identity_holds :
    netsor_relu_mlp_t_steps_network_law_identity := by
  intro dl η T hl hdl hη t ht
  have hND := relu_t_nonDegenerate (T := T) hl hη hdl
  exact Programs.GenX.sgd_out_limit_netLaw Ops.relu heav dl (by unfold Ops.relu; fun_prop) measurable_heav
    hl.continuous.measurable η T t (Programs.GenX.matsLaw_readsNet _) ((relu_t_steps_out hl hη hND).2.2.2 t ht)

theorem adam_mlp_t_steps_network_law_identity_holds : adam_mlp_t_steps_network_law_identity := by
  intro c T hc hb hd
  exact ⟨fun t ht => Programs.AdamMlp.adam_out_limit_netLaw hc hb hd ht,
    fun sel hsel f L hf => Programs.AdamMlp.adam_avg_limit_netLaw hc hb hd sel hsel hf⟩

theorem adam_net_avg_all_degrees_network_law_identity_holds : adam_net_avg_all_degrees_network_law_identity := by
  refine ⟨fun c T hc _D sel hsel hpiv p f L hf =>
      Programs.StableDeg.adam_net_avg_all_degrees_network_law hc sel hsel hpiv p f L hf,
    fun c T hc _D sel hsel hk p f L hf =>
      Programs.StableDeg.adam_net_avg_all_degrees_no_pivot_network_law hc sel hsel hk p f L hf,
    fun c T hc hη hinj hd hd2 hdl hb0 hb1 _D sel hsel p f L hf =>
      Programs.StableDeg.adam_net_avg_all_degrees_class_network_law hc hη hinj hd hd2 hdl hb0 hb1 sel hsel p f L hf,
    ?_⟩
  intro η β₁ β₂ e0 T hb2 hb2' he hη hb0 hb1 c _D sel hsel p f L hf
  exact Programs.StableDeg.adam_tanh_all_degrees_network_law η β₁ β₂ e0 T hb2 hb2' he hη hb0 hb1 sel hsel p f L hf

theorem norm_mlp_adam_t_steps_network_law_identity_holds : norm_mlp_adam_t_steps_network_law_identity := by
  intro c T ha hb hd hε
  exact ⟨fun t ht => Programs.NormAdamExec.norm_adam_out_limit_netLaw ha hb hd hε ht,
    fun sel hsel f L hf => Programs.NormAdamExec.norm_adam_avg_limit_netLaw ha hb hd hε sel hsel hf⟩

theorem norm_mlp_adam_eps0_network_law_identity_holds : norm_mlp_adam_eps0_network_law_identity := by
  intro c T hc hb hd hε hact
  obtain ⟨δ₀, hδ₀, h⟩ := Programs.NormAdamExec.norm_adam_eps0_limit hc hb hd hε hact T
  have ha := (Programs.GenX.Lip.continuous hc.act).measurable
  have hd' := (Programs.GenX.Lip.continuous hd).measurable
  have hl := (Programs.GenX.Lip.continuous hc.dl).measurable
  refine ⟨δ₀, hδ₀, fun δ hδ hδδ₀ => ?_⟩
  obtain ⟨hμ, -, hout, havg⟩ := h δ hδ hδδ₀
  exact ⟨hμ, fun t ht => Programs.NormAdamExec.out_netLaw ha hd' hl (hout t ht),
    fun sel hsel f L hf => Programs.NormAdamExec.avg_netLaw ha hd' hl sel hf.continuous (havg sel hsel hf)⟩

theorem norm_mlp_adam_relu_network_law_identity_holds : norm_mlp_adam_relu_network_law_identity := by
  intro c T hact hdact hdl hne hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hεN
  exact ⟨fun t ht => Programs.NormAdamExec.norm_adam_relu_out_netLaw hact hdact hdl hne hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hεN ht,
    fun sel hsel f L hf => Programs.NormAdamExec.norm_adam_relu_avg_netLaw hact hdact hdl hne hη hγ hβ0 hβ1 hβ₂ hβ₂' hε
      hεN sel hsel hf⟩

theorem norm_mlp_adam_relu_eps0_network_law_identity_holds : norm_mlp_adam_relu_eps0_network_law_identity := by
  intro c T hact hdact hdl hne hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hεN
  obtain ⟨δ₀, hδ₀, h⟩ :=
    Programs.NormAdamExec.norm_adam_relu_eps0_limit c T hact hdact hdl hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hne hεN
  obtain ⟨ha, hd, hl⟩ := Programs.NormAdamExec.relu_measurable hact hdact hdl
  refine ⟨δ₀, hδ₀, fun δ hδ hδδ₀ => ?_⟩
  obtain ⟨hμ, -, hout, havg⟩ := h δ hδ hδδ₀
  exact ⟨hμ, fun t ht => Programs.NormAdamExec.out_netLaw ha hd hl (hout t ht),
    fun sel hsel f L hf => Programs.NormAdamExec.avg_netLaw ha hd hl sel hf.continuous (havg sel hsel hf)⟩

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
  obtain ⟨hout, havg⟩ := Programs.AdamRelu.relu_adam_limit_momentum hl T hne hη hb0 hb1 hb2 hb2' hε
  have hr : Measurable (Ops.relu : ℝ → ℝ) := by unfold Ops.relu; fun_prop
  have hd := hl.continuous.measurable
  exact ⟨fun t ht => Programs.AdamMlp.out_netLaw hr measurable_heav hd (hout t ht),
    fun sel hsel f L hf => Programs.AdamMlp.avg_netLaw hr measurable_heav hd sel hf.continuous
      (havg sel hsel f L hf)⟩

theorem batch_mlp_t_steps_network_law_identity_holds : batch_mlp_t_steps_network_law_identity := by
  intro c ha hd ⟨B, hB⟩ hl t ht b hb
  have hm := fun b => (hl b).continuous.measurable
  exact ⟨BatchLimit.Cfg.out_netLawD ha.continuous.measurable hd.continuous.measurable hm
      (BatchLimit.Cfg.exec_out_limit_free ha hd hB hl ht hb),
    fun φ hφ => BatchLimit.Cfg.avg_netLawD ha.continuous.measurable hd.continuous.measurable hm
      hφ.continuous.measurable (BatchLimit.Cfg.trained_avg_limit_free ha hd hB hl ht hb hφ)⟩

theorem batch_relu_mlp_t_steps_network_law_identity_holds : batch_relu_mlp_t_steps_network_law_identity := by
  intro c hact hdact hl hKO t ht b hb
  obtain ⟨ha, hd⟩ := BatchLimit.Cfg.relu_measurable hact hdact
  have hm := fun b => (hl b).continuous.measurable
  exact ⟨BatchLimit.Cfg.out_netLawD ha hd hm ((BatchLimit.Cfg.relu_limit hact hdact hl hKO).2.2 t ht b hb),
    fun φ hφ => BatchLimit.Cfg.avg_netLawD ha hd hm hφ.continuous.measurable
      (BatchLimit.Cfg.relu_trained_avg hact hdact hl hKO ht hb hφ)⟩

theorem batch_relu_network_law_fresh_identity_holds : batch_relu_network_law_fresh_identity := by
  intro c hact hdact hl hX hF hB t ht b hb
  exact BatchLimit.Cfg.relu_network_law_fresh hact hdact hl hX hF hB ht hb

theorem batch_relu_network_law_one_step_identity_holds : batch_relu_network_law_one_step_identity := by
  intro c hT hact hdact hl hX t ht b hb
  exact BatchLimit.Cfg.relu_network_law_one_step hT hact hdact hl hX ht hb

theorem adam_batch_network_law_identity_holds : adam_batch_network_law_identity := by
  intro d c T hc hdb hd
  exact ⟨fun t ht b hb => Programs.AdamBatch.adam_batch_out_netLaw hc hdb hd ht hb,
    fun sel hsel hselB f L hf => Programs.AdamBatch.adam_batch_avg_netLaw hc hdb hd sel hsel hselB hf⟩

theorem adam_batch_relu_network_law_identity_holds : adam_batch_relu_network_law_identity := by
  intro d c T hact hdact hdl hne hη hβ0 hβ1 hβ₂ hβ₂' hε hx hdisj
  have R : Programs.AdamBatch.ReluDisj c :=
    ⟨hact, hdact, hdl, hη, hβ0, hβ1, hβ₂, hβ₂', hε, hx, hdisj⟩
  exact ⟨fun t ht b hb => Programs.AdamBatch.adam_batch_relu_out_netLaw R hne ht hb,
    fun sel hsel hselB f L hf => Programs.AdamBatch.adam_batch_relu_avg_netLaw R hne sel hsel hselB hf⟩

theorem adam_batch_relu_limit_network_law_identity_holds : adam_batch_relu_limit_network_law_identity := by
  intro d c T hact hdact hdl hβ₂ hβ₂' hε hN
  exact ⟨fun t ht b hb =>
      Programs.AdamBatch.adam_batch_relu_out_netLaw_of_nullTop hact hdact hdl hβ₂ hβ₂' hε hN ht hb,
    fun sel hsel hselB f L hf =>
      Programs.AdamBatch.adam_batch_relu_avg_netLaw_of_nullTop hact hdact hdl hβ₂ hβ₂' hε hN sel hsel hselB hf⟩

theorem muon_batch_network_law_identity_holds : muon_batch_network_law_identity := by
  intro C μ ks act dact dl η lam ε0 hB ha hd hl ⟨Bd, hdB⟩ hε hτ t ht b hb
  exact ⟨Programs.GenX.MuonBatch.muon_batch_out_netLaw ha hd hdB hl hε hτ hB ht hb,
    fun k φ hφ => Programs.GenX.MuonBatch.muon_batch_avg_netLaw ha hd hdB hl hε hτ hB ht hb k hφ⟩

theorem muon_mlp_t_steps_network_law_identity_holds : muon_mlp_t_steps_network_law_identity := by
  refine ⟨?_, ?_⟩
  swap
  · exact ⟨Programs.GenX.lip_tanh, Programs.GenX.lip_dtanh, Programs.GenX.lip_dlogistic, 1, BatchLimit.dtanh_bdd⟩
  intro T μ ks act dact dl η lam ε0 ha hd hl ⟨Bd, hdB⟩ hε hτ t ht
  exact ⟨Programs.GenX.Muon.muon_out_limit_netLaw ha hd hdB hl hε hτ ht,
    fun k φ hφ => Programs.GenX.Muon.muon_avg_netLaw ha hd hdB hl hε hτ ht k hφ⟩

theorem muon_eps0_network_law_identity_holds : muon_eps0_network_law_identity := by
  intro ks lam hlam
  exact Programs.GenX.Muon.muon_eps0_network_law ks hlam

theorem attention_adam_network_law_identity_holds : attention_adam_network_law_identity := by
  intro S d c T hc
  exact ⟨fun t ht => Programs.AttentionAdam.Prog.limits_netLaw hc t ht,
    fun sel hsel f L hf => Programs.AttentionAdam.Prog.avg_netLaw hc sel hsel hf⟩

end TensorEngine
