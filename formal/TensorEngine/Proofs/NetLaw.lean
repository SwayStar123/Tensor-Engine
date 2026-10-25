import TensorEngine.Generated.NetLaw
import TensorEngine.Proofs.NetLaw.Lemmas
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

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
  have h3 : 3 < Programs.GenX.tK T + 1 := by
    have hm : Programs.GenX.bsz T ≤ Programs.GenX.bsz T * (T + 1) := Nat.le_mul_of_pos_right _ (Nat.succ_pos T)
    unfold Programs.GenX.tK
    unfold Programs.GenX.bsz at hm ⊢
    omega
  refine Programs.GenX.netLaw_tendsto (0 : Fin (Programs.GenX.tK T + 1)) ⟨1, by omega⟩ ⟨2, by omega⟩ ⟨3, h3⟩
    (by simp [Fin.ext_iff]) (by simp [Fin.ext_iff]) (by simp [Fin.ext_iff]) (by simp [Fin.ext_iff])
    (by simp [Fin.ext_iff]) (by simp [Fin.ext_iff])
    (fun n θ => Programs.GenX.netOut act (Programs.GenX.sgdRun act dact dl η θ t).2.1
      (Programs.GenX.sgdRun act dact dl η θ t).1 (Programs.GenX.sgdRun act dact dl η θ t).2.2 ![1, 0])
    (fun n => ?_) ?_
  · have hs := Programs.GenX.continuous_sgdRun act dact dl ha.continuous hd.continuous hl.continuous η (n := n) t
    have hac := ha.continuous
    refine Continuous.measurable ?_
    unfold Programs.GenX.netOut Programs.GenX.netH2 Programs.GenX.netH1
    simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
    fun_prop
  · have hlim := Programs.GenX.tExec_out_limit_free ha hd hB hl (η := η) (T := T) ht
    refine fun ε hε => (hlim ε hε).congr fun n => congrArg _ (Set.ext fun Ws => ?_)
    change (_ ≤ |Programs.GenX.netOut act _ _ _ _ - _|) ↔ (_ ≤ |Programs.GenX.netOut act _ _ _ _ - _|)
    rw [Programs.GenX.programNetworkWeights_run_out_eq_tState]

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

theorem muon_mlp_t_steps_network_law_identity_holds : muon_mlp_t_steps_network_law_identity := by
  intro T μ ks act dact dl η lam ε0 ha hd hl hε hη hinj hdact hdact2 hdl hbd hμ t ht
  exact Programs.GenX.Muon.muon_out_limit_netLaw μ ks act dact dl η lam ε0 ha hd hl hε hη hinj hdact hdact2 hdl hbd
    hμ ht

end TensorEngine
