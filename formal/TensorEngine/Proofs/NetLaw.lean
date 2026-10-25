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
  intro act dact dl η T ha hd hl ⟨B, hB⟩ t ht ε hε
  have hlim := Programs.GenX.tExec_out_limit_free ha hd hB hl (η := η) (T := T) ht ε hε
  convert hlim using 1
  funext n
  let E := {θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) |
    ε ≤ |Programs.GenX.netOut act (Programs.GenX.sgdRun act dact dl η θ t).2.1
      (Programs.GenX.sgdRun act dact dl η θ t).1
      (Programs.GenX.sgdRun act dact dl η θ t).2.2 ![1, 0] -
      ∫ ξ, Programs.GenX.tPsi act dact dl η T (Programs.GenX.outIdx T t)
        (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg (Programs.GenX.thetaStarG
          (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)
          (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) 4 c c)
        (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.outIdx T t)
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)
            (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) ξ)
        ∂(Programs.stdPi (Programs.GenX.outIdx T t))|}
  have hmap := Programs.GenX.matsLaw_map_programNetworkWeights
    (M := Programs.GenX.tK T + 1) (n := n) (0 : Fin (Programs.GenX.tK T + 1))
    ⟨1, by unfold Programs.GenX.tK Programs.GenX.bsz; omega⟩
    ⟨2, by unfold Programs.GenX.tK Programs.GenX.bsz; omega⟩
    ⟨3, by
      have hm : Programs.GenX.bsz T ≤ Programs.GenX.bsz T * (T + 1) :=
        Nat.le_mul_of_pos_right _ (Nat.succ_pos T)
      unfold Programs.GenX.tK
      unfold Programs.GenX.bsz at hm ⊢
      omega⟩ (by exact Fin.ne_of_val_ne (by norm_num)) (by exact Fin.ne_of_val_ne (by norm_num))
    (by exact Fin.ne_of_val_ne (by norm_num)) (by exact Fin.ne_of_val_ne (by norm_num))
    (by exact Fin.ne_of_val_ne (by norm_num)) (by exact Fin.ne_of_val_ne (by norm_num))
  have hme : MeasurableSet E := Programs.GenX.measurableSet_sgdRun_bad act dact dl
    ha.continuous hd.continuous hl.continuous η _ ε t
  rw [← hmap, Measure.map_apply _ hme]
  · apply congrArg
    ext Ws
    change (_ ≤ |Programs.GenX.netOut act _ _ _ _ - _|) ↔
      (_ ≤ |Programs.GenX.netOut act _ _ _ _ - _|)
    rw [Programs.GenX.programNetworkWeights_run_out_eq_tState]
  · unfold Programs.GenX.programNetworkWeights Programs.GenX.networkWeights
    refine Measurable.prodMk (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
      (Measurable.prodMk (Programs.measurable_blk _) (Programs.GenX.measurable_gaussianColumn _))
    by_cases hj : j = 0
    · simp [hj]
      exact (measurable_pi_apply i).comp (Programs.GenX.measurable_gaussianColumn _)
    · simp [hj]
      exact (measurable_pi_apply i).comp (Programs.GenX.measurable_gaussianColumn _)

end TensorEngine
