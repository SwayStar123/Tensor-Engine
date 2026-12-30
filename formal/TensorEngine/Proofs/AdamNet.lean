/- Proofs of the generated AdamNet claim statements. -/
import TensorEngine.Generated.AdamNet
import TensorEngine.Proofs.AdamNet.ProductRule
import TensorEngine.Proofs.AdamNet.ProductWitness
import TensorEngine.Proofs.AdamNet.VecPos

namespace TensorEngine

theorem adam_net_exec_eq_identity_holds : adam_net_exec_eq_identity := by
  intro Tag Mat Vec _ _ _ net hwf T t ht n Ws i
  exact Programs.AdamNet.Net.exec_eq hwf ht Ws i

theorem adam_net_mom_limit_identity_holds : adam_net_mom_limit_identity := by
  intro Tag Mat Vec _ _ _ net T hreg hwf hno t ht a
  exact Programs.AdamNet.Net.mom_limit hreg hwf hno ht a

theorem adam_net_avg_limit_identity_holds : adam_net_avg_limit_identity := by
  intro Tag Mat Vec _ _ _ net T hreg hwf hno D sel hsel f L hf
  exact Programs.AdamNet.Net.avg_limit hreg hwf hno sel hsel hf

theorem adam_net_own_limit_identity_holds : adam_net_own_limit_identity := by
  intro Tag Mat Vec _ _ _ net T hreg hwf hno t ht a k e ha
  exact Programs.AdamNet.Net.own_limit hreg hwf hno ht ha

theorem adam_net_vown_limit_identity_holds : adam_net_vown_limit_identity := by
  intro Tag Mat Vec _ _ _ net T hreg hwf hno t ht D vs rs hrs
  exact ⟨Programs.AdamNet.Net.vown_limit hreg hwf hno ht vs hrs,
    Programs.AdamNet.Net.vown_mean_limit hreg hwf hno ht vs hrs⟩

theorem adam_net_step_alignment_identity_holds : adam_net_step_alignment_identity := by
  intro α β _ _ P μ μ' _ _ L R c hc hL hR
  exact ⟨Programs.AdamNet.integral_adS₁_mul_pairing_pos_iff_gram hc hL hR,
    Programs.AdamNet.integral_ownVec_sq_pos hc hL hR⟩

theorem adam_net_const_history_identity_holds : adam_net_const_history_identity := by
  intro c hc t g
  exact Programs.AdamNet.adS_const_hist c hc t g

theorem adam_net_zero_lr_static_identity_holds : adam_net_zero_lr_static_identity := by
  intro Tag Mat Vec _ net _ _ T t Of hreg hO hz hA
  exact ⟨fun ht a => Programs.AdamNet.Net.momR_mStar_static hreg hO hz hA ht a,
    fun hβ₁ hcons a k e tr h ht => Programs.AdamNet.Net.zStar_static hreg hO hz hA hβ₁ hcons h ht⟩

theorem adam_net_parity_identity_holds : adam_net_parity_identity := by
  intro Tag Mat Vec _ net _ _ T fm fv ρ ρv J hreg hwf hP
  exact ⟨fun ha hρ => Programs.AdamNet.Net.mStar_odd hreg hwf hP ha hρ,
    fun ha hi hown => Programs.AdamNet.Net.own_ms_zero hreg hwf hP ha hi hown⟩

theorem adam_net_lr_continuity_identity_holds : adam_net_lr_continuity_identity := by
  intro Tag Mat Vec _ _ _ net T hreg hwf t
  refine ⟨fun ht a η₀ => Programs.AdamNet.Net.momStar_cont hreg hwf ht a η₀, ?_⟩
  intro ht a k e ha
  exact ⟨fun η₀ => Programs.AdamNet.Net.ownDir_cont hreg hwf ht ha η₀,
    Programs.AdamNet.Net.ownStar_div_tendsto hreg hwf ht ha⟩

theorem adam_net_small_lr_positivity_identity_holds : adam_net_small_lr_positivity_identity := by
  intro Tag Mat Vec _ _ _ net T hreg hwf t ht
  refine ⟨?_, ?_⟩
  · intro hβ₁ a k e ha hk hdir
    exact Programs.AdamNet.Net.exists_ownStar_pos_of_dir hreg hwf hβ₁ ht ha hk hdir
  · intro D vs rs hrs
    exact ⟨fun hpos => Programs.AdamNet.Net.exists_vownStar_pos hreg hwf ht vs hrs hpos,
      fun hne => Programs.AdamNet.Net.eventually_vownMean_ne hreg hwf ht vs hrs hne⟩

-- Trained product lemmas, not an unconditional credit for the GIA identity.
#print axioms Programs.AdamNet.Net.decode_exec
#print axioms Programs.AdamNet.Net.Poly.kernPL
#print axioms Programs.Outer.row_moment_bound
#print axioms Programs.Outer.mean_modes
#print axioms Programs.AdamNet.Net.poly_avg_limit
#print axioms Programs.AdamNet.Net.mul_backward_limit
#print axioms Programs.AdamNet.Net.mul_backward_rule
#print axioms Programs.AdamNet.Net.unit_mul_backward
#print axioms Programs.AdamNet.SwiGLU.trained_both
#print axioms Programs.AdamNet.SwiGLU.gradient
#print axioms Programs.AdamNet.SwiGLU.moving_history

end TensorEngine
