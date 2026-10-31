/- Proofs of the generated claim statements of area DepthRay (`TensorEngine/Generated/DepthRay.lean`, generated from
   `tensor_engine/claims/depth_ray.py`); each applies a module theorem of `Proofs/DepthRay/`. -/
import TensorEngine.Generated.DepthRay
import TensorEngine.Proofs.DepthRay.AvgEvent
import TensorEngine.Proofs.DepthRay.Exponents

namespace TensorEngine

theorem depth_ray_sgd_exponents_identity_holds : depth_ray_sgd_exponents_identity := by
  exact DepthRay.sgd_exponents_identity

theorem avg_opnorm_event_identity_holds : avg_opnorm_event_identity :=
  fun L n hn => DepthRay.avg_opnorm_event L n hn

theorem prenorm_sgd_t_steps_alpha_one_identity_holds : prenorm_sgd_t_steps_alpha_one_identity :=
  fun act dact dl ε γ ω _ _ _ hb hε _ _ _ _ _ T hc0 hη0 hω hω1 hR =>
    DepthRay.sgd_t_steps_alpha_one act dact dl ε γ ω hb hε T hc0 hη0 hω hω1 hR

theorem prenorm_sgd_t_steps_alpha_one_rho_identity_holds : prenorm_sgd_t_steps_alpha_one_rho_identity :=
  fun act dact dl ε γ ω _ _ _ hb hε _ hρ _ _ _ _ _ T hc0 hη0 hω hω1 hR hU hV hθ =>
    DepthRay.sgd_t_steps_alpha_one_rho act dact dl ε γ ω hb hε hρ T hc0 hη0 hω hω1 hR hU hV hθ

theorem prenorm_one_step_lower_alpha_one_identity_holds : prenorm_one_step_lower_alpha_one_identity :=
  fun _ _ _ _ _ _ _ _ _ _ hL _ _ _ _ hη0 hθ hζ0 halign hζ => DepthRay.oneStep_lower_alpha_one hL hη0 hθ hζ0 halign hζ

theorem prenorm_one_step_lower_alpha_one_small_identity_holds : prenorm_one_step_lower_alpha_one_small_identity :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ R hL hε hb hρ hR hW _ _ _ _ _ _ hRs hc0 hη0 hrr hsmall hν0 hζ0 hμ hν hζ =>
    DepthRay.oneStep_lower_alpha_one_small R hL hε hb hρ hR hW hRs hc0 hη0 hrr hsmall hν0 hζ0 hμ hν hζ

theorem depth_coherence_slack_identity_holds : depth_coherence_slack_identity :=
  ⟨fun _ _ S k x0 s0 _ _ _ L hL hK hy hown hP => Rules.TrainedDeep.substack_slack S k x0 s0 L hL hK hy hown hP,
    fun _ _ S k x0 s0 _ _ _ _ _ hQ hR => Rules.TrainedDeep.prefix_split_add S k x0 s0 hQ hR,
    fun _ _ S x0 s0 _ _ hL _ _ _ _ hK hM hP => Rules.TrainedDeep.prefix_slack_one S x0 s0 hL hK hM hP⟩

theorem prefix_l2_identity_holds : prefix_l2_identity :=
  fun hL ξ b d _ _ hV hB hξ2 hb2 horth hξ hb => DepthRay.prefix_l2 hL ξ b d hV hB hξ2 hb2 horth hξ hb

theorem prefix_max_slack_identity_holds : prefix_max_slack_identity :=
  fun ℱ ξ b hξ2 hb2 horth hsub _ hy => DepthRay.prefix_max_slack ℱ ξ b hξ2 hb2 horth hsub hy

theorem stream_min_ms_identity_holds : stream_min_ms_identity :=
  ⟨fun _ _ hn _ _ _ ht hY u y hym hyc hyb => DepthRay.stream_min_ms hn ht hY u y hym hyc hyb,
    fun _ _ hn _ _ _ _ _ _ _ hε ht hA h0 hlip hm hα hL u => DepthRay.netX_min_ms_ray hn hε ht hA h0 hlip hm hα hL u,
    fun _ _ hn _ _ _ hε ht u => DepthRay.two_matrix_min_ms hn hε ht u⟩

theorem init_backward_alpha_half_identity_holds : init_backward_alpha_half_identity := by
  intro act dact dl A Bd Bl ε γ n L u v hε hb hdm hn hL c0 ρ s hc0 hρ hs
  exact DepthRay.netDk_init_bound u v hε hb hdm hn hL hc0 hρ hs

theorem init_stream_ms_joint_ray_identity_holds : init_stream_ms_joint_ray_identity := by
  intro n L hn hL ε c₀ m δ hε hm hδ u hδu q hq0 hq hLδ
  exact DepthRay.two_matrix_joint_ray hn hL hε hm hδ u hδu hq0 hq hLδ

theorem prenorm_mlp_trained_alpha_one_identity_holds : prenorm_mlp_trained_alpha_one_identity :=
  ⟨Rules.TrainedDeep.mlp_rule_scales,
    fun _ _ hr _ _ _ _ _ _ _ _ _ _ Hs _ hg hz Cx => Rules.TrainedDeep.mlp_trained_one_natural hr Hs hg hz Cx⟩

theorem ngpt_mlp_transport_identity_holds : ngpt_mlp_transport_identity := by
  intro n m L ka kb eps epsB factor A S β lam d0 aA aB dA dB step step' x0 Wa Wa' Wb Wb' hstep hstep' hdstep haA haB hdA
    hdB hA hA' hB' hdA' hdB' heps heps' hepsB hA0 hL hd0 hd0' hx0 hS hβ hlam hbf0 hsmall
  exact DepthRay.ngpt_mlp_transport hstep hstep' hdstep haA haB hdA hdB hA hA' hB' hdA' hdB' heps heps' hepsB hA0 hL
    hd0 hd0' hx0 hS hβ hlam hbf0 hsmall

theorem ngpt_mlp_transport_init_identity_holds : ngpt_mlp_transport_init_identity :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ hn heps heps' hepsB hA hL hd0 hd0' hx0 hS hlam hstep =>
      DepthRay.ngpt_mlp_transport_init hn heps heps' hepsB hA hL hd0 hd0' hx0 hS hlam hstep,
    fun _ _ _ _ _ _ _ _ _ _ hn hm heps heps' hepsB hA hL hd0 hd0' hx0 hstep =>
      DepthRay.init_mlp_branch_lower hn hm heps heps' hepsB hA hL hd0 hd0' hx0 hstep⟩

theorem init_stream_limit_alpha_one_identity_holds : init_stream_limit_alpha_one_identity :=
  ⟨fun _ _ hn _ _ _ _ _ _ hε ht hA h0 hlip hm hL u => DepthRay.netX_init_limit_ray hn hε ht hA h0 hlip hm hL u,
    fun act dact dl ε γ c L ηu ηW ηv ω _ hn u v l => DepthRay.zero_branch_one_step act dact dl ε γ c L ηu ηW ηv ω hn u v l⟩

end TensorEngine
