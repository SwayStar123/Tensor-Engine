/- Proofs of the generated claim statements of area DepthRay (`TensorEngine/Generated/DepthRay.lean`, generated from
   `tensor_engine/claims/depth_ray.py`); each applies a module theorem of `Proofs/DepthRay/`. -/
import TensorEngine.Generated.DepthRay
import TensorEngine.Proofs.DepthRay.Exponents
import TensorEngine.Proofs.NormStreamJoint.Floor

namespace TensorEngine

theorem depth_ray_sgd_exponents_identity_holds : depth_ray_sgd_exponents_identity := by
  exact DepthRay.sgd_exponents_identity

theorem avg_opnorm_event_identity_holds : avg_opnorm_event_identity :=
  fun L n _ _ _ hn ha ha2 ht hδ => DepthRay.avg_opnorm_event L n hn ha ha2 ht hδ

theorem prenorm_sgd_t_steps_alpha_one_identity_holds : prenorm_sgd_t_steps_alpha_one_identity :=
  DepthRay.sgd_t_steps_alpha_one

theorem prenorm_sgd_t_steps_alpha_one_rho_identity_holds : prenorm_sgd_t_steps_alpha_one_rho_identity :=
  DepthRay.sgd_t_steps_alpha_one_rho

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
    fun _ _ hn _ _ _ hε ht u htu => DepthRay.two_matrix_min_ms hn hε ht u htu⟩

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

theorem ngpt_transport_local_identity_holds : ngpt_transport_local_identity := by
  intro n L eps epsB factor A d0 step F K x0 y0 heps heps' hepsB hA hL hd0 hd hx0 hy0 he hK hF j m hjm hmL
  exact NormStreamJoint.ngpt_transport_local heps heps' hepsB hA hL hd0 hd hx0 hy0 he hK hF j m hjm hmL

theorem ngpt_mlp_transport_init_identity_holds : ngpt_mlp_transport_init_identity :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ hn heps heps' hepsB hA hL hd0 hd0' hx0 hS hlam hstep =>
      DepthRay.ngpt_mlp_transport_init hn heps heps' hepsB hA hL hd0 hd0' hx0 hS hlam hstep,
    fun _ _ _ _ _ _ _ _ _ _ hn hm heps heps' hepsB hA hL hd0 hd0' hx0 hstep =>
      DepthRay.init_mlp_branch_lower hn hm heps heps' hepsB hA hL hd0 hd0' hx0 hstep⟩

theorem init_stream_limit_alpha_one_identity_holds : init_stream_limit_alpha_one_identity :=
  ⟨fun _ _ hn _ _ _ _ _ _ hε ht hA h0 hlip hm hL u => DepthRay.netX_init_limit_ray hn hε ht hA h0 hlip hm hL u,
    fun act dact dl ε γ c L ηu ηW ηv ω _ hn u v l => DepthRay.zero_branch_one_step act dact dl ε γ c L ηu ηW ηv ω hn u v l⟩

theorem backward_leave_one_out_identity_holds : backward_leave_one_out_identity := by
  intro act dact dl A Bd Bl Bd2 Bl2 ε γ c0 R V hb hd2 hl2 hε hc0 hR
  exact DepthRay.netDk_loo_L2 hb hd2 hl2 γ hε hc0 hR

theorem trained_limit_one_step_alpha_one_identity_holds : trained_limit_one_step_alpha_one_identity :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ hb hd2 hl2 hε hc0 hR ηu η0 ηv ω =>
      DepthRay.d1_one_step hb hd2 hl2 hε hc0 hR ηu η0 ηv ω,
    fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ hb hd2 hl2 hε hc0 hR ηu η0 ηv ω =>
      DepthRay.d1_euler hb hd2 hl2 hε hc0 hR ηu η0 ηv ω⟩

theorem zero_branch_ode_alpha_one_identity_holds : zero_branch_ode_alpha_one_identity :=
  ⟨fun _ _ _ _ _ _ _ _ _ hε hb c0 ηu η0 V => DepthRay.zbeta_ode hε hb c0 ηu η0 V,
    fun act _ _ _ _ _ ε γ hε hb ω β => by
      refine ⟨_, ?_, fun n hn => DepthRay.kap_L1 hε hb ω β hn⟩
      have h := DepthRay.kap_L1 (γ := γ) hε hb ω β Nat.one_pos
      have h0 : 0 ≤ ∫ X : Fin 1 → Fin 2 → ℝ, |DepthRay.kap act ε γ ω (fun i => X i 0) (fun i => X i 1) β
          - DepthRay.kapLim act ε γ ω β| ∂DepthRay.rowLaw 1 := MeasureTheory.integral_nonneg fun _ => abs_nonneg _
      simpa using h0.trans h,
    DepthRay.cross_L1, DepthRay.ms_L1⟩

theorem trained_limit_joint_ray_alpha_one_identity_holds : trained_limit_joint_ray_alpha_one_identity := by
  intro act dact dl A Bd Bl Bd2 Bl2 ε γ c0 hb hd2 hl2 hε hc0 ηu η0 ηv ω
  obtain ⟨βs, h0, hβ, h⟩ := DepthRay.f1_limit hb hd2 hl2 hε hc0 ηu η0 ηv ω
  exact ⟨βs, h0, hβ, fun _ _ ha ha2 ht => h ha ha2 ht⟩

theorem trained_limit_joint_ray_nondegenerate_identity_holds : trained_limit_joint_ray_nondegenerate_identity := by
  intro dl _ _ ε γ c0 ηu η0 ηv ω βs β0 _ _ hε hγ hc0 hω hη0 hl hs0 h00 hs h0
  exact DepthRay.f1_limit_nondegenerate hε hγ hc0.ne' hω hη0 ηv hl hs0 h00 hs h0

theorem prefix_linear_one_step_alpha_half_identity_holds : prefix_linear_one_step_alpha_half_identity := by
  intro n L _ η ηE e hL c0 ηv j hj
  exact DepthRay.DriftHalf.prefix_tangent_executed L η ηE e hL c0 ηv j hj

end TensorEngine
