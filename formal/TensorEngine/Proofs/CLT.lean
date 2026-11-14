/- Proofs of the single-source CLT claims. -/
import TensorEngine.Generated.CLT
import TensorEngine.Proofs.CLT.FirstLayer
import TensorEngine.Proofs.CLT.HomogeneousRelu
import TensorEngine.Proofs.CLT.LayeredPL
import TensorEngine.Proofs.CLT.NetworkNative
import TensorEngine.Proofs.CLT.ReadoutRateWitness
import TensorEngine.Proofs.ReadoutL2.RevealCLT

namespace TensorEngine

theorem readout_first_chaos_identity_holds : readout_first_chaos_identity :=
  fun hf => ⟨ReadoutL2.firstChaos_pythagoras hf, ReadoutL2.variance_firstChaos hf,
    fun φ m U ξ => ⟨ReadoutL2.readout_firstChaos φ m U ξ, ReadoutL2.readout_variance φ m U ξ⟩⟩

theorem readout_init_second_moment_identity_holds : readout_init_second_moment_identity :=
  fun hφm ξ hφ => ⟨ReadoutL2.readout_mean hφm ξ hφ, ReadoutL2.readout_second_moment hφm ξ hφ⟩

theorem readout_init_second_moment_scaling_holds : readout_init_second_moment_scaling := by
  intro n N w hN hn
  rw [hn, ← Real.rpow_natCast, ← Real.rpow_mul hN.le, one_div, ← Real.rpow_neg hN.le]
  congr 1
  norm_num
  ring

theorem trained_reader_transcript_identity_holds : trained_reader_transcript_identity :=
  ⟨@ReadoutL2.reveal_out_one, @ReadoutL2.reveal_norm, @ReadoutL2.reveal_none,
    fun hc hd ηu ηv ξ => ReadoutL2.reveal_step_clt hc hd ηu ηv ξ⟩

theorem shared_matrix_readout_second_moment_identity_holds : shared_matrix_readout_second_moment_identity :=
  fun hm hn => ⟨ReadoutL2.shared_second_moment hm hn, ReadoutL2.fresh_second_moment hm hn⟩

theorem netsor_first_layer_joint_clt_identity_holds : netsor_first_layer_joint_clt_identity :=
  fun x ψ hψ => CLT.netsor_first_layer_joint_clt x hψ

theorem network_joint_readout_clt_identity_holds : network_joint_readout_clt_identity :=
  fun mat tr σ φ ψ F hφ hψ hF hRS => CLT.network_joint_readout_clt mat tr σ hφ hψ hF hRS

theorem network_joint_readout_clt_free_identity_holds : network_joint_readout_clt_free_identity :=
  fun mat tr σ φ ψ F hφ hψ hF hMF => CLT.network_joint_readout_clt_free mat tr σ hφ hψ hF hMF

theorem network_layer_clt_identity_holds : network_layer_clt_identity :=
  fun mat tr σ φ ψ F hφ hψ hF hRS D => CLT.network_layer_clt mat tr σ hφ hψ hF hRS

theorem network_layer_clt_free_identity_holds : network_layer_clt_free_identity :=
  fun mat tr σ φ ψ F hφ hψ hF hMF D => CLT.network_layer_clt_free mat tr σ hφ hψ hF hMF

theorem init_mlp_readout_clt_identity_holds : init_mlp_readout_clt_identity :=
  fun act ha => ⟨CLT.initVariance_gaussian_recursion ha, CLT.native_mlp_readout_clt ha⟩

theorem shifted_tanh_mlp_readout_clt_identity_holds : shifted_tanh_mlp_readout_clt_identity :=
  CLT.native_shiftedTanh_readout_clt

theorem netsor_first_layer_square_clt_identity_holds : netsor_first_layer_square_clt_identity :=
  CLT.netsor_first_layer_square_clt

theorem homogeneous_energy_clt_identity_holds : homogeneous_energy_clt_identity :=
  fun φ hh d0 σ x l => ⟨CLT.homogeneous_energy_clt hh d0 σ x l,
    CLT.homEnergyVariance_succ σ φ (Ops.meanSquare d0 x) l⟩

theorem linear_chain_energy_clt_identity_holds : linear_chain_energy_clt_identity :=
  CLT.linear_chain_energy_clt

theorem relu_he_energy_clt_identity_holds : relu_he_energy_clt_identity :=
  CLT.relu_he_energy_clt

theorem mlp_readout_test_bound_identity_holds : mlp_readout_test_bound_identity :=
  fun d0 x σ φ Lφ hφ n hn l hq H LH hH => CLT.mlp_readout_test_bound d0 x σ hφ hn l hq H hH

theorem linear_mlp_readout_test_bound_identity_holds : linear_mlp_readout_test_bound_identity :=
  fun n hn H L hH => CLT.linear_mlp_readout_test_bound hn H hH

theorem one_particle_output_not_gaussian_identity_holds : one_particle_output_not_gaussian_identity :=
  ⟨CLT.oneParticleOutput_variance, CLT.oneParticleOutput_fourth, CLT.oneParticleOutput_not_gaussian⟩

theorem correlated_network_readout_clt_identity_holds : correlated_network_readout_clt_identity :=
  ⟨CLT.correlated_network_covariance, CLT.correlated_network_covariance_det,
    CLT.correlated_network_readout_clt⟩

theorem layered_joint_energy_statistic_clt_identity_holds : layered_joint_energy_statistic_clt_identity :=
  fun φ ψ Cφ Cψ pφ pψ hφc hφ hψc hψ d0 σ x l hpos =>
    CLT.layered_joint_energy_statistic_clt hφc hφ hψc hψ d0 σ x l hpos

theorem two_layer_joint_statistic_clt_identity_holds : two_layer_joint_statistic_clt_identity :=
  fun φ ψ Cφ Cψ pφ pψ hφc hφ hψc hψ d0 σ x hx hq =>
    CLT.two_layer_joint_statistic_clt hφc hφ hψc hψ d0 σ x hx hq

theorem shifted_tanh_cos_joint_clt_identity_holds : shifted_tanh_cos_joint_clt_identity :=
  ⟨CLT.shiftedTanh_cos_propagation_pos, CLT.shiftedTanh_cos_joint_clt⟩

theorem layered_energy_clt_identity_holds : layered_energy_clt_identity :=
  fun φ Cφ pφ hφc hφ d0 σ x l hpos => CLT.layered_energy_clt hφc hφ d0 σ x l hpos

theorem layered_pseudolipschitz_clt_identity_holds : layered_pseudolipschitz_clt_identity :=
  fun φ ψ Cφ L pφ p hφc hφ hψ d0 σ x l hpos =>
    CLT.layered_pseudoLipschitz_clt hφc hφ hψ d0 σ x l hpos

theorem layered_finite_pseudolipschitz_clt_identity_holds : layered_finite_pseudolipschitz_clt_identity :=
  fun φ ψ Cφ L pφ p hφc hφ hψ d0 σ x l hpos =>
    CLT.layered_finite_pseudoLipschitz_clt hφc hφ hψ d0 σ x l hpos

theorem shifted_tanh_layered_cos_clt_identity_holds : shifted_tanh_layered_cos_clt_identity :=
  fun l => ⟨CLT.shiftedTanh_layered_cos_propagation_pos l, CLT.shiftedTanh_layered_cos_clt l⟩

theorem layered_gram_clt_identity_holds : layered_gram_clt_identity :=
  fun _ _ hσ hφc hφ d0 x l hK => CLT.layered_gram_clt hσ hφc hφ d0 x l hK

theorem layered_gram_statistic_joint_clt_identity_holds : layered_gram_statistic_joint_clt_identity :=
  fun _ _ _ _ _ hσ hφc hφ hψc hψ d0 x l hK =>
    CLT.layered_gram_statistic_joint_clt hσ hφc hφ hψc hψ d0 x l hK

theorem mlp_gram_statistic_joint_clt_identity_holds : mlp_gram_statistic_joint_clt_identity :=
  fun _ _ _ _ _ _ _ hσ hφc hφ hnc hψc hψ d0 x hx l =>
    CLT.mlp_gram_statistic_joint_clt hσ hφc hφ hnc hψc hψ d0 x hx l

theorem linear_mlp_gram_clt_witness_identity_holds : linear_mlp_gram_clt_witness_identity :=
  CLT.linear_mlp_gram_clt_witness

theorem layered_gram_statistic_joint_clt_smooth_identity_holds :
    layered_gram_statistic_joint_clt_smooth_identity :=
  fun _ _ _ _ _ hφ hψ d0 x l => CLT.layered_gram_statistic_joint_clt_smooth hφ hψ d0 x l

theorem mlp_gram_statistic_joint_clt_smooth_identity_holds : mlp_gram_statistic_joint_clt_smooth_identity :=
  fun _ _ _ _ _ _ _ hφ2 hφ hψ d0 x l => CLT.mlp_gram_statistic_joint_clt_smooth hφ2 hφ hψ d0 x l

theorem netsor_clt_identity_holds : netsor_clt_identity :=
  fun σ φ hφ k hv _ _ _ _ hψ => CLT.netsor_clt σ φ hφ k hv hψ

theorem linear_netsor_clt_witness_identity_holds : linear_netsor_clt_witness_identity :=
  CLT.linear_netsor_clt_witness

theorem duplicated_mlp_gram_clt_witness_identity_holds : duplicated_mlp_gram_clt_witness_identity :=
  CLT.duplicated_mlp_gram_clt_witness

end TensorEngine
