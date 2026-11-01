/- Proofs of the single-source CLT claims. -/
import TensorEngine.Generated.CLT
import TensorEngine.Proofs.CLT.FirstLayer
import TensorEngine.Proofs.CLT.HomogeneousRelu
import TensorEngine.Proofs.CLT.ReadoutRateWitness

namespace TensorEngine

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
  fun act ha => ⟨CLT.initVariance_gaussian_recursion ha, CLT.init_mlp_readout_clt ha⟩

theorem shifted_tanh_mlp_readout_clt_identity_holds : shifted_tanh_mlp_readout_clt_identity :=
  CLT.shiftedTanh_mlp_readout_clt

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
  fun d0 x σ φ Lφ hφ n hn l hq H B LH hB hH => CLT.mlp_readout_test_bound d0 x σ hφ hn l hq H hB hH

theorem linear_mlp_readout_test_bound_identity_holds : linear_mlp_readout_test_bound_identity :=
  fun n hn H B L hB hH => CLT.linear_mlp_readout_test_bound hn H hB hH

theorem one_particle_output_not_gaussian_identity_holds : one_particle_output_not_gaussian_identity :=
  ⟨CLT.oneParticleOutput_variance, CLT.oneParticleOutput_fourth, CLT.oneParticleOutput_not_gaussian⟩

theorem correlated_network_readout_clt_identity_holds : correlated_network_readout_clt_identity :=
  ⟨CLT.correlated_network_covariance, CLT.correlated_network_covariance_det,
    CLT.correlated_network_readout_clt⟩

end TensorEngine
