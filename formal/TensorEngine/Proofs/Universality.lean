/- Proofs of the generated claim statements of area Universality (`TensorEngine/Generated/Universality.lean`,
   generated from `tensor_engine/claims/universality.py`). One `<claim>_identity_holds` per claim, each a wrapper of
   the theorem proved under `Proofs/Programs/Univ/`. -/
import TensorEngine.Generated.Universality
import TensorEngine.Proofs.NetLaw.Mix
import TensorEngine.Proofs.Programs.Univ.Haar.Master

namespace TensorEngine

open Programs.Univ

theorem netsor_general_master_univ_identity_holds : netsor_general_master_univ_identity :=
  fun hμ hmom => netsor_general_master_univ hμ hmom

theorem netsor_general_master_univ_subg_identity_holds : netsor_general_master_univ_subg_identity :=
  fun hμ hs => netsor_general_master_univ_subG hμ hs

theorem master_univ_mix_identity_holds : master_univ_mix_identity :=
  ⟨fun hμ hmom => master_univ_mix hμ hmom, fun μ n => mixLaw_univ μ n, fun μ n => mixLaw_empty μ n⟩

theorem netsor_general_master_univ_lip_identity_holds : netsor_general_master_univ_lip_identity :=
  fun hμ hs => netsor_general_master_univ_lip_deg hμ hs

theorem netsor_layered_univ_identity_holds : netsor_layered_univ_identity :=
  ⟨fun hμ hmom => netsor_layered_univ hμ hmom,
   fun act x0 => ⟨layered_mlp act x0, layered_res act x0⟩⟩

theorem netsor_layered_haar_identity_holds : netsor_layered_haar_identity :=
  Haar.netsor_layered_haar

theorem haar_orthogonal_init_identity_holds : haar_orthogonal_init_identity :=
  ⟨Haar.haarLaw_mem_orthogonalGroup_ae, fun hU => Haar.haarLaw_map_mul hU, fun hV => Haar.haarLaw_map_mul_right hV,
   Haar.haarMats_opNorm_null⟩

theorem haar_transposed_witness_identity_holds : haar_transposed_witness_identity :=
  ⟨fun hn => Haar.ms_witness_haar hn, Haar.ms_witness_gauss⟩

theorem operator_norm_subgaussian_identity_holds : operator_norm_subgaussian_identity :=
  ⟨fun hν => opNorm_bad_le_subG hν, fun hμ => opNorm_tendsto_subG hμ⟩

theorem entry_laws_standardised_identity_holds : entry_laws_standardised_identity :=
  ⟨std_subG_uniform, std_subG_rademacher, fun ha => std_subG_truncGauss ha,
   fun hb h0 => ⟨fun hv => std_map_div_sqrt hb h0 hv, subG_map_div_sqrt hb h0⟩⟩

theorem netsor_tanh_uniform_identity_holds : netsor_tanh_uniform_identity :=
  ⟨netsor_tanh_uniform, netsor_tanh_rademacher, ms_tanh_uniform⟩

theorem netsor_tanh_two_matrix_witness_identity_holds : netsor_tanh_two_matrix_witness_identity :=
  fun σ => ⟨limit_tanh_two σ, fun h0 h1 => limit_tanh_two_pos h0 h1, ms_tanh_two_uniform σ⟩

theorem netsor_relu_two_matrix_witness_identity_holds : netsor_relu_two_matrix_witness_identity :=
  fun σ => ⟨limit_relu_two σ, fun h0 h1 => limit_relu_two_pos h0 h1, ms_relu_two_uniform_lip σ,
    ms_relu_two_uniform_layered σ⟩

theorem netsor_mlp_t_steps_executed_univ_identity_holds : netsor_mlp_t_steps_executed_univ_identity :=
  fun hμ hs ha hd hB hl haP hdP S => tExec_out_limit_univ hμ hs ha hd hB hl haP hdP S

theorem netsor_mlp_t_steps_network_law_univ_identity_holds : netsor_mlp_t_steps_network_law_univ_identity :=
  mlpT_network_law_univ

theorem netsor_mlp_tanh_logistic_univ_identity_holds : netsor_mlp_tanh_logistic_univ_identity :=
  mlpT_tanh_logistic_univ

end TensorEngine
