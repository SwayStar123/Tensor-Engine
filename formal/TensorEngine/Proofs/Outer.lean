/- Proofs of the generated claim statements of area Outer (`TensorEngine/Generated/Outer.lean`, generated from
   `tensor_engine/claims/outer.py`). Lemmas under `Proofs/Programs/{Outer,OuterAS,OuterRate}/`. -/
import TensorEngine.Generated.Outer
import TensorEngine.Proofs.Programs.Outer.MomBdd
import TensorEngine.Proofs.Programs.OuterAS.Counterexample
import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.Proofs.Programs.OuterRate.Copy
import TensorEngine.Proofs.Programs.OuterRate.Master
import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Proofs.Programs.OuterRate.Witness

namespace TensorEngine

theorem nexort_language_identity_holds : nexort_language_identity :=
  fun mat tr => ⟨fun σ _r _ψ hψ _n k => Programs.GenX.resampleGen_law mat tr _ (Programs.Outer.meas_xO σ hψ) k,
    fun σ φ ψ _n Ws => ⟨fun c _ _ h' h'' γ => Programs.Outer.gvarsT_embed mat tr σ φ ψ Ws c h' h'' γ,
      fun _c _ h γ => Programs.Outer.gvarsT_embed_even mat tr σ φ ψ Ws h γ,
      fun _ _ hb γ => Programs.Outer.reg_embed_mom mat tr σ φ ψ Ws hb γ⟩⟩

theorem nexort_master_identity_holds : nexort_master_identity :=
  fun _mat _tr _σ _r _ψ K hψ => ⟨Programs.Outer.momBdd_xO hψ K, Programs.Outer.master_xO hψ K⟩

theorem nexort_witness_identity_holds : nexort_witness_identity :=
  ⟨Programs.Outer.kernW_pl, fun _ _ G ha α => Programs.Outer.reg_kernW_one G ha α,
    fun _ _ G ha α => Programs.Outer.reg_kernW_two G ha α, fun K b u => Programs.Outer.frz_kernW_pos K b u,
    (Programs.Outer.master_xO Programs.Outer.kernW_pl 3).2.2⟩

theorem nexort_deterministic_identity_holds : nexort_deterministic_identity :=
  @Programs.OuterAS.nexort_deterministic

theorem nexort_tight_moments_identity_holds : nexort_tight_moments_identity :=
  @Programs.OuterAS.nexort_tight_moments

theorem nexort_in_probability_identity_holds : nexort_in_probability_identity :=
  @Programs.OuterAS.nexort_in_probability

theorem nexort_complete_identity_holds : nexort_complete_identity :=
  @Programs.OuterAS.nexort_complete

theorem nexort_ae_identity_holds : nexort_ae_identity :=
  @Programs.OuterAS.nexort_ae

theorem nexort_ae_every_coupling_identity_holds : nexort_ae_every_coupling_identity :=
  @Programs.OuterAS.nexort_ae_every_coupling

theorem nexort_as_init_not_complete_identity_holds : nexort_as_init_not_complete_identity :=
  Programs.OuterAS.nexort_as_init_not_complete

theorem nexort_copy_product_diverges_identity_holds : nexort_copy_product_diverges_identity :=
  Programs.OuterAS.nexort_copy_product_diverges

theorem nexort_scalar_rate_identity_holds : nexort_scalar_rate_identity :=
  @Programs.OuterRate.nexort_scalar_rate

theorem nexort_vector_rate_identity_holds : nexort_vector_rate_identity :=
  @Programs.OuterRate.nexort_vector_rate

theorem nexort_scalar_rate_as_identity_holds : nexort_scalar_rate_as_identity :=
  @Programs.OuterRate.nexort_scalar_rate_as

theorem nexort_vector_rate_as_identity_holds : nexort_vector_rate_as_identity :=
  @Programs.OuterRate.nexort_vector_rate_as

theorem nexort_gaussian_vector_projection_identity_holds : nexort_gaussian_vector_projection_identity :=
  @Programs.OuterRate.nexort_gaussian_vector_projection

theorem nexort_as_init_counterexample_identity_holds : nexort_as_init_counterexample_identity :=
  Programs.OuterRate.nexort_as_init_counterexample

theorem nexort_scalar_rate_witness_identity_holds : nexort_scalar_rate_witness_identity :=
  Programs.OuterRate.nexort_scalar_rate_witness

end TensorEngine
