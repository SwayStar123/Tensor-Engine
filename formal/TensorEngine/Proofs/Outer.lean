/- Proofs of the generated claim statements of area Outer (`TensorEngine/Generated/Outer.lean`, generated from
   `tensor_engine/claims/outer.py`). Lemmas under `Proofs/Programs/{Outer,OuterAS,OuterRate,OuterNG}/`. -/
import TensorEngine.Generated.Outer
import TensorEngine.Proofs.Programs.OuterNG.InterleavedMaster
import TensorEngine.Proofs.Programs.OuterNG.RateReplacements
import TensorEngine.Proofs.Programs.OuterNG.ScalarPartials

namespace TensorEngine

theorem nexort_language_identity_holds : nexort_language_identity :=
  fun mat tr => ⟨fun σ _r _ψ hψ _n k => Programs.GenX.resampleGen_law mat tr _ (Programs.Outer.meas_xO σ hψ) k,
    fun σ φ ψ _n Ws => ⟨fun c _ _ h' h'' γ => Programs.Outer.gvarsT_embed mat tr σ φ ψ Ws c h' h'' γ,
      fun _c _ h γ => Programs.Outer.gvarsT_embed_even mat tr σ φ ψ Ws h γ,
      fun _ _ hb γ => Programs.Outer.reg_embed_mom mat tr σ φ ψ Ws hb γ⟩⟩

theorem nexort_master_identity_holds : nexort_master_identity :=
  fun _mat _tr _σ _r _ψ K hψ => ⟨Programs.Outer.momBdd_xO hψ.unif K, Programs.Outer.master_xO hψ K⟩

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
  @Programs.OuterNG.nexort_ae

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

theorem nexort_scalar_rate_witness_identity_holds : nexort_scalar_rate_witness_identity :=
  Programs.OuterRate.nexort_scalar_rate_witness

theorem nexort_shifted_avg_rate_witness_identity_holds : nexort_shifted_avg_rate_witness_identity :=
  Programs.OuterRate.nexort_shifted_avg_rate_witness

theorem nexort_feedback_rate_as_identity_holds : nexort_feedback_rate_as_identity :=
  @Programs.OuterNG.nexort_feedback_rate_as

theorem gaussian_feedback_rate_witness_identity_holds : gaussian_feedback_rate_witness_identity :=
  Programs.OuterNG.gaussian_feedback_rate_witness

theorem nongaussian_master_identity_holds : nongaussian_master_identity :=
  @Programs.OuterNG.nongaussian_master

theorem rademacher_feedback_witness_identity_holds : rademacher_feedback_witness_identity :=
  Programs.OuterNG.rademacher_feedback_witness

theorem nongaussian_scalar_in_probability_identity_holds : nongaussian_scalar_in_probability_identity :=
  @Programs.OuterNG.nongaussian_scalar_in_probability

theorem nongaussian_scalar_complete_identity_holds : nongaussian_scalar_complete_identity :=
  @Programs.OuterNG.nongaussian_scalar_complete

theorem nongaussian_scalar_rate_identity_holds : nongaussian_scalar_rate_identity :=
  @Programs.OuterNG.nongaussian_scalar_rate

theorem gaussian_empirical_probability_identity_holds : gaussian_empirical_probability_identity :=
  @Programs.OuterNG.gaussian_empirical_probability

theorem gaussian_empirical_complete_identity_holds : gaussian_empirical_complete_identity :=
  @Programs.OuterNG.gaussian_empirical_complete

theorem gaussian_empirical_ae_identity_holds : gaussian_empirical_ae_identity :=
  @Programs.OuterNG.gaussian_empirical_ae

theorem nongaussian_empirical_probability_identity_holds : nongaussian_empirical_probability_identity :=
  @Programs.OuterNG.nongaussian_empirical_probability

theorem nongaussian_empirical_complete_identity_holds : nongaussian_empirical_complete_identity :=
  @Programs.OuterNG.nongaussian_empirical_complete

theorem nongaussian_empirical_ae_identity_holds : nongaussian_empirical_ae_identity :=
  @Programs.OuterNG.nongaussian_empirical_ae

theorem complete_order_iff_subpower_envelope_identity_holds : complete_order_iff_subpower_envelope_identity :=
  @Programs.OuterNG.complete_order_iff_subpower_envelope

theorem gaussian_quantization_floor_identity_holds : gaussian_quantization_floor_identity :=
  @Programs.OuterNG.gaussian_quantization_floor

theorem nexort_master_theorem_identity_holds : nexort_master_theorem_identity :=
  @Programs.OuterNG.nexort_master_theorem

theorem nexort_ket_clauses_identity_holds : nexort_ket_clauses_identity :=
  @Programs.OuterNG.nexort_ket_clauses

theorem nexort_ket_law_identity_holds : nexort_ket_law_identity :=
  @Programs.OuterNG.nexort_ket_law

theorem nexort_wasserstein_witness_identity_holds : nexort_wasserstein_witness_identity :=
  Programs.OuterNG.nexort_wasserstein_witness

theorem nexort_scalar_wasserstein_identity_holds : nexort_scalar_wasserstein_identity :=
  @Programs.OuterNG.nexort_scalar_wasserstein

theorem nexort_pl_wasserstein_identity_holds : nexort_pl_wasserstein_identity :=
  @Programs.OuterNG.nexort_pl_wasserstein

theorem nexort_vector_wasserstein_identity_holds : nexort_vector_wasserstein_identity :=
  @Programs.OuterNG.nexort_vector_wasserstein

theorem nexort_scalar_partials_identity_holds : nexort_scalar_partials_identity :=
  @Programs.OuterNG.nexort_scalar_partials

theorem nexort_scalar_partials_random_identity_holds : nexort_scalar_partials_random_identity :=
  @Programs.OuterNG.nexort_scalar_partials_random

theorem nexort_vector_partials_identity_holds : nexort_vector_partials_identity :=
  @Programs.OuterNG.nexort_vector_partials

theorem nexort_vector_partials_random_identity_holds : nexort_vector_partials_random_identity :=
  @Programs.OuterNG.nexort_vector_partials_random

theorem nexort_vector_wasserstein_nongaussian_identity_holds : nexort_vector_wasserstein_nongaussian_identity :=
  @Programs.OuterNG.nexort_vector_wasserstein_nongaussian

theorem nexort_vector_wasserstein_nongaussian_witness_identity_holds :
    nexort_vector_wasserstein_nongaussian_witness_identity :=
  Programs.OuterNG.nexort_vector_wasserstein_nongaussian_witness

theorem transcript_theorem_B_identity_holds : transcript_theorem_B_identity := by
  intro M V d P K hs E c hnd p δ hp hδ
  exact Programs.OuterNG.Transcript.theorem_B (K := K) P hs E c hnd (p := p) (δ := δ) hp hδ

theorem transcript_theorem_T_identity_holds : transcript_theorem_T_identity := by
  intro M V d P K hs E c hnd p δ hp hδ
  exact Programs.OuterNG.theorem_T P (K := K) hs E c hnd (p := p) hp (δ := δ) hδ

theorem transcript_theorem_T_cond_identity_holds : transcript_theorem_T_cond_identity := by
  intro M V d P K hs E c hnd q δ hq hδ M_pow
  exact Programs.OuterNG.theorem_T_cond P (K := K) hs E c hnd (q := q) hq (δ := δ) hδ M_pow

theorem nexort_vector_wasserstein_nongaussian_general_identity_holds :
    nexort_vector_wasserstein_nongaussian_general_identity :=
  @Programs.OuterNG.nexort_vector_wasserstein_nongaussian_general

theorem nexort_vector_wasserstein_nongaussian_general_witness_identity_holds :
    nexort_vector_wasserstein_nongaussian_general_witness_identity :=
  Programs.OuterNG.nexort_vector_wasserstein_nongaussian_general_witness

theorem nondegenerate_rows_nongaussian_identity_holds : nondegenerate_rows_nongaussian_identity := by
  intro M V d P K hs E c hnd m σ q ε hq hε
  exact Programs.OuterNG.nondegenerate_rows_nongaussian P (K := K) hs E c hnd (m := m) σ (q := q) hq (ε := ε) hε

theorem frozen_g10_identity_holds : frozen_g10_identity :=
  @Programs.OuterNG.frozen_g10

theorem nexort_rows_nongaussian_identity_holds : nexort_rows_nongaussian_identity := by
  intro M V d a b N hS E c q ε hq hε
  exact Programs.OuterNG.nexort_rows_nongaussian N hS E c (q := q) hq (ε := ε) hε

end TensorEngine
