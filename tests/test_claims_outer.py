"""Registry coverage for the NE⊗OR⊤ claims."""

from tensor_engine.claims import AREAS, outer


def test_outer_claim_names():
    assert AREAS["Outer"] is outer
    assert {claim.name for claim in outer.CLAIMS} == {
        "nexort_language",
        "nexort_master",
        "nexort_witness",
        "nexort_deterministic",
        "nexort_tight_moments",
        "nexort_in_probability",
        "nexort_complete",
        "nexort_ae",
        "nexort_ae_every_coupling",
        "nexort_as_init_not_complete",
        "nexort_copy_product_diverges",
        "nexort_scalar_rate",
        "nexort_vector_rate",
        "nexort_scalar_rate_as",
        "nexort_vector_rate_as",
        "nexort_scalar_rate_witness",
        "nexort_shifted_avg_rate_witness",
        "nongaussian_master",
        "nongaussian_scalar_in_probability",
        "nongaussian_scalar_complete",
        "nongaussian_scalar_ae",
        "nongaussian_scalar_lp",
        "nongaussian_scalar_rate_as",
        "nongaussian_scalar_rate",
        "gaussian_empirical_probability",
        "gaussian_empirical_complete",
        "gaussian_empirical_ae",
        "nongaussian_empirical_probability",
        "nongaussian_empirical_complete",
        "nongaussian_empirical_ae",
        "complete_order_iff_subpower_envelope",
        "log_copy_scaled_moments",
        "wasserstein_sampling_comparison",
        "gaussian_quantization_floor",
        "gaussian_input_sampling_floor",
    }
