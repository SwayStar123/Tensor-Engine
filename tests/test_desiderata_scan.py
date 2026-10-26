"""Repository scan regression for desiderata-enforcement outcomes."""
import pytest

from tools.desiderata_scan import scan

MODELS = (
    "attention_heads", "attention_head_dim", "attention_norm_unit", "attention_scaled", "cat_norm",
    "completep_transformer", "copy_sum", "copy_sum_frozen", "copy_sum_growing_slot", "deep_transformer",
    "deep_transformer_alpha_half", "deep_transformer_biases", "deep_transformer_fixed_heads",
    "deep_transformer_gqa", "deep_transformer_gqa_fixed_heads", "deep_transformer_logit_scale",
    "deep_transformer_modern", "deep_transformer_normalized", "deep_transformer_position_lookup",
    "deep_transformer_tied", "deep_transformer_tied_depth", "deep_transformer_modern_tied_depth",
    "dropout_attention", "dropout_attention_example", "dropout_attention_fixed_seq", "dropout_mlp",
    "dropout_mlp_example", "dropout_stack_alpha_half", "dropout_stack_example", "gated_residual",
    "gated_residual_broadcast", "gpt", "hdit", "lookup_mlp", "lookup_mlp_fixed_vocab", "lookup_mlp_positions",
    "lookup_mlp_tied", "mlp", "mlp_tanh_no_bias", "mlp_unit_bias", "multi_stream", "multi_stream_sigmoid",
    "prenorm_mlp_stack", "prenorm_mlp_stack_gains", "prenorm_mlp_stack_normalized", "prenorm_tanh_stack",
    "slow_stream", "tied_roundtrip", "untied_roundtrip", "transformer", "transformer_glu", "transformer_heads",
    "transformer_qk_norm", "two_heads", "two_heads_detached",
)
OPTIMIZERS = ("adam", "muon", "sgd")
FRONTEND = ("cnn", "gpt", "llama", "mlp")
GEOMETRIES = ("mup", "unit", "hyperp", "ngpt", "synthesis", "block_unit_rms")
EXPECTED_LABELS = (
    {f"model_zoo/{model}/{optimizer}" for model in MODELS for optimizer in OPTIMIZERS}
    | {f"frontend/{model}/{optimizer}" for model in FRONTEND for optimizer in OPTIMIZERS}
    | {f"geometry/{geometry}" for geometry in GEOMETRIES}
)
CONFLICT = ("the stated desiderata conflict with stability (no stable parameterization exists: HiGHS Infeasible; "
            "stability and desiderata constraints are infeasible)")
# CompleteP's literal 1/N score factor caps the scores' change at N^-1 while ALiBi keeps scores_alibi Θ(1): non-lazy
# scores_alibi / probs is infeasible on width (the relaxation hid it behind a loose Dshared[scores])
SCORES_SPLIT = ("the stated desiderata conflict with stability ([{}] no alternative of the stability case split "
                "'Dshared[scores] attains one of its terms' is attainable)")
CONFLICTS = {
    f"model_zoo/{model}/{optimizer}": {"depth=1": CONFLICT, "depth=1, width=1": CONFLICT}
    for model in ("deep_transformer_alpha_half", "dropout_stack_alpha_half", "prenorm_tanh_stack")
    for optimizer in OPTIMIZERS
} | {
    f"model_zoo/completep_transformer/{optimizer}": {ray: SCORES_SPLIT.format(axis)
                                                     for ray, axis in (("width=1", "width"),
                                                                       ("depth=1, width=1", "depth=1, width=1"))}
    for optimizer in OPTIMIZERS
}


@pytest.mark.slow
def test_shipped_derivation_desiderata_outcomes_are_stable():
    """Freeze the manifest, enforced axes, coupled rays, fallback reasons and stability conflicts."""
    outcomes = scan(jobs=3)
    assert len(EXPECTED_LABELS) == 183
    assert set(outcomes) == EXPECTED_LABELS
    expected = {label: {"enforced": (), "coupled_unmet": {}, "conflicts": {}} for label in EXPECTED_LABELS}
    for label, rays in CONFLICTS.items():
        expected[label]["conflicts"] = rays
    assert outcomes == expected
