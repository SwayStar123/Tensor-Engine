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
            "stability and desiderata constraints are infeasible (conflicting rows: {}))")
UNSATISFIED = "order solution kept: enforced solution still violates the requested desiderata"
COUPLED_REASONS = {f"model_zoo/completep_transformer/{optimizer}": UNSATISFIED for optimizer in OPTIMIZERS}
# Witness rows of each stability conflict (the same under every optimizer)
CONFLICT_ROWS = {
    "deep_transformer_alpha_half": {
        "depth=1": ("change of stream stream; ln_mlp's own change is not below its init scale; "
                    "residual op 'res_mlp' has imposed scale on input 1 (parameters 'W_down', 'W_up', 'ln_mlp'); "
                    "stream stream changes by O(1) per step; term of Dlocal[W_down]; term of Dlocal[W_up]; "
                    "term of Dlocal[act]; term of Dshared[ln_mlp]"),
        "depth=1, width=1": ("change of stream stream; ln_attn's own change is not below its init scale; "
                             "stream stream changes by O(1) per step; term of Dlocal[W_o]; term of Dlocal[W_v]; "
                             "term of Dlocal[attn]; term of Dlocal[merge]; term of Dshared[ln_attn]; "
                             "term of F[probs], under the pinned values of sigma[W_o], sigma[W_v], sigma[ln_attn]"),
    },
    "dropout_stack_alpha_half": {
        "depth=1": ("change of stream stream; ln's own change is not below its init scale; "
                    "residual op 'res' has imposed scale on input 1 (parameters 'W_down', 'W_up', 'ln'); "
                    "stream stream changes by O(1) per step; term of Dlocal[W_down]; term of Dlocal[W_up]; "
                    "term of Dlocal[drop]; term of Dlocal[u]; term of Dshared[ln]"),
        "depth=1, width=1": ("change of stream stream; ln's own change is not below its init scale; "
                             "stream stream changes by O(1) per step; term of Dlocal[W_down]; term of Dlocal[W_up]; "
                             "term of Dlocal[drop]; term of Dlocal[u]; "
                             "term of Dshared[ln], under the pinned values of sigma[W_down], sigma[W_up], sigma[ln]"),
    },
    "prenorm_tanh_stack": {
        "depth=1": ("W's own change is not below its init scale; change of stream stream; "
                    "residual op 'res' has imposed scale on input 1 (parameter 'W'); "
                    "stream stream changes by O(1) per step; term of Dshared[W]; term of F[a]; term of F[ln]"),
        "depth=1, width=1": ("W's own change is not below its init scale; change of stream stream; "
                             "stream stream changes by O(1) per step; term of Dshared[W]; term of F[a]; "
                             "term of F[ln], under the pinned values of sigma[W]"),
    },
}
CONFLICTS = {f"model_zoo/{model}/{optimizer}": {ray: CONFLICT.format(witness) for ray, witness in rays.items()}
             for model, rays in CONFLICT_ROWS.items() for optimizer in OPTIMIZERS}


@pytest.mark.slow
def test_shipped_derivation_desiderata_outcomes_are_stable():
    """Freeze the manifest, enforced axes, coupled rays, fallback reasons and stability conflicts."""
    outcomes = scan(jobs=3)
    assert len(EXPECTED_LABELS) == 183
    assert set(outcomes) == EXPECTED_LABELS
    expected = {label: {"enforced": (), "coupled_unmet": {}, "conflicts": {}} for label in EXPECTED_LABELS}
    for label, reason in COUPLED_REASONS.items():
        expected[label]["coupled_unmet"] = {"depth=1, width=1": reason}
    for label, rays in CONFLICTS.items():
        expected[label]["conflicts"] = rays
    assert outcomes == expected
