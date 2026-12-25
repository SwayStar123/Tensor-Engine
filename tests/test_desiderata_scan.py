"""Repository scan regression for desiderata-enforcement outcomes."""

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
CONFLICT = ("the stated desiderata conflict with stability (no stable parameterization exists: every case of the "
            "stability and desiderata constraints is infeasible; conflicting rows: {})")
# CompleteP's literal 1/N score factor caps the scores' change at N^-1 times the O(1) q / k changes (b_q, b_k: the
# biased projections), while ALiBi keeps scores_alibi Theta(1): non-lazy scores_alibi is infeasible on width
SCORES = ("b_q is O(1) at init; b_q changes by O(1) per step; b_k is O(1) at init; b_k changes by O(1) per step, "
          "with desiderata: scores_alibi's own change is not below its init scale; Dshared[scores] attains one of its "
          "terms; Dlocal[scores] attains one of its terms")
# The canonical conflict (rows, then desiderata) of each stability conflict (the same under every optimizer); the
# stream rows are its grown-map change, read coherently over depth
STREAM = "stream stream's grown-map change is O(1) per step"
GROWN = "grown-map change of stream stream"
CONFLICT_ROWS = {
    "completep_transformer": {"width=1": SCORES, "depth=1, width=1": SCORES},
    "deep_transformer_alpha_half": {
        "depth=1": (
            f"{STREAM}; term of Dshared[ln_attn]; term of Dlocal[W_v]; term of F[probs]; term of Dlocal[attn]; "
            f"term of Dlocal[merge]; term of Dlocal[W_o]; {GROWN}, with desiderata: residual op 'res_attn' has imposed "
            "scale on input 1 (parameters 'W_o', 'W_v', 'ln_attn'); ln_attn's own change is not below its init scale"),
        "depth=1, width=1": (
            f"{STREAM}; term of Dshared[ln_attn]; term of Dlocal[W_v]; term of F[probs]; term of Dlocal[attn]; "
            f"term of Dlocal[merge]; term of Dlocal[W_o]; {GROWN}, with desiderata: ln_attn's own change is not below "
            "its init scale, under the pinned values of sigma[W_o], sigma[W_v], sigma[ln_attn]"),
    },
    "dropout_stack_alpha_half": {
        "depth=1": (
            f"{STREAM}; term of Dshared[ln]; term of Dlocal[W_up]; term of Dlocal[u]; term of Dlocal[W_down]; "
            f"term of Dlocal[drop]; {GROWN}, with desiderata: residual op 'res' has imposed scale on input 1 "
            "(parameters 'W_down', 'W_up', 'ln'); ln's own change is not below its init scale"),
        "depth=1, width=1": (
            f"{STREAM}; term of Dshared[ln]; term of Dlocal[W_up]; term of Dlocal[u]; term of Dlocal[W_down]; "
            f"term of Dlocal[drop]; {GROWN}, with desiderata: ln's own change is not below its init scale, under the "
            "pinned values of sigma[W_down], sigma[W_up], sigma[ln]"),
    },
}
# Fixed heads or a qk-norm: the norms' saturated change caps scores' change at width while embed and scores stay
# Theta(1); the tanh stack at alpha = 1/2 conflicts as the alpha = 1/2 stacks above do
FIXED_HEADS = (
    f"term of Dshared[embed]; {GROWN}; term of Dprop_grown[ln_attn]; term of Dprop[W_q]; term of Dprop[q_norm]; "
    "term of F[k_norm]; term of Dprop[scores]; scores changes by O(1) per step, with desiderata: saturated change of "
    "ln_attn; saturated change of q_norm; embed's own change is not below its init scale; scores is Theta(1) in "
    "training (read by probs)")
QK_NORM = (
    "term of Dshared[embed]; term of Dshared[ln_attn0]; term of Dlocal[W_q0]; term of Dlocal[q_norm0]; term of "
    "F[k_norm0]; term of Dlocal[scores0]; scores0 changes by O(1) per step, with desiderata: saturated change of "
    "ln_attn0; saturated change of q_norm0; embed's own change is not below its init scale; scores0 is Theta(1) in "
    "training (read by probs0)")
PINNED_SCORES = ("the stated desiderata conflict with stability (no stable parameterization exists: every case of the "
                 "stability and desiderata constraints is infeasible; conflicting desiderata: scores is Theta(1) in "
                 "training (read by probs), under the pinned values of alpha[scores], sigma[k_norm], sigma[q_norm])")
CONFLICT_ROWS |= {
    "deep_transformer_fixed_heads": {"width=1": FIXED_HEADS},
    "deep_transformer_gqa_fixed_heads": {"width=1": FIXED_HEADS},
    "transformer_qk_norm": {"width=1": QK_NORM},
    "prenorm_tanh_stack": {
        "depth=1": (f"{STREAM}; term of F[ln]; term of F[a]; term of Dshared[W]; {GROWN}, with desiderata: residual op "
                    "'res' has imposed scale on input 1 (parameter 'W'); W's own change is not below its init scale"),
        "depth=1, width=1": (f"{STREAM}; term of F[ln]; term of F[a]; term of Dshared[W]; {GROWN}, with desiderata: W's "
                             "own change is not below its init scale, under the pinned values of sigma[W]"),
    },
}
CONFLICTS = {f"model_zoo/{model}/{optimizer}": {ray: CONFLICT.format(witness) for ray, witness in rays.items()}
             for model, rays in CONFLICT_ROWS.items() for optimizer in OPTIMIZERS}
for model in ("deep_transformer_fixed_heads", "deep_transformer_gqa_fixed_heads"):
    for optimizer in OPTIMIZERS:
        CONFLICTS[f"model_zoo/{model}/{optimizer}"]["depth=1, width=1"] = PINNED_SCORES


def test_shipped_derivation_desiderata_outcomes_are_stable():
    """Freeze the manifest, enforced axes, coupled rays, fallback reasons and stability conflicts."""
    outcomes = scan(jobs=3)
    assert set(outcomes) == EXPECTED_LABELS
    expected = {label: {"enforced": {}, "coupled_unmet": {}, "conflicts": {}} for label in EXPECTED_LABELS}
    for label, rays in CONFLICTS.items():
        expected[label]["conflicts"] = rays
    assert outcomes == expected
