"""Rule-level verification: a Lean model of the engine's per-op exponent rules (rules.forward / delta / backward / param_activation), their soundness from the claims, and graph-level soundness.

The model (`formal/TensorEngine/Rules/Model.lean`, Lean core only) mirrors `tensor_engine/rules.py` case by case and
reads the claims' coefficients from a file generated from this package (`tests/gen_rulecheck_claims.py`);
`tests/test_rulecheck_differential.py` checks it equals rules.py on every rule call of real derivations (and on
perturbed copies of them). The soundness theorems below are about that model.

Lean: statements generated into `formal/TensorEngine/Generated/RuleCheck.lean`; proofs in
`formal/TensorEngine/Proofs/RuleCheck.lean` and `formal/TensorEngine/Proofs/RuleCheck/*.lean`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY  # noqa: F401

AREA = "RuleCheck"

# the generated statements refer to the semantics (Upper, GNode, propagate, LocalSound, FwdHyp, ...) defined there
LEAN_IMPORTS = ("TensorEngine.Proofs.RuleCheck.ChannelGraph",)

RULE_MODEL_GRAPH_SOUND = Claim(
    name="rule_model_graph_sound",
    used_by="solve.evaluate (the propagation of exponents through a graph, rule by rule, in graph order)",
    statement=(
        "Semantics of an exponent vector e: along a ray on which every axis a grows as N^(r_a) (r_a >= 0), e has the "
        "real exponent val(e) = sum_a e_a r_a; a quantity q(N) (a second moment, or the square of a size or "
        "multiplier) has scale e (`Upper`) if q(N) <= C N^(2 val(e)) for all N >= 1 (an upper bound). Graph: a "
        "topologically ordered list of nodes, each reading earlier tensors and computing its output's exponent from "
        "theirs (`propagate`, one forward pass over a list). If the graph inputs have their scales and every node is "
        "locally sound (`LocalSound`), every tensor has the scale propagation computes (induction over the list). "
        "Local soundness is DERIVED from the per-op theorems (Proofs/RuleCheck/Bridge*.lean): "
        "`forward_graph_sound_of_claims` (claim rule_model_forward_graph_from_claims) needs only each op's per-op "
        "hypotheses (`FwdHyp`: its claim on the real quantities, its parameters' and sizes' scales), for every "
        "forward op kind with a per-op theorem (linear: init, init-coherent, zero-init with aligned updates; bias, "
        "add, offset, gain, scale, mul, act relu / tanh / silu / gelu / sigmoid, norm rms with or without gain and l2 "
        "with gain, reshape, expand, rope, stream, residual pre-norm and normalized, contract init / self / "
        "coherent, softmax, attend, lerp, concat; NOT the identity activation fall-through, an l2 norm without "
        "gain, a zero-initialised linear op with non-aligned updates); `backward_graph_sound_of_claims` likewise "
        "for the reverse pass (`BwdHyp`: linear aligned / init-scale / non-aligned, norm rms and l2, softmax, mul, "
        "residual pre-norm and normalized, contract, attend, expand, gain, lerp, bias / act / offset / reshape / "
        "rope / stream, add; NOT concat), with the chain rule (a gradient bounded by the sum of the contributions "
        "of the ops reading it) and every rule's success as hypotheses. The change channels: `deltaChannels` "
        "models solve._delta_terms (shared, local, prop; a channel's own terms followed by those emitted to it; "
        "compared with solve by the differential test) and `change_graph_sound` propagates the forward scale and "
        "the three channels' changes together (`changeNode`: one step of solve._propagate for a non-stream op), "
        "with node soundness from `changeNode_localSound` (forward per-op hypotheses plus the channels' soundness; "
        "for the linear op, the one that emits, `deltaChannels_linear_sound`). Where `propagate` / `propagateV` "
        "differ from solve.evaluate: the residual stream's accumulated change S, iterated to a fixed point over "
        "sweeps, is not modelled (a graph with streams is covered only with the stream's fixed-point value given); "
        "solve continues past a violated require_le (recording an issue) while a node here fails; the "
        "training-scale activations the backward pass reads are inputs here. Per-op soundness (each about the Lean "
        "model, with the op's claim as a hypothesis `hid`; for linear, norm rms, relu, gain, add, mul and the "
        "residual stack also derived from the proven claim identities themselves, Link*.lean): forward as listed; "
        "delta: every op kind (linear in every channel and for every update structure via update_gains, whose "
        "aligned / independent / sign / flat / fractional readings are each proved), normalized residual and "
        "softmax included; backward as listed plus concat at init and training scale; param_activation: linear, "
        "bias, gain, norm, lerp / normalized-residual step. Only upper bounds propagate: rules reading an input "
        "with a negative coefficient (a norm's input RMS, a concatenation's total, the flat update's rank) need a "
        "lower bound on it, a hypothesis of those theorems that upper-bound propagation does not provide (the "
        "engine treats forward scales as exact). For sigmoid, the norm without gain, the normalized residual and "
        "softmax (forward, delta, backward) the claim hypothesis is essentially the conclusion; softmax's "
        "spread-attention hypothesis does not follow from the x <= 1 requirement the rule records."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ) (q : Nat → ℝ → ℝ) (nodes : List Rules.GNode)
    (env final : List Rules.Exp),
  Rules.propagate env nodes = some final →
  (∀ i (hi : i < env.length), Rules.Upper A r (q i) env[i]) →
  (∀ k (hk : k < nodes.length), Rules.LocalSound A r nodes[k] (nodes[k].inputs.map q) (q (env.length + k))) →
  ∀ i (hi : i < final.length), Rules.Upper A r (q i) final[i]""",
)

RULE_MODEL_FORWARD_GRAPH_FROM_CLAIMS = Claim(
    name="rule_model_forward_graph_from_claims",
    used_by="solve.evaluate (the forward scales the engine reports, op by op in graph order)",
    statement=(
        "Forward graph soundness instantiated by the per-op theorems: in a graph of ops (each with its parameter "
        "scales and context) whose every op has its per-op hypotheses (`FwdHyp`: its claim holding for the actual "
        "quantities, its parameters', multiplier's and sizes' scales; one constructor per covered op kind and case), "
        "and whose inputs have their scales, every tensor's second moment is at most a constant times N^(2 val(e)) "
        "for the exponent e the model's forward propagation computes, whenever propagation succeeds (every rule "
        "applies and records no violated require_le). Upper bounds only; the graph is one forward pass over a "
        "list (no residual-stream fixed point, see rule_model_graph_sound)."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (q : Nat → ℝ → ℝ) (ops : List Rules.FOp) (env final : List Rules.Exp),
  Rules.propagate env (ops.map fun o => Rules.forwardNode o.op o.inputs o.p o.ctx) = some final →
  (∀ i (hi : i < env.length), Rules.Upper A r (q i) env[i]) →
  (∀ k (hk : k < ops.length), Rules.FwdHyp A r ops[k].op ops[k].p ops[k].ctx (ops[k].inputs.map q)
    (q (env.length + k))) →
  ∀ i (hi : i < final.length), Rules.Upper A r (q i) final[i]""",
)

CLAIMS: tuple[Claim, ...] = (RULE_MODEL_GRAPH_SOUND, RULE_MODEL_FORWARD_GRAPH_FROM_CLAIMS)

# further Lean theorems (namespace TensorEngine) whose axioms the tests check: the semantics of the model's exponent
# arithmetic, the generic soundness of a claim's reading, and the per-op soundness of the model's rules
EXTRA_THEOREMS: tuple[str, ...] = tuple(f"Rules.{name}" for name in (
    # exponent vectors
    "Exp.get_build", "Exp.get_add", "Exp.get_sub", "Exp.get_max", "Exp.get_min", "Exp.get_smul", "Exp.le_true_iff",
    "Exp.le_maxList", "Exp.val_le_maxList",
    # a claim's reading, generically; the prune; optional inputs
    "termValue_val", "termProd_le", "exponent_sound", "exponent_sound_max", "upper_of_upperSum", "present_sound",
    "present_sound_opt", "prune_dominates", "upperSum_prune", "upperSum_map_add", "upperSum_congr",
    # forward, per op
    "forward_linear_init_sound", "forward_linear_coherent_sound", "forward_linear_zero_init_aligned_sound",
    "forward_bias_sound", "forward_bias_zero_sound", "forward_add_sound", "forward_offset_sound", "forward_gain_sound",
    "forward_scale_sound", "forward_mul_sound", "forward_act_relu_sound", "forward_act_bounded_sound",
    "forward_act_sigmoid_sound", "forward_norm_rms_sound", "forward_norm_rms_nogain_sound", "forward_norm_l2_sound",
    "forward_reshape_sound", "forward_expand_sound", "forward_rope_sound", "forward_stream_sound",
    "forward_residual_sound", "forward_residual_normalized_sound", "forward_contract_init_sound",
    "forward_contract_self_sound", "forward_softmax_sound", "forward_attend_sound", "forward_lerp_sound",
    "concat_run", "concat_sound",
    # forward, from the proven claim identities themselves
    "forward_linear_init_of_claim", "forward_linear_coherent_of_claim",
    # delta, per op
    "delta_add_sound", "delta_act_sound", "delta_bias_sound", "delta_mul_sound", "delta_norm_rms_sound",
    "drop_of_absent", "scaled_of_inputs", "delta_gain_sound", "delta_lerp_sound", "productDelta_sound",
    "delta_contract_sound", "delta_attend_sound", "delta_reshape_sound", "delta_expand_sound", "delta_rope_sound",
    "delta_offset_sound", "delta_stream_sound", "delta_scale_sound", "delta_linear_shared_aligned_sound",
    "sumGains_sound", "delta_residual_sound",
    # backward, per op
    "backward_linear_sound", "backward_norm_rms_sound", "backward_softmax_sound", "backward_mul_sound",
    "backward_residual_sound", "backward_contract_sound", "backward_attend_sound", "backward_expand_sound",
    "backward_gain_sound", "backward_lerp_sound", "backward_norm_l2_sound", "backward_passthrough_sound",
    "backward_add_sound", "backward_concat_init_sound", "backward_concat_training_sound",
    # param_activation
    "param_activation_linear_sound", "param_activation_bias_sound", "param_activation_gain_sound",
    "param_activation_norm_sound", "param_activation_lerp_sound",
    # round 4: update gains per structure, delta / backward of the remaining cases, bridges, channels, links
    "updateGains_aligned_sound", "updateGains_independent_sound", "updateGains_sign_sound", "updateGains_flat_sound",
    "delta_linear_sound", "backward_linear_init_sound", "backward_linear_nonaligned_sound",
    "backward_residual_normalized_sound", "delta_residual_normalized_sound", "delta_softmax_sound",
    "backward_shape_sound", "forward_contract_coherent_sound", "forwardNode_localSound",
    "forward_graph_sound_of_claims", "backward_graph_sound_gen", "bwdHyp_slots", "backward_graph_sound_of_claims",
    "graph_soundV", "changeNode_localSound", "change_graph_sound", "deltaChannels_linear_sound",
    "forward_norm_rms_of_claim", "forward_act_relu_of_claim", "forward_gain_of_claim", "forward_add_of_claim",
    "forward_mul_of_claim", "forward_residual_of_claim",
    # graph level
    "graph_sound", "localSound_linear_init", "backward_graph_sound",
))

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
