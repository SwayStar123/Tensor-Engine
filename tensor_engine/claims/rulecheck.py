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
LEAN_IMPORTS = ("TensorEngine.Proofs.RuleCheck.ConcreteDeep",)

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
        "coherent, softmax, attend, lerp, concat, the identity activation fall-through, an l2 norm without "
        "gain, a zero-initialised linear op with any update structure); `backward_graph_sound_of_claims` likewise "
        "for the reverse pass (`BwdHyp`: linear aligned / init-scale / non-aligned, norm rms and l2, softmax, mul, "
        "residual pre-norm and normalized, contract, attend, expand, gain, lerp, bias / act / offset / reshape / "
        "rope / stream, add, concat at init and training scale), with the chain rule (a gradient bounded by the sum of the contributions "
        "of the ops reading it) and every rule's success as hypotheses. The change channels: `deltaChannels` "
        "models solve._delta_terms (shared, local, prop; a channel's own terms followed by those emitted to it; "
        "compared with solve by the differential test) and `change_graph_sound` propagates the forward scale and "
        "the three channels' changes together (`changeNode`: one step of solve._propagate for a non-stream op), "
        "with node soundness from `changeNode_localSound` (forward per-op hypotheses plus the channels' soundness, "
        "itself derived per op from `DeltaHyp`, ChannelBridge.lean: every op kind; the linear op, the one that "
        "emits, with or without a shared input change; every norm (rms or l2, with or without a gain) given a "
        "lower bound on its input's exact scale, which Lower.lean provides). The residual streams: see rule_model_evaluate_sound (Sweep.lean). Where the model "
        "differs from solve.evaluate: solve continues past a violated require_le (recording an issue) while a node here fails; the "
        "training-scale activations the backward pass reads are inputs here. Per-op soundness (each about the Lean "
        "model, with the op's claim as a hypothesis `hid`; for linear, norm rms, relu, gain, add, mul and the "
        "residual stack also derived from the proven claim identities themselves, Link*.lean): forward as listed; "
        "delta: every op kind (linear in every channel and for every update structure via update_gains, whose "
        "aligned / independent / sign / flat / fractional readings are each proved), normalized residual and "
        "softmax included; backward as listed plus concat at init and training scale; param_activation: linear, "
        "bias, gain, norm, lerp / normalized-residual step. Rules reading an input with a negative coefficient (a "
        "norm's input RMS, a concatenation's total, the flat update's rank) need a lower bound on it (the engine "
        "treats forward scales as exact): for the norm's input, Lower.lean propagates lower bounds through the "
        "forward pass (linear init, bias, relu, rms norm, stream, residual, gain, add); the concatenation's total is "
        "derived from a dominating part's lower bound and claims.CONCAT_FORWARD (`concat_total_lower`, "
        "`bwdHyp_concatTraining_of_parts`) and the flat update's rank from the sizes, which are counts "
        "(`updateGains_flat_sound_sizes`). For sigmoid, the norm without gain, the normalized residual and "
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

RULE_MODEL_EVALUATE_SOUND = Claim(
    name="rule_model_evaluate_sound",
    used_by="solve.evaluate (the whole propagation: forward scales, changes per channel, residual streams' fixed point)",
    statement=(
        "solve.evaluate's propagation, residual streams included (Rules/Sweep.lean: `sweep` models solve._propagate, "
        "`evaluateStreams` its loop; equal to solve on every derivation of the differential test): run from the "
        "graph's inputs (scale 1, no change), when the stream iteration converges within MAX_STREAM_ITERATIONS = 20 "
        "sweeps and every rule's require_le checks hold, every tensor's computed forward exponent and change "
        "exponent per channel (shared, local, prop; a stream op's change is its stream's accumulated change S, in "
        "prop) bound the real quantities (second moment at init, mean-square change per step), given each op's "
        "per-op claims (`NodeHyp`: `FwdHyp`; `DeltaHyp` for an ordinary op; for a stream op `StreamHyp`: its own "
        "channels by `DeltaHyp` and the stream's real change at most a constant times their sum) and the inputs'. "
        "The streams' values are computed, not assumed: the returned S is a fixed point of the sweep (also "
        "concluded), so it dominates every term of every op of its stream; the induction runs over the ops in "
        "order. Also proved (Sweep.lean): a sweep only grows the streams (`sweep_grows`), so the loop's sequence "
        "is monotone (`evaluateStreams_grows`); convergence itself is not proved (solve reports a non-converged "
        "stream as an issue). The norms' deltas read their input's forward scale as exact: `evaluate_sound_lower` "
        "(Lower.lean) also proves the forward exponents attained (c N^(2e) <= q) on the norms' inputs, from "
        "per-op lower claims (`LowHyp`: the linear init identity, rms_norm_output_lower, a ReLU's half second "
        "moment, a sum's non-cancellation, with the dominance a max-of-two rule needs checked on the computed "
        "exponents), and feeds them to the norm's delta bridge. Concrete networks (Rules/Examples.lean, whose Lean "
        "evaluation the differential test checks equal to solve's): `mlp2_relu_adam_bounds` (the dump's mlp2_relu, "
        "Adam), `attn_plain_adam_bounds` (the dump's attn_plain attention block, Adam: embedding, RMS norm, "
        "q/k/v, scores, softmax, attention, output projection, residual add, final norm, unembedding) and "
        "`deep_adam_bounds` (the dump's deep transformer, Adam: one representative layer for L = N^depth layers on "
        "a residual stream, QK-norm, GELU MLP, branch multiplier depth^-1; the stream's change computed at its fixed "
        "point after two sweeps, the stream ops covered by StreamHyp) state the "
        "engine's derived exponents for every tensor (computed by the kernel: the exponent arithmetic is "
        "structurally recursive, `Exp.sortAxes_eq_merge` proves the insertion sort equal to the previous merge "
        "sort) as upper bounds, with every model side condition (update gains, propagation gains, aligned gains, "
        "effective counts, coherence, dominance) discharged by computation, given only the claims on the real "
        "quantities at each op (and, for the norms' inputs, the lower claims). Not covered: violated require_le "
        "checks (solve records an issue and continues)."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (q : Nat → Rules.ChangeQ) (ops : List Rules.GOp) (nIn : Nat) (vals : List Rules.ChangeVal)
    (S : Rules.Streams) (k : Nat),
  Rules.evaluateStreams true ops (Rules.inputVals nIn) Rules.MAX_STREAM_ITERATIONS [] 0 = some (vals, S, true, k) →
  (∀ i, i < nIn → Rules.ChangeR A r (q i) (Rules.Exp.one, none, none, none)) →
  (∀ j (hj : j < ops.length), Rules.NodeHyp A r ops[j] (ops[j].inputs.map q) (q (nIn + j))) →
  (∀ i (hi : i < vals.length), Rules.ChangeR A r (q i) vals[i]) ∧
    Rules.sweep true ops (Rules.inputVals nIn) S = some (vals, S) ∧ k ≤ Rules.MAX_STREAM_ITERATIONS""",
)

CLAIMS: tuple[Claim, ...] = (RULE_MODEL_GRAPH_SOUND, RULE_MODEL_FORWARD_GRAPH_FROM_CLAIMS, RULE_MODEL_EVALUATE_SOUND)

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
    # round 5: uncovered forward / backward cases, which ops emit, channel bridges, the stream sweep
    "forward_act_identity_sound", "forward_norm_l2_nogain_sound", "forward_linear_zero_init_sound",
    "concat_slot_upper", "concat_training_slots", "ke_delta", "deltaChannels_split", "deltaChannelsSound_of_channels",
    "deltaChannels_linear_sound_none", "deltaHyp_linear_sound", "delta_concat_run", "deltaHyp_sound",
    "change_graph_sound_of_claims", "find_set", "sweep_grows", "evaluateStreams_grows", "evaluateStreams_fixed",
    "nodeRun_sound", "upper_of_upperSum_le", "fold_sound", "sweep_fixed_point_sound", "evaluate_sound",
    "mlp2_relu_adam_sound",
    # round 6: kernel-reducible exponents, lower bounds and the norm's delta, concrete networks
    "Exp.sortAxes_eq_merge", "Exp.mem_sortAxes", "eq_pure_of_run", "pureLike_updateGains", "pureLike_propagationGain",
    "pureLike_alignedGain", "pureLike_effectiveCount", "Mlp2.evaluate_eq", "mlp2_relu_adam_bounds",
    "nodeHyp_linearInit", "nodeHyp_biasZero", "nodeHyp_relu", "delta_norm_none_terms", "deltaHyp_normRms_sound",
    "lower_mul", "forward_linear_init_lower", "forward_bias_zero_lower", "forward_act_relu_lower",
    "forward_norm_rms_lower", "forward_stream_lower", "forward_residual_lower", "forward_gain_lower",
    "forward_add_lower", "lowHyp_sound", "fold_lower", "evaluate_sound_lower", "Attn.evaluate_eq",
    "attn_plain_adam_bounds",
    # round 7: any norm's delta, concat totals and flat ranks from below, the deep transformer
    "delta_norm_gen_sound", "normOutput_chParam", "deltaHyp_norm_sound", "forward_norm_lower", "get_maxList_le",
    "val_maxList_of_dom", "concat_lower", "concat_total_lower", "bwdHyp_concatTraining_of_parts", "rank_min_lower",
    "updateGains_flat_sound_sizes", "nodeHyp_stream", "nodeHyp_residual", "nodeHyp_actBounded", "Deep.evaluate_eq",
    "deep_adam_bounds",
))

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
