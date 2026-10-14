"""Rule-level verification: a Lean model of the engine's per-op exponent rules (rules.forward / delta / backward / param_activation), their soundness from the claims, and graph-level soundness.

The model (`formal/TensorEngine/Rules/Model.lean`, Lean core only) mirrors `tensor_engine/rules.py` case by case and
reads the claims' coefficients from a file generated from this package (`tests/gen_rulecheck_claims.py`);
`tests/test_rulecheck_differential.py` checks it equals rules.py on every rule call of real derivations (and on
perturbed copies of them). The soundness theorems below are about that model.

Lean: statements generated into `formal/TensorEngine/Generated/RuleCheck.lean`; proofs in
`formal/TensorEngine/Proofs/RuleCheck.lean` and `formal/TensorEngine/Proofs/RuleCheck/*.lean`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY, claim_exports  # noqa: F401

AREA = "RuleCheck"

# the generated statements refer to the semantics (Upper, GNode, propagate, LocalSound, FwdHyp, ...) defined there
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Measure.MeasureSpaceDef",
                                 "TensorEngine.Proofs.RuleCheck.LangSound", "TensorEngine.Proofs.RuleCheck.SweepHyp",
                                 "TensorEngine.Proofs.RuleCheck.WitnessGrown",
                                 "TensorEngine.Rules.Sweep")
LEAN_OPENS = ("MeasureTheory",)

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
        "itself derived for the op kinds with `DeltaHyp` constructors (ChannelBridge.lean; grouped, shortconv and "
        "sink-softmax remain open); linear emission soundness; grouped emission soundness remains open; "
        "every norm (rms or l2, with or without a gain) given a "
        "lower bound on its input's exact scale, which Lower.lean provides). The residual streams: see rule_model_evaluate_sound (Sweep.lean). A pretrained weight "
        "(`Param.pretrained`: a random part, a grown part, no update of its own) has a second forward term, as in "
        "rules.forward: the model's `forward` is the primitive's forward (`forwardPrim`) plus the primitive's delta "
        "rule for a live update of the grown part's size with no input changing, in the shared channel "
        "(`pretrainedShape`); its soundness is "
        "`FwdHyp.grown` (below, rule_model_forward_graph_from_claims). Where the model "
        "differs from solve.evaluate: solve continues past a violated require_le (recording an issue) while a node "
        "here fails (the lax run is covered upstream of every violation, `evaluate_lax_sound_upto`, and is not a "
        "bound downstream in general, `residual_violated_not_bound`); the training-scale activations the backward pass reads are inputs here. Per-op soundness (each about the Lean "
        "model, with the op's claim as a hypothesis `hid`): forward as listed; "
        "Delta soundness covers the proved per-op cases; executable model coverage is broader. Backward soundness "
        "covers the cases listed above plus concat at init and training scale; param_activation: linear, "
        "bias, gain, norm, lerp / normalized-residual step; grouped uses the linear theorem and short convolution "
        "has its own theorem. Rules reading an input with a negative coefficient (a "
        "norm's input RMS, a concatenation's total, the flat update's rank) need a lower bound on it (the engine "
        "treats forward scales as exact): for the norm's input, Lower.lean propagates lower bounds through the "
        "forward pass (linear init, bias, relu, rms norm, stream, residual, gain, add); the concatenation's total is "
        "derived from a dominating part's lower bound and claims.CONCAT_FORWARD (`concat_total_lower`, "
        "`bwdHyp_concatTraining_of_parts`) and the flat update's rank from the sizes, which are counts "
        "(`updateGains_flat_sound_sizes`). "
        "The per-op hypotheses DERIVED from the proven claim identities of the other areas (Link3-9.lean, "
        "LinkNorm.lean; each lemma produces the FwdHyp / DeltaHyp / BwdHyp / LowHyp constructor for the executed op, "
        "leaving only the claim's own hypotheses): semantics: for each N a probability space carries the network's "
        "randomness, a tensor is a random vector, its quantity its expected mean square (a deterministic claim is "
        "applied for every draw and integrated, only the bound's integrability needed). SIZES: a size (a width, a fan-in, "
        "a number of keys or blocks, a concatenation's part) is an integer for every N, so it is of order N^e only up "
        "to constants, `SizeTheta A r n e`: c1 N^val(e) <= n(N) <= c2 N^val(e) for all N >= 1, two positive constants "
        "(a fixed dimension is e = 0). The exact law n(N) = c N^val(e) is unsatisfiable by an integer-valued size "
        "whenever val(e) > 0 (`exact_size_law_unsat`: c N^v is continuous and strictly increasing, so it takes a "
        "value strictly between two consecutive integers), so no theorem here asks for it; the abstract per-op "
        "theorems (Forward / Delta / Backward / Bridge / Concrete*) read a size as the exact REAL power N^val(e) (a "
        "real-valued function, satisfiable) and the links absorb the ratio n(N) / N^val(e), which lies between two "
        "positive constants (`sizeRatio`), into the quantity multiplying the size or use the bound that points the "
        "right way (lower bound of a size where the claim divides by it, upper bound where it multiplies). "
        "Forward: bias, add (no "
        "orthogonality: ADD_BOUND), offset, scale, gain (entries bounded), relu / tanh / SiLU / GELU / sigmoid, RMS "
        "and L2 norm with and without a uniform gain, reshape (a bijection), expand, rope, normalized residual, lerp "
        "(weight entries bounded), mul (independent entries with equal second moments), linear at init "
        "(LINEAR_INIT_FORWARD on every row: rows independent of the input), one query row of the score contraction at "
        "init (CONTRACT_INIT_FORWARD), the causal softmax row (SOFTMAX_UNIFORM_INIT: the attended scores within 2M "
        "for every draw and the row attending a fixed fraction of the keys, the claim's hypotheses, not consequences "
        "of the rule's x <= 1 requirement), attention over mean-plus-noise values with FIXED weights "
        "(ATTEND_MEAN_PLUS_NOISE; a softmax of random scores is not covered; the values' common part m is read "
        "through the effective count, hypothesis m^2 N^eff <= Km (m^2 + s^2), the value-independence assumption), a two-part concatenation "
        "(CONCAT_FORWARD). The contraction link still uses the unconditional form of contract_init_forward, so it "
        "does not instantiate the self score covered by the Python rule; that needs the conditional link. Change: "
        "add, bias (its step in the shared channel), offset, reshape, rope, scale, every "
        "activation (ACT_LIPSCHITZ), gain (GAIN_DELTA; its step no larger than its grown part), the softmax row to "
        "first order (SOFTMAX_DERIVATIVE; the first-order change is taken as the executed backward map applied to "
        "the score change, the softmax Jacobian being symmetric, not proved here), the RMS norm with a uniform gain "
        "(its Lipschitz bound ms(N(x+d) - N(x)) <= 4 ms(d) / (ms(x) + eps), proved in NormLip.lean, and the saturated "
        "reading from RMS_NORM_OUTPUT; the input's mean square at least xlow for every draw and at most Cx xlow in "
        "expectation), the linear op from its parts' actions (`deltaHyp_linear_of_actions`: the model's channel "
        "decomposition; the init part's propagation derived from LINEAR_INIT_FORWARD when the change is independent "
        "of W0's rows, P = fan_in; the update's action derived for an independent update "
        "(INDEPENDENT_UPDATE_ACTION's hypotheses: iid mean-zero rows independent of the input) and for a flat one "
        "(FLAT_UPDATE_ACTION: s Q with Q of orthonormal rows at every draw, so m <= n, Muon's step: gain "
        "fan_in^2 / rank), LinkActions.lean; "
        "the sign-like (Adam) action and the grown part's action are hypotheses), one query row of the score "
        "contraction (the product rule, Cauchy-Schwarz over the features for the aligned gain d^2, MUL_FORWARD per "
        "product of independent factors with constant second moments; LinkContract.lean). Backward: linear at init (LINEAR_BACKWARD_RANDOM), RMS norm with a gain "
        "(RMS_NORM_BACKWARD; the input's mean square bounded below for every draw), softmax, gain, lerp, every "
        "activation (ACT_BACKWARD), the identity-derivative ops (bias, offset, stream, add: ADD_BACKWARD), the "
        "pre-norm residual (RESIDUAL_BACKWARD), reshape, mul (MUL_BACKWARD, independent entries). Lower: linear at "
        "init (init variance and multiplier bounded below), ReLU of Gaussian entries (ACT_RELU_FORWARD), RMS norm "
        "(RMS_NORM_OUTPUT_LOWER: the input's mean square positive and at least eps for every draw, the output's "
        "mean square integrable), gain (entries bounded below), add and residual with orthogonal parts "
        "(ADD_FORWARD). Not derived (no claim states them): the zero-initialised linear op's "
        "grown action, the sign-like update's action and the grown part's, the attention's change, "
        "attention with random weights, the normalized residual's change, the residual over L blocks with its depth "
        "sums, the contraction and attention backward, expand / concat backward."),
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
        "list (no residual-stream fixed point, see rule_model_graph_sound). "
        "`FwdHyp` has two constructors. `prim`: the per-op hypotheses for the primitive's own forward rule "
        "(`FwdHypPrim`, one constructor per covered op kind and case) at a parameter without a grown part acting at "
        "init (`pretrainedShape p = false`: a trainable weight, a fresh frozen one, or a zero-initialised one). "
        "`grown`: for a pretrained weight with a random part (p = (sigma, none, grown)), where rules.forward adds the "
        "primitive's delta terms for a live update of the grown size with no input changing, read in the shared "
        "channel (a parameter update's, whichever channel the context was left in): the primitive's "
        "hypotheses at that parameter (the random part's action, quantity qb), the delta rule's soundness for the "
        "grown part's action (`GrownDelta`: every run of that delta call bounds a quantity qg), and the output's "
        "second moment at most a constant times qb + qg (the real weight is the random part plus the grown part: "
        "E ms((W0 + G) x) <= 2 (E ms(W0 x) + E ms(G x))); the node theorem unions the two parts' terms "
        "(`forwardNode_localSound`; the first part's checks are a prefix of the whole run's, `kr_delta`). "
        "`GrownDelta` is DERIVED from the per-op delta theorems for the kinds that read their weight in their delta "
        "rule (GrownBridge.lean: linear with any update structure, bias, gain, lerp, norm, normalized residual step: "
        "the grown part acts as a live update of its size, so the update structure's action is the hypothesis, "
        "as for a trained weight); the "
        "kinds that do not (add, act, reshape, ...) contribute no term; concat has a local zero grown contribution "
        "when all input changes are absent. Not covered: concat in the graph via `FwdHyp.grown`; the "
        "lower-bound propagation (Lower.lean) excludes a pretrained weight (`lowerOK`: no claim says the grown part "
        "does not cancel the random part's action). The contraction link still uses the unconditional form of "
        "contract_init_forward, so it does not instantiate the self score covered by the Python rule; that needs "
        "the conditional link. Non-vacuity: rule_model_pretrained_head_nonvacuous."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (q : Nat → ℝ → ℝ) (ops : List Rules.FOp) (env final : List Rules.Exp),
  Rules.propagate env (ops.map fun o => Rules.forwardNode o.op o.inputs o.p o.ctx) = some final →
  (∀ i (hi : i < env.length), Rules.Upper A r (q i) env[i]) →
  (∀ k (hk : k < ops.length), Rules.FwdHyp A r ops[k].op ops[k].p ops[k].ctx (ops[k].inputs.map q)
    (q (env.length + k))) →
  ∀ i (hi : i < final.length), Rules.Upper A r (q i) final[i]""",
)

RULE_LANGUAGE_SOUND = Claim(
    name="rule_language_sound",
    used_by="rulelang.semantics.evaluate (the rules written in the rule language: `Primitive.rule_set`)",
    statement=(
        "Soundness of the rule language once for every rule written in it (Rules/Lang.lean's eval, the rules generated "
        "into Rules/Gen.lean). `Reads env e q`: the real quantity q is read by the expression e, following its "
        "structure (a sum multiplies its operands' quantities, a concatenation adds them, a claim is its real identity "
        "on its arguments' quantities with the arguments' scales, one term of a claim that term's product, a branch "
        "the alternative the rule takes, after an effect what its recorded checks give may be assumed, the unit a "
        "bounded quantity, a leaf any subexpression with a soundness lemma of its own, given its checks). Then every "
        "successful evaluation whose require_le checks hold gives terms that bound q: q(N) <= C sum_t N^(2 val t) for "
        "all N >= 1 (upper bounds along every ray). The soundness is generic; a rule's own obligation is a `Reads` "
        "derivation, whose leaves are its claims' real inequalities on the real quantities (hypotheses, as in the "
        "per-op theorems, not derived here from the claims' probabilistic identities). Instances: "
        "rule_language_forward_graph_sound. Preconditions of the `claim` constructor: an argument is one term or "
        "absent (an absent one has a zero quantity), and a present-style claim reads only its named arguments. Not "
        "covered: subtraction, a negative scale and multi-term claim arguments other than through a leaf (e.g. a "
        "zero-initialised linear's update gains), and the solver's symbolic pass."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (env : Rules.Env) (e : Rules.Expr) (q : ℝ → ℝ), Rules.Reads A r env e q →
  ∀ s ts s', (Rules.eval env e).run s = .ok (ts, s') → Rules.ChecksHold s' → Rules.UpperSum A r q ts""",
)

RULE_LANGUAGE_FORWARD_GRAPH_SOUND = Claim(
    name="rule_language_forward_graph_sound",
    used_by="solve.evaluate (the forward scales of ops whose primitive runs a generated rule set)",
    statement=(
        "Graph soundness of the generated forward rules: in a graph each of whose ops either has its per-op hypotheses "
        "(`FwdHyp`; the per-op theorems run the generated rules of the kinds whose primitive has a rule set) or runs a "
        "generated forward rule (Gen.forwardRules), has no pretrained grown part, and is read by its rule "
        "(`GenFwdHyp`: for any input scales its inputs' quantities have, its output's quantity is `Reads` from the "
        "rule, whose leaves are the claims' real inequalities on the real quantities, hypotheses as in `FwdHyp`), with "
        "the graph inputs at their scales, every tensor's second moment is at most a constant times N^(2 val(e)) for "
        "the exponent e the forward propagation computes, whenever propagation succeeds (every rule applies and every "
        "require_le check holds). One forward pass over a list (no residual-stream fixed point). Instances: "
        "genFwdHyp_act reads every activation of the generated act rule from the claim that rule selects for it (no "
        "activation named, so one added to the registry is covered by its claim; `FwdHyp` covers four), with a "
        "constant claim (sigmoid, softplus) read on the input the rule checks bounded; genFwdHyp_identity covers a "
        "rule that is its input (stream, stop_gradient, position_mean, spatial_pool, which `FwdHyp` lacks); "
        "genFwdHyp_linear_init the linear op at init; exGraph_bounds runs the theorem on a linear, relu, linear chain "
        "with explicit positive quantities. The other ported rules are covered by their per-op theorems (`FwdHyp`)."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (q : Nat → ℝ → ℝ) (ops : List Rules.FOp) (env final : List Rules.Exp),
  Rules.propagate env (ops.map fun o => Rules.forwardNode o.op o.inputs o.p o.ctx) = some final →
  (∀ i (hi : i < env.length), Rules.Upper A r (q i) env[i]) →
  (∀ k (hk : k < ops.length),
    Rules.FwdHyp A r ops[k].op ops[k].p ops[k].ctx (ops[k].inputs.map q) (q (env.length + k)) ∨
      Rules.GenFwdHyp A r ops[k] (ops[k].inputs.map q) (q (env.length + k))) →
  ∀ i (hi : i < final.length), Rules.Upper A r (q i) final[i]""",
)

RULE_MODEL_EVALUATE_SOUND = Claim(
    name="rule_model_evaluate_sound",
    used_by="solve.evaluate (the whole propagation: forward scales, changes per channel, residual streams' fixed point)",
    statement=(
        "solve.evaluate's propagation, residual streams included (Rules/Sweep.lean: `sweep` models solve._propagate, "
        "`evaluateStreams` its loop; equal to solve on every derivation of the differential test): run from the "
        "graph's inputs (scale 1, no change), when the stream iteration converges within the loop's cap (the model's "
        "default Rules.MAX_STREAM_ITERATIONS = 20; any cap: `evaluate_sound_cap`; a larger cap gives the same "
        "converged run: `evaluateStreams_fuel_mono`; the differential test passes solve.MAX_STREAM_ITERATIONS) and every rule's require_le checks hold, every tensor's computed forward exponent and change "
        "exponent per channel (shared, local, prop; a stream op's change is its stream's accumulated change S, in "
        "prop) bound the real quantities (second moment at init, mean-square change per step), given each op's "
        "per-op claims (`NodeHyp`: `FwdHyp`; `DeltaHyp` for an ordinary op; for a stream op `StreamHyp`: its own "
        "channels by `DeltaHyp` and the stream's real change at most a constant times their sum) and the inputs'. "
        "The streams' values are computed, not assumed: the returned S is a fixed point of the sweep (also "
        "concluded), so it dominates every term of every op of its stream; the induction runs over the ops in "
        "order. Also proved (Sweep.lean): a sweep only grows the streams (`sweep_grows`), so the loop's sequence "
        "is monotone (`evaluateStreams_grows`). Convergence: the exact condition is proved (the loop reports "
        "convergence iff an iterate within the cap is a fixed point of the sweep, `evaluateStreams_converges_iff`), "
        "and so is stabilisation when the iterates' stream values stay in a finite set V (a fixed point within "
        "K (|V| + 1) + 1 sweeps, K streams, `iterFrom_reaches_fixed`); there is no a-priori convergence: graphs of the "
        "same structure need 40 and 80 sweeps (`slowStream_sweeps_40_80`), so no cap in terms of the graph "
        "structure alone below 80 exists, and solve reports a non-converged stream as an issue. The stream's real "
        "change from its blocks' changes by a discrete Gronwall bound (`gronwall_discrete`, `streamClaims_of_blocks`, "
        "`ngpt_sphere_bounds_blocks`). The norms' deltas read their input's forward scale as exact: `evaluate_sound_lower` "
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
        "quantities at each op (and, for the norms' inputs, the lower claims). Those per-op claim bundles are "
        "themselves derived from the proven claims for real ops (LinkBundles.lean: LinearInitClaims, "
        "LinearInitLower, BiasZeroClaims, ReluClaims for relu / tanh / SiLU / GELU, NormClaims, NormLower, "
        "SoftmaxClaims, ReshapeClaims, AddClaims, StreamClaims; ContractClaims for one query row, "
        "LinkContract.lean), except AttendClaims (its change and its forward with random weights) and ResidualClaims (the residual over L blocks with its depth "
        "sums); for the MLP the whole assembly is done (rule_model_mlp2_real). Further concrete networks (Half B, "
        "ConcreteMuon / ConcreteNgpt / ConcreteCatNorm.lean): the MLP with Muon, plain and with a rank-capped update "
        "(`mlp2_relu_muon_bounds`, `mlp2_relu_muon_rank_bounds`, `mlpMuon_net_bounds`), nGPT's normalised stream "
        "with sphere-constrained weights (`ngpt_sphere_bounds`), a concatenation feeding a norm with the lower bounds "
        "carried through it (`cat_norm_adam_bounds`, `evaluate_sound_lowerC`). Runs past a violated require_le: "
        "see rule_model_graph_sound (`evaluate_lax_sound_upto`, `residual_violated_not_bound`)."),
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

RULE_MODEL_MLP2_REAL = Claim(
    name="rule_model_mlp2_real",
    used_by="solve.evaluate (the derived exponents of a concrete network, its per-op claims discharged by the proven "
            "claim identities)",
    statement=(
        "The engine's derived exponents bound the 2-hidden-layer ReLU MLP with Adam (the behaviour dump's mlp2_relu, "
        "exponents `Mlp2.vals` computed by the kernel) UNDER GRADIENT INDEPENDENCE (Yang's GIA: the init weights' "
        "rows independent of the changes reaching them, which does not hold for a network actually trained by "
        "backpropagation, where an earlier layer's step depends on the later init weights through the backward "
        "pass), every per-op claim except the update's and the grown part's actions (LinLayer.Claims.actions, "
        "assumed) being discharged by the proven claim identities of the other areas (Proofs/RuleCheck/Link3-9.lean, "
        "LinkNode.lean, LinkMlp2.lean). "
        "Semantics: for each N >= 1 a probability space Omega_N carries the network's randomness; a tensor is a "
        "random vector, its quantity its expected mean square E[ms X], and so is each channel's change, at a hybrid "
        "base point (the model's convention): each linear layer at its init weights W0, each zero-initialised bias "
        "at its grown value B (any vector with the grown scale), the activations of that network, the changes per "
        "channel at that point; the channel "
        "decomposition is the model's (linear layer W = W0 + G with step dW: shared = dW x + dW dx_S + G dx_S, local "
        "= W0 dx_L + G dx_L + W0 dx_S, prop = W0 dx_P + G dx_P; a bias or a ReLU: the executed op on the input moved by "
        "the channel's change, the bias also by its step in the shared channel). Hypotheses (`Mlp2Net.Claims`): the "
        "input's expected mean square with scale 1 (no change); for each linear layer the hypotheses of "
        "claims.LINEAR_INIT_FORWARD (each row of W0 with orthogonal entries of second moment sd^2, in L^2, "
        "independent of the layer's input at init and of each channel's change, the latter being the GIA: "
        "independent propagation, giving the propagation gain fan_in, which the model's spectral gain dominates, "
        "checked by computation), the entries of the input and of each channel's change in L^2 (hX2, hD2), the "
        "scales (sd^2, the multiplier, fan_in of order N^fi in the two-sided sense `SizeTheta` — integers between two "
        "positive multiples of N^fi, so the hidden fan-ins may grow with width and a fixed input dimension is fi = 0), "
        "and the update structure's actions as stated bounds (the step "
        "on the input and on the shared change, the grown part on each change, each at most a constant times its "
        "model value with the update gain and the step's / grown part's scales: NOT derived, the sign-update "
        "structure's claim is not used); for each zero-initialised bias its grown value's and its step's expected "
        "mean squares with scale 1; the integrability of every tensor's and change's mean square (so no bound "
        "holds only through Lean's integral of a non-integrable function being 0). Conclusion: every tensor's "
        "expected mean square at the base point and its change per channel are at most a width-independent constant "
        "times width^(2e) for the engine's exponent e. Proof: each op's node hypotheses from the links (forward: "
        "LINEAR_INIT_FORWARD, ADD_BOUND, ACT_LIPSCHITZ at the base point 0; change: ADD_BOUND, ACT_LIPSCHITZ, the "
        "linear decomposition with LINEAR_INIT_FORWARD for the propagation), assembled by the evaluator's soundness "
        "(rule_model_evaluate_sound) on the kernel-computed evaluation. The hypotheses are satisfiable on a growing ray: "
        "rule_model_mlp2_real_nonvacuous."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n1 n2 n3 : ℝ → ℕ) (M : Rules.Mlp2Net Ω d0 n1 n2 n3),
  M.Claims A r → ∀ i (hi : i < Rules.Mlp2.vals.length), Rules.ChangeR A r (M.q i) Rules.Mlp2.vals[i]""",
)

RULE_MODEL_MLP2_REAL_NONVACUOUS = Claim(
    name="rule_model_mlp2_real_nonvacuous",
    used_by="rule_model_mlp2_real (its hypotheses, the integer size law included, are satisfiable on a growing ray)",
    statement=(
        "A concrete network meets every hypothesis of rule_model_mlp2_real (`Mlp2Net.Claims`) on the ray along which "
        "the axis `width` grows as N (A = {width}, r = 1), with the engine's Adam scales, and the theorem's "
        "conclusion then holds for it. Sizes: input 1, hidden widths n1 = n2 = ceil(N) + 1 (so the hidden fan-ins "
        "GROW like N: `SizeTheta` with exponent width^1, constants 1 and 3, an integer-valued size), output 1. Law "
        "(`WΩ N`): one fair coin per weight, the product measure over all weights of the three layers; layer l has "
        "entries s_l(N) times a random sign with s_1 = 1, s_2 = N^(-1/2), s_3 = N^(-1) (the scales sd^2 ~ sigma the "
        "claims ask for), multipliers 1, the input the constant vector 1, the zero-initialised biases at grown value 0. "
        "The init rows are Rademacher: orthogonal entries (distinct coins are independent, so uncorrelated) of "
        "second moment s_l^2, in L^2, and each row is independent of the activation it reads, because that "
        "activation is a function of the earlier layers' coins only (`indep_of_dep`: functions of disjoint sets of "
        "independent coins are independent). TRAINING HISTORY ZERO: the steps and grown parts of the weights and the "
        "biases' steps are 0, so every change is identically 0 and the update-action hypotheses hold with the zero "
        "quantities (the independence from the changes, hindD, and the actions are thus met only trivially; the "
        "init rows' independence from the activations, the Θ sizes and the scales are exercised non-trivially); this shows that the hypotheses, in particular the integer size law, are jointly satisfiable "
        "on a growing ray (and the hypotheses' independence is met by a genuine random network at init), NOT that a "
        "trained network meets the independence hypotheses of the changes (GIA) or the actions with non-zero "
        "quantities. Probability space finite (so every integrability hypothesis holds). Also stated: the exact "
        "law n(N) = c N^v is unsatisfiable by an integer-valued size for v > 0 (`exact_size_law_unsat`), the reason "
        "for the two-sided convention."),
    terms=(),
    lean_identity="""Rules.witnessNet.Claims Rules.wA Rules.wr ∧
  Rules.SizeTheta Rules.wA Rules.wr Rules.wn1 (Rules.Mlp2.width 1) ∧
  Rules.SizeTheta Rules.wA Rules.wr Rules.wn2 (Rules.Mlp2.width 1) ∧
  (∀ a, 0 ≤ Rules.wr a) ∧
  (∀ i (hi : i < Rules.Mlp2.vals.length), Rules.ChangeR Rules.wA Rules.wr (Rules.witnessNet.q i) Rules.Mlp2.vals[i]) ∧
  (∀ (c v : ℝ), 0 < c → 0 < v → ¬ ∃ n : ℝ → ℕ, ∀ N : ℝ, 1 ≤ N → (n N : ℝ) = c * N ^ v)""",
)

RULE_MODEL_PRETRAINED_HEAD_NONVACUOUS = Claim(
    name="rule_model_pretrained_head_nonvacuous",
    used_by="rules.forward's grown-part term (the hypotheses of `FwdHyp.grown` are satisfiable on a growing ray, "
            "with a nonzero grown part)",
    statement=(
        "A pretrained head meets every hypothesis of `FwdHyp.grown` on the ray along which `width` grows as N "
        "(A = {width}, r = 1) and the model's forward gives its logits the exponent 0. The head: a linear map with "
        "fan-in n = ceil(N) + 1 (an integer, growing like N) and one output, on the constant input 1; weight W0 + G "
        "with W0 Rademacher (one fair coin per entry, entries N^-1, multiplier 1: the init the engine derives for a "
        "head, whose logits alone are N^(-1/2) in RMS) and G the constant matrix with every entry N^-1 (a nonzero "
        "grown part, as `Param.pretrained` has after training). Its parameter's scales are (sigma, mu, grown) = "
        "(width^-1, none, width^-1). The theorem states, for the executed network: `FwdHyp` holds for the logits' "
        "quantity E ms((W0 + G) x) (so every field of `FwdHyp.grown` is met: the random part's LINEAR_INIT_FORWARD "
        "hypotheses on the Rademacher rows, the aligned delta claim for the grown part with equality, the sum bound); "
        "the model's node rule computes the exponent 0 (`Exp.one`) from the two terms width^(-1/2) (random part) and "
        "width^0 (grown part); the logits' second moment is at most a constant (by `forwardNode_localSound`) and at "
        "least 1 (E y^2 = (n/N)^2 + n/N^2 >= 1: the exponent is attained, the grown part's term is not slack); and "
        "the random part alone is at most 3/N. NOT shown: a grown part produced by training (here a constant "
        "matrix, aligned with the input by construction), the sign-update (Adam) action of a real pretraining run "
        "(the aligned action is the hypothesis `hid` of `grownDelta_linear`, met here exactly), or a pretrained "
        "weight of any other kind than a linear map."),
    terms=(),
    lean_identity="""Rules.FwdHyp Rules.wA Rules.wr Rules.GrownWitness.headOp Rules.GrownWitness.headP
      Rules.GrownWitness.headCtx [Rules.EQ Rules.WΩ Rules.wn2 Rules.GrownWitness.X] Rules.GrownWitness.qy ∧
  (Rules.forwardNode Rules.GrownWitness.headOp [0] Rules.GrownWitness.headP Rules.GrownWitness.headCtx).rule
      [Rules.Exp.one] = some Rules.Exp.one ∧
  Rules.Upper Rules.wA Rules.wr Rules.GrownWitness.qy Rules.Exp.one ∧
  (∀ N : ℝ, 1 ≤ N → 1 ≤ Rules.GrownWitness.qy N) ∧
  (∀ N : ℝ, 1 ≤ N → Rules.GrownWitness.qb N ≤ 3 / N)""",
)

CLAIMS: tuple[Claim, ...] = (RULE_MODEL_GRAPH_SOUND, RULE_MODEL_FORWARD_GRAPH_FROM_CLAIMS, RULE_MODEL_EVALUATE_SOUND,
                             RULE_MODEL_MLP2_REAL, RULE_MODEL_MLP2_REAL_NONVACUOUS,
                             RULE_MODEL_PRETRAINED_HEAD_NONVACUOUS, RULE_LANGUAGE_SOUND,
                             RULE_LANGUAGE_FORWARD_GRAPH_SOUND)

# further Lean theorems (namespace TensorEngine) whose axioms the tests check: the semantics of the model's exponent
# arithmetic, the generic soundness of a claim's reading, and the per-op soundness of the model's rules
EXTRA_THEOREMS: tuple[str, ...] = tuple(f"Rules.{name}" for name in (
    # the rule language's instances (LangSound.lean): every activation of the generated act rule from its claim, and a
    # linear op at init from the per-op theorem's hypotheses
    "act_forward_reads", "linear_init_forward_reads",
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
    "forward_residual_sound", "forward_residual_tied_sound", "forward_residual_normalized_sound",
    "forward_contract_init_sound",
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
    "param_activation_linear_sound", "param_activation_shortconv_sound",
    "param_activation_bias_sound", "param_activation_gain_sound",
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
    "forward_norm_rms_lower", "forward_stream_lower", "forward_residual_lower", "forward_residual_tied_lower",
    "forward_gain_lower",
    "forward_add_lower", "lowHyp_sound", "fold_lower", "evaluate_sound_lower", "Attn.evaluate_eq",
    "attn_plain_adam_bounds",
    # round 7: any norm's delta, concat totals and flat ranks from below, the deep transformer
    "delta_norm_gen_sound", "normOutput_chParam", "deltaHyp_norm_sound", "forward_norm_lower", "get_maxList_le",
    "val_maxList_of_dom", "concat_lower", "concat_total_lower", "bwdHyp_concatTraining_of_parts", "rank_min_lower",
    "updateGains_flat_sound_sizes", "nodeHyp_stream", "nodeHyp_residual", "nodeHyp_actBounded", "Deep.evaluate_eq",
    "deep_adam_bounds",
    # round 3, per-op hypotheses derived from the proven claims (Link3-9, LinkNorm, NormLip, LinkNode, LinkMlp2,
    # LinkBundles)
    "EQ_le_two", "EQ_le_one", "EQ_eq_mul", "EQ_le_const", "EQ_le_add_const", "fwdHyp_bias_of_claim",
    "fwdHyp_biasZero_of_claim", "fwdHyp_add_of_claim", "fwdHyp_offset_of_claim", "fwdHyp_scale_of_claim",
    "fwdHyp_gain_of_claim", "fwdHyp_act_relu_of_claim", "fwdHyp_act_tanh_of_claim", "fwdHyp_act_silu_of_claim",
    "fwdHyp_act_sigmoid_of_claim", "fwdHyp_act_gelu_of_claim", "fwdHyp_normRms_of_claim",
    "fwdHyp_normRmsNoGain_of_claim", "fwdHyp_normL2_of_claim", "fwdHyp_normL2NoGain_of_claim",
    "fwdHyp_reshape_of_claim", "fwdHyp_expand_of_claim", "fwdHyp_rope_of_claim",
    "fwdHyp_residualNormalized_of_claim", "fwdHyp_lerp_of_claim", "fwdHyp_mul_of_claim",
    "memLp_two_mul_of_indep", "EQ_eq_sum", "EQ_linear_init", "fwdHyp_linearInit_of_claim",
    "fwdHyp_contractInit_of_claim", "softmax_row_ms_le", "fwdHyp_softmax_of_claim", "fwdHyp_attend_of_claim",
    "concatTotal_mem", "fwdHyp_concat_of_claim",
    "deltaHyp_add_of_claim", "deltaHyp_bias_of_claim", "deltaHyp_offset_of_claim", "deltaHyp_reshape_of_claim",
    "deltaHyp_rope_of_claim", "deltaHyp_scale_of_claim", "act_change_le", "deltaHyp_act_of_claim",
    "deltaHyp_gain_of_claim", "EQ_softmaxBack_le", "deltaHyp_softmax_of_claim", "ms_add3_le", "EQ_add3_le",
    "linearChange_bounds", "deltaHyp_linear_of_actions", "propAction_of_claim",
    "sqrt_ms_add_le", "sqrt_ms_diff_sq_le", "rmsnorm_change_le", "normChange_bounds", "deltaHyp_normRms_of_lip",
    "bwdHyp_linearInit_of_claim", "bwdHyp_normRms_of_claim", "bwdHyp_softmax_of_claim", "bwdHyp_gain_of_claim",
    "bwdHyp_lerp_of_claim", "act_vjp_le", "bwdHyp_act_of_claim", "bwdHyp_identity_of_claim", "bwdHyp_add_of_claim",
    "bwdHyp_residual_of_claim", "bwdHyp_reshape_of_claim", "bwdHyp_mul_of_claim",
    "lowHyp_linearInit_of_claim", "lowHyp_relu_of_claim", "lowHyp_normRms_of_claim", "lowHyp_gain_of_claim",
    "lowHyp_add_of_claim", "lowHyp_residual_of_claim",
    "nodeHyp_linear_real", "nodeHyp_biasZero_real", "nodeHyp_relu_real", "mlp2_relu_adam_bounds_real",
    "linearInitClaims_of_real", "linearInitLower_of_real", "biasZeroClaims_of_real", "reluClaims_of_real",
    "normClaims_of_real", "normLower_of_real", "softmaxClaims_of_real", "reshapeClaims_of_real",
    "addClaims_of_real", "streamClaims_of_real", "updateAction_independent", "updateAction_flat",
    "sq_sum_le_card_mul", "mul_sq_integral", "contractClaims_of_real",
    "upper_cmul", "lower_cmul", "upper_fmul", "lower_fmul", "count_pos_c", "upper_count_c", "EQ_softmax_row_le_c",
    "EQ_softmaxBack_le_c",
    # round 4, sizes are integers: the two-sided convention (Sizes.lean), its witness (Witness.lean, WitnessNet.lean)
    "sizeTheta_of_exact", "sizeTheta_ceil", "sizeTheta_ceil_mul", "sizeTheta_const", "SizeTheta.mul",
    "SizeTheta.upper", "SizeTheta.lower", "SizeTheta.ratio_bounds", "sizeRatio_mul", "exact_size_law_unsat",
    "indep_of_dep", "integral_coin_mul", "radLayer_claims", "sizeTheta_wn1", "witnessNet_claims",
    # round 3, Half B: Muon and nGPT corollaries, concatenations in the lower propagation, runs past a violated
    # requirement, the stream loop's convergence
    "mlp2_relu_muon_bounds", "mlp2_relu_muon_rank_bounds", "mlpMuon_net_bounds", "ngpt_sphere_bounds",
    "cat_norm_adam_bounds", "evaluate_sound_lowerC", "evaluate_lax_sound_upto", "residual_violated_not_bound",
    "evaluateStreams_converges_iff", "iterFrom_reaches_fixed", "slowStream_sweeps_40_80",
    "evaluateStreams_fuel_mono", "evaluate_sound_cap", "gronwall_discrete", "streamClaims_of_blocks",
    "ngpt_sphere_bounds_blocks",
    # round 4, the dropout op: per-op soundness (PerOpDropout.lean), the link from the proven dropout claims
    # (LinkDropout.lean), the witness of their hypotheses on a growing ray (WitnessDropout.lean)
    "dropout_forward_exponent_upper", "dropoutNoiseChannel_mem", "forward_dropout_sound",
    "delta_dropout_change_sound", "delta_dropout_noise_sound", "delta_dropout_noise_other_sound",
    "backward_dropout_sound", "dropout_ratio_nonneg", "forward_dropout_of_claim", "backward_dropout_of_claim",
    "delta_dropout_noise_of_claim", "DropoutWitness.forward_dropout_of_claim_nonvacuous",
    "DropoutWitness.backward_dropout_of_claim_nonvacuous", "DropoutWitness.delta_dropout_noise_of_claim_nonvacuous",
    # the grown part of a pretrained weight in `forward`: the checks a rule appends (RequiresMono.lean), the node
    # theorem split into the primitive's part and the grown part, the delta rule's soundness for the grown part
    # derived per kind (GrownBridge.lean), and the pretrained head witness (WitnessGrown.lean)
    "kr_delta", "get_maxList_le_of", "forward_of_noGrown", "fwdHypPrim_sound", "upper_of_le_add",
    "forwardNode_localSound", "map_none_cons", "grownDelta_linear", "grownDelta_bias", "grownDelta_gain",
    "grownDelta_lerp", "grownDelta_norm", "grownDelta_residual_normalized", "filterMap_zip_map_none",
    "grownDelta_concat", "GrownWitness.head_forward_terms", "GrownWitness.head_prim_terms",
    "GrownWitness.head_forward_exponent", "GrownWitness.X_ms", "GrownWitness.qg_eq", "GrownWitness.n_upper_sq",
    "GrownWitness.ms_add2_le", "GrownWitness.head_claims", "GrownWitness.headFwdHyp",
    "GrownWitness.head_logits_upper", "GrownWitness.head_logits_lower", "GrownWitness.head_random_part_small",
))

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
