"""Rule-level soundness for TRAINED residual / norm / pre-norm networks (no gradient independence), depth growing.

Lean: statements generated into `formal/TensorEngine/Generated/TrainedDeep.lean`; proofs in
`formal/TensorEngine/Proofs/TrainedDeep.lean` (lemmas under `formal/TensorEngine/Proofs/TrainedDeep/`, namespace
`TensorEngine.Rules.TrainedDeep`). Formalization round 5.

Round 4's trained theorems (`trained_rules`) cover a fixed-depth MLP. Here the network is the PRE-NORM residual relu-MLP
stack of `tensor_engine/model_zoo/models.py: prenorm_mlp_stack` (a dense input -> W_e -> stream -> [RMS norm -> W_a -> relu -> W_b] added to
the stream over L = N^depth blocks with the branch multiplier depth^-alpha -> final RMS norm -> W_out) with DEPTH as a
growing axis, trained by Adam for any training history, with no gradient independence and no assumed actions. The
theorems bound the Lean model's evaluation of it (`Rules/PreNormStack.lean`: `EvaluatesTo 1 PreNorm.ops`, alpha = 1,
derived; `PreNorm.opsHalf`, alpha = 1/2, imposed: Depth-muP / Complete(d)P), which the differential test
(`sweep_builtin prenorm_stack_adam` / `prenorm_stack_half_adam`) checks equal to `solve.derive_for`'s own.

The residual's PROPAGATED change follows the stated coherence policy in `rules.depth_coherence`: independent when the
structural selector says untied and aligned when it says tied. `prenorm_prop_alpha` holds the forward inputs fixed and
checks the residual delta directly: at alpha = 1/2 the two readings give depth^0 and depth^1/2 respectively. It does not
derive either coherence law.
"""
from __future__ import annotations

from .core import Bounds, Claim, DEPTH_SUM, DRAW_INDEPENDENT_HISTORY, History, claim_exports

AREA = "TrainedDeep"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.HasLaw", "TensorEngine.Proofs.TrainedDeep.Model",
                                 "TensorEngine.Proofs.TrainedDeep.ModelInd",
                                 "TensorEngine.Proofs.TrainedDeep.Uniform",
                                 "TensorEngine.Proofs.TrainedDeep.Witness7",
                                 "TensorEngine.Proofs.TrainedDeep.Witness8")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rules.PreNorm.evaluate_half_ne",
    "Rules.TrainedDeep.prenorm_trained_one", "Rules.TrainedDeep.prenorm_trained_half",
    "Rules.TrainedDeep.stream_one", "Rules.TrainedDeep.stream_half", "Rules.TrainedDeep.core_bounds",
    "Rules.TrainedDeep.gs_of_base", "Rules.TrainedDeep.block_bounds", "Rules.TrainedDeep.gronwall_sum",
    "Rules.TrainedDeep.PNNet.ss_bound", "Rules.TrainedDeep.PNNet.xs_bound", "Rules.TrainedDeep.pnHop_of_gauss",
    "Rules.TrainedDeep.measure_pnEvent_compl", "Rules.TrainedDeep.measurableSet_pnEvent",
    "Rules.TrainedDeep.PNNet.meas_state", "Rules.TrainedDeep.Witness.witness_one",
    "Rules.TrainedDeep.Witness.witness_half", "Rules.TrainedDeep.Witness.wnet_horth",
    "Rules.TrainedDeep.Witness.wnet_hdepth", "Rules.TrainedDeep.Witness.wnet_hindO",
    "Rules.TrainedDeep.Witness.wnet_ms_ss", "Rules.TrainedDeep.Witness.hist_adam",
    "Rules.TrainedDeep.Witness.hist_adam_nonzero", "Rules.TrainedDeep.Witness.witness_one_hist",
    "Rules.TrainedDeep.Witness.adamDir_frozen", "Rules.TrainedDeep.uniform_of_ctrl",
    "Rules.TrainedDeep.prenorm_stream_uniform_one", "Rules.TrainedDeep.prenorm_stream_uniform_half",
    "Rules.TrainedDeep.changeR_qStream", "Rules.TrainedDeep.q_le_qStream",
    # round 6
    "Rules.TrainedDeep.integral_ind_odd", "Rules.TrainedDeep.BSymAt.state", "Rules.TrainedDeep.BSymAt.dbW_fix",
    "Rules.TrainedDeep.BSymAt.dbW_flip", "Rules.TrainedDeep.BSymAt.dbG_fix", "Rules.TrainedDeep.BSymAt.b_flip",
    "Rules.TrainedDeep.horth_of_sym", "Rules.TrainedDeep.E_ms_Sw", "Rules.TrainedDeep.dbW_le",
    "Rules.TrainedDeep.ss_pt", "Rules.TrainedDeep.pnHalf_of_sym", "Rules.TrainedDeep.prenorm_trained_half_sym",
    "Rules.TrainedDeep.prenorm_trained_half_sym_natural", "Rules.TrainedDeep.PNNet.db_prop",
    "Rules.TrainedDeep.Witness.wnet_bsym", "Rules.TrainedDeep.Witness.hist_adamHalf",
    "Rules.TrainedDeep.Witness.histHalf_nonzero", "Rules.TrainedDeep.Witness.witness_half_hist",
    "Rules.TrainedDeep.PNNet.db_two", "Rules.TrainedDeep.Witness.histNetH_half0",
    # additive HDEPTH from the init maps' dyadic Hölder bound
    "Rules.TrainedDeep.PNHDepth.of_ratio", "Rules.TrainedDeep.Sewing.sewing", "Rules.TrainedDeep.PNNet.kres_sum_db_two",
    "Rules.TrainedDeep.PNNet.es_eq", "Rules.TrainedDeep.PNNet.ms_es_le", "Rules.TrainedDeep.PNNet.prefix_pt",
    "Rules.TrainedDeep.hdepth_of_flow", "Rules.TrainedDeep.prenorm_trained_half_flow",
    # the init maps' Hölder bound at Gaussian init (shifted Gaussian moments, ball-average chaining)
    "Rules.TrainedDeep.gauss_shift_even", "Rules.TrainedDeep.ball_holder", "Rules.TrainedDeep.dyadicHolder_of_moments",
    "Rules.TrainedDeep.pnInitHolder_of_blockLaw", "Rules.TrainedDeep.prenorm_trained_half_gauss",
    # HORTH at Gaussian init (the flip of a block's last init matrix on the joint init law)
    "Rules.TrainedDeep.init_forward_factors", "Rules.TrainedDeep.horth_of_flipLaw", "Rules.TrainedDeep.horth_of_gauss",
    "Rules.TrainedDeep.PNHDepthAdd.toHDepth",
    # the independent end with coherent own changes
    "Rules.PreNorm.evaluate_ind_aligned_eq", "Rules.TrainedDeep.pool_gram", "Rules.TrainedDeep.stream_change_ge",
    "Rules.TrainedDeep.PNNet.ms_db_prop_le", "Rules.TrainedDeep.zero_last_half_unstable",
    "Rules.TrainedDeep.stdPi_relu_tail", "Rules.TrainedDeep.Witness.amp_tail",
    "Rules.TrainedDeep.Witness.cohNet_unbounded",
)

_SEMANTICS = (
    "Semantics (as `trained_rules`): for each width N >= 1 a probability space Omega_N carries the network's "
    "randomness; a tensor is a random vector, its quantity its expected mean square E[ms X], and so is each channel's "
    "change (shared, local, prop, prop_grown). The network `PNNet` is the stack above with an INDEXED family of blocks l < L(N) "
    "(each with its own W_a, W_b), the layers' steps and grown parts, and the branch multiplier k(N); the model's "
    "hybrid base point puts every matrix at its init value W0. The stream's change s_l (the total change of the stream "
    "x_l, which the model reads entirely through the grown maps: prop_grown, none in prop) starts at the embedding's "
    "channel changes and grows by k times the sum of block l's channel changes, block l reading x_l with input change "
    "s_l in prop_grown (its init maps carry it into prop, its grown parts into prop_grown). The "
    "representative block of the model's graph stands for the L blocks: its quantities are the AVERAGES over the "
    "blocks of E[1_E ms X_l]. A bound `ChangeR` / `Upper` means q(N) <= C N^(2 val e) for all N >= 1 along a ray of "
    "the scaling axes (rates r >= 0) for the exponent e of the model's evaluation. ")

_SCOPE_HEAD = (
    "SCOPE of the bounded quantities: the Lean MODEL's channel decomposition at the hybrid base point (as in "
    "`trained_rules`: for a linear layer shared k dW x + k dW dx_S + k G dx_S, local k W0 dx_L + k G dx_L + k W0 dx_S, "
    "prop k W0 dx_P + k W0 dx_PG, prop_grown k G dx_P + k G dx_PG; the RMS norm's and relu's executed changes per "
    "channel), NOT the executed activations of the trained network; the second-order terms the decomposition drops are "
    "not bounded. The stream tensors and the norms reading them (q 2, the stream x_l; q 3, the blocks' norm; q 7, the "
    "final stream x_L; q 8, the final norm) carry their whole change in prop_grown (the norms' change is "
    "normChg eps x (inGrown s)), so their shared, local and prop entries are ZERO and met trivially: these theorems "
    "certify nothing for the engine's exponents there, in particular not the prop exponent of the stream and of its "
    "norms (depth^-1/2 at alpha = 1: the stream's change through the blocks' init maps, which the engine reads "
    "independently over depth). ")

_SCOPE_TAIL = (
    "They are truncated to the operator-norm event E of all 2L + 2 init matrices (`PNEvent`; equivalently P(E) times "
    "the conditional expectation), so they bound E[1_E ms(change)] <= E[ms(change of the truncated network)], not the "
    "unconditional E[ms]; E fails with probability at most the union bound (9 e^-8)^(d0 + n) + 2 L (9 e^-8)^(n + m) + "
    "(9 e^-8)^(n + d3) for Gaussian init. ")

_SCOPE = _SCOPE_HEAD + (
    "That part, s^P_j = k sum_{l<j} db_l,P, and the norms' change it causes are bounded separately for the gain-free "
    "Adam and Muon stacks at alpha = 1 by `prenorm_stream_init_part_one`, only for histories that do not depend on the "
    "blocks' last init matrices (the sign symmetry); for gradient-based training the blocks' parts may add coherently "
    "and no theorem here certifies the depth^-1/2 reading. ") + _SCOPE_TAIL

# the stacks with learned norm gains: `prenorm_stream_init_part_one` does not cover them
_SCOPE_GAIN = _SCOPE_HEAD + (
    "No theorem here certifies that part for stacks with learned norm gains (`prenorm_stream_init_part_one` covers the "
    "gain-free Adam and Muon stacks only). ") + _SCOPE_TAIL

_HYPS = (
    "Base hypotheses `PNBase0`: the sizes are positive for ALL N and Theta bounds c1 N^e <= size <= c2 N^e on "
    "N >= 1 (`SizeTheta`: input d0 and output d3 of order 1, widths n, m of order width, the block count L of order "
    "depth); every block has the same multiplier and init scale (kf, sd); kf and sd are at most the engine's scales "
    "(x <= C N^e with x^2 <= C N^(2e): init sd W_e 1, W_a / W_b width^-1/2, W_out width^-1; multipliers 1; branch "
    "multiplier depth^-1 (alpha = 1) or depth^-1/2 (alpha = 1/2)); the norms' epsilon is a positive constant (the RMS "
    "norm is Lipschitz "
    "with constant 2/sqrt(eps), so the constants carry 1/eps); the input has bounded mean square; EVERY layer's step "
    "and grown part are the shipped Adam's executed directions `adamDir` of ARBITRARY gradient sequences "
    "(`PNAdam`: one configuration, learning rates eta_s of each group bounded by eta_max of the engine's scales: "
    "embedding 1, blocks width^-1 (alpha = 1) or depth^-1/2 width^-1 (alpha = 1/2), readout width^-1; deterministic "
    "in the width; not required to be gradients of anything; any FIXED number t >= 1 of steps (t does not grow along "
    "the ray: the constants grow with t); epsilon >= 0 "
    "in Lean's 0/0 = 0 convention, the shipped Adam needs epsilon > 0); and the base point's forward claim at the "
    "readout, the only forward claim the proof reads from initialisation: the readout's init entries are L^2, "
    "orthogonal within a row with second moment sd^2, and each row of W_out is independent of the final norm's "
    "output at the base point (true at initialisation; fails for a readout trained through its own init weights). "
    "The init matrices act on ANY vector (however it depends on them through training) with squared gain at "
    "most 64 sd^2 (fan_in + fan_in^2 / fan_out) on E (`trained_opnorm_gain`), Adam's step and grown part (entries at "
    "most eta_max B, t eta_max B) with the gain of a matrix with bounded entries. No independence of any change from "
    "any init weight is assumed. ")

_GAUSS = (
    "NATURAL FORM: Gaussian init W0 = sd Z for the embedding, each of the L blocks' two matrices and the readout "
    "(measurable standard Gaussian matrices Z with independent entries; `PNIsGauss`); E is the intersection of the "
    "per-matrix operator-norm events (`Trained.GaussEv`, |Z v|^2 <= 64 (fan_in + fan_out) |v|^2 for all v), a "
    "measurable event of probability at least 1 - the union bound (`measure_pnEvent_compl`: one tail "
    "(9 e^-8)^(fan_in + fan_out) per matrix, 2L + 2 matrices). ")


_LAWS = """
  (∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2)) →
  (∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1)) →
  (∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2)) →
  (∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1)) →
  (∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2)) →
  (∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2)) →
  (∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) →"""


def _binders(extra_hyp: str, kexp: str, mu: str, laws: str = _LAWS) -> str:
    return f"""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (Lb : ℝ → ℕ),
  Rules.TrainedDeep.PNBase0 M Lb A r {mu} {kexp} →
  ∀ (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ) (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ)
    (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ) (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ),
  Rules.TrainedDeep.PNIsGauss M Lb Ze Za Zb Zo →{extra_hyp}{laws}"""


_MEAS_HYPS = """
  (∀ N i j, Measurable (Ze N i j)) → (∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j)) →
  (∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) → (∀ N i j, Measurable (Zo N i j)) →"""

_UNION = """(∀ N : ℝ, volume (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo N)ᶜ ≤
    ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N)))"""

_ONE_CONCL = f"""
  (Rules.EvaluatesTo 1 Rules.PreNorm.ops Rules.PreNorm.vals ∧ ∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR A r (M.q (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) Lb i) Rules.PreNorm.vals[i]) ∧
  {_UNION}"""

_HALF_CONCL = f"""
  (Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR A r (M.q (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) Lb i) Rules.PreNorm.valsHalf[i]) ∧
  {_UNION}"""

PRENORM_PROP_ALPHA = Claim(
    name="prenorm_prop_alpha",
    used_by="executable parity of the engine's stated conditional propagated-change policy (the residual delta rule)",
    statement=("Kernel-evaluated (`decide +kernel`) on the Lean model of the residual delta rule. The residual has "
               "depth L, multiplier L^-1/2, no incoming stream change, and a branch propagated change of scale one. "
               "The forward inputs are identical in both calls; only the structural selector changes. Untied blocks "
               "select the independent square-root sum and produce propagated exponent depth^0. Tied blocks select "
               "the coherent sum and produce propagated exponent depth^1/2. This tests the conditional policy and "
               "does not derive either coherence law or claim that either reading holds for a trained network."),
    terms=(),
    lean_identity=("Rules.PreNorm.propDeltaHalf \"independent\" = some [Rules.Exp.one] ∧\n  "
                   "Rules.PreNorm.propDeltaHalf \"aligned\" = "
                   "some [Rules.PreNorm.depth (1/2)]"),
)

PRENORM_ADAM_TRAINED_ALPHA_ONE = Claim(
    name="prenorm_adam_trained_alpha_one",
    bounds=Bounds.UPPER,
    witness=History.DRAW_INDEPENDENT,
    used_by=("solve.evaluate on the derived pre-norm residual stack with Adam at alpha = 1 (the "
             "residual, RMS norm, linear and relu rules on a TRAINED stack with depth growing): no gradient "
             "independence, no assumed actions, NO orthogonality hypothesis on the trained network"),
    statement=("alpha = 1, TRAINED by Adam. " + _SEMANTICS + _GAUSS +
               "Statement: for ANY network of the shape (any random gradients and training history inside Adam's step "
               "form) satisfying the base hypotheses `PNBase0` with the engine's alpha = 1 scales (blocks' learning "
               "rate width^-1, branch multiplier depth^-1), every tensor's and channel change's truncated expected "
               "mean square (x, W_e, stream, norm, W_a, relu, W_b, residual, final norm, W_out; forward and the four "
               "channels, the representative block the average over the blocks) is at most a constant times "
               "N^(2 e) for its exponent e in the model's evaluation of the graph (`EvaluatesTo 1 PreNorm.ops PreNorm.vals`, "
               "the lax run; the strict run agrees, `PreNorm.evaluate_eq`), which the differential test checks equal to the engine's, and E fails with probability at most the "
               "union bound. "
               "Proof: on E every layer's gains are bounded (operator norm of the init matrices; entries of Adam's "
               "step and grown part), and the stream's change obeys the pointwise discrete Gronwall inequality "
               "a_j <= A0 + 4 k^2 L G sum_{l<j} a_l with the COHERENT depth sum (Cauchy-Schwarz, every channel), so "
               "a_j <= A0 exp(4 k^2 L^2 G), uniform in L because k^2 L^2 = O(1): no orthogonality of the blocks' "
               "changes is needed; the base-point stream is bounded by the coherent depth sum. " + _SCOPE + _HYPS +
               "Not covered: alpha = 1/2 (see `prenorm_adam_trained_alpha_half`), the update's actions inside a block "
               "beyond the bounded-entry gain, norms with a gain, attention, Muon, the constants' dependence on the "
               "network (they carry 1/eps and exp(O(1))); that the forward claim at the readout holds after "
               "training."),
    terms=(),
    lean_identity=_binders("", "(Rules.PreNorm.depth (-1))", "(Rules.PreNorm.width (-1))") + _ONE_CONCL,
)

PRENORM_ADAM_TRAINED_ALPHA_HALF = Claim(
    name="prenorm_adam_trained_alpha_half",
    bounds=Bounds.UPPER,
    conditional_on=(DEPTH_SUM,),
    witness=History.DRAW_INDEPENDENT,
    used_by=("solve.evaluate on the pre-norm residual stack with Adam at alpha = 1/2 (imposed "
             "Depth-muP: `init_independent_of=('depth',)`): the residual rules' INCOHERENT propagated-change reading "
             "over depth, on a trained stack, under exactly the one extra hypothesis it needs"),
    statement=("alpha = 1/2, TRAINED by Adam, under the depth-sum hypothesis. " + _SEMANTICS + _GAUSS +
               "Statement: as `prenorm_adam_trained_alpha_one` with the engine's alpha = 1/2 scales (blocks' learning "
               "rate depth^-1/2 width^-1 = `muHalf`, branch multiplier depth^-1/2), for networks that satisfy, on the "
               "event E, `PNHalf0`: (a) the matrices and the input are measurable, (b) HORTH (a base-point / "
               "initialisation hypothesis): E[1_E <x_l, b_l>/n] = 0 for every block, the block's branch is "
               "orthogonal to the stream it is added to (true at initialisation: the sign symmetry of the block's "
               "last Gaussian matrix, `Witness.wnet_horth`), and (c) HDEPTH (`PNHDepth`, the one hypothesis on the "
               "TRAINED network): there are kappa >= 0 and R >= 0 with R(N) = O(1) and k^2 E[1_E ms(sum_{l<j} dB_l,P)] "
               "<= kappa k^2 sum_{l<j} E[1_E ms dB_l,P] + R for every j <= L, N >= 1, where k is the branch multiplier "
               "and dB_l,P = k_B W0_B,l (dh_l,P + dh_l,PG) is block l's change in the prop channel (through its INIT "
               "maps). Ratio form (R = 0, `PNHDepth.of_ratio`): the aggregate cross terms of different blocks' prop "
               "changes are at most (kappa - 1) times their diagonal (kappa = 1: orthogonal; kappa = 1 + rho L: "
               "equicorrelation rho = O(1/L)); additive form (kappa = 0): the scaled prefix sums are O(1). In "
               "either form this is what the engine's alpha = 1/2 rules read (the independent sum over "
               "depth of the prop channel, `prenorm_prop_alpha`; the prop_grown channel, through the grown parts, is "
               "read coherently and summed coherently in the proof, costing L tB = O(1)) and is not implied by the "
               "other stated hypotheses (`hdepth_of_flow` reduces it, kappa = 0, to an init-only dyadic Hoelder "
               "bound of the blocks' init maps with a constant of bounded twelfth moment, `PNInitHolder`, proved for "
               "jointly iid Gaussian blocks with eps > 0 and k^2 L, m/n, n (kf sd)^2 = O(1), "
               "`pnInitHolder_of_blockLaw`): without it only the coherent bound holds, "
               "whose Gronwall factor "
               "exp(O(k^2 L^2 G_P)) = exp(O(L)) is not uniform in depth. With it the expected change recursion "
               "a_j <= A0 + 8 R + 8 k^2 (kappa G_P + L G_G) sum_{l<j} a_l (G_P, G_G the per-block gains of the prop and "
               "prop_grown changes) closes with k^2 L = O(1) and L G_G = O(1) (derived from the alpha = 1/2 rate scale: the "
               "grown parts' gain tB = O(1/L)), and "
               "HORTH gives the base-point stream E ms x_(l+1) = E ms x_l + k^2 E ms b_l, so every bound holds with "
               "the exponents of the evaluation of `PreNorm.opsHalf` (checked as at alpha = 1): the blocks' own "
               "(shared, local) changes depth^-1/2 and the propagated changes and the stream's change depth^0 (upper "
               "bounds). Measured on small trained stacks "
               "(tests/test_claims_trained_deep.py): the aggregate cross terms of the prop changes are near 0 "
               "for independently initialised blocks and of order L for blocks that share their matrices, so HDEPTH "
               "holds with small kappa for the former and fails (kappa ~ L) for the latter. " + _SCOPE + _HYPS +
               "Not covered: HDEPTH and HORTH outside jointly iid Gaussian init (at jointly iid Gaussian init "
               "`prenorm_adam_trained_alpha_half_gauss` derives both for any history, with a constant of no "
               "quantitative content), the same exclusions as `prenorm_adam_trained_alpha_one`."),
    terms=(),
    lean_identity=(_binders(" Rules.TrainedDeep.PNHalf0 M Lb (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) →" + _MEAS_HYPS,
                            "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf") + _HALF_CONCL),
)

_UNIFORM_CONCL = """
  Rules.EvaluatesTo 1 Rules.PreNorm.{ops} Rules.PreNorm.{vals} ∧
    ∀ i ∈ [2, 7], ∃ v, Rules.PreNorm.{vals}[i]? = some v ∧
    Rules.ChangeR A r (M.qStream (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) Lb) v"""

_UNIFORM_TEXT = (
    "The RESIDUAL STREAM alone, uniformly over depth (a corollary of the stream controls inside `{main}`; the "
    "model's representative block reads the stream's quantities as averages over the blocks, this gives them at "
    "EVERY block index). `qStream` takes, for each N, the largest over the block indices l <= L(N) of the truncated "
    "expected mean squares E[1_E ms x_l] of the base-point stream (forward) and E[1_E ms s_l] of its accumulated "
    "change (the total change of the stream before block l, in the prop_grown channel; no shared, local or prop "
    "change, as the model's stream tensors): a maximum over block indices of expectations, not the expectation of a "
    "per-draw maximum. It dominates the quantities of both stream tensors of the model's evaluation (`EvaluatesTo 1 "
    "PreNorm.{ops}`, checked equal to the engine's): `stream` (tensor 2, the blocks' input, its average over l < L) "
    "and `res` (tensor 7, the final stream x_L) (`q_le_qStream`). The statement: at each of these two entries v of the "
    "evaluation, `ChangeR qStream v`, i.e. both maxima are at most C N^(2 e) with e the entry's forward and "
    "prop_grown exponents (both depth^0 width^0 in the evaluation; its prop entry bounds the model's zero), so the "
    "stream's forward scale and accumulated change are O(1) (upper bound only) through the whole depth, not only on "
    "average. The stream's prop exponent (depth^-1/2 at alpha = 1: its change through the blocks' init maps) is not "
    "certified here. Same hypotheses and scope as `{main}`{extra}. The RMS norms' quantities (forward <= 1, prop_grown "
    "change <= (4/eps) times the stream's change) are the corresponding entries of `{main}`'s conclusion. Not "
    "covered: the lower bound (the stream's scale attaining Theta(1)), a bound on the expected maximum over blocks "
    "per draw, the same exclusions as `{main}`.")

PRENORM_STREAM_UNIFORM_ALPHA_ONE = Claim(
    name="prenorm_stream_uniform_alpha_one",
    bounds=Bounds.UPPER,
    used_by=("the residual rule / the sweep's stream loop on the pre-norm stack at alpha = 1: the stream's "
             "scale and accumulated change are O(1) (upper bound only) at every depth, trained, no orthogonality"),
    statement=_UNIFORM_TEXT.format(main="prenorm_adam_trained_alpha_one", extra="", ops="ops"),
    terms=(),
    lean_identity=(_binders("", "(Rules.PreNorm.depth (-1))", "(Rules.PreNorm.width (-1))")
                   + _UNIFORM_CONCL.format(ops="ops", vals="vals")),
)

PRENORM_STREAM_UNIFORM_ALPHA_HALF = Claim(
    name="prenorm_stream_uniform_alpha_half",
    bounds=Bounds.UPPER,
    conditional_on=(DEPTH_SUM,),
    used_by=("the residual rule / the sweep's stream loop on the pre-norm stack at alpha = 1/2: the stream's scale and "
             "accumulated change are O(1) (upper bound only) at every depth, trained, under the depth-sum hypothesis"),
    statement=_UNIFORM_TEXT.format(main="prenorm_adam_trained_alpha_half",
                                   extra=" (including `PNHalf0`: measurability, HORTH, HDEPTH)", ops="opsHalf"),
    terms=(),
    lean_identity=(_binders(" Rules.TrainedDeep.PNHalf0 M Lb (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) →" + _MEAS_HYPS,
                            "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf")
                   + _UNIFORM_CONCL.format(ops="opsHalf", vals="valsHalf")),
)

_W = "Rules.TrainedDeep.Witness"

PRENORM_TRAINED_NONVACUOUS = Claim(
    name="prenorm_trained_nonvacuous",
    bounds=Bounds.UPPER,
    witness=History.ZERO,
    used_by=("the satisfiability of the pre-norm trained theorems' hypotheses on a GROWING ray where WIDTH AND DEPTH "
             "both grow (an integer size cannot equal c N^v on every real N >= 1, so hypotheses stated that way "
             "would be vacuous; sizes here are Theta bounds)"),
    statement=("A concrete instance of `prenorm_adam_trained_alpha_one` and `prenorm_adam_trained_alpha_half`. Ray: "
               "two axes, `width` and `depth`, both with rate 1. Sizes: input 1, output 1, hidden widths n = m = "
               "ceil(N) + 1 (Theta(N), `SizeTheta` with exponent width^1), L(N) = ceil(N) + 1 blocks (Theta(N), "
               "exponent depth^1, so the depth GROWS with the width). Probability space for each N: independent "
               "standard Gaussians, one per entry of the 2 L(N) + 2 init matrices (a product of Gaussian measures); "
               "init W_e = Z, the blocks' W_a, W_b = N^(-1/2) Z, W_out = N^(-1) Z (the engine's init scales, "
               "non-degenerate); input the all-ones vector; norm eps 1; the branch multiplier N^-1 (alpha = 1) or "
               "N^(-1/2) (alpha = 1/2). The training history is TRIVIAL (every grown part and step is zero, which is "
               "Adam's step form with learning rate 0): the hypotheses involve no other degeneracy. All hypotheses "
               "hold: `PNBase0` for both alphas (sizes, scales, `PNAdam`, the readout's forward claim with the moment "
               "fields from the Gaussian law and row independence from the independence of disjoint coordinate sets, "
               "the stream depending on no readout coordinate), `PNIsGauss`, measurability, independence and law of "
               "the Z's, and for alpha = 1/2 `PNHalf0`: HORTH by the measure-preserving sign flip of block l's second "
               "matrix (fixes the event and the stream, negates the branch) and HDEPTH (both sides 0: with the zero "
               "history every init-map part is 0 by the pointwise Gronwall bound with zero step gains). The "
               "conclusions (the engine's exponents bound every tensor and change; probability of the event) therefore "
               "hold for it. This shows the hypotheses are jointly satisfiable on a growing width-and-depth ray with "
               "Gaussian init; it does not show that nontrivial training histories satisfy them (`PNAdam` is "
               "satisfiable by every Adam trajectory by the theorem's own form; for alpha = 1/2 with a nonzero history "
               "see `prenorm_trained_nonvacuous_history_half`)."),
    terms=(),
    lean_identity=f"""Rules.TrainedDeep.PNBase0 {_W}.net1 {_W}.Lb {_W}.A {_W}.r (Rules.PreNorm.width (-1))
      (Rules.PreNorm.depth (-1)) ∧
  Rules.TrainedDeep.PNBase0 {_W}.netH {_W}.Lb {_W}.A {_W}.r Rules.TrainedDeep.muHalf (Rules.PreNorm.depth (-1/2)) ∧
  Rules.TrainedDeep.PNIsGauss {_W}.net1 {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  Rules.TrainedDeep.PNIsGauss {_W}.netH {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  Rules.TrainedDeep.PNHalf0 {_W}.netH {_W}.Lb
    (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) ∧
  Rules.SizeTheta {_W}.A {_W}.r {_W}.n (Rules.PreNorm.width 1) ∧
  Rules.SizeTheta {_W}.A {_W}.r {_W}.Lb (Rules.PreNorm.depth 1) ∧
  0 < Rules.Exp.val {_W}.A {_W}.r (Rules.PreNorm.width 1) ∧
  0 < Rules.Exp.val {_W}.A {_W}.r (Rules.PreNorm.depth 1) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.ops Rules.PreNorm.vals ∧ ∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r
      ({_W}.net1.q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.vals[i]) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      ({_W}.netH.q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.valsHalf[i])""",
)

PRENORM_TRAINED_NONVACUOUS_HISTORY = Claim(
    name="prenorm_trained_nonvacuous_history",
    bounds=Bounds.UPPER,
    witness=History.DRAW_INDEPENDENT,
    used_by=("the satisfiability of `prenorm_adam_trained_alpha_one`'s hypotheses with a NONZERO training history on a "
             "growing width-and-depth ray (alpha = 1)"),
    statement=("The witness of `prenorm_trained_nonvacuous` (alpha = 1: the branch multiplier N^-1, widths and block "
               "count Theta(N), independent standard Gaussian init at the engine's scales, input 1, norm eps 1) with a "
               "NONZERO training history: every layer is trained by the shipped Adam for t >= 1 steps (any betas "
               "0 <= b1 < 1, 0 < b2 < 1, any epsilon >= 0, any scale c) on a FROZEN gradient (the constant sequence 1; "
               "Adam's executed direction is then gamma / (|gamma| + epsilon) = 1 / (1 + epsilon), "
               "`adamDir_frozen`) with the engine's learning-rate scales eta = c (embedding), c N^-1 (blocks and "
               "readout); the step at count t is -eta adamDir and the grown part the sum of the t - 1 earlier steps "
               "(`Hist.adam`). For c != 0 every step is nonzero at every width N > 0, and for t >= 2 every grown part "
               "too. The base hypotheses `PNBase0` hold (`PNAdam` with the engine's scales, the readout's forward "
               "claim, sizes, scales), so does `PNIsGauss` (the Gaussian init), and so do the conclusions of "
               "`prenorm_adam_trained_alpha_one` (the engine's "
               "exponents bound every tensor and change; probability of the event). The history is DETERMINISTIC "
               "(it does not depend on the init weights or on a loss), which is all the alpha = 1 hypotheses need: "
               "they involve no integrability, and the readout's row stays independent of the stream. It does not "
               "show that trajectories whose gradients depend on the readout's init satisfy the readout's "
               "independence hypothesis (it fails for them); alpha = 1/2 with a nonzero history is "
               "`prenorm_trained_nonvacuous_history_half`."),
    terms=(),
    lean_identity=f"""∀ (b1 b2 ε : ℝ), 0 ≤ b1 → b1 < 1 → 0 < b2 → b2 < 1 → 0 ≤ ε → ∀ (t : ℕ), 1 ≤ t → ∀ c : ℝ,
  Rules.TrainedDeep.PNBase0 ({_W}.histNet b1 b2 ε t c) {_W}.Lb {_W}.A {_W}.r (Rules.PreNorm.width (-1))
      (Rules.PreNorm.depth (-1)) ∧
  Rules.TrainedDeep.PNIsGauss ({_W}.histNet b1 b2 ε t c) {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  (c ≠ 0 → ∀ N : ℝ, 0 < N →
    ({_W}.Hist.adam b1 b2 ε t c).stE N ≠ 0 ∧ ({_W}.Hist.adam b1 b2 ε t c).stA N ≠ 0 ∧
    ({_W}.Hist.adam b1 b2 ε t c).stB N ≠ 0 ∧ ({_W}.Hist.adam b1 b2 ε t c).stO N ≠ 0 ∧
    (2 ≤ t → ({_W}.Hist.adam b1 b2 ε t c).grE N ≠ 0 ∧ ({_W}.Hist.adam b1 b2 ε t c).grA N ≠ 0 ∧
      ({_W}.Hist.adam b1 b2 ε t c).grB N ≠ 0 ∧ ({_W}.Hist.adam b1 b2 ε t c).grO N ≠ 0)) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.ops Rules.PreNorm.vals ∧ ∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r
      (({_W}.histNet b1 b2 ε t c).q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.vals[i])""",
)

_SYM_MEAS = """ Rules.TrainedDeep.PNMeas M →
  (∀ N, ∀ l < Lb N, Rules.TrainedDeep.BSym M (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) N l) →""" + _MEAS_HYPS

PRENORM_HDEPTH_FROM_SYMMETRY = Claim(
    name="prenorm_hdepth_from_symmetry",
    conditional_on=(DRAW_INDEPENDENT_HISTORY,),
    used_by=("the alpha = 1/2 depth-sum hypothesis HDEPTH and the forward orthogonality HORTH of "
             "`prenorm_adam_trained_alpha_half`, DERIVED from the sign symmetry of the blocks' second init matrices "
             "(tests/test_claims_trained_deep_sym.py)"),
    statement=(
        _SEMANTICS + "Block l's propagated change (prop plus prop_grown) is db_l,P + db_l,PG = k_B W0_B,l dh_l + "
        "k_B G_B,l dh_l (`PNNet.db_prop`, dh_l the relu's propagated change, prop plus prop_grown): the prop channel, "
        "through the init matrix of its second layer (`dbW`), and the prop_grown channel, through that layer's grown "
        "part (`dbG`). The SIGN SYMMETRY of block l "
        "(`BSym`): a measure-preserving equivalence tau of the draws of width N that fixes the event E, the input, every layer's "
        "step and grown part and every init matrix except W0_B,l, which it negates. It fixes the stream x_k and its change s_k "
        "for k <= l (they read only the blocks before l: `BSymAt.state`), so dbW_l and the branch b_l are ODD and every earlier "
        "dbW_j (j < l) is EVEN. Consequences, with NO assumption on the training history beyond the symmetry: (1) HORTH: "
        "E[1_E <x_l, b_l>_n] = 0 (`horth_of_sym`). (2) exact orthogonality of the init matrices' parts: E[1_E ms(Σ_(l<j) dbW_l)] = "
        "Σ_(l<j) E[1_E ms(dbW_l)] (`E_ms_Sw`: cross terms are odd under tau_j; needs the pointwise bound of ms dbW on E for "
        "integrability, and the matrices' measurability): HDEPTH with kappa = 1 (dbW_l is the prop channel db_l,P, "
        "`PNNet.db_two`). (3) `PNHalf` itself (`pnHalf_of_sym`): under the layers' gains on E (`Gs`, any optimizer) and a "
        "bounded input (which give the pointwise bound of ms dbW on E, `ss_pt`, `dbW_le`), measurability and the "
        "symmetry of every block at every width give HORTH and HDEPTH with kappa = 1, the hypotheses of "
        "`prenorm_adam_trained_alpha_half`. Not a hypothesis on the trained network: the symmetry holds for every history invariant under "
        "the sign flip of each block's last init matrix, in particular every history independent of the init matrices "
        "(deterministic histories, e.g. frozen-gradient Adam: `prenorm_trained_nonvacuous_history_half`). It does NOT hold for "
        "the histories of real training, whose gradients depend on W_B,l through the backward pass: there HDEPTH remains "
        "a hypothesis, supported only by the measured cross terms ~ 0 (tests/test_claims_trained_deep.py) and by the heuristic "
        "that the adversary controlling the propagated change through bounded-entry steps can align at most an O(1/L) "
        "fraction of the stream change per block (tests/test_claims_trained_deep_sym.py: an ADAPTIVE Adam-form history whose grown parts are sign patterns aligned "
        "with the blocks' init matrices gives the aggregate / diagonal ratio of the prop changes 1.11-1.23 at alpha = 1/2 "
        "(L = 4 to 32, 4 seeds), against 1.05-1.14 for the oblivious one: higher by 0.01-0.14 at every L, within one "
        "per-seed standard deviation (0.11-0.33), and no growth with L, so this adversary is weak evidence; no counterexample was found and none is proved, so the symmetry is "
        "a SUFFICIENT condition for HDEPTH, not shown necessary). Needs eps > 0."),
    terms=(),
    lean_identity="""
(∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3)
    (E : ∀ N, Set (Ω N)) (N : ℝ) (l : ℕ),
  Rules.TrainedDeep.BSym M E N l →
    ∫ ω, (E N).indicator (fun ω => Rules.TrainedDeep.crossN (M.xs N ω l) (M.b N ω l)) ω = 0) ∧
(∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (E : ∀ N, Set (Ω N)),
  Rules.TrainedDeep.PNMeas M → (∀ N, MeasurableSet (E N)) → 0 < M.eps → ∀ (N : ℝ) (L : ℕ),
    (∀ l < L, Rules.TrainedDeep.BSym M E N l) → ∀ (Bw : ℝ), 0 ≤ Bw →
    (∀ ω ∈ E N, ∀ l < L, Rules.TrainedDeep.ms (n N) (M.dbW N ω l) ≤ Bw) →
    ∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => Rules.TrainedDeep.ms (n N) (fun i => ∑ l ∈ Finset.range j, M.dbW N ω l i)) ω
        = ∑ l ∈ Finset.range j, ∫ ω, (E N).indicator (fun ω => Rules.TrainedDeep.ms (n N) (M.dbW N ω l)) ω) ∧
(∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N))
    (uS : ℝ) (gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ),
  Rules.TrainedDeep.PNHalfS M Lb E → (∃ Cx, ∀ N ω, Rules.TrainedDeep.ms (d0 N) (M.X0 N ω) ≤ Cx) →
    0 < M.eps →
    Rules.TrainedDeep.Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO → Rules.TrainedDeep.PNHalf M Lb E)
""",
)

PRENORM_ADAM_TRAINED_ALPHA_HALF_SYM = Claim(
    name="prenorm_adam_trained_alpha_half_sym",
    bounds=Bounds.UPPER,
    conditional_on=(DRAW_INDEPENDENT_HISTORY,),
    witness=History.DRAW_INDEPENDENT,
    used_by=("solve.evaluate on the pre-norm residual stack with Adam at alpha = 1/2 (imposed Depth-muP: "
             "`init_independent_of=('depth',)`): the incoherent propagated-change reading over depth, on a trained stack, "
             "with HDEPTH and HORTH DERIVED from the sign symmetry instead of assumed"),
    statement=("alpha = 1/2, TRAINED by Adam, Gaussian init, sign-symmetric history. " + _SEMANTICS + _GAUSS +
               "Statement: as `prenorm_adam_trained_alpha_half`, with the hypotheses HORTH and HDEPTH (`PNHalf0`) replaced by (a) the "
               "measurability of the matrices and input (`PNMeas`) and (b) the sign symmetry of every block's second init matrix "
               "at every width (`BSym`, see `prenorm_hdepth_from_symmetry`: a measure-preserving flip fixing the event, the "
               "input, every step and grown part and every other matrix and negating W0_B,l). Conclusion: every tensor's and "
               "channel change's truncated expected mean square is at most a constant times N^(2 e) for the exponent e of "
               "the evaluation of `PreNorm.opsHalf` (the blocks' own changes depth^-1/2, the propagated change and "
               "the stream's change depth^0; upper bounds), and E fails with probability at most the union bound. "
               "Proof: `pnHalf_of_sym` gives the hypotheses of `prenorm_adam_trained_alpha_half` (kappa = 1) and its "
               "proof applies. THIS IS NOT A THEOREM "
               "ABOUT REAL TRAINING: the symmetry holds for histories independent of the blocks' last init matrices "
               "(deterministic histories), not for gradient-based ones, where HDEPTH of `prenorm_adam_trained_alpha_half` stays a "
               "hypothesis. What it does show: HDEPTH is not an independent assumption about the training dynamics but the "
               "statement that the history does not correlate with the blocks' last init matrices, and it is true with kappa = O(1) "
               "(here kappa = 1) whenever that holds. " + _SCOPE + _HYPS +
               "Not covered: adaptive histories, attention, Muon (see `trained_stack`), the same exclusions as "
               "`prenorm_adam_trained_alpha_one`."),
    terms=(),
    lean_identity=_binders(_SYM_MEAS, "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf") + _HALF_CONCL,
)

PRENORM_TRAINED_NONVACUOUS_HISTORY_HALF = Claim(
    name="prenorm_trained_nonvacuous_history_half",
    bounds=Bounds.UPPER,
    witness=History.DRAW_INDEPENDENT,
    used_by=("the satisfiability of `prenorm_adam_trained_alpha_half_sym`'s and `prenorm_adam_trained_alpha_half`'s "
             "hypotheses with a NONZERO training history on a "
             "growing width-and-depth ray (alpha = 1/2), HDEPTH and HORTH derived"),
    statement=("The witness of `prenorm_trained_nonvacuous` (alpha = 1/2: branch multiplier N^-1/2, widths and block count Theta(N), "
               "independent standard Gaussian init at the engine's scales, input 1, norm eps 1) with a NONZERO training "
               "history: every layer is trained by the shipped Adam for t >= 1 steps (any betas 0 <= b1 < 1, 0 < b2 < 1, any "
               "epsilon >= 0, any scale c) on a FROZEN gradient (constant 1; Adam's executed direction is 1/(1 + epsilon)) "
               "with the engine's alpha = 1/2 learning-rate scales eta = c (embedding), c N^(-3/2) = c depth^-1/2 width^-1 "
               "(blocks), c N^-1 (readout) (`Hist.adamHalf`). For c ≠ 0 every step is nonzero at every width and, for t >= 2, "
               "every grown part. The base hypotheses `PNBase0` and `PNIsGauss` hold, every block's second matrix has the sign symmetry "
               "(`wnet_bsym`: the flip of the witness's product Gaussian space, valid for ANY draw-independent history), "
               "so `prenorm_adam_trained_alpha_half`'s hypotheses HORTH and HDEPTH hold (`PNHalf0`, kappa = 1, "
               "`histNetH_half0`: a nonzero-history witness for that theorem), and the conclusions of "
               "`prenorm_adam_trained_alpha_half_sym` hold: the alpha = 1/2 exponents bound every "
               "tensor and change, with HDEPTH and HORTH derived rather than assumed. The history is DETERMINISTIC (it does "
               "not depend on the init weights or on a loss); it does not show that gradient-based histories satisfy "
               "the symmetry (they do not)."),
    terms=(),
    lean_identity=f"""∀ (b1 b2 ε : ℝ), 0 ≤ b1 → b1 < 1 → 0 < b2 → b2 < 1 → 0 ≤ ε → ∀ (t : ℕ), 1 ≤ t → ∀ c : ℝ,
  Rules.TrainedDeep.PNBase0 ({_W}.histNetH b1 b2 ε t c) {_W}.Lb {_W}.A {_W}.r Rules.TrainedDeep.muHalf
      (Rules.PreNorm.depth (-1/2)) ∧
  Rules.TrainedDeep.PNIsGauss ({_W}.histNetH b1 b2 ε t c) {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  (c ≠ 0 → ∀ N : ℝ, 0 < N →
    ({_W}.Hist.adamHalf b1 b2 ε t c).stE N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).stA N ≠ 0 ∧
    ({_W}.Hist.adamHalf b1 b2 ε t c).stB N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).stO N ≠ 0 ∧
    (2 ≤ t → ({_W}.Hist.adamHalf b1 b2 ε t c).grE N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).grA N ≠ 0 ∧
      ({_W}.Hist.adamHalf b1 b2 ε t c).grB N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).grO N ≠ 0)) ∧
  (∀ N : ℝ, ∀ l < {_W}.Lb N, Rules.TrainedDeep.BSym ({_W}.histNetH b1 b2 ε t c)
      (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) N l) ∧
  Rules.TrainedDeep.PNHalf0 ({_W}.histNetH b1 b2 ε t c) {_W}.Lb
    (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      (({_W}.histNetH b1 b2 ε t c).q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.valsHalf[i])""",
)

_GAUSS_HYPS = """
  Rules.TrainedDeep.PNMeas M → (∀ N, Measurable (Rules.TrainedDeep.initZ Lb Ze Za Zb Zo N)) →
  Rules.TrainedDeep.PNJointInitLaw M Lb Ze Za Zb Zo →"""

_GAUSS_CONCL = f"""
  (Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR A r (M.q (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) Lb i) Rules.PreNorm.valsHalf[i]) ∧
  Rules.TrainedDeep.PNHDepthAdd M Lb (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) ∧
  {_UNION}"""

PRENORM_ADAM_TRAINED_ALPHA_HALF_GAUSS = Claim(
    name="prenorm_adam_trained_alpha_half_gauss",
    bounds=Bounds.UPPER,
    witness=History.DRAW_DEPENDENT,
    used_by=("solve.evaluate on the pre-norm residual stack with Adam at alpha = 1/2 (imposed Depth-muP: "
             "`init_independent_of=('depth',)`): the residual rules' INCOHERENT propagated-change reading over depth "
             "for untied blocks (`assumptions.DEPTH_COHERENCE`), on a trained stack with jointly iid Gaussian init, "
             "for ANY Adam history: HDEPTH and HORTH derived (HDEPTH concluded)"),
    statement=("alpha = 1/2, TRAINED by Adam, jointly iid Gaussian init. " + _SEMANTICS + _GAUSS +
               "Statement: as `prenorm_adam_trained_alpha_half` with HDEPTH and HORTH replaced by one joint init law "
               "(`PNJointInitLaw`): for every N the standard Gaussians of all 2L + 2 init matrices, read as one vector "
               "(`initZ`), have the product law `gaussPi` and are independent of the input; that vector is measurable. "
               "Conclusions: (1) every tensor's and channel change's truncated expected mean square is at most a "
               "constant times N^(2 e) for the exponent e of the evaluation of `PreNorm.opsHalf` (the blocks' own "
               "changes depth^-1/2, the propagated change and the stream's change depth^0; upper bounds); (2) HDEPTH "
               "itself in additive form (`PNHDepthAdd`, kappa = 0): k^2 E[1_E ms(sum_{l<j} db_l,P)] <= R(N), R = O(1), "
               "for every j <= L, the incoherent depth sum of the blocks' prop changes that the engine's alpha = 1/2 "
               "rules read (a coherent sum would allow depth^1/2); (3) E fails with probability at most the union "
               "bound, so P(E) -> 1 only where L (9 e^-8)^(n + m) -> 0 (any growing width). Proof: HORTH by the "
               "sign flip of block l's last init matrix on the joint law (`horth_of_gauss`: "
               "the flip fixes the stream entering block l and the event and negates the branch, and preserves the "
               "law; no symmetry of the history is used); the law's marginals give the block law and the per-matrix "
               "laws; `pnInitHolder_of_blockLaw` proves the init maps' dyadic Hoelder bound `PNInitHolder` from the "
               "block law (even moments of a shifted Gaussian per fresh matrix, `gauss_shift_even`, and a ball-average "
               "chaining, `dyadicHolder_of_moments`), with eps > 0 and k^2 L, m/n, n (kf sd)^2 = O(1) from `PNBase0`; "
               "`hdepth_of_initHolder` turns it into HDEPTH for ANY history with the alpha = 1/2 gains, and the proof "
               "of `prenorm_adam_trained_alpha_half` applies. The constant: E(1 + K)^12 <= (1 + 300 C)^12 with C = "
               "exp(O(Bc B^3 / eps)) (Bc = sup k^2 L, B the aspect-ratio and n (kf sd)^2 bound), about e^(5.6 10^5) at "
               "the witness (B = Bc = 3, eps = 1), growing like e^(O(1/eps)) through the RMS norm's worst-case "
               "Lipschitz constant (at eps = 1e-6 nothing quantitative remains): only the exponents are certified, "
               "the constant has no quantitative content; the input is bounded at every draw. No "
               "hypothesis reads the history beyond Adam's step form, so a history may depend on the draw in any way "
               "(`prenorm_adam_trained_alpha_half_sym` needs it invariant under each block's sign flip). " + _SCOPE +
               _HYPS + "Not covered: init laws other than jointly iid Gaussian (e.g. init matrices correlated with "
               "each other or with the input, which can break HORTH), gauges that put the init scale in a multiplier "
               "(`PNBase0` bounds kf^2 and sd^2 separately), the same exclusions as `prenorm_adam_trained_alpha_one`."),
    terms=(),
    lean_identity=(_binders(_GAUSS_HYPS, "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf", laws="")
                   + _GAUSS_CONCL),
)

PRENORM_TRAINED_NONVACUOUS_HISTORY_HALF_GAUSS = Claim(
    name="prenorm_trained_nonvacuous_history_half_gauss",
    bounds=Bounds.UPPER,
    witness=History.DRAW_DEPENDENT,
    used_by=("the satisfiability of `prenorm_adam_trained_alpha_half_gauss`'s hypotheses with a training history that "
             "depends on every block's init draw, on a growing width-and-depth ray, where no block has the sign "
             "symmetry"),
    statement=("The witness of `prenorm_trained_nonvacuous` (alpha = 1/2: branch multiplier N^-1/2, widths and block "
               "count Theta(N), independent standard Gaussian init at the engine's scales, input 1, norm eps 1) trained "
               "by the shipped Adam for t >= 1 steps (any betas 0 <= b1 < 1, 0 < b2 < 1, any epsilon >= 0, any scale c) on a "
               "frozen gradient that DEPENDS ON THE DRAW: gamma(omega), the sum over the blocks of the first entry of "
               "each block's second Gaussian matrix, at every entry of every layer (every layer reads every block's "
               "last matrix, as backpropagation does), with the alpha = 1/2 learning rates c, c N^(-3/2), c N^-1 "
               "(`drawNet`). Every layer's step is nonzero wherever gamma is (for c != 0, N > 0). Adam's executed "
               "direction gamma / (|gamma| + epsilon) is odd in gamma, so for c != 0 NO block has the sign symmetry "
               "(`drawNet_not_bsym`: a flip of block l's last init matrix moves gamma from 1 to -1 at the draw with a "
               "single 1 there, for every l < L, every width N > 0 and every event): neither "
               "`prenorm_adam_trained_alpha_half_sym` nor its argument applies. The base hypotheses `PNBase0` and "
               "`PNIsGauss` hold, the matrices are measurable and the init coordinates have the joint law "
               "`PNJointInitLaw` (independent standard Gaussians, input 1), and the conclusions of "
               "`prenorm_adam_trained_alpha_half_gauss` hold: the alpha = 1/2 exponents bound every tensor and "
               "change, HDEPTH holds, and the event fails with probability at most the union bound. The "
               "history is a function of the draw, not of a loss."),
    terms=(),
    lean_identity=f"""∀ (b1 b2 ε : ℝ), 0 ≤ b1 → b1 < 1 → 0 < b2 → b2 < 1 → 0 ≤ ε → ∀ (t : ℕ), 1 ≤ t → ∀ c : ℝ,
  Rules.TrainedDeep.PNBase0 ({_W}.drawNet b1 b2 ε t c) {_W}.Lb {_W}.A {_W}.r Rules.TrainedDeep.muHalf
      (Rules.PreNorm.depth (-1/2)) ∧
  Rules.TrainedDeep.PNIsGauss ({_W}.drawNet b1 b2 ε t c) {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  Rules.TrainedDeep.PNMeas ({_W}.drawNet b1 b2 ε t c) ∧
  (∀ N, Measurable (Rules.TrainedDeep.initZ {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo N)) ∧
  Rules.TrainedDeep.PNJointInitLaw ({_W}.drawNet b1 b2 ε t c) {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  (c ≠ 0 → ∀ N : ℝ, 0 < N → ∀ ω : {_W}.Om N, {_W}.gDraw N ω ≠ 0 →
    (∀ i j, ({_W}.drawNet b1 b2 ε t c).We.ΔW N ω i j ≠ 0) ∧
    (∀ l i j, (({_W}.drawNet b1 b2 ε t c).Wa l).ΔW N ω i j ≠ 0) ∧
    (∀ l i j, (({_W}.drawNet b1 b2 ε t c).Wb l).ΔW N ω i j ≠ 0) ∧
    ∀ i j, ({_W}.drawNet b1 b2 ε t c).Wo.ΔW N ω i j ≠ 0) ∧
  (c ≠ 0 → ∀ N : ℝ, 0 < N → ∀ E : ∀ N, Set ({_W}.Om N), ∀ l < {_W}.Lb N,
    ¬ Rules.TrainedDeep.BSym ({_W}.drawNet b1 b2 ε t c) E N l) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      (({_W}.drawNet b1 b2 ε t c).q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.valsHalf[i]) ∧
  Rules.TrainedDeep.PNHDepthAdd ({_W}.drawNet b1 b2 ε t c) {_W}.Lb
    (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) ∧
  (∀ N : ℝ, volume (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo N)ᶜ ≤
    ENNReal.ofReal ((9 * Real.exp (-8)) ^ ({_W}.d0 N + {_W}.n N))
      + ({_W}.Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ ({_W}.n N + {_W}.m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ ({_W}.n N + {_W}.d3 N)))""",
)

_POOLED = """∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)),"""

PRENORM_INDEPENDENT_END_COHERENT_OWN = Claim(
    name="prenorm_independent_end_coherent_own",
    conditional_on=(DEPTH_SUM,),
    witness=History.DRAW_DEPENDENT,
    used_by=("No rule reads it: research on the independent end of `depth_law.depth_factors` under Adam. What it "
             "checks of the engine is the evaluation solve.derive_for ends with on the pre-norm stack at "
             "`Assumptions(depth_coherence=Coherence.INDEPENDENT)` (branch multiplier depth^-1/2 derived, hidden lr "
             "depth-free, the final stream's change depth^0), which the Lean model reproduces (`PreNorm.opsInd`, "
             "`sweep_builtin prenorm_stack_ind_adam`): that evaluation is not an upper bound on the model `PNNet` "
             "when the blocks' own changes are coherent"),
    statement=("The independent reading of a depth-free own channel is unsafe when the own changes are coherent. "
               "Model, event and quantities as `prenorm_adam_trained_alpha_half` (`PNNet`; E[1_E ms] on an event E). "
               "The stream's change is s_L - s_0 = k sum_l (prop_l + own_l): prop_l block l's change through its "
               "init maps (HDEPTH's channel), own_l = shared + local + prop_grown, the channels "
               "`rules.depth_coherence` reads with the stated depth coherence. X_own = sum_{l != l'} E[1_E <own_l, "
               "own_l'>/n]. "
               "(1) `half_unstable`: under HDEPTH's additive form `PNHDepthAdd` (k^2 E[1_E ms sum_{l<j} prop_l] <= "
               "R(N) = O(1)), with the two families' entries in L^2 on E, if k^2 X_own is unbounded along the sizes "
               "then no constant bounds E[1_E ms s_L] and E[1_E ms s_0] (from k^2 X_own / 2 - R <= E[1_E ms(s_L - "
               "s_0)], `stream_change_ge`: the Gram identity Q = D + X of claims.EQUICORRELATED_SUM and two "
               "parallelogram steps). The unboundedness of k^2 X_own is the hypothesis; the theorem is one step from "
               "it. (2) `PNHDepth.toAdd`: under a pre-norm each prop change reads a normed vector, ms prop_l <= 36 "
               "gB (gA + tA) whatever the stream's change, so with the layers' gains on E (`Gs`, step and grown gains "
               "O(1)), eps >= 0 and k^2 L = O(1), `PNHDepth` gives `PNHDepthAdd`; the alpha = 1/2 gains "
               "L (sA + tA + sB + tB) = O(1) of `hdepth_of_flow` are not used (they fail for a depth-free step). "
               "(3) The engine's computation: the Lean model's evaluation of the stack at the independent end "
               "(`PreNorm.opsInd`: `Assumptions.depth_coherence` independent, branch multiplier depth^-1/2, the "
               "blocks' steps width^-1) gives every change exponent 0, the final stream's accumulated change "
               "included (entry 7); the differential test checks it equal to solve.derive_for's own. With the default "
               "coherent reading the same scales have no evaluation (`evaluate_ind_aligned_eq`). "
               "(4) A Gaussian member (`Witness.cohNet`, widths and block count ceil(N) + 1): input and embedding 1, "
               "first matrices N^-1/2 Z with Z iid standard Gaussian, second matrices zero at init and stepped once "
               "by -(1/m) 1 tau_l^T, tau_l the indicator of the block's positive preactivations: Adam's first step "
               "(eps = 0, learning rate 1/m) on the rank-one gradient 1 tau_l^T, so `PNBase0` holds with the "
               "independent end's scales (blocks' learning rate width^-1, branch multiplier depth^-1/2). There "
               "prop = 0 and own_l = -(mean relu of block l's preactivation) 1: parallel. The amplitude event (every "
               "block's mean relu above 1/64) fails with probability at most L exp(-m/40) (the lower tail of a mean "
               "relu of m Gaussians, a union bound over the blocks; below 1/4 from N = 12800 on this ray, where "
               "m = L), and for every measurable event E' with P(E'^c) <= 1/4 from N = 12800 on (the whole space "
               "included) the model's stream entry is not bounded by entry 7 of the evaluation: E[1_E' ms s_L] >= "
               "k^2 L (L - 1) / 8192 grows like the depth. "
               "Scope: the model's channel decomposition, not the executed network. The rank-one gradient is data "
               "of the witness (a function of the init draw); no loss or backward pass is formalised, and the "
               "embedding, the first matrices and the readout are not stepped. On the witness's class prop = 0, so "
               "HDEPTH holds with R = 0 and (1)'s HDEPTH hypothesis is exercised by no instance with prop != 0: that "
               "needs HDEPTH for depth-free forcings, which `hdepth_of_flow` does not give. Not covered: the "
               "alpha = 1/2 rule of `prenorm_adam_trained_alpha_half` (own changes depth^-1/2, k^2 X_own bounded), "
               "more than one step, an instance at the operator-norm event `PNEvent`."),
    terms=(),
    lean_identity=f"""({_POOLED}
  (∀ N : ℝ, 1 ≤ N → Rules.TrainedDeep.PoolReg (E N) (Lb N) (M.propFam N)) →
  (∀ N : ℝ, 1 ≤ N → Rules.TrainedDeep.PoolReg (E N) (Lb N) (M.ownFam N)) →
  (∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => Rules.TrainedDeep.ms (n N) (M.ss N ω (Lb N)))) →
  (∀ N : ℝ, 1 ≤ N → Integrable ((E N).indicator fun ω => Rules.TrainedDeep.ms (n N) (M.ss N ω 0))) →
  Rules.TrainedDeep.PNHDepthAdd M Lb E →
  (∀ B : ℝ, ∃ N : ℝ, 1 ≤ N ∧
    B ≤ M.kres N ^ 2 * Rules.TrainedDeep.poolX (E N) (Lb N) (M.ownFam N) (M.ownFam N)) →
  ¬ (∃ C : ℝ, ∀ N : ℝ, 1 ≤ N → Rules.TrainedDeep.EQT E (fun N ω => M.ss N ω (Lb N)) N ≤ C ∧
    Rules.TrainedDeep.EQT E (fun N ω => M.ss N ω 0) N ≤ C)) ∧
({_POOLED}
  ∀ (uS : ℝ) (gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ),
  Rules.TrainedDeep.Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO → uS ≤ 0 → 0 ≤ M.eps →
  Rules.TrainedDeep.UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0 →
  Rules.TrainedDeep.PNHDepth M Lb E → Rules.TrainedDeep.PNHDepthAdd M Lb E) ∧
Rules.EvaluatesTo 1 Rules.PreNorm.opsInd Rules.PreNorm.valsInd ∧
Rules.PreNorm.valsInd[7]? = some (Rules.Exp.one, none, none, some Rules.Exp.one, some Rules.Exp.one) ∧
Rules.TrainedDeep.PNBase0 {_W}.cohNet {_W}.Lb {_W}.A {_W}.r (Rules.PreNorm.width (-1)) (Rules.PreNorm.depth (-1/2)) ∧
(∀ (N : ℝ) (ω : {_W}.Om N) (l : ℕ) (i : Fin ({_W}.n N)) (j : Fin ({_W}.m N)),
  ({_W}.cohNet.Wa l).W0 N j i ω = N ^ (-(1 / 2 : ℝ)) * {_W}.Za l N j i ω ∧ ({_W}.cohNet.Wb l).W0 N i j ω = 0 ∧
    ({_W}.cohNet.Wb l).G N ω i j = 0 ∧
    ({_W}.cohNet.Wb l).ΔW N ω i j = -(1 / ({_W}.m N : ℝ)) * (if 0 < {_W}.cohNet.a N ω l j then 1 else 0)) ∧
(∀ N : ℝ, 1 ≤ N → (volume : Measure ({_W}.Om N)).real ({_W}.cohEvent N)ᶜ
  ≤ ({_W}.Lb N : ℝ) * Real.exp (-(({_W}.m N : ℝ) / 40))) ∧
(∀ E' : ∀ N, Set ({_W}.Om N), (∀ N, MeasurableSet (E' N)) →
  (∀ N : ℝ, 12800 ≤ N → (volume : Measure ({_W}.Om N)).real (E' N)ᶜ ≤ 1 / 4) →
  ∃ v, Rules.PreNorm.valsInd[7]? = some v ∧ ¬ (Rules.ChangeR {_W}.A {_W}.r ({_W}.cohNet.q E' {_W}.Lb 7) v))""",
)


CLAIMS: tuple[Claim, ...] = (PRENORM_PROP_ALPHA, PRENORM_ADAM_TRAINED_ALPHA_ONE, PRENORM_ADAM_TRAINED_ALPHA_HALF,
                             PRENORM_STREAM_UNIFORM_ALPHA_ONE, PRENORM_STREAM_UNIFORM_ALPHA_HALF,
                             PRENORM_TRAINED_NONVACUOUS, PRENORM_TRAINED_NONVACUOUS_HISTORY,
                             PRENORM_HDEPTH_FROM_SYMMETRY, PRENORM_ADAM_TRAINED_ALPHA_HALF_SYM,
                             PRENORM_TRAINED_NONVACUOUS_HISTORY_HALF, PRENORM_ADAM_TRAINED_ALPHA_HALF_GAUSS,
                             PRENORM_TRAINED_NONVACUOUS_HISTORY_HALF_GAUSS,
                             PRENORM_INDEPENDENT_END_COHERENT_OWN)

__all__ = claim_exports(globals())
