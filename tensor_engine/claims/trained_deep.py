"""Rule-level soundness for TRAINED residual / norm / pre-norm networks (no gradient independence), depth growing.

Lean: statements generated into `formal/TensorEngine/Generated/TrainedDeep.lean`; proofs in
`formal/TensorEngine/Proofs/TrainedDeep.lean` (lemmas under `formal/TensorEngine/Proofs/TrainedDeep/`, namespace
`TensorEngine.Rules.TrainedDeep`). Formalization round 5.

Round 4's trained theorems (`trained_rules`) cover a fixed-depth MLP. Here the network is the PRE-NORM residual relu-MLP
stack of `tensor_engine/model_zoo/models.py: prenorm_mlp_stack` (a dense input -> W_e -> stream -> [RMS norm -> W_a -> relu -> W_b] added to
the stream over L = N^depth blocks with the branch multiplier depth^-alpha -> final RMS norm -> W_out) with DEPTH as a
growing axis, trained by Adam for any training history, with no gradient independence and no assumed actions. The
engine's rules for it (`Rules/PreNormStack.lean`, equal to `solve.derive_for`'s own evaluation: differential test
`sweep_builtin prenorm_stack_adam` / `prenorm_stack_half_adam`) are the kernel-computed lists `PreNorm.vals` (alpha = 1,
derived) and `PreNorm.valsHalf` (alpha = 1/2, imposed: Depth-muP / Complete(d)P).

The residual's PROPAGATED change follows the stated coherence policy in `rules.depth_coherence`: independent when the
structural selector says untied and aligned when it says tied. `prenorm_prop_alpha` holds the forward inputs fixed and
checks the residual delta directly: at alpha = 1/2 the two readings give depth^0 and depth^1/2 respectively. It does not
derive either coherence law.
"""
from __future__ import annotations

from .core import Claim, claim_exports  # noqa: F401

AREA = "TrainedDeep"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.HasLaw", "TensorEngine.Proofs.TrainedDeep.Model",
                                 "TensorEngine.Proofs.TrainedDeep.Witness6",
                                 "TensorEngine.Proofs.TrainedDeep.StreamProp")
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
    # round 6
    "Rules.TrainedDeep.integral_ind_odd", "Rules.TrainedDeep.BSymAt.state", "Rules.TrainedDeep.BSymAt.dbW_fix",
    "Rules.TrainedDeep.BSymAt.dbW_flip", "Rules.TrainedDeep.BSymAt.dbG_fix", "Rules.TrainedDeep.BSymAt.b_flip",
    "Rules.TrainedDeep.horth_of_sym", "Rules.TrainedDeep.E_ms_Sw", "Rules.TrainedDeep.agg_bound_at",
    "Rules.TrainedDeep.stream_half_sym", "Rules.TrainedDeep.prenorm_trained_half_sym",
    "Rules.TrainedDeep.prenorm_trained_half_sym_natural", "Rules.TrainedDeep.PNNet.db_prop",
    "Rules.TrainedDeep.Witness.wnet_bsym", "Rules.TrainedDeep.Witness.hist_adamHalf",
    "Rules.TrainedDeep.Witness.histHalf_nonzero", "Rules.TrainedDeep.Witness.witness_half_hist",
    "Rules.TrainedDeep.PNNet.db_two",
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
    "the scaling axes (rates r >= 0) for the exponent e the kernel computes. ")

_SCOPE = (
    "SCOPE of the bounded quantities: the Lean MODEL's channel decomposition at the hybrid base point (as in "
    "`trained_rules`: for a linear layer shared k dW x + k dW dx_S + k G dx_S, local k W0 dx_L + k G dx_L + k W0 dx_S, "
    "prop k W0 dx_P + k W0 dx_PG, prop_grown k G dx_P + k G dx_PG; the RMS norm's and relu's executed changes per "
    "channel), NOT the executed activations of the trained network; the second-order terms the decomposition drops are "
    "not bounded. The stream tensors (q 2, the stream x_l; q 7, the final stream x_L) carry their whole change in "
    "prop_grown, so their shared, local and prop entries are ZERO and met trivially: these theorems certify nothing "
    "for the engine's exponents there, in particular not the stream's prop exponent (depth^-1/2 at alpha = 1: the "
    "stream's change through the blocks' init maps, which the engine reads independently over depth). That part, "
    "s^P_j = k sum_{l<j} db_l,P, is bounded separately, under the blocks' sign symmetry at alpha = 1, by "
    "`prenorm_stream_init_part_one`; without the symmetry the blocks' parts may add coherently and no theorem here "
    "certifies the depth^-1/2 reading. They are truncated to the "
    "operator-norm event E of all 2L + 2 init matrices (`PNEvent`; equivalently P(E) times the conditional "
    "expectation), so they bound E[1_E ms(change)] <= E[ms(change of the truncated network)], not the unconditional "
    "E[ms]; E fails with probability at most the union bound (9 e^-8)^(d0 + n) + 2 L (9 e^-8)^(n + m) + "
    "(9 e^-8)^(n + d3) for Gaussian init. ")

_HYPS = (
    "Base hypotheses `PNBase0`: the sizes are positive for ALL N and Theta bounds c1 N^e <= size <= c2 N^e on "
    "N >= 1 (`SizeTheta`: input d0 and output d3 of order 1, widths n, m of order width, the block count L of order "
    "depth); every block has the same multiplier and init scale (kf, sd); kf^2 and sd^2 have the engine's scales (init "
    "W_e 1, W_a / W_b width^-1/2, W_out width^-1, multipliers of scale 1, branch multiplier^2 of scale depth^-2 "
    "(alpha = 1) or depth^-1 (alpha = 1/2)); the norms' epsilon is a positive constant (the RMS norm is Lipschitz "
    "with constant 2/sqrt(eps), so the constants carry 1/eps); the input has bounded mean square; EVERY layer's step "
    "and grown part are the shipped Adam's executed directions `adamDir` of ARBITRARY gradient sequences "
    "(`PNAdam`: one configuration, learning rates eta_s of each group bounded by eta_max with eta_max^2 of the "
    "engine's scales: embedding 1, blocks width^-1 (alpha = 1) or depth^-1 width^-1 (alpha = 1/2), readout width^-1; "
    "deterministic in the width; not required to be gradients of anything, any number t >= 1 of steps; epsilon >= 0 "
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


def _binders(extra_hyp: str, kexp: str, mu: str) -> str:
    return f"""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (Lb : ℝ → ℕ),
  Rules.TrainedDeep.PNBase0 M Lb A r {mu} {kexp} →
  ∀ (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ) (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ)
    (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ) (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ),
  Rules.TrainedDeep.PNIsGauss M Lb Ze Za Zb Zo →{extra_hyp}
  (∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2)) →
  (∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1)) →
  (∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2)) →
  (∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1)) →
  (∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2)) →
  (∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2)) →
  (∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) →"""


_MEAS_HYPS = """
  (∀ N i j, Measurable (Ze N i j)) → (∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j)) →
  (∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) → (∀ N i j, Measurable (Zo N i j)) →"""

_UNION = """(∀ N : ℝ, volume (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo N)ᶜ ≤
    ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N)))"""

_ONE_CONCL = f"""
  (∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR A r (M.q (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) Lb i) Rules.PreNorm.vals[i]) ∧
  {_UNION}"""

_HALF_CONCL = f"""
  (∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR A r (M.q (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) Lb i) Rules.PreNorm.valsHalf[i]) ∧
  {_UNION}"""

PRENORM_PROP_ALPHA = Claim(
    name="prenorm_prop_alpha",
    used_by=("executable parity of the engine's stated conditional propagated-change policy in "
             "`rules._residual_delta`"),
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
    used_by=("solve.evaluate on the derived pre-norm residual stack with Adam at alpha = 1 (`PreNorm.vals`; the "
             "residual, RMS norm, linear and relu rules on a TRAINED stack with depth growing): no gradient "
             "independence, no assumed actions, NO orthogonality hypothesis on the trained network"),
    statement=("alpha = 1, TRAINED by Adam. " + _SEMANTICS + _GAUSS +
               "Statement: for ANY network of the shape (any random gradients and training history inside Adam's step "
               "form) satisfying the base hypotheses `PNBase0` with the engine's alpha = 1 scales (blocks' learning "
               "rate width^-1, branch multiplier depth^-1), every tensor's and channel change's truncated expected "
               "mean square (x, W_e, stream, norm, W_a, relu, W_b, residual, final norm, W_out; forward and the four "
               "channels, the representative block the average over the blocks) is at most a constant times "
               "N^(2 e) for the exponent e of `PreNorm.vals`, and E fails with probability at most the union bound. "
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
    used_by=("solve.evaluate on the pre-norm residual stack with Adam at alpha = 1/2 (`PreNorm.valsHalf`, imposed "
             "Depth-muP: `init_independent_of=('depth',)`): the residual rules' INCOHERENT propagated-change reading "
             "over depth, on a trained stack, under exactly the one extra hypothesis it needs"),
    statement=("alpha = 1/2, TRAINED by Adam, under the depth-sum hypothesis. " + _SEMANTICS + _GAUSS +
               "Statement: as `prenorm_adam_trained_alpha_one` with the engine's alpha = 1/2 scales (blocks' learning "
               "rate depth^-1/2 width^-1 = `muHalf`, branch multiplier depth^-1/2), for networks that satisfy, on the "
               "event E, `PNHalf0`: (a) the matrices and the input are measurable, (b) HORTH (a base-point / "
               "initialisation hypothesis): E[1_E <x_l, b_l>/n] = 0 for every block, the block's branch is "
               "orthogonal to the stream it is added to (true at initialisation: the sign symmetry of the block's "
               "last Gaussian matrix, `Witness.wnet_horth`), and (c) HDEPTH (the one hypothesis on the TRAINED "
               "network): there is kappa >= 0 with E[1_E ms(sum_{l<j} dB_l,P)] <= kappa sum_{l<j} E[1_E ms dB_l,P] for "
               "every j <= L, N >= 1, where dB_l,P = k_B W0_B,l (dh_l,P + dh_l,PG) is block l's change in the prop "
               "channel (through its INIT maps): the aggregate cross terms of different blocks' prop changes are at "
               "most (kappa - 1) times their diagonal (kappa = 1: orthogonal; kappa = 1 + rho L: equicorrelation "
               "rho = O(1/L)). This is exactly what the engine's alpha = 1/2 rules read (the independent sum over "
               "depth of the prop channel, `prenorm_prop_alpha`; the prop_grown channel, through the grown parts, is "
               "read coherently and summed coherently in the proof, costing L tB = O(1)) and is not implied by the "
               "other hypotheses: without it only the coherent bound holds, whose Gronwall factor "
               "exp(O(k^2 L^2 G_P)) = exp(O(L)) is not uniform in depth. With it the expected change recursion "
               "a_j <= A0 + 8 k^2 (kappa G_P + L G_G) sum_{l<j} a_l (G_P, G_G the per-block gains of the prop and "
               "prop_grown changes) closes with k^2 L = O(1) and L G_G = O(1), and "
               "HORTH gives the base-point stream E ms x_(l+1) = E ms x_l + k^2 E ms b_l, so every bound holds with "
               "the exponents of `PreNorm.valsHalf`: the blocks' own (shared, local) changes depth^-1/2 and the "
               "propagated changes and the stream's change Theta(1). Measured on small trained stacks "
               "(tests/test_claims_trained_deep.py): the aggregate cross terms of the prop changes are near 0 "
               "for independently initialised blocks and of order L for blocks that share their matrices, so HDEPTH "
               "holds with small kappa for the former and fails (kappa ~ L) for the latter. " + _SCOPE + _HYPS +
               "Not covered: networks violating HDEPTH, that HDEPTH holds for a given training run (it is a "
               "hypothesis, not derived), the same exclusions as `prenorm_adam_trained_alpha_one`."),
    terms=(),
    lean_identity=(_binders(" Rules.TrainedDeep.PNHalf0 M Lb (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) →" + _MEAS_HYPS,
                            "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf") + _HALF_CONCL),
)

_UNIFORM_CONCL = """
  ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N,
    Rules.TrainedDeep.EQT (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) (fun N ω => M.xs N ω l) N ≤ C ∧
    Rules.TrainedDeep.EQT (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) (fun N ω => M.ss N ω l) N ≤ C"""

_UNIFORM_TEXT = (
    "The RESIDUAL STREAM alone, uniformly over depth (a corollary of the stream controls inside "
    "`{main}`; the model's representative block reads the stream's quantities as averages over the blocks, this "
    "gives them at EVERY block index): there is C >= 0 such that for all N >= 1 and every block index l <= L(N) the "
    "truncated expected mean squares of the base-point stream x_l and of its accumulated change s_l (the total "
    "change of the stream before block l, carried in the prop_grown channel) are both at most C: the stream's forward "
    "scale and accumulated change stay Theta(1) through the whole depth, not only on average. Same hypotheses and "
    "scope as `{main}`{extra}. The RMS norms' quantities (the norm tensors of `PreNorm.vals`, forward <= 1, "
    "prop_grown change <= (4/eps) times the stream's change) are the corresponding entries of `{main}`'s conclusion. "
    "Not covered: the lower bound (the stream's scale attaining Theta(1)), the same exclusions as `{main}`.")

PRENORM_STREAM_UNIFORM_ALPHA_ONE = Claim(
    name="prenorm_stream_uniform_alpha_one",
    used_by=("`rules.residual` / the stream loop of `solve.evaluate` on the pre-norm stack at alpha = 1: the stream's "
             "scale and accumulated change Theta(1) at every depth (the stream is stable), trained, no orthogonality"),
    statement=_UNIFORM_TEXT.format(main="prenorm_adam_trained_alpha_one", extra=""),
    terms=(),
    lean_identity=_binders("", "(Rules.PreNorm.depth (-1))", "(Rules.PreNorm.width (-1))") + _UNIFORM_CONCL,
)

PRENORM_STREAM_UNIFORM_ALPHA_HALF = Claim(
    name="prenorm_stream_uniform_alpha_half",
    used_by=("`rules.residual` / the stream loop of `solve.evaluate` on the pre-norm stack at alpha = 1/2: the "
             "stream's scale and accumulated change Theta(1) at every depth, trained, under the depth-sum "
             "hypothesis"),
    statement=_UNIFORM_TEXT.format(main="prenorm_adam_trained_alpha_half",
                                   extra=" (including `PNHalf0`: measurability, HORTH, HDEPTH)"),
    terms=(),
    lean_identity=(_binders(" Rules.TrainedDeep.PNHalf0 M Lb (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) →" + _MEAS_HYPS,
                            "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf") + _UNIFORM_CONCL),
)

_W = "Rules.TrainedDeep.Witness"

PRENORM_TRAINED_NONVACUOUS = Claim(
    name="prenorm_trained_nonvacuous",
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
               "N^(-1/2) (alpha = 1/2). The training history is TRIVIAL (every grown part and step is zero, which "
               "is Adam's step form with learning rate 0): the hypotheses involve no other degeneracy. All "
               "hypotheses hold: `PNBase0` for both alphas (sizes, scales, `PNAdam`, the readout's forward claim "
               "with the moment fields from the Gaussian law and row independence from the independence of disjoint "
               "coordinate sets, the stream depending on no readout coordinate), `PNIsGauss`, measurability, "
               "independence and law of the Z's, and for alpha = 1/2 `PNHalf0`: HORTH by the measure-preserving sign "
               "flip of block l's second matrix (fixes the event and the stream, negates the branch) and HDEPTH "
               "(kappa = 1; with the zero history every propagated change is 0 by the pointwise Gronwall bound with "
               "zero step gains). The conclusions (the engine's exponents bound every tensor and change; "
               "probability of the event) therefore hold for it. This shows the hypotheses are jointly satisfiable "
               "on a growing width-and-depth ray with Gaussian init; it does not show that nontrivial training "
               "histories satisfy them (`PNAdam` is satisfiable by every Adam trajectory by the theorem's own form; "
               "for alpha = 1/2 HDEPTH is what a nonzero history must supply)."),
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
  (∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r
      ({_W}.net1.q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.vals[i]) ∧
  (∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      ({_W}.netH.q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.valsHalf[i])""",
)

PRENORM_TRAINED_NONVACUOUS_HISTORY = Claim(
    name="prenorm_trained_nonvacuous_history",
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
               "claim, sizes, scales) and so do the conclusions of `prenorm_adam_trained_alpha_one` (the engine's "
               "exponents bound every tensor and change; probability of the event). The history is DETERMINISTIC "
               "(it does not depend on the init weights or on a loss), which is all the alpha = 1 hypotheses need: "
               "they involve no integrability, and the readout's row stays independent of the stream. It does not "
               "show that trajectories whose gradients depend on the readout's init satisfy the readout's "
               "independence hypothesis (it fails for them), nor alpha = 1/2 with a nonzero history (the "
               "depth-sum hypothesis HDEPTH is then not verified)."),
    terms=(),
    lean_identity=f"""∀ (b1 b2 ε : ℝ), 0 ≤ b1 → b1 < 1 → 0 < b2 → b2 < 1 → 0 ≤ ε → ∀ (t : ℕ), 1 ≤ t → ∀ c : ℝ,
  Rules.TrainedDeep.PNBase0 ({_W}.histNet b1 b2 ε t c) {_W}.Lb {_W}.A {_W}.r (Rules.PreNorm.width (-1))
      (Rules.PreNorm.depth (-1)) ∧
  (c ≠ 0 → ∀ N : ℝ, 0 < N →
    ({_W}.Hist.adam b1 b2 ε t c).stE N ≠ 0 ∧ ({_W}.Hist.adam b1 b2 ε t c).stA N ≠ 0 ∧
    ({_W}.Hist.adam b1 b2 ε t c).stB N ≠ 0 ∧ ({_W}.Hist.adam b1 b2 ε t c).stO N ≠ 0 ∧
    (2 ≤ t → ({_W}.Hist.adam b1 b2 ε t c).grE N ≠ 0 ∧ ({_W}.Hist.adam b1 b2 ε t c).grA N ≠ 0 ∧
      ({_W}.Hist.adam b1 b2 ε t c).grB N ≠ 0 ∧ ({_W}.Hist.adam b1 b2 ε t c).grO N ≠ 0)) ∧
  (∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r
      (({_W}.histNet b1 b2 ε t c).q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.vals[i])""",
)

_SYM_MEAS = """ Rules.TrainedDeep.PNMeas M →
  (∀ N, ∀ l < Lb N, Rules.TrainedDeep.BSym M (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) N l) →""" + _MEAS_HYPS

PRENORM_HDEPTH_FROM_SYMMETRY = Claim(
    name="prenorm_hdepth_from_symmetry",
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
        "`PNNet.db_two`). (3) the depth-sum bound "
        "`stream_half_sym`'s recursion uses (`agg_bound_at`): on the "
        "operator-norm event, with the layers' gains (gA, tA; gB, tB) of the blocks, E[1_E ms(Σ_(l<j) (db_l,P + db_l,PG))] "
        "<= GP Σ_(l<j) E[1_E ms s_l], GP = 2 (gB + L tB) 2 3 (gA + tA) (4/eps): the init matrices' parts add in quadrature (bound "
        "gB per block) and the grown parts (bounded entries, gain tB = O(1/L) at alpha = 1/2) coherently (Cauchy–Schwarz, "
        "costing L tB = O(1)). Not a hypothesis on the trained network: the symmetry holds for every history invariant under "
        "the sign flip of each block's last init matrix, in particular every history independent of the init matrices "
        "(deterministic histories, e.g. frozen-gradient Adam: `prenorm_trained_nonvacuous_history_half`). It does NOT hold for "
        "the histories of real training, whose gradients depend on W_B,l through the backward pass: there HDEPTH remains "
        "a hypothesis, supported only by the measured cross terms ~ 0 (tests/test_claims_trained_deep.py) and by the heuristic "
        "that the adversary controlling the propagated change through bounded-entry steps can align at most an O(1/L) "
        "fraction of the stream change per block (measured, tests/test_claims_trained_deep_sym.py: an ADAPTIVE Adam-form history whose grown parts are sign patterns aligned "
        "with the blocks' init matrices raises the aggregate / diagonal ratio of the prop changes from 1.05-1.15 to "
        "1.1-1.25 "
        "at alpha = 1/2 but it does not grow with L up to 32; no counterexample was found and none is proved, so the symmetry is "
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
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (E : ∀ N, Set (Ω N)),
  Rules.TrainedDeep.PNMeas M → (∀ N, MeasurableSet (E N)) → 0 < M.eps → ∀ (N : ℝ) (L : ℕ),
    (∀ l < L, Rules.TrainedDeep.BSym M E N l) → ∀ (gA sA tA gB sB tB Bs : ℝ),
    (∀ ω ∈ E N, ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) → 0 ≤ gA → 0 ≤ tA → 0 ≤ gB → 0 ≤ tB → 0 ≤ Bs →
    (∀ ω ∈ E N, ∀ l ≤ L, Rules.TrainedDeep.ms (n N) (M.ss N ω l) ≤ Bs) →
    (∀ l ≤ L, Integrable ((E N).indicator fun ω => Rules.TrainedDeep.ms (n N) (M.ss N ω l))) →
    ∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => Rules.TrainedDeep.ms (n N) (fun i => ∑ l ∈ Finset.range j, Rules.TrainedDeep.propSum (M.db N ω l) i)) ω
      ≤ 2 * (gB + L * tB) * (2 * (3 * (gA + tA) * (4 / M.eps))) *
        ∑ l ∈ Finset.range j, ∫ ω, (E N).indicator (fun ω => Rules.TrainedDeep.ms (n N) (M.ss N ω l)) ω)
""",
)

PRENORM_ADAM_TRAINED_ALPHA_HALF_SYM = Claim(
    name="prenorm_adam_trained_alpha_half_sym",
    used_by=("solve.evaluate on the pre-norm residual stack with Adam at alpha = 1/2 (`PreNorm.valsHalf`, imposed Depth-muP: "
             "`init_independent_of=('depth',)`): the incoherent propagated-change reading over depth, on a trained stack, "
             "with HDEPTH and HORTH DERIVED from the sign symmetry instead of assumed"),
    statement=("alpha = 1/2, TRAINED by Adam, Gaussian init, sign-symmetric history. " + _SEMANTICS + _GAUSS +
               "Statement: as `prenorm_adam_trained_alpha_half`, with the hypotheses HORTH and HDEPTH (`PNHalf0`) replaced by (a) the "
               "measurability of the matrices and input (`PNMeas`) and (b) the sign symmetry of every block's second init matrix "
               "at every width (`BSym`, see `prenorm_hdepth_from_symmetry`: a measure-preserving flip fixing the event, the "
               "input, every step and grown part and every other matrix and negating W0_B,l). Conclusion: every tensor's and "
               "channel change's truncated expected mean square is at most a constant times N^(2 e) for the exponent e of "
               "`PreNorm.valsHalf` (the blocks' own changes depth^-1/2, the propagated change and the stream's change "
               "Theta(1)), and E fails with probability at most the union bound. Proof: `stream_half_sym` is the proof of "
               "`prenorm_adam_trained_alpha_half` with its depth-sum step replaced by `agg_bound_at`. THIS IS NOT A THEOREM "
               "ABOUT REAL TRAINING: the symmetry holds for histories independent of the blocks' last init matrices "
               "(deterministic histories), not for gradient-based ones, where HDEPTH of `prenorm_adam_trained_alpha_half` stays a "
               "hypothesis. What it does show: HDEPTH is not an independent assumption about the training dynamics but the "
               "statement that the history does not correlate with the blocks' last init matrices, and it is true with kappa = O(1) "
               "(here GP = O(1)) whenever that holds. " + _SCOPE + _HYPS +
               "Not covered: adaptive histories, attention, Muon (see `trained_stack`), the same exclusions as "
               "`prenorm_adam_trained_alpha_one`."),
    terms=(),
    lean_identity=_binders(_SYM_MEAS, "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf") + _HALF_CONCL,
)

PRENORM_STREAM_INIT_PART_ONE = Claim(
    name="prenorm_stream_init_part_one",
    used_by=("solve.evaluate on the derived pre-norm residual stack with Adam at alpha = 1 (`PreNorm.vals`): the "
             "stream's prop exponent depth^-1/2, the blocks' init-map changes summed independently over depth "
             "(`rules.depth_coherence`), which the trained theorems' decomposition leaves at zero"),
    statement=("alpha = 1, TRAINED by Adam, Gaussian init, sign-symmetric history. " + _SEMANTICS +
               "The stream's change through the blocks' INIT maps before block j is s^P_j = k sum_{l<j} db_l,P "
               "(`PNNet.ssP`; db_l,P = k_B W0_B,l (dh_l,P + dh_l,PG), block l's prop change, `PNNet.db_two`; the "
               "embedding's change has no such part). Statement: for every network satisfying `PNBase0` with the "
               "engine's alpha = 1 scales (as `prenorm_adam_trained_alpha_one`), Gaussian init (`PNIsGauss`, "
               "measurable Z's), measurable matrices (`PNMeas`) and the sign symmetry of every block's second init "
               "matrix (`BSym`, see `prenorm_hdepth_from_symmetry`), there is B with B(N) <= C N^(2 val depth^-1/2) "
               "and E[1_E ms s^P_j] <= B(N) for every j <= L and N >= 1: the engine's prop exponent of the stream. "
               "Proof: the symmetry makes the blocks' parts orthogonal (`E_ms_Sw`), each is at most gB Gc times the "
               "stream change it reads, whose truncated expectation the stream control of `stream_one` bounds, so "
               "E[1_E ms s^P_j] <= k^2 L gB Gc S with k^2 L = depth^-1. Not covered: histories without the "
               "symmetry (gradient-based training, as for `prenorm_adam_trained_alpha_half_sym`): there the parts "
               "may add coherently, k^2 L^2 = O(1), and the depth^-1/2 reading is the engine's stated independence "
               "assumption (`DEPTH_COHERENCE`), not a theorem; alpha = 1/2. " + _SCOPE),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (Lb : ℝ → ℕ),
  Rules.TrainedDeep.PNBase0 M Lb A r (Rules.PreNorm.width (-1)) (Rules.PreNorm.depth (-1)) →
  ∀ (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ) (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ)
    (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ) (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ),
  Rules.TrainedDeep.PNIsGauss M Lb Ze Za Zb Zo →""" + _SYM_MEAS + """
  ∃ B : ℝ → ℝ, Rules.Upper A r B (Rules.PreNorm.depth (-1/2)) ∧
    ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      Rules.TrainedDeep.EQT (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) (fun N ω => M.ssP N ω j) N ≤ B N""",
)

PRENORM_TRAINED_NONVACUOUS_HISTORY_HALF = Claim(
    name="prenorm_trained_nonvacuous_history_half",
    used_by=("the satisfiability of `prenorm_adam_trained_alpha_half_sym`'s hypotheses with a NONZERO training history on a "
             "growing width-and-depth ray (alpha = 1/2), HDEPTH and HORTH derived"),
    statement=("The witness of `prenorm_trained_nonvacuous` (alpha = 1/2: branch multiplier N^-1/2, widths and block count Theta(N), "
               "independent standard Gaussian init at the engine's scales, input 1, norm eps 1) with a NONZERO training "
               "history: every layer is trained by the shipped Adam for t >= 1 steps (any betas 0 <= b1 < 1, 0 < b2 < 1, any "
               "epsilon >= 0, any scale c) on a FROZEN gradient (constant 1; Adam's executed direction is 1/(1 + epsilon)) "
               "with the engine's alpha = 1/2 learning-rate scales eta = c (embedding), c N^(-3/2) = c depth^-1/2 width^-1 "
               "(blocks), c N^-1 (readout) (`Hist.adamHalf`). For c ≠ 0 every step is nonzero at every width and, for t >= 2, "
               "every grown part. The base hypotheses `PNBase0` hold, every block's second matrix has the sign symmetry "
               "(`wnet_bsym`: the flip of the witness's product Gaussian space, valid for ANY draw-independent history), "
               "and the conclusions of `prenorm_adam_trained_alpha_half_sym` hold: the alpha = 1/2 exponents bound every "
               "tensor and change, with HDEPTH and HORTH derived rather than assumed. The history is DETERMINISTIC (it does "
               "not depend on the init weights or on a loss); it does not show that gradient-based histories satisfy "
               "the symmetry (they do not)."),
    terms=(),
    lean_identity=f"""∀ (b1 b2 ε : ℝ), 0 ≤ b1 → b1 < 1 → 0 < b2 → b2 < 1 → 0 ≤ ε → ∀ (t : ℕ), 1 ≤ t → ∀ c : ℝ,
  Rules.TrainedDeep.PNBase0 ({_W}.histNetH b1 b2 ε t c) {_W}.Lb {_W}.A {_W}.r Rules.TrainedDeep.muHalf
      (Rules.PreNorm.depth (-1/2)) ∧
  (c ≠ 0 → ∀ N : ℝ, 0 < N →
    ({_W}.Hist.adamHalf b1 b2 ε t c).stE N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).stA N ≠ 0 ∧
    ({_W}.Hist.adamHalf b1 b2 ε t c).stB N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).stO N ≠ 0 ∧
    (2 ≤ t → ({_W}.Hist.adamHalf b1 b2 ε t c).grE N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).grA N ≠ 0 ∧
      ({_W}.Hist.adamHalf b1 b2 ε t c).grB N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).grO N ≠ 0)) ∧
  (∀ N : ℝ, ∀ l < {_W}.Lb N, Rules.TrainedDeep.BSym ({_W}.histNetH b1 b2 ε t c)
      (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) N l) ∧
  (∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      (({_W}.histNetH b1 b2 ε t c).q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.valsHalf[i])""",
)

CLAIMS: tuple[Claim, ...] = (PRENORM_PROP_ALPHA, PRENORM_ADAM_TRAINED_ALPHA_ONE, PRENORM_ADAM_TRAINED_ALPHA_HALF,
                             PRENORM_STREAM_UNIFORM_ALPHA_ONE, PRENORM_STREAM_UNIFORM_ALPHA_HALF,
                             PRENORM_TRAINED_NONVACUOUS, PRENORM_TRAINED_NONVACUOUS_HISTORY,
                             PRENORM_HDEPTH_FROM_SYMMETRY, PRENORM_ADAM_TRAINED_ALPHA_HALF_SYM,
                             PRENORM_STREAM_INIT_PART_ONE, PRENORM_TRAINED_NONVACUOUS_HISTORY_HALF)

__all__ = claim_exports(globals())
