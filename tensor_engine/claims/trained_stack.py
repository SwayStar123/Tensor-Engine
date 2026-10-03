"""The trained pre-norm stack under Muon (T1 part C): the optimizer enters the stack theorems only through the layers' gains.

Lean: statements generated into `formal/TensorEngine/Generated/TrainedStack.lean`; proofs in
`formal/TensorEngine/Proofs/TrainedStack.lean` (lemmas under `formal/TensorEngine/Proofs/TrainedStack/`, namespace
`TensorEngine.Rules.TrainedDeep`, imported from `TrainedDeep`).

`trained_deep` proves the stack theorems for any Adam history; its proofs read the optimizer only through (a) the
operator-norm gains of each layer's init matrix, step and grown part on arbitrary vectors (`Gs`) and (b) the Adam-only
bounded-entry bound that supplies the gains of the step and grown part. For Muon, whose executed step is
-eta * orthogonalise(d) for ANY matrix d (`Ops.orthogonalise`, operator norm at most 1.21, `muonStep_opBound`), (b) is replaced
by the flat operator-norm gain k^2 (1.21 eta)^2 fan_in / fan_out, and the same proofs apply. The engine's exponents for the
stack are the same as under Adam (`PreNorm.vals` / `valsHalf`; `tests/test_claims_trained_stack.py` evaluates the engine's
own derivation for Muon).

NOT covered, and not claimed anywhere in this area: learned norm gains (a per-channel gain vector in the RMS norm: needs a
new network model, `PNNetG`), the attention sublayer inside the stack (needs sequence positions and the block's Lipschitz
bound of `trained_attention`), mixed optimizers (one Muon group and one Adam group). The Lean theorems are about the
pre-norm relu-MLP stack with Muon on every matrix.
"""
from __future__ import annotations

from .core import Claim  # noqa: F401
from .trained_deep import _GAUSS, _MEAS_HYPS, _ONE_CONCL, _HALF_CONCL, _SCOPE, _SEMANTICS

AREA = "TrainedStack"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.TrainedStack.Witness",)
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rules.TrainedDeep.muonStep_opBound", "Rules.TrainedDeep.ms_linear_le_of_actOpBound", "Rules.TrainedDeep.gains_of_opb",
    "Rules.TrainedDeep.gs_of_muon", "Rules.TrainedDeep.core_bounds_c", "Rules.TrainedDeep.stream_one_c",
    "Rules.TrainedDeep.stream_half_sym_c", "Rules.TrainedDeep.prenorm_trained_one_muon",
    "Rules.TrainedDeep.prenorm_trained_half_muon_sym", "Rules.TrainedDeep.prenorm_trained_one_muon_natural",
    "Rules.TrainedDeep.prenorm_trained_half_muon_sym_natural", "Rules.TrainedDeep.Witness.muon_zero",
    "Rules.TrainedDeep.Witness.witness_one_muon", "Rules.TrainedDeep.Witness.witness_half_muon",
)

_MUON = (
    "MUON HISTORY (`PNMuon`): every layer (embedding, each block's two matrices, readout) is stepped for t >= 1 steps by "
    "Muon's executed direction: the step at count t is -eta_t * Ops.orthogonalise(d_t) and the grown part the sum of the "
    "earlier steps, for ARBITRARY matrices d_s (in the optimizer the Nesterov combination of gradient and momentum; here "
    "any matrix, any dependence on the draw), arbitrary numbers of Newton-Schulz iterations and epsilon >= 0, with the learning "
    "rates bounded by m_group and the FLAT GAINS k^2 (1.21 m)^2 fan_in / fan_out of the groups of the engine's scales "
    "(embedding 1, blocks width^0 at alpha = 1 and depth^-1 at alpha = 1/2 (squared-gain exponent 2 val depth^(-1/2)), readout 1). "
    "Only the operator norm of Muon's direction is used (at most 1.21 for every input, kernel-checked in "
    "`UpdateActions`): no orthogonality of the direction, no bounded entries. ")

_BINDERS = """∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (Lb : ℝ → ℕ),
  Rules.TrainedDeep.PNCore0 M Lb A r {kexp} →
  Rules.TrainedDeep.PNMuon M A r ({us}) →
  ∀ (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ) (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ)
    (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ) (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ),
  Rules.TrainedDeep.PNIsGauss M Lb Ze Za Zb Zo →{extra}
  (∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2)) →
  (∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1)) →
  (∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2)) →
  (∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1)) →
  (∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2)) →
  (∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2)) →
  (∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) →"""

_SYM_EXTRA = """ Rules.TrainedDeep.PNMeas M →
  (∀ N, ∀ l < Lb N, Rules.TrainedDeep.BSym M (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) N l) →""" + _MEAS_HYPS

_W = "Rules.TrainedDeep.Witness"

MUON_STEP_OPBOUND = Claim(
    name="muon_step_opbound",
    used_by=("the update response of the Muon / orthogonalised transform on a layer whose step is a learning rate times "
             "`Ops.orthogonalise` of any matrix (`UpdateActions`): the step and the grown part act on arbitrary vectors with "
             "the flat operator-norm gain"),
    statement=("For a layer whose step at count t >= 1 is -eta_t * Ops.orthogonalise ks eps (d_t) and whose grown part is the "
               "sum of the earlier steps, for ANY matrices d_s (any draw dependence), |eta_s| <= m for 1 <= s <= t and any "
               "ks, eps >= 0: for every draw the step has squared operator norm at most (1.21 m)^2 and the grown part at "
               "most max(1, t - 1)^2 (1.21 m)^2. (1.21 is the kernel-checked bound on the executed Newton-Schulz output's "
               "operator norm, `UpdateActions`.) This is the bound the stack theorems read from Muon in place of Adam's "
               "bounded entries."),
    terms=(),
    lean_identity="""∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (m' nn : ℝ → ℕ) (L : Rules.LinLayer Ω m' nn) (ks : ℕ) (ε : ℝ) (t : ℕ)
    (η : ℕ → ℝ → ℝ), Rules.TrainedDeep.MuonStep L ks ε t η → 0 ≤ ε → 1 ≤ t → ∀ (ηm : ℝ → ℝ),
  (∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) → ∀ (N : ℝ) (ω : Ω N),
    Rules.Actions.OpBound (L.ΔW N ω) ((121 / 100 * ηm N) ^ 2) ∧
    Rules.Actions.OpBound (L.G N ω) ((max 1 ((t : ℝ) - 1)) ^ 2 * (121 / 100 * ηm N) ^ 2)""",
)

PRENORM_MUON_TRAINED_ALPHA_ONE = Claim(
    name="prenorm_muon_trained_alpha_one",
    used_by=("solve.evaluate on the derived pre-norm residual stack with Muon (orthogonalised steps) at alpha = 1 "
             "(`PreNorm.vals`): the engine's Muon exponents for the stack equal Adam's, now for the executed Muon trajectory"),
    statement=("alpha = 1, TRAINED by Muon. " + _SEMANTICS + _GAUSS + _MUON +
               "Statement: as `prenorm_adam_trained_alpha_one` with Adam's bounded-entry history replaced by a Muon history "
               "(`PNMuon`, squared-gain exponent 0): every tensor's and channel change's truncated expected mean square is at "
               "most a constant times N^(2 e) for the exponent e of `PreNorm.vals`, and E fails with probability at most "
               "the union bound. Proof: `gs_of_muon` supplies the layers' gains (init matrices: operator-norm event; step and "
               "grown part: `muonStep_opBound`), and `stream_one_c` / `core_bounds_c` are the proofs of `stream_one` / "
               "`core_bounds` with the Adam field of the base hypotheses removed (`PNCore0`). Nothing about the stack depends "
               "on Muon being Muon beyond the operator norm of its direction. " + _SCOPE +
               "Base hypotheses `PNCore0` as `PNBase0` without the Adam field (sizes, init and multiplier scales, bounded "
               "input, the readout's forward claim). Not covered: learned norm gains, attention, a mix of optimizers, the "
               "engine's claim that the SCALES of Muon's learning rates are the right ones (that is the hypothesis `PNMuon`'s flat "
               "gains, derived by the engine and checked numerically, not here)."),
    terms=(),
    lean_identity=_BINDERS.format(kexp="(Rules.PreNorm.depth (-1))", us="0", extra="") + _ONE_CONCL,
)

PRENORM_MUON_TRAINED_ALPHA_HALF_SYM = Claim(
    name="prenorm_muon_trained_alpha_half_sym",
    used_by=("solve.evaluate on the pre-norm residual stack with Muon at alpha = 1/2 (`PreNorm.valsHalf`, imposed Depth-muP): "
             "the incoherent propagated-change reading over depth on a Muon-trained stack, HDEPTH and HORTH derived from the "
             "sign symmetry as for Adam"),
    statement=("alpha = 1/2, TRAINED by Muon, sign-symmetric history. " + _SEMANTICS + _GAUSS + _MUON +
               "Statement: as `prenorm_adam_trained_alpha_half_sym` with the history a Muon history (`PNMuon`, squared-gain "
               "exponent 2 val depth^(-1/2), i.e. the blocks' flat gains depth^-1): measurability (`PNMeas`) and the sign "
               "symmetry of each block's second init matrix (`BSym`) give HORTH and HDEPTH, and every tensor's and channel "
               "change's truncated expected mean square is at most a constant times N^(2 e) for the exponent e of "
               "`PreNorm.valsHalf`. The symmetry holds for histories independent of the blocks' init matrices, NOT for "
               "gradient-based Muon histories, whose directions depend on the init matrices through the backward pass; as "
               "for Adam this is a sufficient condition for HDEPTH, not a theorem about real training. " + _SCOPE +
               "Not covered: the same exclusions as `prenorm_muon_trained_alpha_one`."),
    terms=(),
    lean_identity=_BINDERS.format(kexp="(Rules.PreNorm.depth (-1/2))",
                                  us="2 * Rules.Exp.val A r (Rules.PreNorm.depth (-1/2))", extra=_SYM_EXTRA) + _HALF_CONCL,
)

PRENORM_MUON_TRAINED_NONVACUOUS = Claim(
    name="prenorm_muon_trained_nonvacuous",
    used_by=("the satisfiability of the hypotheses of `prenorm_muon_trained_alpha_one` and `prenorm_muon_trained_alpha_half_sym` "
             "on a growing width-and-depth ray"),
    statement=("The witness network of `prenorm_trained_nonvacuous` (widths and block count Theta(N), independent standard "
               "Gaussian init at the engine's scales, input 1, norm eps 1) with the ZERO history, which is a Muon history "
               "(learning rate 0): all hypotheses of the two Muon theorems hold, for alpha = 1 and alpha = 1/2 (the sign "
               "symmetry included), and their conclusions follow. Honest limit: the history is zero, so this shows that "
               "the hypotheses (Gaussian init, the base scales, the symmetry, `PNMuon` with its UB conditions) are "
               "jointly satisfiable on a growing ray, not that a nonzero Muon trajectory satisfies them. A nonzero Muon "
               "history was not constructed (it needs `Ops.orthogonalise` of a nonzero matrix at every width, only the "
               "single-entry case is proved in `TrainedRules`)."),
    terms=(),
    lean_identity=f"""(∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r ({_W}.net1.q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.vals[i]) ∧
  (∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r ({_W}.netH.q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.valsHalf[i])""",
)

CLAIMS: tuple[Claim, ...] = (MUON_STEP_OPBOUND, PRENORM_MUON_TRAINED_ALPHA_ONE, PRENORM_MUON_TRAINED_ALPHA_HALF_SYM,
                             PRENORM_MUON_TRAINED_NONVACUOUS)

__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
