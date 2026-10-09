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

Round 6 (T1 part C, continued) adds LEARNED RMS-NORM GAINS (`prenorm_gain_*`): a gain vector g (init 1) on every norm, trained
by Adam with bounded entries, is ABSORBED into the layer that reads it (A (g * u) = (A diag g) u: the layer's grown part and
step gain `W0 diag(G_g)` and `W0 diag(Delta_g)`), `PNNet.absorb`; the stack theorems read a layer only through its gains
(`Gs`), and the absorbed layer's gains are the init matrix's operator-norm gain times the gain vector's squared entry bound
(`gains_absorb`, `gs_absorb`). With the matrices trained by Adam or by Muon (a mixed optimizer) this gives the engine's
exponents for the absorbed stack at alpha = 1 (no further hypothesis) and at alpha = 1/2 (sign symmetry).

NOT covered, and not claimed anywhere in this area: the attention sublayer's own bounds (`substack_stream_bound` / `prenorm_attn_mixed_stream` take them as a stated hypothesis), the gain's
CHANNEL attribution of the engine's gain graph (the engine puts the gain's change in the norm's shared channel, the absorbed
model in the following layer's shared channel: the forward scales and the total change of every tensor are equal, see
`tests/test_claims_trained_gain.py`), mixed Muon / Adam groups beyond the one used here (Muon matrices, Adam gains). The Lean
theorems are about the pre-norm relu-MLP stack with Muon (or Adam) on every matrix and Adam on every gain.
"""
from __future__ import annotations

from .core import Claim  # noqa: F401
from .trained_deep import _GAUSS, _MEAS_HYPS, _ONE_CONCL, _HALF_CONCL, _SCOPE, _SEMANTICS, _binders

AREA = "TrainedStack"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.TrainedStack.Witness", "TensorEngine.Proofs.TrainedStack.GainThm",
                                 "TensorEngine.Proofs.TrainedStack.MixedStack", "TensorEngine.Proofs.TrainedStack.SubWitness",
                                 "TensorEngine.Proofs.TrainedStack.WitnessGain")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rules.TrainedDeep.muonStep_opBound", "Rules.TrainedDeep.ms_linear_le_of_actOpBound", "Rules.TrainedDeep.gains_of_opb",
    "Rules.TrainedDeep.gs_of_muon", "Rules.TrainedDeep.core_bounds_c", "Rules.TrainedDeep.stream_one_c",
    "Rules.TrainedDeep.stream_half_sym_c", "Rules.TrainedDeep.prenorm_trained_one_muon",
    "Rules.TrainedDeep.prenorm_trained_half_muon_sym", "Rules.TrainedDeep.prenorm_trained_one_muon_natural",
    "Rules.TrainedDeep.prenorm_trained_half_muon_sym_natural", "Rules.TrainedDeep.Witness.muon_zero",
    "Rules.TrainedDeep.Witness.muon_nonzero_history",
    "Rules.TrainedDeep.Witness.witness_one_muon_nonzero",
    "Rules.TrainedDeep.Witness.witness_one_muon", "Rules.TrainedDeep.Witness.witness_half_muon",
    "Rules.TrainedDeep.ms_dmul_le", "Rules.TrainedDeep.gains_absorb", "Rules.TrainedDeep.adamVec_entries",
    "Rules.TrainedDeep.gs_absorb", "Rules.TrainedDeep.PNNet.xs_absorb", "Rules.TrainedDeep.layFix_absorb",
    "Rules.TrainedDeep.layMeas_absorb", "Rules.TrainedDeep.prenorm_one_of_gs", "Rules.TrainedDeep.prenorm_half_of_gs",
    "Rules.TrainedDeep.prenorm_trained_one_gain", "Rules.TrainedDeep.prenorm_trained_one_muon_gain",
    "Rules.TrainedDeep.prenorm_trained_half_sym_gain", "Rules.TrainedDeep.prenorm_trained_half_muon_sym_gain",
    "Rules.TrainedDeep.prenorm_trained_one_gain_natural", "Rules.TrainedDeep.prenorm_trained_one_muon_gain_natural",
    "Rules.TrainedDeep.prenorm_trained_half_sym_gain_natural",
    "Rules.TrainedDeep.prenorm_trained_half_muon_sym_gain_natural",
    "Rules.TrainedDeep.Witness.pngain_gainHist", "Rules.TrainedDeep.Witness.gain_nonzero",
    "Rules.TrainedDeep.Witness.witness_one_gain", "Rules.TrainedDeep.Witness.witness_half_gain",
    "Rules.TrainedDeep.Witness.witness_one_muon_gain", "Rules.TrainedDeep.Witness.witness_half_muon_gain",
    "Rules.TrainedDeep.gronwall_ball", "Rules.TrainedDeep.substack_ss_bound", "Rules.TrainedDeep.substack_xs_bound",
    "Rules.TrainedDeep.substack_ss_uniform", "Rules.TrainedDeep.SubOK.mono", "Rules.TrainedDeep.PNNet.blk_gen",
    "Rules.TrainedDeep.mixed_ok", "Rules.TrainedDeep.mixed_ss_bound", "Rules.TrainedDeep.mixed_xs_bound",
    "Rules.TrainedDeep.normSub_ok", "Rules.TrainedDeep.substack_normSub",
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
    statement=("Two witnesses on the ray of `prenorm_trained_nonvacuous` (widths and block count Theta(N), independent standard "
               "Gaussian init at the engine's scales, input 1, norm eps 1). At alpha = 1, every matrix group takes one "
               "NONZERO step on a deterministic rank-one all-ones "
               "direction, executed by `Ops.orthogonalise 0 1`; the embedding and blocks use learning rate 1 and the "
               "readout uses 1/sqrt(n), the flat-gain scales required by `PNMuon`, and every step matrix is nonzero at "
               "every width. The Gaussian network carrying this history satisfies all hypotheses of "
               "`prenorm_muon_trained_alpha_one`, so its bounds on every `PreNorm.vals` tensor and change and the Gaussian "
               "event tail follow. The direction is deterministic and is not claimed to be a loss gradient. At alpha = "
               "1/2 the witness still uses the zero history: it satisfies the sign symmetry and all theorem hypotheses, "
               "but does not prove a nonzero alpha = 1/2 trajectory."),
    terms=(),
    lean_identity=f"""(∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r ({_W}.muonNet1.q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.vals[i]) ∧
  (∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r ({_W}.netH.q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.valsHalf[i]) ∧
  Rules.TrainedDeep.PNMuon
    ({_W}.wnet (fun N => N ^ (-1 : ℝ))
      ({_W}.Hist.muonRankOne (fun _ => 1) (fun _ => 1) {_W}.muonReadoutRate)) {_W}.A {_W}.r 0 ∧
  ∀ N, ({_W}.Hist.muonRankOne (fun _ => 1) (fun _ => 1) {_W}.muonReadoutRate).stE N ≠ 0 ∧
    ({_W}.Hist.muonRankOne (fun _ => 1) (fun _ => 1) {_W}.muonReadoutRate).stA N ≠ 0 ∧
    ({_W}.Hist.muonRankOne (fun _ => 1) (fun _ => 1) {_W}.muonReadoutRate).stB N ≠ 0 ∧
    ({_W}.Hist.muonRankOne (fun _ => 1) (fun _ => 1) {_W}.muonReadoutRate).stO N ≠ 0""",
)


# ---------------------------------------------------------------------------------------------------------------------
# learned RMS-norm gains (round 6)
# ---------------------------------------------------------------------------------------------------------------------

_GAIN = (
    "LEARNED NORM GAINS (`GainVec`, `PNNet.absorb`): every block's RMS norm and the final norm carry a gain vector g (1 at the "
    "base point) multiplying the norm's output, g * rmsnorm(x). The next linear op reads it, A (g * u) = (A diag g) u, so the "
    "gain is ABSORBED into the layer that reads it: block l's W_a,l (resp. W_out for the final norm) has the grown part "
    "G_A + W0 diag(G_g) and the step dW_A + W0 diag(Delta_g) (the model's channel decomposition then treats them like any "
    "other grown part and step; the products of two changes, e.g. dW_A diag(Delta_g), are second order and dropped as the "
    "model drops dW dx). The quantities bounded are those of the ABSORBED network: the stream, the norms' outputs WITHOUT the "
    "gain (the gain is 1 at the base point), the layers' outputs and their channel changes. "
    "GAIN HISTORY (`PNGainAdam`): every gain vector is stepped for t >= 1 steps by the shipped Adam's executed direction "
    "(`adamDir`, entrywise, ARBITRARY gradient sequences; bounded by `adamBound`) with learning rates bounded by m_group, "
    "m_group^2 of the engine's scales (the blocks' gains N^uS: 0 at alpha = 1, depth^-1 at alpha = 1/2, i.e. the gain's lr "
    "depth^-1/2; the final norm's gain 1). Proof: on E the absorbed layer has the gains `gains_absorb` (init matrix unchanged; "
    "step and grown part: ms(k (X + W0 diag d) v) <= 2 s ms v + 2 gW max|d|^2 ms v, gW the init matrix's operator-norm gain "
    "O(1)), `gs_absorb` turns the base network's `Gs` into the absorbed network's, and the stack proofs (`prenorm_one_of_gs`, "
    "`prenorm_half_of_gs`: the proofs of `prenorm_trained_one_muon` / `prenorm_trained_half_muon_sym` stated for any `Gs`) "
    "apply. ")

_GAIN_REL = (
    "RELATION TO THE ENGINE'S GAIN GRAPH (`prenorm_mlp_stack(gain=True, final_gain=True)`, `tests/test_claims_trained_gain.py`): "
    "its evaluation has the same forward scale and the same total change exponent at every tensor as the gain-free graph "
    "(`PreNorm.vals`), and the gains' learning rates are width^0 depth^0 (alpha = 1) / depth^-1/2 (alpha = 1/2), final gain 1, "
    "the hypotheses here. The engine puts the gain's own change in the norm's SHARED channel (and the next layer's LOCAL "
    "channel); the absorbed model puts it in the next layer's SHARED channel, so the per-channel entries of `PreNorm.vals` at "
    "the norm and at W_a's local channel are not what is bounded (the bound for them is trivially 0 <= ...): the claim is the "
    "bound of the absorbed model's own channels by the same exponents, not an equality with the engine's gain-graph "
    "channel table. ")

_GAIN_NOTCOV = (
    "Not covered: the gain's second-order cross terms (the model drops them); gains trained by Muon or by SGD (vectors are "
    "an Adam group here, as in the engine); gradient-based histories at alpha = 1/2 (symmetry is a sufficient condition, as "
    "for the matrices); the final gain feeding the readout only through W_out's gains; norms of the attention sublayer. ")

_GBIND = (" ∀ (gb : ℕ → Rules.TrainedDeep.GainVec Ω n) (gf : Rules.TrainedDeep.GainVec Ω n),\n"
          "  Rules.TrainedDeep.PNGainAdam gb gf {us} →")

_GSYM = (" Rules.TrainedDeep.PNMeas M → (∀ l, Rules.TrainedDeep.GainMeas (gb l)) → Rules.TrainedDeep.GainMeas gf →\n"
         "  (∀ N, ∀ l < Lb N, ∃ τ : Ω N ≃ᵐ Ω N, Rules.TrainedDeep.BSymAt M (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) N l τ ∧\n"
         "    ∀ j, Rules.TrainedDeep.GainFix (gb j) N τ) →")

_ABS = "(Rules.TrainedDeep.PNNet.absorb M gb gf)"
_ONE_ABS = _ONE_CONCL.replace("(M.q", "(" + _ABS + ".q")
_HALF_ABS = _HALF_CONCL.replace("(M.q", "(" + _ABS + ".q")

PRENORM_GAIN_ADAM_TRAINED_ALPHA_ONE = Claim(
    name="prenorm_gain_adam_trained_alpha_one",
    used_by=("solve.evaluate on the derived pre-norm residual stack WITH learned RMS-norm gains (`prenorm_mlp_stack(gain=True, "
             "final_gain=True)`) under Adam at alpha = 1: the forward scales and total changes of the gain graph equal those of "
             "the gain-free graph (`PreNorm.vals`)"),
    statement=("alpha = 1, TRAINED by Adam, learned norm gains trained by Adam. " + _SEMANTICS + _GAUSS + _GAIN +
               "Statement: for ANY network of the shape satisfying the base hypotheses `PNBase0` with the engine's alpha = 1 "
               "scales (as `prenorm_adam_trained_alpha_one`) and ANY gain histories in Adam's step form with the gains' "
               "learning-rate scales, every tensor's and channel change's truncated expected mean square of the absorbed "
               "network is at most a constant times N^(2 e) for the exponent e of `PreNorm.vals`, and E fails with "
               "probability at most the union bound. No orthogonality hypothesis. " + _GAIN_REL + _SCOPE + _GAIN_NOTCOV),
    terms=(),
    lean_identity=_binders(_GBIND.format(us="0"), "(Rules.PreNorm.depth (-1))", "(Rules.PreNorm.width (-1))") + _ONE_ABS,
)

PRENORM_GAIN_ADAM_TRAINED_ALPHA_HALF_SYM = Claim(
    name="prenorm_gain_adam_trained_alpha_half_sym",
    used_by=("solve.evaluate on the pre-norm residual stack with learned RMS-norm gains under Adam at alpha = 1/2 "
             "(`PreNorm.valsHalf`, imposed Depth-muP): the incoherent propagated-change reading over depth on a stack whose "
             "norm gains are trained too, HDEPTH and HORTH derived from the sign symmetry"),
    statement=("alpha = 1/2, TRAINED by Adam, learned norm gains trained by Adam, sign-symmetric history. " + _SEMANTICS + _GAUSS +
               _GAIN + "Statement: as `prenorm_gain_adam_trained_alpha_one` with the engine's alpha = 1/2 scales (blocks' lr "
               "depth^-1/2 width^-1 = `muHalf`, branch multiplier depth^-1/2, the blocks' gains' lr depth^-1/2) and, for "
               "every block, a measure-preserving sign flip of its second init matrix (`BSymAt`) under which the input, "
               "every layer's step and grown part AND every gain vector's step and grown part are invariant "
               "(`GainFix`; measurability `PNMeas`, `GainMeas`): HORTH and HDEPTH follow, and every bound holds with the "
               "exponents of `PreNorm.valsHalf`. The symmetry holds for histories independent of the blocks' second init "
               "matrices (deterministic histories), NOT for gradient-based training whose gradients depend on them; as "
               "for the matrices it is a sufficient condition for HDEPTH, not a theorem about real training. " + _GAIN_REL + _SCOPE +
               _GAIN_NOTCOV),
    terms=(),
    lean_identity=_binders(_GBIND.format(us="(2 * Rules.Exp.val A r (Rules.PreNorm.depth (-1/2)))") + _MEAS_HYPS + _GSYM,
                           "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf") + _HALF_ABS,
)

_BINDERS_MIX = """∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (Lb : ℝ → ℕ),
  Rules.TrainedDeep.PNCore0 M Lb A r {kexp} →
  Rules.TrainedDeep.PNMuon M A r ({us}) →
  ∀ (gb : ℕ → Rules.TrainedDeep.GainVec Ω n) (gf : Rules.TrainedDeep.GainVec Ω n),
  Rules.TrainedDeep.PNGainAdam gb gf ({us}) →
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

PRENORM_GAIN_MUON_TRAINED = Claim(
    name="prenorm_gain_muon_trained",
    used_by=("solve.evaluate on the pre-norm residual stack with learned RMS-norm gains when the matrices are trained by Muon "
             "and the gains by Adam (HyperP-style mixed optimizers: `Optimizer.structure_for`): alpha = 1 (`PreNorm.vals`) and "
             "alpha = 1/2 (`PreNorm.valsHalf`)"),
    statement=("MIXED optimizers: every matrix trained by Muon (`PNMuon`, executed Newton-Schulz directions of ARBITRARY "
               "matrices, flat operator-norm gains of the engine's scales, as `prenorm_muon_trained_alpha_one`), every norm "
               "gain by Adam (`PNGainAdam`). " + _SEMANTICS + _GAUSS + _GAIN + "Two statements. (1) alpha = 1: with `PNCore0` at "
               "the alpha = 1 scales and the squared-gain exponents 0, every tensor's and channel change's truncated "
               "expected mean square of the absorbed network is at most a constant times N^(2 e) for the exponent e of "
               "`PreNorm.vals`, no further hypothesis. (2) alpha = 1/2: with `PNCore0` at the alpha = 1/2 scales, the "
               "squared-gain exponents 2 val depth^(-1/2), and the sign symmetry of every block's second init matrix "
               "(invariance of every step, grown part and gain vector; `PNMeas`, `GainMeas`), the same for `PreNorm.valsHalf`. "
               "In both E fails with probability at most the union bound. " + _GAIN_REL + _SCOPE + _GAIN_NOTCOV +
               "Muon on a vector parameter (a gain) is not defined; the gains are an Adam group, the engine's "
               "`Optimizer.structure_for` assignment."),
    terms=(),
    lean_identity=("(" + _BINDERS_MIX.format(kexp="(Rules.PreNorm.depth (-1))", us="0", extra="") + _ONE_ABS + ") ∧ ("
                   + _BINDERS_MIX.format(kexp="(Rules.PreNorm.depth (-1/2))",
                                         us="2 * Rules.Exp.val A r (Rules.PreNorm.depth (-1/2))",
                                         extra=_MEAS_HYPS + _GSYM) + _HALF_ABS + ")"),
)


_UNION_W = """(∀ N : ℝ, volume (Rules.TrainedDeep.PNEvent {W}.Lb {W}.Ze {W}.Za {W}.Zb {W}.Zo N)ᶜ ≤
        ENNReal.ofReal ((9 * Real.exp (-8)) ^ ({W}.d0 N + {W}.n N))
          + ({W}.Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ ({W}.n N + {W}.m N)))
          + ENNReal.ofReal ((9 * Real.exp (-8)) ^ ({W}.n N + {W}.d3 N)))""".replace("{W}", _W)

PRENORM_GAIN_TRAINED_NONVACUOUS = Claim(
    name="prenorm_gain_trained_nonvacuous",
    used_by=("the satisfiability of the hypotheses of `prenorm_gain_adam_trained_alpha_one`, `prenorm_gain_adam_trained_alpha_half_sym` "
             "and `prenorm_gain_muon_trained` on a growing width-and-depth ray, with NONZERO gain histories"),
    statement=("The witness network of `prenorm_trained_nonvacuous_history` / `_history_half` (widths and block count Theta(N), independent "
               "standard Gaussian init at the engine's scales, input 1, norm eps 1; every matrix trained by Adam on the frozen "
               "gradient with the engine's scales) with every GAIN vector trained by Adam on the frozen gradient 1: the blocks' gains "
               "with learning rate c (alpha = 1) or c N^(-1/2) = c depth^(-1/2) (alpha = 1/2), the final gain c (`gainHist`; "
               "`PNGainAdam`). For c ≠ 0 every gain step is nonzero at every width and, for t >= 2, every grown part. The histories "
               "are deterministic, so the gains are invariant under the sign symmetry of every block's second matrix "
               "(`gainHist_fix`), and the conclusions of `prenorm_gain_adam_trained_alpha_one` and "
               "`prenorm_gain_adam_trained_alpha_half_sym` hold for the absorbed networks. The mixed statement "
               "(`prenorm_gain_muon_trained`) is instantiated with the ZERO Muon history (learning rate 0) and the same nonzero "
               "gains. Honest limit: the histories are deterministic and do not depend on the init weights; a gradient-based "
               "history is not shown to satisfy the symmetry (it does not); the Muon history is zero."),
    terms=(),
    lean_identity=f"""∀ (b1 b2 ε : ℝ), 0 ≤ b1 → b1 ^ 2 < b2 → b2 < 1 → 0 ≤ ε → ∀ (t : ℕ), 1 ≤ t → ∀ c : ℝ,
  (c ≠ 0 → ∀ N : ℝ, 0 < N →
    ({_W}.gstep b1 b2 ε t c 0 N ≠ 0 ∧ (2 ≤ t → {_W}.ggrown b1 b2 ε t c 0 N ≠ 0)) ∧
    ({_W}.gstep b1 b2 ε t c (-(1 / 2)) N ≠ 0 ∧ (2 ≤ t → {_W}.ggrown b1 b2 ε t c (-(1 / 2)) N ≠ 0))) ∧
  ((∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r
      ((({_W}.histNet b1 b2 ε t c).absorb (fun _ => {_W}.gainHist b1 b2 ε t c 0) ({_W}.gainHist b1 b2 ε t c 0)).q
        (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i) Rules.PreNorm.vals[i]) ∧
    {_UNION_W}) ∧
  ((∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      ((({_W}.histNetH b1 b2 ε t c).absorb (fun _ => {_W}.gainHist b1 b2 ε t c (-(1 / 2))) ({_W}.gainHist b1 b2 ε t c 0)).q
        (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i) Rules.PreNorm.valsHalf[i]) ∧
    {_UNION_W}) ∧
  ((∀ i (hi : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r
      (({_W}.net1.absorb (fun _ => {_W}.gainHist b1 b2 ε t c 0) ({_W}.gainHist b1 b2 ε t c 0)).q
        (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i) Rules.PreNorm.vals[i]) ∧
    {_UNION_W}) ∧
  ((∀ i (hi : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      (({_W}.netH.absorb (fun _ => {_W}.gainHist b1 b2 ε t c (-(1 / 2))) ({_W}.gainHist b1 b2 ε t c 0)).q
        (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i) Rules.PreNorm.valsHalf[i]) ∧
    {_UNION_W})""",
)

# ---------------------------------------------------------------------------------------------------------------------
# the stack with an attention sublayer, under a stated Lipschitz hypothesis (round 6)
# ---------------------------------------------------------------------------------------------------------------------

_SUB = (
    "SUBLAYER STACK (`Sub`, `substate`): a sublayer maps the stream x and the stream's change s (carried in the prop channel) to its "
    "output b(x) and the three channels of its change db(x, s) (shared, local, prop); the stream obeys x_(l+1) = x_l + k b_l(x_l), "
    "s_(l+1) = s_l + k (db_l,S + db_l,L + db_l,P)(x_l, s_l), as in `PNNet.state`. The FOUR POINTWISE BOUNDS of sublayer l along "
    "the realised trajectory (`SubOK`): ms b <= F, ms db_S <= U0, ms db_L <= U1 and the prop channel's LIPSCHITZ bound "
    "ms db_P <= Λ ms s. The stack theorems of `TrainedDeep` read a block only through these four (`block_bounds`). ")

_ATTN_STATUS = (
    "STATUS FOR ATTENTION: the Lean theorems PROVE the bounds for the relu-MLP sublayer (`PNNet.blk_gen`, from the layers' gains) and "
    "take those of an attention sublayer as the HYPOTHESIS `hX` (F, U0, U1, Λ constants, valid on the ball ms s <= S0 since the "
    "softmax is only locally Lipschitz in its scores). That the attention sublayer satisfies them with O(1) constants is NOT proved: "
    "it needs the causal prefix rows at every position, a sup bound on the score changes on the ball, and the gains of W_q, W_k, W_v, "
    "W_o in the depth recursion; the single-row, single-block ingredients exist (`TrainedAttention`: `norm_change_le`, "
    "`contract_change_sq`, `softmax_local`, `attend_local`) but are not assembled here. Numerically (tests/test_claims_trained_substack.py) "
    "the EXECUTED attention sublayer's prop-channel Lipschitz ratio is O(1) in width and depth and the executed stream change is "
    "Theta(1) at alpha = 1. alpha = 1/2 is not covered here (it needs the incoherence of the propagated changes, as in "
    "`prenorm_hdepth_from_symmetry`, for the extra sublayers). ")

SUBSTACK_STREAM_BOUND = Claim(
    name="substack_stream_bound",
    used_by=("the depth recursion of the residual rules (`rules._residual_delta`, solve's stream loop) for a stack whose blocks are "
             "ARBITRARY sublayers (attention, MLP, ...) with the coherent reading of the propagated change over depth "
             "(`prop_depth_alignment='aligned'`, the worst case, exact at alpha = 1)"),
    statement=("Deterministic, pointwise (one draw, one width). " + _SUB + "Statement: (1) the stream's change through L sublayers "
               "obeys the discrete Gronwall inequality with the COHERENT depth sums (Cauchy-Schwarz, every channel, no orthogonality): if "
               "every sublayer l < L satisfies its four bounds whenever the stream's changes before it are all at most S0, and "
               "(4 ms s_0 + 4 c2) exp(4 c1) <= S0 with c1 >= k² L² Λ and c2 >= k² L² (U0 + U1), then ms s_j <= (4 ms s_0 + 4 c2) exp(4 c1) "
               "for every j <= L: uniform in the depth when k² L² = O(1) (alpha = 1: k = c/L) and the constants are O(1). (2) the "
               "base-point stream stays bounded, ms x_j <= 2 ms x_0 + 2 k² L² F, when the output bound holds. " + _ATTN_STATUS),
    terms=(),
    lean_identity="""(∀ (n : ℕ) (S : ℕ → Rules.TrainedDeep.Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ) (F U0 U1 Λ S0 c1 c2 : ℝ) (L : ℕ),
    0 < L → 0 ≤ U0 → 0 ≤ U1 → 0 ≤ Λ → k ^ 2 * (L : ℝ) ^ 2 * Λ ≤ c1 → k ^ 2 * (L : ℝ) ^ 2 * (U0 + U1) ≤ c2 →
    (4 * Rules.TrainedDeep.ms n s0 + 4 * c2) * Real.exp (4 * c1) ≤ S0 →
    (∀ l < L, (∀ l' ≤ l, Rules.TrainedDeep.ms n (Rules.TrainedDeep.subs S k x0 s0 l') ≤ S0) →
      Rules.TrainedDeep.SubOK S k x0 s0 F U0 U1 Λ l) →
    ∀ j ≤ L, Rules.TrainedDeep.ms n (Rules.TrainedDeep.subs S k x0 s0 j) ≤ (4 * Rules.TrainedDeep.ms n s0 + 4 * c2) * Real.exp (4 * c1)) ∧
  (∀ (n : ℕ) (S : ℕ → Rules.TrainedDeep.Sub n) (k : ℝ) (x0 s0 : Fin n → ℝ) (F U0 U1 Λ : ℝ) (L : ℕ), 0 ≤ F →
    (∀ l < L, Rules.TrainedDeep.SubOK S k x0 s0 F U0 U1 Λ l) → ∀ j ≤ L,
      Rules.TrainedDeep.ms n (Rules.TrainedDeep.subx S k x0 s0 j) ≤
        2 * Rules.TrainedDeep.ms n x0 + 2 * (k ^ 2 * ((L : ℝ) ^ 2 * F)))""",
)

_MIXED_BINDERS = """∀ (Ω : ℝ → Type) (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3), 0 < M.eps →
  ∀ (N : ℝ) (ω : Ω N) (X : ℕ → Rules.TrainedDeep.Sub (n N)) (k : ℝ) (x0 s0 : Fin (n N) → ℝ) (L : ℕ)
    (gA sA tA gB sB tB Fa U0a U1a Λa S0 : ℝ),
  (∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) → 0 ≤ Fa → 0 ≤ U0a → 0 ≤ U1a → 0 ≤ Λa →
  0 ≤ Rules.TrainedDeep.blkU0 gA sA tA gB sB tB → 0 ≤ Rules.TrainedDeep.blkU1 gA sA tA gB sB tB →
  0 ≤ Rules.TrainedDeep.blkG M.eps gA sA tA gB sB tB →
  (4 * Rules.TrainedDeep.ms (n N) s0 + 4 * (k ^ 2 * (((2 * L : ℕ) : ℝ) ^ 2 *
      ((U0a + Rules.TrainedDeep.blkU0 gA sA tA gB sB tB) + (U1a + Rules.TrainedDeep.blkU1 gA sA tA gB sB tB))))) *
    (1 + 4 * k ^ 2 * ((2 * L : ℕ) : ℝ) * (Λa + Rules.TrainedDeep.blkG M.eps gA sA tA gB sB tB)) ^ (2 * L) ≤ S0 →
  (∀ j < L, (∀ l' ≤ 2 * j, Rules.TrainedDeep.ms (n N) (Rules.TrainedDeep.subs (M.mixSub N ω X) k x0 s0 l') ≤ S0) →
    Rules.TrainedDeep.SubOK (M.mixSub N ω X) k x0 s0 Fa U0a U1a Λa (2 * j)) →"""

PRENORM_ATTN_MIXED_STREAM = Claim(
    name="prenorm_attn_mixed_stream",
    used_by=("solve.evaluate on a deep transformer block [attention sublayer; relu-MLP sublayer] added to the pre-norm stream "
             "(`deep_transformer`) at alpha = 1: the stream's change and the base stream stay Theta(1) through 2L sublayers, "
             "given the attention sublayer's Lipschitz bounds"),
    statement=("Deterministic, pointwise. The stack is [X_0, MLP_0, X_1, MLP_1, ...] (`PNNet.mixSub`): X_l an arbitrary extra "
               "sublayer (the attention), MLP_l block l of a `PNNet` (norm, W_a, relu, W_b). " + _SUB + "Hypotheses: every MLP block "
               "has the gains (gA, sA, tA, gB, sB, tB) at the draw (what the operator-norm event and the steps' bounds give, as in "
               "`Gs`), the extra sublayers satisfy their four bounds (Fa, U0a, U1a, Λa) along the realised trajectory whenever the "
               "stream's changes before them are at most S0, and the Gronwall bound with the combined constants "
               "(U0 = U0a + blkU0, U1 = U1a + blkU1, Λ = Λa + blkG) is at most S0. Statement: for every i <= 2L, "
               "ms s_i <= (4 ms s_0 + 4 k² (2L)² (U0 + U1)) (1 + 4 k² (2L) Λ)^i (coherent depth sums, no orthogonality), and the base "
               "stream obeys ms x_j <= 2 ms x_0 + 2 k² (2L)² (Fa + gB gA). " + _ATTN_STATUS),
    terms=(),
    lean_identity=("(" + _MIXED_BINDERS + """
  ∀ i ≤ 2 * L, Rules.TrainedDeep.ms (n N) (Rules.TrainedDeep.subs (M.mixSub N ω X) k x0 s0 i) ≤
    (4 * Rules.TrainedDeep.ms (n N) s0 + 4 * (k ^ 2 * (((2 * L : ℕ) : ℝ) ^ 2 *
      ((U0a + Rules.TrainedDeep.blkU0 gA sA tA gB sB tB) + (U1a + Rules.TrainedDeep.blkU1 gA sA tA gB sB tB))))) *
    (1 + 4 * k ^ 2 * ((2 * L : ℕ) : ℝ) * (Λa + Rules.TrainedDeep.blkG M.eps gA sA tA gB sB tB)) ^ i) ∧ (""" + _MIXED_BINDERS + """
  0 ≤ gB * gA → ∀ j ≤ 2 * L, Rules.TrainedDeep.ms (n N) (Rules.TrainedDeep.subx (M.mixSub N ω X) k x0 s0 j) ≤
    2 * Rules.TrainedDeep.ms (n N) x0 + 2 * (k ^ 2 * (((2 * L : ℕ) : ℝ) ^ 2 * (Fa + gB * gA))))"""),
)

SUBSTACK_NONVACUOUS = Claim(
    name="substack_nonvacuous",
    used_by=("the satisfiability of the hypotheses of `substack_stream_bound` on a ray where width and depth grow"),
    statement=("The NORM-ONLY sublayer b(x) = c rmsnorm_eps(x) (prop change c (rmsnorm(x + v) - rmsnorm(x)), shared and local changes "
               "zero; nonlinear, nonzero, not attention) satisfies the four bounds along every trajectory at every width n with "
               "(F, U0, U1, Λ) = (c², 0, 0, 4 c² / eps) (`ms_rmsnorm_change`), so with the multiplier k = 1/L (alpha = 1) all hypotheses "
               "of `substack_stream_bound` hold for every n and every depth L >= 1 with the SAME constants, and the stream's change "
               "obeys ms s_j <= 4 ms s_0 exp(16 c² / eps) for all j <= L, uniformly in the depth. Honest limit: this shows the "
               "hypotheses are satisfiable on a growing ray by a nontrivial sublayer, not that attention satisfies them."),
    terms=(),
    lean_identity="""∀ (n L : ℕ), 0 < L → ∀ (eps : ℝ), 0 < eps → ∀ (c : ℝ) (x0 s0 : Fin n → ℝ), ∀ j ≤ L,
  Rules.TrainedDeep.ms n (Rules.TrainedDeep.subs (fun _ => Rules.TrainedDeep.normSub n eps c) (1 / (L : ℝ)) x0 s0 j) ≤
    (4 * Rules.TrainedDeep.ms n s0 + 4 * 0) * Real.exp (4 * (c ^ 2 * (4 / eps)))""",
)

CLAIMS: tuple[Claim, ...] = (MUON_STEP_OPBOUND, PRENORM_MUON_TRAINED_ALPHA_ONE, PRENORM_MUON_TRAINED_ALPHA_HALF_SYM,
                             PRENORM_MUON_TRAINED_NONVACUOUS, PRENORM_GAIN_ADAM_TRAINED_ALPHA_ONE,
                             PRENORM_GAIN_ADAM_TRAINED_ALPHA_HALF_SYM, PRENORM_GAIN_MUON_TRAINED,
                             PRENORM_GAIN_TRAINED_NONVACUOUS,
                             SUBSTACK_STREAM_BOUND, PRENORM_ATTN_MIXED_STREAM, SUBSTACK_NONVACUOUS)

__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
