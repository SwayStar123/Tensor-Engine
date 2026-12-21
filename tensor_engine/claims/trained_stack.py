"""Claims for trained pre-norm residual stacks and the fixed-head exact transformer.

Lean proofs are under `formal/TensorEngine/Proofs/TrainedStack/`; exclusions are stated on each claim.
"""
from __future__ import annotations

from .core import Bounds, Claim, DEPTH_SUM, DRAW_INDEPENDENT_HISTORY, History, claim_exports  # noqa: F401
from .trained_deep import _GAUSS, _SCOPE, _SCOPE_GAIN, _SEMANTICS, _UNION, _W

AREA = "TrainedStack"
LEAN_IMPORTS: tuple[str, ...] = (
                                 "Mathlib.Probability.HasLaw", "TensorEngine.Proofs.RuleCheck.SweepConv",
                                 "TensorEngine.Proofs.TrainedStack.SubWitness",
                                 "TensorEngine.Proofs.TrainedStack.HalfSym", "TensorEngine.Proofs.TrainedStack.HalfWitness",
                                 "TensorEngine.Proofs.TrainedStack.StreamProp")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rules.TrainedDeep.muonStep_opBound", "Rules.TrainedDeep.ms_linear_le_of_actOpBound", "Rules.TrainedDeep.gains_of_opb",
    "Rules.TrainedDeep.gs_of_muon", "Rules.TrainedDeep.core_bounds_c", "Rules.TrainedDeep.stream_one_c",
    "Rules.TrainedDeep.prenorm_trained_one_muon",
    "Rules.TrainedDeep.prenorm_trained_half_muon_sym", "Rules.TrainedDeep.prenorm_trained_one_muon_natural",
    "Rules.TrainedDeep.prenorm_trained_half_muon_sym_natural", "Rules.TrainedDeep.Witness.wnet_core0",
    "Rules.TrainedDeep.Witness.orth_ones", "Rules.TrainedDeep.Witness.hist_muon",
    "Rules.TrainedDeep.Witness.hist_muon_nonzero", "Rules.TrainedDeep.Witness.witness_one_muon",
    "Rules.TrainedDeep.Witness.witness_half_muon",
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
    "Rules.TrainedDeep.substack_ss_uniform", "Rules.TrainedDeep.normSub_ok",
    "Rules.TrainedDeep.substack_normSub",
    "Rules.TrainedDeep.ms_rmsnorm_lip", "Rules.TrainedDeep.ms_rmsnormGain_lip", "Rules.TrainedDeep.ms_rmsnormGain_gain",
    "Rules.TrainedDeep.mad_le_half_osc", "Rules.TrainedDeep.csr_l1_osc", "Rules.TrainedDeep.csr_l1_sup",
    "Rules.TrainedDeep.sq_comb_le", "Rules.TrainedDeep.head_value", "Rules.TrainedDeep.head_prob",
    "Rules.TrainedDeep.attnCore_le", "Rules.TrainedDeep.attnCore_lip", "Rules.TrainedDeep.own_O",
    "Rules.TrainedDeep.own_V", "Rules.TrainedDeep.own_Q", "Rules.TrainedDeep.own_K", "Rules.TrainedDeep.own_gain",
    "Rules.TrainedDeep.prop_le", "Rules.TrainedDeep.attnSub_sum", "Rules.TrainedDeep.attn_bounds",
    "Rules.TrainedDeep.feat_sq_le", "Rules.TrainedDeep.feat_lip_sq", "Rules.TrainedDeep.feat_step_sq",
    "Rules.TrainedDeep.AttnConst.KU_mono", "Rules.TrainedDeep.AttnConst.U1_mono", "Rules.TrainedDeep.AttnConst.Λ_mono",
    "Rules.TrainedDeep.attnSub_bound", "Rules.TrainedDeep.ms_le_of_heads", "Rules.TrainedDeep.featG_qkNorm",
    "Rules.TrainedDeep.featS_qkNorm", "Rules.TrainedDeep.mlpSub_sum", "Rules.TrainedDeep.mlp_out",
    "Rules.TrainedDeep.mlp_own", "Rules.TrainedDeep.mlp_prop", "Rules.TrainedDeep.mlpSub_bound",
    "Rules.TrainedDeep.actOK_relu", "Rules.TrainedDeep.actOK_gelu", "Rules.TrainedDeep.subx_eq_stream",
    "Rules.TrainedDeep.sub_exact", "Rules.TrainedDeep.SubBound.ok", "Rules.TrainedDeep.pair_stream",
    "Rules.TrainedDeep.opG_gains", "Rules.TrainedDeep.gain1_bounds", "Rules.TrainedDeep.attnEnv_ags",
    "Rules.TrainedDeep.ub_hidden", "Rules.TrainedDeep.awSeq_decomp", "Rules.TrainedDeep.aw_bounds",
    "Rules.TrainedDeep.ms_lin_aw", "Rules.TrainedDeep.lay_gains_aw", "Rules.TrainedDeep.awVec_entries",
    "Rules.TrainedDeep.awLay_gains", "Rules.TrainedDeep.awVec_bound", "Rules.TrainedDeep.ub_aw",
    "Rules.TrainedDeep.ub_hidden_aw", "Rules.TrainedDeep.ub_awVec", "Rules.TrainedDeep.ags_of_adamw",
    "Rules.TrainedDeep.PNTf.fwd_init", "Rules.TrainedDeep.PNTf.fwd_trained", "Rules.TrainedDeep.mlpEnv_mgs",
    "Rules.TrainedDeep.mgs_of_adamw", "Rules.TrainedDeep.tf_trained_one", "Rules.TrainedDeep.ptHop_of_gauss",
    "Rules.TrainedDeep.measure_ptEvent_compl", "Rules.TrainedDeep.tf_trained_one_natural",
    "Rules.TrainedDeep.TfWitness.net_adam", "Rules.TrainedDeep.TfWitness.zs_law",
    "Rules.TrainedDeep.substack_half", "Rules.TrainedDeep.prefix_split",
    "Rules.TrainedDeep.PNTf.initProp_eq", "Rules.TrainedDeep.PNTf.tf_trained_half_of",
    "Rules.TrainedDeep.gram_rank_obstruction", "Rules.TrainedDeep.certificate_depth_le",
    "Rules.TrainedDeep.ms_add_eq", "Rules.TrainedDeep.mxs_smul", "Rules.TrainedDeep.prefix_closure",
    "Rules.TrainedDeep.prefix_of_cross", "Rules.TrainedDeep.measurable_ms", "Rules.TrainedDeep.measurable_crossN",
    "Rules.TrainedDeep.orth_prefix", "Rules.TrainedDeep.linear_neg", "Rules.TrainedDeep.attn_flipO",
    "Rules.TrainedDeep.mlp_flipB", "Rules.TrainedDeep.PNTf.TfSym.out", "Rules.TrainedDeep.PNTf.TfSym.emb_eq",
    "Rules.TrainedDeep.PNTf.TfSym.fwd", "Rules.TrainedDeep.PNTf.TfSym.out_flip", "Rules.TrainedDeep.PNTf.sym_prefix",
    "Rules.TrainedDeep.tf_trained_half_prefix", "Rules.TrainedDeep.tf_trained_half_cross",
    "Rules.TrainedDeep.TfWitness.netHalf_adam",
    "Rules.TrainedDeep.TfWitness.tf_half_conditional_bound",
    "Rules.TrainedDeep.stream_init_of_gs", "Rules.TrainedDeep.prenorm_stream_init_part_one_natural",
    "Rules.TrainedDeep.prenorm_stream_init_part_one_muon_natural", "Rules.TrainedDeep.Witness.witness_stream_init_hist",
    "Rules.TrainedDeep.prenorm_half_of_ctrl", "Rules.TrainedDeep.prenorm_half_of_gs_hdepth",
    "Rules.TrainedDeep.prenorm_trained_half_muon", "Rules.TrainedDeep.prenorm_trained_half_muon_natural",
    "Rules.TrainedDeep.PNMeas.absorb", "Rules.TrainedDeep.PNNet.b_absorb", "Rules.TrainedDeep.PNHalfG0.toHalf",
    "Rules.TrainedDeep.prenorm_trained_half_gain", "Rules.TrainedDeep.prenorm_trained_half_muon_gain",
    "Rules.TrainedDeep.prenorm_trained_half_gain_natural", "Rules.TrainedDeep.prenorm_trained_half_muon_gain_natural",
    "Rules.TrainedDeep.PNHalfSG.toG0", "Rules.TrainedDeep.Witness.muonNetH_half0",
    "Rules.TrainedDeep.Witness.muonNetH_halfG0", "Rules.TrainedDeep.Witness.histNetH_halfG0",
    "Rules.TrainedDeep.Witness.wnet_halfSG", "Rules.TrainedDeep.Witness.witness_half_muon_hdepth",
    "Rules.TrainedDeep.Witness.witness_half_gain_hdepth", "Rules.TrainedDeep.Witness.witness_half_muon_gain_hdepth",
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

_STACK_BINDERS = """∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m d3 : ℝ → ℕ) (M : Rules.TrainedDeep.PNNet Ω d0 n m d3) (Lb : ℝ → ℕ),
{history}
  ∀ (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ) (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ)
    (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ) (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ),
  ∀ (hd_scaled_draws : Rules.TrainedDeep.PNIsGauss M Lb Ze Za Zb Zo),{extra}
  (∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2)) →
  (∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1)) →
  (∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2)) →
  (∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1)) →
  (∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2)) →
  (∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2)) →
  (∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) →"""

_MUON_HISTORY = """  Rules.TrainedDeep.PNCore0 M Lb A r {kexp} →
  Rules.TrainedDeep.PNMuon M A r ({us}) →"""
_BINDERS = _STACK_BINDERS.replace("{history}", _MUON_HISTORY)


def _adam_binders(extra: str, kexp: str, mu: str) -> str:
    history = f"  Rules.TrainedDeep.PNBase0 M Lb A r {mu} {kexp} →"
    return _STACK_BINDERS.format(history=history, extra=extra)


_MEAS_HYPS = """
  ∀ (hr_measurable : ∀ N i j, Measurable (Ze N i j))
    (hr_measurable : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hr_measurable : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j))
    (hr_measurable : ∀ N i j, Measurable (Zo N i j)),"""

_CONCL = """
  (Rules.EvaluatesTo 1 Rules.PreNorm.ops{suffix} Rules.PreNorm.vals{suffix} ∧
    ∀ i (hd_value_index : i < Rules.PreNorm.vals{suffix}.length),
      Rules.ChangeR A r (M.q (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) Lb i) Rules.PreNorm.vals{suffix}[i]) ∧
  """ + _UNION
_ONE_CONCL = _CONCL.format(suffix="")
_HALF_CONCL = _CONCL.format(suffix="Half")

_SYM_EXTRA = """ ∀ (hr_measurable : Rules.TrainedDeep.PNMeas M),
  (∀ N, ∀ l < Lb N, Rules.TrainedDeep.BSym M (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) N l) →""" + _MEAS_HYPS

_HDEPTH_EXTRA = " Rules.TrainedDeep.PNHalf0 M Lb (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) →" + _MEAS_HYPS

_HDEPTH_DEF = (
    "HDEPTH (`PNHDepth`: kappa >= 0 and R >= 0 with R = O(1) and k^2 E[1_E ms(sum_(l<j) dB_l,P)] <= kappa k^2 "
    "sum_(l<j) E[1_E ms dB_l,P] + R, k the branch multiplier, dB_l,P = k_B W0_B,l "
    "(dh_l,P + dh_l,PG) block l's prop change, through its INIT maps: the depth-uniform init-map prefix bound "
    "`assumptions.DEPTH_COHERENCE` states; the prop_grown changes, through the grown parts, are summed coherently, as "
    "the engine reads PROP_GROWN)")

_HDEPTH_TEXT = (
    "`PNHalf0` on the event E, the hypotheses of `prenorm_adam_trained_alpha_half`: measurability of the matrices and "
    "the input, HORTH (E[1_E <x_l, b_l>/n] = 0, an initialisation hypothesis) and " + _HDEPTH_DEF + ". ")

_SYM_CAVEAT = (
    "The symmetry holds for histories independent of the blocks' second init matrices (deterministic histories), NOT "
    "for gradient-based training, whose directions depend on them through the backward pass: it gives HORTH and HDEPTH "
    "(`pnHalf_of_sym`, `PNHalfSG.toG0`), a sufficient condition for them, not a theorem about real training. ")

_HDEPTH_NOTCOV = "that HDEPTH holds for a given gradient-based run (a hypothesis, not derived)"

MUON_STEP_OPBOUND = Claim(
    name="muon_step_opbound",
    bounds=Bounds.UPPER,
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
    lean_identity="""∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (m' nn : ℝ → ℕ) (L : Rules.LinLayer Ω m' nn) (ks : ℕ) (ε : ℝ) (t : ℕ)
    (η : ℕ → ℝ → ℝ) (hd_muon_history : Rules.TrainedDeep.MuonStep L ks ε t η)
    (hf_nonnegative_eps : 0 ≤ ε) (hd_history_step : 1 ≤ t) (ηm : ℝ → ℝ)
    (hd_step_envelope : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N), ∀ (N : ℝ) (ω : Ω N),
    Rules.Actions.OpBound (L.ΔW N ω) ((121 / 100 * ηm N) ^ 2) ∧
    Rules.Actions.OpBound (L.G N ω) ((max 1 ((t : ℝ) - 1)) ^ 2 * (121 / 100 * ηm N) ^ 2)""",
)

PRENORM_MUON_TRAINED_ALPHA_ONE = Claim(
    name="prenorm_muon_trained_alpha_one",
    bounds=Bounds.UPPER,
    witness=History.DRAW_INDEPENDENT,
    used_by=("solve.evaluate on the derived pre-norm residual stack with Muon (orthogonalised steps) at alpha = 1 "
             "(`PreNorm.ops`): upper bounds of the Muon-trained stack's channel model (`PNNet`), which equal Adam's"),
    statement=("alpha = 1, TRAINED by Muon. " + _SEMANTICS + _GAUSS + _MUON +
               "Statement: as `prenorm_adam_trained_alpha_one` with Adam's bounded-entry history replaced by a Muon history "
               "(`PNMuon`, squared-gain exponent 0): every tensor's and channel change's truncated expected mean square is at "
               "most a constant times N^(2 e) for the exponent e of the evaluation of `PreNorm.ops` (the differential "
               "test "
               "checks Adam's evaluation of this graph; `test_muon_final_evaluation_equals_the_differentially_"
               "checked_adam_one` checks the engine's Muon evaluation equal to it), and E fails with probability "
               "at most "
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

PRENORM_MUON_TRAINED_ALPHA_HALF = Claim(
    name="prenorm_muon_trained_alpha_half",
    bounds=Bounds.UPPER,
    conditional_on=(DEPTH_SUM,),
    witness=History.DRAW_INDEPENDENT,
    used_by=("solve.evaluate on the pre-norm residual stack with Muon at alpha = 1/2 (`PreNorm.opsHalf`, imposed Depth-muP): "
             "the incoherent propagated-change reading over depth on a Muon-trained stack, under "
             "`assumptions.DEPTH_COHERENCE` (HDEPTH) and HORTH"),
    statement=("alpha = 1/2, TRAINED by Muon, under the depth-sum hypothesis. " + _SEMANTICS + _GAUSS + _MUON +
               "Statement: as `prenorm_adam_trained_alpha_half` with the history a Muon history (`PNMuon`, "
               "squared-gain exponent 2 val depth^(-1/2), i.e. the blocks' flat gains depth^-1) and `PNCore0` at the "
               "alpha = 1/2 scales: under " + _HDEPTH_TEXT +
               "every tensor's and channel change's truncated expected mean square is at "
               "most a constant times N^(2 e) for the exponent e of the evaluation of `PreNorm.opsHalf`, and E fails with probability "
               "at most the union bound. Proof: `stream_half` reads the optimizer only through the layers' gains `Gs`, "
               "here from `gs_of_muon`. " + _SCOPE + "Not covered: " + _HDEPTH_NOTCOV + ", the same exclusions as "
               "`prenorm_muon_trained_alpha_one`."),
    terms=(),
    lean_identity=_BINDERS.format(kexp="(Rules.PreNorm.depth (-1/2))",
                                  us="2 * Rules.Exp.val A r (Rules.PreNorm.depth (-1/2))", extra=_HDEPTH_EXTRA)
    + _HALF_CONCL,
)

PRENORM_MUON_TRAINED_ALPHA_HALF_SYM = Claim(
    name="prenorm_muon_trained_alpha_half_sym",
    bounds=Bounds.UPPER,
    conditional_on=(DRAW_INDEPENDENT_HISTORY,),
    witness=History.DRAW_INDEPENDENT,
    used_by=("a sufficient condition (deterministic histories) for the HDEPTH and HORTH premises of "
             "`prenorm_muon_trained_alpha_half`: the sign symmetry gives them (`pnHalf_of_sym`)"),
    statement=("alpha = 1/2, TRAINED by Muon, sign-symmetric history. " + _SEMANTICS + _GAUSS + _MUON +
               "Statement: as `prenorm_adam_trained_alpha_half_sym` with the history a Muon history (`PNMuon`, "
               "squared-gain exponent 2 val depth^(-1/2), i.e. the blocks' flat gains depth^-1): measurability "
               "(`PNMeas`) and the sign symmetry of each block's second init matrix (`BSym`) give HORTH and HDEPTH, "
               "and every tensor's and channel change's truncated expected mean square is at most a constant times "
               "N^(2 e) for the exponent e of the evaluation of `PreNorm.opsHalf`. " + _SYM_CAVEAT + _SCOPE +
               "Not covered: the same exclusions as `prenorm_muon_trained_alpha_one`."),
    terms=(),
    lean_identity=_BINDERS.format(kexp="(Rules.PreNorm.depth (-1/2))",
                                  us="2 * Rules.Exp.val A r (Rules.PreNorm.depth (-1/2))", extra=_SYM_EXTRA) + _HALF_CONCL,
)

PRENORM_MUON_TRAINED_NONVACUOUS = Claim(
    name="prenorm_muon_trained_nonvacuous",
    bounds=Bounds.UPPER,
    witness=History.DRAW_INDEPENDENT,
    used_by=("the satisfiability of the hypotheses of `prenorm_muon_trained_alpha_one` and `prenorm_muon_trained_alpha_half_sym` "
             "on a growing width-and-depth ray"),
    statement=("The witness network of `prenorm_trained_nonvacuous` (widths and block count Theta(N), independent standard "
               "Gaussian init at the engine's scales, input 1, norm eps 1) with a NONZERO Muon history (`Hist.muon`): "
               "every layer is stepped t >= 1 times by the executed Muon direction (any ks Newton-Schulz steps, any "
               "eps >= 0) of the FROZEN all-ones gradient, which is rank one, so `orthogonalise_rank_one` gives its "
               "entries nsPoly^[ks](sqrt(ab) / (sqrt(ab) + eps)) / sqrt(ab) for an a x b matrix (`orth_ones`), with "
               "learning rates c N^a sqrt(fan_out / fan_in), which saturate `PNMuon`'s flat-gain scales (embedding and "
               "readout a = 0; blocks a = 0 at alpha = 1, a = -1/2 = depth^-1/2 at alpha = 1/2). The history satisfies "
               "`PNMuon` with the theorems' squared-gain exponents (`hist_muon`); for c != 0 every step is nonzero at "
               "every width N > 0 and, for t >= 2, every grown part (`hist_muon_nonzero`); `PNCore0` holds at both "
               "depth scales, the init is Gaussian (`PNIsGauss`), and at alpha = 1/2 the matrices are measurable and "
               "every block's second matrix has the sign symmetry (`PNHalfS`: the history is deterministic); the "
               "conclusions of both Muon theorems hold. Honest limit: the history is deterministic (frozen gradient, "
               "independent of the init weights and of a loss); gradient-based Muon trajectories are not shown to "
               "satisfy the alpha = 1/2 symmetry."),
    terms=(),
    lean_identity=f"""∀ (ks : ℕ) (ε : ℝ) (hf_nonnegative_eps : 0 ≤ ε), ∀ (t : ℕ) (hd_history_step : 1 ≤ t), ∀ c : ℝ,
  Rules.TrainedDeep.PNCore0 ({_W}.muonNet ks ε t c) {_W}.Lb {_W}.A {_W}.r (Rules.PreNorm.depth (-1)) ∧
  Rules.TrainedDeep.PNCore0 ({_W}.muonNetH ks ε t c) {_W}.Lb {_W}.A {_W}.r (Rules.PreNorm.depth (-1/2)) ∧
  Rules.TrainedDeep.PNIsGauss ({_W}.muonNet ks ε t c) {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  Rules.TrainedDeep.PNIsGauss ({_W}.muonNetH ks ε t c) {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  Rules.TrainedDeep.PNHalfS ({_W}.muonNetH ks ε t c) {_W}.Lb
    (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) ∧
  Rules.TrainedDeep.PNMuon ({_W}.muonNet ks ε t c) {_W}.A {_W}.r 0 ∧
  Rules.TrainedDeep.PNMuon ({_W}.muonNetH ks ε t c) {_W}.A {_W}.r
    (2 * Rules.Exp.val {_W}.A {_W}.r (Rules.PreNorm.depth (-1/2))) ∧
  (c ≠ 0 → ∀ (a N : ℝ) (hd_scale_base : 0 < N),
    ({_W}.Hist.muon ks ε t c a).stE N ≠ 0 ∧ ({_W}.Hist.muon ks ε t c a).stA N ≠ 0 ∧
    ({_W}.Hist.muon ks ε t c a).stB N ≠ 0 ∧ ({_W}.Hist.muon ks ε t c a).stO N ≠ 0 ∧
    (∀ (hd_grown_history : 2 ≤ t), ({_W}.Hist.muon ks ε t c a).grE N ≠ 0 ∧ ({_W}.Hist.muon ks ε t c a).grA N ≠ 0 ∧
      ({_W}.Hist.muon ks ε t c a).grB N ≠ 0 ∧ ({_W}.Hist.muon ks ε t c a).grO N ≠ 0)) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.ops Rules.PreNorm.vals ∧ ∀ i (hd_value_index : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r
      (({_W}.muonNet ks ε t c).q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.vals[i]) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hd_value_index : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      (({_W}.muonNetH ks ε t c).q (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i)
      Rules.PreNorm.valsHalf[i])""",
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
    "RELATION TO THE ENGINE'S GAIN GRAPH (`prenorm_mlp_stack(gain=True, final_gain=True)`, "
    "`tests/test_claims_trained_gain.py`): vs[i] bounds tensor i of the ABSORBED network (x, W_e, stream, ln, W_a, "
    "act, W_b, res, ln_f, W_out; ln and ln_f WITHOUT the gain, W_a and W_out with it absorbed). The engine's "
    "gain-graph evaluation has vs's forward scales and prop channels and the gain-free total changes, and is larger "
    "exactly where the absorbed channel is 0: the shared channels of ln and ln_f and the local ones of W_a, act and "
    "W_out (the engine puts the gain's own change in the norm's shared channel, the absorbed model in the next layer's "
    "shared one). So its numbers are upper bounds for the absorbed network's channels; the gain network's own "
    "decomposition (the gained output g * u, its shared / local split at W_a, act, W_out) is not bounded. The gains' "
    "learning rates are width^0 depth^0 (alpha = 1) / depth^-1/2 (alpha = 1/2), final gain 1: the hypotheses here. ")

_GAIN_NOTCOV = (
    "Not covered: the gain's second-order cross terms (the model drops them); gains trained by Muon or by SGD (vectors "
    "are an Adam group here, as in the engine); at alpha = 1/2, " + _HDEPTH_NOTCOV +
    "; the final gain feeding the readout "
    "only through W_out's gains; norms of the attention sublayer. ")

_GHDEPTH = " Rules.TrainedDeep.PNHalfG0 M Lb (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) gb gf →" + _MEAS_HYPS

_GHDEPTH_TEXT = (
    "`PNHalfG0` on the event E: measurability of the matrices, the input and the gain vectors (`PNMeas`, `GainMeas`), "
    "HORTH of the base point (E[1_E <x_l, b_l>/n] = 0, unchanged by absorbing the gains: `PNNet.b_absorb`) and, for "
    "the ABSORBED network, " + _HDEPTH_DEF + ". ")

_GBIND = (" ∀ (gb : ℕ → Rules.TrainedDeep.GainVec Ω n) (gf : Rules.TrainedDeep.GainVec Ω n),\n"
          "  Rules.TrainedDeep.PNGainAdam gb gf {us} →")

_GSYM = (" ∀ (hr_measurable : Rules.TrainedDeep.PNMeas M) (hr_measurable : ∀ l, Rules.TrainedDeep.GainMeas (gb l))\n"
         "    (hr_measurable : Rules.TrainedDeep.GainMeas gf),\n"
         "  (∀ N, ∀ l < Lb N, ∃ τ : Ω N ≃ᵐ Ω N, Rules.TrainedDeep.BSymAt M (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) N l τ ∧\n"
         "    ∀ j, Rules.TrainedDeep.GainFix (gb j) N τ) →")

_ABS = "(Rules.TrainedDeep.PNNet.absorb M gb gf)"
_ONE_ABS = _ONE_CONCL.replace("(M.q", "(" + _ABS + ".q")
_HALF_ABS = _HALF_CONCL.replace("(M.q", "(" + _ABS + ".q")

PRENORM_GAIN_ADAM_TRAINED_ALPHA_ONE = Claim(
    name="prenorm_gain_adam_trained_alpha_one",
    bounds=Bounds.UPPER,
    witness=History.DRAW_INDEPENDENT,
    used_by=("solve.evaluate on the derived pre-norm residual stack WITH learned RMS-norm gains (`prenorm_mlp_stack(gain=True, "
             "final_gain=True)`) under Adam at alpha = 1: upper bounds of the absorbed-gain channel model (`PNNet.absorb`, second-order "
             "gain terms dropped) equal those of the gain-free graph (`PreNorm.ops`)"),
    statement=("alpha = 1, TRAINED by Adam, learned norm gains trained by Adam. " + _SEMANTICS + _GAUSS + _GAIN +
               "Statement: for ANY network of the shape satisfying the base hypotheses `PNBase0` with the engine's alpha = 1 "
               "scales (as `prenorm_adam_trained_alpha_one`) and ANY gain histories in Adam's step form with the gains' "
               "learning-rate scales, every tensor's and channel change's truncated expected mean square of the absorbed "
               "network is at most a constant times N^(2 e) for the exponent e of the model's evaluation of the "
               "gain-free graph (`EvaluatesTo 1 PreNorm.ops PreNorm.vals`, the lax run; the strict run agrees, "
               "`PreNorm.evaluate_eq`), which the differential test checks equal to the "
               "engine's evaluation of the gain-free graph, and E fails with probability at most the union bound. No "
               "orthogonality hypothesis. " + _GAIN_REL + _SCOPE_GAIN + _GAIN_NOTCOV),
    terms=(),
    lean_identity=_adam_binders(_GBIND.format(us="0"), "(Rules.PreNorm.depth (-1))", "(Rules.PreNorm.width (-1))") + _ONE_ABS,
)

PRENORM_GAIN_ADAM_TRAINED_ALPHA_HALF = Claim(
    name="prenorm_gain_adam_trained_alpha_half",
    bounds=Bounds.UPPER,
    conditional_on=(DEPTH_SUM,),
    witness=History.DRAW_INDEPENDENT,
    used_by=("solve.evaluate on the pre-norm residual stack with learned RMS-norm gains under Adam at alpha = 1/2 "
             "(`PreNorm.opsHalf`, imposed Depth-muP): the incoherent propagated-change reading over depth on a stack whose "
             "norm gains are trained too, under `assumptions.DEPTH_COHERENCE` (HDEPTH) and HORTH"),
    statement=("alpha = 1/2, TRAINED by Adam, learned norm gains trained by Adam, under the depth-sum hypothesis. " + _SEMANTICS +
               _GAUSS + _GAIN + "Statement: as `prenorm_gain_adam_trained_alpha_one` with the engine's alpha = 1/2 scales "
               "(blocks' lr depth^-1/2 width^-1 = `muHalf`, branch multiplier depth^-1/2, the blocks' gains' lr depth^-1/2) "
               "and " + _GHDEPTH_TEXT + "Then every bound holds with the exponents of the evaluation of `PreNorm.opsHalf` "
               "(`prenorm_half_of_gs_hdepth`: `stream_half` on the absorbed network's gains). " + _GAIN_REL + _SCOPE_GAIN +
               _GAIN_NOTCOV),
    terms=(),
    lean_identity=_adam_binders(_GBIND.format(us="(2 * Rules.Exp.val A r (Rules.PreNorm.depth (-1/2)))") + _GHDEPTH,
                           "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf") + _HALF_ABS,
)

PRENORM_GAIN_ADAM_TRAINED_ALPHA_HALF_SYM = Claim(
    name="prenorm_gain_adam_trained_alpha_half_sym",
    bounds=Bounds.UPPER,
    conditional_on=(DRAW_INDEPENDENT_HISTORY,),
    witness=History.DRAW_INDEPENDENT,
    used_by=("a sufficient condition (deterministic histories) for the HDEPTH and HORTH premises of "
             "`prenorm_gain_adam_trained_alpha_half`: the sign symmetry, with every gain history invariant under it, "
             "gives them (`PNHalfSG.toG0`)"),
    statement=("alpha = 1/2, TRAINED by Adam, learned norm gains trained by Adam, sign-symmetric history. " + _SEMANTICS + _GAUSS +
               _GAIN + "Statement: as `prenorm_gain_adam_trained_alpha_one` with the engine's alpha = 1/2 scales (blocks' lr "
               "depth^-1/2 width^-1 = `muHalf`, branch multiplier depth^-1/2, the blocks' gains' lr depth^-1/2) and, "
               "for every block, a measure-preserving sign flip of its second init matrix (`BSymAt`) under which the "
               "input, every layer's step and grown part AND every gain vector's step and grown part are invariant "
               "(`GainFix`; measurability `PNMeas`, `GainMeas`): every bound holds with the exponents of "
               "`PreNorm.opsHalf`. " + _SYM_CAVEAT + _GAIN_REL + _SCOPE_GAIN +
               _GAIN_NOTCOV),
    terms=(),
    lean_identity=_adam_binders(_GBIND.format(us="(2 * Rules.Exp.val A r (Rules.PreNorm.depth (-1/2)))") + _MEAS_HYPS + _GSYM,
                           "(Rules.PreNorm.depth (-1/2))", "Rules.TrainedDeep.muHalf") + _HALF_ABS,
)

_BINDERS_MIX = _STACK_BINDERS.replace("{history}", _MUON_HISTORY + """
  ∀ (gb : ℕ → Rules.TrainedDeep.GainVec Ω n) (gf : Rules.TrainedDeep.GainVec Ω n),
  Rules.TrainedDeep.PNGainAdam gb gf ({us}) →""")

PRENORM_GAIN_MUON_TRAINED = Claim(
    name="prenorm_gain_muon_trained",
    bounds=Bounds.UPPER,
    conditional_on=(DRAW_INDEPENDENT_HISTORY,),
    witness=History.DRAW_INDEPENDENT,
    used_by=("solve.evaluate on the pre-norm residual stack with learned RMS-norm gains when the matrices are trained by Muon "
             "and the gains by Adam (HyperP-style mixed optimizers: `Optimizer.structure_for`): alpha = 1 "
             "(`PreNorm.ops`) and alpha = 1/2 (`PreNorm.opsHalf`) under `assumptions.DEPTH_COHERENCE` (HDEPTH) and "
             "HORTH; the third statement takes the sign symmetry, which gives that premise for deterministic histories "
             "(`PNHalfSG.toG0`)"),
    statement=("MIXED optimizers: every matrix trained by Muon (`PNMuon`, executed Newton-Schulz directions of ARBITRARY "
               "matrices, flat operator-norm gains of the engine's scales, as `prenorm_muon_trained_alpha_one`), every "
               "norm gain by Adam (`PNGainAdam`). " + _SEMANTICS + _GAUSS + _GAIN +
               "Three statements. (1) alpha = 1: with "
               "`PNCore0` at the alpha = 1 scales and the squared-gain exponents 0, every tensor's and channel "
               "change's truncated expected mean square of the absorbed network is at most a constant times N^(2 e) "
               "for the exponent e of the evaluation of `PreNorm.ops`, no further hypothesis. (2) alpha = 1/2: with `PNCore0` at the "
               "alpha = 1/2 scales, the squared-gain exponents 2 val depth^(-1/2), and " + _GHDEPTH_TEXT +
               "the same for `PreNorm.opsHalf`. "
               "(3) The same as (2) with `PNHalfG0` replaced by the sign symmetry of every block's second init matrix "
               "(invariance of every step, grown part and gain vector; `PNMeas`, `GainMeas`). " + _SYM_CAVEAT +
               "In all three E fails with probability at most the union bound. " + _GAIN_REL + _SCOPE_GAIN + _GAIN_NOTCOV +
               "Muon on a vector parameter (a gain) is not defined; the gains are an Adam group, the engine's "
               "`Optimizer.structure_for` assignment."),
    terms=(),
    lean_identity=("(" + _BINDERS_MIX.format(kexp="(Rules.PreNorm.depth (-1))", us="0", extra="") + _ONE_ABS + ") ∧ ("
                   + _BINDERS_MIX.format(kexp="(Rules.PreNorm.depth (-1/2))",
                                         us="2 * Rules.Exp.val A r (Rules.PreNorm.depth (-1/2))",
                                         extra=_GHDEPTH) + _HALF_ABS + ") ∧ ("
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
    bounds=Bounds.UPPER,
    witness=History.DRAW_INDEPENDENT,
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
               "(`prenorm_gain_muon_trained`) is instantiated with the nonzero frozen-gradient Muon history of "
               "`prenorm_muon_trained_nonvacuous` (any ks, eps_m >= 0) and the same nonzero gains. Honest limit: the "
               "histories are deterministic and do not depend on the init weights; a gradient-based history is not shown "
               "to satisfy the symmetry (it does not)."),
    terms=(),
    lean_identity=f"""∀ (b1 b2 ε : ℝ) (hf_optimizer_betas : 0 ≤ b1), b1 ^ 2 < b2 →
  ∀ (hf_optimizer_betas : b2 < 1) (hf_nonnegative_eps : 0 ≤ ε), ∀ (t : ℕ) (hd_history_step : 1 ≤ t), ∀ c : ℝ,
  (c ≠ 0 → ∀ (N : ℝ) (hd_scale_base : 0 < N),
    ({_W}.gstep b1 b2 ε t c 0 N ≠ 0 ∧ (∀ (hd_grown_history : 2 ≤ t), {_W}.ggrown b1 b2 ε t c 0 N ≠ 0)) ∧
    ({_W}.gstep b1 b2 ε t c (-(1 / 2)) N ≠ 0 ∧ (∀ (hd_grown_history : 2 ≤ t), {_W}.ggrown b1 b2 ε t c (-(1 / 2)) N ≠ 0))) ∧
  ((Rules.EvaluatesTo 1 Rules.PreNorm.ops Rules.PreNorm.vals ∧ ∀ i (hd_value_index : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r
      ((({_W}.histNet b1 b2 ε t c).absorb (fun _ => {_W}.gainHist b1 b2 ε t c 0) ({_W}.gainHist b1 b2 ε t c 0)).q
        (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i) Rules.PreNorm.vals[i]) ∧
    {_UNION_W}) ∧
  ((Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hd_value_index : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      ((({_W}.histNetH b1 b2 ε t c).absorb (fun _ => {_W}.gainHist b1 b2 ε t c (-(1 / 2))) ({_W}.gainHist b1 b2 ε t c 0)).q
        (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i) Rules.PreNorm.valsHalf[i]) ∧
    {_UNION_W}) ∧
  ∀ (ks : ℕ) (εm : ℝ) (hf_nonnegative_eps : 0 ≤ εm),
  ((Rules.EvaluatesTo 1 Rules.PreNorm.ops Rules.PreNorm.vals ∧ ∀ i (hd_value_index : i < Rules.PreNorm.vals.length),
    Rules.ChangeR {_W}.A {_W}.r
      ((({_W}.muonNet ks εm t c).absorb (fun _ => {_W}.gainHist b1 b2 ε t c 0) ({_W}.gainHist b1 b2 ε t c 0)).q
        (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i) Rules.PreNorm.vals[i]) ∧
    {_UNION_W}) ∧
  ((Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hd_value_index : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r
      ((({_W}.muonNetH ks εm t c).absorb (fun _ => {_W}.gainHist b1 b2 ε t c (-(1 / 2)))
        ({_W}.gainHist b1 b2 ε t c 0)).q
        (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo) {_W}.Lb i) Rules.PreNorm.valsHalf[i]) ∧
    {_UNION_W})""",
)

_EV_W = f"(Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo)"
_US_W = f"(2 * Rules.Exp.val {_W}.A {_W}.r (Rules.PreNorm.depth (-1/2)))"

_MH = f"({_W}.muonNetH ks εm t c)"
_AH = f"({_W}.histNetH b1 b2 ε t c)"
_GB = f"(fun _ => {_W}.gainHist b1 b2 ε t c (-(1 / 2)))"
_GF = f"({_W}.gainHist b1 b2 ε t c 0)"

PRENORM_HDEPTH_TRAINED_NONVACUOUS = Claim(
    name="prenorm_hdepth_trained_nonvacuous",
    bounds=Bounds.UPPER,
    witness=History.DRAW_INDEPENDENT,
    used_by=("the satisfiability of the hypotheses of `prenorm_muon_trained_alpha_half`, "
             "`prenorm_gain_adam_trained_alpha_half` and the HDEPTH statement of `prenorm_gain_muon_trained` on a "
             "growing width-and-depth ray, with NONZERO histories"),
    statement=("The alpha = 1/2 witness network of `prenorm_trained_nonvacuous` (widths and block count Theta(N), "
               "independent standard Gaussian init at the engine's scales, input 1, norm eps 1) with the NONZERO "
               "frozen-gradient histories of `prenorm_muon_trained_nonvacuous` (Muon, `muonNetH`) and "
               "`prenorm_trained_nonvacuous_history_half` (Adam, `histNetH`), and the nonzero Adam gain histories of "
               "`prenorm_gain_trained_nonvacuous` (`gainHist`), any t >= 1 steps. Every history is deterministic, so "
               "every block's second matrix has the sign symmetry and `pnHalf_of_sym` / `PNHalfSG.toG0` give "
               "`PNHalf0` and `PNHalfG0`: HORTH, and HDEPTH with kappa = 1, R = 0 (asserted as <=; the init-map parts are "
               "in fact exactly orthogonal over depth, `E_ms_Sw`). For c ≠ 0 every step of both matrix histories and of the "
               "blocks' gain history is nonzero at every width N > 0. The stated "
               "hypotheses (base, Gaussian law, optimizer forms, HDEPTH, HORTH) hold and the conclusions follow; the "
               "Gaussian inputs' measurability and independence hold only through the witness construction. Honest "
               "limit: the histories are deterministic; this does not show that a gradient-based trajectory satisfies "
               "HDEPTH, and it does not show that the init-map parts' mean squares (the right side of HDEPTH) are "
               "nonzero."),
    terms=(),
    lean_identity=f"""∀ (ks : ℕ) (εm : ℝ) (hf_nonnegative_eps : 0 ≤ εm),
  ∀ (b1 b2 ε : ℝ) (hf_optimizer_betas : 0 ≤ b1), b1 ^ 2 < b2 →
  ∀ (hf_optimizer_betas : b2 < 1) (hf_nonnegative_eps : 0 ≤ ε),
  ∀ (t : ℕ) (hd_history_step : 1 ≤ t), ∀ c : ℝ,
  Rules.TrainedDeep.PNCore0 {_MH} {_W}.Lb {_W}.A {_W}.r (Rules.PreNorm.depth (-1/2)) ∧
  Rules.TrainedDeep.PNMuon {_MH} {_W}.A {_W}.r {_US_W} ∧
  Rules.TrainedDeep.PNIsGauss {_MH} {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  Rules.TrainedDeep.PNBase0 {_AH} {_W}.Lb {_W}.A {_W}.r Rules.TrainedDeep.muHalf (Rules.PreNorm.depth (-1/2)) ∧
  Rules.TrainedDeep.PNIsGauss {_AH} {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo ∧
  Rules.TrainedDeep.PNGainAdam {_GB} {_GF} {_US_W} ∧
  Rules.TrainedDeep.PNHalf0 {_MH} {_W}.Lb {_EV_W} ∧
  Rules.TrainedDeep.PNHalfG0 {_AH} {_W}.Lb {_EV_W} {_GB} {_GF} ∧
  Rules.TrainedDeep.PNHalfG0 {_MH} {_W}.Lb {_EV_W} {_GB} {_GF} ∧
  (c ≠ 0 → ∀ (N : ℝ) (hd_scale_base : 0 < N),
    ({_W}.Hist.muon ks εm t c (-(1 / 2))).stE N ≠ 0 ∧ ({_W}.Hist.muon ks εm t c (-(1 / 2))).stA N ≠ 0 ∧
    ({_W}.Hist.muon ks εm t c (-(1 / 2))).stB N ≠ 0 ∧ ({_W}.Hist.muon ks εm t c (-(1 / 2))).stO N ≠ 0 ∧
    ({_W}.Hist.adamHalf b1 b2 ε t c).stE N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).stA N ≠ 0 ∧
    ({_W}.Hist.adamHalf b1 b2 ε t c).stB N ≠ 0 ∧ ({_W}.Hist.adamHalf b1 b2 ε t c).stO N ≠ 0 ∧
    {_W}.gstep b1 b2 ε t c (-(1 / 2)) N ≠ 0) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hd_value_index : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r ({_MH}.q {_EV_W} {_W}.Lb i) Rules.PreNorm.valsHalf[i]) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hd_value_index : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r (({_AH}.absorb {_GB} {_GF}).q {_EV_W} {_W}.Lb i) Rules.PreNorm.valsHalf[i]) ∧
  (Rules.EvaluatesTo 1 Rules.PreNorm.opsHalf Rules.PreNorm.valsHalf ∧ ∀ i (hd_value_index : i < Rules.PreNorm.valsHalf.length),
    Rules.ChangeR {_W}.A {_W}.r (({_MH}.absorb {_GB} {_GF}).q {_EV_W} {_W}.Lb i) Rules.PreNorm.valsHalf[i])""",
)


# ---------------------------------------------------------------------------------------------------------------------
# the sublayer stack on a sequence stream and the attention sublayer's bounds
# ---------------------------------------------------------------------------------------------------------------------

_SUB = (
    "SUBLAYER STACK on T tokens of width n (`Sub`, `substate`): a sublayer maps the stream x and the stream's change s "
    "(carried in the prop channel) to its output b(x) and the three channels of its change db(x, s) (shared, local, "
    "prop); this family keeps THREE channels: its prop channel is the exact change f(x + s; θ') - f(x; θ') through the "
    "trained point, the engine's prop and prop_grown merged, so its bounds hold for their sum, not for the two channels "
    "the engine reads separately; the stream obeys x_(l+1) = x_l + k b_l(x_l), s_(l+1) = s_l + k (db_l,S + db_l,L + "
    "db_l,P)(x_l, s_l), as in `PNNet.state`. The norm `mxs` is the largest token mean square (the prefix maximum at the "
    "last position). The FOUR POINTWISE BOUNDS of sublayer l along the realised trajectory (`SubOK`): mxs b <= F, mxs "
    "db_S <= U0, mxs db_L <= U1 and the prop channel's LIPSCHITZ bound "
    "mxs db_P <= Λ mxs s. ")

SUBSTACK_STREAM_BOUND = Claim(
    name="substack_stream_bound",
    bounds=Bounds.UPPER,
    used_by=("the depth recursion of the residual rules (the sweep's stream loop) for a stack whose blocks are "
             "ARBITRARY sublayers (attention, MLP, ...) with the coherent reading of the propagated change over depth "
             "(the tied reading of the stated depth-coherence policy, the worst case, exact at alpha = 1)"),
    statement=("Deterministic, pointwise (one draw, one width). " + _SUB + "Statement: (1) the stream's change through L sublayers "
               "obeys the discrete Gronwall inequality with the COHERENT depth sums (Cauchy-Schwarz, every channel, no orthogonality): if "
               "every sublayer l < L satisfies its four bounds whenever the stream's changes before it are all at most S0, and "
               "(4 mxs s_0 + 4 c2) exp(4 c1) <= S0 with c1 >= k² L² Λ and c2 >= k² L² (U0 + U1), then mxs s_j <= (4 mxs s_0 + 4 c2) "
               "exp(4 c1) for every j <= L: uniform in the depth when k² L² = O(1) (alpha = 1: k = c/L) and the constants are O(1). "
               "(2) the base-point stream stays bounded, mxs x_j <= 2 mxs x_0 + 2 k² L² F, when the output bound holds. alpha = 1/2 is "
               "not covered (it needs the incoherence of the propagated changes, `prenorm_transformer_alpha_half_trained`)."),
    terms=(),
    lean_identity="""(∀ (T n : ℕ) (S : ℕ → Rules.TrainedDeep.Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (F U0 U1 Λ S0 c1 c2 : ℝ) (L : ℕ)
    (hr_at_least_one_term : 0 < L) (hd_channel_bound : 0 ≤ U0) (hd_channel_bound : 0 ≤ U1) (hd_channel_bound : 0 ≤ Λ)
    (hd_depth_envelope : k ^ 2 * (L : ℝ) ^ 2 * Λ ≤ c1)
    (hd_depth_envelope : k ^ 2 * (L : ℝ) ^ 2 * (U0 + U1) ≤ c2),
    (4 * Rules.TrainedDeep.mxs T n s0 + 4 * c2) * Real.exp (4 * c1) ≤ S0 →
    (∀ l < L, (∀ l' ≤ l, Rules.TrainedDeep.mxs T n (Rules.TrainedDeep.subs S k x0 s0 l') ≤ S0) →
      Rules.TrainedDeep.SubOK S k x0 s0 F U0 U1 Λ l) →
    ∀ j (hd_layer_index : j ≤ L), Rules.TrainedDeep.mxs T n (Rules.TrainedDeep.subs S k x0 s0 j) ≤
      (4 * Rules.TrainedDeep.mxs T n s0 + 4 * c2) * Real.exp (4 * c1)) ∧
  (∀ (T n : ℕ) (S : ℕ → Rules.TrainedDeep.Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (F U0 U1 Λ : ℝ) (L : ℕ)
    (hd_channel_bound : 0 ≤ F),
    (∀ l < L, Rules.TrainedDeep.SubOK S k x0 s0 F U0 U1 Λ l) → ∀ j (hd_layer_index : j ≤ L),
      Rules.TrainedDeep.mxs T n (Rules.TrainedDeep.subx S k x0 s0 j) ≤
        2 * Rules.TrainedDeep.mxs T n x0 + 2 * (k ^ 2 * ((L : ℝ) ^ 2 * F)))""",
)

ATTENTION_OPS_GLOBAL = Claim(
    name="attention_ops_global",
    used_by=("the attention sublayer's four bounds (`attention_sublayer_bounds`): the executed RMS norm and causal softmax are "
             "globally Lipschitz, so the bounds need no ball on the stream's change"),
    statement=("Deterministic, global. (1) The executed RMS norm (`Ops.rmsnorm`, eps inside the square root) with eps > 0 is "
               "1/sqrt(eps)-Lipschitz in the mean-square norm: ms(N(x) - N(y)) <= ms(x - y) / eps for all x, y (its derivative has "
               "eigenvalues 1/r and eps/r^3, r = sqrt(ms x + eps) >= sqrt(eps)). "
               "(2) The executed causal softmax row (`Ops.causalSoftmaxRow`) is 1/2-oscillation Lipschitz from the scores' sup to the "
               "weights' l1: if the score change d lies in [m, M] on the unmasked keys j <= i, then "
               "sum_j |softmax_i(a + d)_j - softmax_i(a)_j| <= (M - m)/2, for every prefix length (mean value theorem; the derivative "
               "is a mean absolute deviation, at most sqrt(Var) <= (M - m)/2)."),
    terms=(),
    lean_identity="""(∀ (n : ℕ) (eps : ℝ), 0 < eps → ∀ (x y : Fin n → ℝ),
    Rules.TrainedDeep.ms n (fun i => Ops.rmsnorm eps x i - Ops.rmsnorm eps y i) ≤
      Rules.TrainedDeep.ms n (fun i => x i - y i) / eps) ∧
  (∀ (T : ℕ) (i : Fin T) (a d : Fin T → ℝ) (m M : ℝ)
    (hd_step_envelope : ∀ j ≤ i, m ≤ d j ∧ d j ≤ M),
    ∑ j, |Ops.causalSoftmaxRow i (fun k => a k + d k) j - Ops.causalSoftmaxRow i a j| ≤ (M - m) / 2)""",
)

_ATTN = (
    "The ATTENTION SUBLAYER (`attnSub`, built from the shipped ops: u_j = rmsnormGain(eps, g, x_j); per head h of a layout "
    "e : Fin n ≃ Fin H × Fin D the scores `contract κ` of the slices of the query and key FEATURES fq(linear(kq, W_q) u_i) and "
    "fk(linear(kk, W_k) u_j), the weights `causalSoftmax`, the output `attendMap` of the slices of linear(kv, W_v) u_j; output "
    "linear(ko, W_o) of the merged heads) from a base point θ = (g, W_q, W_k, W_v, W_o, fq, fk) to a trained point θ': output "
    "f(x; θ); shared channel the O and V steps, local channel the Q (matrix and feature map), K and gain steps, by the "
    "hybrids θ -> O' -> (O', V') -> (O', V', Q', fq') -> (O', V', Q', K', fq', fk') -> θ'; prop channel f(x + s; θ') - f(x; θ'). "
    "The feature maps are the identity (plain attention) or QK-norm (`qkNorm`, a per-head rmsnormGain with one gain over "
    "the head dimension, as `deep_transformer`'s q_norm / k_norm); the bounds read them only through ρ (ms f(x) <= ρ² ms x and "
    "ms(f x - f y) <= ρ² ms(x - y), `FeatG`) and μ (ms(f' x - f x) <= μ² ms x, `FeatS`). ENVELOPES (`AttnEnv`): eps > 0, the "
    "gains at most G and their step at most δg entrywise, every matrix (with its factor) of θ' and W_k, W_v, W_o of θ with "
    "squared gain at most a² (ms(k W x) <= a² ms x; a = aq, ak, av, ao), every step with squared gain at most δ² (δq, δk, δv, "
    "δo), the four feature maps within ρ and their steps within μ. With ν = |κ| n (ν = H for κ = 1/D), "
    "mv(a, δ) = 2 μ² a² + 2 ρ² δ² and KU = 2 H ao² av² (1 + 4 ν² ρ⁴ aq² ak² G⁴): F = H ao² av² G², U0 = 2 H G² (δo² av² + "
    "ao² δv²), U1 = 3 (H ao² av² ν² ρ² G⁶ (ak² mv(aq, δq) + aq² mv(ak, δk)) + KU δg²), Λ = KU G²/eps. ")

ATTENTION_SCORE_FEATURES = Claim(
    name="attention_score_features",
    bounds=Bounds.UPPER,
    used_by=("the attention sublayer's bounds (`attention_sublayer_bounds`) for plain attention and for QK-norm "
             "(`deep_transformer(qk_norm=True)`): the constants ρ and μ of the two score feature maps"),
    statement=("Deterministic, global. (1) The identity is a score feature map with ρ = 1 and step μ = 0. (2) QK-NORM "
               "(`qkNorm e eps γ`: the executed rmsnormGain(eps, γ) on every head's D coordinates, one gain vector γ over the head "
               "dimension shared by the heads) with eps > 0 and |γ| <= Γ has ρ = Γ/sqrt(eps) (RMSNorm is 1/sqrt(eps)-Lipschitz, "
               "`attention_ops_global`, and maps 0 to 0, so the size bound follows from the Lipschitz bound), and a gain step "
               "|γ' - γ| <= δ moves the feature by μ = δ/sqrt(eps) (ms rmsnorm(x) <= ms x / eps). Per-head bounds sum to the "
               "mean-square bounds over the n coordinates."),
    terms=(),
    lean_identity="""(∀ n : ℕ, Rules.TrainedDeep.FeatG n id 1 ∧ Rules.TrainedDeep.FeatS n id id 0) ∧
  ∀ (n H D : ℕ) (e : Fin n ≃ Fin H × Fin D) (eps : ℝ), 0 < eps → ∀ (γ γ' : Fin D → ℝ) (Γ δ : ℝ)
    (hd_entry_envelope : ∀ o, |γ o| ≤ Γ) (hd_entry_envelope : ∀ o, |γ' o - γ o| ≤ δ),
    Rules.TrainedDeep.FeatG n (Rules.TrainedDeep.qkNorm e eps γ) (Γ / Real.sqrt eps) ∧
      Rules.TrainedDeep.FeatS n (Rules.TrainedDeep.qkNorm e eps γ) (Rules.TrainedDeep.qkNorm e eps γ') (δ / Real.sqrt eps)""",
)

ATTENTION_SUBLAYER_BOUNDS = Claim(
    name="attention_sublayer_bounds",
    bounds=Bounds.UPPER,
    used_by=("the depth recursion of the residual rules for a stack with causal pre-norm attention (plain or QK-norm) and a "
             "fixed head count: the sublayer supplies the four bounds of `substack_stream_bound` with constants independent of "
             "sequence length and depth, and of width when ν = |κ| n stays bounded (the engine's score multiplier n^-1 at a "
             "fixed head count; not 1/sqrt(D))"),
    statement=("Deterministic, global in the stream and its change (no ball), fixed head count. " + _ATTN + "Statement, for every "
               "stream x, change s and position i: the three channels (prop merging the engine's prop and prop_grown) "
               "sum EXACTLY to f(x + s; θ') - f(x; θ) (telescope); ms f_i <= F; ms db_S,i <= U0; ms db_L,i <= U1; and "
               "in the PREFIX norm, if ms s_j <= D for every j <= i then ms db_P,i <= Λ D (a bound in s_i alone is "
               "false: earlier keys and values move output i). Proof: RMSNorm and softmax global Lipschitz "
               "(`attention_ops_global`), the value route (a causal row combines vectors without growth) and the "
               "probability route (a row change of l1 size Δ combines them into at most Δ times their size), the score "
               "change by Cauchy-Schwarz per head through the feature maps' constants. The value routes cost a factor H "
               "(each head attends to its own positions): a growing head count at fixed head size is NOT covered "
               "(`deep_transformer`'s default scale_heads=True), and with the 1/sqrt(D) score scale ν = H sqrt(D) grows "
               "with "
               "width. The envelopes are discharged for trained networks in `prenorm_transformer_trained_alpha_one`."),
    terms=(),
    lean_identity="""∀ (T n H D : ℕ) (c : Rules.TrainedDeep.AttnCfg) (e : Fin n ≃ Fin H × Fin D) (θ θ' : Rules.TrainedDeep.AttnPar n)
    (K : Rules.TrainedDeep.AttnConst), Rules.TrainedDeep.AttnEnv c θ θ' K → ∀ (x s : Fin T → Fin n → ℝ) (i : Fin T),
  (∀ a, (Rules.TrainedDeep.attnSub c e θ θ').db x s 0 i a + (Rules.TrainedDeep.attnSub c e θ θ').db x s 1 i a
      + (Rules.TrainedDeep.attnSub c e θ θ').db x s 2 i a
    = Rules.TrainedDeep.attn c e θ' (fun j b => x j b + s j b) i a - Rules.TrainedDeep.attn c e θ x i a) ∧
  Rules.TrainedDeep.ms n ((Rules.TrainedDeep.attnSub c e θ θ').b x i) ≤ K.F H ∧
  Rules.TrainedDeep.ms n ((Rules.TrainedDeep.attnSub c e θ θ').db x s 0 i) ≤ K.U0 H ∧
  Rules.TrainedDeep.ms n ((Rules.TrainedDeep.attnSub c e θ θ').db x s 1 i) ≤ K.U1 c n H ∧
  ∀ (Dv : ℝ) (hd_norm_envelope : ∀ j ≤ i, Rules.TrainedDeep.ms n (s j) ≤ Dv),
    Rules.TrainedDeep.ms n ((Rules.TrainedDeep.attnSub c e θ θ').db x s 2 i) ≤ K.Λ c n H * Dv""",
)

MLP_SUBLAYER_BOUNDS = Claim(
    name="mlp_sublayer_bounds",
    bounds=Bounds.UPPER,
    used_by=("the depth recursion of the residual rules for the MLP sublayer of a pre-norm transformer "
             "(`deep_transformer`'s ln_mlp, W_up, gelu, W_down), as an EXACT sublayer: the trained network's executed change, "
             "not the engine's channel model"),
    statement=("Deterministic, global, per token. The MLP SUBLAYER (`mlpSub`: f(x; θ) = linear(kb, W_down) φ(linear(ka, W_up) "
               "rmsnormGain(eps, g, x)) on every token, θ = (g, W_up, W_down)) from θ to θ', with its whole own change "
               "f(x; θ') - f(x; θ) in the shared channel, local channel 0, prop channel f(x + s; θ') - f(x; θ') (the "
               "engine's prop and prop_grown merged): the channels sum EXACTLY to f(x + s; θ') - f(x; θ). ACTIVATIONS "
               "(`ActOK φ Lφ`): |φ a| <= |a| and Lφ-Lipschitz; the executed relu (Lφ = 1) and gelu (exact erf form, Lφ "
               "= 5/4) qualify. ENVELOPES (`MlpEnv`): eps > 0, gains at most G, gain step at most δg, W_up and W_down "
               "of θ and θ' with squared gains aA², aB², their steps δA², δB². Statement: for every stream and change, "
               "mxs f <= F = aB² aA² G², mxs db_S <= U0 = 2 G² δB² aA² + 2 aB² Lφ² (2 G² δA² + 2 aA² δg²), "
               "db_L = 0, mxs db_P <= Λ mxs s with Λ = aB² Lφ² aA² G²/eps (`SubBound`)."),
    terms=(),
    lean_identity="""(Rules.TrainedDeep.ActOK (Ops.relu : ℝ → ℝ) 1 ∧ Rules.TrainedDeep.ActOK (Ops.gelu : ℝ → ℝ) (5 / 4)) ∧
  ∀ (T n m : ℕ) (c : Rules.TrainedDeep.MlpCfg) (φ : ℝ → ℝ) (θ θ' : Rules.TrainedDeep.MlpPar n m)
    (K : Rules.TrainedDeep.MlpConst), Rules.TrainedDeep.MlpEnv c φ θ θ' K →
  (∀ (x s : Fin T → Fin n → ℝ) (i : Fin T) (a : Fin n),
    (Rules.TrainedDeep.mlpSub c φ θ θ').db x s 0 i a + (Rules.TrainedDeep.mlpSub c φ θ θ').db x s 1 i a
      + (Rules.TrainedDeep.mlpSub c φ θ θ').db x s 2 i a
    = Rules.TrainedDeep.mlp c φ θ' (fun b => x i b + s i b) a - Rules.TrainedDeep.mlp c φ θ (x i) a) ∧
  Rules.TrainedDeep.SubBound (T := T) (Rules.TrainedDeep.mlpSub c φ θ θ') K.F K.U0 0 (K.Λ c)""",
)

_TF = (
    "`PNTf` is the exact fixed-head pre-norm attention/MLP stack. `PTAdamW` assumes the engine's α=1 fixed-head scales, "
    "positive norm and Adam epsilons, bounded AdamW schedules, and Gaussian initialization on `PTEvent`. ")

PRENORM_TRANSFORMER_TRAINED_ALPHA_ONE = Claim(
    name="prenorm_transformer_trained_alpha_one",
    bounds=Bounds.UPPER,
    used_by=("solve.evaluate on `deep_transformer(scale_heads=False)` (plain or QK-norm attention, fixed head count, gelu "
             "MLP) at alpha = 1 under Adam with the engine's weight decay: the engine's exponents (score factor n^-1, residual "
             "L^-1, block init n^-1/2, lr n^-1 and decay n, gains' lr and decay 1) keep the trained network's residual stream "
             "within O(1) of its init stream, uniformly in width, depth and sequence length (the stability half of the "
             "maximal-update rule; a lower bound is not claimed)"),
    statement=("alpha = 1, trained by AdamW, Gaussian init, the executed trained network. " + _TF +
               "The init stream and its displacement after fixed training time are bounded uniformly in width, depth, "
               "sequence length, the draw on `PTEvent`, and bounded inputs; the stated Gaussian tail bounds the event's "
               "complement. The constants are not numerically useful. Growing heads, alpha = 1/2, other optimizers, RoPE, "
               "the readout, the loss, and training time growing with width or depth are not covered."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m D : ℝ → ℕ) (H : ℕ) (Mt : Rules.TrainedDeep.PNTf Ω d0 n m H D) (Lb : ℝ → ℕ),
  Rules.TrainedDeep.PTAdamW Mt Lb A r (Rules.PreNorm.width (-1)) (Rules.PreNorm.depth (-1)) 0 →
  ∀ (Z : Rules.TrainedDeep.PTZ Ω d0 n m) (hd_scaled_draws : Rules.TrainedDeep.PTIsGauss Mt Lb Z),
  Rules.TrainedDeep.PTLaw Lb Z → ∀ Cx : ℝ,
  (∃ S Xs : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ Rules.TrainedDeep.PTEvent Lb Z N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ),
    (∀ i, Rules.TrainedDeep.ms (d0 N) (X i) ≤ Cx) → ∀ j ≤ 2 * Lb N,
      Rules.TrainedDeep.mxs T (n N) (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a) ≤ S ∧
        Rules.TrainedDeep.mxs T (n N) (Mt.fwd false N ω X j) ≤ Xs) ∧
  ∀ N : ℝ, volume (Rules.TrainedDeep.PTEvent Lb Z N)ᶜ ≤ Rules.TrainedDeep.gtail (d0 N) (n N)
    + (Lb N : ENNReal) * (4 * Rules.TrainedDeep.gtail (n N) (n N) + 2 * Rules.TrainedDeep.gtail (n N) (m N))""",
)

_TW = "Rules.TrainedDeep.TfWitness"

PRENORM_TRANSFORMER_HYPOTHESES_SATISFIABLE = Claim(
    name="prenorm_transformer_hypotheses_satisfiable",
    used_by=("the satisfiability of `prenorm_transformer_trained_alpha_one`'s hypotheses on a ray where width and depth grow, "
             "for AdamW on any gradients"),
    statement=("For every fixed head count H >= 1, plain or QK-norm attention (eps > 0), every activation of `ActOK` (relu, "
               "gelu), Adam's betas and positive eps, t >= 1 steps, learning-rate and decay constants c, w with "
               "0 <= c w <= 2 and EVERY "
               "gradient family (`TfWitness.Grad`: "
               "the gradient sequence of every entry of every layer and gain vector, any dependence on the draw, so the "
               "real training gradients included), the witness transformer (`TfWitness.net`: width n = m = H (ceil(N) + 1), "
               "L = ceil(N) + 1 blocks, one input feature, independent standard Gaussian init at the engine's scales, score "
               "multiplier 1/n, branch multiplier N^-1, eps 1, t AdamW steps on the gradients with learning rate c N^-1 and decay "
               "w N for every block matrix, c and w for the embedding and every gain) satisfies every hypothesis, so the "
               "upper-bound theorem applies to it. Without decay on the frozen gradient 1 with c != 0, one Wq entry and "
               "one QK gain entry (unused by plain attention) have nonzero steps at every width. This establishes hypothesis "
               "satisfiability, not a positive stream displacement."),
    terms=(),
    lean_identity=f"""∀ (H : ℕ) (hr_at_least_one_term : 0 < H) (b1 b2 ε : ℝ) (hf_optimizer_betas : 0 ≤ b1),
  b1 ^ 2 < b2 → ∀ (hf_optimizer_betas : b2 < 1), 0 < ε → ∀ (t : ℕ) (hd_history_step : 1 ≤ t),
  ∀ (c w : ℝ) (qk : Option ℝ), (∀ e, qk = some e → 0 < e) → ∀ (φ : ℝ → ℝ) (Lφ : ℝ), Rules.TrainedDeep.ActOK φ Lφ →
  ∀ Cx : ℝ,
  (c ≠ 0 → ∀ (N : ℝ) (hd_scale_base : 0 < N), ∀ (ω : {_TW}.Om H N) (i j : Fin ({_TW}.nW H N)) (o : Fin ({_TW}.Dh N)),
    (({_TW}.net H b1 b2 ε t c 0 qk φ ({_TW}.frozen H)).Wq 0).ΔW N ω i j ≠ 0 ∧
    (({_TW}.net H b1 b2 ε t c 0 qk φ ({_TW}.frozen H)).gq 0).Δ N ω o ≠ 0) ∧
  ∀ g : {_TW}.Grad H, 0 ≤ c * w → c * w ≤ 2 →
  (∃ S Xs : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ Rules.TrainedDeep.PTEvent Rules.TrainedDeep.Witness.Lb ({_TW}.zs H) N,
    ∀ (T : ℕ) (X : Fin T → Fin (Rules.TrainedDeep.Witness.d0 N) → ℝ),
    (∀ i, Rules.TrainedDeep.ms (Rules.TrainedDeep.Witness.d0 N) (X i) ≤ Cx) → ∀ j ≤ 2 * Rules.TrainedDeep.Witness.Lb N,
      Rules.TrainedDeep.mxs T ({_TW}.nW H N) (fun i a => ({_TW}.net H b1 b2 ε t c w qk φ g).fwd true N ω X j i a
        - ({_TW}.net H b1 b2 ε t c w qk φ g).fwd false N ω X j i a) ≤ S ∧
      Rules.TrainedDeep.mxs T ({_TW}.nW H N) (({_TW}.net H b1 b2 ε t c w qk φ g).fwd false N ω X j) ≤ Xs) ∧
  ∀ N : ℝ, volume (Rules.TrainedDeep.PTEvent Rules.TrainedDeep.Witness.Lb ({_TW}.zs H) N)ᶜ ≤
    Rules.TrainedDeep.gtail (Rules.TrainedDeep.Witness.d0 N) ({_TW}.nW H N)
      + (Rules.TrainedDeep.Witness.Lb N : ENNReal) * (4 * Rules.TrainedDeep.gtail ({_TW}.nW H N) ({_TW}.nW H N)
        + 2 * Rules.TrainedDeep.gtail ({_TW}.nW H N) ({_TW}.nW H N))""",
)

SUBSTACK_NONVACUOUS = Claim(
    name="substack_nonvacuous",
    used_by=("the satisfiability of the hypotheses of `substack_stream_bound` on a ray where width, length and depth grow"),
    statement=("The NORM-ONLY sublayer b(x) = c rmsnorm_eps(x) per token (prop change c (rmsnorm(x + v) - rmsnorm(x)), shared and "
               "local changes zero; nonlinear, nonzero) satisfies the four bounds along every trajectory at every width n and length T "
               "with (F, U0, U1, Λ) = (c², 0, 0, 4 c² / eps) (`ms_rmsnorm_change`), so with the multiplier k = 1/L (alpha = 1) all "
               "hypotheses of `substack_stream_bound` hold for every n, T and depth L >= 1 with the SAME constants, and the stream's "
               "change obeys mxs s_j <= 4 mxs s_0 exp(16 c² / eps) for all j <= L, uniformly in the depth."),
    terms=(),
    lean_identity="""∀ (T n L : ℕ) (hr_at_least_one_term : 0 < L), ∀ (eps : ℝ), 0 < eps → ∀ (c : ℝ) (x0 s0 : Fin T → Fin n → ℝ),
  ∀ j (hd_layer_index : j ≤ L),
  Rules.TrainedDeep.mxs T n (Rules.TrainedDeep.subs (fun _ => Rules.TrainedDeep.normSub T n eps c) (1 / (L : ℝ)) x0 s0 j) ≤
    (4 * Rules.TrainedDeep.mxs T n s0 + 4 * 0) * Real.exp (4 * (c ^ 2 * (4 / eps)))""",
)

_HALF = (
    "Over L exact sublayers with branch multiplier k, base stream x_l, change s_l (`subx`, `subs`), PREFIX incoherence of "
    "changes v_l with constant K (`Prefix`) is k² mxs(Σ_{l<j} v_l) <= (K/L) Σ_{l<j} mxs s_l for every j <= L. ")

PRENORM_TRANSFORMER_ALPHA_HALF_REDUCTION = Claim(
    name="prenorm_transformer_alpha_half_reduction",
    used_by=("the independent reading of untied propagated changes (`rules.depth_coherence`, stated "
             "`assumptions.DEPTH_COHERENCE`) on `deep_transformer` at alpha = 1/2: the hypotheses that reading stands for "
             "on the exact transformer"),
    statement=("Deterministic, one draw and input, the exact transformer `PNTf` (any training history). " + _HALF +
               "If the own channels' depth sums k² mxs(Σ db_S) + k² mxs(Σ db_L) are at most c2 at every partial depth, the "
               "INIT sublayers on the moved inputs, Q_l = out_l^init(x_l^trained) - out_l^init(x_l^init), are prefix-"
               "incoherent with K0, and every sublayer's remainder (its prop change minus γ Q_l, one scalar γ for all "
               "sublayers) obeys mxs <= R mxs s_l with k² L² R <= KE, then the trained stream's displacement is at most "
               "(4 mxs s_0 + 4 c2) exp(4 (2 γ² K0 + 2 KE)) at every sublayer. None of c2, K0, KE is bounded here. "
               "R = O(1/L) needs steps O(L^-1/2) and second-order smoothness; under the engine's alpha = 1/2 decay "
               "(lr wd depth-independent) it fails: decaying W_o, W_v alone gives exactly (P_o P_v - γ) Q_l, the other "
               "decays are O(1) and not multiples of Q_l. `prenorm_transformer_alpha_half_trained` avoids the split."),
    terms=(),
    lean_identity="""∀ (Ω : ℝ → Type) (d0 n m D : ℝ → ℕ) (H : ℕ) (Mt : Rules.TrainedDeep.PNTf Ω d0 n m H D) (N : ℝ) (ω : Ω N)
    (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ) (L : ℕ) (hr_at_least_one_term : 0 < L), ∀ (c2 γ K0 R KE : ℝ)
    (hd_channel_bound : 0 ≤ K0) (hd_channel_bound : 0 ≤ R)
    (hd_depth_envelope : Mt.kres N ^ 2 * (L : ℝ) ^ 2 * R ≤ KE),
  (∀ j ≤ L, Mt.kres N ^ 2 * Rules.TrainedDeep.mxs T (n N) (Rules.TrainedDeep.subsum (Mt.blocks T N ω) (Mt.kres N)
      (Mt.emb false N ω X) (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j 0)
    + Mt.kres N ^ 2 * Rules.TrainedDeep.mxs T (n N) (Rules.TrainedDeep.subsum (Mt.blocks T N ω) (Mt.kres N)
      (Mt.emb false N ω X) (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) j 1) ≤ c2) →
  Rules.TrainedDeep.Prefix (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
    (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a)
    (fun l i a => Mt.out false T N ω l (Mt.fwd true N ω X l) i a - Mt.out false T N ω l (Mt.fwd false N ω X l) i a)
    L K0 →
  (∀ l < L, Rules.TrainedDeep.mxs T (n N) (Rules.TrainedDeep.remProp (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X)
      (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) γ l)
    ≤ R * Rules.TrainedDeep.mxs T (n N) (fun i a => Mt.fwd true N ω X l i a - Mt.fwd false N ω X l i a)) →
  ∀ j (hd_layer_index : j ≤ L), Rules.TrainedDeep.mxs T (n N) (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a)
    ≤ (4 * Rules.TrainedDeep.mxs T (n N) (fun i a => Mt.emb true N ω X i a - Mt.emb false N ω X i a) + 4 * c2)
      * Real.exp (4 * (2 * γ ^ 2 * K0 + 2 * KE))""",
)

ALPHA_HALF_CERTIFICATE_DEPTH = Claim(
    name="alpha_half_certificate_depth",
    used_by=("which incoherence hypothesis the alpha = 1/2 reading may rest on: the Gram certificate lambda_max(B) <= K/L "
             "(`docs/research/hdepth_one_step.md`, tenth follow-up) is not depth-uniform at a fixed width; the prop "
             "channel's prefix bound of `prenorm_transformer_alpha_half_trained` is the target"),
    statement=("Deterministic. For L sequences u_l of T tokens of width n (u_l = Q_l / D_l, the input-normalised propagated "
               "changes, B_ij = <u_i, u_j> over all tokens and features), if every weighting obeys |Σ y_l u_l|² <= (K/L) "
               "Σ y_l² (lambda_max(B) <= K/L) and tr B = Σ |u_l|² >= β > 0, then L <= K T n / β (B has rank <= T n). A "
               "non-lazy stack (tr B of order one) meets the certificate at a fixed T n only up to depth O(T n)."),
    terms=(),
    lean_identity="""∀ (T n L : ℕ) (hr_at_least_one_term : 0 < L), ∀ (u : ℕ → Fin T → Fin n → ℝ) (K β : ℝ), 0 < β →
  β ≤ ∑ l ∈ Finset.range L, Rules.TrainedDeep.fro T n (u l) →
  (∀ y : ℕ → ℝ, Rules.TrainedDeep.fro T n (fun i a => ∑ l ∈ Finset.range L, y l * u l i a)
    ≤ K / L * ∑ l ∈ Finset.range L, y l ^ 2) →
  (L : ℝ) ≤ K * T * n / β""",
)

ALPHA_HALF_PREFIX_FROM_CROSS = Claim(
    name="alpha_half_prefix_from_cross",
    used_by=("a width-first sufficient condition for the prefix bounds of `prenorm_transformer_alpha_half_trained` "
             "(the prop channel, `tf_trained_half_cross`) and `prenorm_transformer_alpha_half_reduction` (the init "
             "maps); measured as `b_cum` in experiments/attention_coherence.py"),
    statement=("Deterministic, any exact sublayer stack (`Sub`), one draw, any changes v_l. " + _HALF + "Write q_j = k v_j "
               "at token i and S_j = Σ_{l<j} q_l. If at every token ms(q_j) <= (a/L) mxs s_j and the cumulative cross "
               "terms obey Σ_{j<J} <S_j, q_j>_n <= (b/L) Σ_{j<J} √(mxs s_j) √(ms S_j) for every J <= L, then v is "
               "prefix-incoherent with K = (b + √(b² + a))², the root of K = a + 2 b √K (`prefix_closure`: the earlier "
               "prefixes sum to at most K Σ mxs s, and 2 d √X <= r d² + X/r). The condition matches the width-first drift "
               "picture (per-block correlation O(k)); at a fixed width its first terms fluctuate like √(a L)/J, so a "
               "depth-uniform b is a width-first hypothesis. Not proved for gradient histories."),
    terms=(),
    lean_identity="""∀ (T n : ℕ) (S : ℕ → Rules.TrainedDeep.Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ)
    (v : ℕ → Fin T → Fin n → ℝ) (L : ℕ) (hr_at_least_one_term : 0 < L), ∀ (a b : ℝ)
    (hd_channel_bound : 0 ≤ a), 0 ≤ b →
  (∀ j < L, ∀ i, Rules.TrainedDeep.ms n (fun c => k * v j i c)
    ≤ a / L * Rules.TrainedDeep.mxs T n (Rules.TrainedDeep.subs S k x0 s0 j)) →
  (∀ J ≤ L, ∀ i, ∑ j ∈ Finset.range J, Rules.TrainedDeep.crossN (fun c => ∑ l ∈ Finset.range j, k * v l i c)
      (fun c => k * v j i c)
    ≤ b / L * ∑ j ∈ Finset.range J, Real.sqrt (Rules.TrainedDeep.mxs T n (Rules.TrainedDeep.subs S k x0 s0 j))
      * Real.sqrt (Rules.TrainedDeep.ms n (fun c => ∑ l ∈ Finset.range j, k * v l i c))) →
  Rules.TrainedDeep.Prefix S k x0 s0 v L ((b + Real.sqrt (b ^ 2 + a)) ^ 2)""",
)

_OWN = """(∀ j ≤ 2 * Lb N, Mt.kres N ^ 2 * Rules.TrainedDeep.mxs T (n N) (Rules.TrainedDeep.subsum (Mt.blocks T N ω)
        (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) j 0)
      + Mt.kres N ^ 2 * Rules.TrainedDeep.mxs T (n N) (Rules.TrainedDeep.subsum (Mt.blocks T N ω) (Mt.kres N)
        (Mt.emb false N ω X) (Mt.s0 N ω X) j 1) ≤ c2) →
    Rules.TrainedDeep.Prefix (Mt.blocks T N ω) (Mt.kres N) (Mt.emb false N ω X) (Mt.s0 N ω X) (Mt.prop N ω X)
      (2 * Lb N) K →
    ∀ j ≤ 2 * Lb N, Rules.TrainedDeep.mxs T (n N) (fun i a => Mt.fwd true N ω X j i a - Mt.fwd false N ω X j i a)
      ≤ S"""

PRENORM_TRANSFORMER_ALPHA_HALF_TRAINED = Claim(
    name="prenorm_transformer_alpha_half_trained",
    conditional_on=("bounded own-channel sums and a prefix bound on the propagated channel",),
    bounds=Bounds.UPPER,
    used_by=("solve.evaluate on `deep_transformer(scale_heads=False)` at imposed alpha = 1/2 under AdamW: the two "
             "hypotheses the engine's independent reading of untied propagated changes (`rules.depth_coherence`) must "
             "deliver for the executed network (measured as `K_P` and `c2` in experiments/attention_coherence.py)"),
    statement=("For a fixed-head `PNTf` satisfying `PTAdamW` and `PTHop`, bounded own-channel sums and a prefix bound "
               "on the executed propagated channel imply a depth-uniform stream-displacement bound at α=½. Both "
               "bounds remain hypotheses for gradient histories."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)]
    [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m D : ℝ → ℕ) (H : ℕ) (Mt : Rules.TrainedDeep.PNTf Ω d0 n m H D) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N))
    (mu kexp : Rules.Exp) (uG : ℝ), Rules.TrainedDeep.PTAdamW Mt Lb A r mu kexp uG → Rules.TrainedDeep.PTHop Mt Lb E →
  ∀ (Cx c2 K : ℝ) (hd_channel_bound : 0 ≤ K),
  ∃ S : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ),
    (∀ i, Rules.TrainedDeep.ms (d0 N) (X i) ≤ Cx) →
    """ + _OWN,
)

PRENORM_TRANSFORMER_ALPHA_HALF_SYM_PREFIX = Claim(
    name="prenorm_transformer_alpha_half_sym_prefix",
    used_by=("the init maps' prefix bound of `prenorm_transformer_alpha_half_reduction` for histories that ignore each "
             "block's last init matrix, in expectation at one token only (not the executed prop channel, the maximum "
             "over tokens or a pathwise bound)"),
    statement=("A measure-preserving last-matrix sign symmetry makes the init-map prefix cross terms vanish in "
               "expectation at one token. This does not cover gradient histories or provide a symmetry witness."),
    terms=(),
    lean_identity="""∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] (d0 n m D : ℝ → ℕ) (H : ℕ)
    (Mt : Rules.TrainedDeep.PNTf Ω d0 n m H D) (N : ℝ) (E : Set (Ω N)) (hd_measurable_event : MeasurableSet E),
  ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ) (i : Fin T) (J L : ℕ) (a : ℝ) (τ : ℕ → Ω N ≃ᵐ Ω N),
  (∀ l < J, MeasurePreserving (τ l) volume volume) → (∀ l < J, ∀ ω, τ l ω ∈ E ↔ ω ∈ E) →
  (∀ l < J, Mt.TfSym N (τ l) l) →
  ∀ (hr_measurable : ∀ l < J, Measurable fun ω => Mt.kQ N ω X i l)
    (hr_integrable : ∀ l < J, Integrable (E.indicator fun ω => Rules.TrainedDeep.ms (n N) (Mt.kQ N ω X i l)))
    (hr_integrable : ∀ l < J, Integrable (E.indicator fun ω => Rules.TrainedDeep.mxs T (n N)
      (fun j c => Mt.fwd true N ω X l j c - Mt.fwd false N ω X l j c))),
  (∀ l < J, ∀ ω ∈ E, Rules.TrainedDeep.ms (n N) (Mt.kQ N ω X i l)
    ≤ a / L * Rules.TrainedDeep.mxs T (n N) (fun j c => Mt.fwd true N ω X l j c - Mt.fwd false N ω X l j c)) →
  ∫ ω, E.indicator (fun ω => Rules.TrainedDeep.ms (n N) (fun c => ∑ l ∈ Finset.range J, Mt.kQ N ω X i l c)) ω
      = ∑ l ∈ Finset.range J, ∫ ω, E.indicator (fun ω => Rules.TrainedDeep.ms (n N) (Mt.kQ N ω X i l)) ω ∧
    ∫ ω, E.indicator (fun ω => Rules.TrainedDeep.ms (n N) (fun c => ∑ l ∈ Finset.range J, Mt.kQ N ω X i l c)) ω
      ≤ a / L * ∑ l ∈ Finset.range J, ∫ ω, E.indicator (fun ω => Rules.TrainedDeep.mxs T (n N)
        (fun j c => Mt.fwd true N ω X l j c - Mt.fwd false N ω X l j c)) ω""",
)

_HW = f"{_TW}.netHalf H b1 b2 ε t c w qk φ g"

PRENORM_TRANSFORMER_ALPHA_HALF_CONDITIONAL_BOUND = Claim(
    name="prenorm_transformer_alpha_half_conditional_bound",
    bounds=Bounds.UPPER,
    used_by=("the conditional displacement bound for an alpha = 1/2 transformer witness on a ray where width and "
             "depth grow, for AdamW on any gradients"),
    statement=("The witness transformer of `prenorm_transformer_hypotheses_satisfiable` with the branch multiplier "
               "N^-1/2 (`TfWitness.netHalf`; width H (ceil(N) + 1), L = ceil(N) + 1 blocks, Gaussian init at the "
               "engine's scales, block learning rate c N^-1 and decay w N, 0 <= c w <= 2, every gradient family) satisfies "
               "`PTAdamW` with k² = O(L^-1) and, on its Gaussian operator-norm event, the conclusion of "
               "`prenorm_transformer_alpha_half_trained` holds for it conditional on the own sums and prefix bound. "
               "Those antecedents are not witnessed and no positive stream displacement is claimed."),
    terms=(),
    lean_identity=f"""∀ (H : ℕ) (hr_at_least_one_term : 0 < H) (b1 b2 ε : ℝ) (hf_optimizer_betas : 0 ≤ b1),
  b1 ^ 2 < b2 → ∀ (hf_optimizer_betas : b2 < 1), 0 < ε → ∀ (t : ℕ) (hd_history_step : 1 ≤ t),
  ∀ (c w : ℝ), 0 ≤ c * w → c * w ≤ 2 → ∀ (qk : Option ℝ), (∀ e, qk = some e → 0 < e) → ∀ (φ : ℝ → ℝ) (Lφ : ℝ),
  Rules.TrainedDeep.ActOK φ Lφ → ∀ (g : {_TW}.Grad H) (Cx c2 K : ℝ) (hd_channel_bound : 0 ≤ K),
  Rules.TrainedDeep.PTAdamW ({_HW}) Rules.TrainedDeep.Witness.Lb Rules.TrainedDeep.Witness.A Rules.TrainedDeep.Witness.r
    (Rules.PreNorm.width (-1)) (Rules.PreNorm.depth (-1/2)) 0 ∧
  ∃ S : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ Rules.TrainedDeep.PTEvent Rules.TrainedDeep.Witness.Lb ({_TW}.zs H) N,
    ∀ (T : ℕ) (X : Fin T → Fin (Rules.TrainedDeep.Witness.d0 N) → ℝ),
    (∀ i, Rules.TrainedDeep.ms (Rules.TrainedDeep.Witness.d0 N) (X i) ≤ Cx) →
    """ + _OWN.replace("Mt.", f"({_HW}).").replace("(n N)", f"({_TW}.nW H N)").replace("Lb N",
        "Rules.TrainedDeep.Witness.Lb N"),
)

_SP_CONCL = """
  (∃ B : ℝ → ℝ, Rules.Upper A r B (Rules.PreNorm.depth (-1/2)) ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
    Rules.TrainedDeep.EQT (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) (fun N ω => M.ssP N ω j) N ≤ B N ∧
      Rules.TrainedDeep.EQT (Rules.TrainedDeep.PNEvent Lb Ze Za Zb Zo) (fun N ω => M.nsP N ω j) N ≤ B N) ∧
  """ + _UNION

PRENORM_STREAM_INIT_PART_ONE = Claim(
    name="prenorm_stream_init_part_one",
    bounds=Bounds.UPPER,
    conditional_on=(DRAW_INDEPENDENT_HISTORY,),
    witness=History.DRAW_INDEPENDENT,
    used_by=("solve.evaluate on the derived pre-norm residual stack with Adam or Muon at alpha = 1 (`PreNorm.vals`): the "
             "prop exponent depth^-1/2 of the stream and of the norms reading it, the blocks' init-map changes summed "
             "independently over depth (`rules.depth_coherence`), which the trained theorems' decomposition leaves at "
             "zero"),
    statement=("alpha = 1, TRAINED by Adam or Muon, Gaussian init, sign-symmetric history. " + _SEMANTICS + _GAUSS +
               "The stream's change through the blocks' INIT maps before block j is s^P_j = k sum_{l<j} db_l,P "
               "(`PNNet.ssP`; db_l,P = k_B W0_B,l (dh_l,P + dh_l,PG), block l's prop change, `PNNet.db_two`; the "
               "embedding's change has no such part), and the change it causes in the RMS norm reading the stream is "
               "rmsnorm(x_j + s^P_j) - rmsnorm(x_j) (`PNNet.nsP`: the blocks' norms for j < L, the final norm at j = L). "
               "Statement, for (1) Adam (`PNBase0` with the engine's alpha = 1 scales, as "
               "`prenorm_adam_trained_alpha_one`) and (2) Muon (`PNCore0` and `PNMuon` at alpha = 1, as "
               "`prenorm_muon_trained_alpha_one`), with Gaussian init, measurable matrices (`PNMeas`) and the sign "
               "symmetry of every block's second init matrix (`BSym`, see `prenorm_hdepth_from_symmetry`): there is B "
               "with B(N) <= C N^(2 val depth^-1/2) and E[1_E ms s^P_j] <= B(N), E[1_E ms(norm change)] <= B(N) for "
               "every j <= L and N >= 1 (the engine's prop exponent of the stream and its norms), and E fails with "
               "probability at most the union bound (`measure_pnEvent_compl`). Proof (`stream_init_of_gs`, for any "
               "optimizer supplying the layers' gains `Gs`): the symmetry makes the blocks' parts orthogonal "
               "(`E_ms_Sw`), each is at most gB Gc times the stream change it reads (`dbW_le`), whose truncated "
               "expectation the stream control of `stream_one_c` bounds, so E[1_E ms s^P_j] <= k^2 L gB Gc S with "
               "k^2 L = depth^-1; the norm is 4/eps-Lipschitz in mean square. (3) Nonvacuous: the frozen-gradient "
               "Adam witness at alpha = 1 (`Witness.histNet`, nonzero history: `prenorm_trained_nonvacuous_history`) "
               "satisfies the hypotheses (`wnet_bsym`), so the bound holds for it (`witness_stream_init_hist`). "
               "THIS IS NOT A THEOREM ABOUT REAL TRAINING: the symmetry holds only for histories that do not depend on "
               "the blocks' last init matrices, not for gradient-based ones, whose blocks' parts may add coherently "
               "(k^2 L^2 = O(1)); there the depth^-1/2 reading is the engine's stated independence assumption "
               "(`DEPTH_COHERENCE`), not a theorem. Not covered: learned norm gains, alpha = 1/2. " + _SCOPE),
    terms=(),
    lean_identity=("(" + _adam_binders(_SYM_EXTRA, "(Rules.PreNorm.depth (-1))", "(Rules.PreNorm.width (-1))") + _SP_CONCL
                   + ") ∧\n(" + _BINDERS.format(kexp="(Rules.PreNorm.depth (-1))", us="0", extra=_SYM_EXTRA)
                   + _SP_CONCL + f""") ∧
(∀ (b1 b2 ε : ℝ) (hf_optimizer_betas : 0 ≤ b1) (hf_optimizer_betas : b1 < 1), 0 < b2 →
  ∀ (hf_optimizer_betas : b2 < 1) (hf_nonnegative_eps : 0 ≤ ε), ∀ (t : ℕ) (hd_history_step : 1 ≤ t), ∀ c : ℝ,
  ∃ B : ℝ → ℝ, Rules.Upper {_W}.A {_W}.r B (Rules.PreNorm.depth (-1/2)) ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ {_W}.Lb N,
    Rules.TrainedDeep.EQT (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo)
        (fun N ω => ({_W}.histNet b1 b2 ε t c).ssP N ω j) N ≤ B N ∧
      Rules.TrainedDeep.EQT (Rules.TrainedDeep.PNEvent {_W}.Lb {_W}.Ze {_W}.Za {_W}.Zb {_W}.Zo)
        (fun N ω => ({_W}.histNet b1 b2 ε t c).nsP N ω j) N ≤ B N)"""),
)

CLAIMS: tuple[Claim, ...] = (MUON_STEP_OPBOUND, PRENORM_MUON_TRAINED_ALPHA_ONE, PRENORM_MUON_TRAINED_ALPHA_HALF,
                             PRENORM_MUON_TRAINED_ALPHA_HALF_SYM, PRENORM_MUON_TRAINED_NONVACUOUS,
                             PRENORM_GAIN_ADAM_TRAINED_ALPHA_ONE, PRENORM_GAIN_ADAM_TRAINED_ALPHA_HALF,
                             PRENORM_GAIN_ADAM_TRAINED_ALPHA_HALF_SYM, PRENORM_GAIN_MUON_TRAINED,
                             PRENORM_GAIN_TRAINED_NONVACUOUS, PRENORM_HDEPTH_TRAINED_NONVACUOUS,
                             PRENORM_STREAM_INIT_PART_ONE,
                             SUBSTACK_STREAM_BOUND, ATTENTION_OPS_GLOBAL, ATTENTION_SCORE_FEATURES,
                             ATTENTION_SUBLAYER_BOUNDS, MLP_SUBLAYER_BOUNDS, PRENORM_TRANSFORMER_TRAINED_ALPHA_ONE,
                             PRENORM_TRANSFORMER_HYPOTHESES_SATISFIABLE, SUBSTACK_NONVACUOUS,
                             PRENORM_TRANSFORMER_ALPHA_HALF_REDUCTION, ALPHA_HALF_CERTIFICATE_DEPTH,
                             ALPHA_HALF_PREFIX_FROM_CROSS, PRENORM_TRANSFORMER_ALPHA_HALF_SYM_PREFIX,
                             PRENORM_TRANSFORMER_ALPHA_HALF_TRAINED, PRENORM_TRANSFORMER_ALPHA_HALF_CONDITIONAL_BOUND)

__all__ = claim_exports(globals())
