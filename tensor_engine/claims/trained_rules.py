"""Rule-level soundness for TRAINED networks: the engine's exponents bound the trained network without gradient
independence.

Lean: statements generated into `formal/TensorEngine/Generated/TrainedRules.lean`; proofs in
`formal/TensorEngine/Proofs/TrainedRules.lean` (lemmas under `formal/TensorEngine/Proofs/TrainedRules/`, namespace
`TensorEngine.Rules.Trained`). Formalization round 4.

Round 3's `rule_model_mlp2_real` proves every per-op claim of the 2-hidden-layer ReLU MLP + Adam except that it assumes
gradient independence (each init row independent of the layer's input AND of each channel's change): false after
training, because an earlier layer's step depends on later init weights through the backward pass. Here that
assumption is replaced by the operator norm of the init matrices: an init matrix acts on ANY vector, however it
depends on the matrix, with squared gain at most 64 sd^2 (fan_in + fan_in^2 / fan_out), which is the engine's
'spectral' propagation reading (`rules.propagation_gain`, the default). The bound holds on the event E on which the
init matrices have that operator norm (probability 1 - O((9 e^-8)^width) for Gaussian init); the bounded quantities
are the trained network's changes truncated to E (equivalently P(E) times the conditional expectation given E).
"""
from __future__ import annotations

from . import linear as _linear
from ..assumptions import Stated
from .core import Bounds, Claim, Enclosure, F, History, PROBABILITY  # noqa: F401

AREA = "TrainedRules"
LEAN_IMPORTS: tuple[str, ...] = (
                                 "Mathlib.Probability.Moments.Basic", "TensorEngine.Proofs.Blocks.PL",
                                 "TensorEngine.Proofs.Blocks.RectZdot.Defs", "TensorEngine.Proofs.RuleCheck.SweepConv",
                                 "TensorEngine.Proofs.TrainedRules.SplitBasic",
                                 "TensorEngine.Proofs.TrainedRules.WitnessHist4",
                                 "TensorEngine.Proofs.TrainedRules.WitnessHist5")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rules.Trained.nodeHyp_linear_trained", "Rules.Trained.EQ_linRV_le_opBound", "Rules.Trained.upper_spectral_gain",
    "Rules.Trained.nodeHyp_linear_split", "Rules.Trained.EQ_linRV_split_le", "Rules.Trained.upper_split_gain",
    "Programs.GenX.bessel_coords", "propagation_split_tight",
    "Rules.Trained.SplitNode.node_split_has_instances", "Rules.Trained.SplitNodeB.node_split_has_instances_built",
    "Rules.Trained.mlp2Hop_of_gauss", "Rules.Trained.mlp2Trunc_agree", "Rules.Trained.mlp2Trunc_vanish",
    "Rules.Trained.measure_mlp2Event_compl", "Rules.Trained.actionsHyp_of_adam_layer",
    "Rules.Trained.actionsHyp_of_muon_layer", "Rules.Trained.adamLayer_trLayer", "Rules.Trained.muonLayer_trLayer",
    "Rules.Trained.orthogonalise_zero", "Rules.Trained.adamDir_zero", "Rules.Trained.msInt_init_of_event",
    "Rules.Trained.measurableSet_gaussEv", "Rules.Trained.upperSum_flat_sizes", "Rules.Trained.propagationGain_ge",
    "Rules.Trained.fwdHyp_linearInit_theta", "Rules.Trained.Witness.witness_natural",
    "Rules.Trained.Witness.witness_natural_muon", "Rules.Trained.tbase_of_gauss", "Rules.Trained.thetaSize_ceil",
    # generic training-history lemmas (History*.lean), reusable by other areas' witnesses
    "Rules.Trained.History.memLp_mul_of_bdd_or_zero", "Rules.Trained.History.memLp_chg",
    "Rules.Trained.History.memLp_biasChg", "Rules.Trained.History.memLp_reluChg",
    "Rules.Trained.History.mlp2Chg_of_history", "Rules.Trained.History.adamStep_adamLayer",
    "Rules.Trained.History.adamStep_hist", "Rules.Trained.History.muonStep_muonLayer",
    "Rules.Trained.History.muonStep_hist", "Rules.Trained.History.measurable_adamDir",
    "Rules.Trained.History.measurable_orthogonalise", "Rules.Trained.History.abs_orthogonalise_le",
    "Rules.Trained.History.HistLayer.trunc", "Rules.Trained.History.W0b_of_opBound",
    "Rules.Trained.Witness.tbase_of_hist", "Rules.Trained.Witness.histAdamE_hist",
    "Rules.Trained.Witness.histMuonE_hist", "Rules.Trained.Witness.orthogonalise_single_pos",
)

_SEMANTICS = (
    "Semantics (as `rule_model_mlp2_real`): for each width N >= 1 a probability space Omega_N carries the network's "
    "randomness; a tensor is a random vector, its quantity its expected mean square E[ms X], and so is each channel's "
    "change (shared, local, prop, prop_grown), at the model's hybrid base point: each linear layer at its init weights W0, each "
    "zero-initialised bias at its base value B (any vector with the stated scale), the activations of that network. "
    "A bound `Upper` means q(N) <= C N^(2 val e) for all N >= 1 along a ray of the scaling axes (rates r >= 0). ")

_SCOPE = (
    "SCOPE of the bounded quantities: they are the Lean MODEL's channel decomposition at the hybrid base point (each "
    "linear layer at its init weights W0, biases at their base value, the activations of that point), NOT the executed "
    "activations of the trained network. For a linear layer y = k W x the decomposition is shared: k dW x + k dW dx_S "
    "+ k G dx_S, local: k W0 dx_L + k G dx_L + k W0 dx_S, prop: k W0 dx_P + k G dx_P; it drops dW dx_L and dW dx_P "
    "(second order) and G x (the grown part acting on the base input). ")

_HYPS = (
    "Complete base-point hypotheses (`Mlp2TBase`): the input's expected mean square has scale 1; for each of the three "
    "linear layers: the sizes are positive for ALL N and Theta bounds c1 N^e <= n <= c2 N^e on N >= 1 (an integer size "
    "cannot equal c N^e exactly); the init matrix has entries in L^2 (hW2), orthogonal within each row and of second "
    "moment sd^2 (derived for Gaussian init); each row of W0 is independent of the layer's base-point input "
    "(claims.LINEAR_INIT_FORWARD); the entries of the layer's base-point input (hX2) and of each channel's change "
    "(hD2) are in L^2; sd^2 has the scale sigma and the multiplier^2 the scale k (hk2; the multiplier is 1); for each "
    "bias the expected mean squares of its base value and of its step have scale 1; and the mean squares are "
    "integrable (MsInt): of every bias value and step, of y1, z1, y2, z2, y3, of every channel change dy / dz of the "
    "three layers, and of h1, h2, z3 and the changes dh1, dh2, dz3. ")

_OPT_NOTES = (
    "The gradients (momentum matrices) are ARBITRARY: the statement is worst-case over arbitrary sequences, which are "
    "not required to be true gradients of any loss. The learning rates eta_s are deterministic functions of the width "
    "(random or omega-dependent step sizes are not covered). For Adam, eta_max^2 having the step's scale (W_h1, W_out: "
    "width^-1) means eta ~ 1/width, the engine's learning rate. The shipped Adam needs epsilon > 0; for epsilon = 0 "
    "Lean's 0/0 = 0 convention applies (the executed update would be nan). ")

TRAINED_OPNORM_GAIN = Claim(
    name="trained_opnorm_gain",
    bounds=Bounds.UPPER,
    used_by=("rules.propagation_gain ('spectral', the default): the gain of a random init matrix on an input change "
             "that may depend on the matrix in any way (backpropagation through it included); "
             "`LinLayer.TClaims` / `nodeHyp_linear_trained`"),
    statement=("Deterministic. If an m x n matrix W (m, n >= 1) has |W v|^2 <= C (m + n) |v|^2 for every vector v "
               "(`OpBound`: squared operator norm at most C (m + n)), then for every factor k and EVERY vector u "
               "(no hypothesis on how u was produced: it may be built from W^T by backpropagation, depend on W "
               "through training, anything), the executed `Ops.linear k W u` has ms <= k^2 C (n + n^2/m) ms(u). "
               "Exponent reading: with C = 64 sd^2, W of fan_in n = N^fi and fan_out m = N^fo, the squared RMS gain "
               "64 k^2 sd^2 (n + n^2/m) has scale sigma + factor + max(fi - fo/2, fi/2) - the engine's spectral "
               "propagation gain exactly (it exceeds the 'independent' reading n only when fi > fo, e.g. a "
               "readout). Not covered: a bound for the matrix itself; it is the hypothesis `OpBound` (for Gaussian "
               "entries on an event of probability 1 - (9 e^-8)^(m+n), `trained_gaussian_event`)."),
    terms=(),
    lean_identity="""∀ (m nn : ℕ), 0 < m → 0 < nn → ∀ (k C : ℝ) (W : Fin m → Fin nn → ℝ),
  Rules.Trained.OpBound m nn C W →
  ∀ u : Fin nn → ℝ,
    Ops.meanSquare m (Ops.linear k W u) ≤ k ^ 2 * C * ((nn : ℝ) + (nn : ℝ) ^ 2 / m) * Ops.meanSquare nn u""",
)

TRAINED_GAUSSIAN_EVENT = Claim(
    name="trained_gaussian_event",
    bounds=Bounds.UPPER,
    used_by="the operator-norm event of the Gaussian init matrices in `rule_model_mlp2_trained_gaussian`",
    statement=("Let Z be an m x n matrix (at each width N) of independent N(0, 1) entries and W0 = sd Z. On the event "
               "Ev = {|Z v|^2 <= 64 (m + n) |v|^2 for every v}, W0 has `OpBound` with constant 64 sd^2 (deterministic "
               "consequence), and the complement of Ev has probability at most (9 e^-8)^(n + m) "
               "(`transpose_reuse_spectral`'s operator-norm theorem, rectangular Gaussian matrices); 9 e^-8 < 1. "
               "Gaussian entries are assumed (the tail bound uses the Gaussian law)."),
    terms=(),
    lean_identity="""∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
  (m nn : ℝ → ℕ) (Z : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ),
  (∀ N, iIndepFun (fun q : Fin (m N) × Fin (nn N) => Z N q.1 q.2)) →
  (∀ N i j, HasLaw (Z N i j) (gaussianReal 0 1)) →
  ∀ (sd N : ℝ),
    (∀ ω ∈ Rules.Trained.GaussEv Z N,
      Rules.Trained.OpBound (m N) (nn N) (64 * sd ^ 2) (fun i j => sd * Z N i j ω)) ∧
    volume (Rules.Trained.GaussEv Z N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (nn N + m N)) ∧
    9 * Real.exp (-8) < 1""",
)

CANONICAL_BUILT_PART = Stated(
    "canonical built part",
    "The part of a change built through W^T is b = k W^T v with v fixed, and the rest is independent of W, mean zero "
    "and square-integrable, so the propagation split's two terms add exactly (`propagation_split_exact`); for any other "
    "built part the split is only an upper bound.")

PROPAGATION_SPLIT = Claim(
    name="propagation_split",
    bounds=Bounds.UPPER,
    used_by=("rules.propagation_gain: the exponent of a fixed init weight W acting on a change of its input, from the "
             "part of the change built through W^T (the engine derives its size, `provenance.derive_propagation`, "
             "`Assumptions.propagation`); `Linear.rule_set` and `ShortConv.rule_set` (delta)"),
    statement=("The init weight's action on a change splits by how the change depends on W. Let W be a p x m matrix of "
               "independent N(0, 1) entries (fan_in m, fan_out p; the scale s sits in k) and dx = b + e a change of "
               "its input where b is ANY random vector (any dependence on W: built by backpropagation through W "
               "itself, or anything else) and e is independent of W (any law). Let E = {|W u|^2 <= 64 (m + p) |u|^2 "
               "for every u} be the operator-norm event (probability 1 - (9 e^-8)^(m+p) or more: "
               "`transpose_reuse_spectral`). Then the output z = `Ops.linear` k W dx satisfies, on E, E[1_E ms(z)] <= "
               "128 k^2 (m + m^2/p) E ms(b) + 2 k^2 m E ms(e), ms the mean square over the coordinates (the first from "
               "the operator norm: no hypothesis on how b depends on W; the second from the independence and the "
               "orthogonality of W's entries: exactly E ms(k W e) = k^2 m E ms(e)). In RMS exponents (m = N^fan_in, p "
               "= N^fan_out, b of RMS N^(dx + share), e of RMS N^dx): the gain over sigma + factor + dx is at most "
               "max(fan_in/2, fan_in - fan_out/2 + share), within the constant 130 (`propagation_split_scaling`, share "
               "<= 0, i.e. the built part is no larger than the change). This is the rule: exponent(W dx) = max(CLT "
               "gain + |dx|, coherent gain + |built part|), the CLT gain fan_in/2 for the part independent of W and "
               "the coherent gain fan_in - fan_out/2 for the part built through W^T. It is an upper bound for any "
               "built part and exact for the canonical one, b = k W^T v (v fixed), e mean zero (`transpose_reuse_mixed` "
               "at s = 1, mu4 = 3, `propagation_split_exact`): E ms(dx) = E ms(b) + E ms(e), so E ms(b) <= E ms(dx), "
               "and E ms(z) = k^2 ((1 + 1/m) (m^2/p) E ms(b) + m E ms(dx)). With E ms(b) = c N^(2(dx + share)) and "
               "E ms(dx) = N^(2 dx) that is t0 c (coherent term)^2 + t1 (CLT term)^2 with t0 = 1 + 1/m in [1, 2], "
               "t1 = 1 (`term_constants`: the scaling theorem pins them as algebra, their tie to the op is this identity) "
               "and the share's base c = E ms(b)/E ms(dx) at the base build at most 1 by E ms(b) <= E ms(dx) "
               "(`unit_bounded`), not derived. The lower side is proved too "
               "(`propagation_split_tight`, from that identity and s^4 <= mu4): for b = k W^T v and any independent "
               "mean-zero e, E sum_i z_i^2 >= k^2 s^2 ((m + p - 1) E|b|^2 + p E|e|^2) with E|b|^2 = k^2 s^2 m |v|^2, "
               "i.e. E ms(z) >= k^2 s^2 ((m^2/p) E ms(b) + m E ms(e)) up to the lower-order m/p: each of the two terms "
               "is attained within the constant 128 of the upper bound, so the max of the rule is the scale of the "
               "operator, not only an upper bound. The statement has instances with a built part that genuinely "
               "depends on W (`propagation_split_nonvacuous`: b = k W^T 1, e Gaussian, both nonzero, W not independent "
               "of b), and the node theorem built on it (`nodeHyp_linear_split`) has an instance at a share below 0 "
               "inside a network layer (`node_split_has_instances`: fan-in ⌈N⌉ + 1, fan-out 1, Gaussian init, a "
               "nonzero input change independent of W (a stop-gradient input) truncated to the operator-norm event, "
               "share N^-1/2, every hypothesis discharged; its built part is zero, and the layer's own update and "
               "grown part are zero). Not covered here: the size of the built part (the engine derives it; it enters "
               "the proof as the hypothesis share), whether the rest of a TRAINED network's change is independent of W "
               "(it is only for changes not built through W^T: in the infinite-width limit the Z-dot term of a product "
               "W x is exactly the part of x built through W^T, `netsor_yang_zdot`, and the rest meets W only through "
               "Gram entries), and Gaussian entries (the operator-norm tail uses the Gaussian law)."),
    terms=((("sigma", F(1)), ("fan_in", F(1)), ("fan_out", F(-1, 2)), ("dx", F(1)), ("factor", F(1)),
            ("share", F(1))),                       # term 1: linear_init_forward's CLT term, x renamed dx
           tuple(("dx" if n == "x" else n, c) for n, c in _linear.LINEAR_INIT_FORWARD.terms[0])),
    counts=("fan_in", "fan_out"),
    terms_kind="identity",
    identity_under=CANONICAL_BUILT_PART,
    # the canonical part's exact identity: (1 + 1/m) (m^2/p) ms(b) + m ms(dx), so t0 in [1, 2]; ms(b) <= ms(dx)
    term_constants=(Enclosure(F(1), F(2)), F(1)),
    unit_bounded=("share",),
    lean_identity=PROBABILITY.replace("Type*", "Type") + """
  (m p : ℕ), 0 < m → 0 < p → ∀ (k : ℝ) (Z : Fin p → Fin m → Ω → ℝ),
  (∀ i j, Measurable (Z i j)) →
  iIndepFun (fun q : Fin p × Fin m => Z q.1 q.2) →
  (∀ i j, HasLaw (Z i j) (gaussianReal 0 1)) →
  (∀ (b e : Fin m → Ω → ℝ), (∀ j, MemLp (b j) 2) → (∀ j, MemLp (e j) 2) →
    IndepFun (fun ω (q : Fin p × Fin m) => Z q.1 q.2 ω) (fun ω j => e j ω) →
    (∫ ω in Rules.Trained.OpEv Z, Ops.meanSquare p (Ops.linear k (fun i' j => Z i' j ω) (fun j => b j ω + e j ω))
        ≤ 128 * k ^ 2 * (((m : ℝ) + (m : ℝ) ^ 2 / p) * ((∑ j, ∫ ω, (b j ω) ^ 2) / m))
          + 2 * (k ^ 2 * ((m : ℝ) * ((∑ j, ∫ ω, (e j ω) ^ 2) / m)))) ∧
    volume (Rules.Trained.OpEv Z)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (m + p))) ∧
  (∀ (v : Fin p → ℝ) (e : Fin m → Ω → ℝ), (∀ j, MemLp (e j) 2) →
    IndepFun (fun ω (q : Fin p × Fin m) => Z q.1 q.2 ω) (fun ω j => e j ω) → (∀ j, ∫ ω, e j ω = 0) →
    (∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j + e j ω) ^ 2) / m
        = (∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j) ^ 2) / m + (∑ j, ∫ ω, (e j ω) ^ 2) / m ∧
    (∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j) ^ 2) / m
        ≤ (∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j + e j ω) ^ 2) / m ∧
    (∑ i, ∫ ω, (Ops.linear k (fun i' j => Z i' j ω)
          (fun j => Ops.linearT k (fun i' j' => Z i' j' ω) v j + e j ω) i) ^ 2) / p
      = k ^ 2 * ((1 + 1 / (m : ℝ)) * ((m : ℝ) ^ 2 / p)
            * ((∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j) ^ 2) / m)
          + (m : ℝ) * ((∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j + e j ω) ^ 2) / m)))
""",
    lean_scaling="""
(∀ (N κ σ fi fo ε ς : ℝ), 1 ≤ N → 1 ≤ N ^ fi → 1 ≤ N ^ fo → ς ≤ 0 →
  (N ^ ({c0_sigma} * σ + {c0_fan_in} * fi + {c0_fan_out} * fo + {c0_dx} * ε + {c0_factor} * κ + {c0_share} * ς)) ^ 2
      + (N ^ ({c1_sigma} * σ + {c1_fan_in} * fi + {c1_dx} * ε + {c1_factor} * κ)) ^ 2
    ≤ (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (128 * (N ^ fi * N ^ fi / N ^ fo + N ^ fi) * (N ^ (ε + ς)) ^ 2
        + 2 * (N ^ fi * (N ^ ε) ^ 2)) ∧
  (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * (128 * (N ^ fi * N ^ fi / N ^ fo + N ^ fi) * (N ^ (ε + ς)) ^ 2
        + 2 * (N ^ fi * (N ^ ε) ^ 2))
    ≤ 130 * ((N ^ ({c0_sigma} * σ + {c0_fan_in} * fi + {c0_fan_out} * fo + {c0_dx} * ε + {c0_factor} * κ
          + {c0_share} * ς)) ^ 2
      + (N ^ ({c1_sigma} * σ + {c1_fan_in} * fi + {c1_dx} * ε + {c1_factor} * κ)) ^ 2)) ∧
(∀ (N κ σ fi fo ε ς c : ℝ), 1 ≤ N → 1 ≤ N ^ fi →
  (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * ((1 + 1 / N ^ fi) * (N ^ fi * N ^ fi / N ^ fo) * (c * (N ^ (ε + ς)) ^ 2)
      + N ^ fi * (N ^ ε) ^ 2)
    = (1 + 1 / N ^ fi) * c
        * (N ^ ({c0_sigma} * σ + {c0_fan_in} * fi + {c0_fan_out} * fo + {c0_dx} * ε + {c0_factor} * κ
          + {c0_share} * ς)) ^ 2
      + {t1} * (N ^ ({c1_sigma} * σ + {c1_fan_in} * fi + {c1_dx} * ε + {c1_factor} * κ)) ^ 2 ∧
  {t0_lo} ≤ 1 + 1 / N ^ fi ∧ 1 + 1 / N ^ fi ≤ {t0_hi})
""",
)

_RECT_HEAD = "∀ {D : ℕ} (S : Blocks.Spec D), Blocks.BlockPL S → Blocks.LabInj S → ∀ {K k : ℕ}, k < K →"

PROPAGATION_ZDOT = Claim(
    name="propagation_zdot",
    used_by=("read by no rule: the fixed-aspect-ratio limit special case of `propagation_split`'s coherent term (where "
             "it never exceeds the CLT term), for the Gram-Schmidt innovation's Ż only"),
    statement=("The fixed-ratio limit special case of `propagation_split`'s coherent term. Class-level Ż of a "
               "rectangular use k of the dense matrix w ((m dO) x (m dI), factor κ = 1/√(m dI)) in any block program"
               " (`Blocks.Spec`), in the embedded LIMIT program (not the executed network at finite width). `bZdot` "
               "is the Ż term of the Gram-Schmidt residual (innovation) of k's input along the earlier uses t of w "
               "in the other orientation: the theorem bounds the innovation's Ż only, not the whole built part of "
               "the input (earlier same-class uses carry their own Ż). The innovation's built part is its class-"
               "filtered projection on the opposite uses' Gaussians (`rect_zdot_coef`), at most the residual "
               "(Bessel). The Ż term's mean square over the outD output channels is at most (inD / dI)(inD / outD) "
               "times the built part's mean; equality is attained by a forward use (`rect_zdot_witness`, inD / dI = "
               "1) and by a transposed one (`rect_zdot_witness_tr`, inD / dI = dO / dI). Gradient independence: a "
               "residual independent of the Gaussians of one opposite use has no Ż coefficient on it, and one "
               "independent of every opposite use's Gaussians has Ż identically 0 (`rect_zdot_gia_all`); the "
               "hypothesis is on the residual, not on the change, so it does not by itself justify the engine's "
               "share `none`. The last conjunct is only the algebraic identity naming the constant κ² n_in (n_in / "
               "n_out) in the op's factor and fans n_in = m inD, n_out = m outD; it says nothing about the program. "
               "At a fixed ratio the coherent exponent fan_in - fan_out/2 + share never exceeds the CLT's fan_in/2, "
               "so every case where the coherent term binds (fans growing at different rates) rests on "
               "`propagation_split` (operator norm, finite width). The built part's size in a TRAINED network is not"
               " computed here."),
    terms=(PROPAGATION_SPLIT.terms[0],),
    lean_identity=_RECT_HEAD + """
  ((∀ b : Fin (S.inD k), Blocks.bBuilt S K k (S.chI k b)
        ≤ ∫ ξ, Blocks.bRes S K k (S.chI k b) ξ ^ 2 ∂(Programs.stdPi (K * (D * D)))) ∧
    ∑ a : Fin (S.outD k), ∑ t : Fin k, (if Blocks.OppUse S t k then Blocks.bZdotC S K k t (S.chO k a) ^ 2 else 0)
      ≤ (S.inD k : ℝ) / S.dI (S.mat k) * ∑ b : Fin (S.inD k), Blocks.bBuilt S K k (S.chI k b)) ∧
  (∑ a : Fin (S.outD k), ∫ ξ, Blocks.bZdot S K k (S.chO k a) ξ ^ 2 ∂(Programs.stdPi (K * (D * D)))
        = ∑ a : Fin (S.outD k), ∑ t : Fin k,
            (if Blocks.OppUse S t k ∧ Blocks.bChol S K (S.chO k a) t t ≠ 0 then Blocks.bZdotC S K k t (S.chO k a) ^ 2
              else 0) ∧
    (∑ a : Fin (S.outD k), ∫ ξ, Blocks.bZdot S K k (S.chO k a) ξ ^ 2 ∂(Programs.stdPi (K * (D * D)))) / S.outD k
      ≤ (S.inD k : ℝ) / S.dI (S.mat k) * ((S.inD k : ℝ) / S.outD k)
        * ((∑ b : Fin (S.inD k), Blocks.bBuilt S K k (S.chI k b)) / S.inD k)) ∧
  ((∀ t : ℕ, t < k → Blocks.OppUse S t k →
    (∀ (a : Fin (S.outD k)) (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) (x : ℝ),
      Blocks.bRes S K k (S.chI k b) (Blocks.updAt ξ (Blocks.eIdx t (S.chI k b) (S.chO k a)) x)
        = Blocks.bRes S K k (S.chI k b) ξ) →
    ∀ (a : Fin (S.outD k)) (b : Fin (S.inD k)),
      Blocks.eZdotC S K (Blocks.eIdx k (S.chO k a) (S.chI k b)) (Blocks.eIdx t (S.chI k b) (S.chO k a)) = 0) ∧
   ((∀ t < k, Blocks.OppUse S t k → ∀ (a : Fin (S.outD k)) (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) (x : ℝ),
      Blocks.bRes S K k (S.chI k b) (Blocks.updAt ξ (Blocks.eIdx t (S.chI k b) (S.chO k a)) x)
        = Blocks.bRes S K k (S.chI k b) ξ) →
    ∀ (a : Fin (S.outD k)) (ξ : Fin (K * (D * D)) → ℝ), Blocks.bZdot S K k (S.chO k a) ξ = 0)) ∧
  (∀ m : ℝ, 0 < m → 0 < S.dI (S.mat k) → 0 < S.outD k →
    (S.inD k : ℝ) / S.dI (S.mat k) = (1 / Real.sqrt (m * S.dI (S.mat k))) ^ 2 * (m * S.inD k) ∧
    (S.inD k : ℝ) / S.outD k = (m * S.inD k) / (m * S.outD k))""",
    lean_scaling="""
∀ (N κ σ fi fo ε ς : ℝ), 0 < N →
  (N ^ κ) ^ 2 * (N ^ σ) ^ 2 * N ^ fi * (N ^ fi / N ^ fo) * (N ^ (ε + ς)) ^ 2
    = (N ^ ({c0_sigma} * σ + {c0_fan_in} * fi + {c0_fan_out} * fo + {c0_dx} * ε + {c0_factor} * κ
        + {c0_share} * ς)) ^ 2
""",
)

PROPAGATION_SPLIT_NONVACUOUS = Claim(
    name="propagation_split_nonvacuous",
    used_by="`propagation_split`: its hypotheses are satisfiable by a built part that depends on W",
    statement=("For every sizes m, p >= 1 and every k != 0 there is a probability space with a p x m matrix Z of "
               "independent N(0, 1) entries, b = k Z^T 1 (b_j = k sum_i Z_ij: built from W^T, so NOT independent of Z: "
               "E[Z_0j b_j] = k != 0) and e a vector of independent N(0, 1) entries independent of Z, satisfying every "
               "hypothesis of `propagation_split`, with E b_j^2 = k^2 p and E e_j^2 = 1 both nonzero: the split is not "
               "degenerate (neither part zero, the built part dependent on W). b is the canonical `Ops.linearT` k Z 1 "
               "and e has mean zero, so the exact conjunct's hypotheses hold too (`propagation_split_exact`); this "
               "claim is only that the hypotheses are met."),
    terms=(),
    lean_identity="""∀ (m p : ℕ), 0 < m → 0 < p → ∀ k : ℝ, k ≠ 0 →
  ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω))
    (Z : Fin p → Fin m → Ω → ℝ) (b e : Fin m → Ω → ℝ),
  (∀ i j, Measurable (Z i j)) ∧ iIndepFun (fun q : Fin p × Fin m => Z q.1 q.2) ∧
  (∀ i j, HasLaw (Z i j) (gaussianReal 0 1)) ∧ (∀ j, MemLp (b j) 2) ∧ (∀ j, MemLp (e j) 2) ∧
  IndepFun (fun ω (q : Fin p × Fin m) => Z q.1 q.2 ω) (fun ω j => e j ω) ∧
  (∀ j, ∫ ω, (b j ω) ^ 2 = k ^ 2 * p) ∧ (∀ j, ∫ ω, (e j ω) ^ 2 = 1) ∧
  (∀ j (i : Fin p), ¬ IndepFun (Z i j) (b j)) ∧
  (∀ j ω, b j ω = Ops.linearT k (fun i' j' => Z i' j' ω) (fun _ => 1) j) ∧ (∀ j, ∫ ω, e j ω = 0)""",
)

TRAINED_PROPAGATION_GAIN = Claim(
    name="trained_propagation_gain",
    used_by=("`rules.propagation_gain`: the exponent the model returns dominates both terms of `propagation_split` "
             "(the CLT gain of the independent part and the coherent gain of the built part), for every fan-in, "
             "fan-out and share"),
    statement=("For any exponent vectors fi (fan-in) and fo (fan-out) and any share s (the exponent of the built part "
               "of the change relative to the change, or none: nothing is built through W): if the Lean model of "
               "`rules.propagation_gain` returns pg, then pg >= fi/2 on every axis, and, when the share is s, "
               "pg >= fi - fo/2 + s on every axis (it is their componentwise maximum; claims.PROPAGATION_SPLIT's two "
               "terms); with no built part pg = fi/2 exactly. With the whole change built (share 0: the "
               "operator-norm bound, `trained_opnorm_gain`) this is the old 'spectral' value max(fi/2, fi - fo/2), an "
               "upper bound for the action of the init matrix on every input change, for every shape. A share below 0 "
               "(only part of the change is built through W) lowers the coherent term by exactly that share: it is "
               "sound only if the built part's size is, which is the hypothesis `nodeHyp_linear_split` takes and the "
               "engine derives (`provenance.derive_propagation`); no share is claimed for a change in general."),
    terms=(),
    lean_identity="""∀ (fi fo pg : Rules.Exp) (s : Option Rules.Exp),
  Rules.propagationGain fi fo s = pure pg →
  (∀ x, Rules.Exp.get (Rules.Exp.smul (1 / 2) fi) x ≤ Rules.Exp.get pg x) ∧
  (∀ t, s = some t → ∀ x, Rules.Exp.get (Rules.Exp.add (Rules.Exp.sub fi (Rules.Exp.smul (1 / 2) fo)) t) x
    ≤ Rules.Exp.get pg x) ∧
  (s = none → pg = Rules.Exp.smul (1 / 2) fi)""",
)

TRAINED_CONDITIONING = Claim(
    name="trained_conditioning",
    used_by=("reading `rule_model_mlp2_trained_gaussian`'s bounds on the event E as conditional expectations and as "
             "in-probability bounds on the unconditioned space"),
    statement=("On a probability space and an event E: (1) if P(E) > 0 the conditional measure P(. | E) is a "
               "probability measure; (2) for measurable E, E[f | E] = E[1_E f] / P(E): a bound on the truncated "
               "expectation E[1_E f] <= B is a conditional bound B / P(E); (3) for f >= 0, E[1_E f] <= B and "
               "P(E^c) <= delta < 1 give E[f | E] <= B / (1 - delta); (4) (Markov with truncation) a quantity f that "
               "agrees with a nonnegative integrable g on E, with E[g] <= B (B > 0), has P(f >= t B) <= 1/t + P(E^c). "
               "So the conclusions hold with probability >= 1 - 1/t - P(E^c) on the unconditioned space."),
    terms=(),
    lean_identity="""∀ {α : Type*} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)] (E : Set α),
  (volume E ≠ 0 → IsProbabilityMeasure (volume[|E] : Measure α)) ∧
  (MeasurableSet E → ∀ f : α → ℝ,
    ∫ ω, f ω ∂(volume[|E] : Measure α) = ((volume E).toReal)⁻¹ * ∫ ω, E.indicator f ω) ∧
  (MeasurableSet E → ∀ f : α → ℝ, (∀ ω, 0 ≤ f ω) → ∀ B δ : ℝ, ∫ ω, E.indicator f ω ≤ B → δ < 1 →
    volume.real Eᶜ ≤ δ → ∫ ω, f ω ∂(volume[|E] : Measure α) ≤ B / (1 - δ)) ∧
  (∀ f g : α → ℝ, (∀ ω ∈ E, f ω = g ω) → (∀ ω, 0 ≤ g ω) → Integrable g → ∀ B t : ℝ, 0 < B → 0 < t →
    ∫ ω, g ω ≤ B → volume.real {ω | t * B ≤ f ω} ≤ 1 / t + volume.real Eᶜ)""",
)

TRAINED_IN_PROBABILITY = Claim(
    name="trained_in_probability",
    bounds=Bounds.UPPER,
    used_by=("turning any `Upper` component of `rule_model_mlp2_trained` (the expected mean square of a truncated "
             "tensor or change) into an in-probability bound on the network's own tensor"),
    statement=("Let X' be random tensors (one per width N) with integrable mean squares and E[ms X'] <= C0 N^(2 val e) "
               "for all N >= 1 (`Upper A r (EQ X') e`), and X random tensors that agree with X' on the events E_N. "
               "Then there is C > 0 such that for every t > 0 and N >= 1, "
               "P(ms(X_N) >= t C N^(2 val e)) <= 1/t + P(E_N^c). (Markov's inequality plus the event's complement.)"),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ) (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)]
  [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] (n : ℝ → ℕ) (X X' : ∀ N, Ω N → Fin (n N) → ℝ)
  (E : ∀ N, Set (Ω N)), (∀ N ω, ω ∈ E N → X N ω = X' N ω) → Rules.MsInt Ω n X' →
  ∀ e : Rules.Exp, Rules.Upper A r (Rules.EQ Ω n X') e →
    ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
      volume.real {ω | t * (C * N ^ (2 * Rules.Exp.val A r e)) ≤ Ops.meanSquare (n N) (X N ω)}
        ≤ 1 / t + volume.real (E N)ᶜ""",
)

RULE_MODEL_MLP2_TRAINED = Claim(
    name="rule_model_mlp2_trained",
    bounds=Bounds.UPPER,
    used_by=("solve.evaluate on the derived 2-hidden-layer ReLU MLP + Adam (the dump's mlp2_relu): soundness "
             "for a network trained by backpropagation, with no "
             "gradient independence"),
    statement=("The engine's derived exponents bound the 2-hidden-layer ReLU MLP + Adam for a network TRAINED by "
               "backpropagation: round 3's `rule_model_mlp2_real` with the gradient-independence hypothesis "
               "(`hindD`: init rows independent of each channel's change) REMOVED. " + _SEMANTICS +
               "Hypotheses (`Mlp2Hop`, `Mlp2TClaims`): an event E (one per N) on which each init matrix W0 has |W0 "
               "v|^2 <= 64 sd^2 (m + n) |v|^2 for all v; the trained quantities of layers 1 and 2 (grown part, step) "
               "and bias steps are zero off E, so every channel's change is zero off E (derived); for each linear "
               "layer: the BASE POINT's forward claim as in `rule_model_mlp2_real` (orthogonal entries of second "
               "moment sd^2 in L^2, each row independent of the layer's input at the base point: "
               "claims.LINEAR_INIT_FORWARD; true at initialisation, false for a grown bias trained through the layer's "
               "own init weights, see docs/findings.md), the sizes, the init / step / grown scales, and the update "
               "structure's actions (the step on the input and on the shared change, the grown part on each change, "
               "each at most a constant times its model value: ASSUMED, as in round 3). "
               "" + _HYPS + _SCOPE + "NOTHING is assumed about how the changes (or the grown parts, steps, "
               "biases) depend on the init weights. Conclusion: every tensor's expected mean square at the base point "
               "and each channel's expected mean-square change (the change on E, zero off E) is at most a constant "
               "times width^(2e) for its exponent e in the model's evaluation of the graph (`EvaluatesTo 1 Mlp2.ops Mlp2.vals`, "
               "the lax run; the strict run agrees, `Mlp2.evaluate_eq`), which the differential test checks equal to the engine's. The init matrix's action on each channel's "
               "change is bounded by its operator norm (`trained_opnorm_gain`) with the spectral gain the model's "
               "`propagationGain` dominates (`trained_propagation_gain`): W_in: 0, W_h1: 1/2, W_out: 1 (the "
               "'independent' reading would give 1/2 for W_out, which backprop-built changes violate). Not covered: "
               "the update's and grown part's actions (hypotheses until derived from the optimizer), Muon, attention, "
               "other graphs."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n1 n2 n3 : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (M : Rules.Mlp2Net Ω d0 n1 n2 n3),
  Rules.Trained.Mlp2Hop M E → Rules.Trained.Mlp2TClaims M A r E →
    Rules.EvaluatesTo 1 Rules.Mlp2.ops Rules.Mlp2.vals ∧ ∀ i (hi : i < Rules.Mlp2.vals.length),
      Rules.ChangeR A r (M.q i) Rules.Mlp2.vals[i]""",
)

RULE_MODEL_MLP2_TRAINED_GAUSSIAN = Claim(
    name="rule_model_mlp2_trained_gaussian",
    conditional_on=("base-point rows independent of the layer input (fails for grown biases)",),
    bounds=Bounds.UPPER,
    used_by=("solve.evaluate on the derived MLP + Adam, Gaussian init: the bounds hold for the network's own changes "
             "on an event of probability 1 - O((9 e^-8)^width)"),
    statement=("Gaussian instance of `rule_model_mlp2_trained`. The init matrices are W0_l = sd_l Z_l with independent "
               "standard Gaussian entries Z_l (`Mlp2IsGauss`). Let E be the event on which all three Z_l have |Z v|^2 "
               "<= 64 (m + n) |v|^2 for every v. For ANY network M of the shape (any random grown parts, steps, bias "
               "steps: any training history), let T = `mlp2Trunc E M` be M with those trained quantities replaced by "
               "zero off E. If T satisfies `Mlp2TClaims` (the claims of `rule_model_mlp2_trained` for T and E, minus "
               "the operator-norm hypothesis, which is derived), then: (1) every tensor's expected mean square at the "
               "base point and each channel's change of T are at most a constant times width^(2e) (e of the evaluation "
               "of `Mlp2.ops`, as there); (2) on E, T's change tensors in every channel ARE M's own (`Mlp2Agree`), so "
               "(1) bounds E[1_E ms(change of M)] <= E[ms(change of T)], which is P(E) E[ms(change of M) | E] (it does "
               "NOT bound the unconditional E[ms(change of M)]; the in-probability form does); (3) the complement of E "
               "has probability at most (9 e^-8)^(d0 + n1) + (9 e^-8)^(n1 + n2) + (9 e^-8)^(n2 + n3). "
               "`trained_conditioning` and `trained_in_probability` convert (1)-(3) to conditional and in-probability "
               "bounds. The base point's forward hypotheses (rows of W0 independent of the layer's input at the base "
               "point) remain hypotheses of `Mlp2TClaims`: they hold at initialisation (B = 0) and fail for grown "
               "biases trained through the readout's init weights (docs/findings.md). " + _SCOPE),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n1 n2 n3 : ℝ → ℕ) (M : Rules.Mlp2Net Ω d0 n1 n2 n3)
    (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ) (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ)
    (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ),
  (∀ N, iIndepFun (fun q : Fin (n1 N) × Fin (d0 N) => Z1 N q.1 q.2)) →
  (∀ N i j, HasLaw (Z1 N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (n2 N) × Fin (n1 N) => Z2 N q.1 q.2)) →
  (∀ N i j, HasLaw (Z2 N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (n3 N) × Fin (n2 N) => Z3 N q.1 q.2)) →
  (∀ N i j, HasLaw (Z3 N i j) (gaussianReal 0 1)) →
  Rules.Trained.Mlp2IsGauss M Z1 Z2 Z3 →
  Rules.Trained.Mlp2TClaims (Rules.Trained.mlp2Trunc (Rules.Trained.Mlp2Event Z1 Z2 Z3) M) A r
    (Rules.Trained.Mlp2Event Z1 Z2 Z3) →
  (Rules.EvaluatesTo 1 Rules.Mlp2.ops Rules.Mlp2.vals ∧ ∀ i (hi : i < Rules.Mlp2.vals.length),
    Rules.ChangeR A r ((Rules.Trained.mlp2Trunc (Rules.Trained.Mlp2Event Z1 Z2 Z3) M).q i) Rules.Mlp2.vals[i]) ∧
  (∀ N (ω : Ω N), ω ∈ Rules.Trained.Mlp2Event Z1 Z2 Z3 N →
    Rules.Trained.Mlp2Agree M (Rules.Trained.mlp2Trunc (Rules.Trained.Mlp2Event Z1 Z2 Z3) M) N ω) ∧
  (∀ N, volume (Rules.Trained.Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
    + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N)))""",
)

_OPT_COMMON = (
    "Same semantics and hypotheses as `rule_model_mlp2_trained` for the base point (`Mlp2TBase`: forward claims of "
    "claims.LINEAR_INIT_FORWARD at the base point, sizes, scales, entries of every change in L^2, integrability), the "
    "operator-norm event E (`Mlp2Hop`) and the vanishing of the trained quantities off E, EXCEPT that the update "
    "structure's actions are no longer assumed: they are derived from the executed optimizer step "
    "(UpdateActions: `actions_of_adam` / `actions_of_muon`, which hold for every input and every change however "
    "they depend on anything, because the executed step has entries bounded by a constant of the betas "
    "(Adam, any gradient sequence) resp. operator norm at most 1.21 (Muon's Newton-Schulz direction of any matrix)). "
    "Their only use of independence (the integrability of the init part's action) is replaced by the operator-norm "
    "event (`msInt_init_of_event`, applied to the layer with a zero init matrix). " + _OPT_NOTES + _HYPS + _SCOPE)

RULE_MODEL_MLP2_ADAM_TRAINED = Claim(
    name="rule_model_mlp2_adam_trained",
    bounds=Bounds.UPPER,
    used_by=("solve.evaluate on the derived MLP + Adam: no gradient independence and no assumed actions "
             "(UpdateActions' `actions_of_adam` discharges them)"),
    statement=(_OPT_COMMON +
               "Adam: `Mlp2Adam`: each layer's step at count t >= 1 is -eta_t adamDir(g) (the shipped Adam update of "
               "each entry's own gradient sequence g, ANY sequence, 0 <= beta1, beta1^2 < beta2 < 1, eps >= 0) and its "
               "grown part the sum of the earlier steps, |eta_s| <= eta_max with eta_max^2 of the scales: W_in 1, "
               "W_h1 width^-1, W_out width^-1 (the engine's learning rates); entries measurable. Conclusion as "
               "`rule_model_mlp2_trained`: every tensor's expected mean square at the base point and each channel's "
               "change (on E) is at most a constant times width^(2e), e of the evaluation of `Mlp2.ops`."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n1 n2 n3 : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (M : Rules.Mlp2Net Ω d0 n1 n2 n3),
  Rules.Trained.Mlp2Hop M E → Rules.Trained.Mlp2TBase M A r → (∀ N, ∀ ω, ω ∉ E N → Rules.Trained.Mlp2Vanish M N ω) →
  Rules.Trained.Mlp2Adam M A r →
    Rules.EvaluatesTo 1 Rules.Mlp2.ops Rules.Mlp2.vals ∧ ∀ i (hi : i < Rules.Mlp2.vals.length),
      Rules.ChangeR A r (M.q i) Rules.Mlp2.vals[i]""",
)

RULE_MODEL_MLP2_MUON_TRAINED = Claim(
    name="rule_model_mlp2_muon_trained",
    bounds=Bounds.UPPER,
    used_by=("solve.evaluate on the derived MLP + Muon (`MlpMuon.ops`): no gradient independence and no assumed "
             "actions (UpdateActions' `actions_of_muon`)"),
    statement=(_OPT_COMMON +
               "Muon (plain): `Mlp2Muon`: each matrix's step at count t >= 1 is -eta_t `Ops.orthogonalise` (the "
               "executed Newton-Schulz direction) of an ARBITRARY matrix (the optimizer's combination of gradient and "
               "momentum) and its grown part the sum of the earlier steps, |eta_s| <= eta_max; with the rank scale "
               "min(n, m) the flat entry scale (1.21 eta_max)^2 min(n, m) / (m n) has the scales of W_in 1, W_h1 "
               "width^-1/2, W_out width^-1; the model's flat update gains n^2 / min(n, m) (kernel-checked: [1], "
               "[width^1/2], [width^1]). Conclusion as `rule_model_mlp2_trained`, for the evaluation of `MlpMuon.ops` "
               "(the differential test's `mlp2_relu_muon`; its values are Adam's). Not covered: the rank-capped Muon."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n1 n2 n3 : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (M : Rules.Mlp2Net Ω d0 n1 n2 n3),
  Rules.Trained.Mlp2Hop M E → Rules.Trained.Mlp2TBase M A r → (∀ N, ∀ ω, ω ∉ E N → Rules.Trained.Mlp2Vanish M N ω) →
  Rules.Trained.Mlp2Muon M A r →
    Rules.EvaluatesTo 1 Rules.MlpMuon.ops Rules.Mlp2.vals ∧ ∀ i (hi : i < Rules.Mlp2.vals.length),
      Rules.ChangeR A r (M.q i) Rules.Mlp2.vals[i]""",
)

_GAUSS_BINDERS = """∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n1 n2 n3 : ℝ → ℕ) (M : Rules.Mlp2Net Ω d0 n1 n2 n3)
    (Z1 : ∀ N, Fin (n1 N) → Fin (d0 N) → Ω N → ℝ) (Z2 : ∀ N, Fin (n2 N) → Fin (n1 N) → Ω N → ℝ)
    (Z3 : ∀ N, Fin (n3 N) → Fin (n2 N) → Ω N → ℝ),
  (∀ N i j, Measurable (Z1 N i j)) → (∀ N i j, Measurable (Z2 N i j)) → (∀ N i j, Measurable (Z3 N i j)) →
  (∀ N, iIndepFun (fun q : Fin (n1 N) × Fin (d0 N) => Z1 N q.1 q.2)) →
  (∀ N i j, HasLaw (Z1 N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (n2 N) × Fin (n1 N) => Z2 N q.1 q.2)) →
  (∀ N i j, HasLaw (Z2 N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (n3 N) × Fin (n2 N) => Z3 N q.1 q.2)) →
  (∀ N i j, HasLaw (Z3 N i j) (gaussianReal 0 1)) →
  Rules.Trained.Mlp2IsGauss M Z1 Z2 Z3 →"""


# the model's evaluation of each graph (`X.evaluates`; the strict run agrees, `X.evaluate_eq`)
_VALS = {"Mlp2.ops": "Mlp2.vals", "MlpMuon.ops": "Mlp2.vals"}


def _gauss_concl(ops: str) -> str:
    vals = _VALS[ops]
    return f"""
  Rules.Trained.Mlp2TBase (Rules.Trained.mlp2Trunc (Rules.Trained.Mlp2Event Z1 Z2 Z3) M) A r →
  (Rules.EvaluatesTo 1 Rules.{ops} Rules.{vals} ∧ ∀ i (hi : i < Rules.{vals}.length),
    Rules.ChangeR A r ((Rules.Trained.mlp2Trunc (Rules.Trained.Mlp2Event Z1 Z2 Z3) M).q i) Rules.{vals}[i]) ∧
  (∀ N (ω : Ω N), ω ∈ Rules.Trained.Mlp2Event Z1 Z2 Z3 N →
    Rules.Trained.Mlp2Agree M (Rules.Trained.mlp2Trunc (Rules.Trained.Mlp2Event Z1 Z2 Z3) M) N ω) ∧
  (∀ N, volume (Rules.Trained.Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
    + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N)))"""


_NATURAL = (
    "NATURAL FORM. The network M is ANY network (any random gradients, any training history) whose layers' steps "
    "and grown parts have the optimizer's form below, with Gaussian init matrices W0_l = sd_l Z_l (measurable "
    "standard Gaussian Z_l with independent entries). Let E be the event on which all three Z_l have |Z v|^2 <= "
    "64 (m + n) |v|^2 for all v (measurable), T = `mlp2Trunc E M` the network with its trained quantities replaced "
    "by zero off E. Truncation preserves the optimizer's form (off E the step is the optimizer's direction of the "
    "zero gradient / matrix, which is zero). If T satisfies the base-point hypotheses `Mlp2TBase`, then (1) every "
    "tensor's expected mean square at the base point and each channel's change of T are at most a constant times "
    "width^(2e), e of the model's evaluation of the graph (`Mlp2.ops`; Muon: `MlpMuon.ops`), "
    "which the differential test checks equal to the engine's; (2) on E, T's change tensors in every channel are M's "
    "own (`Mlp2Agree`); (3) E fails "
    "with probability at most (9 e^-8)^(d0 + n1) + (9 e^-8)^(n1 + n2) + (9 e^-8)^(n2 + n3). The base point's forward "
    "hypotheses (rows of W0 independent of the layer's input at the base point) hold at initialisation (biases at "
    "their initial value) and fail for grown biases trained through the readout's init weights "
    "(docs/findings.md). It bounds E[1_E ms(change of M)] (<= E[ms(change of T)]), not the unconditional E[ms]. " +
    _OPT_NOTES + _HYPS + _SCOPE)

RULE_MODEL_MLP2_ADAM_TRAINED_GAUSSIAN = Claim(
    name="rule_model_mlp2_adam_trained_gaussian",
    bounds=Bounds.UPPER,
    witness=History.GRADIENT,
    used_by=("the end-to-end statement for the derived MLP + Adam with Gaussian init: no gradient independence, no "
             "assumed actions, the bounds on an event of probability 1 - O((9 e^-8)^width)"),
    statement=(_NATURAL + "Adam form: `Mlp2Adam` (as in `rule_model_mlp2_adam_trained`: each step is -eta_t adamDir "
               "of arbitrary gradient sequences, eta_max^2 of the engine's learning-rate scales). "
               "Not covered: the update's actions are derived, the forward claims at the base point are "
               "hypotheses, Muon (see `rule_model_mlp2_muon_trained_gaussian`), attention, other graphs."),
    terms=(),
    lean_identity=_GAUSS_BINDERS + "\n  Rules.Trained.Mlp2Adam M A r →" + _gauss_concl("Mlp2.ops"),
)

RULE_MODEL_MLP2_MUON_TRAINED_GAUSSIAN = Claim(
    name="rule_model_mlp2_muon_trained_gaussian",
    bounds=Bounds.UPPER,
    witness=History.GRADIENT,
    used_by=("the end-to-end statement for the derived MLP + Muon with Gaussian init: no gradient independence, no "
             "assumed actions"),
    statement=(_NATURAL + "Muon form: `Mlp2Muon` (as in `rule_model_mlp2_muon_trained`: each step is -eta_t "
               "`Ops.orthogonalise` of an arbitrary matrix, plain Muon, `MlpMuon.ops`). Not covered: rank-capped "
               "Muon."),
    terms=(),
    lean_identity=_GAUSS_BINDERS + "\n  Rules.Trained.Mlp2Muon M A r →" + _gauss_concl("MlpMuon.ops"),
)

TRAINED_NONVACUOUS = Claim(
    name="trained_nonvacuous",
    bounds=Bounds.UPPER,
    witness=History.ZERO,
    used_by=("the satisfiability of the trained theorems' hypotheses on a GROWING ray (an integer-valued size cannot "
             "equal c N^v on every real N >= 1, so hypotheses stated that way would be vacuous; sizes here are Theta "
             "bounds)"),
    statement=("A concrete instance of `rule_model_mlp2_adam_trained_gaussian` and "
               "`rule_model_mlp2_muon_trained_gaussian`. Ray: one axis `width` with rate 1. Sizes: input 1, hidden "
               "widths n1 = n2 = ceil(N) + 1 (Theta(N), `ThetaSize` (= `Rules.SizeTheta`) with exponent width^1, of "
               "positive value 1), output 1. Probability space for each N: independent standard Gaussians, one per "
               "entry of the three init matrices (a product of Gaussian measures); init W0_1 = Z1, W0_2 = N^(-1/2) Z2, "
               "W0_3 = N^(-1) Z3 (the engine's init scales, non-degenerate); input the all-ones vector, biases and "
               "bias steps zero (the base point is the initial point, so the forward claims' independence holds); the "
               "training history is TRIVIAL (every grown part and step is zero, which is Adam's / Muon's step form "
               "with learning rate 0). All hypotheses hold: `Mlp2TBase` of the truncated network (forward claims with "
               "the moment fields derived from the Gaussian law, row independence from the independence of disjoint "
               "coordinate sets, L^2 entries, sizes, scales, integrability), `Mlp2Adam`, `Mlp2Muon`, `Mlp2IsGauss`, "
               "measurability, independence and law of the Z's. The conclusions (the engine's exponents bound every "
               "tensor and change; probability of the event) therefore hold for it. This shows the hypotheses are "
               "jointly satisfiable on a growing ray with Gaussian init; it does not show that nontrivial training "
               "histories satisfy the update hypotheses (`Mlp2Adam` is satisfiable by every Adam trajectory by the "
               "theorem's own form; the integrability and L^2 hypotheses of the changes are what a nonzero history "
               "must supply)."),
    terms=(),
    lean_identity="""Rules.Trained.Mlp2TBase (Rules.Trained.mlp2Trunc
      (Rules.Trained.Mlp2Event Rules.Trained.Witness.Z1 Rules.Trained.Witness.Z2 Rules.Trained.Witness.Z3)
      Rules.Trained.Witness.net) Rules.Trained.Witness.A Rules.Trained.Witness.r ∧
  Rules.Trained.Mlp2Adam Rules.Trained.Witness.net Rules.Trained.Witness.A Rules.Trained.Witness.r ∧
  Rules.Trained.Mlp2Muon Rules.Trained.Witness.net Rules.Trained.Witness.A Rules.Trained.Witness.r ∧
  Rules.Trained.Mlp2IsGauss Rules.Trained.Witness.net Rules.Trained.Witness.Z1 Rules.Trained.Witness.Z2
    Rules.Trained.Witness.Z3 ∧
  Rules.Trained.ThetaSize Rules.Trained.Witness.A Rules.Trained.Witness.r Rules.Trained.Witness.n1
    (Rules.Mlp2.width 1) ∧
  0 < Rules.Exp.val Rules.Trained.Witness.A Rules.Trained.Witness.r (Rules.Mlp2.width 1) ∧
  (Rules.EvaluatesTo 1 Rules.Mlp2.ops Rules.Mlp2.vals ∧ ∀ i (hi : i < Rules.Mlp2.vals.length),
    Rules.ChangeR Rules.Trained.Witness.A Rules.Trained.Witness.r
      ((Rules.Trained.mlp2Trunc (Rules.Trained.Mlp2Event Rules.Trained.Witness.Z1 Rules.Trained.Witness.Z2
        Rules.Trained.Witness.Z3) Rules.Trained.Witness.net).q i) Rules.Mlp2.vals[i])""",
)

TRAINED_OUTPUT_IN_PROBABILITY = Claim(
    name="trained_output_in_probability",
    bounds=Bounds.UPPER,
    used_by=("reading the trained theorems' bounds on the output (logit) change as an in-probability bound for the "
             "untruncated network M, per channel of its output-change decomposition (M.dz3 c: shared / local / "
             "prop / prop_grown)"),
    statement=("Let T agree with M on the events E_N in every change tensor (`Mlp2Agree`, as the truncation "
               "`mlp2Trunc E M` does), let the mean square of T's output change per channel (dz3) be integrable, and "
               "let the model's evaluation of `Mlp2.ops` (`Mlp2.vals`) bound T (the conclusion of "
               "`rule_model_mlp2_trained` / the Gaussian theorems). Then for each channel c of the output change whose exponent e in that evaluation is "
               "present: there is "
               "C > 0 such that for all t > 0 and N >= 1, P(ms(change of M, channel c) >= t C N^(2 val e)) <= 1/t + "
               "P(E_N^c). (Markov for the truncated bound plus the event's complement; `trained_in_probability` "
               "specialised to the output.) " + _SCOPE),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ) (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)]
  [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] (d0 n1 n2 n3 : ℝ → ℕ) (E : ∀ N, Set (Ω N))
  (M T : Rules.Mlp2Net Ω d0 n1 n2 n3),
  (∀ N (ω : Ω N), ω ∈ E N → Rules.Trained.Mlp2Agree M T N ω) → (∀ c, Rules.MsInt Ω n3 (T.dz3 c)) →
  (∀ i (hi : i < Rules.Mlp2.vals.length), Rules.ChangeR A r (T.q i) Rules.Mlp2.vals[i]) →
  ∃ (h8 : 8 < Rules.Mlp2.vals.length), let v := Rules.Mlp2.vals[8]
  (∀ e, v.2.1 = some e → ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
    volume.real {ω : Ω N | t * (C * N ^ (2 * Rules.Exp.val A r e)) ≤ Ops.meanSquare (n3 N) (M.dz3 0 N ω)}
      ≤ 1 / t + volume.real (E N)ᶜ) ∧
  (∀ e, v.2.2.1 = some e → ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
    volume.real {ω : Ω N | t * (C * N ^ (2 * Rules.Exp.val A r e)) ≤ Ops.meanSquare (n3 N) (M.dz3 1 N ω)}
      ≤ 1 / t + volume.real (E N)ᶜ) ∧
  (∀ e, v.2.2.2.1 = some e → ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
    volume.real {ω : Ω N | t * (C * N ^ (2 * Rules.Exp.val A r e)) ≤ Ops.meanSquare (n3 N) (M.dz3 2 N ω)}
      ≤ 1 / t + volume.real (E N)ᶜ) ∧
  (∀ e, v.2.2.2.2 = some e → ∃ C : ℝ, 0 < C ∧ ∀ t : ℝ, 0 < t → ∀ N : ℝ, 1 ≤ N →
    volume.real {ω : Ω N | t * (C * N ^ (2 * Rules.Exp.val A r e)) ≤ Ops.meanSquare (n3 N) (M.dz3 3 N ω)}
      ≤ 1 / t + volume.real (E N)ᶜ)""",
)

_HIST_COMMON = (
    "Non-vacuity of `rule_model_mlp2_{opt}_trained_gaussian` with a NONZERO training history (extends "
    "`trained_nonvacuous`, whose history is trivial: learning rate 0). Same witness: one axis `width` of rate 1; sizes "
    "d0 = 1, n1 = n2 = ceil(N) + 1 (Theta(N)), n3 = 1; independent standard Gaussians per entry of the three init "
    "matrices, W0_1 = Z1, W0_2 = N^(-1/2) Z2, W0_3 = N^(-1) Z3; input all-ones; biases and bias steps 0 (the base "
    "point is the initial point, so the forward claims' independence holds: they are base-point hypotheses and the "
    "witness only has to satisfy them at init). HISTORY: t >= 1 optimizer steps on the loss l(f) = sum_i z3_i at the "
    "witness input, the gradient of each weight matrix being the closed-form backprop gradient AT THE INITIAL POINT: "
    "dW_out = 1 h2^T, dW_h1 = delta2 h1^T, dW_in = delta1 x^T with delta2_j = (sum_i W3_ij) 1[y2_j > 0] and delta1_i = "
    "(sum_j delta2_j W2_ji) 1[y1_i > 0] (`Witness.grad1/2/3`): nonconstant measurable functions of the Gaussian init, "
    "and the steps of the earlier layers depend on the readout's init weights (the dependence gradient independence "
    "would forbid; `Witness.StepsNonzero`). The gradient is FROZEN: the same gradient at all t steps, whereas gradient "
    "descent would re-evaluate it at the updated weights (the natural theorems' form allows arbitrary gradient "
    "sequences, so this is a legitimate instance of the form, not the trajectory of gradient flow). {opt_text}"
    "THEOREM (for all such parameters): (1) every hypothesis of the natural theorem holds: `Mlp2TBase` of the "
    "truncated network (forward claims at the base point, sizes, scales, and the L^2 entries and integrable mean "
    "squares of EVERY change in EVERY channel, which the generic lemmas of History.lean derive from the measurability "
    "and entrywise boundedness of the steps: bounded step times L^2 activation, or operator-norm-bounded init matrix "
    "times a change that vanishes off the event E), `Mlp2{Opt}` (the layers' steps and grown parts ARE the executed "
    "optimizer's: `{step}`), `Mlp2IsGauss`; (2) hence its conclusion: the engine's exponents bound every tensor and "
    "change of the truncated network; (3) for c != 0 the steps are nonzero and depend on the readout's init "
    "(`StepsNonzero` at every width N >= 1: two draws in E agreeing on Z1, Z2 and differing in Z3, with the (0,0) "
    "entries of the steps of W_in and W_h1 nonzero in the first and zero in the second, and W_out's nonzero in the "
    "first). NOT shown: one frozen gradient of one specific loss (no loss-dependent or multi-step trajectory), the "
    "base point is the init and the biases are not trained (bias steps 0; the forward hypotheses fail at a grown base "
    "point, docs/findings.md), a single input, nonzero-ness is checked only at the two single-entry draws and at the "
    "(0,0) entries (the SIZE of the steps is the theorem's content, checked numerically in "
    "tests/test_claims_trained_rules.py), and the conclusion bounds the truncation to E (probability >= 1 - the three "
    "tails), as the natural theorem does.")

_HIST_BINDERS_ADAM = (
    "∀ (b1 b2 ε : ℝ), 0 ≤ b1 → b1 ^ 2 < b2 → b2 < 1 → 0 ≤ ε → ∀ (t : ℕ), 1 ≤ t → ∀ c : ℝ,\n")

_W = "Rules.Trained.Witness"
_EVENT = f"(Rules.Trained.Mlp2Event {_W}.Z1 {_W}.Z2 {_W}.Z3)"


def _hist_identity(binders: str, net: str, opt: str, ops: str) -> str:
    vals = _VALS[ops]
    return (binders +
            f"  Rules.Trained.Mlp2TBase (Rules.Trained.mlp2Trunc {_EVENT} ({net})) {_W}.A {_W}.r ∧\n"
            f"  Rules.Trained.Mlp2{opt} ({net}) {_W}.A {_W}.r ∧\n"
            f"  Rules.Trained.Mlp2IsGauss ({net}) {_W}.Z1 {_W}.Z2 {_W}.Z3 ∧\n"
            f"  (Rules.EvaluatesTo 1 Rules.{ops} Rules.{vals} ∧ ∀ i (hi : i < Rules.{vals}.length),\n"
            f"    Rules.ChangeR {_W}.A {_W}.r ((Rules.Trained.mlp2Trunc {_EVENT} ({net})).q i) Rules.{vals}[i]) ∧\n"
            f"  (c ≠ 0 → ∀ N : ℝ, 1 ≤ N → {_W}.StepsNonzero ({net}) N)")


TRAINED_NONVACUOUS_HISTORY = Claim(
    name="trained_nonvacuous_history",
    bounds=Bounds.UPPER,
    witness=History.GRADIENT,
    used_by=("the satisfiability of `rule_model_mlp2_adam_trained_gaussian`'s hypotheses with a NONZERO training "
             "history whose steps depend on the init weights"),
    statement=(_HIST_COMMON.format(
        opt="adam", Opt="Adam", step="Witness.adamStep",
        opt_text=("OPTIMIZER: Adam (`Witness.histAdamE`): the step at count t is -eta adamDir of the (constant) "
                  "gradient sequence and the grown part the sum of the t - 1 earlier steps, with any betas "
                  "0 <= b1, b1^2 < b2 < 1, eps >= 0 and ANY c, with the engine's learning-rate scales eta = c (W_in), "
                  "c / N (W_h1, W_out) at every step. Executed Adam on a constant gradient gamma has direction "
                  "gamma / (|gamma| + eps) (`adamDir_const`). ")) ),
    terms=(),
    lean_identity=_hist_identity(_HIST_BINDERS_ADAM, f"{_W}.histAdamE b1 b2 ε t c", "Adam", "Mlp2.ops"),
)

TRAINED_NONVACUOUS_HISTORY_MUON = Claim(
    name="trained_nonvacuous_history_muon",
    bounds=Bounds.UPPER,
    witness=History.GRADIENT,
    used_by=("the satisfiability of `rule_model_mlp2_muon_trained_gaussian`'s hypotheses with a NONZERO training "
             "history whose steps depend on the init weights"),
    statement=(_HIST_COMMON.format(
        opt="muon", Opt="Muon", step="Witness.muonStep",
        opt_text=("OPTIMIZER: plain Muon (`Witness.histMuonE`, no momentum: the matrix whose direction is taken IS the "
                  "gradient matrix): the step at count t is -eta `Ops.orthogonalise ks eps` (the executed "
                  "Newton-Schulz direction) of the gradient matrix, the grown part the sum of the t - 1 earlier "
                  "steps, any ks, any eps >= 0, ANY c, with the learning rates whose flat entry scale "
                  "(1.21 eta)^2 min(n, m) / (m n) has the model's scales: eta = c sqrt(N) (W_in), c (W_h1), "
                  "c / sqrt(N) (W_out) (`upper_muon1/2/3`). Nonzero-ness of the steps rests on the Newton-Schulz "
                  "spectral identity: at the single-entry draw each gradient matrix is a positive multiple of "
                  "e_0 e_0^T whose direction has entry p^ks(r) > 0 (`orthogonalise_single_pos`). "))),
    terms=(),
    lean_identity=_hist_identity(
        "∀ (ks : ℕ) (eps : ℝ → ℝ), (∀ N, 0 ≤ eps N) → ∀ (t : ℕ), 1 ≤ t → ∀ c : ℝ,\n",
        f"{_W}.histMuonE ks eps t c", "Muon", "MlpMuon.ops"),
)

CLAIMS: tuple[Claim, ...] = (TRAINED_OPNORM_GAIN, TRAINED_GAUSSIAN_EVENT, PROPAGATION_SPLIT,
                             PROPAGATION_SPLIT_NONVACUOUS, PROPAGATION_ZDOT,
                             TRAINED_PROPAGATION_GAIN,
                             TRAINED_CONDITIONING, TRAINED_IN_PROBABILITY, TRAINED_OUTPUT_IN_PROBABILITY,
                             RULE_MODEL_MLP2_TRAINED,
                             RULE_MODEL_MLP2_TRAINED_GAUSSIAN, RULE_MODEL_MLP2_ADAM_TRAINED,
                             RULE_MODEL_MLP2_MUON_TRAINED, RULE_MODEL_MLP2_ADAM_TRAINED_GAUSSIAN,
                             RULE_MODEL_MLP2_MUON_TRAINED_GAUSSIAN, TRAINED_NONVACUOUS,
                             TRAINED_NONVACUOUS_HISTORY, TRAINED_NONVACUOUS_HISTORY_MUON)
