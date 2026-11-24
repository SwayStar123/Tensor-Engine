"""TP4b abcd stability and dynamical dichotomy, neural-tangent limits, clipping and weight decay."""

from .core import Claim, claim_exports

AREA = "TP4bDich"
LEAN_MODULES = (
    "TensorEngine.Proofs.TP4bLimits.Clip.BarEnergy",
    "TensorEngine.Proofs.TP4bLimits.Clip.DecayWitness",
    "TensorEngine.Proofs.TP4bLimits.Dichotomy.Classification",
    "TensorEngine.Proofs.TP4bLimits.Dichotomy.Initialization",
    "TensorEngine.Proofs.TP4bLimits.Dichotomy.Resonance",
)
LEAN_IMPORTS = ("Batteries.Tactic.OpenPrivate",) + LEAN_MODULES
LEAN_OPENS = (
    "TensorEngine.TP4bLimits",
    "TensorEngine.TP4bLimits.AbcdParam",
    "TensorEngine.TP4bLimits.NT",
    "TensorEngine.TP4bLimits.Clip",
    "TensorEngine.Programs.OuterAS",
    "MeasureTheory ProbabilityTheory Filter Topology",
    "scoped BigOperators",
    "private probeLogit from TensorEngine.Proofs.TP4bLimits.Dichotomy.Initialization",
    "private silentLogit from TensorEngine.Proofs.TP4bLimits.Clip.DecayWitness",
)
LEAN_UNIVERSES = ("u",)
EXTRA_THEOREMS = ("TP4bLimits.Clip.clipped_norm", "TP4bLimits.Clip.printed_clip_exceeds_unit",
                  "TP4bLimits.Experiment.regime_alternatives", "TP4bLimits.Experiment.resonant_exclusion_reduction")

_NO_RULE = "No rule consumes this claim"
_SMOOTH = ("The activation is differentiable with pseudo-Lipschitz derivative, and every error coordinate "
           "and layer/time optimizer map is pseudo-Lipschitz.")
_CLIP = ("Each layer clips its width-normalized Frobenius update at a positive threshold θ, using "
         "max(norm, θ)/θ. This corrects the printed minimum [TP4b:2410–2417, 2535–2542].")
_EXPERIMENT = ("The plain Gaussian MLP has fixed data with a nonzero input, a ReLU-like activation and a "
               "pseudo-Lipschitz optimizer that preserves sign on first-step inputs "
               "[TP4b:1400–1411, Assumption 2.8.2]. Almost-sure statements use independent draws across widths.")

TP4B_EQUIVALENT_IFF_SCALES = Claim(
    name="tp4b_equivalent_iff_scales",
    used_by=_NO_RULE,
    statement=("Two real abcd tuples differ by layerwise shifts (a+θ,b−θ,c−θ,d+θ) iff the layerwise "
               "triples (a+b,a+c,d−a) agree [TP4b:595–602, stmt:SGDsymmetry]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} (p q : AbcdParam L), p.Equivalent q ↔ ∀ i, p.scales i = q.scales i
""",
)

TP4B_HISTORY_SHIFT = Claim(
    name="tp4b_history_shift",
    used_by=_NO_RULE,
    statement=("At every width and time, the layerwise abcd shifts preserve the entire physical weight history "
               "of the plain MLP on shared draws, for any fixed entrywise optimizer history and error routine "
               "[TP4b:595–602, stmt:SGDsymmetry]."),
    terms=(),
    lean_identity="""
∀ {H d n B : ℕ} (p : AbcdParam (H+1)) (θ : Layer H → ℝ) (φ : ℝ → ℝ)
    (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (z : Draw H d n) (t : ℕ),
  history (p.shift θ) φ ξ R 0 (plain H d) z t = history p φ ξ R 0 (plain H d) z t
""",
)

TP4B_SGD_HISTORY = Claim(
    name="tp4b_sgd_history",
    used_by=_NO_RULE,
    statement=("At every positive width, plain SGD with any base rate and error maps has the same physical "
               "weight history on shared draws after replacing c by the layerwise c−d and setting d to zero "
               "[TP4b:605–612, eqn:abc_reduction]."),
    terms=(),
    lean_identity="""
∀ {H d n B : ℕ} (p : AbcdParam (H+1)) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (η : ℝ) (ε : ℕ → Rows B → Rows B) (hn : 0 < n) (z : Draw H d n) (t : ℕ),
  let R : Routine H B := ⟨η, fun _ s g => g (Fin.last s), ε⟩
  let abc := p.toSgd
  history p φ ξ R 0 (plain H d) z t =
    history ⟨abc.a, abc.b, abc.c, 0⟩ φ ξ R 0 (plain H d) z t
""",
)

TP4B_INIT_SCALES = Claim(
    name="tp4b_init_scales",
    used_by=_NO_RULE,
    statement=("Initial preactivation and activation mean squares in every hidden layer are eventually "
               "bounded above and away from zero a.s., and the initial logits are tight, iff a+b is "
               "zero at input, 1/2 at interior layers and at least 1/2 at readout. Tightness corrects "
               "the a.s. logit bound used by Lemma 2.8.10 [TP4b:417–428, 1482–1496, 1509–1516]. "
               + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1)),
  E.StableInit p ↔ p.InitStable
""",
)

TP4B_INIT_GRADIENT_SCALES = Claim(
    name="tp4b_init_gradient_scales",
    used_by=_NO_RULE,
    statement=("Under the stable initialization exponents, initial mean-square optimizer inputs are tight "
               "for every admissible schedule and eventually bounded away from zero a.s. in every layer "
               "for one positive-rate schedule, iff d_l = a_l+a_out+b_out in hidden layers and "
               "d_out = a_out. This corrects per-routine faithfulness by requiring an attainable lower "
               "bound and includes the readout as in Lemma 2.8.11 [TP4b:655–660, 1498–1502, 1521–1527]. "
               + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1)) (hi : p.InitStable),
  E.FaithfulAt p 0 ↔ p.InitFaithful
""",
)

TP4B_STABLE_FAITHFUL = Claim(
    name="tp4b_stable_faithful",
    used_by=_NO_RULE,
    statement=("Stability at initialization and throughout training, together with faithfulness at every "
               "time, is equivalent to the initialization stability and faithfulness exponent conditions "
               "and the training bounds r_l ≥ 0 in every layer, a_out+b_out+r ≥ 1 and b_out ≤ c_out, "
               "where r is the minimum of the hidden radii. This corrects Thm 2.8.12 by using tightness "
               "for initial logits and for changes from initialization at each fixed time under every "
               "admissible schedule. Initial preactivation and activation mean squares are eventually "
               "bounded above and away from zero a.s., and their mean-square changes are eventually "
               "bounded above a.s. Mean-square optimizer inputs are tight for every admissible schedule. "
               "Each finite prefix has one positive-rate schedule with a.s. eventual lower bounds in "
               "every layer, including the readout [TP4b:1431–1439, 1482–1549]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1)),
  (E.StableInit p ∧ E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) ↔
    p.InitStable ∧ p.InitFaithful ∧ p.TrainBounds
""",
)

TP4B_FIXES_BEFORE_ACTIVE = Claim(
    name="tp4b_fixes_before_active",
    used_by=_NO_RULE,
    statement=("Under the initialization stability and faithfulness exponents and the training bounds, "
               "if all hidden radii through a given layer are strictly positive, then at that layer "
               "the mean-square changes of preactivations and activations from initialization vanish "
               "a.s. at each fixed time for every admissible schedule. The changes in both width-normalized "
               "data-by-data Gram matrices also vanish a.s. [TP4b:1609–1645, 3035–3126, eq:Zzt]. "
               + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l : Fin (H+1)) (hr : ∀ j : Fin (H+1), j ≤ l → 0 < p.radius j.castSucc),
  ∀ post kernel, E.Fixes p post kernel l
""",
)

TP4B_LEARNS_AFTER_ACTIVE = Claim(
    name="tp4b_learns_after_active",
    used_by=_NO_RULE,
    statement=("Under the three exponent tests, a zero radius at or before a hidden layer gives, for each "
               "of its preactivation, activation and Gram observables, a schedule and time with an a.s. "
               "eventual positive lower bound on the displacement from initialization "
               "[TP4b:1675–1705, 3141–3231]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l j : Fin (H+1)) (hj : j ≤ l) (hr : p.radius j.castSucc = 0),
  ∀ post kernel, E.Learns p post kernel l
""",
)

TP4B_POSITIVE_OPERATOR = Claim(
    name="tp4b_positive_operator",
    used_by=_NO_RULE,
    statement=("Under the three exponent tests and r > 0, one operator of the error history gives every "
               "logit increment up to an a.s. vanishing error, for each schedule and time. It reads only "
               "the current error for memoryless Q and is time independent for layer-independent "
               "stationary Q [TP4b:1589–1605, 1675–1705]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) (hr : 0 < p.r),
  E.OperatorRegime p
""",
)

TP4B_NONTRIVIAL_IFF = Claim(
    name="tp4b_nontrivial_iff",
    used_by=_NO_RULE,
    statement=("Under the three exponent tests, some schedule and time have a logit displacement that "
               "does not vanish a.s. iff the readout radius is zero or a_out+b_out+r = 1 "
               "[TP4b:1572–1580, Thm 2.8.15]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds),
  E.Nontrivial p ↔ p.ActiveOutput
""",
)

TP4B_FEATURE_OUTPUT_LIMIT = Claim(
    name="tp4b_feature_output_limit",
    used_by=_NO_RULE,
    statement=("Under the three exponent tests and r = 0, every schedule has a deterministic logit "
               "trajectory starting at zero to which the executed logits converge a.s. at all finite "
               "times [TP4b:1675–1706, Thm 2.8.19(4)]. Its “the converse is not true” is not "
               "formalised. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : p.r = 0) (S : Schedule B), ∃ y : ℕ → Rows B, y 0 = 0 ∧
      ∀ᵐ z ∂widthLaw H d, ∀ t, Tendsto (fun n => E.f p S t (z n)) atTop (𝓝 (y t))
""",
)

TP4B_LEARNS_IFF_PREFIX_ZERO = Claim(
    name="tp4b_learns_iff_prefix_zero",
    used_by=_NO_RULE,
    statement=("Under the three exponent tests, each of the preactivation, activation and two Gram "
               "observables learns at a hidden layer iff some hidden radius at or below it is zero. The "
               "right side does not depend on the observable and is monotone in the layer, which is "
               "Thm 2.8.19(3) [TP4b:1628–1645, 1702]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (post kernel : Bool) (l : Fin (H+1)),
  E.Learns p post kernel l ↔ ∃ j ≤ l, p.radius j.castSucc = 0
""",
)

TP4B_FEATURE_IFF_ZERO = Claim(
    name="tp4b_feature_iff_zero",
    used_by=_NO_RULE,
    statement=("Under the three exponent tests, learning at some hidden layer and learning at the last "
               "are each equivalent to r = 0, and fixing all hidden layers and fixing the last are each "
               "equivalent to r > 0, for preactivations, activations and both data-by-data Grams. This is "
               "Thm 2.8.19(1) and (2b–i) [TP4b:1628–1645, 1675–1701]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) (post kernel : Bool),
  ((∃ l, E.Learns p post kernel l) ↔ p.r = 0) ∧
  (E.Learns p post kernel (Fin.last H) ↔ p.r = 0) ∧
  ((∀ l, E.Fixes p post kernel l) ↔ 0 < p.r) ∧
  (E.Fixes p post kernel (Fin.last H) ↔ 0 < p.r)
""",
)

TP4B_NONRESONANT_DICHOTOMY = Claim(
    name="tp4b_nonresonant_dichotomy",
    used_by=_NO_RULE,
    statement=("Under the three exponent tests and active output, if the readout radius is zero or no "
               "ReLU-asymptote power δ of the activation makes the feature power Σ δ^(H+1−l) over active hidden layers l "
               "equal 1, exactly one of feature learning and the error-history operator regime holds. "
               "This is Corollary 2.8.20 off resonance; the printed proof's exclusion step counts active "
               "layers instead of this power and compares two slopes that can agree "
               "[TP4b:1709–1711, 3195–3218, 3236–3264]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (h : ¬ E.Resonant p), E.ExclusiveRegimes p
""",
)

TP4B_INACTIVE_LAYER_POWER = Claim(
    name="tp4b_inactive_layer_power",
    used_by=_NO_RULE,
    statement=("Squared ReLU is ReLU-like with ReLU asymptote δ=2. For two hidden layers, any such "
               "activation and a masked example with nonzero input, the tuple with hidden radii 0, 1 and "
               "readout radius 1 passes the exponent tests and has active output. Its executed first logit "
               "increment tends a.s. at each fixed positive rate to F(η), and F(η)/η⁴ has a positive limit. "
               "This corrects the printed power “$\\eta^{e_{L}\\delta}$” = η², which counts active layers "
               "through “$e_{l}=s_{\\sigma}$” [TP4b:3196–3198, 3209, 3217, 3229, 3252]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
ReluLike (fun x : ℝ => (max x 0)^2) ∧ ReluAsymptote (fun x : ℝ => (max x 0)^2) 2 ∧
∀ {d B : ℕ} (E : Experiment 1 d B) (hδ : ReluAsymptote E.φ 2) (a : Fin B) (ha : ∃ i, E.data a i ≠ 0),
  let q : AbcdParam 2 := ⟨![0, 0, 1], ![0, 1/2, 0], ![0, 2, 1], 1⟩
  q.InitStable ∧ q.InitFaithful ∧ q.TrainBounds ∧ q.ActiveOutput ∧
    q.radius 0 = 0 ∧ q.radius 1 = 1 ∧ q.radius 2 = 1 ∧
    ∃ F : ℝ → ℝ, ∃ c : ℝ, 0 < c ∧
      (∀ η : ℝ, 0 < η → Vanishes (fun _ z =>
        E.f q (Experiment.singleProbe a η) 1 z a - E.f q (Experiment.singleProbe a η) 0 z a - F η)) ∧
      Tendsto (fun η => F η / η ^ (4 : ℝ)) atTop (𝓝 c)
""",
)

TP4B_MUP_FEATURE_LEARNING = Claim(
    name="tp4b_mup_feature_learning",
    used_by=_NO_RULE,
    statement=("The μP table passes the exponent tests, is nontrivial, learns at every hidden layer for "
               "every observable and admits no error-history operator: the paper's canonical "
               "feature-learning example [TP4b:700–717, 1712]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B),
  let q := AbcdParam.mup (H+1)
  q.InitStable ∧ q.InitFaithful ∧ q.TrainBounds ∧ E.Nontrivial q ∧
    (∀ post kernel l, E.Learns q post kernel l) ∧ ¬ E.OperatorRegime q
""",
)

TP4B_NTP_OPERATOR = Claim(
    name="tp4b_ntp_operator",
    used_by=_NO_RULE,
    statement=("The NTP table passes the exponent tests, is nontrivial, is in the error-history operator "
               "regime and fixes, so does not learn, every hidden layer for every observable: the paper's "
               "canonical operator-regime example [TP4b:907–926, 1712]. " + _EXPERIMENT),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B),
  let q := AbcdParam.ntp (H+1)
  q.InitStable ∧ q.InitFaithful ∧ q.TrainBounds ∧ E.Nontrivial q ∧ E.OperatorRegime q ∧
    ∀ post kernel l, E.Fixes q post kernel l ∧ ¬ E.Learns q post kernel l
""",
)

TP4B_ENDPOINT_READOUT_RADIUS = Claim(
    name="tp4b_endpoint_readout_radius",
    used_by=_NO_RULE,
    statement=("At one hidden layer both printed μP and NTP tables give readout radius zero. This corrects "
               "Remark 2.8.25's “and $r_{L+1}=1$” [TP4b:1748–1749] using the two named endpoints "
               "[TP4b:700–717, 907–926] and the definition [TP4b:1431–1439]."),
    terms=(),
    lean_identity="(mup 1).radius (Fin.last 1) = 0 ∧ (ntp 1).radius (Fin.last 1) = 0",
)

TP4B_UNIFORM_UNIQUE = Claim(
    name="tp4b_uniform_unique",
    used_by=_NO_RULE,
    statement=("At positive hidden depth and 0 ≤ s ≤ 1/2, UP_s is unique modulo layerwise abcd shifts "
               "under the initialization exponent conditions, hidden radii s, readout radius zero and "
               "readout initialization exponent 1−s. The zero corrects “and $r_{L+1}=1$” in "
               "Remark 2.8.25 [TP4b:1744–1750]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [NeZero L] (p : AbcdParam L) {s : ℝ} (hs : 0 ≤ s) (hs' : s ≤ 1/2),
  p.UniformConditions s ↔ (uniform L s).Equivalent p
""",
)

TP4B_ZERO_SIGNAL_GRADIENT = Claim(
    name="tp4b_zero_signal_gradient",
    used_by=_NO_RULE,
    statement=("For any experiment, abcd tuple, time, layer, width and draw, a schedule with zero current "
               "error map has zero current mean-square optimizer input. Setup 2.3.1 permits that error "
               "[TP4b:655–660], so a per-routine reading of “the input to $Q_{_{t}}^{l}$ is $\\Theta(1)$ "
               "for every $l \\in [L]$” [TP4b:1498–1502] requires correction."),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (S : Schedule B) (t : ℕ) (hs : S.error t = fun _ => 0) (l : Layer H) (n : ℕ)
    (z : Draw H d n), E.gradSize p S t l n z = 0
""",
)

TP4B_NTP_INITIAL_LOGITS_UNBOUNDED = Claim(
    name="tp4b_ntp_initial_logits_unbounded",
    used_by=_NO_RULE,
    statement=("For one hidden layer, input 1, squared ReLU, NTP Gaussian draws independent across widths "
               "and unit-rate SGD, almost surely the initial logit exceeds every natural magnitude bound "
               "infinitely often, and the first logits for constant errors +1 and −1 differ by a quantity "
               "tending to −7. This corrects the a.s. reading of “$\\ff_0=O(1)$” "
               "[TP4b:417–428, 1482–1496] and the all-routines equation with an operator on logits "
               "alone [TP4b:1593–1595, eqn:kernelupdate]."),
    terms=(),
    lean_identity="""
∀ᵐ z ∂widthLaw 0 1,
  (∀ b : ℕ, ∃ᶠ n in atTop, (b : ℝ) < |probeLogit 1 0 (z n)|) ∧
  Tendsto (fun n => probeLogit 1 1 (z n) - probeLogit (-1) 1 (z n)) atTop (𝓝 (-7))
""",
)

TP4B_DISJOINT_POSITIVE_PHASES = Claim(
    name="tp4b_disjoint_positive_phases",
    used_by=_NO_RULE,
    statement=("On three equiprobable atoms, centered, nonzero X=(1,−1,0) and Y=(−1/2,−1,3/2) "
               "have E[XY]=1/6 and E[ReLU(X)ReLU(Y)]=0. ReLU is measurable, nonnegative and preserves "
               "positivity. This refutes the step “$\\mathbb E XY\\ge0$ implies there is nonzero "
               "probability that both $X$ and $Y$ are positive” [TP4b:3281–3299, lem:preserve_positivity]."),
    terms=(),
    lean_identity="""
let X : Fin 3 → ℝ := ![1,-1,0]
let Y : Fin 3 → ℝ := ![-(1/2),-1,3/2]
(∑ i, X i) = 0 ∧ (∑ i, Y i) = 0 ∧ X 0 ≠ 0 ∧ Y 0 ≠ 0 ∧
  (∑ i, X i * Y i) / 3 = 1/6 ∧ (∑ i, max (X i) 0 * max (Y i) 0) / 3 = 0
""",
)

TP4B_INTEGRAL_MUL_POS_OF_OVERLAP = Claim(
    name="tp4b_integral_mul_pos_of_overlap",
    used_by=_NO_RULE,
    statement=("If F and G are nonnegative and preserve positivity and F(X)G(Y) is integrable, "
               "positive measure of {X>0,Y>0} suffices for a strictly positive integral. This repairs the "
               "positivity implication used at [TP4b:3242, 3251, 3281–3299]."),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {μ : Measure Ω} {X Y : Ω → ℝ} {F G : ℝ → ℝ}
    (hF : ∀ x, 0 ≤ F x) (hG : ∀ x, 0 ≤ G x)
    (hF' : ∀ x, 0 < x → 0 < F x) (hG' : ∀ x, 0 < x → 0 < G x)
    (hi : Integrable (fun w => F (X w) * G (Y w)) μ)
    (hp : 0 < μ {w | 0 < X w ∧ 0 < Y w}),
  0 < ∫ w, F (X w) * G (Y w) ∂μ
""",
)

TP4B_RESONANT_SLOPES_CAN_AGREE = Claim(
    name="tp4b_resonant_slopes_can_agree",
    used_by=_NO_RULE,
    statement=("In a one-hidden-layer Gaussian MLP with scalar unit input, SGD and constant error −1, "
               "some negatively shifted softplus has ReLU asymptote δ=1. Its abcd tuple passes the "
               "initialization and training exponent conditions, has active output, r=0 and is resonant. "
               "At each fixed positive rate the first logit increment tends a.s. to frozenReadoutStep. "
               "Its large-rate slope agrees with its derivative at zero, correcting the asserted "
               "“$\\braket{\\widehat{W}_{0}^{L+1}}{\\tilde{x}_{1}^{L}} \\ne "
               "\\partial_\\eta \\braket{\\widehat{W}_{0}^{L+1}}{{x}_{1}^{L}}|_{\\eta=0}$” "
               "[TP4b:3259–3264]. Its large-rate intercept is strictly negative, so no error-history "
               "operator gives its logit increments."),
    terms=(),
    lean_identity="""
∃ (b : ℝ) (hφ : ReluLike (shiftedSoftplus b)),
  let E := resonanceExperiment b hφ
  let p := resonanceParam
  b < 0 ∧ ReluAsymptote E.φ 1 ∧ p.InitStable ∧ p.InitFaithful ∧ p.TrainBounds ∧
    p.ActiveOutput ∧ p.r = 0 ∧ E.Resonant p ∧
    (∀ η : ℝ, 0 < η → Vanishes (fun _ z =>
      E.f p (Experiment.singleProbe 0 η) 1 z 0 - E.f p (Experiment.singleProbe 0 η) 0 z 0 -
        frozenReadoutStep b η)) ∧
    Tendsto (fun η => frozenReadoutStep b η / η) atTop (𝓝 (deriv (frozenReadoutStep b) 0)) ∧
    let c := b * ∫ v : ℝ, max v 0 ∂gaussianReal 0 1
    c < 0 ∧ Tendsto (fun η => frozenReadoutStep b η - η * deriv (frozenReadoutStep b) 0)
      atTop (𝓝 c) ∧ ¬ E.OperatorRegime p
""",
)

TP4B_BASELINE_GP = Claim(
    name="tp4b_baseline_gp",
    used_by=_NO_RULE,
    statement=("The joint decay-only logits of the Gaussian scalar-output NTP MLP converge in law to a "
               "centered Gaussian with covariance baseCov. Each time-t copy multiplies all initial weights "
               "by ρ^t. The activation is differentiable with PL derivative [TP4b:755–765, 2369–2399]."),
    terms=(),
    lean_identity="""
∀ {d B : ℕ} (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (hφ : Differentiable ℝ φ)
    (hφ' : Blocks.PLx (fun z : Rows 1 => deriv φ (z 0))) (ρ : ℝ),
  TendstoInDistribution (fun n (z : Draw H d n) (i : Site T B) =>
    logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) z e) i.2)
    atTop WithLp.ofLp (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ))
""",
)

TP4B_NT_MEMORYFUL = Claim(
    name="tp4b_nt_memoryful",
    used_by=_NO_RULE,
    statement=("The fixed-horizon NTP logit trajectory converges jointly in distribution to the NT recursion "
               "from one Gaussian initial logit vector. At each step, the NT operator contracts the frozen "
               "Jacobian kets with the layer/time entrywise Q evaluated on the full error-weighted "
               "Jacobian history [TP4b:867–891, Defn 2.4.8 and Thm 2.4.9]. " + _SMOOTH),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (T : ℕ),
  TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => NT.output φ ξ R s.val z)
    atTop (fun g : EuclideanSpace ℝ (Site 0 B) =>
      trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T)
    (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H 0 φ ξ 1))
""",
)

TP4B_NT_TRANSPORT = Claim(
    name="tp4b_nt_transport",
    used_by=_NO_RULE,
    statement=("On any common space with Gaussian width marginals and a.s. convergence of the initial logits "
               "to f₀, the joint NTP trajectory converges a.s. to the NT recursion from f₀ for each fixed "
               "horizon. This supplies the coupling for the printed “$\\mathbf f_t\\xrightarrow{a.s.}"
               "\\mathring{\\mathbf f}_t$” [TP4b:843–856, 867–891]. " + _SMOOTH),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (hs : Smooth φ R)
    {S : Type u} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (f₀ : S → Rows B) (hf : ∀ᵐ ω ∂μ,
      Tendsto (fun n => NT.output φ ξ R 0 (Z n ω)) atTop (𝓝 (f₀ ω))) (T : ℕ),
  ∀ᵐ ω ∂μ, Tendsto (fun n (s : Fin (T+1)) => NT.output φ ξ R s.val (Z n ω))
    atTop (𝓝 (trajectory (tangent H 0 φ ξ 1) R (f₀ ω) T))
""",
)

TP4B_MU_BAR_ENERGY = Claim(
    name="tp4b_mu_bar_energy",
    used_by=_NO_RULE,
    statement=("For a prescribed μP gain history, the ket of each layer's raw update energy equals the "
               "second moment of its entrywise response to the joint error history. The hidden-layer "
               "integral uses independent gradient and activation row copies [TP4b:2513–2536]. " + _SMOOTH),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (γ : Gains H) (t : ℕ) (l : Layer H)
    (A : KetTable H d B) (hA : Represents A φ ξ R ρ)
    (m : Fin (H+1) → Bool → Measure (SiteValues t B))
    (hm : ∀ k b, RowKet (trainedRow φ ξ R ρ γ k b) (m k b)),
  let χ := fun s : Fin (t+1) => R.error s.val (fun a => (A γ s.val (.logit a)).ket)
  (A γ t (.updateEnergy l)).ket =
    ∫ v, response R.Q l t χ v ^ 2 ∂barLaw m ξ l
""",
)

TP4B_CLIPPED_MU_LIMIT = Claim(
    name="tp4b_clipped_mu_limit",
    used_by=_NO_RULE,
    statement=("For the Gaussian scalar-output μP MLP with common retention, the clipped logits have a "
               "deterministic limit a.s. at each fixed horizon on every coupling of the Gaussian width "
               "marginals. For the same representing readouts, the raw update energy is the second moment "
               "of the history-dependent response and each product probe satisfies the decay and clipped "
               "weight update [TP4b:2336–2344, 2513–2536, eqn:muP_op_update_gclip]. " + _SMOOTH + " " + _CLIP),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (θ : Clip.Threshold H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ),
  let mode := Clip.Rule.update (some θ)
  ∃ A : KetTable H d B, Represents A φ ξ R ρ ∧ (∀ t, ClippedMuStep θ φ ξ R ρ A t) ∧
    ∀ (T : ℕ) {S : Type u} [MeasurableSpace S] (μ : Measure S) (Z : (n : ℕ) → S → Draw H d n),
      (∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) →
      ∀ᵐ ω ∂μ, ∀ t ≤ T, Tendsto (fun n => finiteMu mode φ ξ R ρ t (Z n ω)) atTop
        (𝓝 (fun a => (A (muGains mode ρ A t) t (.logit a)).ket))
""",
)

TP4B_CLIPPED_NT_LIMIT = Claim(
    name="tp4b_clipped_nt_limit",
    used_by=_NO_RULE,
    statement=("The fixed-horizon clipped NTP logit path converges jointly in law to ntHistory. Each "
               "target time starts from its decay-only Gaussian baseline and adds all earlier clipped "
               "updates discounted by the common retention [TP4b:2387–2403, 2538–2542]. " + _SMOOTH + " " + _CLIP),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (θ : Clip.Threshold H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ),
  let mode := Clip.Rule.update (some θ)
  TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val z)
    atTop (fun g : EuclideanSpace ℝ (Site T B) => ntHistory mode φ ξ ρ R g.ofLp T le_rfl)
    (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ))
""",
)

TP4B_CLIPPED_NT_TRANSPORT = Claim(
    name="tp4b_clipped_nt_transport",
    used_by=_NO_RULE,
    statement=("On every coupling of the Gaussian width marginals where the decay-only logits converge "
               "jointly a.s., the clipped NTP logit path converges a.s. to ntHistory from that baseline, "
               "at each fixed horizon with common retention [TP4b:2387–2403, 2538–2542]. " + _SMOOTH + " " + _CLIP),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (θ : Clip.Threshold H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    {S : Type u} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (g : S → SiteValues T B) (hg : ∀ᵐ ω ∂μ, Tendsto (fun n (i : Site T B) =>
      logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (Z n ω) e) i.2)
      atTop (𝓝 (g ω))),
  let mode := Clip.Rule.update (some θ)
  ∀ᵐ ω ∂μ, Tendsto (fun n (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val (Z n ω))
    atTop (𝓝 (ntHistory mode φ ξ ρ R (g ω) T le_rfl))
""",
)

TP4B_CLIP_MULTIPLIER_LIMIT = Claim(
    name="tp4b_clip_multiplier_limit",
    used_by=_NO_RULE,
    statement=("At a fixed layer, time, error history and positive threshold, the RMS multiplier of one "
               "frozen NT tensor with entrywise Q converges a.s. on every Gaussian width coupling. Its "
               "limiting squared RMS is the frozen response second moment divided by d at the input "
               "layer and unchanged elsewhere [TP4b:755–797, 2410–2417]. " + _SMOOTH),
    terms=(),
    lean_identity="""
∀ {H d B T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : Fin (T+1)) (χ : Fin (s.val+1) → Rows B)
    (l : Layer H) (θ : ℝ) (hθ : 0 < θ)
    {S : Type u} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)),
  let q := Real.sqrt ((∫ v, NT.response R.Q l s.val χ v ^ 2 ∂NT.tangent H T φ ξ ρ l) /
    (if l.val = 0 then (d : ℝ) else 1))
  ∀ᵐ ω ∂μ, Tendsto (fun n => clipMultiplier θ (Real.sqrt (layerMeanSq
    (fun e => NT.response R.Q l s.val χ (NT.baseTangent (T := T) φ ξ ρ (Z n ω) e)) l)))
    atTop (𝓝 (clipMultiplier θ q))
""",
)

TP4B_SILENT_DECAY_INCREMENT = Claim(
    name="tp4b_silent_decay_increment",
    used_by=_NO_RULE,
    statement=("With the prescribed Gaussian NTP weights, one linear hidden layer, unit input, SGD, unit "
               "rate, zero error and λ=1/2, the first logit increment converges in distribution to a "
               "centered Gaussian of variance 9/16. The update-only right side for "
               "“$\\mathring{\\ff}_{t+1} - \\mathring{\\ff}_{0}$” is zero "
               "[TP4b:2387–2392, thm:NTlimitWD]."),
    terms=(),
    lean_identity="""
TendstoInDistribution (fun n (z : Draw 0 1 n) => silentLogit 1 z - silentLogit 0 z)
  atTop id (primitiveLaw 0 2) (gaussianReal 0 (9/16))
""",
)

TP4B_JACOBIAN_KET = Claim(
    name="tp4b_jacobian_ket",
    used_by=_NO_RULE,
    statement=("For every pseudo-Lipschitz test of the frozen NTP Jacobian over a finite set of sites, "
               "the normalized layer sum converges a.s. to the forward/backward tangent-law integral "
               "on any coupling of the Gaussian width marginals. The activation is differentiable with "
               "pseudo-Lipschitz derivative [TP4b:755–797]."),
    terms=(),
    lean_identity="""
∀ {H d B T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (hφ : Differentiable ℝ φ)
    (hφ' : Blocks.PLx (fun z : Rows 1 => deriv φ (z 0))) (ρ : ℝ) (l : Layer H)
    (F : SiteValues T B → ℝ) (hF : SitePL F)
    {S : Type u} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)),
  ∀ᵐ ω ∂μ, Tendsto (fun n => layerSum (fun e => F (baseTangent φ ξ ρ (Z n ω) e)) l /
    (n : ℝ) ^ (2 * countExponent l)) atTop (𝓝 (∫ v, F v ∂tangent H T φ ξ ρ l))
""",
)

CLAIMS = (
    TP4B_EQUIVALENT_IFF_SCALES,
    TP4B_HISTORY_SHIFT,
    TP4B_SGD_HISTORY,
    TP4B_INIT_SCALES,
    TP4B_INIT_GRADIENT_SCALES,
    TP4B_STABLE_FAITHFUL,
    TP4B_FIXES_BEFORE_ACTIVE,
    TP4B_LEARNS_AFTER_ACTIVE,
    TP4B_POSITIVE_OPERATOR,
    TP4B_NONTRIVIAL_IFF,
    TP4B_FEATURE_OUTPUT_LIMIT,
    TP4B_LEARNS_IFF_PREFIX_ZERO,
    TP4B_FEATURE_IFF_ZERO,
    TP4B_NONRESONANT_DICHOTOMY,
    TP4B_INACTIVE_LAYER_POWER,
    TP4B_MUP_FEATURE_LEARNING,
    TP4B_NTP_OPERATOR,
    TP4B_ENDPOINT_READOUT_RADIUS,
    TP4B_UNIFORM_UNIQUE,
    TP4B_ZERO_SIGNAL_GRADIENT,
    TP4B_NTP_INITIAL_LOGITS_UNBOUNDED,
    TP4B_DISJOINT_POSITIVE_PHASES,
    TP4B_INTEGRAL_MUL_POS_OF_OVERLAP,
    TP4B_RESONANT_SLOPES_CAN_AGREE,
    TP4B_JACOBIAN_KET,
    TP4B_BASELINE_GP,
    TP4B_NT_MEMORYFUL,
    TP4B_NT_TRANSPORT,
    TP4B_MU_BAR_ENERGY,
    TP4B_CLIPPED_MU_LIMIT,
    TP4B_CLIPPED_NT_LIMIT,
    TP4B_CLIPPED_NT_TRANSPORT,
    TP4B_CLIP_MULTIPLIER_LIMIT,
    TP4B_SILENT_DECAY_INCREMENT,
)

__all__ = claim_exports(globals())
