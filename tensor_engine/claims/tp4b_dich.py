"""TP4b abcd classification, neural-tangent limits and decay with norm rules."""

from .core import Claim, claim_exports

AREA = "TP4bDich"
LEAN_MODULES = (
    "TensorEngine.Proofs.TP4bLimits.Clip.DecayWitness",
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
EXTRA_THEOREMS = ()

_NO_RULE = "No rule consumes this claim"
_SMOOTH = ("The activation is differentiable with pseudo-Lipschitz derivative, and every error coordinate "
           "and layer/time optimizer map is pseudo-Lipschitz.")
_FROBENIUS = ("The modes are unscaled, update Frobenius norm, or current-weight Frobenius norm, "
              "with optional min(norm, threshold) in the two norm modes as printed in TP4b.")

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

TP4B_ADAPTIVE_EPSILON_RESCALE = Claim(
    name="tp4b_adaptive_epsilon_rescale",
    used_by=_NO_RULE,
    statement=("For an inside-root Adam denominator with nonnegative second moment, multiplying the first "
               "moment by k > 0 and the second by k² is equivalent to dividing ε by k "
               "[TP4b:620–624, eqn:Qexample]."),
    terms=(),
    lean_identity="""
∀ (m v ε k : ℝ) (hv : 0 ≤ v) (hk : 0 < k),
  (k*m) / Real.sqrt (k^2*v + ε^2) = m / Real.sqrt (v + (ε/k)^2)
""",
)

TP4B_EXPONENT_DICHOTOMY = Claim(
    name="tp4b_exponent_dichotomy",
    used_by=_NO_RULE,
    statement=("At positive hidden depth the training exponent bounds imply that the hidden minimum r is zero "
               "or positive. TrainBounds requires r_l ≥ 0 including readout, a_out+b_out+r ≥ 1 and "
               "b_out ≤ c_out. InitStable requires a+b = 0 at input, 1/2 at interior layers and ≥ 1/2 "
               "at readout. InitFaithful requires d_l = a_l+a_out+b_out at hidden layers and d_out = a_out "
               "[TP4b:1431–1439, 1509–1549, Lemmas 2.8.10–2.8.11 and Thm 2.8.12]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [NeZero L] (p : AbcdParam L) (h : p.TrainBounds), p.r = 0 ∨ 0 < p.r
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

TP4B_MUP_UNIQUE = Claim(
    name="tp4b_mup_unique",
    used_by=_NO_RULE,
    statement=("At positive hidden depth, the initialization exponent conditions, every radius zero and "
               "readout initialization exponent 1 characterize μP up to the abcd shifts "
               "[TP4b:907–926, 1369–1374, 1744–1750, rem:mupmaximal, §9a.4]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [NeZero L] (p : AbcdParam L), p.UniformConditions 0 ↔ (mup L).Equivalent p
""",
)

TP4B_NTP_UNIQUE = Claim(
    name="tp4b_ntp_unique",
    used_by=_NO_RULE,
    statement=("At positive hidden depth, the initialization exponent conditions, readout initialization "
               "exponent 1/2, readout radius zero and each hidden radius plus the readout initialization "
               "exponent equal to 1 characterize NTP up to the abcd shifts "
               "[TP4b:700–717, 1715–1718, 1744–1750, §9a.4]."),
    terms=(),
    lean_identity="""
∀ {L : ℕ} [NeZero L] (p : AbcdParam L),
  (p.InitStable ∧ p.InitFaithful ∧ p.outInit = 1/2 ∧ p.radius (Fin.last L) = 0 ∧
    ∀ i : Fin L, p.outInit + p.radius i.castSucc = 1) ↔ (ntp L).Equivalent p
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
               "[TP4b:3259–3264]. This example still lies outside the operator regime."),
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
    ¬ E.OperatorRegime p
""",
)

TP4B_BASELINE_GP = Claim(
    name="tp4b_baseline_gp",
    used_by=_NO_RULE,
    statement=("For the Gaussian scalar-output NTP MLP on fixed finite data and horizon, the joint logits "
               "of the decay-only copies converge in distribution to a centered Gaussian with covariance "
               "baseCov, the last activation's second moment times ρ^(s+t) at times s and t. Every weight "
               "is multiplied by ρ^t in the time-t copy [TP4b:755–765, 843–856, 2369–2399]. " + _SMOOTH),
    terms=(),
    lean_identity="""
∀ {d B : ℕ} (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ),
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

TP4B_NT_MEMORYLESS = Claim(
    name="tp4b_nt_memoryless",
    used_by=_NO_RULE,
    statement=("The fixed-horizon NTP logit trajectory converges jointly in distribution to the NT recursion "
               "from one Gaussian initial logit vector, when the same scalar Q reads only the current "
               "gradient at every layer and step [TP4b:784–797, 843–856, thm:memorylessNTK]. " + _SMOOTH),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (η : ℝ) (Q : ℝ → ℝ)
    (ε : ℕ → Rows B → Rows B)
    (hs : Smooth φ (⟨η, fun _ t g => Q (g (Fin.last t)), ε⟩ : Routine H B)) (T : ℕ),
  let R : Routine H B := ⟨η, fun _ t g => Q (g (Fin.last t)), ε⟩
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

TP4B_EFFECTIVE_STEP = Claim(
    name="tp4b_effective_step",
    used_by=_NO_RULE,
    statement=("At positive width, subtracting the divisor exponent from c exactly cancels the width power "
               "of the divisor in the physical step. This uses e_l for update Frobenius norms and e_l−b_l "
               "for current-weight Frobenius norms [TP4b:2435–2447, 2449–2487, 2577–2595, "
               "Defns 2.10.4, 2.10.5 and 2.10.9]."),
    terms=(),
    lean_identity="""
∀ {H : ℕ} (mode : Clip.Rule H) (p : AbcdParam (H+1)) (l : Layer H)
    (n : ℕ) (hn : 0 < n) (ν : ℝ),
  (n : ℝ) ^ (-((mode.param p).a l + (mode.param p).c l)) /
      ((n : ℝ) ^ mode.exponent p l * ν) =
    (n : ℝ) ^ (-(p.a l + p.c l)) / ν
""",
)

TP4B_CLIPPED_MU_LIMIT = Claim(
    name="tp4b_clipped_mu_limit",
    used_by=_NO_RULE,
    statement=("For the Gaussian scalar-output μP MLP, a ket table represents logits, raw-update energies "
               "and boundary-weight energies for prescribed gain schedules. At each fixed horizon with "
               "positive limiting divisors at the steps used, "
               "the finite logits converge a.s. on any space with the prescribed Gaussian width marginals "
               "to the logit readout of the adaptive ket recursion. All layers have the same per-step "
               "retention ρ [TP4b:2336–2344, 2469–2487, 2577–2595, Defns 2.10.5 and 2.10.9]. "
               + _SMOOTH + " " + _FROBENIUS),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (mode : Clip.Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (ρ : ℝ),
  ∃ A : KetTable H d B, Represents A φ ξ R ρ ∧ ∀ T : ℕ,
    (∀ s < T, ∀ l, 0 < muDivisor mode ρ A (muGains mode ρ A s) s l) →
    ∀ {S : Type u} [MeasurableSpace S] (μ : Measure S) (Z : (n : ℕ) → S → Draw H d n),
      (∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) →
      ∀ᵐ ω ∂μ, ∀ t ≤ T, Tendsto (fun n => finiteMu mode φ ξ R ρ t (Z n ω)) atTop
        (𝓝 (fun a => (A (muGains mode ρ A t) t (.logit a)).ket))
""",
)

TP4B_CLIPPED_NT_LIMIT = Claim(
    name="tp4b_clipped_nt_limit",
    used_by=_NO_RULE,
    statement=("For the Gaussian scalar-output NTP MLP with common retention ρ, the entire fixed-horizon "
               "logit path converges in distribution to ntHistory if all limiting divisors used are positive "
               "on almost every Gaussian baseline path. The recursion starts each target time from its "
               "decay-only logit and adds its contracted, decay-discounted earlier updates. This corrects "
               "the baseline in thm:NTlimitWD [TP4b:2387–2392, 2449–2467, 2538–2542, 2573–2576, "
               "Defns 2.10.4 and 2.10.8]. " + _SMOOTH + " " + _FROBENIUS),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (mode : Clip.Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    (hpos : ∀ᵐ g ∂multivariateGaussian 0 (baseCov H T φ ξ ρ),
      regularPath mode φ ξ ρ R g.ofLp),
  TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val z)
    atTop (fun g : EuclideanSpace ℝ (Site T B) => ntHistory mode φ ξ ρ R g.ofLp T le_rfl)
    (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ))
""",
)

TP4B_CLIPPED_NT_TRANSPORT = Claim(
    name="tp4b_clipped_nt_transport",
    used_by=_NO_RULE,
    statement=("On a common space with prescribed Gaussian width marginals, if the decay-only NTP logits "
               "converge a.s. jointly to a given path, the trained fixed-horizon trajectory converges a.s. "
               "to ntHistory on samples whose limiting divisors are positive at the steps used "
               "[TP4b:2387–2403, 2538–2542]. " + _SMOOTH + " " + _FROBENIUS),
    terms=(),
    lean_identity="""
∀ {H d B : ℕ} (mode : Clip.Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    {S : Type u} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (g : S → SiteValues T B) (hg : ∀ᵐ ω ∂μ, Tendsto (fun n (i : Site T B) =>
      logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (Z n ω) e) i.2)
      atTop (𝓝 (g ω))),
  ∀ᵐ ω ∂μ, regularPath mode φ ξ ρ R (g ω) →
    Tendsto (fun n (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val (Z n ω))
      atTop (𝓝 (ntHistory mode φ ξ ρ R (g ω) T le_rfl))
""",
)

TP4B_ENGINE_CLIP_LIMIT = Claim(
    name="tp4b_engine_clip_limit",
    used_by="update_norms.Clipped.execute (whole-tensor RMS multiplier on frozen NT updates)",
    statement=("For fixed error history, layer, time, common retention and positive clip threshold, the "
               "engine RMS factor on the frozen finite NT optimizer tensor converges a.s. on any space with "
               "Gaussian width marginals. Its limit is 1 up to the threshold and threshold/RMS above it. "
               "The limiting squared RMS is the frozen response second moment divided by d for the input "
               "tensor and unchanged for other tensors. TP4b §2.10 instead specifies the Frobenius divisor "
               "“$\\nu\\leftarrow\\min(\\nu,\\theta^l)$” [TP4b:2410–2417]. " + _SMOOTH),
    terms=(),
    lean_identity="""
∀ {H d B T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : Fin (T+1)) (χ : Fin (s.val+1) → Rows B)
    (l : Layer H) (θ : ℝ) (hθ : 0 < θ)
    {S : Type u} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)),
  let q := Real.sqrt ((∫ v, NT.response R.Q l s.val χ v ^ 2 ∂NT.tangent H T φ ξ ρ l) /
    (if l.val = 0 then (d : ℝ) else 1))
  (∀ᵐ ω ∂μ, Tendsto (fun n => engineMultiplier θ (Real.sqrt (layerMeanSq
    (fun e => NT.response R.Q l s.val χ (NT.baseTangent (T := T) φ ξ ρ (Z n ω) e)) l)))
    atTop (𝓝 (engineMultiplier θ q))) ∧
    (q ≤ θ → engineMultiplier θ q = 1) ∧ (θ < q → engineMultiplier θ q = θ / q)
""",
)

TP4B_COUPLED_DECAY_SCALE = Claim(
    name="tp4b_coupled_decay_scale",
    used_by=_NO_RULE,
    statement=("At positive width and nonzero base rate, multiplying η n⁻ᶜ by the group decay coefficient "
               "λ nᶜ/η gives the prescribed per-step shrink coefficient λ [TP4b:2336–2344]."),
    terms=(),
    lean_identity="""
∀ (c : ℝ) (n : ℕ) (hn : 0 < n) (η lwd : ℝ) (hη : η ≠ 0),
  (η * (n : ℝ) ^ (-c)) * (lwd / η * (n : ℝ) ^ c) = lwd
""",
)

TP4B_DEFAULT_DECAY_EXPONENT = Claim(
    name="tp4b_default_decay_exponent",
    used_by="calculus.Optimizer.weight_decay (default update radius, via weight_decay_equilibrium)",
    statement=("At positive scale N and exponent c, setting the step/radius exponent to zero in "
               "SchedWd.scaling gives decay scaling Nᶜ for a learning-rate scaling N⁻ᶜ [TP4b:2336–2344]."),
    terms=(),
    lean_identity="∀ (N c : ℝ) (hN : 0 < N), (N ^ (0 : ℝ)) ^ 2 / N ^ (-c) = N ^ c",
)

TP4B_SILENT_DECAY_STEP = Claim(
    name="tp4b_silent_decay_step",
    used_by=_NO_RULE,
    statement=("At every positive width in the one-hidden-layer linear NTP MLP with unit input, SGD, "
               "unit rate, zero error and λ=1/2, the first logit increment is −3/4 of the initial logit. "
               "This corrects the printed update-only formula with left side "
               "“$\\mathring{\\ff}_{t+1} - \\mathring{\\ff}_{0}$” [TP4b:2387–2392, thm:NTlimitWD]."),
    terms=(),
    lean_identity="""
∀ {n : ℕ} (hn : 0 < n) (z : Draw 0 1 n),
  silentLogit 1 z - silentLogit 0 z = -(3/4) * silentLogit 0 z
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
    statement=("For a pseudo-Lipschitz test of the frozen NTP Jacobian across sites, any readout representing "
               "the width-normalized layer sum on all positive widths has ket equal to the integral "
               "under the forward/backward Gaussian tangent recursion [TP4b:755–797]. " + _SMOOTH),
    terms=(),
    lean_identity="""
∀ {H d B T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (l : Layer H) (F : SiteValues T B → ℝ) (hF : SitePL F)
    (A : Readout H d) (hA : ∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      layerSum (fun e => F (baseTangent φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l)),
  A.ket = ∫ v, F v ∂tangent H T φ ξ ρ l
""",
)

CLAIMS = (
    TP4B_EQUIVALENT_IFF_SCALES, TP4B_HISTORY_SHIFT, TP4B_SGD_HISTORY, TP4B_ADAPTIVE_EPSILON_RESCALE,
    TP4B_EXPONENT_DICHOTOMY, TP4B_ENDPOINT_READOUT_RADIUS, TP4B_UNIFORM_UNIQUE, TP4B_MUP_UNIQUE,
    TP4B_NTP_UNIQUE, TP4B_ZERO_SIGNAL_GRADIENT, TP4B_NTP_INITIAL_LOGITS_UNBOUNDED,
    TP4B_DISJOINT_POSITIVE_PHASES, TP4B_INTEGRAL_MUL_POS_OF_OVERLAP, TP4B_RESONANT_SLOPES_CAN_AGREE,
    TP4B_JACOBIAN_KET, TP4B_BASELINE_GP, TP4B_NT_MEMORYFUL, TP4B_NT_MEMORYLESS, TP4B_NT_TRANSPORT,
    TP4B_EFFECTIVE_STEP, TP4B_CLIPPED_MU_LIMIT, TP4B_CLIPPED_NT_LIMIT, TP4B_CLIPPED_NT_TRANSPORT,
    TP4B_ENGINE_CLIP_LIMIT, TP4B_COUPLED_DECAY_SCALE, TP4B_DEFAULT_DECAY_EXPONENT,
    TP4B_SILENT_DECAY_STEP, TP4B_SILENT_DECAY_INCREMENT,
)

_EXPERIMENT = ("The experiment fixes nonzero data, a differentiable pseudo-Lipschitz ReLU-like activation "
               "with pseudo-Lipschitz derivative, and a pseudo-Lipschitz entrywise layer/time optimizer "
               "whose first map preserves sign. Schedules vary the base rate and pseudo-Lipschitz error maps.")

# The classification proof still has open leaves. Keep these out of the axiom manifest.
PENDING_REGIMES = (
    Claim(
        name="tp4b_init_scales",
        used_by=_NO_RULE,
        statement=("The initialization exponent test is equivalent to a.s. two-sided bounds for every "
                   "hidden (pre)feature energy and tight initial logits "
                   "[TP4b:1509–1516, Lemma 2.8.10]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1)),
  E.StableInit p ↔ p.InitStable
""",
    ),
    Claim(
        name="tp4b_init_gradient_scales",
        used_by=_NO_RULE,
        statement=("Given the initialization stability exponents, the initialization faithfulness "
                   "exponents characterize tight mean-square optimizer inputs under every schedule and "
                   "a simultaneous a.s. positive lower bound at all layers for some positive-rate "
                   "schedule [TP4b:1521–1527, Lemma 2.8.11]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1)) (hi : p.InitStable),
  E.FaithfulAt p 0 ↔ p.InitFaithful
""",
    ),
    Claim(
        name="tp4b_stable_faithful",
        used_by=_NO_RULE,
        statement=("Executed initialization stability, training stability and faithfulness at all times "
                   "are equivalent to the three exponent tests. Logits and optimizer inputs use tightness "
                   "for upper bounds, and every fixed prefix has one positive-rate schedule witnessing "
                   "nonzero input scale at all its times and layers [TP4b:1509–1549, Thm 2.8.12]. "
                   + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1)),
  (E.StableInit p ∧ E.StableTraining p ∧ ∀ t, E.FaithfulAt p t) ↔
    p.InitStable ∧ p.InitFaithful ∧ p.TrainBounds
""",
    ),
    Claim(
        name="tp4b_nontrivial_iff",
        used_by=_NO_RULE,
        statement=("Under the three exponent tests, some schedule and time have a logit displacement "
                   "that fails to vanish a.s. iff the readout radius is zero or a_out+b_out+r=1 "
                   "[TP4b:1572–1580, Thm 2.8.15]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds),
  E.Nontrivial p ↔ p.ActiveOutput
""",
    ),
    Claim(
        name="tp4b_feature_iff_zero",
        used_by=_NO_RULE,
        statement=("Under the three exponent tests, learning at any hidden layer and learning at the last "
                   "are each equivalent to r=0. Fixing all hidden layers and fixing the last are each "
                   "equivalent to r>0. This covers features, prefeatures and both data-by-data Grams "
                   "[TP4b:1628–1645, 1675–1705, Thm 2.8.19]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) (post kernel : Bool),
  ((∃ l, E.Learns p post kernel l) ↔ p.r = 0) ∧
  (E.Learns p post kernel (Fin.last H) ↔ p.r = 0) ∧
  ((∀ l, E.Fixes p post kernel l) ↔ 0 < p.r) ∧
  (E.Fixes p post kernel (Fin.last H) ↔ 0 < p.r)
""",
    ),
    Claim(
        name="tp4b_fixes_before_active",
        used_by=_NO_RULE,
        statement=("Under the three exponent tests, if all hidden radii through a layer are positive, "
                   "its features, prefeatures and both Gram matrices have a.s. vanishing displacement "
                   "for all schedules and times [TP4b:1675–1705, eq:Zzt]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) (l : Fin (H+1))
    (hr : ∀ j : Fin (H+1), j ≤ l → 0 < p.radius j.castSucc),
  ∀ post kernel, E.Fixes p post kernel l
""",
    ),
    Claim(
        name="tp4b_learns_after_active",
        used_by=_NO_RULE,
        statement=("Under the three exponent tests a zero radius at or before a hidden layer gives, "
                   "for each of its (pre)feature and Gram observables, a schedule and time witnessing an "
                   "a.s. positive displacement scale [TP4b:1675–1705, 3141–3163]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (l j : Fin (H+1)) (hj : j ≤ l) (hr : p.radius j.castSucc = 0),
  ∀ post kernel, E.Learns p post kernel l
""",
    ),
    Claim(
        name="tp4b_feature_output_limit",
        used_by=_NO_RULE,
        statement=("Under the three exponent tests and r=0, every schedule has a deterministic logit "
                   "trajectory starting at zero, with a.s. convergence at all finite times on the "
                   "product of width laws [TP4b:1675–1706, Thm 2.8.19(4)]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : p.r = 0) (S : Schedule B), ∃ y : ℕ → Rows B, y 0 = 0 ∧
      ∀ᵐ z ∂widthLaw H d, ∀ t, Tendsto (fun n => E.f p S t (z n)) atTop (𝓝 (y t))
""",
    ),
    Claim(
        name="tp4b_positive_operator",
        used_by=_NO_RULE,
        statement=("Under the three exponent tests and r>0, an operator of the error history gives "
                   "the increments up to an a.s. vanishing error for each routine and time. It "
                   "specializes to the current error for memoryless Q and is time independent for "
                   "layer-independent stationary Q [TP4b:1589–1605, 1675–1705]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) (hr : 0 < p.r),
  E.OperatorRegime p
""",
    ),
    Claim(
        name="tp4b_regime_alternatives",
        used_by=_NO_RULE,
        statement=("Under the three exponent tests, feature learning occurs somewhere or the training "
                   "increments admit an operator of the error history [TP4b:1675–1705]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds),
  (∃ l, E.Learns p true false l) ∨ E.OperatorRegime p
""",
    ),
    Claim(
        name="tp4b_nonresonant_dichotomy",
        used_by=_NO_RULE,
        statement=("Under the three exponent tests, active output and absence of resonance, exactly "
                   "one of feature learning and the error-history operator regime holds. This is the "
                   "nonresonant form of Corollary 2.8.20 [TP4b:1709–1711, 3236–3264]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (h : ¬ E.Resonant p), E.ExclusiveRegimes p
""",
    ),
    Claim(
        name="tp4b_dynamical_dichotomy_iff",
        used_by=_NO_RULE,
        statement=("Under executed initialization and training stability, all-time faithfulness and "
                   "nontriviality, exclusivity of feature learning and the error-history operator regime "
                   "is equivalent to excluding the operator at r=0 in the resonant case "
                   "[TP4b:1709–1711, 3259–3264, cor:dichotomyMain]. " + _EXPERIMENT),
        terms=(),
        lean_identity="""
∀ {H d B : ℕ} (E : Experiment H d B) (p : AbcdParam (H+1))
    (h₀ : E.StableInit p) (ht : E.StableTraining p) (hQ : ∀ t, E.FaithfulAt p t)
    (hnon : E.Nontrivial p),
  E.ExclusiveRegimes p ↔ (p.r = 0 → E.Resonant p → ¬ E.OperatorRegime p)
""",
    ),
)

__all__ = claim_exports(globals())
