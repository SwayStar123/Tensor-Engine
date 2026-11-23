"""Gaussian readouts, initialization NTKs and TP2b training limits."""

from .core import Claim

AREA = "TPCor"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.TPCor.GP.Readout",
    "TensorEngine.Proofs.TPCor.GP.VariableWidth",
    "TensorEngine.Proofs.TPCor.NTK.MLP",
    "TensorEngine.Proofs.TPCor.NTK.VariableWidth",
    "TensorEngine.Proofs.TPCor.TP2b.OscillatingGate",
    "TensorEngine.Proofs.TPCor.TP2b.ProductWidths",
)
LEAN_OPENS = (
    "MeasureTheory ProbabilityTheory Matrix Filter Topology",
    "TensorEngine.Programs",
    "TensorEngine.Programs.NoRank.Initial (Draw GaussianDraws)",
    "TensorEngine.VardimReal",
    "TensorEngine.TPCor",
    "TensorEngine.TPCor.NTK",
    "TensorEngine.TPCor.TP2b",
    "scoped ENNReal MatrixOrder",
)
LEAN_UNIVERSES = ("u",)
EXTRA_THEOREMS = ()

_NO_RULE = "No rule consumes this claim"

NETSOR_GP_MARGINAL = Claim(
    name="netsor_gp_marginal",
    used_by=_NO_RULE,
    statement=(
        "For a joint square-width NETSOR prefix with Gaussian input rows and Borel controlled gates and "
        "features, fresh independent Gaussian readers scaled by inverse square-root width give joint convergence "
        "in distribution on any fixed finite set of outputs to a centered Gaussian with PSD covariance. "
        "Outputs sharing a reader have covariance equal to its variance times the population feature product. "
        "Different readers give zero covariance. This extends the GP scope of MLP_GAUSSIAN_PROCESS_LIMIT "
        "from one input's hidden variances to a full output kernel for encoded programs "
        "(cor:GPConv, cor:GPConvergence [L:518–545], prop:gaussianDistConvFromMomentConv [L:3873])."
    ),
    terms=(),
    lean_identity="""
∀ {M d k b r : ℕ} (P : RowProgram M d) (R : GP.Readouts d k b r)
    (htr : ∀ t < k, P.tr t = false)
    (hφ : ∀ t < k, Programs.Measurable.Controlled (P.φ t)),
  (GP.kernel P R).PosSemidef ∧
  TendstoInDistribution (fun n (p : Draw M d n × ((Fin r × Fin n) → ℝ)) =>
    GP.coefficients P R n p.1 *ᵥ p.2) atTop WithLp.ofLp
    (fun n => (IV.ivLaw M n P.μ P.S).prod (stdG (Fin r × Fin n)))
    (multivariateGaussian 0 (GP.kernel P R))
""",
)

NETSOR_GP_KERNEL_AE = Claim(
    name="netsor_gp_kernel_ae",
    used_by=_NO_RULE,
    statement=(
        "For the square-width forward NETSOR prefix with Gaussian input rows and Borel controlled gates and "
        "features, the conditional Gaussian readout covariance converges almost surely in all entries on any "
        "coupling with the prescribed per-width body law (cor:GPConv [L:518–535])."
    ),
    terms=(),
    lean_identity="""
∀ {M d k b r : ℕ} (P : RowProgram M d) (R : GP.Readouts d k b r)
    (htr : ∀ t < k, P.tr t = false)
    (hφ : ∀ t < k, Programs.Measurable.Controlled (P.φ t))
    {Ω : Type u} [MeasurableSpace Ω] (ν : Measure Ω)
    (q : ∀ n, Ω → Draw M d n) (hq : GaussianDraws (fun _ => ν) P.μ P.S q),
  ∀ᵐ ω ∂ν, ∀ a a', Tendsto
    (fun n => (GP.coefficients P R n (q n ω) * (GP.coefficients P R n (q n ω)).transpose) a a')
    atTop (𝓝 (GP.kernel P R a a'))
""",
)

GP_MARGINAL = Claim(
    name="gp_marginal",
    used_by=_NO_RULE,
    statement=(
        "In a rectangular forward program with Gaussian initial rows, pseudo-Lipschitz scaled gates and "
        "features, and positive class widths with diverging minimum, the fresh class-normalized Gaussian "
        "readouts converge jointly in distribution to a centered Gaussian with the full PSD covariance. "
        "The covariance uses the classwise feature products for shared readers and is zero across distinct "
        "readers. This covers every positive real-ratio schedule "
        "(cor:GPConvergence and prop:gaussianDistConvFromMomentConv [L:538–545,3763–3786,3873])."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {T b r : ℕ}
    (I : GaussianInputs C) (S : Spec C) (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ)
    (cls : Fin r → C) (reader : Fin b → Fin r) (scale : Fin r → ℝ)
    (F : Fin b → (Fin (I.d + T) → ℝ) → ℝ)
    (hf : S.Forward T) (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
    (hF : ∀ a, ∃ L p, Limits.PseudoLipschitz (F a) L p)
    (N : ℕ → C → ℕ) (hN : ∀ m c, 0 < N m c)
    (hmin : Tendsto (fun m => minDim (N m)) atTop atTop),
  let A := GP.VariableWidth.coefficients I S φ cls reader scale F
  let G := GP.VariableWidth.kernel I S φ cls reader scale F
  G.PosSemidef ∧
    TendstoInDistribution (fun m (p : GP.VariableWidth.Sample I S (N m) ×
        ((Σ j : Fin r, Fin (N m (cls j))) → ℝ)) => A (N m) p.1 *ᵥ p.2) atTop WithLp.ofLp
      (fun m => (I.inputLaw S (N m)).prod (stdG (Σ j : Fin r, Fin (N m (cls j)))))
      (multivariateGaussian 0 G)
""",
)

VARDIM_GP_KERNEL_AE = Claim(
    name="vardim_gp_kernel_ae",
    used_by=_NO_RULE,
    statement=(
        "For the forward rectangular Gaussian-input program with pseudo-Lipschitz scaled gates and features, "
        "all conditional readout covariance entries converge almost surely on any coupling with the native "
        "per-width laws, when the class widths are positive and some power of the inverse minimum width is "
        "summable. This is the summable-schedule kernel conclusion correcting TP1's unrestricted almost-sure "
        "VarDim step [L:3771–3786,3811,4104] (P72 Theorem 1(3))."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {T b r : ℕ}
    (I : GaussianInputs C) (S : Spec C) (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ)
    (cls : Fin r → C) (reader : Fin b → Fin r) (scale : Fin r → ℝ)
    (F : Fin b → (Fin (I.d + T) → ℝ) → ℝ)
    (hf : S.Forward T) (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
    (hF : ∀ a, ∃ L p, Limits.PseudoLipschitz (F a) L p)
    (N : ℕ → C → ℕ) (hN : ∀ m c, 0 < N m c)
    {s : ℕ} (hs : (∑' m, ((minDim (N m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type u} [MeasurableSpace Ω] (ν : Measure Ω)
    (q : ∀ m, Ω → GP.VariableWidth.Sample I S (N m))
    (hq : ∀ m, MeasurePreserving (q m) ν (I.inputLaw S (N m))),
  let A := GP.VariableWidth.coefficients I S φ cls reader scale F
  let G := GP.VariableWidth.kernel I S φ cls reader scale F
  ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun m => (A (N m) (q m ω) * (A (N m) (q m ω)).transpose) a a')
    atTop (𝓝 (G a a'))
""",
)

NETWORK_NTK_AT_INIT = Claim(
    name="network_ntk_at_init",
    used_by=_NO_RULE,
    statement=(
        "For a square-width Gaussian-initialized row program with the joint-flip BP-like condition and "
        "Borel polynomially bounded gates and read signals, assume the network's Fréchet derivative "
        "has the specified factored-parameter coordinates almost surely at each width. Then every entry "
        "of the finite-input NTK converges almost surely on any coupling of the native draws to the "
        "deterministic contraction of population signal pairs. All ordered uses of a shared matrix enter "
        "the contraction (cor:NTKConvergence [M:345–365,651–660], [F:157–214])."
    ),
    terms=(),
    lean_identity="""
∀ {M d k b : ℕ} (P : RowProgram M d) (B : BackwardPass (Signal (d + k)) b)
    {ro : Fin d → Bool} (hb : P.BackpropLike ro k)
    (hφ : ∀ t < k, Programs.Measurable.PolyBounded (P.φ t))
    {Ω : Type u} [MeasurableSpace Ω] (ν : Measure Ω) (q : ∀ n, Ω → Draw M d n)
    (hq : GaussianDraws (fun _ => ν) P.μ P.S q)
    (f : ∀ n, (NTK.Parameter B.matrices B.vectors n → ℝ) → Fin b → ℝ)
    (u : ∀ n, Ω → NTK.Parameter B.matrices B.vectors n → ℝ)
    (hgrad : ∀ n, ∀ᵐ ω ∂ν, ∀ a, HasCoordinates
      (fun w => f n w a) (u n ω) (NTK.coordinate P B (q n ω) a)),
  ∀ᵐ ω ∂ν, ∀ a a', Tendsto (fun n => tangentKernel (f n) (u n ω) a a') atTop
    (𝓝 (NTK.contraction B (limitPair P) a a'))
""",
)

MLP_NTK_AT_INIT = Claim(
    name="mlp_ntk_at_init",
    used_by=_NO_RULE,
    statement=(
        "For a scalar-output MLP with L+1 hidden layers of common width, fixed input dimension and "
        "a fixed finite input set, use iid standard Gaussian factored weights, trainable hidden biases "
        "and a trainable readout. The activation is pseudo-Lipschitz with a Borel polynomially bounded "
        "derivative representative agreeing with the derivative Lebesgue-almost everywhere. The "
        "factored-parameter NTK converges almost surely in all entries on any coupling with these "
        "per-width laws. Its recursion uses the preactivation covariance C^(l−1)+1 for the derivative "
        "gate, correcting eq:MLPGradKernelRec [M:247–257] in eq:MLPNTKDecompLimit [M:262–272]."
    ),
    terms=(),
    lean_identity="""
∀ {L d b : ℕ} {φ Dφ : ℝ → ℝ} (h : NTK.MLP.Activation φ Dφ) (x : Fin b → Fin d → ℝ)
    {Ω : Type u} [MeasurableSpace Ω] (ν : Measure Ω)
    (w : ∀ n, Ω → NTK.MLP.Param L d n → ℝ) (hm : ∀ n, Measurable (w n))
    (hlaw : ∀ n, ν.map (w n) = stdG (NTK.MLP.Param L d n)),
  ∀ᵐ ω ∂ν, ∀ i j, Tendsto
    (fun n => tangentKernel (NTK.MLP.output φ) (w n ω) (x i) (x j))
    atTop (𝓝 (NTK.MLP.kernel φ Dφ x L i j))
""",
)

NTK_AT_REAL_RATIOS = Claim(
    name="ntk_at_real_ratios",
    used_by=_NO_RULE,
    statement=(
        "For a class-seeded BP-like rectangular program with jointly pseudo-Lipschitz feedback, moments "
        "and read signals, take widths divided by a diverging reference width tending to positive real "
        "class ratios. Given a per-width almost-sure Fréchet coordinate certificate for the factored "
        "parameters, each finite-input NTK entry converges in probability under the native laws to the "
        "classwise contraction. The mode and regularity here are those of the PL feedback result "
        "(cor:NTKConvergence [M:359–365,651–660], VarDim [F:520–541])."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [DecidableEq C] {S : Spec C} {D T b : ℕ}
    (E : ClassSeeds S D T) (B : BackwardPass (NTK.VariableWidth.Read T) b)
    (A : Axes C B.matrices B.vectors) (ρ : C → ℝ) {L : ℝ} {p : ℕ}
    (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T) (hρ : ∀ c, 0 < ρ c)
    (rd : Fin S.M → Bool) (hBP : E.BPLike rd)
    (N : ℕ → C → ℕ) (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
    (hN : ∀ c, Tendsto (fun m => (N m c : ℝ) / w m) atTop (𝓝 (ρ c)))
    (f : ∀ m, (A.Parameter (N m) → ℝ) → Fin b → ℝ)
    (u : ∀ m, E.Sample (N m) → A.Parameter (N m) → ℝ)
    (hgrad : ∀ m, ∀ᵐ q ∂E.sampleLaw (N m), ∀ a, HasCoordinates
      (fun w => f m w a) (u m q) (Axes.coordinate B A (N m)
        (NTK.VariableWidth.signalAt E (N m) q) a))
    (a a' : Fin b),
  CvP (fun m => E.sampleLaw (N m)) (fun m q => tangentKernel (f m) (u m q) a a')
    (NTK.VariableWidth.kernel E B A ρ a a')
""",
)

QUADRATIC_GATE_COVARIANCE_INDEX = Claim(
    name="quadratic_gate_covariance_index",
    used_by=_NO_RULE,
    statement=(
        r"TP2 eq:MLPGradKernelRec [M:254–257] prints "
        r"“(\zeta,\bar{\zeta})&\sim\Gaus\left(0,\left(\begin{array}{cc} "
        r"C^{l}(\xi,\xi) & C^{l}(\xi,\bar{\xi})\\ "
        r"C^{l}(\bar{\xi},\xi) & C^{l}(\bar{\xi},\bar{\xi}) "
        r"\end{array}\right)+1\right)”. "
        "With one hidden layer, scalar input zero, unit-variance iid Gaussian factored parameters, and "
        "the smooth polynomial gate φ(z)=z², the executed squared bias-gradient norm has inverse-square "
        "deviation bounds around 4. The corrected recursion uses C^(l−1)+1 and gives 4. The printed "
        "covariance uses C^l+1 and gives 16. The fresh independent readout enters linearly in backpropagation."
    ),
    terms=(),
    lean_identity="""
let x : Fin 1 → Fin 1 → ℝ := 0
let C₁ := NTK.MLP.cov (fun z => z ^ 2) x 1
Rate.CvI Rate.InvSqRate (fun n => stdG (NTK.MLP.Param 0 1 n))
  (fun n w => ∑ i : Fin n,
    gradient (NTK.MLP.output (fun z => z ^ 2)) w (x 0) (.inr (.inr (.inl (0,i)))) ^ 2) 4 ∧
  NTK.MLP.backwardCov (fun z => z ^ 2) (fun z => 2 * z) x 0 0 0 0 = 4 ∧
  CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun a a' => C₁ a a' + 1) = 16
""",
)

NO_DETERMINISTIC_NTK = Claim(
    name="no_deterministic_ntk",
    used_by=_NO_RULE,
    statement=(
        r"[T:578] prints “For a neural network as in \cref{setup:main} below, its Neural Tangent Kernel "
        r"at initialization has a well-defined infinite-width limit $\mathring{\mathcal K}$.” "
        r"The setup [T:582–583] says “whose \refNonlin{} all have polynomially bounded derivatives.” "
        "The footnote says “More generally, we can allow any pseudo-Lipschitz function here, but for simplicity "
        "we go with the statement in the main text.” The differentiable, globally Lipschitz gate has bounded "
        "first derivative and reads a linear Moment of a second trainable embedding. The two embeddings "
        "and readout have iid standard Gaussian raw weights, with the stated NTK scaling and unit inputs. "
        "The initial NTK fails to converge in probability to any deterministic value. It is zero with probability "
        "at least 1/2 at positive widths and at least 1/4 with a fixed positive probability at widths 4^k. "
        "This refutes the footnote and the first-derivative reading of the setup."
    ),
    terms=(),
    lean_identity="""
∀ c : ℝ, ¬ CvP (fun n => stdG (OscillatingGate.Index n)) OscillatingGate.kernel c
""",
)

INDEPENDENT_WIDTHS_NO_OUTPUT_LIMIT = Claim(
    name="independent_widths_no_output_limit",
    used_by=_NO_RULE,
    statement=(
        r"TP2b thm:main [T:597] prints “Then, for any $\xi$ and $t$, $f_t(\xi)$ converges almost surely to "
        r"a random variable $\mathring f_t(\xi)$ as width $\to \infty$, such that”. At t=0 and scalar input 1, "
        "a smooth constant-one hidden gate with trainable embedding and readout and iid standard Gaussian "
        "raw parameters gives exactly N(0,1) at each width n+1. This instance admits unit-step, batch-one SGD "
        "with smooth zero loss. Under independent sampling across widths, almost surely the outputs have no "
        "real limit. The almost-sure conclusion requires a coupling condition."
    ),
    terms=(),
    lean_identity="""
∀ᵐ ω ∂Measure.infinitePi oneLayerLaw, ¬ ∃ z : ℝ,
  Tendsto (fun n => constantFeatureOutput n (ω n)) atTop (𝓝 z)
""",
)

CLAIMS = (
    NETSOR_GP_MARGINAL,
    NETSOR_GP_KERNEL_AE,
    GP_MARGINAL,
    VARDIM_GP_KERNEL_AE,
    NETWORK_NTK_AT_INIT,
    MLP_NTK_AT_INIT,
    NTK_AT_REAL_RATIOS,
    QUADRATIC_GATE_COVARIANCE_INDEX,
    NO_DETERMINISTIC_NTK,
    INDEPENDENT_WIDTHS_NO_OUTPUT_LIMIT,
)

__all__ = [claim.name.upper() for claim in CLAIMS]

# These declarations depend on executed_reverse_tape.
MIXED_NTK_ENCODING = Claim(
    name="mixed_ntk_encoding",
    used_by=_NO_RULE,
    statement=(
        "For a regular square-width NETSOR⊤⁺ network and two inputs, a paired Moment program evaluates "
        "the mixed Gram of the trainable Jacobian coordinates at any pair of parameter draws and any "
        "width. It includes transpose and Moment adjoints [T:1360,1517–1585]."
    ),
    terms=(),
    lean_identity="""
∀ {d e v M s K : ℕ} (N : Network d s e v M K) (hN : N.Regular) (x y : Input s d),
  ∃ E : PairedMoment d e v M, ∀ n (u w : Parameters d e v M n → ℝ),
    E.eval u w = mixedNTK N u w x y
""",
)

GRADIENT_BALL_LIMIT = Claim(
    name="gradient_ball_limit",
    used_by=_NO_RULE,
    statement=(
        "On any coupling of iid standard Gaussian per-width parameters of a regular square-width network, "
        "almost surely the squared change of the trainable Jacobian on each fixed-radius raw-parameter "
        "ball tends to zero, uniformly on the fixed finite input set [T:1329,1355–1360,1498–1509]."
    ),
    terms=(),
    lean_identity="""
∀ {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d)
    (hN : N.Regular) {Ω : Type u} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → Parameters d e v M n → ℝ)
    (hu : ∀ n, MeasurePreserving (u n) ν (stdG (Parameters d e v M n))),
  ∀ᵐ ω ∂ν, StableGradients N x (fun n => u n ω)
""",
)

TANGENT_ENCODING = Claim(
    name="tangent_encoding",
    used_by=_NO_RULE,
    statement=(
        "Every finite-input initialization NTK entry of a regular square-width network admits an exact "
        "single-draw Moment encoding at every width [T:577–579,1360,1517–1529]."
    ),
    terms=(),
    lean_identity="""
∀ {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d)
    (hN : N.Regular) (a a' : Fin b),
  Nonempty (MomentEncoding (fun n (u : Parameters d e v M n → ℝ) =>
    initNTK N u (x a) (x a')))
""",
)

INITIAL_TANGENT_LIMIT = Claim(
    name="initial_tangent_limit",
    used_by=_NO_RULE,
    statement=(
        "For a regular square-width network on a fixed finite input set, each entry of its initial NTK "
        "under iid standard Gaussian raw parameters converges completely to the corresponding entry of a "
        "deterministic PSD matrix [T:577–588,1014–1027]."
    ),
    terms=(),
    lean_identity="""
∀ {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d) (hN : N.Regular),
  ∃ Θ : Matrix (Fin b) (Fin b) ℝ, Θ.PosSemidef ∧
    ∀ a a', CompleteLimit (fun n (w : Parameters d e v M n → ℝ) =>
      initNTK N w (x a) (x a')) (Θ a a')
""",
)

TRAINING_ON_COUPLING = Claim(
    name="training_on_coupling",
    used_by=_NO_RULE,
    statement=(
        "For a regular square-width network, assume complete entrywise convergence of the initialization "
        "NTK to Θ and joint almost-sure initial output convergence on the given coupling of the iid "
        "Gaussian per-width raw laws. On one almost-sure event the unit-step, batch-one SGD outputs "
        "converge to frozen-kernel iterates for all schedules on the fixed input set, continuous slope "
        "sequences, and finite times. This is the given-coupling correction to thm:main "
        "[T:593–602,1076–1082,1159–1185]."
    ),
    terms=(),
    lean_identity="""
∀ {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d)
    (hN : N.Regular) {Θ : Matrix (Fin b) (Fin b) ℝ}
    (ht : ∀ a a', CompleteLimit (fun n (w : Parameters d e v M n → ℝ) =>
      initNTK N w (x a) (x a')) (Θ a a'))
    {Ω : Type u} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → Parameters d e v M n → ℝ)
    (hu : ∀ n, MeasurePreserving (u n) ν (stdG (Parameters d e v M n)))
    (z : Ω → Fin b → ℝ)
    (h₀ : ∀ᵐ ω ∂ν, ∀ a, Tendsto (fun n => output N (u n ω) (x a)) atTop (𝓝 (z ω a))),
  ∀ᵐ ω ∂ν, ∀ (sample : ℕ → Fin b) (slope : ℕ → ℝ → ℝ), (∀ t, Continuous (slope t)) →
    ∀ t a, Tendsto (fun n => output N (iterate N (u n ω) (x ∘ sample) slope t) (x a))
      atTop (𝓝 (kernelIterate Θ sample slope (z ω) t a))
""",
)

NTK_TRAINING_DYNAMICS = Claim(
    name="ntk_training_dynamics",
    used_by=_NO_RULE,
    statement=(
        "For a regular square-width network on a fixed finite input set, the initial feature Gram and "
        "NTK converge completely entrywise to PSD matrices G and Θ. There is a coupling preserving "
        "the iid Gaussian raw law at every width, on which unit-step, batch-one SGD converges almost "
        "surely to the frozen-Θ recursion starting from a centered Gaussian with covariance G. One "
        "event works for every input schedule, C¹ loss sequence and finite time. This corrects thm:main "
        "with a specified coupling and continuous loss derivatives [T:593–602,1076–1082,1159–1185]."
    ),
    terms=(),
    lean_identity="""
∀ {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d) (hN : N.Regular),
  ∃ G Θ : Matrix (Fin b) (Fin b) ℝ, InitialLimits N x G Θ ∧
    ∃ u : ∀ n, Noise d e v M b → Parameters d e v M n → ℝ,
      (∀ n, MeasurePreserving (u n) (noiseLaw d e v M b) (stdG (Parameters d e v M n))) ∧
      ∀ᵐ ω ∂(noiseLaw d e v M b),
        ∀ (sample : ℕ → Fin b) (loss : ℕ → ℝ → ℝ), (∀ t, ContDiff ℝ 1 (loss t)) →
          ∀ t a, Tendsto
            (fun n => output N (iterate N (u n ω) (x ∘ sample) (fun j => deriv (loss j)) t) (x a))
            atTop (𝓝 (kernelIterate Θ sample (fun j => deriv (loss j)) (CFC.sqrt G *ᵥ ω.2) t a))
""",
)

NTK_TRAJECTORY_IN_DISTRIBUTION = Claim(
    name="ntk_trajectory_in_distribution",
    used_by=_NO_RULE,
    statement=(
        "For a regular square-width network under iid standard Gaussian initialization, the initial "
        "feature Gram and NTK have complete entrywise limits G and Θ, both PSD. For every input "
        "schedule on the fixed finite set, C¹ loss sequence and fixed finite horizon, the joint output "
        "trajectory of unit-step, batch-one SGD converges in distribution to frozen-Θ kernel descent "
        "started from a centered Gaussian with covariance G. This is the coupling-free correction "
        "to TP2b thm:main [T:593–602,1076–1082]."
    ),
    terms=(),
    lean_identity="""
∀ {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d) (hN : N.Regular),
  ∃ G Θ : Matrix (Fin b) (Fin b) ℝ, InitialLimits N x G Θ ∧
    ∀ (sample : ℕ → Fin b) (loss : ℕ → ℝ → ℝ), (∀ t, ContDiff ℝ 1 (loss t)) → ∀ T : ℕ,
      TendstoInDistribution
        (fun n (w : Parameters d e v M n → ℝ) (t : Fin (T + 1)) a =>
          output N (iterate N w (x ∘ sample) (fun j => deriv (loss j)) t) (x a))
        atTop (fun (ω : Noise d e v M b) (t : Fin (T + 1)) =>
          kernelIterate Θ sample (fun j => deriv (loss j)) (CFC.sqrt G *ᵥ ω.2) t)
        (fun n => stdG (Parameters d e v M n)) (noiseLaw d e v M b)
""",
)

PENDING_TAPE = (
    MIXED_NTK_ENCODING,
    GRADIENT_BALL_LIMIT,
    TANGENT_ENCODING,
    INITIAL_TANGENT_LIMIT,
    TRAINING_ON_COUPLING,
    NTK_TRAINING_DYNAMICS,
    NTK_TRAJECTORY_IN_DISTRIBUTION,
)
