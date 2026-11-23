"""Gaussian readouts, initialization NTKs and TP2b training limits."""

from .core import Claim

AREA = "TPCor"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.TPCor.GP.Readout",
    "TensorEngine.Proofs.TPCor.GP.VariableWidth",
    "TensorEngine.Proofs.TPCor.NTK.MLPCertificate",
    "TensorEngine.Proofs.TPCor.NTK.Rectangular",
    "TensorEngine.Proofs.TPCor.NTK.VariableWidth",
    "TensorEngine.Proofs.TPCor.TP2b.Dynamics",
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
        "Different readers give zero covariance "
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
        "the contraction. The MLP trace supplies this certificate below [M:345–365], [F:157–214]."
    ),
    terms=(),
    lean_identity="""
∀ {M d k b : ℕ} (P : RowProgram M d) (B : BackwardPass (Signal (d + k)) b)
    {ro : Fin d → Bool} (hb : P.BackpropLike ro k)
    (hφ : ∀ t < k, Programs.Measurable.PolyBounded (P.φ t))
    {Ω : Type u} [MeasurableSpace Ω] (ν : Measure Ω) (q : ∀ n, Ω → Draw M d n)
    (hq : GaussianDraws (fun _ => ν) P.μ P.S q)
    {ι : ℕ → Type} [∀ n, Fintype (ι n)] [∀ n, DecidableEq (ι n)]
    (e : ∀ n, ι n ≃ NTK.Parameter B.matrices B.vectors n)
    (f : ∀ n, (ι n → ℝ) → Fin b → ℝ) (u : ∀ n, Ω → ι n → ℝ)
    (hgrad : ∀ n, ∀ᵐ ω ∂ν, ∀ a, HasCoordinates
      (fun w => f n w a) (u n ω) (fun j => NTK.coordinate P B (q n ω) a (e n j))),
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

MLP_TRACE_NTK_AT_INIT = Claim(
    name="mlp_trace_ntk_at_init",
    used_by=_NO_RULE,
    statement=(
        "For the biased MLP of [M:165–199], the BP-like signal contraction is the almost-sure limit "
        "of its physical parameter Jacobian Gram on a fixed finite input set. The executed reverse "
        "pass supplies every matrix, embedding, bias and readout coordinate [M:345–365], [F:167–174]."
    ),
    terms=(),
    lean_identity="""
∀ {L d b : ℕ} {φ Dφ : ℝ → ℝ} (h : NTK.MLP.Activation φ Dφ) (x : Fin b → Fin d → ℝ)
    {Ω : Type u} [MeasurableSpace Ω] (ν : Measure Ω)
    (q : ∀ n, Ω → Draw L (NTK.MLP.seeds L d) n) (hq : GaussianDraws (fun _ => ν) 0 1 q),
  ∀ᵐ ω ∂ν, ∀ a a', Tendsto
    (fun n => tangentKernel (NTK.MLP.output φ) (NTK.MLP.unpack L (q n ω)) (x a) (x a')) atTop
    (𝓝 (NTK.contraction (NTK.MLP.backwardPass (L := L) h x) (limitPair (NTK.MLP.trace L x h)) a a'))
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
        "[M:359–365], [F:520–541]. The rectangular quadratic layer discharges the certificate."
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

RECTANGULAR_QUADRATIC_NTK = Claim(
    name="rectangular_quadratic_ntk",
    used_by=_NO_RULE,
    statement=(
        "For a trained rectangular Gaussian matrix on the all-ones input, sum the centered quadratic "
        "features (h²−1)/2 with a fixed inverse-square-root-width readout. At any positive limiting "
        "aspect ratio the raw matrix Jacobian Gram converges in probability to one [M:359–365], [F:520–541]."
    ),
    terms=(),
    lean_identity="""
∀ (ρ : Bool → ℝ) (hρ : ∀ c, 0 < ρ c) (N : ℕ → Bool → ℕ)
    (w : ℕ → ℕ) (hw : Tendsto w atTop atTop)
    (hN : ∀ c, Tendsto (fun m => (N m c : ℝ) / w m) atTop (𝓝 (ρ c))),
  CvP (fun m => NTK.Rectangular.seeds.sampleLaw (N m))
    (fun m q => tangentKernel (NTK.Rectangular.output (N m)) (NTK.Rectangular.parameters (N m) q) 0 0) 1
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
        "At l=2 of two hidden layers, use scalar input zero, iid standard Gaussian factored parameters and "
        "the smooth gate φ(z)=z². The executed second bias-gradient squared norm has inverse-square "
        "deviation bounds around 16. The corrected recursion uses C¹+1=4. The printed "
        "covariance C²+1=49 gives 196. The fresh independent readout enters linearly in backpropagation."
    ),
    terms=(),
    lean_identity="""
let x : Fin 1 → Fin 1 → ℝ := 0
let C₂ := NTK.MLP.cov (fun z => z ^ 2) x 2
Rate.CvI Rate.InvSqRate (fun n => stdG (NTK.MLP.Param 1 1 n))
  (fun n w => ∑ i : Fin n,
    gradient (NTK.MLP.output (fun z => z ^ 2)) w (x 0) (.inr (.inr (.inl (1,i)))) ^ 2) 16 ∧
  NTK.MLP.backwardCov (fun z => z ^ 2) (fun z => 2 * z) x 1 0 0 0 = 16 ∧
  CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun a a' => C₂ a a' + 1) = 196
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
        "This refutes TP2b's extension of the cited TP2 result to programs with Moments under either reading."
    ),
    terms=(),
    lean_identity="""
(Differentiable ℝ OscillatingGate.gate ∧
  (∃ C : ℝ, ∀ z, ‖fderiv ℝ OscillatingGate.gate z‖ ≤ C) ∧
  ∃ K, LipschitzWith K OscillatingGate.gate) ∧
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
        "with smooth zero loss. On the independent-width product space of TP1 [L:4104], the outputs have no "
        "real limit almost surely. The same holds for every regular network at an input of positive limiting GP variance."
    ),
    terms=(),
    lean_identity="""
(∀ᵐ ω ∂Measure.infinitePi oneLayerLaw, ¬ ∃ z : ℝ,
  Tendsto (fun n => constantFeatureOutput n (ω n)) atTop (𝓝 z)) ∧
∀ {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d) (hN : N.Regular)
    {G : Matrix (Fin b) (Fin b) ℝ} (hG : G.PosSemidef)
    (hg : ∀ a a', CompleteLimit (fun n (w : Parameters d e v M n → ℝ) =>
      featureGram N x w a a') (G a a')) (a : Fin b) (ha : 0 < G a a),
  ∀ᵐ ω ∂Measure.infinitePi (fun n => stdG (Parameters d e v M n)), ¬ ∃ z : ℝ,
    Tendsto (fun n => output N (ω n) (x a)) atTop (𝓝 z)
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
        "sequences, and finite times. This sufficient-regularity form of thm:main assumes Network.Regular (everywhere "
        "differentiable gates with jointly PL partials). ReLU and weak-derivative gates remain open "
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
        "event works for every schedule within this set, C¹ loss sequence and finite time. This sufficient-regularity "
        "form assumes Network.Regular (everywhere differentiable gates with jointly PL partials). ReLU and weak-derivative gates "
        "remain open [T:593–602,1076–1082,1159–1185]."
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
        "started from a centered Gaussian with covariance G. This sufficient-regularity form "
        "of TP2b thm:main assumes Network.Regular (everywhere differentiable gates with jointly PL partials). ReLU and "
        "weak-derivative gates remain open [T:593–602,1076–1082]."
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

CLAIMS = (
    NETSOR_GP_MARGINAL,
    NETSOR_GP_KERNEL_AE,
    GP_MARGINAL,
    VARDIM_GP_KERNEL_AE,
    NETWORK_NTK_AT_INIT,
    MLP_NTK_AT_INIT,
    MLP_TRACE_NTK_AT_INIT,
    NTK_AT_REAL_RATIOS,
    RECTANGULAR_QUADRATIC_NTK,
    QUADRATIC_GATE_COVARIANCE_INDEX,
    NO_DETERMINISTIC_NTK,
    INDEPENDENT_WIDTHS_NO_OUTPUT_LIMIT,
    GRADIENT_BALL_LIMIT,
    INITIAL_TANGENT_LIMIT,
    TRAINING_ON_COUPLING,
    NTK_TRAINING_DYNAMICS,
    NTK_TRAJECTORY_IN_DISTRIBUTION,
)

__all__ = [claim.name.upper() for claim in CLAIMS]
