"""TP3 Gaussian matrix laws and corrections to the printed corollaries."""

from .core import Claim

AREA = "TPRMT"
LEAN_PROOF = "TPCor.RMT"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.TPCor.RMT.FreeIndependence",
    "TensorEngine.Proofs.TPCor.RMT.Jacobian",
)
LEAN_OPENS = ("TensorEngine.TPCor.RMT", "MeasureTheory")
LEAN_UNIVERSES = ("u",)
EXTRA_THEOREMS = ()

_NO_RULE = "No rule consumes this claim"

TP3_SEMICIRCLE_TRACE_MOMENTS = Claim(
    name="tp3_semicircle_trace_moments",
    used_by=_NO_RULE,
    statement=(
        "At size N = n+1, let A = W+Wᵀ with iid N(0,1/(2N)) entries of W. For each fixed k ≥ 0, "
        "tr(A^k)/N converges almost surely to the Catalan number C_(k/2) for even k and to zero "
        "for odd k. The draws at different sizes may be coupled arbitrarily [S:14–22, S:202–208]."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    (X : SquareDraw P 1) (k : ℕ),
  ASLimit P (fun n ω => normalizedTrace (goe (X.weight n ω 0) ^ k)) (semicircleMoment k)
""",
)

TP3_SEMICIRCLE_ESD = Claim(
    name="tp3_semicircle_esd",
    used_by=_NO_RULE,
    statement=(
        "For the symmetrization W+Wᵀ of an iid N(0,1/(2N)) array at each size N = n+1, "
        "the empirical eigenvalue average for each compactly supported continuous test converges "
        "almost surely to its integral against the semicircle law of radius 2, under any coupling "
        "across sizes (thm:semicircleLawGOE [S:14–22, R:11–15])."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] (X : SquareDraw P 1),
  WeakAS P (fun n ω => esd (goe_hermitian (X.weight n ω 0))) semicircleLaw
""",
)

TP3_MARCHENKO_PASTUR_TRACE_MOMENTS = Claim(
    name="tp3_marchenko_pastur_trace_moments",
    used_by=_NO_RULE,
    statement=(
        "For A of size m by N with iid N(0,1/N) entries, m positive and m/N → ρ > 0 as N = n+1 "
        "grows, tr((AAᵀ)^k)/m converges almost surely under any coupling across sizes, for each fixed k. "
        "The limit is 1 at k = 0 and the Narayana polynomial with coefficient "
        "binom(k,j) binom(k,j+1)/k at ρ^j for 0 ≤ j < k. The divisor m corrects the printed "
        "column normalization (eq:MPMomentConverge [MP:14–39, MP:141–153])."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {m : ℕ → ℕ}
    (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ) (k : ℕ),
  ASLimit P (fun n ω => normalizedTrace (wishart (X.raw n ω) ^ k)) (narayanaMoment ρ k)
""",
)

TP3_MARCHENKO_PASTUR_ESD = Claim(
    name="tp3_marchenko_pastur_esd",
    used_by=_NO_RULE,
    statement=(
        "For A of size m by N with iid N(0,1/N) entries, m positive and m/N → ρ > 0 as N = n+1 grows, "
        "the row empirical eigenvalue average of AAᵀ for each compactly supported continuous test converges "
        "almost surely under any coupling across sizes. The limit law is MP(ρ), with support in "
        "{0} ∪ [(1−√ρ)²,(1+√ρ)²] and zero atom of mass max(0,1−1/ρ) (eqn:MPdefn [MP:11–21, R:11–15])."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {m : ℕ → ℕ}
    (X : RectDraw P m) {ρ : ℝ} (h : Aspect m ρ),
  WeakAS P (fun n ω => esd (wishart_hermitian (X.raw n ω))) (marchenkoPastur ρ)
""",
)

TP3_NETSOR_ASYMPTOTICALLY_FREE = Claim(
    name="tp3_netsor_asymptotically_free",
    used_by=_NO_RULE,
    statement=(
        "At square width N = n+1, use finitely many independent weights with iid N(0,σ_w²/N) entries. "
        "Run any fixed finite program of forward and transpose uses with arbitrary initial vectors and "
        "coordinate maps, using the same σ_w in each use of a weight. Form diagonals by uniformly bounded "
        "coordinate maps of the initial and computed registers together. For each fixed nonempty alternating "
        "word of polynomial blocks, the normalized trace of the product of blocks centered by their "
        "finite-width normalized traces converges almost surely to zero under any coupling across widths. "
        "Each weight and its transpose generate one algebra, and all diagonals generate one algebra "
        "(thm:FreeIndependencePrinciple [F:10–47, FP:204–207], cor:NNFreeIndependence [J:64–66])."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {M D : ℕ} {P : Measure Ω} [IsProbabilityMeasure P]
    {I : ℕ} (X : SquareDraw P M)
    (V : (n : ℕ) → Ω → Fin (n + 1) → Fin I → ℝ)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : Fin M → ℝ)
    (φ : (k : ℕ) → (Fin (I + k) → ℝ) → ℝ) (K : ℕ)
    (ψ : Fin D → (Fin (I + K) → ℝ) (R : ℝ) (hb : ∀ d u, |ψ d u| ≤ R),
  AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w) (fun n ω d =>
    let rows := Programs.IV.gvarsV mat tr (fun k => σ (mat k)) (fun k _ => φ k)
      (fun _ _ _ => 0) (n + 1) (V n ω) K (X.raw n ω)
    Matrix.diagonal fun i => ψ d (Fin.append (V n ω i) (rows i)))
""",
)

TP3_GAUSSIAN_DETERMINISTIC_FREE = Claim(
    name="tp3_gaussian_deterministic_free",
    used_by=_NO_RULE,
    statement=(
        "At square width N = n+1, use finitely many independent weights with iid N(0,σ_w²/N) entries "
        "and any fixed finite family of real deterministic matrices with a common operator-norm bound. "
        "Each weight and its transpose generate one algebra, and the deterministic matrices generate one "
        "algebra. For each fixed nonempty alternating word of polynomial blocks, the normalized trace "
        "of the product of blocks centered by their finite-width normalized traces converges almost surely "
        "to zero under any coupling across widths. This uses TP3's centering criterion [F:10–27, FP:204–207]."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {M D : ℕ} {P : Measure Ω} [IsProbabilityMeasure P]
    (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) (σ : Fin M → ℝ),
  AsymptoticallyFree P (fun n ω w => σ w • X.weight n ω w) (fun n _ => B n)
""",
)

TP3_INDEPENDENT_SIGN_DIAGONALS_COUNTEREXAMPLE = Claim(
    name="tp3_independent_sign_diagonals_counterexample",
    used_by=_NO_RULE,
    statement=(
        r"[J:67–69] prints “Furthermore, for any mutually independent partition "
        r"$\mathcal{X}_{1},\ldots,\mathcal{X}_{k}$ of $\{Z^{x}:x\in\pi\}$, the random diagonal matrix collections "
        r"$\mathcal D(\{x: Z^{x}\in\mathcal{X}_{1}\}),\ldots,\mathcal D(\{x:Z^{x}\in\mathcal{X}_{k}\})$ "
        r"are asymptotically free.” The four first-layer vectors for inputs 2e_j have independent "
        "standard Gaussian limit rows [N:60–63] and give the required singleton partition. The sign gates are "
        "bounded images. The width-normalized trace of the alternating word [1,0,1,0] of individually "
        "trace-centered sign diagonals tends almost surely to 1, refuting the vanishing centered-word condition."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    (G : (n : ℕ) → Ω → Fin (n + 1) → Fin 4 → ℝ)
    (hG : ∀ n, MeasurePreserving (G n) P (Limits.weightLaw (n + 1) 4)),
  let A := fun n ω (w : Fin 4) => Matrix.diagonal fun i => signGate (signInput (G n ω) w i)
  let word : List (Fin 4) := [1, 0, 1, 0]
  ASLimit P (fun n ω => centeredTrace (word.map (A n ω))) 1 ∧
    ¬ CenteredWordsVanish P id A 4
""",
)

TP3_WISHART_COLUMN_NORMALIZATION = Claim(
    name="tp3_wishart_column_normalization",
    used_by=_NO_RULE,
    statement=(
        r"[MP:27] prints “\frac{1}{n}\tr\left(AA^{\trsp}\right)^{k}\to\EV_{\lambda\sim\mump}\lambda^{k}”. "
        "For m = 2N and N = n+1, with iid N(0,1/N) entries as in [MP:14], tr(AAᵀ)/N converges almost "
        "surely to 2 and fails to converge almost surely to the first moment of MP(2), which is 1."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    (X : RectDraw P (fun n => 2 * (n + 1))),
  let T := fun n ω => (wishart (X.raw n ω)).trace / (n + 1 : ℕ)
  ASLimit P T 2 ∧ ¬ ASLimit P T (moment (marchenkoPastur 2) 1)
""",
)

TP3_BODY_GRAM_TRACE_MOMENTS = Claim(
    name="tp3_body_gram_trace_moments",
    used_by=_NO_RULE,
    statement=(
        "For a Gaussian MLP with positive input dimension d, fixed input x and s square transitions "
        "at width N = n+1, the first-layer weights have variance 1/d and the independent body weights "
        "variance 1/N. Use a measurable polynomially bounded activation φ and a bounded measurable gate g, "
        "forming J from the successive weight matrices and gates on the executed preactivations. "
        "For every fixed k, tr((JᵀJ)^k)/N converges almost surely under any coupling across widths "
        "to the free product moment "
        "specified by the laws of g(Z_j)² and one MP(1) per transition. Each Z_j is centered Gaussian "
        "with variance from the forward recursion starting at ‖x‖²/d [N:60, J:39, J:46–58]. "
        "The squared gate corrects [J:79–81]."
    ),
    terms=(),
    lean_identity="""
∀ {d : ℕ} {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (k : ℕ),
  ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x s (X.raw n ω) ^ k))
    (productMoments (fun j : Fin s => gateMoment φ g x j) k)
""",
)

TP3_MLP_BODY_GATE_SPECTRA = Claim(
    name="tp3_mlp_body_gate_spectra",
    used_by=_NO_RULE,
    statement=(
        "At fixed input x in positive dimension d, take a Gaussian MLP with first-layer variance 1/d "
        "and s independent square transitions of variance 1/N at width N = n+1. For a measurable "
        "polynomially bounded activation φ and bounded measurable gate g, the Gram ESD of the body gate "
        "product and its singular-value ESD converge almost surely against each compactly supported continuous "
        "test. The Gram limit is the unique compactly supported probability law on [0,∞) with the "
        "free product moments of the squared-gate laws and one MP(1) per transition. The singular-value "
        "limit is its square-root pushforward (thm:JacSVMLP with squared gates [J:39, J:73–83, R:11–15])."
    ),
    terms=(),
    lean_identity="""
∀ {d : ℕ} {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ),
  let μ := fun n ω => esd (bodyGram_hermitian φ g x s (X.raw n ω))
  ∃! ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
    ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
    WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt)
""",
)

TP3_MLP_BODY_DERIVATIVE_ESD = Claim(
    name="tp3_mlp_body_derivative_esd",
    used_by=_NO_RULE,
    statement=(
        "For the Gaussian MLP at fixed input x in positive dimension d, with first-layer variance 1/d "
        "and s independent square transitions of variance 1/N at width N = n+1, take a measurable "
        "polynomially bounded activation φ and bounded measurable g. Require g to equal the classical "
        "derivative Lebesgue-almost everywhere and at zero if any gated layer has zero limiting preactivation "
        "variance. Then the Gram ESD of the derivative from the first to the last preactivation and its "
        "singular-value ESD converge almost surely against each compactly supported continuous test. "
        "The Gram limit is a compactly supported probability law on [0,∞) with the squared-gate and MP(1) "
        "free product moments. The singular-value limit is its square-root pushforward "
        "(corrected thm:JacSVMLP [J:39, J:73–83, R:11–15])."
    ),
    terms=(),
    lean_identity="""
∀ {d : ℕ} {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (hder : ∀ᵐ z ∂volume, HasDerivAt φ (g z) z)
    (hzero : ∀ j : Fin s, 0 < Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j ∨ HasDerivAt φ (g 0) 0),
  let μ := fun n ω => esd (Matrix.isHermitian_conjTranspose_mul_self
    (derivativeMatrix φ x s (X.raw n ω)))
  ∃ ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
    ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
    WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt)
""",
)

TP3_LINEAR_GATE_SQUARE_COUNTEREXAMPLE = Claim(
    name="tp3_linear_gate_square_counterexample",
    used_by=_NO_RULE,
    statement=(
        r"[J:79] prints “\Spec{J^{\trsp}J}\asto\mu_{\phi'(Z^{h^{1}})}\boxtimes\cdots\boxtimes"
        r"\mu_{\phi'(Z^{h^{L-1}})}\boxtimes\mump^{\boxtimes(L-1)}”. [J:81] defines each gate factor "
        r"as “the distribution of the random variable $\phi'(Z^{h^{l}})$”. For the two-hidden-layer "
        "Gaussian MLP [J:39] at scalar input 1 with φ(z) = 2z, the derivative is bounded and J is twice "
        "the second-layer weight. The width-normalized Gram trace converges almost surely to 4. "
        "The Gram ESD converges almost surely against each compactly supported continuous test to MP(1) "
        "dilated by 4 and fails the corresponding convergence to the printed dilation by 2."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] (X : MLPDraw P 1 1),
  let φ := fun z : ℝ => 2 * z
  let g := fun _ : ℝ => (2 : ℝ)
  let x := fun _ : Fin 1 => (1 : ℝ)
  let μ := fun n ω => esd (bodyGram_hermitian φ g x 1 (X.raw n ω))
  ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x 1 (X.raw n ω))) 4 ∧
    WeakAS P μ ((marchenkoPastur 1).map (fun z => 4 * z)) ∧
    ¬ WeakAS P μ ((marchenkoPastur 1).map (fun z => 2 * z))
""",
)

TP3_IDENTITY_TWO_WEIGHTS_COUNTEREXAMPLE = Claim(
    name="tp3_identity_two_weights_counterexample",
    used_by=_NO_RULE,
    statement=(
        r"[J:85] prints “When $\phi$ is identity, \cref{thm:JacSVMLP} just recovers the Marchenko-Pastur Law.” "
        "For the three-hidden-layer Gaussian MLP [J:39] at scalar input 1 with φ = id and derivative 1, "
        "the width-normalized second and third Gram trace moments converge almost surely to 3 and 12. "
        "Matching the second moment of a single MP(ρ) forces ρ = 2, which gives third moment 11. "
        "The Gram ESD fails almost-sure weak convergence to MP(ρ) for every ρ > 0."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] (X : MLPDraw P 1 2),
  let g := fun _ : ℝ => (1 : ℝ)
  let x := fun _ : Fin 1 => (1 : ℝ)
  let T := fun k : ℕ => fun n ω => normalizedTrace (bodyGram id g x 2 (X.raw n ω) ^ k)
  ASLimit P (T 2) 3 ∧ ASLimit P (T 3) 12 ∧
    ∀ ρ : ℝ, 0 < ρ → ¬ WeakAS P
      (fun n ω => esd (bodyGram_hermitian id g x 2 (X.raw n ω))) (marchenkoPastur ρ)
""",
)

TP3_RELU_ZERO_INPUT_BODY_NONDIFFERENTIABLE = Claim(
    name="tp3_relu_zero_input_body_nondifferentiable",
    used_by=_NO_RULE,
    statement=(
        r"[J:77] prints “Then its Jacobian $J=\partial h^L/\partial {h^1} \in \R^{n\times n}$ "
        r"on a fixed input $\xi \in \R^d$ has the $n\to\infty$ limit”. ReLU has the bounded weak derivative "
        "required in [J:73–76]. For a two-hidden-layer Gaussian ReLU MLP [J:39] at scalar input zero, "
        "the first preactivation is zero and the body is almost surely nondifferentiable there at each "
        "positive width."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    (X : MLPDraw P 1 1) (n : ℕ),
  ∀ᵐ ω ∂P, ¬ DifferentiableAt ℝ (bodyMap (fun z => max z 0) 1 (X.raw n ω))
    (firstPre (fun z => max z 0) (fun _ : Fin 1 => 0) 1 (X.raw n ω))
""",
)

CLAIMS = (
    TP3_SEMICIRCLE_TRACE_MOMENTS,
    TP3_SEMICIRCLE_ESD,
    TP3_MARCHENKO_PASTUR_TRACE_MOMENTS,
    TP3_MARCHENKO_PASTUR_ESD,
    TP3_NETSOR_ASYMPTOTICALLY_FREE,
    TP3_GAUSSIAN_DETERMINISTIC_FREE,
    TP3_INDEPENDENT_SIGN_DIAGONALS_COUNTEREXAMPLE,
    TP3_WISHART_COLUMN_NORMALIZATION,
    TP3_RELU_ZERO_INPUT_BODY_NONDIFFERENTIABLE,
)

# Promote these claims after planar_gram_faces passes the axiom check.
PENDING_PLANAR = (
    TP3_BODY_GRAM_TRACE_MOMENTS,
    TP3_MLP_BODY_GATE_SPECTRA,
    TP3_MLP_BODY_DERIVATIVE_ESD,
    TP3_LINEAR_GATE_SQUARE_COUNTEREXAMPLE,
    TP3_IDENTITY_TWO_WEIGHTS_COUNTEREXAMPLE,
)

__all__ = [claim.name.upper() for claim in CLAIMS]
