"""Checked commensurate CDC limits; arbitrary asymptotic dimension ratios remain open.

No rule computes from these claims. The graph regressions compare the executed engine and
its TP calculator with the proved dense-network limits; particle conditioning is numerical.
"""
from .core import Claim, claim_exports

AREA = "Vardim"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.Blocks.UniversalWitness",
    "TensorEngine.Proofs.Blocks.RectMLP",
    "TensorEngine.Proofs.Blocks.RectangularTranspose",
    "TensorEngine.Proofs.Blocks.StackedMLP",
    "TensorEngine.Proofs.Blocks.CDCRegularity",
    "TensorEngine.Proofs.Blocks.CDCMarginal",
    "TensorEngine.Proofs.Blocks.CDCFactor",
    "TensorEngine.Proofs.Blocks.CDCFactorMoments",
    "TensorEngine.Proofs.Blocks.CDCUniversal",
    "TensorEngine.Proofs.Blocks.CDCIID",
    "TensorEngine.Proofs.Blocks.CDCWitness",
    "TensorEngine.Proofs.Blocks.CDCRecursionWitness",
    "TensorEngine.Proofs.Blocks.CDCMaster",
    "TensorEngine.Proofs.Blocks.CDCMasterFrozen",
)
AXIOM_IMPORTS = (
    "TensorEngine.Proofs.Blocks.CDCMasterSquare",
    "TensorEngine.Proofs.Blocks.CDCRecursionAdjoint",
    "TensorEngine.Proofs.Blocks.CDCZdotOriginal",
    "TensorEngine.Proofs.Programs.FiniteTypes.LLN",
    "TensorEngine.Proofs.Programs.FiniteTypes.Inputs",
    "TensorEngine.Proofs.Programs.FiniteTypes.RectExec",
)
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")

RECTANGULAR_MASTER_UNIV = Claim(
    name="rectangular_master_univ",
    used_by="Validation of rectangular hidden-matrix initialization; no rule consumes this claim.",
    statement=(
        "Dense block NETSOR-transpose programs with fixed integer block dimensions m*dO by m*dI, "
        "arbitrary matrix reuse and transposes, moment-free pseudo-Lipschitz input maps whose "
        "derivatives of every order have polynomial growth. For any fixed standardized iid entry "
        "law with every absolute moment finite, every pseudo-Lipschitz block statistic of every "
        "degree converges in probability to the existing Gaussian blockLimit. The evaluator is "
        "Blocks.bvars, built from Ops.linear/linearT with normalization 1/sqrt(m*dI) in both "
        "orientations. NOT covered: moment-dependent inputs, nonsmooth activations, arbitrary "
        "asymptotic dimension ratios, or identification with TP3's CDC ZVarDim recursion."
    ),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D) {μ : Measure ℝ}, Programs.Univ.Std μ →
  (∀ q : ℕ, Integrable (fun x => |x| ^ q) μ) →
  Blocks.BlockPL S → Blocks.BlockMomentFree S → Blocks.BlockPolySmooth S →
  ∀ (K : ℕ) (f : (Fin K → Fin D → ℝ) → ℝ),
    (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) →
    ∀ ε > 0, Tendsto (fun m => Blocks.denseIidLaw S μ m
      {W | ε ≤ |(∑ j, f (Blocks.bvars S m W K j)) / m - Blocks.blockLimit S K f|}) atTop (𝓝 0)
""",
)

RECTANGULAR_RELU_MLP = Claim(
    name="rectangular_relu_mlp",
    used_by="tests/test_claims_vardim.py: engine-derived rectangular ReLU graph and TP output energy.",
    statement=(
        "For every fixed positive integer d, the executed m -> d*m -> m ReLU MLP on the all-ones "
        "input, two independent iid Gaussian matrices normalized by their own fan-in, has "
        "empirical output mean square converging in probability to 1/2. The network is "
        "Blocks.RectMLP.run, nested Ops.linear calls; its equality to Blocks.bvars and the "
        "evaluation of blockLimit as 1/2 are proved. Includes d=4 with all regularity and rank "
        "conditions discharged. Initialization only; no claim about trained outputs or arbitrary inputs."
    ),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (hd : 0 < d) (ε : ℝ), 0 < ε →
  Tendsto (fun m => Blocks.denseLaw (Blocks.RectMLP.spec d hd) m
    {W | ε ≤ |Ops.meanSquare (m * 1) (Blocks.RectMLP.run d hd m W) - 1 / 2|}) atTop (𝓝 0)
""",
)

RECTANGULAR_TRANSPOSE_LIMIT = Claim(
    name="rectangular_transpose_limit",
    used_by="Validation of the nonzero transpose correction for changing rectangular dimensions.",
    statement=(
        "The actual reused-weight network z=W^T(W*1/sqrt(m))/sqrt(m), W an n by m iid standard "
        "Gaussian matrix, satisfies E[(mean(z)-n/m)^2]=2*n/m^2 for n,m>0. Consequently, for "
        "any positive integer dimension sequences with m tending to infinity and n/m tending "
        "to a finite real rho, mean(z) converges in probability to rho. The dimensions need "
        "not be exact rational multiples; rho=0 is allowed and n need not diverge. This is "
        "one two-use network statistic, NOT the variable-dimension master theorem."
    ),
    terms=(),
    lean_identity="""
(∀ {n m : ℕ}, 0 < n → 0 < m →
  (∫ W, (Blocks.RectangularTranspose.avg W - (n : ℝ) / m) ^ 2 ∂(Limits.weightLaw n m))
    = 2 * n / (m : ℝ) ^ 2) ∧
(∀ (n m : ℕ → ℕ), (∀ k, 0 < n k) → (∀ k, 0 < m k) → Tendsto m atTop atTop →
  ∀ {ρ : ℝ}, Tendsto (fun k => (n k : ℝ) / m k) atTop (𝓝 ρ) → ∀ ε > 0,
  Tendsto (fun k => Limits.weightLaw (n k) (m k)
    {W | ε ≤ |Blocks.RectangularTranspose.avg W - ρ|}) atTop (𝓝 0))
""",
)

RECTANGULAR_UNIV_WITNESS = Claim(
    name="rectangular_univ_witness",
    used_by="Nondegenerate witness for rectangular_master_univ; no rule consumes this claim.",
    statement=(
        "A dense (4*m) by m matrix with independent Rademacher entries, applied forward to "
        "the all-ones input and then transposed to its own output with common factor 1/sqrt(m), "
        "has output empirical mean converging in probability to 4. All hypotheses of "
        "rectangular_master_univ are discharged, including smoothness and every entry moment."
    ),
    terms=(),
    lean_identity="""
∀ ε > 0, Tendsto (fun m => Blocks.denseIidLaw (Blocks.expSpec 4 (by decide)) Programs.Univ.rademacher m
  {W | ε ≤ |(∑ j, Blocks.expTest 4 (by decide)
    (Blocks.bvars (Blocks.expSpec 4 (by decide)) m W 2 j)) / m - 4|}) atTop (𝓝 0)
""",
)

STACKED_RELU_MLP = Claim(
    name="stacked_relu_mlp",
    used_by="tests/test_claims_vardim.py: growing broadcast head stacks in GraphModel and LimitModel.",
    statement=(
        "With m heads of fixed dimension dh>0, each head applies its independent dh by m "
        "Gaussian matrix to the same all-ones input with factor 1/sqrt(m), followed by ReLU. "
        "Merge the heads and apply an independent m by (m*dh) Gaussian down projection with "
        "factor 1/sqrt(m*dh). The executed output mean square converges in probability to 1/2. "
        "Exact forward flattening and the sum of headwise transpose actions are proved for "
        "arbitrary weights; this is a broadcast stack, not a general attention or trained stack."
    ),
    terms=(),
    lean_identity="""
∀ (dh : ℕ) (hdh : 0 < dh) (ε : ℝ), 0 < ε →
  Tendsto (fun m => Blocks.denseLaw (Blocks.RectMLP.spec dh hdh) m
    {W | ε ≤ |Ops.meanSquare (m * 1) (Blocks.StackedMLP.run dh hdh m W) - 1 / 2|}) atTop (𝓝 0)
""",
)

CDC_CLASS_MASTER = Claim(
    name="cdc_class_master",
    used_by="Typed common-dimension-class bridge for the rectangular TP limit; no rule consumes this claim.",
    statement=(
        "A coordinatewise CDC.Spec has class dimensions m*size(c), positive fixed integer "
        "sizes, scalar nonlinearities reading only histories of their own class, and scalar "
        "moments normalized by the class's actual coordinate count. If both scalar maps are "
        "jointly pseudo-Lipschitz and the embedded program is rank stable, every pseudo-Lipschitz "
        "class-coordinate empirical average converges in probability to classLimit. The latter "
        "is the existing embedded Gaussian blockLimit; scalar covariance and regression "
        "characterizations are provided by cdc_master_commensurate and cdc_plus_master_commensurate. "
        "The finite law is that of the executed dense Gaussian program, with reuse and transposes. "
        "Without moment-dependent inputs the rank hypothesis is discharged by the existing theorem."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D),
  Programs.GenX.JointPL S.φ → Programs.GenX.JointPL S.ψ → ∀ K,
  Programs.GenX.RankStableG (Blocks.eMat S.blocks) (Blocks.eTr S.blocks) (Blocks.eσ S.blocks)
    (Blocks.eφ S.blocks) (Blocks.eψ S.blocks) (K * (D * D)) →
  ∀ (c : C) (f : (Fin K → ℝ) → ℝ), Blocks.PLx f →
  Programs.CvP (fun m => (Blocks.denseLaw S.blocks m).map (Blocks.CDC.classRows S m K c))
    (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ))
    (Blocks.CDC.classLimit S K c f)
""",
)

CDC_CHANNEL_FACTORIZATION = Claim(
    name="cdc_channel_factorization",
    used_by="Identification of the class marginals in the embedded Gaussian block limit.",
    statement=(
        "Under the typed CDC class-master hypotheses, products of pseudo-Lipschitz tests of every degree "
        "across the active channels within one class factor into the product of the "
        "classLimit marginals. This follows from exact finite-coordinate exchangeability "
        "of the executed program and concentration of empirical averages; channel independence "
        "is not a hypothesis. This identifies product-test expectations within one CDC; it "
        "does not identify the full ZVarDim covariance and transpose-correction recursion."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D),
  Programs.GenX.JointPL S.φ → Programs.GenX.JointPL S.ψ → ∀ K,
  Programs.GenX.RankStableG (Blocks.eMat S.blocks) (Blocks.eTr S.blocks) (Blocks.eσ S.blocks)
    (Blocks.eφ S.blocks) (Blocks.eψ S.blocks) (K * (D * D)) →
  ∀ (c : C) (f : Fin (S.size c) → (Fin K → ℝ) → ℝ),
    (∀ a, Blocks.PLx (f a)) →
    Blocks.blockLimit S.blocks K (Blocks.CDC.classProductTest S c f) =
      ∏ a, Blocks.CDC.classLimit S K c (f a)
""",
)

CDC_EXPANSION_WITNESS = Claim(
    name="cdc_expansion_witness",
    used_by="Nonzero typed CDC example with all moment-free regularity conditions discharged.",
    statement=(
        "For every fixed positive integer d, the Boolean-class CDC expansion program "
        "(class widths m and d*m) is exactly expSpec d. Its actual transposed output's "
        "class-coordinate average converges in probability to d. Thus the CDC hypotheses "
        "hold on a growing random network with a nonzero transpose correction."
    ),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (hd : 0 < d),
  Blocks.CDC.classLimit (Blocks.CDC.expansion d hd) 2 false (fun u => u 1) = d ∧
  Programs.CvP (fun m => (Blocks.denseLaw (Blocks.CDC.expansion d hd).blocks m).map
    (Blocks.CDC.classRows (Blocks.CDC.expansion d hd) m 2 false))
    (fun m x => (∑ q : Fin (m * (Blocks.CDC.expansion d hd).size false), x q 1) /
      (m * (Blocks.CDC.expansion d hd).size false : ℕ)) (d : ℝ)
""",
)

CDC_CLASS_UNIVERSALITY = Claim(
    name="cdc_class_universality",
    used_by="Typed CDC form of rectangular iid universality; no rule consumes this claim.",
    statement=(
        "For fixed positive integer CDC sizes, scalar jointly pseudo-Lipschitz maps, moment-free "
        "inputs smooth with polynomially bounded derivatives, and any standardized iid entry "
        "law with every absolute moment finite, every pseudo-Lipschitz class-coordinate average "
        "of the executed rectangular program converges in probability to its test expectation "
        "under the Gaussian-plus-adjoint-regression representation canonicalClassRow. "
        "Regularity is imposed on the scalar program maps, not on an assumed embedded limit. "
        "The nonzero expansion witness is proved for every such entry law. Arbitrary asymptotic "
        "dimension ratios and an independently constructed scalar-law evaluator remain separate."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D) {μ : Measure ℝ},
  Programs.Univ.Std μ → (∀ q : ℕ, Integrable (fun x => |x| ^ q) μ) →
  ∀ (hφ : Programs.GenX.JointPL S.φ) (hψ : Programs.GenX.JointPL S.ψ), Programs.GenX.MomentFree S.φ →
  (∀ k, Programs.Univ.PolySmooth (fun u => S.φ k 0 u)) →
  ∀ (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ), Blocks.PLx f →
  Programs.CvP (fun m => (Blocks.denseIidLaw S.blocks μ m).map (Blocks.CDC.classRows S m K c))
    (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ))
    (∫ ξ, f (Blocks.CDC.canonicalClassRow S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K c ξ)
      ∂Programs.stdPi (K * (D * D)))
""",
)

CDC_MASTER_COMMENSURATE = Claim(
    name="cdc_master_commensurate",
    used_by="The variable-dimension Gaussian master theorem on fixed commensurate CDC rays.",
    statement=(
        "For a scalar CDC program with dimensions m*size(c), positive fixed natural sizes, "
        "jointly pseudo-Lipschitz maps and moment-free inputs, every pseudo-Lipschitz class "
        "empirical average converges in probability to its test expectation under canonicalClassRow. This is the actual "
        "embedded limit identified as centered Gaussian hats plus the aspect-ratio-scaled "
        "Gram-Schmidt adjoint regression, including singular input Grams. The hats have the "
        "kernel in cdc_gaussian_kernel; cdc_zdot_identification proves the correction. The "
        "representation characterizes the embedded law, not an independently constructed "
        "recursive evaluator. Arbitrary approximating dimension sequences are not covered."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D)
  (hφ : Programs.GenX.JointPL S.φ) (hψ : Programs.GenX.JointPL S.ψ),
  Programs.GenX.MomentFree S.φ →
  ∀ (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ), Blocks.PLx f →
  Programs.CvP (fun m => (Blocks.denseLaw S.blocks m).map (Blocks.CDC.classRows S m K c))
    (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ))
    (∫ ξ, f (Blocks.CDC.canonicalClassRow S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K c ξ)
      ∂Programs.stdPi (K * (D * D)))
""",
)

CDC_PLUS_MASTER_COMMENSURATE = Claim(
    name="cdc_plus_master_commensurate",
    used_by="Rank-stable Gaussian NETSOR-plus on fixed commensurate CDC dimensions.",
    statement=(
        "For a scalar CDC program with fixed positive natural class sizes and jointly "
        "pseudo-Lipschitz maps, assume rank stability of the original embedded program. "
        "Moment feedback is allowed. Every pseudo-Lipschitz class average converges in "
        "probability to its test expectation under the canonical Gaussian-plus-adjoint-"
        "regression law of the program frozen at its own computed limiting moments. "
        "Freezing is proved to preserve the original limit exactly; neither the limiting "
        "moments nor the desired convergence are hypotheses. No arbitrary dimension-sequence "
        "or non-Gaussian moment-feedback theorem is claimed."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D)
  (hφ : Programs.GenX.JointPL S.φ) (hψ : Programs.GenX.JointPL S.ψ) (K : ℕ),
  Programs.GenX.RankStableG (Blocks.eMat S.blocks) (Blocks.eTr S.blocks) (Blocks.eσ S.blocks)
    (Blocks.eφ S.blocks) (Blocks.eψ S.blocks) (K * (D * D)) →
  ∀ (c : C) (f : (Fin K → ℝ) → ℝ), Blocks.PLx f →
  Programs.CvP (fun m => (Blocks.denseLaw S.blocks m).map (Blocks.CDC.classRows S m K c))
    (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ))
    (∫ ξ, f (Blocks.CDC.canonicalClassRow (Blocks.CDC.frozen S K)
      (Blocks.CDC.frozen_blockPL S hφ hψ K) K c ξ) ∂Programs.stdPi (K * (D * D)))
""",
)

CDC_ZDOT_IDENTIFICATION = Claim(
    name="cdc_zdot_identification",
    used_by="Identification of the actual dense program's limiting transpose correction.",
    statement=(
        "For moment-free jointly pseudo-Lipschitz CDC programs, the actual embedded row equals "
        "canonicalRow pointwise in its Gaussian stream. Its correction lies in the span of "
        "earlier opposite-use scalar inputs and satisfies E[X_i*dot_k] = (inD/outD)*E[hat_i*X_k], "
        "where X is source-normalized. These equations uniquely determine the correction "
        "function even for singular Grams; they do not assert unique regression coefficients. "
        "This is TP3's derivative-free covariance/Gram-Schmidt characterization. No "
        "Moore-Penrose operator implementation is claimed."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D)
  (hφ : Programs.GenX.JointPL S.φ) (hψ : Programs.GenX.JointPL S.ψ),
  Programs.GenX.MomentFree S.φ → ∀ {K : ℕ} (k : Fin K),
  (∀ ξ, Blocks.blockZ S.blocks K ξ k ⟨0, S.hD⟩ =
    Blocks.CDC.canonicalRow S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K ξ k) ∧
  (∀ {i : ℕ}, i < k → Programs.cls S.mat S.tr i = Programs.oppClass S.mat S.tr k →
    Programs.GenX.l2Form (K * (D * D))
      (Blocks.CDC.regressionInput S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K i)
      (Blocks.CDC.canonicalDot S (Blocks.CDC.blockPL_of_jointPL hφ hψ) k) =
    ((S.blocks.inD k : ℝ) / S.blocks.outD k) *
      Programs.GenX.l2Form (K * (D * D)) (Blocks.CDC.regressionHat S K i)
        (Blocks.CDC.regressionInput S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K k))
""",
)

CDC_IID_LAW = Claim(
    name="cdc_iid_law",
    used_by="Identification of the complete joint law of the active CDC channel histories.",
    statement=(
        "For fixed positive integer CDC sizes, jointly pseudo-Lipschitz scalar maps and the "
        "embedded rank-stability condition, the joint law of all active channels' complete "
        "histories in the Gaussian block limit is the product of any one channel's law. This is a measure identity, "
        "derived from finite-coordinate exchangeability and the executed program's empirical "
        "limit. Independence and the desired limit are not hypotheses."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D),
  Programs.GenX.JointPL S.φ → Programs.GenX.JointPL S.ψ → ∀ K,
  Programs.GenX.RankStableG (Blocks.eMat S.blocks) (Blocks.eTr S.blocks) (Blocks.eσ S.blocks)
    (Blocks.eφ S.blocks) (Blocks.eψ S.blocks) (K * (D * D)) →
  ∀ (c : C) (b : Fin (S.size c)),
    (Programs.stdPi (K * (D * D))).map (Blocks.CDC.classZ S K c) =
      Measure.pi (fun _ : Fin (S.size c) => (Programs.stdPi (K * (D * D))).map
        (fun ξ => Blocks.CDC.classZ S K c ξ b))
""",
)

CDC_GAUSSIAN_KERNEL = Claim(
    name="cdc_gaussian_kernel",
    used_by="The rectangular Gaussian covariance recursion, including reused matrix orientations.",
    statement=(
        "For a moment-free CDC program with jointly pseudo-Lipschitz scalar maps, the Gaussian "
        "part of the actual embedded limit has input Gram kernel E[XY] multiplied by "
        "size(inputClass)/size(matrixSource). Thus forward use has factor one and transpose "
        "use has the target/source aspect ratio. Distinct matrix-orientation classes or "
        "output channels have zero covariance. Arbitrary reuse and singular input Grams are "
        "allowed. inputCov includes the instruction scales sigma in its scalar input tests."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D),
  Programs.GenX.JointPL S.φ → Programs.GenX.JointPL S.ψ → Programs.GenX.MomentFree S.φ →
  ∀ {K : ℕ} (k l : Fin K) (a c : Fin D),
    a.val < S.blocks.outD k → c.val < S.blocks.outD l →
    (∫ ξ, Blocks.CDC.blockHat S k a ξ * Blocks.CDC.blockHat S l c ξ
      ∂Programs.stdPi (K * (D * D))) =
      if Programs.cls S.mat S.tr k = Programs.cls S.mat S.tr l ∧ a = c then
        ((S.size (S.inputClass k) : ℝ) / S.size (S.source (S.mat k))) *
          Blocks.CDC.inputCov S k l k.isLt.le l.isLt.le else 0
""",
)

CDC_CHANNEL_WITNESS = Claim(
    name="cdc_channel_witness",
    used_by="Nondegenerate four-channel factorization and forward/transpose covariance witnesses.",
    statement=(
        "In the four-channel class of the m -> 4*m Gaussian expansion, the four squared "
        "forward coordinates each have mean one and second moment three, hence are not "
        "almost-everywhere constant. Their product expectation in the limit is one. A four-to-one "
        "transpose on ones has Gaussian variance four; the forward use has variance one. "
        "All regularity and rank requirements are discharged."
    ),
    terms=(),
    lean_identity="""
(∀ (b : Fin 4) (c : ℝ),
  ¬ (Blocks.CDC.fourFactor b =ᵐ[Programs.stdPi 16] fun _ => c)) ∧
Blocks.blockLimit Blocks.CDC.fourExpansion.blocks 1
  (Blocks.CDC.classProductTest Blocks.CDC.fourExpansion true (fun _ => Blocks.CDC.forwardSquare)) = 1 ∧
(∀ a : Fin 4, (∫ ξ, Blocks.CDC.blockHat (Blocks.CDC.constantUse false) (0 : Fin 1) a ξ *
  Blocks.CDC.blockHat (Blocks.CDC.constantUse false) (0 : Fin 1) a ξ ∂Programs.stdPi 16) = 1) ∧
(∫ ξ, Blocks.CDC.blockHat (Blocks.CDC.constantUse true) (0 : Fin 1) (0 : Fin 4) ξ *
  Blocks.CDC.blockHat (Blocks.CDC.constantUse true) (0 : Fin 1) (0 : Fin 4) ξ ∂Programs.stdPi 16) = 4
""",
)

CLAIMS = (RECTANGULAR_MASTER_UNIV, RECTANGULAR_RELU_MLP, RECTANGULAR_TRANSPOSE_LIMIT,
          RECTANGULAR_UNIV_WITNESS, STACKED_RELU_MLP, CDC_CLASS_MASTER, CDC_CHANNEL_FACTORIZATION,
          CDC_EXPANSION_WITNESS, CDC_CLASS_UNIVERSALITY, CDC_IID_LAW, CDC_GAUSSIAN_KERNEL,
          CDC_CHANNEL_WITNESS, CDC_MASTER_COMMENSURATE, CDC_ZDOT_IDENTIFICATION,
          CDC_PLUS_MASTER_COMMENSURATE)
EXTRA_THEOREMS = (
    "Blocks.RectMLP.executed", "Blocks.RectMLP.limit_energy", "Blocks.block_univ_expansion",
    "Blocks.RectangularTranspose.deviation_le",
    "Blocks.StackedMLP.flatten_broadcast", "Blocks.StackedMLP.transpose_broadcast",
    "Blocks.StackedMLP.up_law", "Blocks.StackedMLP.executed",
    "Blocks.CDC.bvars_permute", "Blocks.CDC.classRows_exchangeable",
    "Blocks.CDC.channelLimit_eq_stable", "Blocks.CDC.classLimit_of_channel_stable",
    "Blocks.CDC.classRows_master", "Blocks.CDC.classLimit_factorization",
    "Blocks.exchangeable_sampling_error", "Blocks.exchangeable_product_limit",
    "Blocks.CDC.classLimit_factorization_all", "Blocks.CDC.expansion_master_univ",
    "Blocks.CDC.classZ_iid", "Blocks.CDC.classZ_independent_stable",
    "Blocks.CDC.fourExpansion_gaussian", "Blocks.CDC.fourFactor_mean",
    "Blocks.CDC.fourFactor_secondMoment", "Blocks.CDC.blockHat_kernel_forward",
    "Blocks.CDC.blockHat_kernel_transpose",
    "Blocks.CDC.netsor_master_vardim_commensurate_univ",
    "Blocks.CDC.blockDot_eq_canonicalDot", "Blocks.CDC.canonicalDot_mem_selectedSpan",
    "Blocks.CDC.hasGaussianLaw_blockHat", "Blocks.CDC.integral_blockHat",
    "Blocks.CDC.square_hat_covariance", "Blocks.CDC.square_canonicalDot_normal",
    "Blocks.CDC.netsor_master_square_of_vardim",
    "Blocks.CDC.netsor_plus_master_square_of_vardim",
    "Blocks.CDC.blockZ_frozen", "Blocks.CDC.limitMoment_eq_classLimit",
    "Blocks.CDC.limitMoment_eq_frozen_canonical",
    "Blocks.CDC.blockDot_normal_original",
    "Programs.FiniteTypes.lln_param_types", "Programs.FiniteTypes.resample_law",
    "Programs.FiniteTypes.linear_crop", "Programs.FiniteTypes.linearT_crop",
    "Programs.FiniteTypes.crop_weights_law", "Programs.FiniteTypes.rectRun_eq_crop",
)

__all__ = claim_exports(globals())
