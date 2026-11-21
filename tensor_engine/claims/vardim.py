"""Checked CDC limits, profile rates and counterexamples for variable dimensions.

No rule computes from these claims. The graph regressions compare the executed engine and
its TP calculator with the proved dense-network limits; particle conditioning is numerical.
"""
from .core import Claim, claim_exports
from .vardim_recursion import real_ratio_limit

AREA = "Vardim"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.Blocks.RectangularTranspose",
    "TensorEngine.Proofs.Blocks.CDCIID",
    "TensorEngine.Proofs.Blocks.CDCWitness",
    "TensorEngine.Proofs.Blocks.CDCRecursionWitness",
    "TensorEngine.Proofs.Blocks.CDCNonlinearWitness",
    "TensorEngine.Proofs.Blocks.CDCBackpropStacked",
    "TensorEngine.Proofs.VardimPL.PlusWitness",
    "TensorEngine.Proofs.Blocks.CDCFrozen",
    "TensorEngine.Proofs.Blocks.CDCMomentWitness",
    "TensorEngine.Proofs.VardimRate.BalancedProfile",
    "TensorEngine.Proofs.VardimRate.Defs",
    "TensorEngine.Proofs.VardimRate.Initial",
    "TensorEngine.Proofs.VardimRate.SlowMin",
    "TensorEngine.Proofs.VardimRate.Unbalanced",
    "TensorEngine.Proofs.VardimEpsFree.NormWitness",
    "TensorEngine.Proofs.VardimEpsFree.RatioBox",
)
AXIOM_IMPORTS = (
    "TensorEngine.Proofs.Blocks.CDCMasterSquare",
    "TensorEngine.Proofs.Blocks.CDCRecursionAdjoint",
    "TensorEngine.Proofs.Blocks.CDCZdotOriginal",
)
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology", "scoped NNReal ENNReal")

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

RECTANGULAR_RELU_BACKPROP = Claim(
    name="rectangular_relu_backprop",
    used_by="tests/test_claims_vardim.py: rectangular ReLU graph cotangent and GrownMatrix.gauss.rho.",
    statement=(
        "The typed CDC m -> d*m -> m ReLU MLP with independent Gaussian matrices A and B "
        "computes A*1, then B*ReLU(A*1), then reuses B "
        "transposed on the output cotangent 1. Its executed forward energy tends to 1/2 and "
        "its hidden cotangent energy tends to 1/d, both by netsor_master_vardim_commensurate. "
        "All matrices retain their "
        "original fan-in normalization. At d=4 this energy is 1/4: the stored up/down "
        "out/in ratios are 4 and 1/4, matching GrownMatrix.gauss.rho. Exact forward/backward "
        "execution and the directional derivative of loss=sum(output) with respect to the "
        "ReLU output are proved. This is the down-projection backward pass at initialization."
    ),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (hd : 0 < d),
  Programs.CvP (fun m => Blocks.denseLaw (Blocks.CDC.Backprop.spec d hd).blocks m)
    (fun m W => Ops.meanSquare (m * 1) (Blocks.CDC.Backprop.forward d hd m W)) (1 / 2 : ℝ) ∧
  Programs.CvP (fun m => Blocks.denseLaw (Blocks.CDC.Backprop.spec d hd).blocks m)
    (fun m W => Ops.meanSquare (m * d) (Blocks.CDC.Backprop.backward d hd m W)) (1 / (d : ℝ))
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

STACKED_RELU_BACKPROP = Claim(
    name="stacked_relu_backprop",
    used_by="tests/test_claims_vardim.py: growing broadcast head stacks in GraphModel and LimitModel.",
    statement=(
        "With m heads of fixed dimension dh>0, each head applies its independent dh by m "
        "Gaussian matrix to the same all-ones input with factor 1/sqrt(m), followed by ReLU. "
        "Merge the heads and apply an independent m by (m*dh) Gaussian down projection with "
        "factor 1/sqrt(m*dh). Reuse this down projection transposed on the output cotangent 1. "
        "Forward energy converges to 1/2 and merged head cotangent energy to 1/dh by "
        "the new CDC master theorem, transferred through exact headwise/dense execution identities. "
        "This is the down-projection backward pass of a broadcast stack, not attention backprop."
    ),
    terms=(),
    lean_identity="""
∀ (dh : ℕ) (hdh : 0 < dh),
  Programs.CvP (fun m => Blocks.denseLaw (Blocks.CDC.Backprop.spec dh hdh).blocks m)
    (fun m W => Ops.meanSquare (m * 1)
      (Blocks.CDC.Backprop.Stacked.forward dh hdh m W)) (1 / 2 : ℝ) ∧
  Programs.CvP (fun m => Blocks.denseLaw (Blocks.CDC.Backprop.spec dh hdh).blocks m)
    (fun m W => Ops.meanSquare (m * dh)
      (Blocks.flatIn m dh (Blocks.CDC.Backprop.Stacked.backward dh hdh m W))) (1 / (dh : ℝ))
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
        "For every fixed positive integer d, the Boolean-class Gaussian CDC expansion program "
        "(class widths m and d*m) has canonicalDot=d pointwise, computed directly from its "
        "one-term canonical adjoint regression, with original input X=1. Centering the Gaussian "
        "hat gives canonical mean d, and netsor_master_vardim_commensurate gives the actual "
        "transposed class-average limit d. No old expansion block-limit theorem is used."
    ),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (hd : 0 < d),
  (∀ ξ : Fin (2 * (d * d)) → ℝ,
    (Blocks.CDC.canonicalDot (Blocks.CDC.expansion d hd)
      (Blocks.CDC.blockPL_of_jointPL (Blocks.CDC.expansion_jointPL d hd).1
        (Blocks.CDC.expansion_jointPL d hd).2) (1 : Fin 2) :
      (Fin (2 * (d * d)) → ℝ) → ℝ) ξ = (d : ℝ)) ∧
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
        "empirical average converges in probability to its test expectation under canonicalClassRow. This is the "
        "actual embedded limit identified as centered Gaussian hats plus the aspect-ratio-scaled "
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

CDC_MOMENT_FEEDBACK_WITNESS = Claim(
    name="cdc_moment_feedback_witness",
    used_by="Non-moment-free witness for the rank-stable CDC NETSOR-plus theorem.",
    statement=(
        "A rectangular program with three independent Gaussian matrices feeds the first hidden empirical mean-square "
        "mu into a later input (1+mu)*u using the independent second hidden vector u. "
        "The original scalar map is not MomentFree; its original "
        "embedded RankStableG is discharged from distinct single-use matrices. Already at width "
        "one, the empirical moment is not almost surely constant and no deterministic multiplier "
        "can replace the feedback. netsor_plus_master_vardim_commensurate proves final output energy "
        "tends to 4, with limiting mean zero. No limiting moment or convergence is a hypothesis."
    ),
    terms=(),
    lean_identity="""
let S := Blocks.CDC.MomentWitness.spec
¬ Programs.GenX.MomentFree S.φ ∧
Programs.GenX.RankStableG (Blocks.eMat S.blocks) (Blocks.eTr S.blocks) (Blocks.eσ S.blocks)
  (Blocks.eφ S.blocks) (Blocks.eψ S.blocks) (3 * (2 * 2)) ∧
(∀ c : ℝ, ¬ (fun W => Blocks.bmom S.blocks 1 (Blocks.bvars S.blocks 1 W 2) 1)
  =ᵐ[Blocks.denseLaw S.blocks 1] (fun _ => c)) ∧
(∀ c : ℝ, ¬ (fun W => Blocks.binp S.blocks 1 (Blocks.bvars S.blocks 1 W 2) 0 0)
  =ᵐ[Blocks.denseLaw S.blocks 1] (fun W => c * Blocks.bvars S.blocks 1 W 2 0 1 0)) ∧
Programs.CvP (fun m => (Blocks.denseLaw S.blocks m).map (Blocks.CDC.classRows S m 3 false))
  (fun m x => (∑ q : Fin (m * S.size false), x q 2 ^ 2) / (m * S.size false : ℕ)) 4
""",
)

CDC_SILU_UNIVERSALITY_WITNESS = Claim(
    name="cdc_silu_universality_witness",
    used_by="Nonlinear PolySmooth witness for the commensurate iid universality theorem.",
    statement=(
        "The executed rectangular network U^T SiLU(U*1/sqrt(m))/sqrt(m), U of shape d*m by m "
        "with independent Rademacher entries, has input-class empirical mean tending to d/2. "
        "The proof invokes netsor_master_vardim_commensurate_univ with every regularity and "
        "entry-moment hypothesis discharged. The activation is the shipped Ops.silu, proved "
        "PolySmooth and not affine; the entry law is proved different from Gaussian. The "
        "limit is positive for d>0 (2 at d=4)."
    ),
    terms=(),
    lean_identity="""
(¬ ∃ a b : ℝ, ∀ x : ℝ, Ops.silu x = a * x + b) ∧
Programs.Univ.rademacher ≠ ProbabilityTheory.gaussianReal 0 1 ∧
(∀ (d : ℕ) (hd : 0 < d),
  Programs.CvP (fun m => (Blocks.denseIidLaw (Blocks.CDC.siluExpansion d hd).blocks
    Programs.Univ.rademacher m).map (Blocks.CDC.classRows (Blocks.CDC.siluExpansion d hd) m 2 false))
    (fun m x => (∑ q : Fin (m * (Blocks.CDC.siluExpansion d hd).size false), x q 1) /
      (m * (Blocks.CDC.siluExpansion d hd).size false : ℕ)) ((d : ℝ) / 2))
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
        "parts of the actual embedded limit are jointly Gaussian and centered, with input "
        "Gram kernel E[XY] under the same canonicalClassRow law as the master theorem, multiplied by "
        "size(inputClass)/size(matrixSource). Thus forward use has factor one and transpose "
        "use has the target/source aspect ratio. Distinct matrix-orientation classes or "
        "output channels have zero covariance. Arbitrary reuse and singular input Grams are "
        "allowed. The scalar input tests include the instruction scales sigma."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D)
  (hφ : Programs.GenX.JointPL S.φ) (hψ : Programs.GenX.JointPL S.ψ),
  Programs.GenX.MomentFree S.φ → ∀ K,
  ProbabilityTheory.HasGaussianLaw
    (fun ξ (q : Fin K × Fin D) => Blocks.CDC.blockHat S q.1 q.2 ξ)
    (Programs.stdPi (K * (D * D))) ∧
  (∀ (k : Fin K) (a : Fin D),
    (∫ ξ, Blocks.CDC.blockHat S k a ξ ∂Programs.stdPi (K * (D * D))) = 0) ∧
  (∀ (k l : Fin K) (a c : Fin D),
    a.val < S.blocks.outD k → c.val < S.blocks.outD l →
    (∫ ξ, Blocks.CDC.blockHat S k a ξ * Blocks.CDC.blockHat S l c ξ
      ∂Programs.stdPi (K * (D * D))) =
      if Programs.cls S.mat S.tr k = Programs.cls S.mat S.tr l ∧ a = c then
        ((S.size (S.inputClass k) : ℝ) / S.size (S.source (S.mat k))) *
          (∫ ξ, Blocks.CDC.inputTest S k k.isLt.le
              (Blocks.CDC.canonicalClassRow S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K (S.inputClass k) ξ) *
            Blocks.CDC.inputTest S l l.isLt.le
              (Blocks.CDC.canonicalClassRow S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K (S.inputClass k) ξ)
            ∂Programs.stdPi (K * (D * D))) else 0)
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

CDC_MASTER_REAL_RATIOS = Claim(
    name="cdc_master_real_ratios",
    used_by=("tp/program.py LimitModel's VarDim limit from base sizes (GaussianMatrix rho = n_out / n_in, so t_B "
             "and gamma_B): its hat variances t_B E[X^2], Gram entries E[x x'] and the energies tp/series.py "
             "reads as RMS, checked at one three-instruction program at rho = (sqrt 2, 1) (float 1/sqrt 2) and "
             "(1, 1) against the claim's evaluator on the tanh, energy and cross-moment tests, with a wrong-ratio "
             "control (tests/test_claims_vardim_real.py). No rule consumes this claim"),
    statement=(
        "For an engine CDC program (VardimReal.execute) whose first T inputs ignore the moments, with "
        "sigma_k*phi_k(0,.) l1-Lipschitz and the test psi pseudo-Lipschitz of degree 1 (|psi u - psi v| <= "
        "L (1 + |u|_inf + |v|_inf) |u - v|_inf, e.g. the energy x^2 and cross moments x_j x_l), every width sequence "
        "with n_c(m)/m -> rho_c > 0 has its "
        "class-c average of psi converge in probability to E psi(Z_rho) (VardimReal.Spec.realLimit): the real-ratio "
        "Z_VarDim recursion in which instruction k is a MatMul with hat covariance t_B E[X X'] within its oriented "
        "matrix class (t_B = rho_in / rho_source, where source is the original matrix's column class) and "
        "correction coefficients gamma_B^-1 C^+ b (gamma_B = rho_out / rho_in); initial vectors are constants "
        "(sigma_0 phi_0 of the empty history). NOT covered: products of history entries (gating, attention scores) "
        "and polynomial nonlinearities (not LipschitzProgram), pseudo-Lipschitz phi of degree >= 1 and tests of "
        "degree above 1 (netsor_master_vardim_real_pl), moment-dependent inputs (cdc_plus_master_real_ratios)."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] (S : VardimReal.Spec C) (ρ : C → ℝ), (∀ c, 0 < ρ c) →
  ∀ {T : ℕ} {L Lψ : ℝ} (P : VardimReal.LipschitzProgram S T L),
  ∀ (c : C) (ψ : (Fin T → ℝ) → ℝ), Limits.PseudoLipschitz ψ Lψ 1 →
  ∀ n : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) →
    Programs.CvP (fun m => VardimReal.law S (n m))
      (fun m W => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ) (S.realLimit ρ c ψ)
""",
    evaluator=real_ratio_limit,
)

CDC_PLUS_MASTER_REAL_RATIOS = Claim(
    name="cdc_plus_master_real_ratios",
    used_by=("No rule consumes this claim; it extends cdc_master_real_ratios and netsor_master_vardim_real_pl to "
             "scalar moment feedback (normalisation statistics read back by the nonlinearities)."),
    statement=(
        "P71 Theorem 1 (real-ratio convergence) on the shipped evaluator. For an engine CDC program "
        "(VardimReal.execute) with no external inputs (initial vectors are constants), causal scalar moments "
        "(moment b, VardimReal.outMoment, averages psi_b(moments < b, history < b) over its class; input k reads "
        "moments < k), inputs sigma_k*phi_k and moment maps psi_b jointly pseudo-Lipschitz of any degree p in "
        "(moments, history row) (VardimReal.FeedbackPLProgram, sup norm on R^(k+k); arbitrary matrix reuse and "
        "transposes), a test psi pseudo-Lipschitz of any degree and widths n_c(m)/m -> rho_c > 0: the class average "
        "of psi converges to E psi(Z_rho) of the program frozen at deterministic scalars alpha "
        "(VardimReal.Spec.freeze, Spec.alpha: alpha_b is the real-ratio limit of psi_b(alpha_<b; .) under the "
        "program frozen below b), and "
        "every scalar mu_b converges to alpha_b, in probability and in every L^r (r >= 1 natural; the r-th absolute "
        "deviations are eventually integrable). No rank hypothesis. The l1 feedback class VardimReal.FeedbackProgram "
        "(inputs l1-Lipschitz in the history with constant L (1 + |mu|_1 + |mu'|_1), moment maps jointly degree-1 "
        "pseudo-Lipschitz) is in it with degree 1 and constant 2 L T (1 + 2T) (FeedbackProgram.toPL), so its proved "
        "members apply: (1 + mu_a) u_j, RMSNorm u_j g(mu_b) and LayerNorm (u_j - mu_a) g(mu_b) for g bounded and "
        "Lipschitz (g = 1 / sqrt(max x 0 + eps), eps > 0), moments u_j^2, (u_j - mu_a)^2 and sum_j u_j^2. Proof: the "
        "executed and frozen programs, on the same weights, agree asymptotically (executed_frozen_gap, P71 Prop 12); "
        "the frozen program is moment free and pseudo-Lipschitz (FeedbackPLProgram.freeze_pl), so "
        "netsor_master_vardim_real_pl gives its limit; L^r from the width-uniform moments of "
        "uniform_moments_feedback. Witness: cdc_plus_real_ratio_witness. For locally pseudo-Lipschitz feedback, "
        "including ε-free normalisation with positive limiting denominators, local_feedback_master_real_ratios "
        "gives convergence in probability at a fixed ratio. The P72 claims below give moment-free rates and "
        "almost-sure convergence. Initial arrays and almost-sure convergence with feedback remain open."
    ),
    terms=(),
    lean_identity="""
(∀ {C : Type} [DecidableEq C] [Fintype C] (S : VardimReal.Spec C) {T : ℕ} {L : ℝ} {p : ℕ},
  VardimReal.FeedbackPLProgram S T L p → ∀ (ρ : C → ℝ), (∀ c, 0 < ρ c) →
  ∀ (c : C) (ψ : (Fin T → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ}, Limits.PseudoLipschitz ψ Lψ pψ →
  ∀ n : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) →
    Programs.CvP (fun m => VardimReal.law S (n m))
      (fun m W => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ)
      ((S.freeze (S.alpha ρ)).realLimit ρ c ψ) ∧
    (∀ b < T, Programs.CvP (fun m => VardimReal.law S (n m)) (fun m W => VardimReal.outMoment S (n m) W b)
      (S.alpha ρ b)) ∧
    ∀ r : ℕ, 1 ≤ r →
      ((∀ᶠ m in atTop, Integrable (fun W => |VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ -
          (S.freeze (S.alpha ρ)).realLimit ρ c ψ| ^ r) (VardimReal.law S (n m))) ∧
        Tendsto (fun m => ∫ W, |VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ -
          (S.freeze (S.alpha ρ)).realLimit ρ c ψ| ^ r ∂VardimReal.law S (n m)) atTop (𝓝 0)) ∧
      ∀ b < T, (∀ᶠ m in atTop, Integrable (fun W => |VardimReal.outMoment S (n m) W b - S.alpha ρ b| ^ r)
          (VardimReal.law S (n m))) ∧
        Tendsto (fun m => ∫ W, |VardimReal.outMoment S (n m) W b - S.alpha ρ b| ^ r ∂VardimReal.law S (n m))
          atTop (𝓝 0)) ∧
(∀ {C : Type} (S : VardimReal.Spec C) {T : ℕ} {L : ℝ}, VardimReal.FeedbackProgram S T L →
  VardimReal.FeedbackPLProgram S T (2 * L * T * (1 + 2 * T)) 1)
""",
)

CDC_PLUS_REAL_RATIO_WITNESS = Claim(
    name="cdc_plus_real_ratio_witness",
    used_by="Nondegenerate witness for cdc_plus_master_real_ratios; no rule consumes it.",
    statement=(
        "cdc_plus_master_real_ratios applies with genuine moment feedback of degree 3 at two different real ratios. "
        "VardimReal.feedbackSpec (two classes, two matrices A, B: A tanh 1 twice, moment 1 = class-true mean fourth "
        "power of u_0, input 2 = moment 1 alone, fed through a fresh transposed B) is jointly pseudo-Lipschitz of "
        "degree 3 and of no degree <= 2 (its moment map u_0^4), and its input 2 changes with the moment it reads. At "
        "every positive ratio vector (rho_false, rho_true) moment 1 converges in probability to 3 tanh^4 1, the "
        "class-false energy of Z_2 to 9 (rho_true / rho_false) tanh^8 1, and its fourth moment (a degree-3 test) to "
        "243 (rho_true / rho_false)^2 tanh^16 1 in every L^r. At (sqrt 2, 1) (VardimReal.tanhRatio) and (1, 1) the "
        "energy limits 9 tanh^8 1 / sqrt 2 and 9 tanh^8 1 are positive and differ."
    ),
    terms=(),
    lean_identity="""
(∃ L : ℝ, VardimReal.FeedbackPLProgram VardimReal.feedbackSpec 3 L 3) ∧
(¬ ∃ L : ℝ, VardimReal.FeedbackPLProgram VardimReal.feedbackSpec 3 L 2) ∧
VardimReal.feedbackSpec.φ 2 (fun _ => 0) 0 ≠ VardimReal.feedbackSpec.φ 2 (fun _ => 1) 0 ∧
(∀ (ρ : Bool → ℝ), (∀ c, 0 < ρ c) → ∀ n : ℕ → Bool → ℕ,
  (∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) →
  Programs.CvP (fun m => VardimReal.law VardimReal.feedbackSpec (n m))
    (fun m W => VardimReal.outMoment VardimReal.feedbackSpec (n m) W 1) (3 * Real.tanh 1 ^ 4) ∧
  Programs.CvP (fun m => VardimReal.law VardimReal.feedbackSpec (n m))
    (fun m W => VardimReal.empiricalAverage VardimReal.feedbackSpec (n m)
      (VardimReal.execute VardimReal.feedbackSpec (n m) W 3) false fun u => u 2 ^ 2)
    (9 * (ρ true / ρ false) * Real.tanh 1 ^ 8) ∧
  ∀ r : ℕ, 1 ≤ r → Tendsto (fun m => ∫ W, |VardimReal.empiricalAverage VardimReal.feedbackSpec (n m)
    (VardimReal.execute VardimReal.feedbackSpec (n m) W 3) false (fun u => u 2 ^ 4) -
      243 * (ρ true / ρ false) ^ 2 * Real.tanh 1 ^ 16| ^ r ∂VardimReal.law VardimReal.feedbackSpec (n m))
    atTop (𝓝 0)) ∧
0 < 9 * (VardimReal.tanhRatio true / VardimReal.tanhRatio false) * Real.tanh 1 ^ 8 ∧
9 * (VardimReal.tanhRatio true / VardimReal.tanhRatio false) * Real.tanh 1 ^ 8 ≠ 9 * ((1 : ℝ) / 1) * Real.tanh 1 ^ 8
""",
)

VARDIM_FORWARD_RATE = Claim(
    name="vardim_forward_rate",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Theorem 1(2), the pseudo-Lipschitz case of TP1 [L:3771] on the rectangular evaluator. For a fixed "
        "moment-free program with constant initial vectors, forward matrix uses (reuse allowed), and "
        "pseudo-Lipschitz scaled input maps and a same-class test of arbitrary finite degree, deviations of the executed "
        "class average from the ratio-independent limit have probability at most K times the inverse minimum "
        "width to order s, uniformly over all positive profiles for each tolerance and natural s. The full "
        "controlled class and transposed uses are outside this claim."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (P : VardimReal.PLProgram S T L p) (hf : S.Forward T) (c : C)
  (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ε : ℝ) (hε : 0 < ε) (s : ℕ),
  ∃ K : ℝ≥0, ∀ n : C → ℕ, (∀ b, 0 < n b) →
    VardimReal.law S n {W | ε ≤ |VardimReal.empiricalAverage S n (VardimReal.execute S n W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|} ≤ (K : ℝ≥0∞) * ((VardimReal.minDim n : ℝ≥0∞)⁻¹) ^ s
""",
)

VARDIM_COMPLETE_OF_SUMMABLE = Claim(
    name="vardim_complete_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Theorem 1(3) for moment-free forward programs with constant initial vectors and pseudo-Lipschitz "
        "inputs and same-class tests of any finite degree. Along any positive width schedule with a summable "
        "inverse power of the minimum width, the marginal deviation probabilities from the ratio-independent "
        "limit are summable for every positive tolerance. Schedules with minimum width merely tending to infinity "
        "need more than this theorem provides."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (P : VardimReal.PLProgram S T L p) (hf : S.Forward T) (c : C)
  (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (n : ℕ → C → ℕ) (hn : ∀ m b, 0 < n m b) {s : ℕ}
  (hs : (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) (ε : ℝ) (hε : 0 < ε),
  (∑' m, VardimReal.law S (n m) {W | ε ≤
    |VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|}) ≠ ∞
""",
)

VARDIM_AS_OF_SUMMABLE = Claim(
    name="vardim_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Theorem 1(3), correcting the almost-sure claim in TP1 [L:3771, L:3811] for the pseudo-Lipschitz "
        "class. The executed same-class average of a moment-free forward program with constant initial vectors "
        "converges almost surely to its ratio-independent limit under every coupling of the Gaussian matrix "
        "marginals if the positive width schedule has a summable inverse power of its minimum width. Both input "
        "maps and the test can have any finite pseudo-Lipschitz degree. The shared-innovation result on the full "
        "profile lattice is outside this claim."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (P : VardimReal.PLProgram S T L p) (hf : S.Forward T) (c : C)
  (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (n : ℕ → C → ℕ) (hn : ∀ m b, 0 < n m b) {s : ℕ}
  (hs : (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
  {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ)
  (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = VardimReal.law S (n m)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) (W m ω) T) c ψ)
    atTop (𝓝 (S.realLimit (fun _ => 1) c ψ))
""",
)

VARDIM_AS_BALANCED_PROFILES = Claim(
    name="vardim_as_balanced_profiles",
    used_by="No rule consumes this claim",
    statement=(
        "The forward case of P72 Proposition 19. With one Gaussian matrix draw per profile in a fixed balanced "
        "box and any coupling of those draws, the executed class average converges almost surely and uniformly "
        "as the minimum width grows to its ratio-independent limit. The moment-free program has constant initial "
        "vectors and pseudo-Lipschitz inputs and same-class test of any finite degree. This covers forward uses only."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (P : VardimReal.PLProgram S T L p) (hf : S.Forward T) (c : C)
  (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (R : ℝ) (hR : 1 ≤ R)
  {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
  (W : ∀ n : {n : C → ℕ // VardimReal.Balanced n R (VardimReal.minDim n)}, Ω → VardimReal.WIdx S n.val → ℝ)
  (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, μ.map (W n) = VardimReal.law S n.val),
  ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ N : ℕ,
    ∀ n : {n : C → ℕ // VardimReal.Balanced n R (VardimReal.minDim n)}, N ≤ VardimReal.minDim n.val →
      |VardimReal.empiricalAverage S n.val (VardimReal.execute S n.val (W n ω) T) c ψ -
        S.realLimit (fun _ => 1) c ψ| < ε
""",
)

VARDIM_GAUSSIAN_FORWARD_RATE = Claim(
    name="vardim_gaussian_forward_rate",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Theorem 1(2) with Gaussian initial rows, by the exact encoding in repair R2. The native joint law "
        "has independent rows and classes with fixed within-class Gaussian means and covariances, independent of "
        "the program matrices. For a moment-free forward program with pseudo-Lipschitz scaled input maps and a "
        "same-class test of any finite degree, including tests of the initial vectors, deviations from the encoded "
        "ratio-independent limit have a rate of every polynomial order in the minimum width, uniform over all "
        "positive profiles. The input law is specific to Gaussian rows."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (I : VardimReal.GaussianInputs C) (S : VardimReal.Spec C)
  (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) [Fintype C] [Nonempty C] {T : ℕ} (hf : S.Forward T)
  (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
  (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ}
  (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ε : ℝ) (hε : 0 < ε) (s : ℕ),
  VardimReal.ProfileBound s fun n => I.inputLaw S n
    {q | ε ≤ |I.inputAverage S φ n c ψ q - (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)|}
""",
)

VARDIM_GAUSSIAN_AS_OF_SUMMABLE = Claim(
    name="vardim_gaussian_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Theorem 1(3) with Gaussian initial rows, by repair R2. For a moment-free forward program with "
        "pseudo-Lipschitz input maps and same-class test of any finite degree, the executed average, which may "
        "test the initial vectors, converges almost surely to the ratio-independent encoded limit under every "
        "coupling of the native Gaussian inputs and weights along positive profiles with a summable inverse "
        "power of the minimum width. Independence between initial rows and matrices is required within each profile."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (I : VardimReal.GaussianInputs C) (S : VardimReal.Spec C)
  (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) [Fintype C] [Nonempty C] {T : ℕ} (hf : S.Forward T)
  (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
  (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (n : ℕ → C → ℕ) (hn : ∀ m b, 0 < n m b) {s : ℕ}
  (hs : (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
  {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (q : ∀ m, Ω → I.Rows (n m) × (VardimReal.WIdx S (n m) → ℝ))
  (hq : ∀ m, Measurable (q m)) (hlaw : ∀ m, μ.map (q m) = I.inputLaw S (n m)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => I.inputAverage S φ (n m) c ψ (q m ω)) atTop
    (𝓝 ((I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)))
""",
)

VARDIM_BALANCED_RATE = Claim(
    name="vardim_balanced_rate",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Theorem 1(1) with repair R1, for the moment-free pseudo-Lipschitz specialization of TP3 [A:356-364] "
        "with constant initial vectors. Matrix reuse and transposes are allowed, with each matrix scaled by its "
        "original fan-in. For any fixed balanced box, tolerance, and polynomial order s, deviations of the "
        "executed same-class average from the expectation at the current normalized widths have probability "
        "at most K times the inverse minimum width to order s. The bound is uniform over the box and K is "
        "existential. The claim requires pseudo-Lipschitz inputs and tests of finite degree and covers no "
        "unbalanced transpose schedule or moment feedback."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}
  (P : VardimReal.PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (hR : 1 ≤ R) (c : C) {ε : ℝ} (hε : 0 < ε) (s : ℕ),
  ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ,
    (∀ a b, (n a : ℝ) ≤ R * n b) → 1 ≤ VardimReal.minDim n →
    VardimReal.law S n {W | ε ≤
      |VardimRate.executedAverage S n c ψ W - S.realLimit (VardimRate.minimumRatios n) c ψ|} ≤
      ENNReal.ofReal (K * (VardimReal.minDim n : ℝ) ^ (-(s : ℤ)))
""",
)

VARDIM_BALANCED_COMPLETE = Claim(
    name="vardim_balanced_complete",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Theorem 1(3) on a fixed balanced box for moment-free programs with constant initial vectors, "
        "arbitrary matrix reuse and transposes, and pseudo-Lipschitz inputs and same-class test of any finite "
        "degree. If an inverse power of the positive minimum widths is summable, then at every positive "
        "tolerance the marginal probabilities of deviations from the moving real-ratio expectation are "
        "summable. The conclusion tracks the current profile, allowing ratios that do not converge within "
        "the box."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}
  (P : VardimReal.PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hN : ∀ m, 0 < VardimReal.minDim (n m))
  (hbox : ∀ m a b, (n m a : ℝ) ≤ R * n m b) {s : ℕ}
  (hs : Summable fun m => (VardimReal.minDim (n m) : ℝ) ^ (-(s : ℤ))) {ε : ℝ} (hε : 0 < ε),
  (∑' m, VardimReal.law S (n m) {W | ε ≤ |VardimRate.executedAverage S (n m) c ψ W -
    S.realLimit (VardimRate.minimumRatios (n m)) c ψ|}) ≠ ⊤
""",
)

VARDIM_BALANCED_AS_OF_SUMMABLE = Claim(
    name="vardim_balanced_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Theorem 1(3) gives almost-sure tracking under every coupling for moment-free programs with constant "
        "initial vectors, matrix reuse and transposes, and pseudo-Lipschitz inputs and same-class test of any "
        "finite degree. The positive profiles must stay in a fixed balanced box and have a summable inverse "
        "power of the minimum width. The executed average minus the expectation at the current normalized "
        "profile tends to zero, with no ratio limit required. The statement concerns a fixed test and does "
        "not allow arbitrarily unbalanced profiles."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}
  (P : VardimReal.PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (hR : 1 ≤ R) (c : C) (n : ℕ → C → ℕ) (hN : ∀ m, 0 < VardimReal.minDim (n m))
  (hbox : ∀ m a b, (n m a : ℝ) ≤ R * n m b) {s : ℕ}
  (hs : Summable fun m => (VardimReal.minDim (n m) : ℝ) ^ (-(s : ℤ)))
  {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ)
  (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = VardimReal.law S (n m)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => VardimRate.executedAverage S (n m) c ψ (W m ω) -
    S.realLimit (VardimRate.minimumRatios (n m)) c ψ) atTop (𝓝 0)
""",
)

VARDIM_SLOW_MIN_NOT_AS = Claim(
    name="vardim_slow_min_not_as",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Counterexample 18 refutes the minimum-width-only almost-sure assertion in TP1 [L:3811]. A single "
        "forward Gaussian multiplication of the all-ones input has zero limiting mean at every positive ratio. "
        "With m columns and floor(log m) rows for integer m starting at 3, the profiles are distinct and the "
        "minimum width tends to infinity, yet the empirical mean almost surely fails to converge to zero under "
        "the product coupling. The witness concerns almost-sure convergence under this specific coupling."
    ),
    terms=(),
    lean_identity="""
Function.Injective VardimRate.slowMinProfile ∧
  Tendsto (fun k => min (VardimRate.slowMinProfile k false) (VardimRate.slowMinProfile k true)) atTop atTop ∧
  (∀ ρ : Bool → ℝ, (∀ c, 0 < ρ c) → VardimReal.witnessSpec.realLimit (T := 1) ρ true (fun u => u 0) = 0) ∧
  (∀ᵐ ω ∂VardimRate.slowMinProduct,
    ¬ Tendsto (fun k => VardimRate.onesMatmulAverage false (VardimRate.slowMinProfile k) (ω k)) atTop (𝓝 0))
""",
)

VARDIM_UNBALANCED_TRANSPOSE_NOT_PROB = Claim(
    name="vardim_unbalanced_transpose_not_prob",
    used_by="No rule consumes this claim",
    statement=(
        "P72 Counterexample 21 shows why TP3 [A:311, A:356-364] needs ratio control for transposes. For a single "
        "transpose of an N²-by-N Gaussian matrix applied to the all-ones vector, with the original fan-in "
        "normalization, the executed output mean has the standard Gaussian law at every positive N. The predicted "
        "mean at the current profile is zero, so even convergence in probability to that prediction fails. The "
        "witness uses an aspect ratio that grows without bound."
    ),
    terms=(),
    lean_identity="""
(∀ N, 0 < N → MeasurePreserving (VardimRate.onesMatmulAverage true (VardimRate.unbalancedProfile N))
  (VardimReal.law (VardimRate.onesMatmulSpec true) (VardimRate.unbalancedProfile N))
  (ProbabilityTheory.gaussianReal 0 1) ∧ VardimRate.unbalancedPrediction N = 0) ∧
  ¬ Programs.CvP (fun k => VardimReal.law (VardimRate.onesMatmulSpec true) (VardimRate.unbalancedProfile (k + 1)))
    (fun k W => VardimRate.onesMatmulAverage true (VardimRate.unbalancedProfile (k + 1)) W -
      VardimRate.unbalancedPrediction (k + 1)) 0
""",
)

LOCALIZE_MOMENT_FEEDBACK = Claim(
    name="localize_moment_feedback",
    used_by="Ingredient of local_feedback_master_real_ratios. No rule consumes it",
    statement=(
        "P71 Proposition 13 for Gaussian CDC programs with measurable input and moment maps jointly "
        "pseudo-Lipschitz on a box around the limiting scalar prefix, uniformly over history rows. Projecting "
        "scalar reads onto that box gives globally jointly pseudo-Lipschitz feedback of the same degree. The "
        "executions and scalar moments through the specified horizon agree exactly on the same weights when "
        "the projected moments stay in the interior of the box. The exit probability tends to zero when the "
        "widths divided by a diverging reference width converge to the fixed positive ratios. The result gives no rate."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] {S : VardimReal.Spec C} {T : ℕ} {ρ : C → ℝ} {r L : ℝ} {p : ℕ}
    {ν : ℕ → ℕ} {n : ℕ → C → ℕ},
  VardimReal.LocalFeedbackPLProgram S T (S.alpha ρ) r L p →
  (∀ c, 0 < ρ c) → Tendsto ν atTop atTop →
  (∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) →
    let α := S.alpha ρ
    let Q := S.projectMoments α r
    VardimReal.FeedbackPLProgram Q T (VardimReal.projectedPLConst α T r L p) p ∧
      Tendsto (fun m => VardimReal.law S (n m) (VardimReal.staysInMomentBox Q T α r (n m))ᶜ) atTop (𝓝 0) ∧
      ∀ m W, W ∈ VardimReal.staysInMomentBox Q T α r (n m) →
        VardimReal.execute S (n m) W T = VardimReal.execute Q (n m) W T ∧
          ∀ b < T, VardimReal.outMoment S (n m) W b = VardimReal.outMoment Q (n m) W b
""",
)

LOCAL_FEEDBACK_MASTER_REAL_RATIOS = Claim(
    name="local_feedback_master_real_ratios",
    used_by="Fixed-ratio limit for locally pseudo-Lipschitz moment feedback. No rule consumes it",
    statement=(
        "P71 Theorem 2 for Gaussian CDC programs at a fixed positive real ratio vector (TP3 "
        "thm:PLNetsorT+MasterTheoremVarDim [A:366-379], setup:netsortVarDim [A:311]). If the measurable inputs "
        "and moment maps are jointly pseudo-Lipschitz near the limiting scalar prefix, uniformly in the history "
        "rows, then all scalar moments and all class averages of pseudo-Lipschitz tests of the stacked output and "
        "scaled nonlinear input rows converge in probability to the frozen-program limits. Every positive real "
        "empirical absolute power of either kind of row coordinate is tight along the sequence. There is no rank "
        "hypothesis. Almost-sure and L^r convergence are outside the claim, and identification of the frozen "
        "limit with TP3's defn:ZVarDim [A:321] for moment feedback remains open."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] {S : VardimReal.Spec C} {T : ℕ} {ρ : C → ℝ} {r L : ℝ} {p : ℕ}
    {ν : ℕ → ℕ} {n : ℕ → C → ℕ},
  VardimReal.LocalFeedbackPLProgram S T (S.alpha ρ) r L p →
  (∀ c, 0 < ρ c) → Tendsto ν atTop atTop →
  (∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) →
    VardimReal.FixedRatioFeedbackLimit S T ρ n
""",
)

RMS_NORM_LAYER_NORM_REAL_RATIOS = Claim(
    name="rms_norm_layer_norm_real_ratios",
    used_by="Nondegenerate witness for local_feedback_master_real_ratios. No rule consumes it",
    statement=(
        "P71 Corollary 14 witnessed by a two-class Gaussian program with h = Aᵀ1 and a second matrix applied to "
        "h, its centered version, its ε-free LayerNorm and its ε-free RMSNorm. At every positive real ratio "
        "vector the limiting centered variance and mean square of h both equal rho_true / rho_false > 0. In this "
        "program the two outputs obtained after normalizing h have empirical mean squares converging in "
        "probability to 1, and the whole program satisfies the fixed-ratio feedback limit. Zero limiting "
        "denominators and L^r convergence are outside the claim."
    ),
    terms=(),
    lean_identity="""
∀ (ρ : Bool → ℝ), (∀ c, 0 < ρ c) → ∀ {n : ℕ → Bool → ℕ} {ν : ℕ → ℕ},
  Tendsto ν atTop atTop → (∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) →
    VardimReal.normalizationSpec.alpha ρ 2 = ρ true / ρ false ∧
      VardimReal.normalizationSpec.alpha ρ 3 = ρ true / ρ false ∧
      Programs.CvP (fun m => VardimReal.law VardimReal.normalizationSpec (n m))
        (fun m W => VardimReal.empMoment VardimReal.normalizationSpec (n m) W 3 2) 1 ∧
      Programs.CvP (fun m => VardimReal.law VardimReal.normalizationSpec (n m))
        (fun m W => VardimReal.empMoment VardimReal.normalizationSpec (n m) W 4 2) 1 ∧
      VardimReal.FixedRatioFeedbackLimit VardimReal.normalizationSpec 5 ρ n
""",
)

UNIFORM_TIGHT_EMPIRICAL_ABS_POWER = Claim(
    name="uniform_tight_empirical_abs_power",
    used_by="Ratio-box tail bounds for locally pseudo-Lipschitz feedback. No rule consumes it",
    statement=(
        "P71 Proposition 17 for Gaussian CDC programs with a nonempty finite class set. If local joint "
        "pseudo-Lipschitz regularity holds at the limiting scalar prefix for every ratio vector in [1, R] with "
        "minimum coordinate 1, then each positive real empirical absolute power of an output or scaled nonlinear "
        "input has a tail threshold uniform over all positive balanced width profiles, including small widths. "
        "The local radii, constants and degrees may vary with the ratio. The conclusion is qualitative tightness, "
        "with expectation bounds outside its scope."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C) {T : ℕ} {R : ℝ},
  1 ≤ R →
  (∀ ρ : C → ℝ, (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) → (∃ c, ρ c = 1) →
    ∃ (r L : ℝ) (p : ℕ), VardimReal.LocalFeedbackPLProgram S T (S.alpha ρ) r L p) →
  ∀ {k : ℕ}, k < T → ∀ {q : ℝ}, 0 < q → ∀ {δ : ENNReal}, 0 < δ →
    ∃ B : ℝ, ∀ N : C → ℕ, VardimReal.Balanced N R (VardimReal.minClassWidth N) →
      VardimReal.law S N {W | B < VardimReal.empiricalAbsPower S N W k q} ≤ δ ∧
      VardimReal.law S N {W | B < VardimReal.empiricalInputAbsPower S N W k q} ≤ δ
""",
)

CLAIMS = (RECTANGULAR_MASTER_UNIV, RECTANGULAR_RELU_BACKPROP, RECTANGULAR_TRANSPOSE_LIMIT,
          RECTANGULAR_UNIV_WITNESS, STACKED_RELU_BACKPROP, CDC_CLASS_MASTER, CDC_CHANNEL_FACTORIZATION,
          CDC_EXPANSION_WITNESS, CDC_CLASS_UNIVERSALITY, CDC_IID_LAW, CDC_GAUSSIAN_KERNEL,
          CDC_CHANNEL_WITNESS, CDC_MASTER_COMMENSURATE, CDC_ZDOT_IDENTIFICATION,
          CDC_PLUS_MASTER_COMMENSURATE, CDC_MOMENT_FEEDBACK_WITNESS, CDC_SILU_UNIVERSALITY_WITNESS,
          CDC_MASTER_REAL_RATIOS, CDC_PLUS_MASTER_REAL_RATIOS,
          CDC_PLUS_REAL_RATIO_WITNESS, VARDIM_FORWARD_RATE, VARDIM_COMPLETE_OF_SUMMABLE, VARDIM_AS_OF_SUMMABLE,
          VARDIM_AS_BALANCED_PROFILES, VARDIM_GAUSSIAN_FORWARD_RATE, VARDIM_GAUSSIAN_AS_OF_SUMMABLE,
          VARDIM_BALANCED_RATE, VARDIM_BALANCED_COMPLETE, VARDIM_BALANCED_AS_OF_SUMMABLE, VARDIM_SLOW_MIN_NOT_AS,
          VARDIM_UNBALANCED_TRANSPOSE_NOT_PROB, LOCALIZE_MOMENT_FEEDBACK, LOCAL_FEEDBACK_MASTER_REAL_RATIOS,
          RMS_NORM_LAYER_NORM_REAL_RATIOS, UNIFORM_TIGHT_EMPIRICAL_ABS_POWER)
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
    "Blocks.CDC.inputCov_eq_canonical", "Blocks.CDC.blockHat_kernel_canonical",
    "Blocks.CDC.expansion_canonicalDot_eq_input", "Blocks.CDC.expansion_canonical_mean",
    "Blocks.CDC.four_expansion_canonicalDot",
    "Blocks.CDC.MomentWitness.final_input_reads_moment", "Blocks.CDC.MomentWitness.limit_feedback",
    "Blocks.CDC.MomentWitness.limit_mean",
    "Blocks.CDC.polySmooth_silu_coord", "Blocks.CDC.siluExpansion_polySmooth",
    "Blocks.CDC.siluExpansion_output", "Blocks.CDC.integral_silu_mul_gaussian",
    "Blocks.CDC.Backprop.executed_forward", "Blocks.CDC.Backprop.executed_backward",
    "Blocks.CDC.Backprop.backward_loss_derivative", "Blocks.CDC.Backprop.stored_aspect_ratios",
    "Blocks.CDC.Backprop.master_scaled", "Blocks.CDC.Backprop.master_four",
    "Blocks.CDC.Backprop.Stacked.forward_eq_dense", "Blocks.CDC.Backprop.Stacked.backward_eq_dense",
    "Blocks.CDC.Backprop.Stacked.up_law",
    "Blocks.CDC.class_adjoint_limit", "Blocks.CDC.class_adjoint_ratio",
    "VardimReal.execute_normalize", "VardimReal.execute_eq_natView", "VardimReal.classRows_eq_history",
    "VardimReal.rationalProfile_cvp", "VardimReal.rational_profiles_cvp_cauchy",
    "VardimReal.tanh_real_ratio_instance", "VardimReal.real_ratio_limit_exists",
    "VardimReal.netsor_master_vardim_real_energy", "VardimReal.netsor_master_vardim_real_cross",
    "VardimReal.pseudoLipschitz_mul_coord", "VardimReal.moment_feedback_real_ratio_instance",
    "VardimReal.MomentFeedback.toPL", "VardimReal.InputFeedback.momentFeedback",
    "VardimReal.InputFeedback.mono", "VardimReal.MomentFeedback.mono", "VardimReal.InputFeedback.const_mul",
    "VardimReal.inputFeedback_one_add_mul", "VardimReal.inputFeedback_mul_bounded", "VardimReal.inputFeedback_scale",
    "VardimReal.inputFeedback_centre_scale", "VardimReal.invSqrt_abs_le", "VardimReal.invSqrt_lipschitz",
    "VardimReal.momentFeedback_sq", "VardimReal.momentFeedback_coord_sq", "VardimReal.momentFeedback_centred_sq",
    "VardimReal.momentFeedback_sum_sq",
    "VardimReal.L2Tendsto.comp_pl",
    "VardimReal.Spec.profileLimit_eq_realLimit", "VardimReal.integral_canonicalClassRow_eq_realLimit",
    "VardimReal.Spec.realLimit_pl_continuousAt", "VardimReal.Spec.realLimit_smul", "VardimReal.Spec.stage_posSemidef",
    "VardimReal.Spec.coef_normal",
    "VardimReal.Identify.gaussian_covariance_solution", "VardimReal.Identify.normalEquations_L2",
    "VardimReal.Identify.psd_sqrt_coupling", "VardimReal.Identify.singular_gaussian_witness",
    "VardimReal.Identify.rank_change_witness", "VardimReal.tanh_real_ratio_limit", "VardimReal.tanhCross_pos",
)

__all__ = claim_exports(globals())
