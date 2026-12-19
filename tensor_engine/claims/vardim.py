"""Checked CDC limits, profile rates and counterexamples for variable dimensions.

No rule computes from these claims. The graph regressions compare the executed engine and
its TP calculator with the proved dense-network limits; particle conditioning is numerical.
"""
from .core import Claim, claim_exports
from .vardim_recursion import real_ratio_limit

AREA = "Vardim"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.BorelFeedback.VarDim.BoundarySwitch",
    "TensorEngine.Proofs.BorelFeedback.VarDim.SpikeAdmission",
    "TensorEngine.Proofs.BorelFeedback.VarDim.DecoderExecution",
    "TensorEngine.Proofs.BorelFeedback.VarDim.Refocusing",
    "TensorEngine.Proofs.BorelFeedback.VarDim.CompanionCore",
    "TensorEngine.Proofs.Blocks.CDCIID",
    "TensorEngine.Proofs.Blocks.CDCWitness",
    "TensorEngine.Proofs.Blocks.CDCRecursionWitness",
    "TensorEngine.Proofs.Blocks.CDCNonlinearWitness",
    "TensorEngine.Proofs.Blocks.CDCBackpropStacked",
    "TensorEngine.Proofs.Blocks.CDCFrozen",
    "TensorEngine.Proofs.Blocks.CDCMomentWitness",
    "TensorEngine.Proofs.VardimRate.SharedWitness",
    "TensorEngine.Proofs.VardimRate.SharedFeedback",
    "TensorEngine.Proofs.VardimRate.Unbalanced",
    "TensorEngine.Proofs.VardimEpsFree.NormWitness",
    "TensorEngine.Proofs.Programs.BPLikePlus.YangDerivative",
    "TensorEngine.Proofs.Programs.BPLikePlus.VarDimFeedbackWitness",
    "TensorEngine.Proofs.VardimRate.GaussianStepWitness",
)
AXIOM_IMPORTS = (
    "TensorEngine.Proofs.Blocks.CDCMasterSquare",
    "TensorEngine.Proofs.Blocks.CDCRecursionAdjoint",
    "TensorEngine.Proofs.Blocks.CDCZdotOriginal",
)
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology", "scoped NNReal ENNReal", "scoped Matrix")

RECTANGULAR_MASTER_UNIV = Claim(
    name="rectangular_master_univ",
    used_by="Validation of rectangular hidden-matrix initialization; no rule consumes this claim",
    statement=(
        "Dense block NETSOR-transpose programs with fixed integer block dimensions m*dO by m*dI, "
        "arbitrary matrix reuse and transposes, moment-free pseudo-Lipschitz input maps whose "
        "derivatives of every order have polynomial growth. For any fixed standardized iid entry "
        "law with every absolute moment finite, every pseudo-Lipschitz block statistic of every "
        "degree converges in probability to the existing Gaussian blockLimit. The evaluator is "
        "Blocks.bvars, built from Ops.linear/linearT with normalization 1/sqrt(m*dI) in both "
        "orientations. NOT covered: moment-dependent inputs, nonsmooth activations, arbitrary "
        "asymptotic dimension ratios. The Gaussian real-ratio ZVarDim identification with moment feedback "
        "is stated separately in cdc_plus_zdot_identification."
    ),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D) {μ : Measure ℝ}, Programs.Univ.Std μ →
  (∀ q : ℕ, Integrable (fun x => |x| ^ q) μ) →
  Blocks.BlockPL S → Blocks.BlockMomentFree S → Blocks.BlockPolySmooth S →
  ∀ (K : ℕ) (f : (Fin K → Fin D → ℝ) → ℝ),
    (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) →
    ∀ ε (hd_positive_tolerance : (0 : ℝ) < ε), Tendsto (fun m => Blocks.denseIidLaw S μ m
      {W | ε ≤ |(∑ j, f (Blocks.bvars S m W K j)) / m - Blocks.blockLimit S K f|}) atTop (𝓝 0)
""",
)

RECTANGULAR_RELU_BACKPROP = Claim(
    name="rectangular_relu_backprop",
    used_by="tests/test_claims_vardim.py: rectangular ReLU graph cotangent and GrownMatrix.gauss.rho",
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
∀ (d : ℕ) (hr_at_least_one_term : 0 < d),
  Programs.CvP (fun m => Blocks.denseLaw (Blocks.CDC.Backprop.spec d hr_at_least_one_term).blocks m)
    (fun m W => Ops.meanSquare (m * 1) (Blocks.CDC.Backprop.forward d hr_at_least_one_term m W)) (1 / 2 : ℝ) ∧
  Programs.CvP (fun m => Blocks.denseLaw (Blocks.CDC.Backprop.spec d hr_at_least_one_term).blocks m)
    (fun m W => Ops.meanSquare (m * d) (Blocks.CDC.Backprop.backward d hr_at_least_one_term m W)) (1 / (d : ℝ))
""",
)

RECTANGULAR_TRANSPOSE_LIMIT = Claim(
    name="rectangular_transpose_limit",
    used_by="Validation of the nonzero transpose correction for changing rectangular dimensions",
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
(∀ {n m : ℕ} (hr_at_least_one_term : 0 < n) (hr_at_least_one_term : 0 < m),
  (∫ W, (Blocks.RectangularTranspose.avg W - (n : ℝ) / m) ^ 2 ∂(Limits.weightLaw n m))
    = 2 * n / (m : ℝ) ^ 2) ∧
(∀ (n m : ℕ → ℕ) (hr_at_least_one_term : ∀ k, 0 < n k) (hr_at_least_one_term : ∀ k, 0 < m k),
  Tendsto m atTop atTop →
  ∀ {ρ : ℝ}, Tendsto (fun k => (n k : ℝ) / m k) atTop (𝓝 ρ) → ∀ ε (hd_positive_tolerance : (0 : ℝ) < ε),
  Tendsto (fun k => Limits.weightLaw (n k) (m k)
    {W | ε ≤ |Blocks.RectangularTranspose.avg W - ρ|}) atTop (𝓝 0))
""",
)

RECTANGULAR_UNIV_WITNESS = Claim(
    name="rectangular_univ_witness",
    used_by="Nondegenerate witness for rectangular_master_univ; no rule consumes this claim",
    statement=(
        "A dense (4*m) by m matrix with independent Rademacher entries, applied forward to "
        "the all-ones input and then transposed to its own output with common factor 1/sqrt(m), "
        "has output empirical mean converging in probability to 4. All hypotheses of "
        "rectangular_master_univ are discharged, including smoothness and every entry moment."
    ),
    terms=(),
    lean_identity="""
∀ ε (hd_positive_tolerance : (0 : ℝ) < ε), Tendsto (fun m => Blocks.denseIidLaw (Blocks.expSpec 4 (by decide)) Programs.Univ.rademacher m
  {W | ε ≤ |(∑ j, Blocks.expTest 4 (by decide)
    (Blocks.bvars (Blocks.expSpec 4 (by decide)) m W 2 j)) / m - 4|}) atTop (𝓝 0)
""",
)

STACKED_RELU_BACKPROP = Claim(
    name="stacked_relu_backprop",
    used_by="tests/test_claims_vardim.py: growing broadcast head stacks in GraphModel and LimitModel",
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
∀ (dh : ℕ) (hr_at_least_one_term : 0 < dh),
  Programs.CvP (fun m => Blocks.denseLaw (Blocks.CDC.Backprop.spec dh hr_at_least_one_term).blocks m)
    (fun m W => Ops.meanSquare (m * 1)
      (Blocks.CDC.Backprop.Stacked.forward dh hr_at_least_one_term m W)) (1 / 2 : ℝ) ∧
  Programs.CvP (fun m => Blocks.denseLaw (Blocks.CDC.Backprop.spec dh hr_at_least_one_term).blocks m)
    (fun m W => Ops.meanSquare (m * dh)
      (Blocks.flatIn m dh (Blocks.CDC.Backprop.Stacked.backward dh hr_at_least_one_term m W))) (1 / (dh : ℝ))
""",
)

CDC_CLASS_MASTER = Claim(
    name="cdc_class_master",
    used_by="Typed common-dimension-class bridge for the rectangular TP limit; no rule consumes this claim",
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
    used_by="Identification of the class marginals in the embedded Gaussian block limit",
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
    used_by="Nonzero typed CDC example with all moment-free regularity conditions discharged",
    statement=(
        "For every fixed positive integer d, the Boolean-class Gaussian CDC expansion program "
        "(class widths m and d*m) has canonicalDot=d pointwise, computed directly from its "
        "one-term canonical adjoint regression, with original input X=1. Centering the Gaussian "
        "hat gives canonical mean d, and netsor_master_vardim_commensurate gives the actual "
        "transposed class-average limit d. No old expansion block-limit theorem is used."
    ),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (hr_at_least_one_term : 0 < d),
  (∀ ξ : Fin (2 * (d * d)) → ℝ,
    (Blocks.CDC.canonicalDot (Blocks.CDC.expansion d hr_at_least_one_term)
      (Blocks.CDC.blockPL_of_jointPL (Blocks.CDC.expansion_jointPL d hr_at_least_one_term).1
        (Blocks.CDC.expansion_jointPL d hr_at_least_one_term).2) (1 : Fin 2) :
      (Fin (2 * (d * d)) → ℝ) → ℝ) ξ = (d : ℝ)) ∧
  Programs.CvP (fun m => (Blocks.denseLaw (Blocks.CDC.expansion d hr_at_least_one_term).blocks m).map
    (Blocks.CDC.classRows (Blocks.CDC.expansion d hr_at_least_one_term) m 2 false))
    (fun m x => (∑ q : Fin (m * (Blocks.CDC.expansion d hr_at_least_one_term).size false), x q 1) /
      (m * (Blocks.CDC.expansion d hr_at_least_one_term).size false : ℕ)) (d : ℝ)
""",
)

CDC_CLASS_UNIVERSALITY = Claim(
    name="cdc_class_universality",
    used_by="Typed CDC form of rectangular iid universality; no rule consumes this claim",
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
    used_by="The variable-dimension Gaussian master theorem on fixed commensurate CDC rays",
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
    used_by="Rank-stable Gaussian NETSOR-plus on fixed commensurate CDC dimensions",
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
    used_by="Non-moment-free witness for the rank-stable CDC NETSOR-plus theorem",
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
    used_by="Nonlinear PolySmooth witness for the commensurate iid universality theorem",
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
(∀ (d : ℕ) (hr_at_least_one_term : 0 < d),
  Programs.CvP (fun m => (Blocks.denseIidLaw (Blocks.CDC.siluExpansion d hr_at_least_one_term).blocks
    Programs.Univ.rademacher m).map (Blocks.CDC.classRows (Blocks.CDC.siluExpansion d hr_at_least_one_term) m 2 false))
    (fun m x => (∑ q : Fin (m * (Blocks.CDC.siluExpansion d hr_at_least_one_term).size false), x q 1) /
      (m * (Blocks.CDC.siluExpansion d hr_at_least_one_term).size false : ℕ)) ((d : ℝ) / 2))
""",
)

CDC_ZDOT_IDENTIFICATION = Claim(
    name="cdc_zdot_identification",
    used_by="Identification of the actual dense program's limiting transpose correction",
    statement=(
        "For moment-free jointly pseudo-Lipschitz CDC programs, the actual embedded row equals "
        "canonicalRow pointwise in its Gaussian stream. Its correction lies in the span of "
        "earlier opposite-use scalar inputs and satisfies E[X_i*dot_k] = (inD/outD)*E[hat_i*X_k], "
        "where X is source-normalized. These equations uniquely determine the correction "
        "function even for singular Grams; they do not assert unique regression coefficients. "
        "This is TP3's derivative-free covariance/Gram-Schmidt characterization. No "
        "Moore-Penrose operator implementation is claimed. For jointly pseudo-Lipschitz moment feedback "
        "at real ratios, see cdc_plus_zdot_identification and cdc_plus_zdot_derivative."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {D : ℕ} (S : Blocks.CDC.Spec C D)
  (hφ : Programs.GenX.JointPL S.φ) (hψ : Programs.GenX.JointPL S.ψ),
  Programs.GenX.MomentFree S.φ → ∀ {K : ℕ} (k : Fin K),
  (∀ ξ, Blocks.blockZ S.blocks K ξ k ⟨0, S.hD⟩ =
    Blocks.CDC.canonicalRow S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K ξ k) ∧
  (∀ {i : ℕ} (hd_instruction_index : i < k)
      (hd_opposite_use : Programs.cls S.mat S.tr i = Programs.oppClass S.mat S.tr k),
    Programs.GenX.l2Form (K * (D * D))
      (Blocks.CDC.regressionInput S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K i)
      (Blocks.CDC.canonicalDot S (Blocks.CDC.blockPL_of_jointPL hφ hψ) k) =
    ((S.blocks.inD k : ℝ) / S.blocks.outD k) *
      Programs.GenX.l2Form (K * (D * D)) (Blocks.CDC.regressionHat S K i)
        (Blocks.CDC.regressionInput S (Blocks.CDC.blockPL_of_jointPL hφ hψ) K k))
""",
)

CDC_PLUS_ZDOT_IDENTIFICATION = Claim(
    name="cdc_plus_zdot_identification",
    used_by="No rule consumes this claim",
    statement=(
        "TP3's derivative-free ZVarDim recursion ([A:321], [A:346]) for Gaussian CDC programs with jointly "
        "pseudo-Lipschitz moment feedback at arbitrary positive real ratios, including a pseudo-Lipschitz "
        "terminal moment. It identifies the positive semidefinite hat covariance with the orientation-adjusted "
        "input second moments and proves independence across matrix/orientation classes. Each scalar limit "
        "is its recursive expectation in its own CDC. The aspect-ratio-scaled normal equations determine Ż "
        "almost surely even for singular Grams. cdc_plus_master_real_ratios gives convergence of the executed "
        "class averages to expectations under this frozen recursion. "
        "External scalars and non-pseudo-Lipschitz feedback are outside its scope."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ},
  VardimReal.FeedbackPLProgram S T L p → (∀ c, 0 < ρ c) → S.MomentPL T →
  let F := S.freeze (S.alpha ρ)
  let ν := S.feedbackHats ρ T
  let X := S.feedbackInput ρ (T := T)
  let D := S.feedbackDot ρ (T := T)
  ((F.stage ρ T).hatCov T).PosSemidef ∧
  (∀ i j : Fin T, (F.stage ρ T).hatCov T i j = if S.sameClass i j then
    S.hatScale ρ i * ∫ h, X i h * X j h ∂ν else 0) ∧
  ProbabilityTheory.iIndepFun (fun a : Fin S.M × Bool => fun h : EuclideanSpace ℝ (Fin T) =>
    fun i : {i : Fin T // (S.mat i, S.tr i) = a} => h i.val) ν ∧
  (∀ b (hb : b ≤ T), S.alpha ρ b = ∫ h, S.ψ b (fun j => S.alpha ρ j)
    (fun i => S.feedbackRow ρ T (S.momentClass b) h (Fin.castLE hb i)) ∂ν) ∧
  ∀ k : Fin T,
    (∀ h, S.feedbackRow ρ T (S.outputClass k) h k = h k + ∑ i : Fin k, if S.reverse k i then
      (F.stage ρ k).coefVec F ρ k i * X (Fin.castLE k.isLt.le i) h else 0) ∧
    (∀ i : Fin k, S.reverse k i →
      (∫ h, X (Fin.castLE k.isLt.le i) h * D k h ∂ν) =
        (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) ∧
    ∀ (a : Fin k → ℝ) (Y : EuclideanSpace ℝ (Fin T) → ℝ),
      (∀ h, Y h = ∑ j : Fin k, if S.reverse k j then a j * X (Fin.castLE k.isLt.le j) h else 0) →
      (∀ i : Fin k, S.reverse k i →
        (∫ h, X (Fin.castLE k.isLt.le i) h * Y h ∂ν) =
          (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) → Y =ᵐ[ν] D k
""",
)

CDC_PLUS_ZDOT_DERIVATIVE = Claim(
    name="cdc_plus_zdot_derivative",
    used_by="No rule consumes this claim",
    statement=(
        "TP3's expected-partial formula for Ż ([A:321], [A:338], [A:346]) at arbitrary positive real ratios "
        "with jointly pseudo-Lipschitz moment feedback. When all frozen input maps through the instruction "
        "are differentiable in their row arguments, Ż equals almost surely the sum over earlier opposite "
        "uses of their frozen inputs times the expected partial of the program's own unwinding in the "
        "corresponding Gaussian hat, scaled by the current orientation's variance factor. This is an identity "
        "of correction functions in the executed limit of cdc_plus_master_real_ratios, including for singular "
        "Grams. For nonsmooth maps the derivative-free identification is in cdc_plus_zdot_identification."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ},
  VardimReal.FeedbackPLProgram S T L p → (∀ c, 0 < ρ c) → ∀ k : Fin T,
  (∀ j ≤ k.val, Differentiable ℝ (fun u => S.σ j * S.φ j (fun b => S.alpha ρ b) u)) →
  S.feedbackDot ρ k =ᵐ[S.feedbackHats ρ T] fun h => ∑ j : Fin k, if S.reverse k j then
    S.hatScale ρ k * S.hatPartial ρ k (S.feedbackUnwinding ρ k) j *
      S.feedbackInput ρ (Fin.castLE k.isLt.le j) h else 0
""",
)

CDC_IID_LAW = Claim(
    name="cdc_iid_law",
    used_by="Identification of the complete joint law of the active CDC channel histories",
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
    used_by="The rectangular Gaussian covariance recursion, including reused matrix orientations",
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
    ∀ (hd_output_channel : a.val < S.blocks.outD k) (hd_output_channel : c.val < S.blocks.outD l),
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
    used_by="Nondegenerate four-channel factorization and forward/transpose covariance witnesses",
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
             "scalar moment feedback (normalisation statistics read back by the nonlinearities)"),
    statement=(
        "Real-ratio convergence on the shipped evaluator. For an engine CDC program "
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
        "executed and frozen programs, on the same weights, agree asymptotically (executed_frozen_gap); "
        "the frozen program is moment free and pseudo-Lipschitz (FeedbackPLProgram.freeze_pl), so "
        "netsor_master_vardim_real_pl gives its limit; L^r from the width-uniform moments of "
        "uniform_moments_feedback. Witness: cdc_plus_real_ratio_witness. For locally pseudo-Lipschitz feedback, "
        "including ε-free normalisation with positive limiting denominators, local_feedback_master_real_ratios "
        "gives convergence in probability at a fixed ratio. The schedule claims below give rates and almost-sure "
        "convergence, with this feedback on balanced boxes (vardim_feedback_as_of_summable) and ratio schedules "
        "(vardim_feedback_as_of_ratio); `vardim_modes` gives the almost-sure modes for these proportional "
        "schedules. Initial arrays remain open. The BP-like specialization with Gaussian initial rows and "
        "TP2's extended covariance is cdc_bplike_plus_master_real_ratios."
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
    (∀ b (hd_moment_index : b < T), Programs.CvP (fun m => VardimReal.law S (n m)) (fun m W => VardimReal.outMoment S (n m) W b)
      (S.alpha ρ b)) ∧
    ∀ (r : ℕ) (hd_absolute_moment_order : 1 ≤ r),
      ((∀ᶠ m in atTop, Integrable (fun W =>
          |VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ -
            (S.freeze (S.alpha ρ)).realLimit ρ c ψ| ^ r) (VardimReal.law S (n m))) ∧
        Tendsto (fun m => ∫ W, |VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ -
          (S.freeze (S.alpha ρ)).realLimit ρ c ψ| ^ r ∂VardimReal.law S (n m)) atTop (𝓝 0)) ∧
      ∀ b (hd_moment_index : b < T), (∀ᶠ m in atTop, Integrable (fun W => |VardimReal.outMoment S (n m) W b - S.alpha ρ b| ^ r)
          (VardimReal.law S (n m))) ∧
        Tendsto (fun m => ∫ W, |VardimReal.outMoment S (n m) W b - S.alpha ρ b| ^ r ∂VardimReal.law S (n m))
          atTop (𝓝 0)) ∧
(∀ {C : Type} (S : VardimReal.Spec C) {T : ℕ} {L : ℝ}, VardimReal.FeedbackProgram S T L →
  VardimReal.FeedbackPLProgram S T (2 * L * T * (1 + 2 * T)) 1)
""",
)

CDC_PLUS_REAL_RATIO_WITNESS = Claim(
    name="cdc_plus_real_ratio_witness",
    used_by="Nondegenerate witness for cdc_plus_master_real_ratios; no rule consumes it",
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
  ∀ (r : ℕ) (hd_absolute_moment_order : 1 ≤ r), Tendsto (fun m => ∫ W, |VardimReal.empiricalAverage VardimReal.feedbackSpec (n m)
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
        "For moment-free forward programs with constant initial vectors, we obtain the pseudo-Lipschitz "
        "case of TP1 [L:3771] in probability. For each tolerance and order s, the deviation probability is "
        "O((min n)⁻ˢ) uniformly over positive profiles."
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
        "For the forward programs of vardim_forward_rate, suppose one inverse power of the minimum width is "
        "summable. The deviation probabilities from the ratio-independent limit are summable at every "
        "positive tolerance."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (P : VardimReal.PLProgram S T L p) (hf : S.Forward T) (c : C)
  (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (n : ℕ → C → ℕ) (hr_at_least_one_term : ∀ m b, 0 < n m b) {s : ℕ}
  (hs : (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
  (∑' m, VardimReal.law S (n m) {W | ε ≤
    |VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|}) ≠ ∞
""",
)

VARDIM_AS_OF_SUMMABLE = Claim(
    name="vardim_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "Under the summability hypothesis of vardim_complete_of_summable, each executed class average "
        "converges almost surely to its ratio-independent limit. This holds under every coupling of the "
        "Gaussian matrix draws."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (P : VardimReal.PLProgram S T L p) (hf : S.Forward T) (c : C)
  (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (n : ℕ → C → ℕ) (hr_at_least_one_term : ∀ m b, 0 < n m b) {s : ℕ}
  (hs : (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
  {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ)
  (hr_measurable : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = VardimReal.law S (n m)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) (W m ω) T) c ψ)
    atTop (𝓝 (S.realLimit (fun _ => 1) c ψ))
""",
)

VARDIM_AS_BALANCED_PROFILES = Claim(
    name="vardim_as_balanced_profiles",
    used_by="No rule consumes this claim",
    statement=(
        "Draw once per profile in a fixed balanced box, with any coupling across profiles. For moment-free "
        "pseudo-Lipschitz forward programs, class averages converge almost surely, uniformly as the minimum "
        "width grows."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (P : VardimReal.PLProgram S T L p) (hf : S.Forward T) (c : C)
  (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (R : ℝ) (hd_ratio_box_bound : 1 ≤ R)
  {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
  (W : ∀ n : {n : C → ℕ // VardimReal.Balanced n R (VardimReal.minDim n)}, Ω → VardimReal.WIdx S n.val → ℝ)
  (hr_measurable : ∀ n, Measurable (W n)) (hlaw : ∀ n, μ.map (W n) = VardimReal.law S n.val),
  ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ N : ℕ,
    ∀ n : {n : C → ℕ // VardimReal.Balanced n R (VardimReal.minDim n)}, N ≤ VardimReal.minDim n.val →
      |VardimReal.empiricalAverage S n.val (VardimReal.execute S n.val (W n ω) T) c ψ -
        S.realLimit (fun _ => 1) c ψ| < ε
""",
)

_STD_PI = "Programs.stdPi (I.d + T)"
_GAUSS_CENTRE = f"∫ ξ, ψ (I.limitRow S φ T c ξ) ∂{_STD_PI}"

VARDIM_GAUSSIAN_FORWARD_RATE = Claim(
    name="vardim_gaussian_forward_rate",
    used_by="No rule consumes this claim",
    statement=(
        "The forward estimates extend the forward rate to independent Gaussian input rows with arbitrary "
        "within-class mean and covariance. Pseudo-Lipschitz tests may read those inputs. Their deviation "
        "probabilities from TP1's E ψ(Z^c) (Z^c = `limitRow` = (μ^c, 0) + Bξ with the [L:3806] covariance, see "
        "vardim_borel_gaussian_forward_rate) "
        "decay at every polynomial order in the minimum width, uniformly over positive profiles."
    ),
    terms=(),
    lean_identity=f"""
∀ {{C : Type}} [DecidableEq C] (I : VardimReal.GaussianInputs C) (S : VardimReal.Spec C)
  (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) [Fintype C] [Nonempty C] {{T : ℕ}} (hf : S.Forward T)
  (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
  (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {{Lψ : ℝ}} {{pψ : ℕ}}
  (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ε : ℝ) (hε : 0 < ε) (s : ℕ),
  VardimReal.ProfileBound s fun n => I.inputLaw S n
    {{q | ε ≤ |I.inputAverage S φ n c ψ q - {_GAUSS_CENTRE}|}}
""",
)

VARDIM_GAUSSIAN_AS_OF_SUMMABLE = Claim(
    name="vardim_gaussian_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "For the Gaussian-input forward programs of vardim_gaussian_forward_rate, assume a summable inverse "
        "power of the minimum width. Native class averages converge almost surely to TP1's E ψ(Z^c) (Z^c = "
        "`limitRow` = (μ^c, 0) + Bξ with the [L:3806] covariance, see vardim_borel_gaussian_forward_rate) under "
        "every coupling of the joint input and matrix laws."
    ),
    terms=(),
    lean_identity=f"""
∀ {{C : Type}} [DecidableEq C] (I : VardimReal.GaussianInputs C) (S : VardimReal.Spec C)
  (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) [Fintype C] [Nonempty C] {{T : ℕ}} (hf : S.Forward T)
  (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p)
  (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) {{Lψ : ℝ}} {{pψ : ℕ}} (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (n : ℕ → C → ℕ) (hn : ∀ m b, 0 < n m b) {{s : ℕ}}
  (hs : (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
  {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (q : ∀ m, Ω → I.Rows (n m) × (VardimReal.WIdx S (n m) → ℝ))
  (hq : ∀ m, Measurable (q m)) (hlaw : ∀ m, μ.map (q m) = I.inputLaw S (n m)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => I.inputAverage S φ (n m) c ψ (q m ω)) atTop
    (𝓝 ({_GAUSS_CENTRE}))
""",
)

VARDIM_BALANCED_RATE = Claim(
    name="vardim_balanced_rate",
    used_by="No rule consumes this claim",
    statement=(
        "The balanced feedback estimate gives a rate for the moment-free pseudo-Lipschitz specialization of "
        "TP3 [A:356-364], allowing transposes and matrix reuse. At each tolerance, deviations from the current profile’s "
        "prediction have probability O((min n)⁻ˢ) at every order s, uniformly on each balanced box."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}
  (P : VardimReal.PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (c : C) {ε : ℝ} (hd_positive_tolerance : 0 < ε) (s : ℕ),
  ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ,
    VardimReal.Balanced n R (VardimReal.minDim n) →
    VardimReal.law S n {W | ε ≤
      |VardimRate.executedAverage S n c ψ W - S.realLimit (VardimRate.minimumRatios n) c ψ|} ≤
      ENNReal.ofReal (K * (VardimReal.minDim n : ℝ) ^ (-(s : ℤ)))
""",
)

VARDIM_BALANCED_COMPLETE = Claim(
    name="vardim_balanced_complete",
    used_by="No rule consumes this claim",
    statement=(
        "On a balanced schedule, assume one inverse power of the minimum width is summable. The deviation "
        "probabilities in vardim_balanced_rate are then summable at every positive tolerance, even when the "
        "ratios oscillate."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}
  (P : VardimReal.PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, VardimReal.Balanced (n m) R (VardimReal.minDim (n m))) {s : ℕ}
  (hs : (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞) {ε : ℝ} (hd_positive_tolerance : 0 < ε),
  (∑' m, VardimReal.law S (n m) {W | ε ≤ |VardimRate.executedAverage S (n m) c ψ W -
    S.realLimit (VardimRate.minimumRatios (n m)) c ψ|}) ≠ ⊤
""",
)

VARDIM_BALANCED_AS_OF_SUMMABLE = Claim(
    name="vardim_balanced_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "On the summable schedules of vardim_balanced_complete, the executed average tracks the moving "
        "real-ratio expectation almost surely. This holds under every coupling of the matrix draws."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p pψ : ℕ} {L Lψ R : ℝ} {ψ : (Fin T → ℝ) → ℝ}
  (P : VardimReal.PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
  (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, VardimReal.Balanced (n m) R (VardimReal.minDim (n m))) {s : ℕ}
  (hs : (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
  {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ)
  (hr_measurable : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = VardimReal.law S (n m)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => VardimRate.executedAverage S (n m) c ψ (W m ω) -
    S.realLimit (VardimRate.minimumRatios (n m)) c ψ) atTop (𝓝 0)
""",
)

VARDIM_FEEDBACK_BALANCED_RATE = Claim(
    name="vardim_feedback_balanced_rate",
    used_by="No rule consumes this claim",
    statement=(
        "For jointly pseudo-Lipschitz feedback programs (moment maps read by the inputs, transposes and matrix reuse "
        "allowed, constant initial vectors), a class average of a pseudo-Lipschitz test of the moments and the class "
        "row deviates from its moving limit (the program frozen at its limit scalars, at the profile's own ratios) "
        "with probability O((min n)^-s) at every order s, uniformly on each balanced box. Against TP3 [A:366-379] "
        "and TP2 [F:577-636]: stronger, no rank stability or ratio convergence; weaker, pseudo-Lipschitz maps, "
        "bounded ratios, constant initial vectors, a rate in probability; different, the limit moves with the "
        "ratios."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p : ℕ} {L R : ℝ} {pf : ℕ} {Lf : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}
  (P : VardimReal.FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
  (c : C) {ε : ℝ} (hd_positive_tolerance : 0 < ε) (s : ℕ),
  ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, VardimReal.Balanced n R (VardimReal.minDim n) →
    VardimReal.law S n {W | ε ≤ |ProgramsModes.classAverage S T c n f W -
      S.classRowLimit T (VardimRate.minimumRatios n) c f|} ≤
      ENNReal.ofReal (K * (VardimReal.minDim n : ℝ) ^ (-(s : ℤ)))
""",
)

VARDIM_FEEDBACK_FORWARD_RATE = Claim(
    name="vardim_feedback_forward_rate",
    used_by="No rule consumes this claim",
    statement=(
        "For forward jointly pseudo-Lipschitz feedback programs (no transposes; moment maps read by the inputs, "
        "matrix reuse allowed, constant initial vectors), the limit scalars and the class-row limit E f(α, Z_ρ) are "
        "the same at every positive ratio vector ρ (our derivation: the frozen moment-free program of a forward "
        "program has a ratio-free limit, `realLimit_eq_one`, and induction over the moments carries this to the "
        "feedback scalars). So the "
        "moving centre of vardim_feedback_balanced_rate is the one ratio-free value classRowLimit T 1: on each "
        "balanced box the deviation from it has probability O((min n)^-s) at every order s. Against TP3's "
        "pseudo-Lipschitz NETSOR⊤⁺ VarDim theorem [A:366-379] (setup [A:311]: converging ratios n/m → ρ; rank "
        "stability): for forward programs no ratio limit and no rank stability are needed; the mode differs, a "
        "tail rate in probability on balanced boxes rather than almost-sure convergence; constant initial vectors."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p : ℕ} {L R : ℝ} {pf : ℕ} {Lf : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}
  (P : VardimReal.FeedbackPLProgram S T L p) (hfw : S.Forward T) (hf : Limits.PseudoLipschitz f Lf pf) (c : C),
  (∀ ρ : C → ℝ, (∀ b, 0 < ρ b) → S.classRowLimit T ρ c f = S.classRowLimit T (fun _ => 1) c f) ∧
  ∀ {ε : ℝ} (hd_positive_tolerance : 0 < ε), ∀ s : ℕ,
  ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, VardimReal.Balanced n R (VardimReal.minDim n) →
    VardimReal.law S n {W | ε ≤ |ProgramsModes.classAverage S T c n f W -
      S.classRowLimit T (fun _ => 1) c f|} ≤
      ENNReal.ofReal (K * (VardimReal.minDim n : ℝ) ^ (-(s : ℤ)))
""",
)

VARDIM_FEEDBACK_AS_OF_SUMMABLE = Claim(
    name="vardim_feedback_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "On any balanced schedule with one summable inverse power of the minimum width, the class averages of "
        "vardim_feedback_balanced_rate track their moving limits almost surely under every coupling of the draws, "
        "even when the ratios oscillate. Summability is sufficient; vardim_slow_min_not_as (TP1 9a#13) shows some "
        "summability is required under the product coupling. Against TP3 and TP2: as vardim_feedback_balanced_rate, "
        "and stronger, any coupling given that summability."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p : ℕ} {L R : ℝ} {pf : ℕ} {Lf : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}
  (P : VardimReal.FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
  (c : C) (n : ℕ → C → ℕ) (hbox : ∀ m, VardimReal.Balanced (n m) R (VardimReal.minDim (n m))) {s : ℕ}
  (hs : (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
  {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ)
  (hr_measurable : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = VardimReal.law S (n m)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => ProgramsModes.classAverage S T c (n m) f (W m ω) -
    S.classRowLimit T (VardimRate.minimumRatios (n m)) c f) atTop (𝓝 0)
""",
)

VARDIM_FEEDBACK_AS_BALANCED_PROFILES = Claim(
    name="vardim_feedback_as_balanced_profiles",
    used_by="No rule consumes this claim",
    statement=(
        "With one draw per balanced profile under any joint law, almost surely every profile of large enough minimum "
        "width has its feedback class average within any tolerance of its moving limit (no "
        "repetition or growth condition). Against TP1 [L:3771] and TP3 [A:366-379]: stronger, rank-free, feedback, "
        "any coupling, uniform over the box; weaker, pseudo-Lipschitz, balanced profiles; different, a moving limit."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p : ℕ} {L R : ℝ} {pf : ℕ} {Lf : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}
  (P : VardimReal.FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
  (hd_ratio_box_bound : 1 ≤ R) (c : C) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
  (W : ∀ n : {n : C → ℕ // VardimReal.Balanced n R (VardimReal.minDim n)}, Ω → VardimReal.WIdx S n.val → ℝ)
  (hr_measurable : ∀ n, Measurable (W n)) (hlaw : ∀ n, μ.map (W n) = VardimReal.law S n.val),
  ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ N : ℕ,
    ∀ n : {n : C → ℕ // VardimReal.Balanced n R (VardimReal.minDim n)}, N ≤ VardimReal.minDim n.val →
    |ProgramsModes.classAverage S T c n.val f (W n ω) - S.classRowLimit T (VardimRate.minimumRatios n.val) c f| < ε
""",
)

VARDIM_FEEDBACK_AS_OF_RATIO = Claim(
    name="vardim_feedback_as_of_ratio",
    used_by="No rule consumes this claim",
    statement=(
        "If n_c / w converges to rho_c > 0 for every class and w^-s is summable for some s (no proportional "
        "schedule, no monotonicity), a feedback class average converges almost surely, under every coupling, to the "
        "class-row limit of the program frozen at its limit scalars at rho, which is continuous in rho. Summability "
        "is sufficient; vardim_slow_min_not_as (TP1 9a#13) shows some summability is required under the product "
        "coupling. Against TP3 [A:366-379] and TP2 [F:577-636]: stronger, rank-free, and any coupling given summable "
        "w^-s; weaker, pseudo-Lipschitz only; different, the limit is the frozen program's class-row limit."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T p : ℕ} {L : ℝ} {pf : ℕ} {Lf : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}
  (P : VardimReal.FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf)
  (c : C) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
  (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) {s : ℕ}
  (hs : (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ∞)
  {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ)
  (hr_measurable : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = VardimReal.law S (n m)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => ProgramsModes.classAverage S T c (n m) f (W m ω)) atTop
    (𝓝 (S.classRowLimit T ρ c f))
""",
)

VARDIM_FEEDBACK_BALANCED_WITNESS = Claim(
    name="vardim_feedback_balanced_witness",
    used_by="Nondegenerate witness for vardim_feedback_as_of_summable; no rule consumes it",
    statement=(
        "vardim_feedback_as_of_summable applies with genuine degree-3 moment feedback on a schedule whose ratio does "
        "not converge: on VardimReal.altWidths (n_false = m + 1, n_true alternating between m + 1 and 2 (m + 1)), "
        "the class-false energy of VardimReal.feedbackSpec tracks 9 (1 + m mod 2) tanh^8 1 almost surely under every "
        "coupling. The ratio enters only through the transposed matrix: the feedback scalar alpha_1 = 3 tanh^4 1 "
        "does not depend on it."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
  (W : ∀ m, Ω → VardimReal.WIdx VardimReal.feedbackSpec (VardimReal.altWidths m) → ℝ)
  (hr_measurable : ∀ m, Measurable (W m))
  (hlaw : ∀ m, μ.map (W m) = VardimReal.law VardimReal.feedbackSpec (VardimReal.altWidths m)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => VardimReal.empiricalAverage VardimReal.feedbackSpec (VardimReal.altWidths m)
    (VardimReal.execute VardimReal.feedbackSpec (VardimReal.altWidths m) (W m ω) 3) false (fun u => u 2 * u 2) -
      9 * (1 + m % 2 : ℕ) * Real.tanh 1 ^ 8) atTop (𝓝 0)
""",
)

VARDIM_SLOW_MIN_NOT_AS = Claim(
    name="vardim_slow_min_not_as",
    used_by="No rule consumes this claim",
    statement=(
        "TP1’s minimum-width assertion [L:3811] is false as an almost-sure statement on its own product "
        "space [L:4104]. CE18 uses one Gaussian input, and its two-layer ReLU variant tests each width m "
        "exactly once. For forward pseudo-Lipschitz programs the conclusion holds in probability and almost "
        "surely under shared innovations (see vardim_shared_vs_product)."
    ),
    terms=(),
    lean_identity="""
StrictMono (fun k => VardimRate.slowMinProfile k false) ∧
  Tendsto (fun k => min (VardimRate.slowMinProfile k false) (VardimRate.slowMinProfile k true)) atTop atTop ∧
  ((∀ k, VardimReal.witnessSpec.tr k = false) ∧ Programs.Measurable.Controlled (fun _ : Fin 1 → ℝ => (1 : ℝ)) ∧
    Programs.Measurable.Controlled (fun u : Fin 2 → ℝ => u 1)) ∧
  (VardimRate.slowMinTwoSpec.Forward 2 ∧ (∀ k < 2, Programs.Measurable.Controlled (VardimRate.slowMinTwoGate k)) ∧
    Programs.Measurable.Controlled (fun u : Fin 3 → ℝ => u 2 ^ 2)) ∧
  (∀ ρ : Bool → ℝ, (∀ c, 0 < ρ c) →
    (VardimRate.slowMinInputs.encoded VardimReal.witnessSpec (fun _ _ => 1)).realLimit ρ true
      (VardimRate.slowMinInputs.encodedTest (T := 1) true (fun u => u 1)) = 0 ∧
    (VardimRate.slowMinInputs.encoded VardimRate.slowMinTwoSpec VardimRate.slowMinTwoGate).realLimit ρ false
      (VardimRate.slowMinInputs.encodedTest (T := 2) false (fun u => u 2 ^ 2)) = 1 / 2) ∧
  (∀ᵐ ω ∂VardimRate.slowMinProduct VardimReal.witnessSpec, ¬ Tendsto (fun k =>
    VardimRate.slowMinInputs.inputAverage VardimReal.witnessSpec (fun _ _ => 1) (VardimRate.slowMinProfile k)
      (T := 1) true (fun u => u 1) (ω k)) atTop (𝓝 0)) ∧
  (∀ᵐ ω ∂VardimRate.slowMinProduct VardimRate.slowMinTwoSpec, ¬ Tendsto (fun k =>
    VardimRate.slowMinInputs.inputAverage VardimRate.slowMinTwoSpec VardimRate.slowMinTwoGate
      (VardimRate.slowMinProfile k) (T := 2) false (fun u => u 2 ^ 2) (ω k)) atTop (𝓝 (1 / 2)))
""",
)

VARDIM_UNBALANCED_TRANSPOSE_NOT_PROB = Claim(
    name="vardim_unbalanced_transpose_not_prob",
    used_by="No rule consumes this claim",
    statement=(
        "For an N²-by-N Gaussian matrix, the mean of its fan-in-normalized transpose on ones is standard "
        "normal at every positive N. It fails to track the zero prediction in probability, showing why TP3 "
        "[A:311, A:356-364] needs ratio control."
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
        "Projecting scalar reads onto a box of local joint pseudo-Lipschitz regularity gives global "
        "regularity of the same degree. The original and projected executions agree until exit. "
        "At fixed positive limiting ratios the exit probability tends to zero."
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
        "At fixed positive ratios, assume measurable feedback locally jointly pseudo-Lipschitz near the "
        "limiting scalars (TP3 [A:311, A:366-379]). Without a rank hypothesis, scalar moments and "
        "pseudo-Lipschitz tests of stacked rows converge in probability to their frozen limits. All positive "
        "empirical absolute powers of scaled inputs and outputs are tight."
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
        "Apply a shared matrix to ε-free LayerNorm and RMSNorm of h = Aᵀ1. At positive limiting "
        "ratios, the centered variance and mean square of h have the same positive limit ρ_true/ρ_false. The "
        "fixed-ratio feedback theorem gives both matrix outputs empirical mean square tending to one in "
        "probability."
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
        "Assume local joint pseudo-Lipschitz regularity at every normalized ratio in a balanced box. "
        "Each positive empirical absolute power of an output or scaled input is uniformly tight over the "
        "box. The local radius, constant and degree may depend on the ratio."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C) {T : ℕ} {R : ℝ},
  ∀ (hd_ratio_box_bound : 1 ≤ R),
  (∀ ρ : C → ℝ, (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) → (∃ c, ρ c = 1) →
    ∃ (r L : ℝ) (p : ℕ), VardimReal.LocalFeedbackPLProgram S T (S.alpha ρ) r L p) →
  ∀ {k : ℕ} (hd_program_index : k < T) {q : ℝ} (hd_absolute_moment_order : 0 < q)
    {δ : ENNReal} (hd_positive_tolerance : 0 < δ),
    ∃ B : ℝ, ∀ N : C → ℕ, VardimReal.Balanced N R (VardimReal.minDim N) →
      VardimReal.law S N {W | B < VardimReal.empiricalAbsPower S N W k q} ≤ δ ∧
      VardimReal.law S N {W | B < VardimReal.empiricalInputAbsPower S N W k q} ≤ δ
"""
)

CDC_BPLIKE_PLUS_MASTER_REAL_RATIOS = Claim(
    name="cdc_bplike_plus_master_real_ratios",
    used_by="No rule consumes this claim",
    statement=(
        "BP-like VarDim NETSOR⊤⁺ (TP2 [F:520-541], [F:577-636]) with jointly pseudo-Lipschitz input and "
        "moment maps, including the terminal moment, and no rank hypothesis. Gaussian initial rows are "
        "independent across classes and of the remaining matrices. Centered readouts are independent of the "
        "other inputs. Assumes: at every positive width profile the joint flip, with moments recomputed on "
        "the executed run, almost surely fixes forward inputs and negates transposed inputs. Beyond the readout "
        "vectors of TP2 defn:BPlike, rd may also mark forward-only weight matrices and negate every entry. "
        "Along any width sequence normalized by a diverging common scale with positive real class limits, "
        "the class row laws are Gaussian with TP2's extended covariance and the orientation-adjusted variance. "
        "Jointly pseudo-Lipschitz tests of a class row with computed moments, pseudo-Lipschitz tests of affine row "
        "projections, and all computed moments converge in probability and in every integral Lʳ for r ≥ 1. "
        "Almost-sure convergence, external parameters, initial scalars and tests spanning different classes "
        "are outside its scope."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] {S : VardimReal.Spec C} {D T : ℕ}
  (E : VardimReal.ClassSeeds S D T) (ρ : C → ℝ) {L : ℝ} {p : ℕ},
  VardimReal.FeedbackPLProgram E.body T L p → E.body.MomentPL T → (∀ c, 0 < ρ c) →
  ∀ (rd : Fin S.M → Bool), E.BPLike rd →
  ∀ (n : ℕ → C → ℕ) (w : ℕ → ℕ), Tendsto w atTop atTop →
  (∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) →
  let α := E.encoded.alpha ρ
  E.Covariance ρ ∧
  (∀ (b : ℕ) (hb : b ≤ T), α b = ∫ u : Fin T → ℝ,
    E.body.ψ b (fun j : Fin b => α j) (fun i => u (Fin.castLE hb i)) ∂(E.rowLaw ρ (S.momentClass b))) ∧
  (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), VardimReal.JointRowPL f →
    VardimReal.CvPAndLr.{0} (Ω := fun m => E.Sample (n m)) (fun m => E.sampleLaw (n m))
      (fun m q => E.average (n m) q c f) (∫ u : Fin T → ℝ, f (fun b : Fin T => α b) u ∂(E.rowLaw ρ c))) ∧
  (∀ (c : C) {d : ℕ} (v : Fin d → ℝ) (B : Matrix (Fin d) (Fin T) ℝ) (f : (Fin d → ℝ) → ℝ)
    {Lf : ℝ} {pf : ℕ}, Limits.PseudoLipschitz f Lf pf →
    VardimReal.CvPAndLr.{0} (Ω := fun m => E.Sample (n m)) (fun m => E.sampleLaw (n m))
      (fun m q => VardimReal.empiricalAverage S (n m) (E.run (n m) q T) c (fun u => f (v + B *ᵥ u)))
      (∫ z : Fin d → ℝ, f z ∂(Programs.IV.ivRow (d := d) (v + B *ᵥ E.rowMean c) (B * E.rowCov ρ c * Bᵀ)))) ∧
  ∀ (b : ℕ), b ≤ T → VardimReal.CvPAndLr.{0} (Ω := fun m => E.Sample (n m)) (fun m => E.sampleLaw (n m))
    (fun m q => E.moment (n m) q b) (α b)
""",
)

CDC_BPLIKE_PLUS_WITNESS = Claim(
    name="cdc_bplike_plus_witness",
    used_by="Witness for cdc_bplike_plus_master_real_ratios",
    statement=(
        "Place x ~ N(1,1) in the source class and an independent v ~ N(0,1) in the target class. "
        "The native sampled program g₀ = Wx, θ = mean(x²), g₁ = Wᵀ((1+θ) v g₀) has executed BP parity. "
        "At every positive target/source ratio r, the scalar limit is 2 and the transpose variance is 18r. "
        "At widths (m, 2m) the executed θ and mean(g₁²) tend to 2 and 36 in probability and every integral Lʳ."
    ),
    terms=(),
    lean_identity="""
let E := VardimReal.VarDimWitness.seeds
let n := fun (m : ℕ) (c : Fin 2) => if c = 0 then m else 2 * m
(∃ L p, VardimReal.FeedbackPLProgram E.body 4 L p) ∧ E.body.MomentPL 4 ∧
E.BPLike VardimReal.VarDimWitness.rd ∧
E.body.φ 3 ![0, 0, 1] ![0, 1, 1] ≠ E.body.φ 3 ![0, 0, 2] ![0, 1, 1] ∧
(∀ r : ℝ, 0 < r →
  let ρ : Fin 2 → ℝ := ![1, r]
  E.Covariance ρ ∧ E.encoded.alpha ρ 2 = 2 ∧ E.rowCov ρ 1 2 2 = 2 ∧
    E.rowCov ρ 0 3 3 = 18 * r ∧ E.encoded.alpha ρ 4 = 18 * r) ∧
VardimReal.CvPAndLr (Ω := fun m => E.Sample (n m)) (fun m => E.sampleLaw (n m))
  (fun m q => E.moment (n m) q 2) 2 ∧
VardimReal.CvPAndLr (Ω := fun m => E.Sample (n m)) (fun m => E.sampleLaw (n m))
  (fun m q => E.moment (n m) q 4) 36
""",
)

VARDIM_FEEDBACK_INITIAL_BALANCED_RATE = Claim(
    name="vardim_feedback_initial_balanced_rate",
    used_by="No rule consumes this claim",
    statement=(
        "vardim_feedback_balanced_rate with Gaussian initial vectors: iid rows N(mu^c, Sigma^c) per class, any "
        "PSD Sigma^c, sampled jointly with the weights (VardimReal.ClassSeeds). A class average of a jointly "
        "pseudo-Lipschitz test of the moments and the class row deviates from the decoded frozen class-row limit "
        "at the profile's own ratios with probability O((min n)^-s) at every order s, uniformly on each balanced "
        "box. The limit is TP3's Z when E.body.MomentPL T (class_zdot_identification) and TP2's N(mu^c, Sigma^c) "
        "under BP parity (vardim_feedback_initial_bplike_law). Against TP3 [A:366-379] (setup [A:311]) and TP2 "
        "[F:577-636]: stronger, no rank stability or ratio convergence, a rate; weaker, pseudo-Lipschitz, bounded "
        "ratios, one class row, no program C-var initial scalars, in probability; different, a moving limit."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] [Nonempty C] {S : VardimReal.Spec C} {D T : ℕ}
  (E : VardimReal.ClassSeeds S D T) {L R : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram E.body T L p →
  ∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), VardimReal.JointRowPL f → ∀ {ε : ℝ}, 0 < ε → ∀ s : ℕ,
  let lim := fun (ρ : C → ℝ) => ∫ h, f (fun b => E.encoded.alpha ρ b) (E.decode c (E.encoded.feedbackRow ρ T c h))
    ∂(E.encoded.feedbackHats ρ T)
  ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, VardimReal.Balanced n R (VardimReal.minDim n) →
    E.sampleLaw n {q | ε ≤ |E.average n q c f - lim (VardimRate.minimumRatios n)|} ≤
      ENNReal.ofReal (K * (VardimReal.minDim n : ℝ) ^ (-(s : ℤ)))
""",
)

VARDIM_FEEDBACK_INITIAL_AS_OF_SUMMABLE = Claim(
    name="vardim_feedback_initial_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "As vardim_feedback_initial_balanced_rate (same differences), but almost sure under every coupling on "
        "balanced schedules with summable (min n)^-s, even with oscillating ratios; also for tests jointly "
        "pseudo-Lipschitz in external Theta_m -> Theta_0 a.s. (TP2's Theta). Some summability is needed "
        "(vardim_slow_min_not_as). The limit is the decoded frozen class row: TP3's Z when E.body.MomentPL T, "
        "N(mu^c, Sigma^c) under BP parity."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] [Nonempty C] {S : VardimReal.Spec C} {D T : ℕ}
  (E : VardimReal.ClassSeeds S D T) {L R : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram E.body T L p →
  ∀ (c : C) (n : ℕ → C → ℕ), (∀ m, VardimReal.Balanced (n m) R (VardimReal.minDim (n m))) →
  ∀ {s : ℕ}, (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞ →
  ∀ {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (q : ∀ m, Ω → E.Sample (n m)),
    (∀ m, Measurable (q m)) → (∀ m, Pr.map (q m) = E.sampleLaw (n m)) →
  let lim := fun (ρ : C → ℝ) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) =>
    ∫ h, f (fun b => E.encoded.alpha ρ b) (E.decode c (E.encoded.feedbackRow ρ T c h))
      ∂(E.encoded.feedbackHats ρ T)
  (∀ f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ, VardimReal.JointRowPL f → ∀ᵐ ω ∂Pr,
    Tendsto (fun m => E.average (n m) (q m ω) c f - lim (VardimRate.minimumRatios (n m)) f) atTop (𝓝 0)) ∧
  ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ), (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
    ∀ f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ, VardimReal.ParamRowPL f → ∀ᵐ ω ∂Pr,
      Tendsto (fun m => E.average (n m) (q m ω) c (f (Θ m ω)) - lim (VardimRate.minimumRatios (n m)) (f Θ₀))
        atTop (𝓝 0)
""",
)

VARDIM_FEEDBACK_INITIAL_AS_BALANCED_PROFILES = Claim(
    name="vardim_feedback_initial_as_balanced_profiles",
    used_by="No rule consumes this claim",
    statement=(
        "As vardim_feedback_initial_balanced_rate (same differences), with one joint sample per balanced profile "
        "under any joint law: almost surely every profile of large minimum width is within any tolerance of its "
        "limit; no external parameters. The limit is the decoded frozen class row: TP3's Z "
        "when E.body.MomentPL T, N(mu^c, Sigma^c) under BP parity."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] [hd_nonempty_classes : Nonempty C] {S : VardimReal.Spec C} {D T : ℕ}
  (E : VardimReal.ClassSeeds S D T) {L R : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram E.body T L p →
  ∀ (hd_ratio_box_bound : 1 ≤ R), ∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), VardimReal.JointRowPL f →
  ∀ {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω)
    (q : ∀ n : {n : C → ℕ // VardimReal.Balanced n R (VardimReal.minDim n)}, Ω → E.Sample n.val),
    ∀ (hr_measurable : ∀ n, Measurable (q n)), (∀ n, Pr.map (q n) = E.sampleLaw n.val) →
  let lim := fun (ρ : C → ℝ) => ∫ h, f (fun b => E.encoded.alpha ρ b) (E.decode c (E.encoded.feedbackRow ρ T c h))
    ∂(E.encoded.feedbackHats ρ T)
  ∀ᵐ ω ∂Pr, ∀ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : {n : C → ℕ // VardimReal.Balanced n R (VardimReal.minDim n)},
    N ≤ VardimReal.minDim n.val → |E.average n.val (q n ω) c f - lim (VardimRate.minimumRatios n.val)| < ε
""",
)

VARDIM_FEEDBACK_INITIAL_AS_OF_RATIO = Claim(
    name="vardim_feedback_initial_as_of_ratio",
    used_by="No rule consumes this claim",
    statement=(
        "With n_c / w -> rho_c > 0 and summable w^-s in place of a balanced box (no proportional schedule), class "
        "averages converge almost surely under every coupling to the decoded frozen class row at rho, also for "
        "tests jointly pseudo-Lipschitz in external Theta_m -> Theta_0 a.s.; the limit is TP3's Z when "
        "E.body.MomentPL T, N(mu^c, Sigma^c) under BP parity. Differences as in "
        "vardim_feedback_initial_balanced_rate, except that the ratios converge, the limit is fixed and the "
        "conclusion is almost sure given that summability."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] [hd_nonempty_classes : Nonempty C] {S : VardimReal.Spec C} {D T : ℕ}
  (E : VardimReal.ClassSeeds S D T) {L : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram E.body T L p →
  ∀ (c : C) {ρ : C → ℝ}, (∀ c, 0 < ρ c) → ∀ (n : ℕ → C → ℕ) {w : ℕ → ℝ},
  (∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) →
  ∀ {s : ℕ}, (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ∞ →
  ∀ {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (q : ∀ m, Ω → E.Sample (n m)),
    ∀ (hr_measurable : ∀ m, Measurable (q m)), (∀ m, Pr.map (q m) = E.sampleLaw (n m)) →
  let lim := fun (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) =>
    ∫ h, f (fun b => E.encoded.alpha ρ b) (E.decode c (E.encoded.feedbackRow ρ T c h))
      ∂(E.encoded.feedbackHats ρ T)
  (∀ f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ, VardimReal.JointRowPL f → ∀ᵐ ω ∂Pr,
    Tendsto (fun m => E.average (n m) (q m ω) c f) atTop (𝓝 (lim f))) ∧
  ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ), (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
    ∀ f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ, VardimReal.ParamRowPL f → ∀ᵐ ω ∂Pr,
      Tendsto (fun m => E.average (n m) (q m ω) c (f (Θ m ω))) atTop (𝓝 (lim (f Θ₀)))
""",
)

VARDIM_FEEDBACK_INITIAL_BPLIKE_LAW = Claim(
    name="vardim_feedback_initial_bplike_law",
    used_by="No rule consumes this claim",
    statement=(
        "At each positive ratio, under executed BP parity, the decoded frozen limit of vardim_feedback_initial_* "
        "is the expectation under TP2's N(mu^c, Sigma^c) with the extended covariance (E.Covariance), as in "
        "cdc_bplike_plus_master_as, without the terminal-moment hypothesis."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] {S : VardimReal.Spec C} {D T : ℕ}
  (E : VardimReal.ClassSeeds S D T) {L : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram E.body T L p →
  ∀ {ρ : C → ℝ}, (∀ c, 0 < ρ c) → ∀ rd : Fin S.M → Bool, E.BPLike rd →
  E.Covariance ρ ∧ ∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), VardimReal.JointRowPL f →
    (∫ h, f (fun b => E.encoded.alpha ρ b) (E.decode c (E.encoded.feedbackRow ρ T c h))
      ∂(E.encoded.feedbackHats ρ T)) = ∫ u, f (fun b => E.encoded.alpha ρ b) u ∂(E.rowLaw ρ c)
""",
)

VARDIM_FEEDBACK_INITIAL_WITNESS = Claim(
    name="vardim_feedback_initial_witness",
    used_by="Nondegenerate witness for vardim_feedback_initial_as_of_summable; no rule consumes it",
    statement=(
        "vardim_feedback_initial_as_of_summable is not vacuous: for cdc_bplike_plus_witness's program (x ~ "
        "N(1,1), v ~ N(0,1), theta = mean(x^2) fed back, g1 = W^T((1 + theta) v W x)) on widths n_0 = m + 1, n_1 "
        "alternating between m + 1 and 2 (m + 1), mean(g1^2) on class 0 tracks 18 (1 + m mod 2) a.s. under every "
        "coupling."
    ),
    terms=(),
    lean_identity="""
let E := VardimReal.VarDimWitness.seeds
let n := VardimReal.VarDimWitness.widths
(∃ L p, VardimReal.FeedbackPLProgram E.body 4 L p) ∧ E.BPLike VardimReal.VarDimWitness.rd ∧
(∀ i, E.mean 0 i = 1 ∧ E.cov 0 i i = 1) ∧
E.body.φ 3 ![0, 0, 1] ![0, 1, 1] ≠ E.body.φ 3 ![0, 0, 2] ![0, 1, 1] ∧
(∀ m, n m 0 = m + 1 ∧ n m 1 = (m + 1) * (1 + m % 2)) ∧
∀ {Ω : Type*} [MeasurableSpace Ω] (Pr : Measure Ω) (q : ∀ m, Ω → E.Sample (n m)),
  (∀ m, Measurable (q m)) → (∀ m, Pr.map (q m) = E.sampleLaw (n m)) →
  ∀ᵐ ω ∂Pr, Tendsto (fun m => E.average (n m) (q m ω) 0 (fun _ u => u 3 ^ 2) - 18 * (1 + m % 2 : ℕ)) atTop
    (𝓝 0)
""",
)

VARDIM_SHARED_INNOVATIONS_AS = Claim(
    name="vardim_shared_innovations_as",
    used_by="No rule consumes this claim",
    statement=(
        "Shared-innovation coupling: for moment-free forward programs with "
        "constant initial vectors and Borel controlled gates (TP1's class [L:479]), each continuous at almost every "
        "point of the limit law of the rows it reads (L_k ξ, ξ ~ N(0, I), L_k = `refFactor`), every profile n reads "
        "the first max_c n_c rows of one shared i.i.d. Gaussian innovation sequence through a Cholesky resampling "
        "(the coupling is on the G-var history, not on the weight draws), so each profile's marginal is the exact "
        "program law (conjunct 1). Off one null set, for every class and "
        "every Borel controlled test continuous a.e. under the class limit row, the class average converges as the "
        "minimum width grows (∀ᵐ before ∀ψ, with conjunct 1, excludes the per-test quantile coupling). Rank-free: only ΛΛᵀ of the sample Cholesky factors converges. Versus TP1 [L:3771, "
        "L:3811]: (+) the whole width lattice, no ratio or summability condition; (−) maps and tests continuous a.e. "
        "under the limit law (some bounded Borel test can fail even here: vardim_borel_shared_lattice_failure); "
        "(≠) coupling: TP1's product space [L:4102-4113] makes it false (vardim_slow_min_not_as)."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} (P : VardimReal.Forward.MeasProgram S T) (hf : S.Forward T)
  (hφ : ∀ k < T, Programs.Measurable.Controlled fun u : Fin k → ℝ => S.σ k * S.φ k 0 u)
  (hφc : ∀ k < T, ∀ᵐ ξ ∂Programs.stdPi k,
    ContinuousAt (fun u => S.rowInput u k) (Programs.mv (VardimReal.Forward.refFactor S T k) ξ)),
  (∀ n : C → ℕ, (∀ b, 0 < n b) →
    (VardimReal.Forward.sharedLaw T).map (VardimReal.Forward.sharedHistory S n) =
      (VardimReal.law S n).map (fun W => VardimReal.execute S n W T)) ∧
  ∀ᵐ E ∂VardimReal.Forward.sharedLaw T, ∀ (c : C) (ψ : (Fin T → ℝ) → ℝ),
    Measurable ψ → Programs.Measurable.Controlled ψ →
    (∀ᵐ ξ ∂Programs.stdPi T, ContinuousAt ψ fun t : Fin T =>
      if S.outputClass t = c then Programs.mv (VardimReal.Forward.refFactor S T T) ξ t else 0) →
    ∀ ε > 0, ∃ N : ℕ, ∀ n : C → ℕ,
      N ≤ VardimReal.minDim n →
      |VardimReal.empiricalAverage S n (VardimReal.Forward.sharedHistory S n E) c ψ -
        S.realLimit (fun _ => 1) c ψ| < ε
""",
)

VARDIM_GAUSSIAN_SHARED_INNOVATIONS_AS = Claim(
    name="vardim_gaussian_shared_innovations_as",
    used_by="No rule consumes this claim",
    statement=(
        "The pseudo-Lipschitz case of vardim_shared_innovations_as (PL gates and tests; no Borel or a.e.-continuous "
        "maps), with independent Gaussian input rows of any within-class mean and covariance, singular allowed (R2), "
        "drawn as extra innovation columns of the shared-innovation construction. Conjunct 1 is only the "
        "scalar-average law: at every positive profile, for each "
        "class and test, the coupled class average has the law of the native class average; no joint law of "
        "histories is identified. One null set serves every class, pseudo-Lipschitz test and width profile at "
        "once (∀ᵐ before ∀ψ, with conjunct 1, excludes the per-test quantile coupling). Off that null set every test converges to "
        "TP1's E ψ(Z^c) (Z^c = `limitRow` = (μ^c, 0) + Bξ with the [L:3806] covariance, see "
        "vardim_borel_gaussian_forward_rate), uniformly over the width lattice."
    ),
    terms=(),
    lean_identity=f"""
∀ {{C : Type}} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C) {{T : ℕ}}
  (I : VardimReal.GaussianInputs C) (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) (hf : S.Forward T)
  (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p),
  (∀ (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ), (∃ (Lψ : ℝ) (pψ : ℕ), Limits.PseudoLipschitz ψ Lψ pψ) →
    ∀ n : C → ℕ, (∀ b, 0 < n b) →
    (VardimReal.Forward.sharedLaw (I.d + T)).map (fun E => VardimReal.empiricalAverage (I.encoded S φ) n
      (VardimReal.Forward.sharedHistory (I.encoded S φ) n E) c (I.encodedTest c ψ)) =
    (I.inputLaw S n).map (I.inputAverage S φ n c ψ)) ∧
  ∀ᵐ E ∂VardimReal.Forward.sharedLaw (I.d + T), ∀ (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ),
    (∃ (Lψ : ℝ) (pψ : ℕ), Limits.PseudoLipschitz ψ Lψ pψ) → ∀ ε > 0, ∃ N : ℕ, ∀ n : C → ℕ,
      N ≤ VardimReal.minDim n →
      |VardimReal.empiricalAverage (I.encoded S φ) n (VardimReal.Forward.sharedHistory (I.encoded S φ) n E) c
          (I.encodedTest c ψ) - {_GAUSS_CENTRE}| < ε
""",
)

VARDIM_SHARED_VS_PRODUCT = Claim(
    name="vardim_shared_vs_product",
    used_by="Nondegenerate witness for vardim_gaussian_shared_innovations_as; no rule consumes it",
    statement=(
        "The coupling decides TP1's almost-sure claim: for the two-layer ReLU program of vardim_slow_min_not_as "
        "(squared-output average, limit 1/2), TP1's product coupling slowMinProduct, whose k-th coordinate has law "
        "inputLaw (slowMinProfile k) by construction, fails almost surely along the slow schedule, while the "
        "shared-innovation construction has the same law at every profile and converges almost surely, "
        "on the whole width lattice and along that schedule."
    ),
    terms=(),
    lean_identity="""
(∀ᵐ ω ∂VardimRate.slowMinProduct VardimRate.slowMinTwoSpec, ¬ Tendsto (fun k =>
  VardimRate.slowMinInputs.inputAverage VardimRate.slowMinTwoSpec VardimRate.slowMinTwoGate
    (VardimRate.slowMinProfile k) (T := 2) false (fun u => u 2 ^ 2) (ω k)) atTop (𝓝 (1 / 2))) ∧
  (∀ n : Bool → ℕ, (∀ b, 0 < n b) →
    (VardimReal.Forward.sharedLaw (VardimRate.slowMinInputs.d + 2)).map (VardimRate.slowMinShared n) =
      (VardimRate.slowMinInputs.inputLaw VardimRate.slowMinTwoSpec n).map
        (VardimRate.slowMinInputs.inputAverage VardimRate.slowMinTwoSpec VardimRate.slowMinTwoGate n (T := 2)
          false (fun u => u 2 ^ 2))) ∧
  ∀ᵐ E ∂VardimReal.Forward.sharedLaw (VardimRate.slowMinInputs.d + 2),
    (∀ ε > 0, ∃ N : ℕ, ∀ n : Bool → ℕ, N ≤ VardimReal.minDim n → |VardimRate.slowMinShared n E - 1 / 2| < ε) ∧
    Tendsto (fun k => VardimRate.slowMinShared (VardimRate.slowMinProfile k) E) atTop (𝓝 (1 / 2))
""",
)

VARDIM_SHARED_FEEDBACK_AS = Claim(
    name="vardim_shared_feedback_as",
    used_by="No rule consumes this claim",
    statement=(
        "vardim_shared_innovations_as's coupling with moment feedback (extension ours): for forward "
        "programs whose inputs φ_k(μ_{<k}, row) and moment maps ψ_b(μ_{<b}, row) are jointly pseudo-Lipschitz "
        "(FeedbackPLProgram; matrix reuse allowed, constant initial vectors), (1) every positive profile's coupled "
        "history, moments computed from it, has the exact program law; (2) the class average of the class rows is "
        "the history average with the moments prepended; (3) off one null set, for every class and pseudo-Lipschitz "
        "test, the class average converges to the ratio-free classRowLimit T 1 as the minimum width grows. "
        "Rank-free: a stage induction carries the moments with ΛΛᵀ. Versus TP3 [A:366-379] (setup [A:311], rank "
        "stability [A:103]): (+) no ratio limit, no rank stability; (−) forward only, PL (not [A:383-399]'s "
        "parameter-controlled maps), no initial scalars; (≠) the shared coupling, not TP1's product space, where "
        "[L:3771] fails (vardim_slow_min_not_as)."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C) {T : ℕ} {L : ℝ} {p : ℕ}
  (P : VardimReal.FeedbackPLProgram S T L p) (hf : S.Forward T),
  (∀ n : C → ℕ, (∀ b, 0 < n b) →
    (VardimReal.Forward.sharedLaw T).map (VardimReal.Forward.sharedHistory S n) =
      (VardimReal.law S n).map (fun W => VardimReal.execute S n W T)) ∧
  (∀ (n : C → ℕ) (c : C) (f : (Fin (T + T) → ℝ) → ℝ) (W : VardimReal.WIdx S n → ℝ),
    ProgramsModes.classAverage S T c n f W = VardimReal.empiricalAverage S n (VardimReal.execute S n W T) c
      (fun u => f (Fin.append (fun b : Fin T => VardimReal.moments S n (VardimReal.execute S n W T) b) u))) ∧
  ∀ᵐ E ∂VardimReal.Forward.sharedLaw T, ∀ (c : C) (f : (Fin (T + T) → ℝ) → ℝ) (Lf : ℝ) (pf : ℕ),
    Limits.PseudoLipschitz f Lf pf → ∀ ε > 0, ∃ N : ℕ, ∀ n : C → ℕ, N ≤ VardimReal.minDim n →
      |VardimReal.empiricalAverage S n (VardimReal.Forward.sharedHistory S n E) c (fun u => f (Fin.append
          (fun b : Fin T => VardimReal.moments S n (VardimReal.Forward.sharedHistory S n E) b) u)) -
        S.classRowLimit T (fun _ => 1) c f| < ε
""",
)

_RMS = "VardimReal.rmsVarSpec"

VARDIM_SHARED_FEEDBACK_WITNESS = Claim(
    name="vardim_shared_feedback_witness",
    used_by="Non-vacuity witness for vardim_shared_feedback_as; no rule consumes it",
    statement=(
        "A forward feedback program on two classes covered by vardim_shared_feedback_as: h⁰ = A·1 (class 0 to "
        "class 1), h¹ = B h⁰ and h² = B (h⁰ / √(max μ₁ 0 + 1)) (class 1 to class 0), μ₁ the class-1 mean of "
        "(h⁰)². It is jointly pseudo-Lipschitz (L = 2, degree 1), its third input reads μ₁ (moving μ₁ from its "
        "realised limit 1 to 0 changes it), and off one null set of the shared innovations every pseudo-Lipschitz class-row average converges "
        "to its ratio-free class-row limit on the whole width lattice."
    ),
    terms=(),
    lean_identity=f"""
VardimReal.FeedbackPLProgram {_RMS} 3 2 1 ∧ {_RMS}.Forward 3 ∧
  {_RMS}.inputClass 0 = false ∧ {_RMS}.outputClass 0 = true ∧ {_RMS}.inputClass 2 = true ∧
  {_RMS}.outputClass 2 = false ∧ {_RMS}.momentClass 1 = true ∧
  {_RMS}.φ 2 (fun _ => 1) (fun _ => 1) ≠ {_RMS}.φ 2 (fun _ => 0) (fun _ => 1) ∧
  ∀ᵐ E ∂VardimReal.Forward.sharedLaw 3, ∀ (c : Bool) (f : (Fin (3 + 3) → ℝ) → ℝ) (Lf : ℝ) (pf : ℕ),
    Limits.PseudoLipschitz f Lf pf → ∀ ε > 0, ∃ N : ℕ, ∀ n : Bool → ℕ, N ≤ VardimReal.minDim n →
      |VardimReal.empiricalAverage {_RMS} n (VardimReal.Forward.sharedHistory {_RMS} n E) c (fun u => f (Fin.append
          (fun b : Fin 3 => VardimReal.moments {_RMS} n (VardimReal.Forward.sharedHistory {_RMS} n E) b) u)) -
        {_RMS}.classRowLimit 3 (fun _ => 1) c f| < ε
""",
)

VARDIM_SHARED_INNOVATIONS_RATE = Claim(
    name="vardim_shared_innovations_rate",
    used_by="No rule consumes this claim",
    statement=(
        "Rate form of vardim_shared_innovations_as (exact program law at every profile by its "
        "first conjunct; extension ours), with its hypotheses: moment-free forward programs with constant initial "
        "vectors and Borel gates, controlled (TP1 [L:479]), "
        "each continuous at almost every point of the limit law of the rows it reads, and a Borel controlled test ψ "
        "continuous a.e. under the class limit row. For each class, ψ, ε > 0 and s, the outer probability (no "
        "measurability asserted) that some profile with min n ≥ N deviates by ≥ ε is ≤ K N⁻ˢ for all N ≥ 1; K exists, "
        "not explicit. No pivot or rank condition."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} (P : VardimReal.Forward.MeasProgram S T) (hf : S.Forward T)
  (hφ : ∀ k < T, Programs.Measurable.Controlled fun u : Fin k → ℝ => S.σ k * S.φ k 0 u)
  (hφc : ∀ k < T, ∀ᵐ ξ ∂Programs.stdPi k,
    ContinuousAt (fun u => S.rowInput u k) (Programs.mv (VardimReal.Forward.refFactor S T k) ξ))
  (c : C) (ψ : (Fin T → ℝ) → ℝ) (hψm : Measurable ψ) (hψ : Programs.Measurable.Controlled ψ)
  (hψc : ∀ᵐ ξ ∂Programs.stdPi T, ContinuousAt ψ fun t : Fin T =>
    if S.outputClass t = c then Programs.mv (VardimReal.Forward.refFactor S T T) ξ t else 0)
  (ε : ℝ) (hε : 0 < ε) (s : ℕ),
  ∃ K : ℝ≥0, ∀ N : ℕ, 1 ≤ N → VardimReal.Forward.sharedLaw T {E | ∃ n : C → ℕ, N ≤ VardimReal.minDim n ∧
    ε ≤ |VardimReal.empiricalAverage S n (VardimReal.Forward.sharedHistory S n E) c ψ -
      S.realLimit (fun _ => 1) c ψ|} ≤ (K : ℝ≥0∞) * ((N : ℝ≥0∞)⁻¹) ^ s
""",
)

_BOREL_CLASSES = ("Programs.Measurable.PolyBounded", "Programs.Measurable.Controlled")
_BOREL_PROGRAM = """∀ {{C : Type}} [DecidableEq C] (S : VardimReal.Spec C) {{T : ℕ}} [Fintype C] [hd_nonempty_classes : Nonempty C],
  (∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u) →
  ∀ (hr_measurable : ∀ k < T, Measurable fun u : Fin k → ℝ => S.σ k * S.φ k 0 u),
  S.Forward T → (∀ k < T, {cls} fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) →
  ∀ (c : C) (ψ : (Fin T → ℝ) → ℝ) (hr_measurable : Measurable ψ), {cls} ψ →"""
_BOREL_LIMIT = "S.realLimit (fun _ => 1) c ψ"


def _borel_rate(cls: str) -> str:
    return f"""({_BOREL_PROGRAM.format(cls=cls)} ∀ ε (hd_positive_tolerance : (0 : ℝ) < ε),
    ∀ s : ℕ, VardimReal.ProfileBound s fun n => VardimReal.law S n
      {{W | ε ≤ |VardimReal.empiricalAverage S n (VardimReal.execute S n W T) c ψ - {_BOREL_LIMIT}|}})"""


def _borel_as(cls: str) -> str:
    return f"""({_BOREL_PROGRAM.format(cls=cls)}
  ∀ (n : ℕ → C → ℕ) (hr_at_least_one_term : ∀ m b, 0 < n m b),
  ∀ s : ℕ, (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞ →
  ∀ {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ),
  ∀ (hr_measurable : ∀ m, Measurable (W m)), (∀ m, μ.map (W m) = VardimReal.law S (n m)) →
  ∀ᵐ ω ∂μ, Tendsto (fun m => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) (W m ω) T) c ψ)
    atTop (𝓝 ({_BOREL_LIMIT})))"""


def _borel_gaussian(cls: str) -> str:
    return f"""(∀ {{C : Type}} [DecidableEq C] (I : VardimReal.GaussianInputs C) (S : VardimReal.Spec C)
  (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) [Fintype C] [hd_nonempty_classes : Nonempty C] {{T : ℕ}}, S.Forward T →
  ∀ (hr_measurable : ∀ k < T, Measurable fun u => S.σ k * φ k u), (∀ k < T, {cls} fun u => S.σ k * φ k u) →
  let Z := I.limitRow S φ T
  (∀ c, ∃ B : Fin (I.d + T) → Fin (I.d + T) → ℝ, ∀ ξ, Z c ξ = Fin.append (I.classMean c) 0 + Programs.mv B ξ) ∧
  (∀ (c : C) (i j : Fin I.d), ∫ ξ, (Z c ξ (Fin.castAdd T i) - I.classMean c i) *
    (Z c ξ (Fin.castAdd T j) - I.classMean c j) ∂{_STD_PI} = ∑ l, I.classLoading c i l * I.classLoading c j l) ∧
  (∀ (c : C) (i : Fin I.d) (t : Fin T),
    ∫ ξ, (Z c ξ (Fin.castAdd T i) - I.classMean c i) * Z c ξ (Fin.natAdd I.d t) ∂{_STD_PI} = 0) ∧
  (∀ (c : C) (s t : Fin T), ∫ ξ, Z c ξ (Fin.natAdd I.d s) * Z c ξ (Fin.natAdd I.d t) ∂{_STD_PI} =
    if S.outputClass s = c ∧ S.mat s = S.mat t then S.σ s * S.σ t *
      ∫ ξ, φ s (fun i => Z (S.inputClass s) ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le I.d) i)) *
        φ t (fun i => Z (S.inputClass t) ξ (Fin.castLE (Nat.add_le_add_left t.isLt.le I.d) i)) ∂{_STD_PI}
    else 0) ∧
  ∀ (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ), Measurable ψ → {cls} ψ →
    Integrable (fun ξ => ψ (Z c ξ)) ({_STD_PI}) ∧ ∀ ε > (0 : ℝ), ∀ s : ℕ, VardimReal.ProfileBound s fun n =>
      I.inputLaw S n {{q | ε ≤ |I.inputAverage S φ n c ψ q - ∫ ξ, ψ (Z c ξ) ∂{_STD_PI}|}})"""


_BOREL_MODE = (
    "Versus TP1 [L:3771] the mode is weaker: a tail of every order at every profile, not a.s. convergence as all "
    "dimensions grow (along the minimum width TP1's a.s. mode fails under its product coupling: tp1 §9a#13, "
    "vardim_slow_min_not_as); a.s. follows on schedules with Σ (min n)⁻ˢ < ∞ (vardim_borel_as_of_summable). "
    "Order s uses moments of order 4s + 4. K is not explicit."
)

VARDIM_BOREL_FORWARD_RATE = Claim(
    name="vardim_borel_forward_rate",
    used_by="No rule consumes this claim",
    statement=(
        "Forward moment-free NETSOR programs at variable widths with constant initial vectors (TP1 [L:3771] without "
        "its Gaussian inputs, which vardim_borel_gaussian_forward_rate adds): every gate σ_k φ_k is Borel and either "
        "polynomially bounded, |f(u)| ≤ A(1 + ‖u‖)^p (class 𝒫, TP3's hypothesis), or controlled, |f(u)| ≤ "
        "A e^{B‖u‖^β} with 0 < β < 2 (class 𝒞, TP1 `defn:controlled` [L:479] with exponent 2 − ε, TP1's ε read in "
        "(0, 2); bounded functions are included); the test ψ is Borel and in the same class. Borel "
        "measurability, implicit in TP1, is a hypothesis; no continuity. For every ε > 0 there is K with "
        "P(|(1/n_c) Σ_i ψ(Z_i) − ℓ| ≥ ε) ≤ K (min n)⁻ˢ for every s at every positive width profile n, with no ratio or "
        "balance condition. ℓ = E ψ(Z_c), Z ~ N(0, Σ) the ratio-free Gaussian limit of TP1's recursion "
        "`eqn:extendedMuSigmaCDC` [L:3806] (`realLimit` at "
        "unit ratios; the regression limit law is identified with it for Borel gates). " + _BOREL_MODE
    ),
    terms=(),
    lean_identity=f"""
{_borel_rate(_BOREL_CLASSES[0])} ∧
{_borel_rate(_BOREL_CLASSES[1])}
""",
)

VARDIM_BOREL_AS_OF_SUMMABLE = Claim(
    name="vardim_borel_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "For the programs and tests of vardim_borel_forward_rate (class 𝒫 or 𝒞) and a width schedule with "
        "Σ_m (min n_m)⁻ˢ < ∞ for some s, the class average converges almost surely to TP1's limit under every "
        "coupling of the Gaussian matrix draws (Borel–Cantelli on the order-s tail). Schedules with Σ_m (min n_m)⁻ˢ "
        "divergent for every s are not covered; along the minimum width TP1's almost-sure mode fails under its product "
        "coupling (tp1 §9a#13)."
    ),
    terms=(),
    lean_identity=f"""
{_borel_as(_BOREL_CLASSES[0])} ∧
{_borel_as(_BOREL_CLASSES[1])}
""",
)

_POLY_PROFILE = "{n : C → ℕ // 0 < VardimReal.minDim n ∧ ∀ b, n b ≤ VardimReal.minDim n ^ D}"

VARDIM_CONTROLLED_AS_POLY_PROFILES = Claim(
    name="vardim_controlled_as_poly_profiles",
    used_by="No rule consumes this claim",
    statement=(
        "For the programs and tests of vardim_borel_forward_rate in class 𝒞 and any D, one draw per width profile "
        "with max n ≤ (min n)^D, under every coupling with exact marginals: almost surely the class average is "
        "within ε of TP1's limit at every such profile of large enough minimum width (Borel–Cantelli on the "
        "order-((D + 1)(|C| − 1) + 2) tail, polynomially many profiles per minimum width). Versus TP1 [L:3771, "
        "L:3811]: the a.s. mode holds on this polynomial-ratio sub-lattice, not on the whole lattice: there it fails "
        "under TP1's product coupling (vardim_slow_min_not_as, proved) and, for a bounded Borel test, even under "
        "shared innovations at profiles with max n ≈ e^{Θ(min n log min n)} (vardim_borel_shared_lattice_failure)."
    ),
    terms=(),
    lean_identity=_BOREL_PROGRAM.format(cls=_BOREL_CLASSES[1]) + f"""
  ∀ (D : ℕ) {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω)
    (W : ∀ n : {_POLY_PROFILE}, Ω → VardimReal.WIdx S n.val → ℝ),
  ∀ (hr_measurable : ∀ n, Measurable (W n)), (∀ n, μ.map (W n) = VardimReal.law S n.val) →
  ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : {_POLY_PROFILE}, N ≤ VardimReal.minDim n.val →
    |VardimReal.empiricalAverage S n.val (VardimReal.execute S n.val (W n ω) T) c ψ - {_BOREL_LIMIT}| < ε
""",
)

VARDIM_BOREL_GAUSSIAN_FORWARD_RATE = Claim(
    name="vardim_borel_gaussian_forward_rate",
    used_by="No rule consumes this claim",
    statement=(
        "vardim_borel_forward_rate with TP1's Gaussian input vectors [L:3763]: per class c the rows are i.i.d. "
        "N(μ^c, Σ^c), Σ^c = Λ_cΛ_cᵀ for any loading (singular allowed), read by the gates and the test through the "
        "affine decoder; gates σ_k φ_k and ψ Borel and in class 𝒫 or in class 𝒞 [L:479]. The centre is TP1's "
        "E ψ(Z^c), Z ~ N(μ^𝒞, Σ^𝒞) of `eqn:extendedMuSigmaCDC` [L:3806]: Z^c = `limitRow` = (μ^c, 0) + Bξ, "
        "ξ ~ N(0, I), with Cov(v) = Σ^c, v uncorrelated with the G-vars, and E Z^c_s Z^c_t = σ_sσ_t E φ_sφ_t(Z^c') "
        "for two class-c uses of one matrix of source class c', else 0; ψ(Z^c) is integrable. Versus TP1: Z^c lists "
        "every input and G-var, 0 off class c (TP1 lists class 𝒞 only); one ξ couples the classes (only each Z^c's "
        "law enters); σ per use (0 allowed) for TP1's σ_W per matrix; fan-in normalisation makes the forward limit "
        "ratio-free (`stage_eq_one`). " + _BOREL_MODE
    ),
    terms=(),
    lean_identity=f"""
{_borel_gaussian(_BOREL_CLASSES[0])} ∧
{_borel_gaussian(_BOREL_CLASSES[1])}
""",
)

def _borel_gaussian_as(cls: str) -> str:
    return f"""(∀ {{C : Type}} [DecidableEq C] (I : VardimReal.GaussianInputs C) (S : VardimReal.Spec C)
  (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) [Fintype C] [hd_nonempty_classes : Nonempty C] {{T : ℕ}}, S.Forward T →
  ∀ (hr_measurable : ∀ k < T, Measurable fun u => S.σ k * φ k u), (∀ k < T, {cls} fun u => S.σ k * φ k u) →
  ∀ (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ) (hr_measurable : Measurable ψ), {cls} ψ →
  ∀ (n : ℕ → C → ℕ) (hr_at_least_one_term : ∀ m b, 0 < n m b),
  ∀ s : ℕ, (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞ →
  ∀ {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (q : ∀ m, Ω → I.Rows (n m) × (VardimReal.WIdx S (n m) → ℝ)),
  ∀ (hr_measurable : ∀ m, Measurable (q m)), (∀ m, μ.map (q m) = I.inputLaw S (n m)) →
  ∀ᵐ ω ∂μ, Tendsto (fun m => I.inputAverage S φ (n m) c ψ (q m ω)) atTop (𝓝 ({_GAUSS_CENTRE})))"""


_STEP = "VardimRate.stepSpec"
_STEP_TEST = "(fun u : Fin 2 → ℝ => if 1 < u 1 then (1 : ℝ) else 0)"
_STEP_PROFILE = "(fun (m : ℕ) (c : Bool) => if c then (m + 1) ^ 2 else m + 1)"
_STEP_LIMIT = "(1 - Ops.normCdf (Real.sqrt 2))"

VARDIM_BOREL_STEP_WITNESS = Claim(
    name="vardim_borel_step_witness",
    used_by="Non-vacuity witness for vardim_borel_forward_rate and vardim_borel_as_of_summable; no rule consumes it",
    statement=(
        "A program outside the pseudo-Lipschitz theorems: x⁰ = 1 on the tested class, g⁰ = A x⁰ on the hidden "
        "class, g¹ = B 1{g⁰ > 0} back on the tested class, with the step gate not pseudo-Lipschitz. The class "
        "average of 1{g¹ > 1} is within ε of P(N(0, 1/2) > 1) = 1 − Φ(√2) except with probability ≤ K (min n)⁻ˢ "
        "for every s at every positive profile, and converges almost surely to it under every coupling of the widths "
        "(m + 1, (m + 1)²) for the tested and hidden classes. The identity certifies the theorems' hypotheses "
        "(moment-free, Borel, forward, class 𝒫 gates and test)."
    ),
    terms=(),
    lean_identity=f"""
{_STEP}.inputClass 0 = false ∧ {_STEP}.outputClass 0 = true ∧ {_STEP}.inputClass 1 = true ∧
  {_STEP}.outputClass 1 = false ∧ {_STEP}.mat 0 ≠ {_STEP}.mat 1 ∧ (∀ k, {_STEP}.tr k = false ∧ {_STEP}.σ k = 1) ∧
  {_STEP}.φ = (fun k _ => VardimRate.stepGate k) ∧
  VardimRate.stepGate 0 = (fun _ => 1) ∧ (∀ u : Fin 1 → ℝ, VardimRate.stepGate 1 u = if 0 < u 0 then 1 else 0) ∧
  (¬ ∃ L p, Limits.PseudoLipschitz (VardimRate.stepGate 1) L p) ∧ VardimReal.Forward.MeasProgram {_STEP} 2 ∧
  {_STEP}.Forward 2 ∧ (∀ k (hd_program_index : k < 2), Programs.Measurable.PolyBounded fun u : Fin k → ℝ => {_STEP}.σ k * {_STEP}.φ k 0 u) ∧
  Measurable {_STEP_TEST} ∧ Programs.Measurable.PolyBounded {_STEP_TEST} ∧
  (∀ ε (hd_positive_tolerance : (0 : ℝ) < ε), ∀ s : ℕ, VardimReal.ProfileBound s fun n => VardimReal.law {_STEP} n {{W | ε ≤
    |VardimReal.empiricalAverage {_STEP} n (VardimReal.execute {_STEP} n W 2) false {_STEP_TEST} - {_STEP_LIMIT}|}}) ∧
  ∀ {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx {_STEP} ({_STEP_PROFILE} m) → ℝ),
    ∀ (hr_measurable : ∀ m, Measurable (W m)), (∀ m, μ.map (W m) = VardimReal.law {_STEP} ({_STEP_PROFILE} m)) →
    ∀ᵐ ω ∂μ, Tendsto (fun m => VardimReal.empiricalAverage {_STEP} ({_STEP_PROFILE} m)
      (VardimReal.execute {_STEP} ({_STEP_PROFILE} m) (W m ω) 2) false {_STEP_TEST}) atTop (𝓝 {_STEP_LIMIT})
""",
)

_GI = "VardimRate.gaussStepInputs"
_GS = "VardimRate.gaussStepSpec"
_GG = "VardimRate.gaussStepGate"
_GT = "VardimRate.gaussStepTest"
_GLIMIT = "(2 - Ops.normCdf (Real.sqrt 2))"

VARDIM_BOREL_GAUSSIAN_WITNESS = Claim(
    name="vardim_borel_gaussian_witness",
    used_by=("Non-vacuity witness for vardim_borel_gaussian_forward_rate and vardim_borel_gaussian_as_of_summable; "
             "no rule consumes it"),
    statement=(
        "Three input coordinates: class true holds coordinate 0 (mean 1, loading 1), class false holds coordinates "
        "1 and 2 (mean 2 each) with the singular loading block [[1, 1], [1, 1]]. One matrix maps the class-true "
        "input row through the step 1{u₀ > 1} (Borel, bounded, not continuous) to a class-false G-var g = ξ₃/√2. "
        "On the class-false limit row u₀ = 0 (class masking) and u₁ = u₂ = 2 + ξ₁ + ξ₂ (the singular block), so "
        "the test u₀ + 1{u₁ ≥ u₂} + 1{g > 1}, not continuous on the tie set {u₁ = u₂}, has centre "
        "E ψ(Z^false) = 0 + 1 + (1 − Φ(√2)) = 2 − Φ(√2), evaluated from `limitRow`: the singular-block conjuncts "
        "are what put all the limit mass on that discontinuity. The class-false average of the test is within ε "
        "of the centre except with probability ≤ K (min n)⁻ˢ for every s at every positive profile, and converges "
        "almost surely to it under every coupling of input rows and matrix draws at widths (class false m + 1, "
        "class true (m + 1)²). The identity "
        "certifies the 𝒫 conjunct of vardim_borel_gaussian_forward_rate and vardim_borel_gaussian_as_of_summable "
        "(polynomially bounded gates and test, class 𝒫); it has no 𝒞 conjunct, so the controlled-class half is "
        "not witnessed."),
    terms=(),
    lean_identity=f"""
{_GI}.mean ≠ 0 ∧ ({_GI}.classLoading false).submatrix ![1, 2] ![1, 2] ≠ 0 ∧
  (({_GI}.classLoading false).submatrix ![1, 2] ![1, 2]).det = 0 ∧ {_GI}.cls 0 ≠ {_GI}.cls 1 ∧ {_GS}.Forward 1 ∧
  (∀ k (hd_program_index : k < 1), Measurable fun u => {_GS}.σ k * {_GG} k u) ∧
  (∀ k (hd_program_index : k < 1), Programs.Measurable.PolyBounded fun u => {_GS}.σ k * {_GG} k u) ∧
  Measurable {_GT} ∧ Programs.Measurable.PolyBounded {_GT} ∧ ¬ Continuous ({_GG} 0) ∧ ¬ Continuous {_GT} ∧
  ∫ ξ, {_GT} ({_GI}.limitRow {_GS} {_GG} 1 false ξ) ∂Programs.stdPi ({_GI}.d + 1) = {_GLIMIT} ∧
  (∀ ε (hd_positive_tolerance : (0 : ℝ) < ε), ∀ s : ℕ, VardimReal.ProfileBound s fun n => {_GI}.inputLaw {_GS} n
    {{q | ε ≤ |{_GI}.inputAverage {_GS} {_GG} n false {_GT} q - {_GLIMIT}|}}) ∧
  ∀ {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω)
    (q : ∀ m, Ω → {_GI}.Rows ({_STEP_PROFILE} m) × (VardimReal.WIdx {_GS} ({_STEP_PROFILE} m) → ℝ)),
    ∀ (hr_measurable : ∀ m, Measurable (q m)), (∀ m, μ.map (q m) = {_GI}.inputLaw {_GS} ({_STEP_PROFILE} m)) →
    ∀ᵐ ω ∂μ, Tendsto (fun m => {_GI}.inputAverage {_GS} {_GG} ({_STEP_PROFILE} m) false {_GT} (q m ω))
      atTop (𝓝 {_GLIMIT})
""",
)

VARDIM_SHARED_STEP_WITNESS = Claim(
    name="vardim_shared_step_witness",
    used_by="Non-vacuity witness for vardim_shared_innovations_as beyond continuous maps; no rule consumes it",
    statement=(
        "vardim_borel_step_witness's program under shared-innovation coupling: the gate 1{g⁰ > 0} "
        "and the test 1{g¹ > 1} are not continuous, but the reference rows read g⁰ = ξ₀ and g¹ = ξ₁/√2, so each is "
        "continuous at almost every point of its limit law. Off one null set of the shared innovations the class "
        "average of 1{g¹ > 1} converges to 1 − Φ(√2) uniformly over the whole width lattice. The identity certifies "
        "vardim_shared_innovations_as's hypotheses (moment-free, Borel, forward, class 𝒞 gates and test)."
    ),
    terms=(),
    lean_identity=f"""
VardimReal.Forward.MeasProgram {_STEP} 2 ∧ {_STEP}.Forward 2 ∧
  (∀ k < 2, Programs.Measurable.Controlled fun u : Fin k → ℝ => {_STEP}.σ k * {_STEP}.φ k 0 u) ∧
  Measurable {_STEP_TEST} ∧ Programs.Measurable.Controlled {_STEP_TEST} ∧
  ¬ Continuous (VardimRate.stepGate 1) ∧ ¬ Continuous {_STEP_TEST} ∧
  VardimReal.Forward.refFactor {_STEP} 2 1 0 0 = 1 ∧ VardimReal.Forward.refFactor {_STEP} 2 2 1 0 = 0 ∧
  VardimReal.Forward.refFactor {_STEP} 2 2 1 1 = Real.sqrt (1 / 2) ∧
  (∀ k < 2, ∀ᵐ ξ ∂Programs.stdPi k, ContinuousAt (fun u => {_STEP}.rowInput u k)
    (Programs.mv (VardimReal.Forward.refFactor {_STEP} 2 k) ξ)) ∧
  (∀ᵐ ξ ∂Programs.stdPi 2, ContinuousAt {_STEP_TEST} fun t : Fin 2 =>
    if {_STEP}.outputClass t = false then Programs.mv (VardimReal.Forward.refFactor {_STEP} 2 2) ξ t else 0) ∧
  ∀ᵐ E ∂VardimReal.Forward.sharedLaw 2, ∀ ε > 0, ∃ N : ℕ, ∀ n : Bool → ℕ, N ≤ VardimReal.minDim n →
    |VardimReal.empiricalAverage {_STEP} n (VardimReal.Forward.sharedHistory {_STEP} n E) false {_STEP_TEST} -
      {_STEP_LIMIT}| < ε
""",
)

VARDIM_BOREL_GAUSSIAN_AS_OF_SUMMABLE = Claim(
    name="vardim_borel_gaussian_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "For the programs and tests of vardim_borel_gaussian_forward_rate (Gaussian inputs, class 𝒫 or 𝒞) and a "
        "width schedule with Σ_m (min n_m)⁻ˢ < ∞ for some s, the native class average converges almost surely to "
        "TP1's E ψ(Z^c) (Z^c = `limitRow`, [L:3806]) under every coupling of the input rows and matrix draws with "
        "the program's marginals (Borel–Cantelli on the order-s tail). Other schedules are not covered; along the minimum "
        "width TP1's almost-sure mode fails under its product coupling (tp1 §9a#13)."
    ),
    terms=(),
    lean_identity=f"""
{_borel_gaussian_as(_BOREL_CLASSES[0])} ∧
{_borel_gaussian_as(_BOREL_CLASSES[1])}
""",
)


_BOREL_TR = """∀ {C : Type} [Fintype C] [hd_nonempty_classes : Nonempty C] [DecidableEq C] (S : VardimReal.Spec C) {T : ℕ},
  (∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u) →
  ∀ (hr_measurable : ∀ k < T, Measurable fun u : Fin k → ℝ => S.σ k * S.φ k 0 u),
  (∀ k < T, Programs.Measurable.PolyBounded fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) →
  ∀ (c : C) (ψ : (Fin T → ℝ) → ℝ) (hr_measurable : Measurable ψ), Programs.Measurable.PolyBounded ψ →"""

VARDIM_BOREL_LOCAL_RATE = Claim(
    name="vardim_borel_local_rate",
    used_by="No rule consumes this claim",
    statement=(
        "Moment-free NETSOR⊤ programs at variable widths with any transposes and matrix reuse, Borel polynomially "
        "bounded gates σ_k φ_k and test ψ (no continuity); weights i.i.d. N(0, 1) with the factor 1/√n_source in "
        "both orientations. For ratios ρ ∈ (0, ∞)^C, ε > 0 and every s there are a neighbourhood U of ρ/min ρ and "
        "K ≥ 0 with P(|(1/n_c) Σ_i ψ(Z_i) − realLimit ρ c ψ| ≥ ε) ≤ K (min n)⁻ˢ at every positive profile n with "
        "n/min n ∈ U (Z_i: row i of the G-vars, other classes set to 0). realLimit is the expectation under TP3's "
        "`defn:ZVarDim` [A:321-352]: for a use B of the matrix A (B = A or Aᵀ), hats with covariance t_B E[X X'], "
        "t_B = ρ of B's fan-in class over ρ_in(A), with in and out read in A's orientation (1 for A, "
        "ρ_out(A)/ρ_in(A) for Aᵀ), and Ż = Σ a_i Y_i, a = γ_B⁻¹ C⁺ b (ZDot read as "
        "`rem:ExpectationPartialDerVarDim` [A:346-352], tp3 §9a#20). Ż can be nonzero (vardim_borel_witness), so "
        "the law need not be TP2's Gaussian N(μ, Σ). Versus TP2 "
        "[F:520-541] and TP3 [A:356-364]: not only BP-like; no input G-vars or input vectors; a tail of every order, "
        "uniform near ρ, in place of almost-sure convergence (vardim_borel_ratio_tendsto)."
    ),
    terms=(),
    lean_identity=f"""
{_BOREL_TR}
  ∀ (ρ : C → ℝ), (∀ b, 0 < ρ b) → ∀ ε (hd_positive_tolerance : (0 : ℝ) < ε), ∀ s : ℕ,
  ∃ U ∈ 𝓝 fun b => ρ b / Finset.univ.inf' Finset.univ_nonempty ρ, ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, (∀ b, 0 < n b) →
    VardimRate.minimumRatios n ∈ U →
    VardimReal.law S n {{W | ε ≤ |VardimRate.executedAverage S n c ψ W - S.realLimit ρ c ψ|}}
      ≤ ENNReal.ofReal (K * (VardimReal.minDim n : ℝ) ^ (-(s : ℤ)))
""",
)

VARDIM_BOREL_BALANCED_RATE = Claim(
    name="vardim_borel_balanced_rate",
    used_by="No rule consumes this claim",
    statement=(
        "vardim_borel_local_rate made uniform on each balanced box (min n ≤ n_b ≤ R min n): one K with "
        "P(|(1/n_c) Σ_i ψ(Z_i) − realLimit (n/min n) c ψ| ≥ ε) ≤ K (min n)⁻ˢ at every profile of the box; the "
        "centre moves with the profile. Versus TP2 `thm:netsorMasterTheoremVarDim` [F:520-541] and TP3 "
        "`thm:NetsorTMasterTheoremVarDim` [A:356-364]: the same gate and test class (Borel, polynomially "
        "bounded). Stronger: not only BP-like (vs TP2), a tail of every order, no ratio convergence needed. Weaker: "
        "no input G-vars or input vectors, and a rate in probability in place of almost-sure convergence. Centre: "
        "TP3's `defn:ZVarDim` expectation at the profile's ratios, not TP2's N(μ, Σ)."
    ),
    terms=(),
    lean_identity=f"""
{_BOREL_TR}
  ∀ (R ε : ℝ) (hd_positive_tolerance : 0 < ε), ∀ s : ℕ, ∃ K : ℝ, 0 ≤ K ∧
    ∀ n : C → ℕ, VardimReal.Balanced n R (VardimReal.minDim n) →
    VardimReal.law S n {{W | ε ≤
      |VardimRate.executedAverage S n c ψ W - S.realLimit (VardimRate.minimumRatios n) c ψ|}} ≤
      ENNReal.ofReal (K * (VardimReal.minDim n : ℝ) ^ (-(s : ℤ)))
""",
)

VARDIM_BOREL_BALANCED_AS_OF_SUMMABLE = Claim(
    name="vardim_borel_balanced_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "On a balanced schedule with Σ_m (min n_m)⁻ˢ < ∞ for some s, the class average of "
        "vardim_borel_balanced_rate tracks its moving centre realLimit (n_m/min n_m) almost surely under every "
        "coupling of the draws, even when the ratios oscillate. Versus vardim_borel_as_of_summable: transposes, "
        "but class 𝒫 only, balanced schedules and a moving centre (there the forward limit is ratio-free). Versus "
        "TP2 [F:520-541] and TP3 [A:356-364]: summability replaces ratio convergence; balanced schedules without "
        "summability are not covered (the slow-min failure, vardim_slow_min_not_as, is for unbalanced schedules)."
    ),
    terms=(),
    lean_identity=f"""
{_BOREL_TR}
  ∀ (R : ℝ) (n : ℕ → C → ℕ), (∀ m, VardimReal.Balanced (n m) R (VardimReal.minDim (n m))) →
  ∀ s : ℕ, (∑' m, ((VardimReal.minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞ →
  ∀ {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ),
  ∀ (hr_measurable : ∀ m, Measurable (W m)), (∀ m, μ.map (W m) = VardimReal.law S (n m)) →
  ∀ᵐ ω ∂μ, Tendsto (fun m => VardimRate.executedAverage S (n m) c ψ (W m ω) -
    S.realLimit (VardimRate.minimumRatios (n m)) c ψ) atTop (𝓝 0)
""",
)

VARDIM_BOREL_RATIO_TENDSTO = Claim(
    name="vardim_borel_ratio_tendsto",
    used_by="No rule consumes this claim",
    statement=(
        "For the programs and tests of vardim_borel_local_rate along any schedule with n_c/w → ρ_c > 0 for every "
        "class (any normaliser w, no monotonicity): if w → ∞ the class average converges in probability to "
        "realLimit ρ c ψ, and if Σ_m w_m⁻ˢ < ∞ for some s it converges almost surely under every coupling. This is "
        "the schedule and limit of TP2 [F:520-541] and TP3 [A:356-364] (TP3's `defn:ZVarDim` at ρ); the "
        "almost-sure mode without summability is not covered (the slow-min failure, vardim_slow_min_not_as, tp1 "
        "§9a#13, is for unbalanced schedules). No input G-vars or input vectors."
    ),
    terms=(),
    lean_identity=f"""
{_BOREL_TR}
  ∀ (ρ : C → ℝ), (∀ b, 0 < ρ b) → ∀ (n : ℕ → C → ℕ) (w : ℕ → ℝ),
  (∀ b, Tendsto (fun m => (n m b : ℝ) / w m) atTop (𝓝 (ρ b))) →
  (Tendsto w atTop atTop → Programs.CvP (fun m => VardimReal.law S (n m))
    (fun m => VardimRate.executedAverage S (n m) c ψ) (S.realLimit ρ c ψ)) ∧
  ∀ s : ℕ, (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ∞ →
  ∀ {{Ω : Type*}} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ),
  ∀ (hr_measurable : ∀ m, Measurable (W m)), (∀ m, μ.map (W m) = VardimReal.law S (n m)) →
  ∀ᵐ ω ∂μ, Tendsto (fun m => VardimRate.executedAverage S (n m) c ψ (W m ω)) atTop (𝓝 (S.realLimit ρ c ψ))
""",
)

VARDIM_BOREL_REALLIMIT_CONTINUOUS = Claim(
    name="vardim_borel_reallimit_continuous",
    used_by="No rule consumes this claim",
    statement=(
        "For the programs and tests of vardim_borel_local_rate, ρ ↦ realLimit ρ c ψ is continuous on (0, ∞)^C "
        "although the gates and the test are only Borel: two order-one tails at one profile near ρ pin the centres "
        "together. TP2 [F:520-541] and TP3 [A:356-364] state no continuity in the ratios."
    ),
    terms=(),
    lean_identity=f"""
{_BOREL_TR}
  ContinuousOn (fun ρ => S.realLimit ρ c ψ) {{ρ | ∀ b, 0 < ρ b}}
""",
)

_TSPEC = "VardimRate.transposeSpec"
_TSPEC_TEST = "(fun u : Fin 2 → ℝ => u 1)"
_TPROF = "(fun b : Bool => if b then 2 * (m + 1) else m + 1)"

VARDIM_BOREL_WITNESS = Claim(
    name="vardim_borel_witness",
    used_by="Non-vacuity witness for vardim_borel_local_rate and vardim_borel_balanced_rate; no rule consumes it",
    statement=(
        "A Borel program outside the pseudo-Lipschitz and BP-like theorems: x⁰ = 1 on class false, g⁰ = A x⁰ on "
        "class true, g¹ = Aᵀ 1{g⁰ > 0} back on class false, one matrix in both orientations and a step gate that "
        "is not pseudo-Lipschitz; its Ż ≠ 0, so it is outside TP2's BP-like Gaussian limit. realLimit ρ of the "
        "class-false average of g¹ is (ρ_true/ρ_false)/√(2π) at every ρ > 0 (the Ż term), and on every balanced "
        "box the average is within ε of (n_true/n_false)/√(2π) except with probability ≤ K (min n)⁻ˢ. The program "
        "and test meet every hypothesis of vardim_borel_balanced_rate (moment-free, Borel, polynomially bounded), "
        "and the profiles (n_false, n_true) = (m + 1, 2(m + 1)) lie in the box R = 2 at every minimum width. The "
        "test, u ↦ u₁, is continuous; vardim_borel_step_witness carries a discontinuous test (forward only)."
    ),
    terms=(),
    lean_identity=f"""
{_TSPEC}.inputClass 0 = false ∧ {_TSPEC}.outputClass 0 = true ∧ {_TSPEC}.inputClass 1 = true ∧
  {_TSPEC}.outputClass 1 = false ∧ {_TSPEC}.mat 0 = {_TSPEC}.mat 1 ∧ {_TSPEC}.tr 0 = false ∧ {_TSPEC}.tr 1 = true ∧
  (∀ k, {_TSPEC}.σ k = 1) ∧ {_TSPEC}.φ = (fun k _ => VardimRate.stepGate k) ∧
  VardimRate.stepGate 0 = (fun _ => 1) ∧ (∀ u : Fin 1 → ℝ, VardimRate.stepGate 1 u = if 0 < u 0 then 1 else 0) ∧
  (¬ ∃ L p, Limits.PseudoLipschitz (VardimRate.stepGate 1) L p) ∧
  (∀ k (hd_program_index : k < 2), ∀ μ μ' u, {_TSPEC}.φ k μ u = {_TSPEC}.φ k μ' u) ∧
  (∀ k (hd_program_index : k < 2), Measurable fun u : Fin k → ℝ => {_TSPEC}.σ k * {_TSPEC}.φ k 0 u) ∧
  (∀ k (hd_program_index : k < 2), Programs.Measurable.PolyBounded fun u : Fin k → ℝ => {_TSPEC}.σ k * {_TSPEC}.φ k 0 u) ∧
  Measurable {_TSPEC_TEST} ∧ Programs.Measurable.PolyBounded {_TSPEC_TEST} ∧
  (∀ m : ℕ, VardimReal.Balanced {_TPROF} 2 (VardimReal.minDim {_TPROF}) ∧ VardimReal.minDim {_TPROF} = m + 1) ∧
  (∀ ρ : Bool → ℝ, (∀ b, 0 < ρ b) →
    {_TSPEC}.realLimit ρ false {_TSPEC_TEST} = ρ true / ρ false / Real.sqrt (2 * Real.pi)) ∧
  ∀ (R ε : ℝ) (hd_positive_tolerance : 0 < ε), ∀ s : ℕ, ∃ K : ℝ, 0 ≤ K ∧
    ∀ n : Bool → ℕ, VardimReal.Balanced n R (VardimReal.minDim n) →
    VardimReal.law {_TSPEC} n {{W | ε ≤ |VardimRate.executedAverage {_TSPEC} n false {_TSPEC_TEST} W -
      (n true : ℝ) / n false / Real.sqrt (2 * Real.pi)|}} ≤ ENNReal.ofReal (K * (VardimReal.minDim n : ℝ) ^ (-(s : ℤ)))
""",
)

VARDIM_COMPANION_IDENTIFY = Claim(
    name="vardim_companion_identify",
    used_by="No rule reads it: interpreting source-normalized companion laws",
    statement=(
        "At positive transpose scales, assume regular scalar maps and Borel integrands polynomially bounded at the "
        "original population parameters. Diagonal rescaling of the companion recovers the original population law at "
        "every prefix, and the scalar vectors agree."
    ),
    terms=(),
    lean_identity="""
open BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_nonempty_classes : Nonempty C] {M L K : ℕ}
    (P : BorelFeedback.VarDim.Program C M L) (σ₀ σ : Fin M → ℝ), (∀ m, 0 < σ m) →
  (P.scalarRegular (sourceScales P σ) K ∧
    P.integrands (fun k g => Measurable g ∧
      Programs.Measurable.PolyBounded (fun u => g (u, (P.pop (sourceScales P σ) k).θ))) K) →
  ∀ k (hd_prefix_length : k ≤ K),
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).law.map (diagonal P σ₀ σ) =
      (P.pop (sourceScales P σ) k).law ∧
    ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).θ = (P.pop (sourceScales P σ) k).θ
""",
)

VARDIM_STEIN_DIRECT_NECESSITY = Claim(
    name="vardim_stein_direct_necessity",
    used_by="No rule reads it: a moment-free obstruction to a finite limit",
    statement=(
        "A direct read across opposite orientations admits a moment-free chain whose output mean has the law of the "
        "square-root input/output width ratio times an average of independent standard Gaussian squares. If the "
        "ratio and minimum width diverge, this mean diverges in probability, excluding tightness but not tracking a "
        "moving centre. If the cosine of the square-root ratio tends to +1 and −1 on two subsequences, the expected "
        "cosine averages have opposite nonzero limits. The phase subsequences are hypotheses."
    ),
    terms=(),
    lean_identity="""
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate in
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
    (U : Usage C M 0) {r k : ℕ}, U.Opp r k → r ∈ U.reads k →
    ChainAdmissible U [r,k] k ∧
    (∀ n : PosProfile C, (matsLaw M (Width n)).map (chainMean U [r,k] k n) =
      (stdPi (n.1 (U.skeleton.inputClass k))).map (fun x =>
        √((n.1 (U.skeleton.inputClass k) : ℝ) / n.1 (U.skeleton.outputClass k)) *
          winAvg (n.1 (U.skeleton.inputClass k)) (fun i => x i ^ 2))) ∧
    (∀ n, Tendsto (fun j => ((n j : PosProfile C).1 (U.skeleton.inputClass k) : ℝ) /
      (n j).1 (U.skeleton.outputClass k)) atTop atTop →
      Tendsto (fun j => minDim (n j).1) atTop atTop →
      (∀ B : ℝ, Tendsto (fun j => matsLaw M (Width (n j)) {W | chainMean U [r,k] k (n j) W ≤ B}) atTop (𝓝 0)) ∧
      CosOscillates U (r := r) (k := k) n)
""",
)

VARDIM_COUNTEREXAMPLE_6A = Claim(
    name="vardim_counterexample_6a",
    used_by="No rule reads it: why moving rank events alone do not ensure tracking",
    statement=(
        "A source-normalized program satisfies the restricted and test oscillation hypotheses throughout the "
        "balanced box of factor two. Its scalar centres are continuous and its test centre is zero. On a balanced "
        "schedule the moving rank event holds for every draw but a fixed test deviation has probability bounded away "
        "from zero."
    ),
    terms=(),
    lean_identity="""
open BorelFeedback.VarDim Programs VardimReal VardimReal.Forward VardimRate in
    ∃ (P : BorelFeedback.VarDim.Program (Fin 2) 3 4) (f : BorelFeedback.Row 6 × BorelFeedback.Row 4 → ℝ) (ε : ℝ) (η : ℝ≥0∞),
      0 < ε ∧ 0 < η ∧
      (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 6 ∧
        P.zeroOsc (P.balanced r) (P.classTest 1 f) ∧ P.realLimit (P.balanced r) 1 f = 0) ∧
      ContinuousOn (fun r => (P.pop (P.balanced r) 6).θ) (ratioBox 2) ∧
      (∀ j, let n := profile6A j
        n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 6 = Set.univ) ∧
      (∀ᶠ j in atTop, let n := profile6A j
        η ≤ matsLaw 3 (Width n) {W | ε ≤ |P.average .source n 1 f W|})
""",
)

VARDIM_COUNTEREXAMPLE_6B = Claim(
    name="vardim_counterexample_6b",
    used_by="No rule reads it: the quadratic growth restriction on rank-free tests",
    statement=(
        "For every real q > 2, the source-normalized spike program has linearly bounded gates, a degree-q observable "
        "and universal moving rank events along a balanced schedule. The moving population test diverges but is zero "
        "at the limiting ratio, while the finite average equals zero with probability tending to one."
    ),
    terms=(),
    lean_identity="""
open BorelFeedback.VarDim Programs VardimReal VardimReal.Forward VardimRate in
∀ q : ℝ, 2 < q →
    let α := (q-2)/(2*q)
    let P := program6B α
    let f := test6B q
    SpikeAdmissible α q ∧
    P.realLimit (P.balanced ![1,3/2]) 0 f = 0 ∧
    Tendsto (fun j => P.realLimit (P.balanced (minimumRatios (profile6B j).1)) 0 f) atTop atTop ∧
    (∀ j, let n := profile6B j
      n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 4 = Set.univ) ∧
    Tendsto (fun j => let n := profile6B j
      matsLaw 2 (Width n) {W | P.average .source n 0 f W = 0}) atTop (𝓝 1)
""",
)

VARDIM_COUNTEREXAMPLE_76 = Claim(
    name="vardim_counterexample_76",
    used_by="No rule reads it: why vector reads alone do not describe scalar feedback",
    statement=(
        "An input-normalized program with no vector-read refocusing derivation satisfies the exact hypotheses at "
        "zero edge weights for the last coordinate and its bounded hyperbolic tangent. All pivots are positive "
        "and both predicted means are zero. On a "
        "quadratic-versus-linear width schedule, the empirical mean diverges in probability while the empirical "
        "average of its hyperbolic tangent converges in probability to one."
    ),
    terms=(),
    lean_identity="""
open BorelFeedback.VarDim Programs VardimReal VardimReal.Forward VardimRate in
    ∃ (P : BorelFeedback.VarDim.Program (Fin 2) 2 4) (U : Usage (Fin 2) 2 0),
      U.skeleton.mat = P.mat ∧ U.skeleton.tr = P.tr ∧
      U.skeleton.source = P.source ∧ U.skeleton.target = P.target ∧
      U.reads 0 = ∅ ∧ U.reads 1 = ∅ ∧ U.reads 2 = {0} ∧
      (∀ k < 3, ∀ r, U.Opp r k → IsEmpty (Derivation U k r)) ∧
      (∀ k < 3, ∀ (u v : BorelFeedback.Row k) (t : BorelFeedback.Row 4),
        (∀ j : Fin k, j.val ∈ U.reads k → u j = v j) → P.gate k u t = P.gate k v t) ∧
      ExactHyp P (P.edgeScales 0) 3 1 (fun x => x.1 2) ∧
      (∀ k < 3, 0 < P.pivot (P.edgeScales 0) k) ∧
      P.realLimit (P.edgeScales 0) 1 (fun x : BorelFeedback.Row 3 × BorelFeedback.Row 4 => x.1 2) = 0 ∧
      ExactHyp P (P.edgeScales 0) 3 1 (fun x => Real.tanh (x.1 2)) ∧
      (∀ x : BorelFeedback.Row 3 × BorelFeedback.Row 4, |Real.tanh (x.1 2)| ≤ 1) ∧
      P.realLimit (P.edgeScales 0) 1 (fun x : BorelFeedback.Row 3 × BorelFeedback.Row 4 => Real.tanh (x.1 2)) = 0 ∧
      (∀ B : ℝ, Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | P.average .input n 1 (fun x : BorelFeedback.Row 3 × BorelFeedback.Row 4 => x.1 2) W ≤ B}) atTop (𝓝 0)) ∧
      (∀ ε > (0 : ℝ), Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | ε ≤
          |P.average .input n 1 (fun x : BorelFeedback.Row 3 × BorelFeedback.Row 4 => Real.tanh (x.1 2)) W - 1|}) atTop (𝓝 0))
""",
)

VARDIM_STEIN_MONOMIAL_NECESSITY = Claim(
    name="vardim_stein_monomial_necessity",
    used_by="No rule reads it: a moment-free obstruction to tightness",
    statement=(
        "Every refocusing tree admits a moment-free chain. Its expected output mean dominates the product of the "
        "square roots of the closing width ratios. The absolute mean exceeds or equals half the product with "
        "probability bounded below by a positive constant depending on the tree. Product divergence excludes "
        "tightness and a finite limit, not tracking a moving centre. A positive class exponent gives a "
        "quadratic-width schedule with divergent product; the root ratio diverges on that schedule if the class is "
        "its input and the endpoints differ."
    ),
    terms=(),
    lean_identity="""
open BorelFeedback.VarDim Programs VardimReal VardimReal.Forward VardimRate in
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
    (U : Usage C M 0) {k r : ℕ} (T : Refocusing U k r),
    ChainAdmissible U T.chain k ∧
    (∀ n : PosProfile C, Refocusing.monomial U T n ≤ ∫ W, chainMean U T.chain k n W ∂matsLaw M (Width n)) ∧
    (∀ n : PosProfile C, (1 : ℝ≥0∞) / (16 * 9 ^ (2*T.right.length-1)) ≤
      matsLaw M (Width n) {W | Refocusing.monomial U T n / 2 ≤ |chainMean U T.chain k n W|}) ∧
    (∀ n, Tendsto (fun j => Refocusing.monomial U T (n j)) atTop atTop →
      ¬ ScheduleTight n (fun j => chainMean U T.chain k (n j))) ∧
    (∀ a, 0 < Refocusing.exponent U T a →
      Tendsto (fun j => Refocusing.monomial U T (wideClass a j)) atTop atTop) ∧
    (∀ a b, U.skeleton.edge k = (a,b) → a ≠ b → 0 < Refocusing.exponent U T a →
      Tendsto (fun j => ((wideClass a j).1 a : ℝ) / (wideClass a j).1 b) atTop atTop ∧
      ¬ ScheduleTight (wideClass a) (fun j => chainMean U T.chain k (wideClass a j)))
""",
)

VARDIM_TRANSPOSE_SPIKE_DEGREE = Claim(
    name="vardim_transpose_spike_degree",
    used_by="Degree count behind the sharp transpose exponent; no rule consumes it",
    statement=(
        "Spike degrees of the conditioned row maps: MatMul t refocuses h^{r-1} for r ∈ refocus t and "
        "h^t reads g^r for r ∈ reads t, so degrees grow by p + 1 at most once per two MatMuls. β* = min(1, "
        "(p+1)^-⌊D/2⌋, 2/((p_out+1)(p+1)^⌊(D-1)/2⌋)) is proved by `vardim_beta_star_rate` and `vardim_beta_star_sharp`."),
    terms=(),
    lean_identity="""
∀ (p : ℕ) (refocus reads : ℕ → Finset ℕ) (dg dh : ℕ → ℕ),
  (∀ t r, r ∈ refocus t → 1 ≤ r ∧ r < t) → (∀ t r, r ∈ reads t → 1 ≤ r ∧ r ≤ t) → dh 0 = 0 →
  (∀ t, 1 ≤ t → dg t ≤ max 1 ((refocus t).sup fun r => dh (r - 1))) →
  (∀ t, 1 ≤ t → dh t ≤ (p + 1) * (reads t).sup dg) →
  ∀ t, 1 ≤ t → dg t ≤ (p + 1) ^ ((t - 1) / 2) ∧ dh t ≤ (p + 1) ^ ((t + 1) / 2)
""",
)

VARDIM_TRANSPOSE_REFOCUS = Claim(
    name="vardim_transpose_refocus",
    used_by="Refocusing step of the sharp transpose witnesses; no rule consumes it",
    statement=(
        "Refocusing identities: the row-1 identity for A Aᵀ h, the half-mass reflection bound for a "
        "sign-symmetric row independent of Y, and the N(0, 1/N) squared-norm bound. See `vardim_beta_star_rate` and "
        "`vardim_beta_star_sharp` for the sharp exponent β*."),
    terms=(),
    lean_identity="""
(∀ {n m : ℕ} (A : Matrix (Fin (n + 1)) (Fin m) ℝ) (h : Fin (n + 1) → ℝ),
  (A * A.transpose).mulVec h 0 = (∑ j, A 0 j ^ 2) * h 0 + ∑ j, A 0 j * ∑ i ∈ Finset.univ.erase 0, A i j * h i) ∧
(∀ {Ω β : Type*} [MeasurableSpace Ω] [MeasurableSpace β] (P : Measure Ω) [IsProbabilityMeasure P] {N : ℕ}
  {v : Ω → Fin N → ℝ} {Y : Ω → β} {f : β → Fin N → ℝ} {B : Set β},
  Measurable v → Measurable Y → Measurable f → MeasurableSet B → ProbabilityTheory.IndepFun v Y P →
  P.map (fun ω => -v ω) = P.map v → ∀ a : ℝ, P {ω | Y ω ∈ B ∧ a ≤ ∑ i, v ω i ^ 2} ≤
    2 * P {ω | Y ω ∈ B ∧ 0 ≤ ∑ i, v ω i * f (Y ω) i ∧ a ≤ ∑ i, v ω i ^ 2}) ∧
∀ {N : ℕ}, 16 ≤ N →
  1 / 2 ≤ (Measure.pi fun _ : Fin N => ProbabilityTheory.gaussianReal 0 (1 / N : NNReal)) {x | 1 / 2 ≤ ∑ i, x i ^ 2}
""",
)

CLAIMS = (RECTANGULAR_MASTER_UNIV, RECTANGULAR_RELU_BACKPROP, RECTANGULAR_TRANSPOSE_LIMIT,
          RECTANGULAR_UNIV_WITNESS, STACKED_RELU_BACKPROP, CDC_CLASS_MASTER, CDC_CHANNEL_FACTORIZATION,
          CDC_EXPANSION_WITNESS, CDC_CLASS_UNIVERSALITY, CDC_IID_LAW, CDC_GAUSSIAN_KERNEL,
          CDC_CHANNEL_WITNESS, CDC_MASTER_COMMENSURATE, CDC_ZDOT_IDENTIFICATION,
          CDC_PLUS_ZDOT_IDENTIFICATION, CDC_PLUS_ZDOT_DERIVATIVE,
          CDC_PLUS_MASTER_COMMENSURATE, CDC_MOMENT_FEEDBACK_WITNESS, CDC_SILU_UNIVERSALITY_WITNESS,
          CDC_MASTER_REAL_RATIOS, CDC_PLUS_MASTER_REAL_RATIOS,
          CDC_PLUS_REAL_RATIO_WITNESS, VARDIM_FORWARD_RATE, VARDIM_COMPLETE_OF_SUMMABLE, VARDIM_AS_OF_SUMMABLE,
          VARDIM_AS_BALANCED_PROFILES, VARDIM_GAUSSIAN_FORWARD_RATE, VARDIM_GAUSSIAN_AS_OF_SUMMABLE,
          VARDIM_BALANCED_RATE, VARDIM_BALANCED_COMPLETE, VARDIM_BALANCED_AS_OF_SUMMABLE,
          VARDIM_FEEDBACK_BALANCED_RATE, VARDIM_FEEDBACK_FORWARD_RATE, VARDIM_FEEDBACK_AS_OF_SUMMABLE,
          VARDIM_FEEDBACK_AS_BALANCED_PROFILES,
          VARDIM_FEEDBACK_AS_OF_RATIO, VARDIM_FEEDBACK_BALANCED_WITNESS, VARDIM_SLOW_MIN_NOT_AS,
          VARDIM_UNBALANCED_TRANSPOSE_NOT_PROB, LOCALIZE_MOMENT_FEEDBACK, LOCAL_FEEDBACK_MASTER_REAL_RATIOS,
          RMS_NORM_LAYER_NORM_REAL_RATIOS, UNIFORM_TIGHT_EMPIRICAL_ABS_POWER,
          CDC_BPLIKE_PLUS_MASTER_REAL_RATIOS, CDC_BPLIKE_PLUS_WITNESS, VARDIM_FEEDBACK_INITIAL_BALANCED_RATE,
          VARDIM_FEEDBACK_INITIAL_AS_OF_SUMMABLE, VARDIM_FEEDBACK_INITIAL_AS_BALANCED_PROFILES,
          VARDIM_FEEDBACK_INITIAL_AS_OF_RATIO, VARDIM_FEEDBACK_INITIAL_BPLIKE_LAW, VARDIM_FEEDBACK_INITIAL_WITNESS,
          VARDIM_SHARED_INNOVATIONS_AS, VARDIM_GAUSSIAN_SHARED_INNOVATIONS_AS, VARDIM_SHARED_VS_PRODUCT,
          VARDIM_SHARED_FEEDBACK_AS, VARDIM_SHARED_FEEDBACK_WITNESS, VARDIM_SHARED_INNOVATIONS_RATE,
          VARDIM_BOREL_FORWARD_RATE, VARDIM_BOREL_AS_OF_SUMMABLE,
          VARDIM_CONTROLLED_AS_POLY_PROFILES,
          VARDIM_BOREL_GAUSSIAN_FORWARD_RATE, VARDIM_BOREL_STEP_WITNESS, VARDIM_BOREL_GAUSSIAN_WITNESS,
          VARDIM_SHARED_STEP_WITNESS,
          VARDIM_BOREL_GAUSSIAN_AS_OF_SUMMABLE, VARDIM_BOREL_LOCAL_RATE, VARDIM_BOREL_BALANCED_RATE,
          VARDIM_BOREL_BALANCED_AS_OF_SUMMABLE, VARDIM_BOREL_RATIO_TENDSTO, VARDIM_BOREL_REALLIMIT_CONTINUOUS,
          VARDIM_BOREL_WITNESS, VARDIM_COMPANION_IDENTIFY, VARDIM_STEIN_DIRECT_NECESSITY,
          VARDIM_STEIN_MONOMIAL_NECESSITY,
          VARDIM_COUNTEREXAMPLE_6A, VARDIM_COUNTEREXAMPLE_6B, VARDIM_COUNTEREXAMPLE_76,
          VARDIM_TRANSPOSE_SPIKE_DEGREE, VARDIM_TRANSPOSE_REFOCUS)
EXTRA_THEOREMS = (
    "VardimReal.ClassSeeds.bplike_of_signed",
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
    "VardimReal.FeedbackPLProgram.alpha_continuousAt", "VardimReal.FeedbackPLProgram.classRowLimit_continuousAt",
    "VardimReal.Spec.classRowLimit_smul", "VardimReal.Spec.realLimit_congr_input",
    "VardimReal.vardim_feedback_balanced_complete", "VardimReal.vardim_feedback_complete_of_ratio",
    "VardimReal.feedbackSpec_energy_limit",
)

__all__ = claim_exports(globals())
