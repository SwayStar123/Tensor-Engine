"""Sharp stretched-exponential VarDim concentration and exact almost-sure convergence schedules.

No rule computes from these claims.
"""
from .core import Bounds, Claim, claim_exports

AREA = "VardimStretched"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.VardimRate.BetaStar.Schedule",
    "TensorEngine.Proofs.VardimRate.BorelTails.ControlledTranspose",
    "TensorEngine.Proofs.VardimRate.BorelTails.FullSchedules",
    "TensorEngine.Proofs.VardimRate.BorelTails.GraphPlan",
    "TensorEngine.Proofs.VardimRate.BorelTails.SharedBlocks",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "Filter", "Topology", "scoped NNReal ENNReal")
EXTRA_THEOREMS = (
    "Poincare.hasSubgaussianMGF_of_euclLip",
    "VardimReal.Forward.iid_average_stretched_tail",
    "VardimReal.BorelTails.conditional_trials_two_scale",
)


GAUSSIAN_LIPSCHITZ_CONCENTRATION = Claim(
    name="gaussian_lipschitz_concentration",
    used_by="Research infrastructure for vardim_lipschitz_balanced_rate; no engine rule",
    statement=(
        "For every K-Lipschitz f (K > 0) on any finite-dimensional real inner product space E and every u >= 0, "
        "P(|f - E f| >= u) <= 2 exp(-2 u^2 / (pi^2 K^2)) under stdGaussian E, independent of dimension (Maurey-Pisier "
        "rotation; Borell-TIS has 1/2 in place of 2/pi^2). The repo's Poincare moment bound gives only exp(-c u / K). "
        "NOT covered: the sharp constant."
    ),
    terms=(),
    lean_identity="""
∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] [MeasurableSpace E]
  [BorelSpace E] {K : NNReal} {f : E → ℝ}, LipschitzWith K f → 0 < K → ∀ {u : ℝ}, 0 ≤ u →
  stdGaussian E {x | u ≤ |f x - ∫ y, f y ∂stdGaussian E|} ≤
    ENNReal.ofReal (2 * Real.exp (-(2 * u ^ 2 / (Real.pi ^ 2 * (K : ℝ) ^ 2))))
""",
)

VARDIM_FORWARD_STRETCHED_RATE = Claim(
    name="vardim_forward_stretched_rate",
    used_by="No rule consumes this claim",
    statement=(
        "For moment-free forward pseudo-Lipschitz programs with constant initial vectors (gates of "
        "degree p) and a pseudo-Lipschitz test of degree pψ, on all positive profiles (no balanced box, no ratio "
        "condition), the deviation of a class average from TP1's ratio-free limit at each tolerance has probability "
        "K exp(-a (min n)^β), with the class-sharp β = min(1, 2/(pψ+1)) with at most one MatMul and min(1, 1/(p+1), 2/(pψ+1)) from two "
        "on (Gram integrands have growth degree 2(p+1)). Stronger than vardim_forward_rate (every polynomial order). "
        "The dependence of a on ε is not explicit. NOT covered: "
        "moment feedback."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (P : VardimReal.PLProgram S T L p) (hf : S.Forward T) (c : C)
  (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ε : ℝ) (hε : 0 < ε),
  ∃ a > (0 : ℝ), ∃ K : ℝ≥0, ∀ n : C → ℕ, (∀ b, 0 < n b) →
    VardimReal.law S n {W | ε ≤ |VardimReal.empiricalAverage S n (VardimReal.execute S n W T) c ψ -
      S.realLimit (fun _ => 1) c ψ|} ≤
      (K : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-(a * (VardimReal.minDim n : ℝ) ^ VardimReal.forwardExponent T p pψ)))
""",
)

VARDIM_FORWARD_STRETCHED_IFF = Claim(
    name="vardim_forward_stretched_iff",
    used_by="No rule consumes this claim",
    statement=(
        "On a ratio schedule (n_c / w → ρ_c > 0, no monotonicity), every forward moment-free "
        "pseudo-Lipschitz program with at most D >= 1 MatMuls and gates of degree p, under every test of degree pψ, "
        "every class and every coupling of the draws, converges almost surely to its ratio-free limit iff "
        "Σ_m exp(-a w_m^β) < ∞ for every a > 0, β the sharp exponent of vardim_forward_stretched_rate at D. "
        "Sufficiency is complete convergence; necessity uses one witness under the product coupling with the second "
        "Borel-Cantelli lemma: W1 (one MatMul of the ones vector, test x or |x|^(pψ+1)) or W2 (B |A 1|^(p+1), test "
        "min(|x|, 1)). On ratio schedules this weakens the polynomial summability of vardim_as_of_summable to the "
        "exact condition for the class (e.g. w_m = (log m)^(3/β) qualifies); on any profile sequence "
        "Σ exp(-a (min n)^β) < ∞ for every a > 0 suffices (vardim_forward_stretched_as). Exact for the class, not per "
        "program. NOT covered: moment feedback, transposes (see vardim_lipschitz_stretched_iff "
        "for degree 0)."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (D p pψ : ℕ), 1 ≤ D → ∀ {ρ : C → ℝ}, (∀ c, 0 < ρ c) →
  ∀ (n : ℕ → C → ℕ) {w : ℕ → ℝ}, (∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) →
  ((∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ VardimReal.forwardExponent D p pψ))) ↔
    ∀ (S : VardimReal.Spec C) (T : ℕ), T ≤ D → ∀ L : ℝ, VardimReal.PLProgram S T L p → S.Forward T →
      ∀ (ψ : (Fin T → ℝ) → ℝ) (Lψ : ℝ), Limits.PseudoLipschitz ψ Lψ pψ → ∀ (c : C)
      {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ),
      (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = VardimReal.law S (n m)) →
      ∀ᵐ ω ∂μ, Tendsto (fun m => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) (W m ω) T) c ψ)
        atTop (𝓝 (S.realLimit (fun _ => 1) c ψ)))
""",
)

VARDIM_LIPSCHITZ_BALANCED_RATE = Claim(
    name="vardim_lipschitz_balanced_rate",
    used_by="No rule consumes this claim",
    statement=(
        "For Lipschitz programs (jointly pseudo-Lipschitz of degree 0) with transposes, matrix reuse and "
        "moment feedback, constant initial vectors, and a Lipschitz test of the moments and the class row, on each "
        "balanced box: there are a > 0 and K independent of ε such that for every ε > 0 and min n >= N₀(ε) "
        "the deviation from the moving limit (the profile's own ratios) has probability K exp(-a (min n) min(ε², 1)). Via "
        "gaussian_lipschitz_concentration on the average composed with the spectral projection. NOT covered: "
        "p_out = 1 or an explicit N₀(ε)."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : VardimReal.Spec C)
  {T : ℕ} {L R Lf : ℝ} {f : (Fin (T + T) → ℝ) → ℝ}
  (P : VardimReal.FeedbackPLProgram S T L 0) (hf : Limits.PseudoLipschitz f Lf 0) (hR : 1 ≤ R) (c : C),
  ∃ a > (0 : ℝ), ∃ K : ℝ, 0 ≤ K ∧ ∀ ε, 0 < ε → ∃ N₀ : ℕ, ∀ n : C → ℕ,
    VardimReal.Balanced n R (VardimReal.minDim n) → N₀ ≤ VardimReal.minDim n →
    VardimReal.law S n {W | ε ≤ |ProgramsModes.classAverage S T c n f W -
      S.classRowLimit T (VardimRate.minimumRatios n) c f|} ≤
      ENNReal.ofReal (K * Real.exp (-(a * VardimReal.minDim n * min (ε ^ 2) 1)))
""",
)

VARDIM_LIPSCHITZ_STRETCHED_IFF = Claim(
    name="vardim_lipschitz_stretched_iff",
    used_by="No rule consumes this claim",
    statement=(
        "On a ratio schedule (n_c / w → ρ_c > 0), every Lipschitz program with transposes, matrix reuse "
        "and moment feedback, under every Lipschitz test, every class and every coupling, converges almost surely "
        "to its class-row limit at ρ iff Σ_m exp(-a w_m) < ∞ for every a > 0 (e.g. w_m / log m → ∞ when w is "
        "monotone). Necessity: W1 (g = A 1, test x) under the product coupling. Against vardim_feedback_as_of_ratio "
        "(summable w⁻ˢ): the exact condition for the class. NOT covered: tests of degree 1 (p_out = 1, settled at "
        "β = 1); gates of degree >= 1 with transposes (see vardim_beta_star_stretched_iff)."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] {ρ : C → ℝ}, (∀ c, 0 < ρ c) →
  ∀ (n : ℕ → C → ℕ) {w : ℕ → ℝ}, (∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) →
  ((∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m))) ↔
    ∀ (S : VardimReal.Spec C) (T : ℕ) (L : ℝ), VardimReal.FeedbackPLProgram S T L 0 →
      ∀ (f : (Fin (T + T) → ℝ) → ℝ) (Lf : ℝ), Limits.PseudoLipschitz f Lf 0 → ∀ (c : C)
      {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ),
      (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = VardimReal.law S (n m)) →
      ∀ᵐ ω ∂μ, Tendsto (fun m => ProgramsModes.classAverage S T c (n m) f (W m ω)) atTop
        (𝓝 (S.classRowLimit T ρ c f)))
""",
)

_BETA_CLASSES = "∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C],"

_BETA_CLASS = (
    "For D ≥ 1 MatMuls with arbitrary reuse and transposes, jointly PL(p) gates and moments, "
    "and a PL(q) test, p_out is max(q,p) if a test-live moment reads the last MatMul, and q otherwise. "
    "The class exponent is β* = min(1, (p+1)^(-floor(D/2)), 2/((p_out+1)*(p+1)^floor((D-1)/2))). "
)
_BETA_TAIL = (
    "the probability that the class average differs by at least ε from the moving class-row center "
    "at the profile’s own ratios"
)

VARDIM_BETA_STAR_RATE = Claim(
    name="vardim_beta_star_rate",
    bounds=Bounds.UPPER,
    used_by="No rule consumes this claim",
    statement=(
        _BETA_CLASS + "For each program, ε > 0 and R ≥ 1, " + _BETA_TAIL +
        " is at most K exp(-a n_min^β*) uniformly over the balanced box n_max ≤ R n_min for sufficiently "
        "large n_min. The positive K and a may depend on the program, ε and R."
    ),
    terms=(),
    lean_identity=_BETA_CLASSES + """
  ∀ (P : VardimReal.BetaStar.Program C) {p q : ℕ}, P.Valid p q → 1 ≤ P.depth →
    ∀ {R ε : ℝ}, 1 ≤ R → 0 < ε →
    VardimReal.BetaStar.Upper P R (VardimReal.BetaStar.exponent P.depth p (P.outDegree p q)) ε
""",
)

VARDIM_BETA_STAR_SHARP = Claim(
    name="vardim_beta_star_sharp",
    bounds=Bounds.LOWER,
    used_by="No rule consumes this claim",
    statement=(
        _BETA_CLASS + "For each admissible (D,p,q,p_out), R ≥ 1 and prescribed cost a > 0, there are "
        "a program in that class, 0 < ε ≤ 1 and k > 0 such that " + _BETA_TAIL +
        " is at least k exp(-a n_min^β*) throughout n_max ≤ R n_min for sufficiently large n_min."
    ),
    terms=(),
    lean_identity=_BETA_CLASSES + """
  ∀ (D p q out : ℕ), 1 ≤ D → VardimReal.BetaStar.OutputLabel p q out →
    ∀ {R a : ℝ}, 1 ≤ R → 0 < a →
    ∃ P : VardimReal.BetaStar.Program C, P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
      ∃ ε > (0 : ℝ), ε ≤ 1 ∧ VardimReal.BetaStar.Lower P R (VardimReal.BetaStar.exponent D p out) a ε
""",
)

VARDIM_BETA_STAR_THREE = Claim(
    name="vardim_beta_star_three",
    used_by="No rule consumes this claim",
    statement=(
        _BETA_CLASS + "At D = 3, β* = min(1/(p+1), 2/((p_out+1)*(p+1))). Fix an admissible "
        "(p,q,p_out) and R ≥ 1. For every depth-3 program in this class and ε > 0, " + _BETA_TAIL +
        " is at most K exp(-b n_min^β*) for some K,b > 0. For every a > 0, some depth-3 program "
        "in the same class and 0 < ε ≤ 1 give a matching lower bound k exp(-a n_min^β*) for some "
        "k > 0. Both bounds hold uniformly over n_max ≤ R n_min for sufficiently large n_min."
    ),
    terms=(),
    lean_identity=_BETA_CLASSES + """
  ∀ (p q out : ℕ), VardimReal.BetaStar.OutputLabel p q out → ∀ {R : ℝ}, 1 ≤ R →
    (∀ P : VardimReal.BetaStar.Program C, P.Valid p q → P.depth = 3 → P.outDegree p q = out →
      ∀ ε : ℝ, 0 < ε →
        VardimReal.BetaStar.Upper P R (VardimReal.BetaStar.exponentThree p out) ε) ∧
    (∀ a > (0 : ℝ), ∃ P : VardimReal.BetaStar.Program C,
      P.Valid p q ∧ P.depth = 3 ∧ P.outDegree p q = out ∧
      ∃ ε > (0 : ℝ), ε ≤ 1 ∧
        VardimReal.BetaStar.Lower P R (VardimReal.BetaStar.exponentThree p out) a ε)
""",
)

VARDIM_BETA_STAR_STRETCHED_IFF = Claim(
    name="vardim_beta_star_stretched_iff",
    used_by="No rule consumes this claim",
    statement=(
        _BETA_CLASS + "Along n_c(m)/w_m → ρ_c > 0, Σ_m exp(-a w_m^β*) < ∞ for every a > 0 iff "
        "the absolute deviation of the class average from the moving class-row center at the profile’s "
        "own ratios tends to zero almost surely for every program in the fixed (D,p,q,p_out) class "
        "under every marginal-preserving coupling. Necessity is for the class, not each program."
    ),
    terms=(),
    lean_identity=_BETA_CLASSES + """
  ∀ (D p q out : ℕ), 1 ≤ D → VardimReal.BetaStar.OutputLabel p q out →
    ∀ {ρ : C → ℝ}, (∀ c, 0 < ρ c) → ∀ (n : ℕ → C → ℕ) {w : ℕ → ℝ},
    (∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) →
    ((∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ VardimReal.BetaStar.exponent D p out))) ↔
      ∀ P : VardimReal.BetaStar.Program C, P.Valid p q → P.depth = D → P.outDegree p q = out →
        VardimReal.BetaStar.AllCouplings P n)
""",
)

VARDIM_BOREL_POWER_LOWER = Claim(
    name="vardim_borel_power_lower",
    used_by="No rule consumes this claim",
    statement="A Gaussian column with power readout b > 2 has deviation probability at least k exp(-a n^(2/b)).",
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [DecidableEq C] (c : C) (b : ℝ) (_hb : 2 < b),
  BorelTails.Polynomial (oneRow c (powerTest b)) 1 b ∧
  ∃ a > (0 : ℝ), ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
    ENNReal.ofReal (k * Real.exp (-(a * (n c : ℝ) ^ (2 / b)))) ≤
      BorelTails.tail (oneRow c (powerTest b)) n (BorelTails.center (oneRow c (powerTest b)) (fun _ => 1)) 1
""",
)

VARDIM_BOREL_CONTROLLED_LOWER = Claim(
    name="vardim_borel_controlled_lower",
    used_by="No rule consumes this claim",
    statement="For the controlled readout exp(B |x|^h), one Gaussian column gives a lower tail at log power 2/h.",
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [DecidableEq C] (c : C) (h B a : ℝ) (_hh : 0 < h) (_hh₂ : h < 2)
    (_hB : 0 < B) (_ha : 1 / (2 * B ^ (2 / h)) < a),
  ControlledAt (oneRow c (expPowerTest h B)) h ∧
  ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
    ENNReal.ofReal (Real.exp (-(a * logScale (2 / h) (n c)))) ≤
      BorelTails.tail (oneRow c (expPowerTest h B)) n (BorelTails.center (oneRow c (expPowerTest h B)) (fun _ => 1)) 1
""",
)

VARDIM_BOREL_NO_UNIFORM_EXPONENT = Claim(
    name="vardim_borel_no_uniform_exponent",
    used_by="No rule consumes this claim",
    statement="No single positive stretched exponent works across all polynomial Borel degrees, even with one MatMul.",
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (c : C) (β : ℝ) (_hβ : 0 < β),
  ∃ b : ℝ, 2 < b ∧ BorelTails.Polynomial (oneRow c (powerTest b)) 1 b ∧
    ¬ Upper (oneRow c (powerTest b)) (box 1) (fun _ => BorelTails.center (oneRow c (powerTest b)) (fun _ => 1))
      (fun x => x ^ β) 1
""",
)

VARDIM_BOREL_G6 = Claim(
    name="vardim_borel_g6",
    used_by="No rule consumes this claim",
    statement=(
        "With shared innovations on the full unbalanced lattice, both clipped and tanh gates admit a fixed Borel "
        "test for which almost-sure convergence fails."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ (f : ℝ → ℝ) (_hf : f = clippedGate ∨ f = tanhGate),
  ∃ A : Set ℝ, MeasurableSet A ∧ gaussianReal 0 (sharedVariance f) A ≤ 1 / 4 ∧
    ∀ᵐ E ∂Forward.sharedLaw 2,
      ¬ Tendsto (fun n => empiricalAverage (sharedSpec f) n (Forward.sharedHistory (sharedSpec f) n E)
        false (indicatorTest A)) (profileAtTop Bool)
        (𝓝 ((sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A)))
""",
)

VARDIM_BOREL_DEPTH_SHARP = Claim(
    name="vardim_borel_depth_sharp",
    used_by="No rule consumes this claim",
    statement=(
        "Both with and without transposes, a moment-free square witness attains the depth exponent at any "
        "prescribed positive cost constant."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (forward : Bool) (D q b : ℕ) (_hD : 1 ≤ D) (_hq : 1 ≤ q)
    (a : ℝ) (_ha : 0 < a),
  ∃ P : BorelTails.Observable C, DepthClass forward D q b P ∧ ∃ ε > (0 : ℝ),
    LocalLower P (fun _ => 1) (fun x => x ^ orientedExponent forward D q b) a ε
""",
)

VARDIM_BOREL_BOX_SHARP = Claim(
    name="vardim_borel_box_sharp",
    used_by="No rule consumes this claim",
    statement=(
        "At every positive cost constant a square witness attains the polynomial Borel depth exponent on the "
        "balanced box, for integer labels."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (D q b : ℕ) (_hD : 1 ≤ D) (_hq : 1 ≤ q)
    (R a : ℝ) (_hR : 1 ≤ R) (_ha : 0 < a),
  ∃ P : BorelTails.Observable C, DepthClass false D q b P ∧ ∃ ε > (0 : ℝ),
    ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n ∈ box R, N ≤ minDim n →
      ENNReal.ofReal (k * Real.exp (-(a * (minDim n : ℝ) ^ BorelTails.exponent D q b))) ≤
        BorelTails.tail P n (BorelTails.center P (VardimRate.minimumRatios n)) ε
""",
)

VARDIM_CONTROLLED_TRANSPOSE_DIVERGES = Claim(
    name="vardim_controlled_transpose_diverges",
    used_by="No rule consumes this claim",
    statement=(
        "Two concrete controlled programs with transposes have infinite readout moment and averages diverging in "
        "probability."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ (k : ℕ) (h : ℝ)
    (_hcase : (k = 4 ∧ h = 1) ∨ (k = 2 ∧ h = 3/2)),
  ControlledAt (refocus k (expPowerTest h 1)) h ∧ ¬ (refocusSpec k).Forward 3 ∧
  RefocusLimitLaw k ∧
  (∫⁻ x, ENNReal.ofReal (expPowerTest h 1 x) ∂refocusRowLaw k) = ∞ ∧
  ∀ L : ℝ, Tendsto (fun n : ℕ => law (refocusSpec k) (fun _ => n)
    {W | L ≤ BorelTails.average (refocus k (expPowerTest h 1)) (fun _ => n) W}) atTop (𝓝 1)
""",
)

VARDIM_CONTROLLED_TRANSPOSE_FINITE_LOWER = Claim(
    name="vardim_controlled_transpose_finite_lower",
    used_by="No rule consumes this claim",
    statement=(
        "A controlled program with transposes and an integrable limit readout has a polynomial lower deviation "
        "tail."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
  ControlledAt finiteCenterWitness 1 ∧ ¬ finiteCenterWitness.spec.Forward finiteCenterWitness.D ∧
  RefocusLimitLaw 2 ∧ Integrable (expPowerTest 1 (2/5)) (refocusRowLaw 2) ∧
  ∃ c > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
    ENNReal.ofReal (c * (n : ℝ)^(-(7/18 : ℝ)) / Real.sqrt (Real.log (2+n))) ≤
      BorelTails.tail finiteCenterWitness (fun _ => n) (BorelTails.center finiteCenterWitness (fun _ => 1)) 1
""",
)

VARDIM_CONTROLLED_TRANSPOSE_FINITE_AS_FAILURE = Claim(
    name="vardim_controlled_transpose_finite_as_failure",
    used_by="No rule consumes this claim",
    statement=(
        "With a fresh draw at each successive square width, a controlled program with transposes fails to converge "
        "almost surely even at finite expectation."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
  ControlledAt finiteCenterWitness 1 ∧ ¬ finiteCenterWitness.spec.Forward finiteCenterWitness.D ∧
  RefocusLimitLaw 2 ∧
  ∀ᵐ W ∂Measure.infinitePi (fun n : ℕ => law (refocusSpec 2) (fun _ => n + 1)),
    ¬ Tendsto (fun n : ℕ => BorelTails.average finiteCenterWitness (fun _ => n+1) (W n))
      atTop (𝓝 (BorelTails.center finiteCenterWitness (fun _ => 1)))
""",
)

VARDIM_BOREL_ACTUAL_TAIL_IFF = Claim(
    name="vardim_borel_actual_tail_iff",
    used_by="No rule consumes this claim",
    statement=(
        "Complete convergence of the actual marginal deviations is equivalent both to almost-sure convergence for "
        "every coupling and to almost-sure convergence for fresh independent occurrences."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [DecidableEq C]
    (P : BorelTails.Observable C) (n : ℕ → C → ℕ) (r : C → ℝ)
    (_hX : ∀ m, Measurable (BorelTails.average P (n m))),
  (AllAS P n r ↔ CompleteOn P n r) ∧ (ProductAS P n r ↔ CompleteOn P n r)
""",
)

VARDIM_BOREL_DISTINCT_PROFILES_BOX = Claim(
    name="vardim_borel_distinct_profiles_box",
    used_by="No rule consumes this claim",
    statement=(
        "Summable scale envelopes imply almost-sure convergence to a moving centre on balanced boxes, with a "
        "single draw per profile."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : BorelTails.Observable C) (R : ℝ)
    (H : TailScale) (_hH : H.Valid) (z : (C → ℕ) → ℝ)
    (_hU : ∀ ε > (0 : ℝ), Upper P (box R) z H.eval ε)
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : (C → ℕ) → Ω → ℝ)
    (_hX : ∀ n ∈ box R, Measurable (X n))
    (_hlaw : ∀ n ∈ box R, μ.map (X n) = (law P.spec n).map (BorelTails.average P n))
    (_hm : ∀ n ∈ box R, Measurable (BorelTails.average P n)),
  ∀ᵐ ω ∂μ, Tendsto (fun n => X n ω - z n)
    (profileAtTop C ⊓ 𝓟 (box R)) (𝓝 0)
""",
)

VARDIM_BOREL_DISTINCT_RATIO_AS = Claim(
    name="vardim_borel_distinct_ratio_as",
    used_by="No rule consumes this claim",
    statement=(
        "With one draw per distinct profile, a box bound at either scale and convergence of the centres suffice "
        "along any ratio schedule."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : BorelTails.Observable C)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (_hn : RatioSchedule n w r)
    (H : TailScale) (_hH : H.Valid) (z : (C → ℕ) → ℝ)
    (_hU : ∀ R ≥ (1 : ℝ), ∀ ε > (0 : ℝ), Upper P (box R) z H.eval ε)
    (_hz : Tendsto (fun m => z (n m)) atTop (𝓝 (BorelTails.center P r)))
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (X : (C → ℕ) → Ω → ℝ)
    (_hm : ∀ n, Measurable (BorelTails.average P n)) (_hX : ∀ n, Measurable (X n))
    (_hlaw : ∀ n, μ.map (X n) = (law P.spec n).map (BorelTails.average P n)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => X (n m) ω) atTop (𝓝 (BorelTails.center P r))
""",
)

VARDIM_BOREL_TWO_SCALE = Claim(
    name="vardim_borel_two_scale",
    used_by="No rule consumes this claim",
    statement=(
        "For moment-free polynomially bounded Borel programs with transposes, one pair of constants K, c "
        "on each balanced box bounds the moving-centre deviation tail by K exp(-c min(m t², (m t)^β)) "
        "for every 0 < t <= 1, with m the minimum width and β the depth exponent. No joint optimality claim."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : BorelTails.Observable C) (q b : ℝ) (_hq : 1 ≤ q) (_hb : 0 ≤ b)
    (_hP : BorelTails.Polynomial P q b) (_hD : 1 ≤ P.D) (R : ℝ) (_hR : 1 ≤ R),
  ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∀ n ∈ box R, ∀ t : ℝ, 0 < t → t ≤ 1 →
    BorelTails.tail P n (BorelTails.center P (VardimRate.minimumRatios n)) t ≤
      ENNReal.ofReal (K * Real.exp (-(c * twoScale (BorelTails.exponent P.D q b) (minDim n) t)))
""",
)

VARDIM_BOREL_STRETCHED_BALANCED = Claim(
    name="vardim_borel_stretched_balanced",
    used_by="No rule consumes this claim",
    statement=(
        "For polynomially bounded Borel gates and tests at fixed positive tolerance, the moving-centre deviation "
        "on balanced boxes has a stretched exponential tail with the beta-star depth exponent. Transposes are "
        "allowed; moment feedback is not."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : BorelTails.Observable C) (q b : ℝ) (_hq : 1 ≤ q) (_hb : 0 ≤ b)
    (_hP : BorelTails.Polynomial P q b) (_hD : 1 ≤ P.D) (R ε : ℝ) (_hR : 1 ≤ R) (_hε : 0 < ε),
  Upper P (box R) (fun n => BorelTails.center P (VardimRate.minimumRatios n)) (fun x => x ^ BorelTails.exponent P.D q b) ε
""",
)

VARDIM_BOREL_STRETCHED_FORWARD = Claim(
    name="vardim_borel_stretched_forward",
    used_by="No rule consumes this claim",
    statement=(
        "Without transposes the polynomial Borel rate holds on every positive profile, with a single ratio-free "
        "centre and no depth loss past two MatMuls."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : BorelTails.Observable C) (q b : ℝ) (_hq : 1 ≤ q) (_hb : 0 ≤ b)
    (_hP : BorelTails.Polynomial P q b) (_hD : 1 ≤ P.D) (_hf : P.spec.Forward P.D) (ε : ℝ) (_hε : 0 < ε),
  Upper P {n | ∀ c, 0 < n c} (fun _ => BorelTails.center P (fun _ => 1))
    (fun x => x ^ BorelTails.forwardExponent P.D q b) ε
""",
)

VARDIM_BOREL_CONTROLLED_LOG_RATE = Claim(
    name="vardim_borel_controlled_log_rate",
    used_by="No rule consumes this claim",
    statement=(
        "For moment-free forward programs controlled at power 0 < h < 2, the exponent in the tail bound grows as "
        "log(2 + minimum width) to the power 2/h."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : BorelTails.Observable C) (h : ℝ) (_hh : 0 < h) (_hh₂ : h < 2)
    (_hP : ControlledAt P h) (_hf : P.spec.Forward P.D) (ε : ℝ) (_hε : 0 < ε),
  Upper P {n | ∀ c, 0 < n c} (fun _ => BorelTails.center P (fun _ => 1)) (logScale (2 / h)) ε
""",
)

VARDIM_BOREL_BOUNDED_RATE = Claim(
    name="vardim_borel_bounded_rate",
    used_by="No rule consumes this claim",
    statement=(
        "Bounded Borel gates and readout give exponential concentration at fixed positive tolerance on every "
        "balanced box."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : BorelTails.Observable C) (_hP : BorelTails.Polynomial P 0 0)
    (_hD : 1 ≤ P.D) (R ε : ℝ) (_hR : 1 ≤ R) (_hε : 0 < ε),
  Upper P (box R) (fun n => BorelTails.center P (VardimRate.minimumRatios n)) id ε
""",
)

VARDIM_BOREL_SQUARE_RATE = Claim(
    name="vardim_borel_square_rate",
    used_by="No rule consumes this claim",
    statement=(
        "The moving-centre polynomial Borel bound specializes to one square width with constant population centre."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ (P : BorelTails.Observable Unit) (q b : ℝ) (_hq : 1 ≤ q) (_hb : 0 ≤ b)
    (_hP : BorelTails.Polynomial P q b) (_hD : 1 ≤ P.D) (ε : ℝ) (_hε : 0 < ε),
  ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∀ m : ℕ, 0 < m →
    BorelTails.tail P (fun _ => m) (BorelTails.center P (fun _ => 1)) ε ≤
      ENNReal.ofReal (K * Real.exp (-(a * (m : ℝ) ^ BorelTails.exponent P.D q b)))
""",
)

VARDIM_BOREL_GRAPH_RATE = Claim(
    name="vardim_borel_graph_rate",
    used_by="No rule consumes this claim",
    statement=(
        "Masked read sets and heterogeneous polynomial growth degrees give a graph-dependent balanced-box "
        "exponent; optimality is not asserted."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    (P : BorelTails.Observable C) (L : GraphLabels P) (_hL : GraphLabels.Valid P L)
    (R ε : ℝ) (_hR : 1 ≤ R) (_hε : 0 < ε),
  Upper P (box R) (fun n => BorelTails.center P (VardimRate.minimumRatios n))
    (fun x => x ^ (2 / GraphLabels.budget P L)) ε
""",
)

VARDIM_BOREL_DEPTH_SCHEDULE_IFF = Claim(
    name="vardim_borel_depth_schedule_iff",
    used_by="No rule consumes this claim",
    statement=(
        "For fixed integer polynomial labels and depth budget, class-wide almost sure convergence on ratio "
        "schedules is equivalent to summability at every positive constant in the oriented depth cost."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (f : Bool) (D q b : ℕ) (_hD : 1 ≤ D) (_hq : 1 ≤ q)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (_hn : RatioSchedule n w r),
  ScheduleIffs (DepthClass f D q b) n r (CostSum (fun x => x ^ orientedExponent f D q b) w)
""",
)

VARDIM_BOREL_CONTROLLED_SCHEDULE_IFF = Claim(
    name="vardim_borel_controlled_schedule_iff",
    used_by="No rule consumes this claim",
    statement=(
        "The fixed-power forward controlled class has an exact log-power summability criterion for every coupling "
        "and for fresh independent occurrences."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (h : ℝ) (_hh : 0 < h) (_hh₂ : h < 2)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (_hn : RatioSchedule n w r),
  ScheduleIffs (ForwardControl h) n r (CostSum (logScale (2/h)) w)
""",
)

VARDIM_BOREL_FULL_POLYNOMIAL_SCHEDULE_IFF = Claim(
    name="vardim_borel_full_polynomial_schedule_iff",
    used_by="No rule consumes this claim",
    statement=(
        "For all polynomial degrees and depths on ratio schedules, class-wide almost sure convergence is "
        "equivalent to summability at all positive power costs."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (f : Bool)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (_hn : RatioSchedule n w r),
  ScheduleIffs (FullPolynomial f) n r (∀ β > (0 : ℝ), CostSum (fun x => x ^ β) w)
""",
)

VARDIM_BOREL_FULL_CONTROLLED_SCHEDULE_IFF = Claim(
    name="vardim_borel_full_controlled_schedule_iff",
    used_by="No rule consumes this claim",
    statement=(
        "For all subquadratic forward control powers on ratio schedules, the corresponding log-power costs must be "
        "summable for every exponent above one."
    ),
    terms=(),
    lean_identity="""
open VardimReal VardimReal.BorelTails in
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (_hn : RatioSchedule n w r),
  ScheduleIffs FullControlled n r (∀ γ > (1 : ℝ), CostSum (logScale γ) w)
""",
)

CLAIMS = (GAUSSIAN_LIPSCHITZ_CONCENTRATION, VARDIM_FORWARD_STRETCHED_RATE, VARDIM_FORWARD_STRETCHED_IFF,
          VARDIM_LIPSCHITZ_BALANCED_RATE, VARDIM_LIPSCHITZ_STRETCHED_IFF,
          VARDIM_BETA_STAR_RATE, VARDIM_BETA_STAR_SHARP, VARDIM_BETA_STAR_THREE, VARDIM_BETA_STAR_STRETCHED_IFF,
          VARDIM_BOREL_POWER_LOWER,
          VARDIM_BOREL_CONTROLLED_LOWER,
          VARDIM_BOREL_NO_UNIFORM_EXPONENT,
          VARDIM_BOREL_G6,
          VARDIM_BOREL_DEPTH_SHARP,
          VARDIM_BOREL_BOX_SHARP,
          VARDIM_CONTROLLED_TRANSPOSE_DIVERGES,
          VARDIM_CONTROLLED_TRANSPOSE_FINITE_LOWER,
          VARDIM_CONTROLLED_TRANSPOSE_FINITE_AS_FAILURE,
          VARDIM_BOREL_ACTUAL_TAIL_IFF,
          VARDIM_BOREL_DISTINCT_PROFILES_BOX,
          VARDIM_BOREL_DISTINCT_RATIO_AS,
          VARDIM_BOREL_TWO_SCALE,
          VARDIM_BOREL_STRETCHED_BALANCED,
          VARDIM_BOREL_STRETCHED_FORWARD,
          VARDIM_BOREL_CONTROLLED_LOG_RATE,
          VARDIM_BOREL_BOUNDED_RATE,
          VARDIM_BOREL_SQUARE_RATE,
          VARDIM_BOREL_GRAPH_RATE,
          VARDIM_BOREL_DEPTH_SCHEDULE_IFF,
          VARDIM_BOREL_CONTROLLED_SCHEDULE_IFF,
          VARDIM_BOREL_FULL_POLYNOMIAL_SCHEDULE_IFF,
          VARDIM_BOREL_FULL_CONTROLLED_SCHEDULE_IFF)

__all__ = claim_exports(globals())
