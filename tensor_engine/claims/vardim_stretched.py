"""Sharp stretched-exponential VarDim concentration and the schedules on which a.s. convergence holds (P444, G9).

No rule computes from these claims. They close G9's "a.s. on ratio schedules without summable w⁻ˢ" for forward
moment-free pseudo-Lipschitz programs and for Lipschitz programs with transposes and feedback.
"""
from .core import Claim, claim_exports

AREA = "VardimStretched"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.VardimPL.FeedbackContinuity",
    "TensorEngine.Proofs.VardimRate.BalancedProfile",
    "TensorEngine.Proofs.VardimRate.Stretched",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "Filter", "Topology", "scoped NNReal ENNReal")
EXTRA_THEOREMS = ("Poincare.hasSubgaussianMGF_of_euclLip", "VardimReal.Forward.iid_average_stretched_tail")

_ITEM4 = "P444 §4 item 4 (refereed: A Thm 1.2 and 1.6, B Thm T1.A2 and T1.B2)"
_ITEM5 = "P444 §4 item 5 (refereed: A Thm 1.1(1) and 1.5, B Thm T1.A1(1) and T1.B1)"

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
        f"{_ITEM4}. For moment-free forward pseudo-Lipschitz programs with constant initial vectors (gates of "
        "degree p) and a pseudo-Lipschitz test of degree pψ, on all positive profiles (no balanced box, no ratio "
        "condition), the deviation of a class average from TP1's ratio-free limit at each tolerance has probability "
        "K exp(-a (min n)^β), with the class-sharp β = min(1, 2/(pψ+1)) with at most one MatMul and min(1, 1/(p+1), 2/(pψ+1)) from two "
        "on (Gram integrands have growth degree 2(p+1)). Stronger than vardim_forward_rate (every polynomial order). "
        "Weaker than P444's form: a depends on ε, its ε-dependence (C exp(-c ν^β ε^γ)) is not given. NOT covered: "
        "moment feedback (P444's p_out)."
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
        f"{_ITEM4}. On a ratio schedule (n_c / w → ρ_c > 0, no monotonicity), every forward moment-free "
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
        f"{_ITEM5}. For Lipschitz programs (jointly pseudo-Lipschitz of degree 0) with transposes, matrix reuse and "
        "moment feedback, constant initial vectors, and a Lipschitz test of the moments and the class row, on each "
        "balanced box: there are a > 0 and K independent of ε such that for every ε > 0 and min n >= N₀(ε) "
        "the deviation from the moving limit (the profile's own ratios) has probability K exp(-a (min n) min(ε², 1)). Via "
        "gaussian_lipschitz_concentration on the average composed with the spectral projection. NOT covered: "
        "p_out = 1 (P444's ℓ_{2q}-ball lemma), N₀(ε) explicit."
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
        f"{_ITEM5}. On a ratio schedule (n_c / w → ρ_c > 0), every Lipschitz program with transposes, matrix reuse "
        "and moment feedback, under every Lipschitz test, every class and every coupling, converges almost surely "
        "to its class-row limit at ρ iff Σ_m exp(-a w_m) < ∞ for every a > 0 (e.g. w_m / log m → ∞ when w is "
        "monotone). Necessity: W1 (g = A 1, test x) under the product coupling. Against vardim_feedback_as_of_ratio "
        "(summable w⁻ˢ): the exact condition for the class. NOT covered: tests of degree 1 (p_out = 1, settled at "
        "β = 1 by P444's ℓ_{2q}-ball lemma); gates of degree >= 1 with transposes (open from three MatMuls, P444 §4 "
        "item 6)."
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

CLAIMS = (GAUSSIAN_LIPSCHITZ_CONCENTRATION, VARDIM_FORWARD_STRETCHED_RATE, VARDIM_FORWARD_STRETCHED_IFF,
          VARDIM_LIPSCHITZ_BALANCED_RATE, VARDIM_LIPSCHITZ_STRETCHED_IFF)


# P453 SKELETON — branch-only, not proof credit for master.
LEAN_IMPORTS += (
    "TensorEngine.Proofs.VardimRate.BorelTails.SharedCounterexample",
    "TensorEngine.Proofs.VardimRate.BorelTails.SingleRow",
    "TensorEngine.Proofs.VardimRate.BorelTails.ControlledTranspose",
    "TensorEngine.Proofs.VardimRate.BorelTails.Rate",
    "TensorEngine.Proofs.VardimRate.BorelTails.Square",
    "TensorEngine.Proofs.VardimRate.BorelTails.Sharp",
    "TensorEngine.Proofs.VardimRate.BorelTails.Schedule",
    "TensorEngine.Proofs.VardimRate.BorelTails.FullSchedules",
    "TensorEngine.Proofs.VardimRate.BorelTails.DistinctProfiles",
    "TensorEngine.Proofs.VardimRate.BorelTails.GraphBudget",
    "TensorEngine.Proofs.VardimRate.BorelTails.Tolerance",
)
LEAN_OPENS += ("TensorEngine.VardimReal", "TensorEngine.VardimRate")

VARDIM_BOREL_G6 = Claim(
    name="vardim_borel_g6",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Both shared-innovation counterexamples: one fixed bounded Borel test fails on the full unbalanced lattice.",
    terms=(),
    lean_identity="""
∀ (f : ℝ → ℝ) (hf : f = BorelTails.clippedGate ∨ f = BorelTails.tanhGate),
  ∃ A : Set ℝ, MeasurableSet A ∧ gaussianReal 0 (BorelTails.sharedVariance f) A ≤ 1 / 4 ∧
      ∀ᵐ E ∂Forward.sharedLaw 2,
        ¬ Tendsto (fun n => empiricalAverage (BorelTails.sharedSpec f) n (Forward.sharedHistory (BorelTails.sharedSpec f) n E)
          false (BorelTails.indicatorTest A)) (profileAtTop Bool)
          (𝓝 ((BorelTails.sharedSpec f).realLimit (fun _ => 1) false (BorelTails.indicatorTest A)))
""",
)

VARDIM_BOREL_POWER_LOWER = Claim(
    name="vardim_borel_power_lower",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Single Gaussian row lower bound of stretched order 2/b for power readout.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (c : C) (b : ℝ) (hb : 2 < b),
  ∃ a > (0 : ℝ), ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
      ENNReal.ofReal (k * Real.exp (-(a * (n c : ℝ) ^ (2 / b)))) ≤
        BorelTails.tail (BorelTails.oneRow c (BorelTails.powerTest b)) n (BorelTails.center (BorelTails.oneRow c (BorelTails.powerTest b)) (fun _ => 1)) 1
""",
)

VARDIM_BOREL_CONTROLLED_LOWER = Claim(
    name="vardim_borel_controlled_lower",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Single Gaussian row lower bound at log power 2/h with arbitrarily small cost.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (c : C) (h B a : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hB : 0 < B) (ha : 1 / (2 * B ^ (2 / h)) < a),
  ∃ N : ℕ, ∀ n : C → ℕ, N ≤ n c →
      ENNReal.ofReal (Real.exp (-(a * BorelTails.logScale (2 / h) (n c)))) ≤
        BorelTails.tail (BorelTails.oneRow c (BorelTails.expPowerTest h B)) n (BorelTails.center (BorelTails.oneRow c (BorelTails.expPowerTest h B)) (fun _ => 1)) 1
""",
)

VARDIM_BOREL_NO_UNIFORM_EXPONENT = Claim(
    name="vardim_borel_no_uniform_exponent",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. No class-wide positive width exponent for moment-free polynomial Borel programs.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (c : C) (β : ℝ) (hβ : 0 < β),
  ∃ b : ℝ, 2 < b ∧ BorelTails.Polynomial (BorelTails.oneRow c (BorelTails.powerTest b)) 1 b ∧
      ¬ BorelTails.Upper (BorelTails.oneRow c (BorelTails.powerTest b)) (BorelTails.box 1) (fun _ => BorelTails.center (BorelTails.oneRow c (BorelTails.powerTest b)) (fun _ => 1))
        (fun x => x ^ β) 1
""",
)

VARDIM_CONTROLLED_TRANSPOSE_DIVERGES = Claim(
    name="vardim_controlled_transpose_diverges",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Both controlled-transpose examples have nonintegrable population readouts and diverge in probability.",
    terms=(),
    lean_identity="""
∀ (k : ℕ) (h : ℝ)
    (hcase : (k = 4 ∧ h = 1) ∨ (k = 2 ∧ h = 3/2)),
  (∫⁻ x, ENNReal.ofReal (BorelTails.expPowerTest h 1 x) ∂BorelTails.refocusRowLaw k) = ∞ ∧
    ∀ L : ℝ, Tendsto (fun n : ℕ => law (BorelTails.refocusSpec k) (fun _ => n)
      {W | L ≤ BorelTails.average (BorelTails.refocus k (BorelTails.expPowerTest h 1)) (fun _ => n) W}) atTop (𝓝 1)
""",
)

VARDIM_CONTROLLED_TRANSPOSE_FINITE_LOWER = Claim(
    name="vardim_controlled_transpose_finite_lower",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Controlled transpose deviation lower bound with an integrable centre.",
    terms=(),
    lean_identity="""
Integrable (BorelTails.expPowerTest 1 (2/5)) (BorelTails.refocusRowLaw 2) ∧
    ∃ c > (0 : ℝ), ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      ENNReal.ofReal (c * (n : ℝ)^(-(7/18 : ℝ)) / Real.sqrt (Real.log (2+n))) ≤
        BorelTails.tail BorelTails.finiteCenterWitness (fun _ => n) (BorelTails.center BorelTails.finiteCenterWitness (fun _ => 1)) 1
""",
)

VARDIM_CONTROLLED_TRANSPOSE_FINITE_AS_FAILURE = Claim(
    name="vardim_controlled_transpose_finite_as_failure",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Integrable controlled transpose witness fails along the proportional occurrence-product schedule.",
    terms=(),
    lean_identity="""
∀ᵐ W ∂Measure.infinitePi (fun n : ℕ => law (BorelTails.refocusSpec 2) (fun _ => n + 1)),
      ¬ Tendsto (fun n : ℕ => BorelTails.average BorelTails.finiteCenterWitness (fun _ => n+1) (W n))
        atTop (𝓝 (BorelTails.center BorelTails.finiteCenterWitness (fun _ => 1)))
""",
)

VARDIM_BOREL_STRETCHED_BALANCED = Claim(
    name="vardim_borel_stretched_balanced",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Moment-free polynomial Borel tails with transposes on the balanced box, with beta-star exponent and moving centres.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : BorelTails.Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : BorelTails.Polynomial P q b) (hD : 1 ≤ P.D) (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε),
  BorelTails.Upper P (BorelTails.box R) (fun n => BorelTails.center P (minimumRatios n)) (fun x => x ^ BorelTails.exponent P.D q b) ε
""",
)

VARDIM_BOREL_STRETCHED_FORWARD = Claim(
    name="vardim_borel_stretched_forward",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Moment-free polynomial Borel forward tails at every positive profile with the sharp forward exponent.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : BorelTails.Observable C) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : BorelTails.Polynomial P q b) (hD : 1 ≤ P.D) (hf : P.spec.Forward P.D) (ε : ℝ) (hε : 0 < ε),
  BorelTails.Upper P {n | ∀ c, 0 < n c} (fun _ => BorelTails.center P (fun _ => 1))
      (fun x => x ^ BorelTails.forwardExponent P.D q b) ε
""",
)

VARDIM_BOREL_CONTROLLED_LOG_RATE = Claim(
    name="vardim_borel_controlled_log_rate",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Controlled Borel forward tail at log power 2/h on every positive profile.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : BorelTails.Observable C) (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    (hP : BorelTails.ControlledAt P h) (hf : P.spec.Forward P.D) (ε : ℝ) (hε : 0 < ε),
  BorelTails.Upper P {n | ∀ c, 0 < n c} (fun _ => BorelTails.center P (fun _ => 1)) (BorelTails.logScale (2 / h)) ε
""",
)

VARDIM_BOREL_BOUNDED_RATE = Claim(
    name="vardim_borel_bounded_rate",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Bounded Borel gates and readout preserve exponential concentration with transpose reuse.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : BorelTails.Observable C) (hP : BorelTails.Polynomial P 0 0)
    (hD : 1 ≤ P.D) (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε),
  BorelTails.Upper P (BorelTails.box R) (fun n => BorelTails.center P (minimumRatios n)) id ε
""",
)

NETSOR_BOREL_STRETCHED_RATE = Claim(
    name="netsor_borel_stretched_rate",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Square instance of the balanced polynomial Borel rate.",
    terms=(),
    lean_identity="""
∀ (P : BorelTails.Observable Unit) (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b)
    (hP : BorelTails.Polynomial P q b) (hD : 1 ≤ P.D) (ε : ℝ) (hε : 0 < ε),
  ∃ K > (0 : ℝ), ∃ a > (0 : ℝ), ∀ m : ℕ, 0 < m →
      BorelTails.tail P (fun _ => m) (BorelTails.center P (fun _ => 1)) ε ≤
        ENNReal.ofReal (K * Real.exp (-(a * (m : ℝ) ^ BorelTails.exponent P.D q b)))
""",
)

VARDIM_BOREL_DEPTH_SHARP = Claim(
    name="vardim_borel_depth_sharp",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Integer-label sharpness at the square reference ratio with tunable witness constants.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (forward : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (a : ℝ) (ha : 0 < a),
  ∃ P : BorelTails.Observable C, BorelTails.DepthClass forward D q b P ∧ ∃ ε > (0 : ℝ),
      BorelTails.LocalLower P (fun _ => 1) (fun x => x ^ BorelTails.orientedExponent forward D q b) a ε
""",
)

VARDIM_BOREL_ACTUAL_TAIL_IFF = Claim(
    name="vardim_borel_actual_tail_iff",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Actual tail summability is equivalent to almost-sure convergence for every coupling and for fresh occurrence products.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : BorelTails.Observable C) (n : ℕ → C → ℕ) (r : C → ℝ)
    (hX : ∀ m, Measurable (BorelTails.average P (n m))),
  (BorelTails.AllAS P n r ↔ BorelTails.CompleteOn P n r) ∧ (BorelTails.ProductAS P n r ↔ BorelTails.CompleteOn P n r)
""",
)

VARDIM_BOREL_DEPTH_SCHEDULE_IFF = Claim(
    name="vardim_borel_depth_schedule_iff",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Exact polynomial Borel class schedule criterion at integer growth labels.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (f : Bool) (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : BorelTails.RatioSchedule n w r),
  BorelTails.ScheduleIffs (BorelTails.DepthClass f D q b) n r
    (BorelTails.CostSum (fun x => x ^ BorelTails.orientedExponent f D q b) w)
""",
)

VARDIM_BOREL_CONTROLLED_SCHEDULE_IFF = Claim(
    name="vardim_borel_controlled_schedule_iff",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Exact controlled forward class schedule criterion for a common power h.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (h : ℝ) (hh : 0 < h) (hh₂ : h < 2)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : BorelTails.RatioSchedule n w r),
  BorelTails.ScheduleIffs (BorelTails.ForwardControl h) n r (BorelTails.CostSum (BorelTails.logScale (2/h)) w)
""",
)

VARDIM_BOREL_FULL_POLYNOMIAL_SCHEDULE_IFF = Claim(
    name="vardim_borel_full_polynomial_schedule_iff",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Full polynomial Borel schedule condition requires summability at every positive power.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (f : Bool)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : BorelTails.RatioSchedule n w r),
  BorelTails.ScheduleIffs (BorelTails.FullPolynomial f) n r
    (∀ β > (0 : ℝ), BorelTails.CostSum (fun x => x ^ β) w)
""",
)

VARDIM_BOREL_FULL_CONTROLLED_SCHEDULE_IFF = Claim(
    name="vardim_borel_full_controlled_schedule_iff",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Full controlled forward schedule condition requires every log power greater than one.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : BorelTails.RatioSchedule n w r),
  BorelTails.ScheduleIffs BorelTails.FullControlled n r
    (∀ γ > (1 : ℝ), BorelTails.CostSum (BorelTails.logScale γ) w)
""",
)

VARDIM_BOREL_DISTINCT_PROFILES_BOX = Claim(
    name="vardim_borel_distinct_profiles_box",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Once-per-profile balanced-lattice almost-sure convergence without repeating-profile penalties.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : BorelTails.Observable C) (R : ℝ)
    (H : BorelTails.TailScale) (hH : H.Valid) (z : (C → ℕ) → ℝ)
    (hU : ∀ ε > (0 : ℝ), BorelTails.Upper P (BorelTails.box R) z H.eval ε)
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : ∀ n : C → ℕ, Ω → ℝ)
    (hX : ∀ n ∈ BorelTails.box R, Measurable (X n))
    (hlaw : ∀ n ∈ BorelTails.box R, μ.map (X n) = (law P.spec n).map (BorelTails.average P n))
    (hm : ∀ n ∈ BorelTails.box R, Measurable (BorelTails.average P n)),
  ∀ᵐ ω ∂μ, Tendsto (fun n => X n ω - z n)
      (profileAtTop C ⊓ 𝓟 (BorelTails.box R)) (𝓝 0)
""",
)

VARDIM_BOREL_GRAPH_RATE = Claim(
    name="vardim_borel_graph_rate",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Safe heterogeneous graph exponent from Gram seeds, cross seeds and test growth.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : BorelTails.Observable C) (L : BorelTails.GraphLabels P) (hL : BorelTails.GraphLabels.Valid P L)
    (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε),
  BorelTails.Upper P (BorelTails.box R) (fun n => BorelTails.center P (minimumRatios n)) (fun x => x ^ (2 / BorelTails.GraphLabels.budget P L)) ε
""",
)

CLAIMS += (
    VARDIM_BOREL_G6,
    VARDIM_BOREL_POWER_LOWER,
    VARDIM_BOREL_CONTROLLED_LOWER,
    VARDIM_BOREL_NO_UNIFORM_EXPONENT,
    VARDIM_CONTROLLED_TRANSPOSE_DIVERGES,
    VARDIM_CONTROLLED_TRANSPOSE_FINITE_LOWER,
    VARDIM_CONTROLLED_TRANSPOSE_FINITE_AS_FAILURE,
    VARDIM_BOREL_STRETCHED_BALANCED,
    VARDIM_BOREL_STRETCHED_FORWARD,
    VARDIM_BOREL_CONTROLLED_LOG_RATE,
    VARDIM_BOREL_BOUNDED_RATE,
    NETSOR_BOREL_STRETCHED_RATE,
    VARDIM_BOREL_DEPTH_SHARP,
    VARDIM_BOREL_ACTUAL_TAIL_IFF,
    VARDIM_BOREL_DEPTH_SCHEDULE_IFF,
    VARDIM_BOREL_CONTROLLED_SCHEDULE_IFF,
    VARDIM_BOREL_FULL_POLYNOMIAL_SCHEDULE_IFF,
    VARDIM_BOREL_FULL_CONTROLLED_SCHEDULE_IFF,
    VARDIM_BOREL_DISTINCT_PROFILES_BOX,
    VARDIM_BOREL_GRAPH_RATE,
)

VARDIM_BOREL_DISTINCT_RATIO_AS = Claim(
    name="vardim_borel_distinct_ratio_as",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Repetitions of a profile reuse one draw, so a ratio schedule needs no occurrence summability.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : BorelTails.Observable C)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ} {r : C → ℝ} (hn : BorelTails.RatioSchedule n w r)
    (H : BorelTails.TailScale) (hH : H.Valid) (z : (C → ℕ) → ℝ)
    (hU : ∀ R ≥ (1 : ℝ), ∀ ε > (0 : ℝ), BorelTails.Upper P (BorelTails.box R) z H.eval ε)
    (hz : Tendsto (fun m => z (n m)) atTop (𝓝 (BorelTails.center P r)))
    {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (X : ∀ n : C → ℕ, Ω → ℝ)
    (hm : ∀ n, Measurable (BorelTails.average P n)) (hX : ∀ n, Measurable (X n))
    (hlaw : ∀ n, μ.map (X n) = (law P.spec n).map (BorelTails.average P n)),
  ∀ᵐ ω ∂μ, Tendsto (fun m => X (n m) ω) atTop (𝓝 (BorelTails.center P r))
""",
)

CLAIMS += (VARDIM_BOREL_DISTINCT_RATIO_AS,)

VARDIM_BOREL_BOX_SHARP = Claim(
    name="vardim_borel_box_sharp",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453. Integer-label sharpness with moving centres on the balanced box.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (D q b : ℕ) (hD : 1 ≤ D) (hq : 1 ≤ q)
    (R a : ℝ) (hR : 1 ≤ R) (ha : 0 < a),
  ∃ P : BorelTails.Observable C, BorelTails.DepthClass false D q b P ∧ ∃ ε > (0 : ℝ),
      ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n ∈ BorelTails.box R, N ≤ minDim n →
        ENNReal.ofReal (k * Real.exp (-(a * (minDim n : ℝ) ^ BorelTails.exponent D q b))) ≤
          BorelTails.tail P n (BorelTails.center P (VardimRate.minimumRatios n)) ε
""",
)

CLAIMS += (VARDIM_BOREL_BOX_SHARP,)

VARDIM_BOREL_TWO_SCALE = Claim(
    name="vardim_borel_two_scale",
    used_by="No rule consumes this branch-only skeleton claim",
    statement="P453 astra (4). Two-scale tolerance bound on the balanced box, without an optimality claim.",
    terms=(),
    lean_identity="""
∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : BorelTails.Observable C)
  (q b : ℝ) (hq : 1 ≤ q) (hb : 0 ≤ b) (hP : BorelTails.Polynomial P q b)
  (hD : 1 ≤ P.D) (R : ℝ) (hR : 1 ≤ R),
  ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∀ n ∈ BorelTails.box R, ∀ t : ℝ, 0 < t → t ≤ 1 →
    BorelTails.tail P n (BorelTails.center P (minimumRatios n)) t ≤
      ENNReal.ofReal (K * Real.exp (-(c * BorelTails.twoScale (BorelTails.exponent P.D q b) (minDim n) t)))
""",
)

CLAIMS += (VARDIM_BOREL_TWO_SCALE,)

__all__ = claim_exports(globals())
