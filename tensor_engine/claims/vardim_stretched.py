"""Sharp stretched-exponential VarDim concentration and the schedules on which a.s. convergence holds (P444, P445b, G9).

No rule computes from these claims. P445b supplies the full transpose-and-feedback skeleton alongside the
proved P444 forward and Lipschitz special cases.
"""
from .core import Claim, claim_exports

AREA = "VardimStretched"
LEAN_IMPORTS = ("TensorEngine.Proofs.VardimRate.BetaStar.Schedule",)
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
  {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ} (_P : VardimReal.PLProgram S T L p) (_hf : S.Forward T) (c : C)
  (ψ : (Fin T → ℝ) → ℝ) (_hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ε : ℝ) (_hε : 0 < ε),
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
  (_P : VardimReal.FeedbackPLProgram S T L 0) (_hf : Limits.PseudoLipschitz f Lf 0) (_hR : 1 ≤ R) (c : C),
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

_BETA_CLASSES = "∀ {C : Type} [Fintype C] [Nonempty C] [DecidableEq C],"

VARDIM_BETA_STAR_RATE = Claim(
    name="vardim_beta_star_rate",
    used_by="No rule consumes this claim",
    statement=(
        "P445b T2(1). Balanced-box concentration about the moving real-ratio center for arbitrary matrix reuse, "
        "transposes, and jointly pseudo-Lipschitz nonlins and moment feedback, with class exponent "
        "min(1, (p+1)^(-floor(D/2)), 2/((p_out+1)*(p+1)^floor((D-1)/2)))."
    ),
    terms=(),
    lean_identity=_BETA_CLASSES + """
  ∀ (P : VardimReal.BetaStar.Program C) {p q : ℕ}, P.Valid p q → 1 ≤ P.depth →
    ∀ {R ε : ℝ}, 1 ≤ R → 0 < ε → ε ≤ 1 →
    VardimReal.BetaStar.Upper P R (VardimReal.BetaStar.exponent P.depth p (P.outDegree p q)) ε
""",
)

VARDIM_BETA_STAR_SHARP = Claim(
    name="vardim_beta_star_sharp",
    used_by="No rule consumes this claim",
    statement="P445b T2(2). For every positive exponent constant, a matching lower-tail witness exists.",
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
    statement="P445b T1. At three MatMuls the class exponent is min(1/(p+1), 2/((p_out+1)*(p+1))).",
    terms=(),
    lean_identity="""
  ∀ p out : ℕ, VardimReal.BetaStar.exponent 3 p out =
    min (1 / ((p : ℝ)+1)) (2 / (((out : ℝ)+1) * ((p : ℝ)+1)))
""",
)

VARDIM_BETA_STAR_STRETCHED_IFF = Claim(
    name="vardim_beta_star_stretched_iff",
    used_by="No rule consumes this claim",
    statement=(
        "P445b T3. Along a positive-ratio schedule, every program of the class converges almost surely "
        "under every coupling iff the stretched-exponential series is summable for every positive constant."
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

CLAIMS = (GAUSSIAN_LIPSCHITZ_CONCENTRATION, VARDIM_FORWARD_STRETCHED_RATE, VARDIM_FORWARD_STRETCHED_IFF,
          VARDIM_LIPSCHITZ_BALANCED_RATE, VARDIM_LIPSCHITZ_STRETCHED_IFF,
          VARDIM_BETA_STAR_RATE, VARDIM_BETA_STAR_SHARP, VARDIM_BETA_STAR_THREE, VARDIM_BETA_STAR_STRETCHED_IFF)

__all__ = claim_exports(globals())
