"""The master theorem for Borel nonlinearities and tests: polynomially bounded with any transposes (NETSOR⊤, P76
Theorem A) and controlled with one orientation per matrix (NETSOR, P76 Theorem B).

Lean: statements generated into `formal/TensorEngine/Generated/ProgramsMeasurable.lean`; proofs in
`formal/TensorEngine/Proofs/ProgramsMeasurable.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Measurable/`).

Area Programs and ProgramsAS need pseudo-Lipschitz nonlinearities and tests; these claims drop continuity: relu's
derivative 𝟏{x > 0} in a backward pass and indicator tests are covered. The limit is the population-regression law
μ_K of the resampled program (`Programs.Measurable.limLaw`), constructed by recursion over the instructions. For
pseudo-Lipschitz φ it is the law of the PL theory's Z (`netsor_measurable_pl_limit`); for Borel φ with any transposes
it is the law of TP3's Z read through eq:ExpectationPartialDer (`netsor_measurable_zdot_identification`; with
Gaussian initial vectors `netsor_measurable_zdot_identification_iv`, `netsor_measurable_master_tp3_iv`); TP1's / TP2's
N(μ, Σ) with input G-vars, one orientation per matrix or BP-like, is `netsor_controlled_gaussian_limit` /
`netsor_bplike_gaussian_limit`. No rule computes from them and they have no exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsMeasurable"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.Measurable.IdentifyRow",
                                 "TensorEngine.Proofs.Programs.Initial.BPLikeDefs",
                                 "TensorEngine.Proofs.Programs.Initial.ZDefs",
                                 "Mathlib.Probability.Distributions.Gaussian.Basic", "Mathlib.Analysis.Matrix.Order")
LEAN_OPENS = ("MeasureTheory", "scoped MatrixOrder", "scoped Matrix")
EXTRA_THEOREMS: tuple[str, ...] = ()


def _poly(f: str) -> str:
    return f"∃ (A : ℝ) (p : ℕ), ∀ u, |{f} u| ≤ A * (1 + ‖u‖) ^ p"


def _ctrl(f: str) -> str:
    return f"∃ (A B β : ℝ), 0 < β ∧ β < 2 ∧ ∀ u, |{f} u| ≤ A * Real.exp (B * ‖u‖ ^ β)"


def _lim(mat: str, tr: str, sig: str, phi: str, psi: str, K: str) -> str:
    return f"∫ u, {psi} u ∂(Programs.Measurable.limLaw {mat} {tr} {sig} {phi} {K})"


def _avg(mat: str, tr: str, sig: str, phi: str, psi: str, K: str, ws: str) -> str:
    return f"(∑ i, {psi} (Programs.gvarsT {mat} {tr} {sig} {phi} n {K} {ws} i)) / n"


def _rate(M: str, mat: str, tr: str, sig: str, phi: str, psi: str, K: str) -> str:
    return (f"∀ (ε : ℝ), 0 < ε → ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →\n"
            f"      Programs.matsLaw {M} n {{Ws | ε ≤\n          |{_avg(mat, tr, sig, phi, psi, K, 'Ws')}\n"
            f"          - {_lim(mat, tr, sig, phi, psi, K)}|}} ≤ C / (n : ENNReal) ^ 2")


def _as(M: str, mat: str, tr: str, sig: str, phi: str, psi: str, K: str) -> str:
    return (f"(∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx {M} n → ℝ),\n"
            f"      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw {M} n) →\n"
            f"      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_avg(mat, tr, sig, phi, psi, K, '(W n ω)')}) Filter.atTop\n"
            f"        (nhds ({_lim(mat, tr, sig, phi, psi, K)})))")


NETSOR_MEASURABLE_MASTER_RATE = Claim(
    name="netsor_measurable_master_rate",
    used_by=("No rule reads it: research on discontinuous nonlinearities (relu's derivative 𝟏{x > 0}, sign) and "
             "tests (indicators) beyond the pseudo-Lipschitz class of `netsor_general_master_as`"),
    statement=("NETSOR⊤ with Gaussian n x n matrices, each used any number of times in either orientation "
               "(transposes in any order), no nondegeneracy; every nonlinearity φ_k Borel with |φ_k(u)| <= "
               "A(1 + ‖u‖)^p (P76 Theorem A, TP3 [N:186-200]'s hypotheses: Borel measurability and polynomial "
               "bounds, no continuity). For every Borel polynomially bounded test ψ, ψ is μ_K-integrable and for "
               "every ε > 0 there is C < ∞ with P(|(1/n) Σ_i ψ(g_i) − E ψ(Z)| >= ε) <= C/n² for every n >= 1, "
               "Z ~ μ_K the limit row law: μ_(k+1) is the law of (u, c_*ᵀY(u) + d_*ᵀU(u) + √q_* N), u ~ μ_k, "
               "N ~ N(0, 1) independent, with c_*, d_* the population regression of the new input on the retained "
               "same-class inputs, applied to their G-vars Y, and on the retained opposite-class inputs U (the Stein "
               "correction), q_* its residual variance. Hence a.s. convergence under any coupling of the widths (any "
               "probability space with measurable maps W_n of law `matsLaw M n`), for each fixed test. Tests of "
               "non-G vectors (h_k = φ_k(g) and what follows) are covered too: ψ∘φ is again Borel and polynomially "
               "bounded. C is not explicit. Initial vectors 𝒱 and LinComb are not separate instructions: covered by encoding them "
               "as G-vars and nonlinearities. μ_K is the law of TP3's Z read through eq:ExpectationPartialDer "
               "(`netsor_measurable_zdot_identification`, `netsor_measurable_master_tp3`; with Gaussian initial "
               "vectors `netsor_measurable_master_tp3_iv`); for pseudo-Lipschitz φ also the PL theory's Z "
               "(`netsor_measurable_pl_limit`)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) → (∀ k, {_poly("φ k")}) →
  ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ), Measurable ψ → ({_poly("ψ")}) →
    Integrable ψ (Programs.Measurable.limLaw mat tr σ φ K) ∧
    ({_rate("M", "mat", "tr", "σ", "φ", "ψ", "K")}) ∧
    {_as("M", "mat", "tr", "σ", "φ", "ψ", "K")}
""",
)

NETSOR_CONTROLLED_MASTER_RATE = Claim(
    name="netsor_controlled_master_rate",
    used_by=("No rule reads it: research on nonlinearities and tests of subquadratic-exponential growth "
             "(e^{|x|}, discontinuous ones included) beyond the polynomially bounded class of "
             "`netsor_measurable_master_rate`"),
    statement=("NETSOR with Gaussian n x n matrices, each used any number of times in one orientation only (a "
               "matrix used only transposed counts as its transpose); every nonlinearity φ_k Borel and controlled, "
               "|φ_k(u)| <= A e^{B‖u‖^β} with 0 < β < 2 (TP1 `defn:controlled` with exponent 2 − ε, 0 < ε <= 2: "
               "ε = 2 is the bounded case, covered with any β; a literal ε > 2 is ill-posed, P76 §9.3; P76 Theorem "
               "B, no continuity). For every Borel controlled test ψ of the G-vars, ψ is μ_K-integrable and for "
               "every ε > 0 there is C < ∞ with P(|(1/n) Σ_i ψ(g_i) − E ψ(Z)| >= ε) <= C/n² for every n >= 1, "
               "Z ~ μ_K the limit row law of `netsor_measurable_master_rate` (here with no Stein correction: no "
               "input is retained in the opposite class). Hence a.s. convergence under any coupling of the widths, "
               "for each fixed test. C is not explicit. TP1's initial G-vars with means (N6) are reached by a "
               "shift: the later φ_k and ψ read g + μ, still controlled. μ_K is TP1's Gaussian N(μ, Σ) "
               "(`netsor_controlled_gaussian_limit`, with input G-vars of any mean and covariance)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ j k, mat j = mat k → tr j = tr k) →
  (∀ k, Measurable (φ k)) → (∀ k, {_ctrl("φ k")}) →
  ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ), Measurable ψ → ({_ctrl("ψ")}) →
    Integrable ψ (Programs.Measurable.limLaw mat tr σ φ K) ∧
    ({_rate("M", "mat", "tr", "σ", "φ", "ψ", "K")}) ∧
    {_as("M", "mat", "tr", "σ", "φ", "ψ", "K")}
""",
)

NETSOR_MEASURABLE_PL_LIMIT = Claim(
    name="netsor_measurable_pl_limit",
    used_by=("No rule reads it: ties `netsor_measurable_master_rate`'s limit μ_K to the PL theory's Z "
             "(`netsor_general_master_as`), and through `netsor_zdot_identification` to TP3's Ẑ + Ż, for "
             "pseudo-Lipschitz programs"),
    statement=("For NETSOR⊤ with pseudo-Lipschitz φ_k (the program of `netsor_general_master_as`): for every "
               "pseudo-Lipschitz test ψ, E_μ_K ψ = E ψ(Z) with Z = `zG K θ*`(ξ), ξ ~ N(0, I) the PL theory's "
               "limit row, and μ_K is the law of Z (both rates hold for the same averages, so the limits agree)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) → ∀ K : ℕ,
    (∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
      ∫ u, ψ u ∂(Programs.Measurable.limLaw mat tr σ φ K)
        = ∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ) ∂(Programs.stdPi K)) ∧
    Programs.Measurable.limLaw mat tr σ φ K
      = (Programs.stdPi K).map (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K))
""",
)

_W_MAT, _W_TR, _W_SIG = "(fun _ : ℕ => (0 : Fin 1))", "(fun k => decide (k = 1))", "(fun _ => 1)"

NETSOR_MEASURABLE_WITNESS = Claim(
    name="netsor_measurable_witness",
    used_by="non-vacuity of `netsor_measurable_master_rate` beyond the pseudo-Lipschitz class",
    statement=("φ_0 = 1, φ_k(u) = 𝟏{u_0 > 0} (k >= 1) and the test ψ(u) = 𝟏{u_1 > 0} are Borel and polynomially "
               "bounded (A = 1, p = 0), φ_1 is not pseudo-Lipschitz of any degree and ψ is not continuous; for the "
               "program with one matrix used forward then transposed (g⁰ = W1/√n, g¹ = Wᵀ𝟏{g⁰ > 0}/√n) the "
               "O(n⁻²) bound of `netsor_measurable_master_rate` holds for ψ, and the limit mean of g¹ is positive: "
               "E_μ₂ g¹ = d_* = E[N𝟏{N > 0}] > 0, the Stein term of the transposed use (the gradient-independence "
               "reading gives 0)."),
    terms=(),
    lean_identity=f"""
let φ : (k : ℕ) → (Fin k → ℝ) → ℝ := fun k u => if h : 0 < k then (if 0 < u ⟨0, h⟩ then 1 else 0) else 1
let ψ : (Fin 2 → ℝ) → ℝ := fun u => if 0 < u 1 then 1 else 0
(∀ k, Measurable (φ k)) ∧ (∀ k, {_poly("φ k")}) ∧
  Measurable ψ ∧ ({_poly("ψ")}) ∧
  (¬ ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ 1) L p) ∧ ¬ Continuous ψ ∧
  ({_rate("1", _W_MAT, _W_TR, _W_SIG, "φ", "ψ", "2")}) ∧
  0 < ∫ u, u 1 ∂(Programs.Measurable.limLaw {_W_MAT} {_W_TR} {_W_SIG} φ 2)
""",
)

_C_TR = "(fun _ => false)"

NETSOR_CONTROLLED_WITNESS = Claim(
    name="netsor_controlled_witness",
    used_by="non-vacuity of `netsor_controlled_master_rate` beyond the polynomially bounded class",
    statement=("φ_0 = 1, φ_k(u) = e^{|u_0|} (k >= 1) and the test ψ(u) = e^{|u_1|} are Borel and controlled (β = 1), "
               "φ_1 and ψ are not polynomially bounded; the program with one matrix used forward twice (g⁰ = W1/√n, "
               "g¹ = We^{|g⁰|}/√n) uses it in one orientation, and the O(n⁻²) bound of "
               "`netsor_controlled_master_rate` holds for ψ. In the limit g¹ = c_*g⁰ + √q_* N' with innovation "
               "variance q_* = Var e^{|N|} > 0, so its law is not a function of g⁰."),
    terms=(),
    lean_identity=f"""
let φ : (k : ℕ) → (Fin k → ℝ) → ℝ := fun k u => if h : 0 < k then Real.exp |u ⟨0, h⟩| else 1
let ψ : (Fin 2 → ℝ) → ℝ := fun u => Real.exp |u 1|
(∀ j k, {_W_MAT} j = {_W_MAT} k → {_C_TR} j = {_C_TR} k) ∧
  (∀ k, Measurable (φ k)) ∧ (∀ k, {_ctrl("φ k")}) ∧
  Measurable ψ ∧ ({_ctrl("ψ")}) ∧
  (¬ {_poly("φ 1")}) ∧ (¬ {_poly("ψ")}) ∧
  ({_rate("1", _W_MAT, _C_TR, _W_SIG, "φ", "ψ", "2")}) ∧
  0 < Programs.Measurable.qStar {_W_MAT} {_C_TR} {_W_SIG} φ (Programs.Measurable.limLaw {_W_MAT} {_C_TR} {_W_SIG} φ 1)
""",
)

_Z, _H, _X = ("Programs.Measurable.zRow mat tr σ φ K", "Programs.Measurable.zHat mat tr σ φ K",
              "Programs.Measurable.xRow mat tr σ φ K")
_IDX, _G = "Programs.Measurable.oppIdx mat tr k", "(Programs.stdPi K)"
_C = f"(Matrix.of fun t t' : {_IDX} => ∫ ξ, {_X} t ξ * {_X} t' ξ ∂{_G})"
_B = f"(fun t : {_IDX} => ∫ ξ, {_H} t ξ * {_X} k ξ ∂{_G})"
_DOT = f"(fun ξ => {_Z} ξ k - {_H} k ξ)"

NETSOR_MEASURABLE_ZDOT_IDENTIFICATION = Claim(
    name="netsor_measurable_zdot_identification",
    used_by=("No rule reads it: identifies the limit μ_K of `netsor_measurable_master_rate` with TP3's Z (defn:Z "
             "[N:108-134] read through eq:ExpectationPartialDer [N:222-231]) for Borel polynomially bounded φ, any "
             "transposes"),
    statement=("Setting: Borel polynomially bounded φ_k, any transposes, no nondegeneracy, every K, programs without "
               "initial vectors 𝒱 (with ZInit: `netsor_measurable_zdot_identification_iv`). "
               "Z = `zRow K`(ξ), ξ ~ N(0, I_K), with Z_k = m_*(Z_<k) + √q_* ξ_k. "
               "x_a = `xRow K a` = σ_a φ_a(Z_<a) is TP3's σ_W Z^x when σ_a = σ_W(mat a); Lean allows per-use σ_a, "
               "which is more general. "
               "Ẑ_j = `zHat K j` = Σ_s L_js ξ_s, with L the population Cholesky factor of the inputs per class "
               "(matrix, orientation). "
               "`oppIdx k` is all earlier uses of the class opposite to k, a superset of TP3's \"W^⊤y introduced "
               "before x\"; this is harmless because every solution of the normal equations gives the same Ż. "
               "(0) μ_K is the law of Z, and Z is a function of Ẑ ([N:125]). "
               "(1) Ẑ is centred Gaussian with Cov(Ẑ_i, Ẑ_j) = [same class] E x_i x_j (ZHat [N:119]). "
               "(2) The Ẑ of each class are independent of the others. "
               "(3) Ż_k = Z_k − Ẑ_k = Σ_t b_t x_t at every row. "
               "(4) E[x_t Ż_k] = E[Ẑ_t x_k] (lemma:DtrxAdjunction). "
               "(5) Every a with C a = b (C_tt' = E x_t x_t', b_t = E Ẑ_t x_k) gives Ż_k = Σ_t a_t x_t a.s. "
               "(6) C C⁺b = b, so TP3's a = C⁺b solves it, where C⁺ = cfc (x ↦ x⁻¹) C is the Moore–Penrose inverse "
               "of the symmetric PSD C. "
               "With x carrying σ_W, C, b and a are TP3's scaled by σ_W², σ_W and σ_W⁻¹, and Σ_t a_t x_t is TP3's "
               "Ż^{Wx}. "
               "(0)–(6) are defn:Z with ZDot's E ∂Z^x/∂Ẑ read as eq:ExpectationPartialDer (which, by the paper's "
               "rem:ExpectationPartialDer, not formalised here, agrees with the symbolic derivative where defined). "
               "ZDot as printed is undefined for non-differentiable φ; reading it with a.e. derivatives (not the paper's "
               "text) is false for a discontinuous φ (`zdot_ae_derivative_counterexample`, tp3 9a#20)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) → (∀ k, {_poly("φ k")}) → ∀ K : ℕ,
    Programs.Measurable.limLaw mat tr σ φ K = {_G}.map ({_Z}) ∧
    (∀ ξ ξ' : Fin K → ℝ, (∀ j : Fin K, {_H} j ξ = {_H} j ξ') → {_Z} ξ = {_Z} ξ') ∧
    ProbabilityTheory.IsGaussian ({_G}.map fun ξ (j : Fin K) => {_H} j ξ) ∧
    (∀ j : Fin K, ∫ ξ, {_H} j ξ ∂{_G} = 0) ∧
    (∀ i j : Fin K, ∫ ξ, {_H} i ξ * {_H} j ξ ∂{_G}
      = if Programs.cls mat tr i = Programs.cls mat tr j then ∫ ξ, {_X} i ξ * {_X} j ξ ∂{_G} else 0) ∧
    (∀ w : Fin (2 * M),
      ProbabilityTheory.IndepFun (fun ξ (j : Fin K) => if Programs.cls mat tr j = w then {_H} j ξ else 0)
        (fun ξ (j : Fin K) => if Programs.cls mat tr j = w then 0 else {_H} j ξ) {_G}) ∧
    ∀ k : Fin K,
      (∃ b : {_IDX} → ℝ, ∀ ξ, {_Z} ξ k = {_H} k ξ + ∑ t, b t * {_X} t ξ) ∧
      (∀ t : {_IDX}, ∫ ξ, {_X} t ξ * ({_Z} ξ k - {_H} k ξ) ∂{_G} = ∫ ξ, {_H} t ξ * {_X} k ξ ∂{_G}) ∧
      (∀ a : {_IDX} → ℝ, {_C} *ᵥ a = {_B} → {_DOT} =ᵐ[{_G}] fun ξ => ∑ t, a t * {_X} t ξ) ∧
      {_C} *ᵥ (cfc (·⁻¹ : ℝ → ℝ) {_C} *ᵥ {_B}) = {_B} ∧
      {_DOT} =ᵐ[{_G}] fun ξ => ∑ t, (cfc (·⁻¹ : ℝ → ℝ) {_C} *ᵥ {_B}) t * {_X} t ξ
""",
)

_ZLIM = "∫ ξ, ψ (Programs.Measurable.zRow mat tr σ φ K ξ) ∂(Programs.stdPi K)"

NETSOR_MEASURABLE_MASTER_TP3 = Claim(
    name="netsor_measurable_master_tp3",
    used_by=("No rule reads it: TP3's NETSOR⊤ Master Theorem thm:NetsorTMasterTheorem [N:186-200] for programs "
             "without initial vectors, with the limit Z of `netsor_measurable_zdot_identification`; with them "
             "`netsor_measurable_master_tp3_iv`"),
    statement=("thm:NetsorTMasterTheorem [N:186-200] without initial vectors 𝒱: Borel polynomially bounded φ_k, any transposes, Gaussian n x n "
               "matrices; for every Borel polynomially bounded test ψ, ψ(Z) is integrable and for every ε > 0 there is "
               "C < ∞ with P(|(1/n) Σ_i ψ(g_i) − E ψ(Z)| >= ε) <= C/n² for every n >= 1, hence a.s. convergence under "
               "any coupling of the widths, for Z = `zRow K`(ξ), ξ ~ N(0, I_K); that this Z is TP3's Z read through "
               "eq:ExpectationPartialDer is `netsor_measurable_zdot_identification`, not this statement. Stronger than TP3: rate C/n², any "
               "coupling. Tests of non-G vectors h = φ(g) are tests ψ∘φ; LinComb by encoding."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) → (∀ k, {_poly("φ k")}) →
  ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ), Measurable ψ → ({_poly("ψ")}) →
    Integrable (fun ξ => ψ (Programs.Measurable.zRow mat tr σ φ K ξ)) (Programs.stdPi K) ∧
    (∀ (ε : ℝ), 0 < ε → ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
      Programs.matsLaw M n {{Ws | ε ≤ |{_avg("mat", "tr", "σ", "φ", "ψ", "K", "Ws")} - {_ZLIM}|}} ≤ C / (n : ENNReal) ^ 2) ∧
    (∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),
      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw M n) →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_avg("mat", "tr", "σ", "φ", "ψ", "K", "(W n ω)")}) Filter.atTop
        (nhds ({_ZLIM})))
""",
)

ZDOT_AE_DERIVATIVE_COUNTEREXAMPLE = Claim(
    name="zdot_ae_derivative_counterexample",
    used_by=("tp3 9a#20: TP3's ZDot [N:125-131] read with a.e. derivatives (a reading the paper does not print) "
             "is false for a discontinuous φ"),
    statement=("The program of `netsor_measurable_witness` (g⁰ = W1/√n, g¹ = Wᵀ𝟏{g⁰ > 0}/√n, φ_1 = 𝟏{u_0 > 0}, "
               "Borel and bounded, so admitted by thm:NetsorTMasterTheorem [N:186-200]). φ_1 has derivative 0 at every "
               "u with u_0 ≠ 0 (all but a Ẑ^{g⁰}-null set), so ZDot read with a.e. derivatives gives Ż^{g¹} = "
               "Z^1 E[∂φ_1/∂Ẑ^{g⁰}] = 0 and E Z^{g¹} = E Ẑ^{g¹} = 0 (Ẑ centred). But for the test ψ(u) = u_1 the "
               "averages (1/n) Σ_α g¹_α converge at rate n⁻², hence a.s. under any coupling, to E_μ₂ g¹ > 0. The symbolic "
               "derivative of rem:PartialDer [N:207] is undefined here."),
    terms=(),
    lean_identity=f"""
let φ : (k : ℕ) → (Fin k → ℝ) → ℝ := fun k u => if h : 0 < k then (if 0 < u ⟨0, h⟩ then 1 else 0) else 1
let ψ : (Fin 2 → ℝ) → ℝ := fun u => u 1
(∀ v : Fin 1 → ℝ, v 0 ≠ 0 → HasFDerivAt (φ 1) (0 : (Fin 1 → ℝ) →L[ℝ] ℝ) v) ∧
  ∫ ξ, Programs.Measurable.zHat {_W_MAT} {_W_TR} {_W_SIG} φ 2 1 ξ ∂(Programs.stdPi 2) = 0 ∧
  ({_rate("1", _W_MAT, _W_TR, _W_SIG, "φ", "ψ", "2")}) ∧
  {_as("1", _W_MAT, _W_TR, _W_SIG, "φ", "ψ", "2")} ∧
  0 < ∫ u, ψ u ∂(Programs.Measurable.limLaw {_W_MAT} {_W_TR} {_W_SIG} φ 2)
""",
)

_GZ = "Programs.IV.zBP mat {tr} σ φ μ (CFC.sqrt S) K"
_GNU = "∂(Programs.stdPi (d + K))"


def _gauss(tr: str, same: str, test: str) -> str:
    """The Gaussian row's mean and covariance (TP1/TP2 `eqn:extendedMuSigma`), then integrability, the C/n² rate and
    a.s. convergence of every Borel test of class ``test``, as in `netsor_bplike_inputs`."""
    g = "Programs.IV.gvarsV mat " + tr + " σ (Programs.IV.liftV φ) Programs.IV.zeroV n {0}.1 K {0}.2 j"
    avg = "(∑ j, ψ (Fin.append ({0}.1 j) (" + g + "))) / n"
    lim = f"∫ ξ, ψ (Z ξ) {_GNU}"
    return f"""let Z := {_GZ.format(tr=tr)}
  (∃ B : Fin (d + K) → Fin (d + K) → ℝ, ∀ ξ, Z ξ = Fin.append μ 0 + Programs.mv B ξ) ∧
  (∀ i j : Fin d, ∫ ξ, (Z ξ (Fin.castAdd K i) - μ i) * (Z ξ (Fin.castAdd K j) - μ j) {_GNU} = S i j) ∧
  (∀ (i : Fin d) (t : Fin K), ∫ ξ, (Z ξ (Fin.castAdd K i) - μ i) * Z ξ (Fin.natAdd d t) {_GNU} = 0) ∧
  (∀ s t : Fin K, ∫ ξ, Z ξ (Fin.natAdd d s) * Z ξ (Fin.natAdd d t) {_GNU}
    = if {same} then σ s * σ t
      * ∫ ξ, φ s (fun c => Z ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le d) c))
        * φ t (fun c => Z ξ (Fin.castLE (Nat.add_le_add_left t.isLt.le d) c)) {_GNU}
      else 0) ∧
  ∀ ψ : (Fin (d + K) → ℝ) → ℝ, Measurable ψ → ({test}) →
    Integrable (fun ξ => ψ (Z ξ)) (Programs.stdPi (d + K)) ∧
    (∀ ε : ℝ, 0 < ε → ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
      Programs.IV.ivLaw M n μ S {{q | ε ≤ |{avg.format("q")} - {lim}|}} ≤ C / (n : ENNReal) ^ 2) ∧
    ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω)
      (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Programs.Idx M n → ℝ)),
      (∀ n, Measurable (q n)) → (∀ n, P.map (q n) = Programs.IV.ivLaw M n μ S) →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {avg.format("(q n ω)")}) Filter.atTop (nhds ({lim}))"""


_GAUSS_INPUTS = ("d input G-vars with iid N(μ, S) rows (S ⪰ 0, possibly singular) independent of M matrices with iid "
                 "N(0, 1) entries (`IV.ivLaw`); K G-vars g_k = W σ_k φ_k(v, g_(<k))/√n with W = W_(mat k), or its "
                 "transpose when tr k; ")
_GAUSS_ROW = ("Then Z = `IV.zBP` = (μ, 0) + Bξ, ξ ~ N(0, I), has Cov(Z^v) = S, Z^v uncorrelated with Z^g and "
              "E Z^g_s Z^g_t = σ_sσ_t E φ_s φ_t(Z) ")
_GAUSS_TEST = ("; for every Borel test ψ of (v, g_(<K)) in the class of the φ_k, ψ(Z) is integrable, "
               "P(|(1/n) Σ_α ψ(v_α, g_α) − E ψ(Z)| >= ε) <= C/n² for n >= 1, and the average → E ψ(Z) a.s. under "
               "any coupling of the widths. ")
_GAUSS_DIFFS = ("Differences: σ per use (0 allowed); C/n² and a.s. under every coupling; LinComb by encoding; φ_k "
                "for k >= K must be Borel; C not explicit")

NETSOR_CONTROLLED_GAUSSIAN_LIMIT = Claim(
    name="netsor_controlled_gaussian_limit",
    used_by=("No rule reads it: TP1's NETSOR master theorem as stated, for Borel controlled nonlinearities and "
             "tests (the controlled counterpart of `netsor_bplike_inputs`)"),
    statement=("TP1 `thm:netsorMasterTheorem` [L:490] with `eqn:extendedMuSigma` [L:466] for Borel controlled φ "
               "and ψ (|f(u)| <= A e^{B‖u‖^β}, 0 < β < 2: `defn:controlled` [L:479]): " + _GAUSS_INPUTS
               + "each matrix in one orientation (all forward is TP1's NETSOR); φ_k Borel, controlled for k < K; the orientation and measurability hypotheses range over all indices, which "
               "loses nothing since uses from K on are free. "
               + _GAUSS_ROW + "for two uses of one matrix, else 0" + _GAUSS_TEST + _GAUSS_DIFFS
               + "; a matrix used only transposed goes beyond TP1."),
    terms=(),
    lean_identity=f"""
∀ {{M d : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ),
  (∀ j k, mat j = mat k → tr j = tr k) → S.PosSemidef → (∀ k, Measurable (φ k)) → (∀ k < K, {_ctrl("φ k")}) →
  {_gauss("tr", "mat s = mat t", _ctrl("ψ"))}
""",
)

NETSOR_BPLIKE_GAUSSIAN_LIMIT = Claim(
    name="netsor_bplike_gaussian_limit",
    used_by=("No rule reads it: TP2's BP-like NETSOR⊤ master theorem as stated, for Borel polynomially bounded "
             "nonlinearities and tests (the Borel counterpart of `netsor_bplike_inputs`)"),
    statement=("TP2 `thm:netsorTMasterTheoremFormal` [F:201-214] with `eqn:extendedMuSigma` [F:179-189] for Borel "
               "polynomially bounded φ and ψ (|f(u)| <= A(1 + ‖u‖)^p), moment-free (no C-vars or Moment; TP2's ⊤⁺ "
               "form with polynomially bounded ψ is false, tp2 9a#22): " + _GAUSS_INPUTS + "either orientation in "
               "any order; BP-like (`defn:BPlike` [F:157-165]): readouts ro (possibly none) of mean 0 with S_ij = 0 "
               "across the readout partition, and `IV.BPLikeV` (negating the readouts and the transposed uses "
               "negates φ_k of a transposed use and fixes φ_k of a forward use, on all of ℝ^(d+k)); φ_k Borel, "
               "polynomially bounded for k < K. " + _GAUSS_ROW + "for uses of one matrix in one orientation, else 0"
               + _GAUSS_TEST + _GAUSS_DIFFS + "; `IV.BPLikeV` and the paper's defn:BPlike are incomparable (tp2 9a#21), so this is not TP2's theorem "
               "for every BP-like program."),
    terms=(),
    lean_identity=f"""
∀ {{M d : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (ro : Fin d → Bool) (K : ℕ),
  S.PosSemidef → (∀ k, Measurable (φ k)) → (∀ k < K, {_poly("φ k")}) →
  (∀ i, ro i = true → μ i = 0) → (∀ i j, ro i ≠ ro j → S i j = 0) → Programs.IV.BPLikeV tr φ ro K →
  {_gauss("tr", "mat s = mat t ∧ tr s = tr t", _poly("ψ"))}
""",
)

_ZV, _HV, _XV = ("Programs.IV.zRowV mat tr σ φ μ S K", "Programs.IV.zHatV mat tr σ φ μ S K",
                 "Programs.IV.xRowV mat tr σ φ μ S K")
_GV = "(Programs.stdPi (d + K))"
_OPPV = "Programs.Measurable.oppIdx mat tr k"
_CV = f"(Matrix.of fun t t' : {_OPPV} => ∫ ξ, {_XV} t ξ * {_XV} t' ξ ∂{_GV})"
_BV = f"(fun t : {_OPPV} => ∫ ξ, {_HV} (d + t) ξ * {_XV} k ξ ∂{_GV})"
_DOTV = f"(fun ξ => {_ZV} ξ (Fin.natAdd d k) - {_HV} (d + k) ξ)"
_PREDV = "d ≤ (c : ℕ) ∧ Programs.cls mat tr (c - d) = w"
_IV_HYPS = """∀ {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ),
  S.PosSemidef → (∀ k, Measurable (φ k)) → (∀ k, """ + _poly("φ k") + ") →"
_IV_SETTING = ("TP3 setup:netsort [N:54] with initial vectors: d initial vectors with iid N(μ, S) rows (S ⪰ 0, "
               "possibly singular) independent of M matrices with iid N(0, 1) entries (`IV.ivLaw`); K G-vars g_k = W x_k/√n, "
               "W = W_(mat k) or its transpose when tr k (transposes in any order), x_k = σ_k φ_k(v, g_(<k)); every "
               "φ_k Borel with |φ_k(u)| <= A(1 + ‖u‖)^p (those from K on are not executed). ")

NETSOR_MEASURABLE_ZDOT_IDENTIFICATION_IV = Claim(
    name="netsor_measurable_zdot_identification_iv",
    used_by=("No rule reads it: TP3's Z (defn:Z [N:108-134] with ZInit [N:111], ZDot read through "
             "eq:ExpectationPartialDer [N:222-231]) for programs with Gaussian initial vectors, the limit of "
             "`netsor_measurable_master_tp3_iv`"),
    statement=(_IV_SETTING + "Z = `IV.zRowV K`(ξ), ξ ~ N(0, I_(d+K)), is the row (Z^v, Z^g) read from Theorem A's "
               "limit row of the encoding whose first d G-vars are fresh matrices on the input 1; Ẑ = `IV.zHatV K` "
               "(Ẑ^v = Z^v; Ẑ^g the encoding's population-Cholesky Ẑ); x_a = `IV.xRowV K a` = σ_a φ_a(Z^v, Z^g_(<a)), "
               "TP3's σ_W Z^x when σ_a = σ_W(mat a) (Lean allows per-use σ_a). "
               "(ZInit) Z^v ~ N(μ, S) and Ẑ^v = Z^v (so Ż^v = 0). "
               "(0) Z is a function of Ẑ ([N:125]). "
               "(1) Ẑ is jointly Gaussian; Ẑ^g is centred with Cov(Ẑ^g_s, Ẑ^g_t) = [same class] E x_s x_t "
               "(ZHat [N:119]). "
               "(2) The Ẑ^g of each class (matrix, orientation) is independent of (Ẑ^v, the Ẑ^g of the other classes) "
               "(ZHat [N:124]); applied to every class this makes all classes and Ẑ^v mutually independent. "
               "For each G-var k, over `oppIdx k`, all earlier uses of the opposite class (a superset of TP3's "
               "\"W^⊤y introduced before x\", same Ż since every solution of the normal equations gives the same Ż): "
               "(3) Ż_k = Z^g_k − Ẑ^g_k = Σ_t b_t x_t at every row. "
               "(4) E[x_t Ż_k] = E[Ẑ^g_t x_k] (lemma:DtrxAdjunction). "
               "(5) Every a with C a = b (C_tt' = E x_t x_t', b_t = E Ẑ^g_t x_k) gives Ż_k = Σ_t a_t x_t a.s. "
               "(6) C C⁺b = b for C⁺ = cfc (x ↦ x⁻¹) C, the Moore–Penrose inverse, so TP3's a = C⁺b solves it. "
               "With x carrying σ_W, C, b and a are TP3's scaled by σ_W², σ_W and σ_W⁻¹, and Σ_t a_t x_t is TP3's "
               "Ż^{Wx}. ZDot as printed is undefined for non-differentiable φ (tp3 9a#20); this is defn:Z with "
               "eq:ExpectationPartialDer, the paper's derivative-free reading."),
    terms=(),
    lean_identity=f"""
{_IV_HYPS} ∀ K : ℕ,
    {_GV}.map (fun ξ (i : Fin d) => {_ZV} ξ (Fin.castAdd K i)) = Programs.IV.ivRow μ S ∧
    (∀ ξ (i : Fin d), {_HV} i ξ = {_ZV} ξ (Fin.castAdd K i)) ∧
    (∀ ξ ξ' : Fin (d + K) → ℝ, (∀ c : Fin (d + K), {_HV} c ξ = {_HV} c ξ') → {_ZV} ξ = {_ZV} ξ') ∧
    ProbabilityTheory.IsGaussian ({_GV}.map fun ξ (c : Fin (d + K)) => {_HV} c ξ) ∧
    (∀ j : Fin K, ∫ ξ, {_HV} (d + j) ξ ∂{_GV} = 0) ∧
    (∀ s t : Fin K, ∫ ξ, {_HV} (d + s) ξ * {_HV} (d + t) ξ ∂{_GV}
      = if Programs.cls mat tr s = Programs.cls mat tr t then ∫ ξ, {_XV} s ξ * {_XV} t ξ ∂{_GV} else 0) ∧
    (∀ w : Fin (2 * M),
      ProbabilityTheory.IndepFun (fun ξ (c : Fin (d + K)) => if {_PREDV} then {_HV} c ξ else 0)
        (fun ξ (c : Fin (d + K)) => if {_PREDV} then 0 else {_HV} c ξ) {_GV}) ∧
    ∀ k : Fin K,
      (∃ b : {_OPPV} → ℝ, ∀ ξ, {_ZV} ξ (Fin.natAdd d k) = {_HV} (d + k) ξ + ∑ t, b t * {_XV} t ξ) ∧
      (∀ t : {_OPPV}, ∫ ξ, {_XV} t ξ * {_DOTV} ξ ∂{_GV} = ∫ ξ, {_HV} (d + t) ξ * {_XV} k ξ ∂{_GV}) ∧
      (∀ a : {_OPPV} → ℝ, {_CV} *ᵥ a = {_BV} → {_DOTV} =ᵐ[{_GV}] fun ξ => ∑ t, a t * {_XV} t ξ) ∧
      {_CV} *ᵥ (cfc (·⁻¹ : ℝ → ℝ) {_CV} *ᵥ {_BV}) = {_BV} ∧
      {_DOTV} =ᵐ[{_GV}] fun ξ => ∑ t, (cfc (·⁻¹ : ℝ → ℝ) {_CV} *ᵥ {_BV}) t * {_XV} t ξ
""",
)

_AVGV = ("(∑ j, ψ (Fin.append ({0}.1 j) (Programs.IV.gvarsV mat tr σ (Programs.IV.liftV φ) Programs.IV.zeroV n {0}.1 K "
         "{0}.2 j))) / n")
_LIMV = f"∫ ξ, ψ ({_ZV} ξ) ∂{_GV}"

NETSOR_MEASURABLE_MASTER_TP3_IV = Claim(
    name="netsor_measurable_master_tp3_iv",
    used_by=("No rule reads it: TP3's NETSOR⊤ Master Theorem thm:NetsorTMasterTheorem [N:186-200] with Gaussian "
             "initial vectors, with the limit Z of `netsor_measurable_zdot_identification_iv`"),
    statement=("thm:NetsorTMasterTheorem [N:186-200] with initial vectors 𝒱. " + _IV_SETTING + "For every Borel "
               "polynomially bounded test ψ of (v, g_(<K)), ψ(Z) is integrable and for every ε > 0 there is C < ∞ with "
               "P(|(1/n) Σ_α ψ(v_α, g_α) − E ψ(Z)| >= ε) <= C/n² for every n >= 1, hence a.s. convergence under any "
               "coupling of the widths, for Z = `IV.zRowV K`(ξ), ξ ~ N(0, I_(d+K)); that this Z is TP3's Z (with "
               "ZInit) read through eq:ExpectationPartialDer is `netsor_measurable_zdot_identification_iv`, not this "
               "statement. Stronger than TP3: rate C/n², any coupling, σ per use. Tests of non-G vectors h = φ(g) are "
               "tests ψ∘φ; LinComb by encoding. C is not explicit."),
    terms=(),
    lean_identity=f"""
{_IV_HYPS}
  ∀ (K : ℕ) (ψ : (Fin (d + K) → ℝ) → ℝ), Measurable ψ → ({_poly("ψ")}) →
    Integrable (fun ξ => ψ ({_ZV} ξ)) {_GV} ∧
    (∀ ε : ℝ, 0 < ε → ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
      Programs.IV.ivLaw M n μ S {{q | ε ≤ |{_AVGV.format("q")} - {_LIMV}|}} ≤ C / (n : ENNReal) ^ 2) ∧
    ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω)
      (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Programs.Idx M n → ℝ)),
      (∀ n, Measurable (q n)) → (∀ n, P.map (q n) = Programs.IV.ivLaw M n μ S) →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_AVGV.format("(q n ω)")}) Filter.atTop (nhds ({_LIMV}))
""",
)

CLAIMS = (NETSOR_MEASURABLE_MASTER_RATE, NETSOR_MEASURABLE_PL_LIMIT, NETSOR_MEASURABLE_WITNESS,
          NETSOR_CONTROLLED_MASTER_RATE, NETSOR_CONTROLLED_WITNESS, NETSOR_MEASURABLE_ZDOT_IDENTIFICATION,
          NETSOR_MEASURABLE_MASTER_TP3, ZDOT_AE_DERIVATIVE_COUNTEREXAMPLE, NETSOR_CONTROLLED_GAUSSIAN_LIMIT,
          NETSOR_BPLIKE_GAUSSIAN_LIMIT, NETSOR_MEASURABLE_ZDOT_IDENTIFICATION_IV, NETSOR_MEASURABLE_MASTER_TP3_IV)

__all__ = claim_exports(globals())
