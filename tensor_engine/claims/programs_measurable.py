"""The master theorem for Borel nonlinearities and tests: polynomially bounded with any transposes (NETSOR⊤, P76
Theorem A) and controlled with one orientation per matrix (NETSOR, P76 Theorem B).

Lean: statements generated into `formal/TensorEngine/Generated/ProgramsMeasurable.lean`; proofs in
`formal/TensorEngine/Proofs/ProgramsMeasurable.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Measurable/`).

Area Programs and ProgramsAS need pseudo-Lipschitz nonlinearities and tests; these claims drop continuity: relu's
derivative 𝟏{x > 0} in a backward pass and indicator tests are covered. The limit is the population-regression law
μ_K of the resampled program (`Programs.Measurable.limLaw`), constructed by recursion over the instructions. For
pseudo-Lipschitz φ it is the law of the PL theory's Z (`netsor_measurable_pl_limit`); for Borel φ, any transposes
and Gaussian initial vectors, TP3's Z read through eq:ExpectationPartialDer is `netsor_measurable_zdot_identification`
and TP3's master theorem with it `netsor_measurable_master_tp3`; TP1's / TP2's N(μ, Σ) with input G-vars, one
orientation per matrix or BP-like, is `netsor_controlled_gaussian_limit` /
`netsor_bplike_gaussian_limit`. No rule computes from them and they have no exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsMeasurable"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.Initial.ZDefs",
                                 "Mathlib.Probability.Distributions.Gaussian.Basic", "Mathlib.Analysis.Matrix.Order")
LEAN_OPENS = ("MeasureTheory", "scoped MatrixOrder", "scoped Matrix")
EXTRA_THEOREMS: tuple[str, ...] = ("Programs.IV.zdot_witness",)


def _poly(f: str) -> str:
    return f"∃ (A : ℝ) (p : ℕ), ∀ u, |{f} u| ≤ A * (1 + ‖u‖) ^ p"


def _ctrl(f: str) -> str:
    return f"∃ (A B β : ℝ), 0 < β ∧ β < 2 ∧ ∀ u, |{f} u| ≤ A * Real.exp (B * ‖u‖ ^ β)"


def _lim(mat: str, tr: str, sig: str, phi: str, psi: str, K: str) -> str:
    return f"∫ u, {psi} u ∂(Programs.Measurable.limLaw {mat} {tr} {sig} {phi} 1 {K})"


def _avg(mat: str, tr: str, sig: str, phi: str, psi: str, K: str, ws: str) -> str:
    return f"(∑ i, {psi} (Programs.gvarsT {mat} {tr} {sig} {phi} n {K} {ws} i)) / n"


def _rate(M: str, mat: str, tr: str, sig: str, phi: str, psi: str, K: str) -> str:
    return (f"∀ (ε : ℝ), 0 < ε → ∀ s : ℕ, ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →\n"
            f"      Programs.matsLaw {M} n {{Ws | ε ≤\n          |{_avg(mat, tr, sig, phi, psi, K, 'Ws')}\n"
            f"          - {_lim(mat, tr, sig, phi, psi, K)}|}} ≤ C / (n : ENNReal) ^ s")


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
               "every ε > 0 and every s there is C < ∞ with P(|(1/n) Σ_i ψ(g_i) − E ψ(Z)| >= ε) <= C/nˢ for every "
               "n >= 1 (P76 states s = 2; the proof runs at moment order 4s + 4), "
               "Z ~ μ_K the limit row law: μ_(k+1) is the law of (u, c_*ᵀY(u) + d_*ᵀU(u) + √q_* N), u ~ μ_k, "
               "N ~ N(0, 1) independent, with c_*, d_* the population regression of the new input on the retained "
               "same-class inputs, applied to their G-vars Y, and on the retained opposite-class inputs U (the Stein "
               "correction), q_* its residual variance; μ_K is the law of Z = `zRow K`(ξ), ξ ~ N(0, I_K), the same "
               "recursion run on the innovations: Z_k = m_*(Z_<k) + √q_* ξ_k. Hence a.s. convergence under any "
               "coupling of the widths (any probability space with measurable maps W_n of law `matsLaw M n`), for "
               "each fixed test. Tests of non-G vectors (h_k = φ_k(g) and what follows) are covered too: ψ∘φ is "
               "again Borel and polynomially bounded. C is not explicit. Initial vectors 𝒱 are not a separate "
               "instruction: they are G-vars of fresh matrices on the input 1, and TP3's Z with them is read from "
               "this Z of that encoding "
               "(`netsor_measurable_zdot_identification`, `netsor_measurable_master_tp3`); for pseudo-Lipschitz φ "
               "μ_K is also the law of the PL theory's Z (`netsor_measurable_pl_limit`)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) → (∀ k, {_poly("φ k")}) → ∀ K : ℕ,
  Programs.Measurable.limLaw mat tr σ φ 1 K = (Programs.stdPi K).map (Programs.Measurable.zRow mat tr σ φ 1 K) ∧
  ∀ (ψ : (Fin K → ℝ) → ℝ), Measurable ψ → ({_poly("ψ")}) →
    Integrable ψ (Programs.Measurable.limLaw mat tr σ φ 1 K) ∧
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
               "every ε > 0 and every s there is C < ∞ with P(|(1/n) Σ_i ψ(g_i) − E ψ(Z)| >= ε) <= C/nˢ for every "
               "n >= 1 (P76 states s = 2), "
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
    Integrable ψ (Programs.Measurable.limLaw mat tr σ φ 1 K) ∧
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
      ∫ u, ψ u ∂(Programs.Measurable.limLaw mat tr σ φ 1 K)
        = ∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ) ∂(Programs.stdPi K)) ∧
    Programs.Measurable.limLaw mat tr σ φ 1 K
      = (Programs.stdPi K).map (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K))
""",
)

_ROW = "Programs.gvarsT mat tr σ φ n K {0} i"

NETSOR_MEASURABLE_RANK_STABILITY = Claim(
    name="netsor_measurable_rank_stability",
    used_by=("No rule reads it: TP3's rank stability (`thm:rankstabilitymain` [PS:129-130]) and zero stability "
             "(`lemma:zerofunStability` [P:2395], via `netsor_measurable_master_rate`) for the Borel polynomially "
             "bounded φ of `netsor_measurable_master_rate` on NETSOR⊤, beyond the pseudo-Lipschitz φ and continuous y, f_i of "
             "`netsor_rank_stability_general`"),
    statement=("Zero stability with C independent of f (f needs no measurability or growth bound), at rate "
               "n⁻ˢ and eventually a.s. under any coupling. TP3's rank stability is f = y − Σ_j b_j y^j, each "
               "vector a function of the G-row; μ_K is the law of TP3's Z "
               "(`netsor_measurable_zdot_identification`). Proof (P446 Thm 2.1): on the prefix event, restricted "
               "absolute continuity (5.2) keeps every row out of a μ_K-null Borel set containing {f ≠ 0}; first "
               "Borel–Cantelli."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) → (∀ k, {_poly("φ k")}) → ∀ K : ℕ,
  (∀ s : ℕ, ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ f : (Fin K → ℝ) → ℝ, f =ᵐ[Programs.Measurable.limLaw mat tr σ φ 1 K] 0 →
    ∀ n : ℕ, 1 ≤ n →
      Programs.matsLaw M n {{Ws | ∃ i, f ({_ROW.format("Ws")}) ≠ 0}} ≤ C / (n : ENNReal) ^ s) ∧
  ∀ f : (Fin K → ℝ) → ℝ, f =ᵐ[Programs.Measurable.limLaw mat tr σ φ 1 K] 0 →
    ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),
      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw M n) →
      ∀ᵐ ω ∂P, ∀ᶠ n in Filter.atTop, ∀ i : Fin n, f ({_ROW.format("(W n ω)")}) = 0
""",
)


def _gram_ker(ws: str) -> str:
    row = _ROW.format(ws)
    return f"LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l => (∑ i, ψ a ({row}) * ψ b ({row})) / n))"


_GRAM_STAR = ("LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>\n"
              "          ∫ u, ψ a u * ψ b u ∂(Programs.Measurable.limLaw mat tr σ φ 1 K)))")

NETSOR_MEASURABLE_GRAM_RANK_STABILITY = Claim(
    name="netsor_measurable_gram_rank_stability",
    used_by=("No rule reads it: TP3's `lemma:rankStability` (1) [P:2361-2391] (the kernel of the empirical Gram "
             "matrix; image and rank follow) for the Borel polynomially bounded φ of `netsor_measurable_master_rate`"),
    statement=("K_n = (1/n) Σ_i ψ(g_i) ψ(g_i)ᵀ, K* = E_μ_K ψψᵀ. Not in Lean: equal kernels give equal ranks and "
               "images; TP3's part (2) is `netsor_measurable_rank_stability` with f = ψ_i − Σ_j F_ij ψ_j "
               "(E f² = 0); P446 also covers ψ without growth bound. Proof (P446 Thm 2.1(3)): ker K* ⊆ ker K_n by "
               "zero stability of Σ_a (v_aᵀψ)² over a basis v_a of ker K*; ker K_n ⊆ ker K* once K_n is entrywise "
               "close to K* (`netsor_measurable_master_rate` on ψ_aψ_b)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) → (∀ k, {_poly("φ k")}) → ∀ (K l : ℕ) (ψ : Fin l → (Fin K → ℝ) → ℝ),
  (∀ a, Measurable (ψ a)) → (∀ a, {_poly("ψ a")}) →
  (∀ s : ℕ, ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
    Programs.matsLaw M n {{Ws | {_gram_ker("Ws")}
        ≠ {_GRAM_STAR}}} ≤ C / (n : ENNReal) ^ s) ∧
  ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),
    (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw M n) →
    ∀ᵐ ω ∂P, ∀ᶠ n in Filter.atTop, {_gram_ker("(W n ω)")}
        = {_GRAM_STAR}
""",
)

_W_MAT, _W_TR, _W_SIG = "(fun _ : ℕ => (0 : Fin 1))", "(fun k => decide (k = 1))", "(fun _ => 1)"

NETSOR_MEASURABLE_WITNESS = Claim(
    name="netsor_measurable_witness",
    used_by="non-vacuity of `netsor_measurable_master_rate` beyond the pseudo-Lipschitz class",
    statement=("φ_0 = 1, φ_k(u) = 𝟏{u_0 > 0} (k >= 1) and the test ψ(u) = 𝟏{u_1 > 0} are Borel and polynomially "
               "bounded (A = 1, p = 0), φ_1 is not pseudo-Lipschitz of any degree and ψ is not continuous; for the "
               "program with one matrix used forward then transposed (g⁰ = W1/√n, g¹ = Wᵀ𝟏{g⁰ > 0}/√n) the "
               "O(n⁻ˢ) bounds of `netsor_measurable_master_rate` hold for ψ, and the limit mean of g¹ is positive: "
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
  0 < ∫ u, u 1 ∂(Programs.Measurable.limLaw {_W_MAT} {_W_TR} {_W_SIG} φ 1 2)
""",
)

_C_TR = "(fun _ => false)"

NETSOR_CONTROLLED_WITNESS = Claim(
    name="netsor_controlled_witness",
    used_by="non-vacuity of `netsor_controlled_master_rate` beyond the polynomially bounded class",
    statement=("φ_0 = 1, φ_k(u) = e^{|u_0|} (k >= 1) and the test ψ(u) = e^{|u_1|} are Borel and controlled (β = 1), "
               "φ_1 and ψ are not polynomially bounded; the program with one matrix used forward twice (g⁰ = W1/√n, "
               "g¹ = We^{|g⁰|}/√n) uses it in one orientation, and the O(n⁻ˢ) bounds of "
               "`netsor_controlled_master_rate` hold for ψ. In the limit g¹ = c_*g⁰ + √q_* N' with innovation "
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
  0 < Programs.Measurable.qStar {_W_MAT} {_C_TR} {_W_SIG} φ (Programs.Measurable.limLaw {_W_MAT} {_C_TR} {_W_SIG} φ 1 1)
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
_IV_SETTING = ("TP3 setup:netsort [N:54] with initial vectors: d initial vectors with iid N(μ, S) rows independent "
               "of M matrices with iid N(0, 1) entries (`IV.ivLaw`; S ⪰ 0, possibly singular, unused by the proofs "
               "but needed for the rows to be N(μ, S)); K G-vars g_k = W x_k/√n, W = W_(mat k) or its transpose when "
               "tr k (transposes in any order), x_k = σ_k φ_k(v, g_(<k)); every φ_k Borel with |φ_k(u)| <= "
               "A(1 + ‖u‖)^p. The hypotheses range over every k, including the unexecuted k >= K, which makes this "
               "weaker than TP3, whose hypotheses constrain only the program's own φ_k. ")

NETSOR_MEASURABLE_ZDOT_IDENTIFICATION = Claim(
    name="netsor_measurable_zdot_identification",
    used_by=("No rule reads it: TP3's Z (defn:Z [N:108-134] with ZInit [N:111], ZDot read through "
             "eq:ExpectationPartialDer [N:222-231]) for programs with Gaussian initial vectors, the limit of "
             "`netsor_measurable_master_tp3`"),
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
               "Ż^{Wx}. Z is read from `zRow` of the encoding, whose law is Theorem A's limit μ_K "
               "(`netsor_measurable_master_rate`). "
               "(ZInit)–(6) are defn:Z with ZDot's E ∂Z^x/∂Ẑ read as eq:ExpectationPartialDer. Its agreement with "
               "TP3's symbolic ∂Z^x/∂Ẑ where that is defined (rem:ExpectationPartialDer) is not formalised, and the "
               "symbolic ∂ depends on how the program is written (rem:PartialDer [N:207]). ZDot as printed is "
               "undefined for non-differentiable φ; reading it with a.e. derivatives (not the paper's text) is false "
               "for a discontinuous φ (`zdot_ae_derivative_counterexample`, tp3 9a#20). Witness with a live Stein "
               "term: `Programs.IV.zdot_witness` (v ~ N(0, 1), g⁰ = Wv/√n, g¹ = Wᵀg⁰/√n: E[Z^v Ż^{g¹}] = 1)."),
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

NETSOR_MEASURABLE_MASTER_TP3 = Claim(
    name="netsor_measurable_master_tp3",
    used_by=("No rule reads it: TP3's NETSOR⊤ Master Theorem thm:NetsorTMasterTheorem [N:186-200] with Gaussian "
             "initial vectors, with the limit Z of `netsor_measurable_zdot_identification`"),
    statement=("thm:NetsorTMasterTheorem [N:186-200] with initial vectors 𝒱. " + _IV_SETTING + "For every Borel "
               "polynomially bounded test ψ of (v, g_(<K)), ψ(Z) is integrable and for every ε > 0 there is C < ∞ with "
               "P(|(1/n) Σ_α ψ(v_α, g_α) − E ψ(Z)| >= ε) <= C/n² for every n >= 1, hence a.s. convergence under any "
               "coupling of the widths, for Z = `IV.zRowV K`(ξ), ξ ~ N(0, I_(d+K)); that this Z is TP3's Z (with "
               "ZInit) read through eq:ExpectationPartialDer is `netsor_measurable_zdot_identification`, not this "
               "statement. Stronger than TP3: rate C/n², any coupling, σ per use. Tests of non-G vectors h = φ(g) are "
               "tests ψ∘φ. C is not explicit."),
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

ZDOT_AE_DERIVATIVE_COUNTEREXAMPLE = Claim(
    name="zdot_ae_derivative_counterexample",
    used_by=("tp3 9a#20: TP3's ZDot [N:125-131] read with a.e. derivatives (a reading the paper does not print) "
             "is false for a discontinuous φ"),
    statement=("The program of `netsor_measurable_witness` (g⁰ = W1/√n, g¹ = Wᵀ𝟏{g⁰ > 0}/√n, φ_1 = 𝟏{u_0 > 0}, "
               "Borel and bounded, so admitted by thm:NetsorTMasterTheorem [N:186-200]). φ_1 has derivative 0 at every "
               "u with u_0 ≠ 0 (all but a Ẑ^{g⁰}-null set), so ZDot read with a.e. derivatives gives Ż^{g¹} = "
               "Z^1 E[∂φ_1/∂Ẑ^{g⁰}] = 0 and E Z^{g¹} = E Ẑ^{g¹} = 0 (Ẑ centred). But for the test ψ(u) = u_1 the "
               "averages (1/n) Σ_α g¹_α converge at rate n⁻ˢ for every s, hence a.s. under any coupling, to "
               "E_μ₂ g¹ > 0. The symbolic derivative of rem:PartialDer [N:207] is undefined here."),
    terms=(),
    lean_identity=f"""
let φ : (k : ℕ) → (Fin k → ℝ) → ℝ := fun k u => if h : 0 < k then (if 0 < u ⟨0, h⟩ then 1 else 0) else 1
let ψ : (Fin 2 → ℝ) → ℝ := fun u => u 1
(∀ v : Fin 1 → ℝ, v 0 ≠ 0 → HasFDerivAt (φ 1) (0 : (Fin 1 → ℝ) →L[ℝ] ℝ) v) ∧
  ∫ ξ, Programs.Measurable.zHat {_W_MAT} {_W_TR} {_W_SIG} φ 1 2 1 ξ ∂(Programs.stdPi 2) = 0 ∧
  ({_rate("1", _W_MAT, _W_TR, _W_SIG, "φ", "ψ", "2")}) ∧
  {_as("1", _W_MAT, _W_TR, _W_SIG, "φ", "ψ", "2")} ∧
  0 < ∫ u, ψ u ∂(Programs.Measurable.limLaw {_W_MAT} {_W_TR} {_W_SIG} φ 1 2)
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

CLAIMS = (NETSOR_MEASURABLE_MASTER_RATE, NETSOR_MEASURABLE_PL_LIMIT, NETSOR_MEASURABLE_RANK_STABILITY,
          NETSOR_MEASURABLE_GRAM_RANK_STABILITY, NETSOR_MEASURABLE_WITNESS,
          NETSOR_CONTROLLED_MASTER_RATE, NETSOR_CONTROLLED_WITNESS, NETSOR_MEASURABLE_ZDOT_IDENTIFICATION,
          NETSOR_MEASURABLE_MASTER_TP3, ZDOT_AE_DERIVATIVE_COUNTEREXAMPLE, NETSOR_CONTROLLED_GAUSSIAN_LIMIT,
          NETSOR_BPLIKE_GAUSSIAN_LIMIT)

__all__ = claim_exports(globals())


# S-G5vd: quarantine these exact claim identities until their Lean leaves are proved.
# They intentionally do not enter CLAIMS, the generated release modules, or the axiom gate.
VARDIM_SKELETON_CLAIMS = tuple(
    Claim(name=name, used_by="No rule reads this unproved skeleton claim.", statement=statement,
          terms=(), lean_identity=identity)
    for name, statement, identity in (
        (
            "vardim_null_ratio_invariance",
            'P446 2.2: arbitrary cross factors, nonzero class scales, and class laws given by mask pushforwards.',
            """
∀ {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {φ : (k : ℕ) → Row k → ℝ} {σ τ : Fin (2*M) → ℝ} {γ δ : ℕ → ℝ} (hφ : ∀ k, Measurable (φ k)) (hg : ∀ k, PolyBounded (φ k))
  (hσ : ∀ w, σ w ≠ 0) (hτ : ∀ w, τ w ≠ 0) (k : ℕ),
SameNull ((limLaw mat tr (fun j => σ (cls mat tr j)) φ γ) k) ((limLaw mat tr (fun j => τ (cls mat tr j)) φ δ) k) ∧
  (∀ w, retained mat tr (fun j => σ (cls mat tr j)) φ ((limLaw mat tr (fun j => σ (cls mat tr j)) φ γ) k) w = retained mat tr (fun j => τ (cls mat tr j)) φ ((limLaw mat tr (fun j => τ (cls mat tr j)) φ δ) k) w) ∧
  (qStar mat tr (fun j => σ (cls mat tr j)) φ ((limLaw mat tr (fun j => σ (cls mat tr j)) φ γ) k) = 0 ↔ qStar mat tr (fun j => τ (cls mat tr j)) φ ((limLaw mat tr (fun j => τ (cls mat tr j)) φ δ) k) = 0) ∧
  (qStar mat tr (fun j => σ (cls mat tr j)) φ ((limLaw mat tr (fun j => σ (cls mat tr j)) φ γ) k) = 0 → cStar mat tr (fun j => σ (cls mat tr j)) φ ((limLaw mat tr (fun j => σ (cls mat tr j)) φ γ) k) = cStar mat tr (fun j => τ (cls mat tr j)) φ ((limLaw mat tr (fun j => τ (cls mat tr j)) φ δ) k)) ∧
  (∀ {C : Type} [DecidableEq C] (out : ℕ → C) (c : C),
    SameNull (((limLaw mat tr (fun j => σ (cls mat tr j)) φ γ) k).map (fun u j => if out j = c then u j else (0 : ℝ) : Row k → Row k))
      (((limLaw mat tr (fun j => τ (cls mat tr j)) φ δ) k).map (fun u j => if out j = c then u j else (0 : ℝ) : Row k → Row k)))
""",
        ),
        (
            "vardim_local_prefix_event",
            "P446 2.3 prefix extraction: use P76's padded rows, before cropping to an active window.",
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {S : Spec C} {T : ℕ} {r : C → ℝ} (P : MeasProgram S T) (hr : ∀ b, 0 < r b)
  {A : (k : ℕ) → (Row k → ℝ) → Prop}
  (hA : TestClass S.mat S.tr (fun a => localScale S r (cls S.mat S.tr a))
    (rowGate S T) (localTheta S S.tr r) A) (s : ℕ),
LocalPrefixSupport S T r s
""",
        ),
        (
            "vardim_borel_rank_box",
            'P446 2.3: balanced moment-free null/linear/Gram stability, using AE-zero for nonnegative zero tests.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} (c : C) (P₀ : Program C M 0) {R : ℝ} (hR : 1 ≤ R)
  (hm : ∀ k < K, Measurable (fun u => P₀.gate k u 0))
  (hg : ∀ k < K, PolyBounded (fun u => P₀.gate k u 0)),
ZeroStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
  RelationsStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
  GramStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c)
""",
        ),
        (
            "vardim_feedback_local",
            'P446 3.1: exact-composed feedback at one positive ratio, including arbitrary ratio schedules.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {P : Program C M L} {c : C} {f : Row K × Row L → ℝ} {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f),
LocalTails P ρ c f (allDraws M) ∧ RatioConclusions.{u} P .source c f ρ (allDraws M)
""",
        ),
        (
            "vardim_feedback_box",
            'P446 3.2: moving centres and box modes use box hypotheses, ratio-schedule modes use only the local ratio.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ} (hR : 1 ≤ R) (h : ∀ r ∈ ratioBox R, ExactHyp P (P.balanced r) K c f),
CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) ∧
  BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1)) (allDraws M) ∧
  Exchangeable P .source K ∧
  (TestBounded f → BalancedModes.{u} P .source c f R) ∧
  (P.globalPoly K → GlobalPoly f →
    EnvelopeMoments P .source c (K := K) (fun n : widthBox (C := C) R => n.val) ∧
    BalancedModes.{u} P .source c f R)
""",
        ),
        (
            "vardim_feedback_ratio_modes",
            'P446 3.2(4b): bounded and polynomial modes need only the single positive limiting ratio.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f)
  (n : ℕ → PosProfile C) (w : ℕ → ℝ) (hn : RatioSchedule n w ρ) (hw : Tendsto w atTop atTop),
Exchangeable P .source K ∧
  (TestBounded f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
  (P.globalPoly K → EnvelopeMoments P .source c (K := K) n) ∧
  (P.globalPoly K → GlobalPoly f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
  ((TestBounded f ∨ (P.globalPoly K ∧ GlobalPoly f)) →
    (∃ s : ℕ, Summable (fun j => (w j)⁻¹ ^ s)) →
    ConditionalAS.{u} P .source c f n (fun _ => P.balanced ρ)) ∧
  DistinctRows (K := K) P .source n (P.balanced ρ)
""",
        ),
        (
            "vardim_feedback_rank_box",
            'P446 3.3: constant-branch rigidity, parameter-free zero/relation/Gram stability, and scalar-tube transfer.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) {R : ℝ} (hR : 1 ≤ R)
  (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K),
Rigid P (ratioBox R) P.balanced K ∧
  ZeroStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) ∧
  RelationsStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) ∧
  GramStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) ∧
  TubeRelations P c (R := R) K ∧ TubeGram P c (R := R) K
""",
        ),
        (
            "vardim_controlled_forward",
            'P446 4.1: unbalanced Convention I is forward-only, with ratio-free centred Gaussian population.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) (h : CtrlHyp P c f unitScales) (hf : ∀ k < K, P.tr k = false),
(∀ k ≤ K, IsGaussian (Measure.map (WithLp.toLp 2) (P.pop unitScales k).law) ∧
    ∀ j : Fin k, ∫ u, u j ∂(P.pop unitScales k).law = 0) ∧
  P.Tails ⊤ .source K c f (fun _ => unitScales) (allDraws M) ∧
  LatticeAS.{u} P c f .source Set.univ (fun _ => unitScales)
""",
        ),
        (
            "vardim_rankfree_box",
            'P446 4.2: rank-free balanced-box feedback, no H2; linear gates and quadratic moment/test growth.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ} (h : ∀ r ∈ ratioBox R, RankFreeHyp P (P.balanced r) K c f),
CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M)
""",
        ),
        (
            "vardim_class_factor",
            'P449 6.0: class factorization, class-diagonal reconstruction, and localization by sections.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {k : ℕ} {P : Program C M L} {p : Scales} {q : StagePolicy L} (h : Valid P p q K) (hk : k ≤ K),
((P.pop p k).law.map (splitPositive P p k) = Measure.pi (fun c => classPosLaw P p k c)) ∧
  (∀ dead b t (x y : Row k) c, P.mask c x = P.mask c y →
    P.mask c (P.embed p dead b k t (pick (P.pos p k) x) (pick (P.deadAt p dead k) x)) =
    P.mask c (P.embed p dead b k t (pick (P.pos p k) y) (pick (P.deadAt p dead k) y)))
""",
        ),
        (
            "vardim_hybrid_local",
            'P449 6.1: local VarDim repaired hybrid feedback and the ratio-schedule modes.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {P : Program C M L} {c : C} {f : Row K × Row L → ℝ} {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : HybridHyp P (P.balanced ρ) K c f),
LocalTails P ρ c f (allDraws M) ∧ RatioConclusions.{u} P .source c f ρ (allDraws M)
""",
        ),
        (
            "vardim_hybrid_box",
            'P449 6.2: partitions may vary with ratio; bounded and globally polynomial modes on the box.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ} (hR : 1 ≤ R) (h : ∀ r ∈ ratioBox R, HybridHyp P (P.balanced r) K c f),
CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) ∧
  BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1)) (allDraws M) ∧
  Exchangeable P .source K ∧
  (TestBounded f → BalancedModes.{u} P .source c f R) ∧
  (P.globalPoly K → GlobalPoly f →
    EnvelopeMoments P .source c (K := K) (fun n : widthBox (C := C) R => n.val) ∧
    BalancedModes.{u} P .source c f R)
""",
        ),
        (
            "vardim_rank_local",
            'P449 6.3: keep the event fixed at the reference ratio and use the global-in-zero-row polynomial bound.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} {P : Program C M L} {c : C} {f : Row K × Row L → ℝ} {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : RestrictedHyp P (P.balanced ρ) K)
  (hf : P.zeroOsc (P.balanced ρ) (P.classTest c f)),
LocalTails P ρ c f (fun n => P.rankEvent (P.balanced ρ) .source n K) ∧
    RatioConclusions.{u} P .source c f ρ (fun n => P.rankEvent (P.balanced ρ) .source n K)
""",
        ),
        (
            "vardim_rank_box",
            'P449 6.4: fixed-pattern continuity independent of the probability of the fixed rank event.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ} {a : C → ℝ} (ha : a ∈ ratioBox R) (hz : ConstantZeros P K R)
  (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
  (hf : ∀ r ∈ ratioBox R, P.zeroOsc (P.balanced r) (P.classTest c f)),
CentersContinuous P (ratioBox R) P.balanced c f ∧ SeedContinuity P K R ∧ SurrogateContinuity P K R ∧
  BoxTails P R c f (fun n => P.rankEvent (P.balanced a) .source n K) ∧
  BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1))
    (fun n => P.rankEvent (P.balanced a) .source n K) ∧
  RankBoxCorollaries P c f (R := R) (fun n => P.rankEvent (P.balanced a) .source n K)
""",
        ),
        (
            "vardim_dominating_rank_rigidity",
            'P449 6.5: nonvanishing dominating events force a common zero-pivot pattern.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) {R : ℝ} (A : ∀ n : PosProfile C, Set (Draw M n)) (hm : ∀ n, MeasurableSet (A n))
  (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
  (hd : DominatesLocally P A K R) (hn : FloorNonvanishing A R),
ConstantZeros P K R
""",
        ),
        (
            "vardim_counterexample_6A",
            'CE 6A: the moving rank event can be universal on the bad schedule even with continuous zero centre.',
            """
∃ (P : Program (Fin 2) 3 4) (f : Row 6 × Row 4 → ℝ) (ε : ℝ) (η : ℝ≥0∞),
    0 < ε ∧ 0 < η ∧
    (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 6 ∧
      P.zeroOsc (P.balanced r) (P.classTest 1 f) ∧ P.realLimit (P.balanced r) 1 f = 0) ∧
    ContinuousOn (fun r => (P.pop (P.balanced r) 6).θ) (ratioBox 2) ∧
    (∀ j, let n := profile6A j
      n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 6 = Set.univ) ∧
    (∀ᶠ j in atTop, let n := profile6A j
      η ≤ matsLaw 3 (Width n) {W | ε ≤ |P.average .source n 1 f W|})
""",
        ),
        (
            "vardim_counterexample_6B",
            'CE 6B: for every q > 2, a linearly bounded gate and degree-q test give blow-up only in the box claim.',
            """
∀ (q : ℝ) (hq : 2 < q),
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
        ),
        (
            "vardim_directed_feedback",
            'P449 7.1: local and box sufficiency; reorderings are encoded by common execution and agree only on overlaps.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ} (hR : 1 ≤ R),
(∀ g : Edge C → ℝ, (∀ e, 0 ≤ g e) → DirectedLocal P c f (P.steinEdges K) g) ∧
  let E := P.steinEdges K
  (∀ _h : ∀ g ∈ gammaBox E R, ExactHyp P (P.edgeScales g) K c f ∨ HybridHyp P (P.edgeScales g) K c f,
    DirectedBoxRate P c f E R ∧
    BoxAS.{u} P .input c f (directedBox E R) (P.edgeScales ∘ edgeRatios E) (allDraws M) ∧
    LatticeAS.{u} P c f .input (directedBox E R) (P.edgeScales ∘ edgeRatios E) ∧
    (∀ n : ℕ → PosProfile C, (∀ j, n j ∈ directedBox E R) → Tendsto (fun j => minDim (n j).1) atTop atTop →
      InProbability P .input c f n (fun j => P.edgeScales (edgeRatios E (n j)))) ∧
    Exchangeable P .input K ∧ DirectedModes.{u} P c f E R) ∧
  (∀ {ι : Type*} [Fintype ι] (A : ι → Reordered P c f),
    (∀ i g, g ∈ gammaBox ((A i).program.steinEdges K) R →
      ExactHyp (A i).program ((A i).program.edgeScales g) K c (A i).test ∨
      HybridHyp (A i).program ((A i).program.edgeScales g) K c (A i).test) →
    ReorderingConclusion P c f A R) ∧
  ((∀ g ∈ gammaBox E R, ConstantHyp P (P.edgeScales g) K) → DirectedRigidity (K := K) P c R) ∧
  (OneOrientation P K → CtrlHyp P c f unitScales →
    P.Tails ⊤ .input K c f (fun _ => unitScales) (allDraws M))
""",
        ),
        (
            "vardim_directed_moment_free",
            'P449 7.1-MF: ratio-invariant null sets, local zero bounds, and directed-box Gram rank stability.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ} (P : Program C M 0) (c : C) {E : Set (Edge C)} {R : ℝ} (hR : 1 ≤ R) (hE : P.steinEdges K ⊆ E)
  (h : MomentFreeRegular P),
Rigid P Set.univ P.edgeScales K ∧
  (∀ g : Edge C → ℝ, ∀ k ≤ K, ZeroStable P .input c k (comap (edgeRatios E) (𝓝 g))
    (P.classLaw (P.edgeScales g) k c)) ∧
  ZeroStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) ∧
  RelationsStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) ∧
  GramStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c)
""",
        ),
        (
            "vardim_directed_rankfree",
            'P449 7.2: on all used edges only n_in / n_out is bounded (RMS-to-RMS transfer).',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ}
  (h : ∀ g ∈ gammaBox (P.allEdges K) R, RankFreeHyp P (P.edgeScales g) K c f),
DirectedBoxRate P c f (P.allEdges K) R
""",
        ),
        (
            "vardim_conventionI_directed",
            'P449 7.3(2): companion hypotheses include the joint scalar/vanishing-coordinate control; all centres agree on the positive locus.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {R : ℝ} (h : ∀ σ ∈ sigmaBox P K R, CompanionHyp P c f σ),
ContinuousOn (companionCenter P c f) (sigmaBox P K R) ∧
  (∀ σ ∈ sigmaBox P K R, (∀ m, 0 < σ m) →
    companionCenter P c f σ = ((P.pop (sourceScales P σ) K).θ, P.realLimit (sourceScales P σ) c f)) ∧
  P.Tails (Filter.principal (directedBox (conventionIEdges P K) R)) .source K c f
    (sourceScales P ∘ transposeScales P K) (allDraws M) ∧
  LatticeAS.{u} P c f .source (directedBox (conventionIEdges P K) R) (sourceScales P ∘ transposeScales P K)
""",
        ),
        (
            "vardim_initial_scalars",
            'P449 7.3A: varying deterministic initial scalars, encoded as fixed seed slots.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (c : C) (f : Row K × Row L → ℝ) {η : PosProfile C → Fin L → Option ℝ} {η₀ : Fin L → Option ℝ}
  {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
  (hη : InitialScalars P η η₀ F) (hl : ActiveLimits P v p F K)
  (h : ExactHyp (P.seeded η₀) p K c f ∨ HybridHyp (P.seeded η₀) p K c f),
∀ ε > (0 : ℝ), Rate F fun n => matsLaw M (Width n) {W |
    ε ≤ |(P.seeded (η n)).average v n c f W - (P.seeded η₀).realLimit p c f| ∨
    ε ≤ ‖(P.seeded (η n)).parameters v n K W - ((P.seeded η₀).pop p K).θ‖}
""",
        ),
        (
            "vardim_companion_identify",
            'P449 7.3B: exact positive-scale identification for each prefix and its scalar vector.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ} (P : Program C M L) (σ₀ σ : Fin M → ℝ) (hσ : ∀ m, 0 < σ m)
  (h : P.scalarRegular (sourceScales P σ) K ∧
    P.integrands (fun k g => Measurable g ∧ PolyBounded (fun u => g (u, (P.pop (sourceScales P σ) k).θ))) K),
∀ k ≤ K,
  ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).law.map (diagonal P σ₀ σ) =
    (P.pop (sourceScales P σ) k).law ∧
  ((P.companion σ₀ σ).pop (companionScales P σ₀ σ) k).θ = (P.pop (sourceScales P σ) k).θ
""",
        ),
        (
            "vardim_counterexample_76",
            'CE 7.6: feedback can hide the opposite read in moment scalars although it is absent from the G-only graph.',
            """
∃ (P : Program (Fin 2) 2 4) (U : Usage (Fin 2) 2),
    U.skeleton.mat = P.mat ∧ U.skeleton.tr = P.tr ∧
    U.skeleton.source = P.source ∧ U.skeleton.target = P.target ∧
    U.reads 0 = ∅ ∧ U.reads 1 = ∅ ∧ U.reads 2 = {0} ∧
    (∀ k < 3, ∀ r, U.Opp r k → IsEmpty (Derivation U k r)) ∧
    (∀ k < 3, ∀ (u v : Row k) (t : Row 4),
      (∀ j : Fin k, j.val ∈ U.reads k → u j = v j) → P.gate k u t = P.gate k v t) ∧
    ExactHyp P unitScales 3 1 (fun x => x.1 2) ∧
    (∀ k < 3, 0 < P.pivot unitScales k) ∧
    P.realLimit unitScales 1 (fun x : Row 3 × Row 4 => x.1 2) = 0 ∧
    (∀ B : ℝ, Tendsto (fun j => let n := profile76 j
      matsLaw 2 (Width n) {W | P.average .input n 1 (fun x : Row 3 × Row 4 => x.1 2) W ≤ B}) atTop (𝓝 0)) ∧
    (∀ ε > (0 : ℝ), Tendsto (fun j => let n := profile76 j
      matsLaw 2 (Width n) {W | ε ≤
        |P.average .input n 1 (fun x : Row 3 × Row 4 => Real.tanh (x.1 2)) W - 1|}) atTop (𝓝 0))
""",
        ),
        (
            "vardim_stein_direct_necessity",
            'P449 7.1-Nec(1): explicit linear witness with a divergent mean on every divergent direct-edge schedule.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ} (U : Usage C M) {r k : ℕ} (hr : U.Opp r k) (hread : r ∈ U.reads k),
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
        ),
        (
            "vardim_stein_monomial_necessity",
            'P449 7.1-Nec(2): monomial obstruction for all trees; the per-edge ratio conclusion requires distinct endpoints.',
            """
∀ {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ} (U : Usage C M) {k r : ℕ} (T : Refocusing U k r),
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
        ),
    )
)
