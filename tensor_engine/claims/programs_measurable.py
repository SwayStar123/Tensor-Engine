"""The master theorem for Borel nonlinearities and tests: polynomially bounded with any transposes (NETSOR⊤, P76
Theorem A) and controlled with one orientation per matrix (NETSOR, P76 Theorem B).

Lean: statements generated into `formal/TensorEngine/Generated/ProgramsMeasurable.lean`; proofs in
`formal/TensorEngine/Proofs/ProgramsMeasurable.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Measurable/`).

Area Programs and ProgramsAS need pseudo-Lipschitz nonlinearities and tests; these claims drop continuity: relu's
derivative 𝟏{x > 0} in a backward pass and indicator tests are covered. The limit is the population-regression law
μ_K of the resampled program (`Programs.Measurable.limLaw`), constructed by recursion over the instructions. For
pseudo-Lipschitz φ it is the law of the PL theory's Z (`netsor_measurable_pl_limit`). For Borel φ with Gaussian input
G-vars it is TP1's and TP2's N(μ, Σ): one orientation per matrix (`netsor_controlled_gaussian_limit`) and BP-like
programs (`netsor_bplike_gaussian_limit`); otherwise its identification with TP3's Z is on paper only. No rule
computes from them and they have no exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsMeasurable"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.Measurable.Limit",
                                 "TensorEngine.Proofs.Programs.Initial.BPLikeDefs")
LEAN_OPENS = ("MeasureTheory", "scoped MatrixOrder")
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


def _as(mat: str, tr: str, sig: str, phi: str, psi: str, K: str) -> str:
    return (f"(∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),\n"
            f"      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw M n) →\n"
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
               "as G-vars and nonlinearities. The identification of μ_K with TP3's Z is proved for pseudo-Lipschitz "
               "φ (`netsor_measurable_pl_limit`) and BP-like programs (`netsor_bplike_gaussian_limit`), on paper otherwise."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) → (∀ k, {_poly("φ k")}) →
  ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ), Measurable ψ → ({_poly("ψ")}) →
    Integrable ψ (Programs.Measurable.limLaw mat tr σ φ K) ∧
    ({_rate("M", "mat", "tr", "σ", "φ", "ψ", "K")}) ∧
    {_as("mat", "tr", "σ", "φ", "ψ", "K")}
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
    {_as("mat", "tr", "σ", "φ", "ψ", "K")}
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


_GAUSS_ROW = ("the limit row Z = `IV.zBP` = (μ, 0) + Bξ, ξ ~ N(0, I), is Gaussian with mean μ on the inputs and 0 on "
              "the G-vars, Cov(Z^v) = S, Z^v uncorrelated with Z^g, and E Z^g_s Z^g_t = σ_sσ_t E φ_s(Z) φ_t(Z) ")
_GAUSS_TEST = ("ψ(Z) is integrable and for every ε > 0 there is C < ∞ with P(|(1/n) Σ_α ψ(v_α, g_α) − E ψ(Z)| >= ε) "
               "<= C/n² for every n >= 1; hence a.s. convergence under any coupling of the widths (any probability "
               "space with measurable draws of law `IV.ivLaw M n μ S`), for each fixed test. ")
_GAUSS_DIFFS = ("σ is per use (σ_W² = σ_sσ_t for two uses of W; σ = 0 allowed); C/n² tails and a.s. under every "
                "coupling, where the paper has a.s. on its product space; LinComb is not an instruction (absorbed "
                "into the next φ and into ψ by encoding); φ_k with k >= K are unused but must be Borel (replace them "
                "by 0); C is not explicit.")

NETSOR_CONTROLLED_GAUSSIAN_LIMIT = Claim(
    name="netsor_controlled_gaussian_limit",
    used_by=("No rule reads it: TP1's NETSOR master theorem as stated (input G-vars N(μ, S), "
             "`eqn:extendedMuSigma`) for Borel controlled nonlinearities and tests; the controlled-class "
             "counterpart of `netsor_bplike_inputs` (pseudo-Lipschitz)"),
    statement=("TP1's NETSOR master theorem (docs/papers/tp1.md `thm:netsorMasterTheorem` [L:490]: for a NETSOR "
               "program under `assm:equalDimNoNonlin+` [L:403] with all nonlinearities controlled, if g¹..g^M are "
               "all the G-vars (inputs included), then for any controlled ψ, (1/n) Σ_α ψ(g¹_α, …, g^M_α) →a.s. "
               "E_{Z∼N(μ,Σ)} ψ(Z), μ, Σ from `eqn:extendedMuSigma` [L:466]: μ = μ^in on inputs and 0 on MatMul "
               "G-vars; Σ = Σ^in on inputs, σ_W² E φ(Z) φ̄(Z) for two G-vars of the same matrix W, 0 otherwise) "
               "for Borel nonlinearities. Inputs: d input G-vars with iid N(μ, S) rows, S ⪰ 0 possibly singular, "
               "independent of M matrices with iid N(0, 1) entries (`IV.ivLaw`); K MatMul G-vars g_k = "
               "W_(mat k) σ_k φ_k(v, g_(<k))/√n or W_(mat k)ᵀ σ_k φ_k(v, g_(<k))/√n, each matrix in one orientation "
               "only (all forward is TP1's NETSOR, which has no transpose; a matrix used only transposed extends it); "
               "every φ_k Borel, and "
               "controlled for k < K: |φ(u)| <= A e^{B‖u‖^β}, 0 < β < 2 (TP1 `defn:controlled` [L:479] with "
               "exponent 2 − ε, as in `netsor_controlled_master_rate`). Then " + _GAUSS_ROW + "for two uses of "
               "the same matrix, else 0: TP1's recursion. For every Borel controlled test ψ of (v, g_(<K)), "
               + _GAUSS_TEST + "Proof: `netsor_controlled_master_rate` on the encoding of the inputs as G-vars of "
               "fresh matrices (`RowProgram.oriented_test_rate`) converges to `limLaw`, whose decoded law is Z's "
               "(`RowProgram.oriented_row_law`, P76 (6.6): with no input retained in the opposite class the "
               "population regression recursion is the Cholesky recursion, zero pivots included); the covariance is "
               "`gaussian_innovation_step`'s. Differences: " + _GAUSS_DIFFS),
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
    used_by=("No rule reads it: TP2's BP-like NETSOR⊤ master theorem as stated for Borel polynomially bounded "
             "nonlinearities and tests (relu's derivative 𝟏{x > 0} in a backward pass, indicator tests); the Borel "
             "counterpart of `netsor_bplike_inputs` (pseudo-Lipschitz)"),
    statement=("TP2's BP-like NETSOR⊤ master theorem (docs/papers/tp2.md `thm:netsorTMasterTheoremFormal` "
               "[F:201-214]: a BP-like NETSOR⊤ program under `assm:equalDimSampling` [F:191-197] with all "
               "nonlinearities polynomially bounded; for any polynomially bounded ψ of all the G-vars (inputs "
               "included), (1/n) Σ_α ψ(g_α) →a.s. E_{Z∼N(μ,Σ)} ψ(Z), μ, Σ from `eqn:extendedMuSigma` "
               "[F:179-189], W and Wᵀ distinct A-vars) for Borel nonlinearities and tests: the statement of "
               "`netsor_bplike_inputs` with φ_k Borel, polynomially bounded (|φ(u)| <= A(1 + ‖u‖)^p) for k < K, "
               "and Borel polynomially bounded tests, in place of pseudo-Lipschitz. Inputs as in "
               "`netsor_controlled_gaussian_limit`; uses of either orientation in any order; readouts marked by ro "
               "(possibly none), mean 0, S_ij = 0 when exactly one of i, j is a readout (`defn:BPlike` [F:157-165] "
               "condition 3); conditions 1-2 read semantically (tp2 9a#21) as `IV.BPLikeV`: as an identity on all "
               "of ℝ^(d+k), negating the readouts and the transposed uses negates φ_k of a transposed use and "
               "fixes φ_k of a forward use (a sufficient G-var-level form: broader in condition 2, narrower where "
               "parity holds only through identities among G-vars). Then " + _GAUSS_ROW + "for uses of one "
               "matrix in one orientation, else 0. For every Borel polynomially bounded test ψ of (v, g_(<K)), "
               + _GAUSS_TEST + "Proof: `netsor_measurable_master_rate` on the input encoding "
               "(`RowProgram.polynomial_test_rate`); the joint sign flip makes every retained opposite-orientation "
               "regression vanish (`opposite_orthogonal_of_parity`), so `limLaw` decodes to Z's law "
               "(`backprop_row_law`). Differences: " + _GAUSS_DIFFS),
    terms=(),
    lean_identity=f"""
∀ {{M d : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (ro : Fin d → Bool) (K : ℕ),
  S.PosSemidef → (∀ k, Measurable (φ k)) → (∀ k < K, {_poly("φ k")}) →
  (∀ i, ro i = true → μ i = 0) → (∀ i j, ro i ≠ ro j → S i j = 0) → Programs.IV.BPLikeV tr φ ro K →
  {_gauss("tr", "mat s = mat t ∧ tr s = tr t", _poly("ψ"))}
""",
)

CLAIMS = (NETSOR_MEASURABLE_MASTER_RATE, NETSOR_MEASURABLE_PL_LIMIT, NETSOR_MEASURABLE_WITNESS,
          NETSOR_CONTROLLED_MASTER_RATE, NETSOR_CONTROLLED_WITNESS, NETSOR_CONTROLLED_GAUSSIAN_LIMIT,
          NETSOR_BPLIKE_GAUSSIAN_LIMIT)

__all__ = claim_exports(globals())
