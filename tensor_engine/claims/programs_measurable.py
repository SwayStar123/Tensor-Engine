"""The master theorem for Borel nonlinearities and tests: polynomially bounded with any transposes
(NETSOR⊤) and controlled with one orientation per matrix (NETSOR).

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
                                 "TensorEngine.Proofs.ProgramsModes.Measurable",
                                 "TensorEngine.Proofs.BorelFeedback.BaireSelector",
                                 "TensorEngine.Proofs.BorelFeedback.CodeDecode",
                                 "TensorEngine.Proofs.BorelFeedback.DyadicGaussian",
                                 "TensorEngine.Proofs.BorelFeedback.Identification",
                                 "TensorEngine.Proofs.BorelFeedback.ModeModel",
                                 "TensorEngine.Proofs.BorelFeedback.VarDim.CompanionExecution",
                                 "TensorEngine.Proofs.BorelFeedback.VarDim.DirectedMomentFree",
                                 "TensorEngine.Proofs.BorelFeedback.VarDim.Directed",
                                 "TensorEngine.Proofs.BorelFeedback.VarDim.ExactPrefix",
                                 "TensorEngine.Proofs.BorelFeedback.VarDim.ExactRelation",
                                 "TensorEngine.Proofs.BorelFeedback.VarDim.RankBox")
LEAN_OPENS = ("MeasureTheory", "Filter", "scoped Topology", "scoped MatrixOrder", "scoped Matrix")
LEAN_UNIVERSES = ("u",)
AXIOM_IMPORTS = ("TensorEngine.Proofs.BorelFeedback.DeadWitness",
                 "TensorEngine.Proofs.BorelFeedback.Witness",
                 "TensorEngine.Proofs.BorelFeedback.VarDim.Witness")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Programs.IV.zdot_witness",
    "BorelFeedback.counterexample_c1",
    "BorelFeedback.counterexample_c1b",
    "BorelFeedback.counterexample_c1c",
    "BorelFeedback.counterexample_c3",
    "BorelFeedback.witness_11a",
    "BorelFeedback.witness_11b",
    "BorelFeedback.witness_11b_rel",
    "BorelFeedback.witness_12",
    "BorelFeedback.witness_13",
    "BorelFeedback.witness_14",
    "BorelFeedback.witness_15",
    "BorelFeedback.witness_24",
    "BorelFeedback.witness_interp",
    "BorelFeedback.witness_cutoff",
    "BorelFeedback.witness_smoothing",
    "BorelFeedback.witness_selector",
    "BorelFeedback.witness_transfer",
    "BorelFeedback.VarDim.active_prefix_induction_uniform",
    "BorelFeedback.VarDim.instance_dead_hybrid",
    "BorelFeedback.VarDim.instance_balanced_feedback",
    "BorelFeedback.VarDim.instance_box_rank",
    "BorelFeedback.VarDim.instance_controlled",
    "BorelFeedback.VarDim.instance_momentfree",
    "BorelFeedback.VarDim.instance_directed_feedback",
    "BorelFeedback.VarDim.instance_companion",
    "BorelFeedback.VarDim.instance_initial_scalars",
    "BorelFeedback.VarDim.instance_necessity",
    "BorelFeedback.VarDim.refocusing_self_loop",
    "BorelFeedback.VarDim.instance_reordering_boxes",
    "BorelFeedback.VarDim.instance_nontrivial_rank_event",
    "BorelFeedback.VarDim.square_hybrid",
    "BorelFeedback.VarDim.square_valid",
)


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
               "A(1 + ‖u‖)^p (TP3 [N:186-200]'s hypotheses: Borel measurability and polynomial "
               "bounds, no continuity). For every Borel polynomially bounded test ψ, ψ is μ_K-integrable and for "
               "every ε > 0 and every s there is C < ∞ with P(|(1/n) Σ_i ψ(g_i) − E ψ(Z)| >= ε) <= C/nˢ for every "
               "n >= 1 (the proof runs at moment order 4s + 4), "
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
  ∀ (hr_measurable : (∀ k, Measurable (φ k))), (∀ k, {_poly("φ k")}) → ∀ K : ℕ,
  Programs.Measurable.limLaw mat tr σ φ 1 K = (Programs.stdPi K).map (Programs.Measurable.zRow mat tr σ φ 1 K) ∧
  ∀ (ψ : (Fin K → ℝ) → ℝ), ∀ (hr_measurable : Measurable ψ), ({_poly("ψ")}) →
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
               "ε = 2 is the bounded case, covered with any β; a literal ε > 2 is ill-posed; no "
               "continuity). For every Borel controlled test ψ of the G-vars, ψ is μ_K-integrable and for "
               "every ε > 0 and every s there is C < ∞ with P(|(1/n) Σ_i ψ(g_i) − E ψ(Z)| >= ε) <= C/nˢ for every "
               "n >= 1, "
               "Z ~ μ_K the limit row law of `netsor_measurable_master_rate` (here with no Stein correction: no "
               "input is retained in the opposite class). Hence a.s. convergence under any coupling of the widths, "
               "for each fixed test. C is not explicit. TP1's initial G-vars with means (N6) are reached by a "
               "shift: the later φ_k and ψ read g + μ, still controlled. μ_K is TP1's Gaussian N(μ, Σ) "
               "(`netsor_controlled_gaussian_limit`, with input G-vars of any mean and covariance)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ j k, mat j = mat k → tr j = tr k) →
  ∀ (hr_measurable : (∀ k, Measurable (φ k))), (∀ k, {_ctrl("φ k")}) →
  ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ), ∀ (hr_measurable : Measurable ψ), ({_ctrl("ψ")}) →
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
             "(`lemma:zerofunStability` [P:2395], via exact reconstruction) for the Borel polynomially "
             "bounded φ of `netsor_measurable_master_rate` on NETSOR⊤, beyond the pseudo-Lipschitz φ and continuous y, f_i of "
             "`netsor_rank_stability_general`"),
    statement=("Zero stability with C independent of f (f needs no measurability or growth bound), at rate "
               "n⁻ˢ and eventually a.s. under any coupling. TP3's rank stability is f = y − Σ_j b_j y^j, each "
               "vector a function of the G-row; μ_K is the law of TP3's Z "
               "(`netsor_measurable_zdot_identification`). Restricted absolute continuity on positive-pivot "
               "coordinates and exact reconstruction keep every row out of a μ_K-null Borel set containing "
               "{f ≠ 0} on the prefix event; first Borel–Cantelli."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  ∀ (hr_measurable : (∀ k, Measurable (φ k))), (∀ k, {_poly("φ k")}) → ∀ K : ℕ,
  (∀ s : ℕ, ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ f : (Fin K → ℝ) → ℝ, f =ᵐ[Programs.Measurable.limLaw mat tr σ φ 1 K] 0 →
    ∀ n : ℕ, 1 ≤ n →
      Programs.matsLaw M n {{Ws | ∃ i, f ({_ROW.format("Ws")}) ≠ 0}} ≤ C / (n : ENNReal) ^ s) ∧
  ∀ f : (Fin K → ℝ) → ℝ, f =ᵐ[Programs.Measurable.limLaw mat tr σ φ 1 K] 0 →
    ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),
      ∀ (hr_measurable : (∀ n, Measurable (W n))), (∀ n, P.map (W n) = Programs.matsLaw M n) →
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
               "(E f² = 0). For Borel ψ without growth bounds, the constant branch of "
               "`borel_feedback_rank_stability` uses the a.e. relation kernel instead: K* need not be finite. "
               "The square, moment-free instance of the constant branch gives the empirical kernel. "
               "Square integrability identifies the a.e. relation space with ker K*."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  ∀ (hr_measurable : (∀ k, Measurable (φ k))), (∀ k, {_poly("φ k")}) → ∀ (K l : ℕ) (ψ : Fin l → (Fin K → ℝ) → ℝ),
  ∀ (hr_measurable : (∀ a, Measurable (ψ a))), (∀ a, {_poly("ψ a")}) →
  (∀ s : ℕ, ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
    Programs.matsLaw M n {{Ws | {_gram_ker("Ws")}
        ≠ {_GRAM_STAR}}} ≤ C / (n : ENNReal) ^ s) ∧
  ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),
    ∀ (hr_measurable : (∀ n, Measurable (W n))), (∀ n, P.map (W n) = Programs.matsLaw M n) →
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
  S.PosSemidef → ∀ (hr_measurable : (∀ k, Measurable (φ k))), (∀ k, """ + _poly("φ k") + ") →"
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
    (∀ ξ ξ' : Fin (d + K) → ℝ, ∀ (hd_hat_agreement : (∀ c : Fin (d + K), {_HV} c ξ = {_HV} c ξ')), {_ZV} ξ = {_ZV} ξ') ∧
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
      (∀ a : {_OPPV} → ℝ, ∀ (hd_gram_system : {_CV} *ᵥ a = {_BV}), {_DOTV} =ᵐ[{_GV}] fun ξ => ∑ t, a t * {_XV} t ξ) ∧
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
  ∀ (K : ℕ) (ψ : (Fin (d + K) → ℝ) → ℝ), ∀ (hr_measurable : Measurable ψ), ({_poly("ψ")}) →
    Integrable (fun ξ => ψ ({_ZV} ξ)) {_GV} ∧
    (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
      Programs.IV.ivLaw M n μ S {{q | ε ≤ |{_AVGV.format("q")} - {_LIMV}|}} ≤ C / (n : ENNReal) ^ 2) ∧
    ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω)
      (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Programs.Idx M n → ℝ)),
      ∀ (hr_measurable : (∀ n, Measurable (q n))), (∀ n, P.map (q n) = Programs.IV.ivLaw M n μ S) →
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
  (∀ j k, mat j = mat k → tr j = tr k) → S.PosSemidef → ∀ (hr_measurable : (∀ k, Measurable (φ k))), (∀ k < K, {_ctrl("φ k")}) →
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
  S.PosSemidef → ∀ (hr_measurable : (∀ k, Measurable (φ k))), (∀ k < K, {_poly("φ k")}) →
  (∀ i, ro i = true → μ i = 0) → (∀ i j, ro i ≠ ro j → S i j = 0) → Programs.IV.BPLikeV tr φ ro K →
  {_gauss("tr", "mat s = mat t ∧ tr s = tr t", _poly("ψ"))}
""",
)

_SQUARE = ("Square Gaussian NETSOR⊤⁺: n×n matrices with arbitrary reuse and transposes; Borel inputs read "
           "earlier G-vars and earlier moment/map scalars. ")
_STANDING = ("Standing requires scheduled scalars, joint Borel data, polynomial growth on frozen input and "
             "moment slices, and scalar maps continuous at their population values. ")
_EXACT = ("With Standing, causal Borel coefficients give locally uniform exact relations at all zero pivots "
          "on reduced rows; inputs and moments satisfy H1 after reconstruction. ")
_CONSTANT = ("With Standing, frozen regression coefficients give locally uniform exact relations at every "
             "zero pivot on full rows; inputs and moments satisfy full-law H1. ")
_LIMIT = ("The limit is the frozen population recursion: G-row law μ_K = limLaw (TP3’s Z) and scalar "
          "vector θ* as in `borel_feedback_identification`. ")
_RATE = ("For each ε > 0 and s ∈ ℕ, the empirical test average and entire scalar vector deviate from "
         "E_{μ_K} F(·,θ*) and θ* by ≥ ε with probabilities O(n⁻ˢ). Both converge almost surely under "
         "every coupling of widths.")
_MODES = ("Augmented rows are exchangeable. Distinct rows converge jointly in law to independent limit "
          "rows. For bounded admissible tests the single-row means converge uniformly in the row index, "
          "empirical averages converge in every finite Lᵖ (p ≥ 1) and almost surely under every coupling, "
          "and their moving conditional expectations converge in L¹ and almost surely to the limit mean. "
          "Global polynomial growth gives all row moments uniformly and extends these modes to admissible "
          "polynomially bounded tests.")


BOREL_FEEDBACK_IDENTIFICATION = Claim(
    name="borel_feedback_identification",
    used_by="No rule reads it: population recursion for Borel programs with moment feedback",
    statement=("For square n×n Gaussian programs with arbitrary transposes, inputs read earlier G-vars and "
               "moment/map scalars. Schedule every scalar by K and require Borel frozen inputs. "
               "Each prefix law equals limLaw with inputs frozen at their causal population scalars. The terminal "
               "law is the pushforward of a standard Gaussian row by the frozen zRow. Scalars follow their maps "
               "or integrate their moment slices against the frozen law at instruction time. These recursions use "
               "Lean’s total integrals. With Borel, polynomially bounded frozen inputs and moment slices (in "
               "particular under Standing), zRow represents TP3’s Z and the moment integrals are ordinary moments."),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L}
    (htime : ∀ j, P.time j ≤ K) (hr_measurable : ∀ k < K, Measurable (P.freeze k)),
  (∀ k (hd_program_prefix : k ≤ K), (P.pop k).law = Programs.Measurable.limLaw P.mat P.tr 1 P.freeze 1 k) ∧
  (P.pop K).law = (Programs.stdPi K).map (Programs.Measurable.zRow P.mat P.tr 1 P.freeze 1 K) ∧
  BorelFeedback.FrozenScalarRecursion P K
""",
)

BOREL_FEEDBACK_SELECTOR = Claim(
    name="borel_feedback_selector",
    used_by="No rule reads it: decoding Gaussian samples in feedback counterexamples",
    statement=("The factorial-spaced dyadic code is Borel, has a Gaussian oscillation envelope, and is linearly "
               "independent over the rationals on the open unit interval. Strictly increasing nonempty finite "
               "samples in (0,1) can be recovered from their code averages by a Borel inverse. A Borel selector "
               "produces an arbitrarily small common dilation into the fixed dense null set."),
    terms=(),
    lean_identity="""
∀ (q : ℕ ≃ ℚ),
  BorelFeedback.CodeOscillation ∧ BorelFeedback.CodeH2b ∧ BorelFeedback.CodeIndependent ∧
    BorelFeedback.CodeDecoding ∧ BorelFeedback.BaireSelection q
""",
)

BOREL_FEEDBACK_MASTER = Claim(
    name="borel_feedback_master",
    used_by="No rule reads it: feedback concentration for square Gaussian tensor programs",
    statement=(_SQUARE + _STANDING + _EXACT +
               "For each Borel test F satisfying composed H1: " + _LIMIT + _RATE),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} {c : BorelFeedback.Coefficients L}
    (h : BorelFeedback.HybridHyp P K ∅ c)
    {F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ} (hr_measurable : Measurable F)
    (hF : BorelFeedback.H1 (P.reducedLaw K) (P.pop K).θ (P.comp c F)),
    BorelFeedback.TestRate P (fun _ => Set.univ) F ∧
        BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ) ∧
        BorelFeedback.ASLimit.{u} P F
""",
)

BOREL_FEEDBACK_CONSTANT = Claim(
    name="borel_feedback_constant",
    used_by="No rule reads it: concentration with frozen coefficients",
    statement=(_SQUARE + _STANDING + _CONSTANT +
               "Take any full-law H1 test F, including any parameter-free polynomially bounded Borel test. " +
               _LIMIT + _RATE),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} (h : BorelFeedback.ConstantHyp P K),
    (∀ F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ, BorelFeedback.H1 (P.pop K).law (P.pop K).θ F →
      BorelFeedback.TestRate P (fun _ => Set.univ) F ∧
        BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ) ∧
        BorelFeedback.ASLimit.{u} P F) ∧
    ∀ g : BorelFeedback.Row K → ℝ, ∀ (hr_measurable : Measurable g), Programs.Measurable.PolyBounded g →
      BorelFeedback.TestRate P (fun _ => Set.univ) (fun x => g x.1) ∧
      BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ) ∧ BorelFeedback.ASLimit.{u} P (fun x => g x.1)
""",
)

BOREL_FEEDBACK_RELATION = Claim(
    name="borel_feedback_relation",
    used_by="No rule reads it: comparison of exactness and oscillation assumptions for feedback programs",
    statement=(_SQUARE + _STANDING +
               "Full-law H1 and constant exactness imply the empty-dead hybrid hypotheses with frozen "
               "coefficients, not conversely: a repeated input scaled by one plus the empirical mean needs "
               "varying coefficients. Under the empty-dead hypotheses joint oscillation implies composed H1. "
               "With coded feedback, Standing and input and moment oscillation hold but pivot 1 is zero and no "
               "coefficients give reduced exactness there."),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L},
    (BorelFeedback.ConstantHyp P K → BorelFeedback.HybridHyp P K ∅ (fun j _ => P.coef j)) ∧
    (∀ c, BorelFeedback.HybridHyp P K ∅ c → ∀ k (hd_program_prefix : k ≤ K), ∀ F : BorelFeedback.Row k × BorelFeedback.Row L → ℝ, P.osc F →
      BorelFeedback.H1 (P.reducedLaw k) (P.pop k).θ (P.comp c F)) ∧
    (∃ (Q : BorelFeedback.Program 1 1) (c : BorelFeedback.Coefficients 1),
        BorelFeedback.HybridHyp Q 2 ∅ c ∧ ¬ BorelFeedback.ConstantHyp Q 2) ∧
    (∃ Q : BorelFeedback.Program 1 4, BorelFeedback.Standing Q 3 ∧ Q.integrands 3 (fun _ F => Q.osc F) ∧
      Q.pivot 1 = 0 ∧ ∀ c : BorelFeedback.Coefficients 4, ¬ Q.exact ∅ c 1)
""",
)

BOREL_FEEDBACK_PREFIX_RANK = Claim(
    name="borel_feedback_prefix_rank",
    used_by="No rule reads it: concentration on the cumulative prefix rank event",
    statement=(_SQUARE + _STANDING + _LIMIT +
               "Require joint oscillation (H2b) for inputs, moments and the Borel test F. For every ε > 0 and s "
               "∈ ℕ, the probability of the intersection of the cumulative prefix rank event with a deviation ≥ "
               "ε of the empirical average from E_{μ_K} F(·,θ*) or of the whole scalar vector from θ* is O(n⁻ˢ), "
               "not a conditional probability. Eventual rank success almost surely yields almost-sure "
               "convergence of the average under that coupling."),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} (h : BorelFeedback.Standing P K)
    (hi : P.integrands K (fun _ F => P.osc F))
    {F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ} (hr_measurable : Measurable F) (hF : P.osc F),
    BorelFeedback.TestRate P (fun _ => P.rankEvent) F ∧ BorelFeedback.ScalarRate (k := K) P (fun _ => P.rankEvent) ∧
      BorelFeedback.RankUpgrades.{u} P F
""",
)

BOREL_FEEDBACK_HYBRID = Claim(
    name="borel_feedback_hybrid",
    used_by="No rule reads it: hybrid concentration in the presence of dead coordinates",
    statement=(_SQUARE + _STANDING +
               "Dead pivots are zero and their matrices are never reused later. Use causal Borel coefficients "
               "and locally uniform exactness at all other zero pivots for every dead-coordinate vector. Require "
               "joint oscillation (H2b) in dead values and parameters after reconstruction for inputs, moments "
               "and the Borel test F. " + _LIMIT + _RATE),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} {c : BorelFeedback.Coefficients L} {dead : Set ℕ}
    (h : BorelFeedback.HybridHyp P K dead c)
    {F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ} (hr_measurable : Measurable F) (hF : P.deadOsc dead c F),
    BorelFeedback.TestRate P (fun _ => Set.univ) F ∧
        BorelFeedback.ScalarRate (k := K) P (fun _ => Set.univ) ∧
        BorelFeedback.ASLimit.{u} P F
""",
)

BOREL_FEEDBACK_SMOOTHING = Claim(
    name="borel_feedback_smoothing",
    used_by="No rule reads it: continuity control for a Gaussian conditional average of a Borel test",
    statement=("For Borel f bounded by A(1+‖u‖+|y|)ᵖ and scales in [lo,hi] with lo > 0, the change in E "
               "f(u,a+σZ) for standard Gaussian Z is bounded by a constant times the sum of the absolute mean "
               "and scale changes, weighted polynomially in u, the initial mean and the mean change."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} {f : BorelFeedback.Row d × ℝ → ℝ} (hr_measurable : Measurable f) {A : ℝ} (p : ℕ)
    (hg : ∀ u y, |f (u,y)| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    {lo hi : ℝ} (hlo : 0 < lo),
    ∀ σ (hd_source_domain : σ ∈ Set.Icc lo hi), ∀ σ₀ (hd_source_domain : σ₀ ∈ Set.Icc lo hi), ∀ (u : BorelFeedback.Row d) (a a₀ : ℝ),
      |BorelFeedback.smooth f u a σ - BorelFeedback.smooth f u a₀ σ₀| ≤ BorelFeedback.smoothConstant A p lo hi *
        (|a - a₀| + |σ - σ₀|) * ((1 + ‖u‖) ^ p + |a₀| ^ p + |a - a₀| ^ p + 1)
""",
)

BOREL_FEEDBACK_TRANSFER = Claim(
    name="borel_feedback_transfer",
    used_by="No rule reads it: transfer from frozen to parameter-dependent Borel tests",
    statement=("For a row law ν with all polynomial moments and an H1 test F at θ, require measurable samples "
               "and parameters, restricted row absolute continuity on a good subset of R, and every-order bounds "
               "for its complement in R, frozen polynomially bounded Borel tests and parameter deviations. Along "
               "the given filter the probability of R intersected with an empirical-average deviation ≥ ε from "
               "E_ν F(·,θ) is O(m⁻ˢ) for every ε > 0 and s ∈ ℕ, with 1 ≤ m ≤ sample size."),
    terms=(),
    lean_identity="""
∀ {ι : Type} {d l : ℕ} {ν : Measure (BorelFeedback.Row d)} {θ : BorelFeedback.Row l} {f : Filter ι}
{m : ι → ℕ} {S : BorelFeedback.Sample.{u} ι d l} {R good : ∀ z, Set (S.Ω z)}
    (h : BorelFeedback.TransferReady S ν θ f m R good)
    (hm : Programs.Measurable.PolyMoments ν) {F : BorelFeedback.Row d × BorelFeedback.Row l → ℝ}
    (hF : BorelFeedback.H1 ν θ F),
    ∀ (ε : ℝ) (hd_positive_tolerance : ε > 0), BorelFeedback.FilterRate f m fun z => S.P z (R z ∩
      {w | ε ≤ |BorelFeedback.avg (fun i => F (S.row z i w, S.param z w)) - ∫ u, F (u,θ) ∂ν|})
""",
)

BOREL_FEEDBACK_RANK_STABILITY = Claim(
    name="borel_feedback_rank_stability",
    used_by="No rule reads it: prefix rank, reconstructed relations, and empirical Gram kernels",
    statement=(_SQUARE + _EXACT + _LIMIT +
               "At every prefix, matrix-orientation class ranks match population ranks and the rank event holds "
               "eventually almost surely under every coupling. Locally uniform Borel relations transfer to "
               "executed rows. For Borel features with composed H1, locally exact Borel lifts of a population "
               "Gram-kernel basis continuous at the center determine empirical rank and kernel. Under the "
               "constant hypotheses the a.e. relation kernel suffices for arbitrary parameter-free Borel "
               "features. All failure probabilities are O(n⁻ˢ) for every s ∈ ℕ."),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} {c : BorelFeedback.Coefficients L} (h : BorelFeedback.HybridHyp P K ∅ c),
    BorelFeedback.PrefixRankStable.{u} P K ∧
    (∀ (d : ℕ) (y : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
        (Y : BorelFeedback.Row K × BorelFeedback.Row L → BorelFeedback.Row d)
        (b : BorelFeedback.Row L → BorelFeedback.Row d),
      BorelFeedback.UniformRelation P c y Y b → BorelFeedback.RelationRate P y Y b) ∧
    (∀ (d r : ℕ) (Y : BorelFeedback.Row K × BorelFeedback.Row L → BorelFeedback.Row d), ∀ (hr_measurable : Measurable Y),
      (∀ j, (BorelFeedback.StagePolicy.hybrid ∅ c).Test P (fun x => Y x j)) →
        ∀ v : Fin r → BorelFeedback.Row L → BorelFeedback.Row d,
      BorelFeedback.KernelLifts P c Y v → BorelFeedback.LiftedGramRate P Y v) ∧
    (BorelFeedback.ConstantHyp P K → ∀ (d : ℕ) (Y : BorelFeedback.Row K → BorelFeedback.Row d), ∀ (hr_measurable : Measurable Y),
      P.badRate K fun _ => {G |
        BorelFeedback.matrixKer (BorelFeedback.empiricalGram P (fun x => Y x.1) G) ≠ BorelFeedback.borelKernel P Y ∨
        (BorelFeedback.empiricalGram P (fun x => Y x.1) G).rank ≠ d - Module.finrank ℝ (BorelFeedback.borelKernel P Y)})
""",
)

BOREL_FEEDBACK_MODES = Claim(
    name="borel_feedback_modes",
    used_by="No rule reads it: modes of convergence for augmented square feedback rows",
    statement=(_SQUARE + _EXACT + _LIMIT +
               "Admissible tests are Borel with composed H1. " + _MODES),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} {c : BorelFeedback.Coefficients L} (h : BorelFeedback.HybridHyp P K ∅ c),
    BorelFeedback.AugmentedExchangeable P K ∧
    ∃ hp : IsProbabilityMeasure (P.pop K).law,
      (P.modeModel K hp).Modes.{u} (BorelFeedback.ModeTests P c K true) ∧
      (∀ F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ, BorelFeedback.H1 (P.reducedLaw K) (P.pop K).θ (P.comp c F) →
        Measurable F → BorelFeedback.BoundedTest F → BorelFeedback.ASLimit.{u} P F) ∧
      (BorelFeedback.GlobalProgram P K → (∀ p, (P.modeModel K hp).PolyRowMoments p) ∧
        (P.modeModel K hp).Modes.{u} (BorelFeedback.ModeTests P c K false))
""",
)

BOREL_FEEDBACK_MODES_CONSTANT = Claim(
    name="borel_feedback_modes_constant",
    used_by="No rule reads it: setwise convergence for the constant-coefficient branch",
    statement=(_SQUARE + _CONSTANT + _LIMIT +
               "Admissible tests satisfy full-law H1. " + _MODES +
               " Setwise convergence holds for the G-row alone, uniformly over row indices."),
    terms=(),
    lean_identity="""
∀ {M L K : ℕ} {P : BorelFeedback.Program M L} (h : BorelFeedback.ConstantHyp P K),
    BorelFeedback.AugmentedExchangeable P K ∧ BorelFeedback.SetwiseRows P K ∧
    ∃ hp : IsProbabilityMeasure (P.pop K).law,
      (P.modeModel K hp).Modes.{u} (BorelFeedback.ConstantModeTests P K true) ∧
      (∀ F : BorelFeedback.Row K × BorelFeedback.Row L → ℝ,
        BorelFeedback.H1 (P.pop K).law (P.pop K).θ F →
        BorelFeedback.BoundedTest F → BorelFeedback.ASLimit.{u} P F) ∧
      (BorelFeedback.GlobalProgram P K → (∀ p, (P.modeModel K hp).PolyRowMoments p) ∧
        (P.modeModel K hp).Modes.{u} (BorelFeedback.ConstantModeTests P K false))
""",
)

BOREL_FEEDBACK_INTERPOLATION = Claim(
    name="borel_feedback_interpolation",
    used_by="No rule reads it: oscillation envelope interpolation and closure under products",
    statement=("For a row law with all polynomial moments, nonnegative Borel envelopes uniformly dominated by a "
               "polynomial and vanishing in mean as the radius decreases to zero also vanish in every real power "
               "mean q ≥ 1. Both the parameter (H1) and joint (H2b) oscillation classes form algebras."),
    terms=(),
    lean_identity="""
∀ {d e l : ℕ} {ν : Measure (BorelFeedback.Row d)} {θ : BorelFeedback.Row l}
    (hm : Programs.Measurable.PolyMoments ν)
    (A : BorelFeedback.Row d →L[ℝ] BorelFeedback.Row e),
    (∀ r₀ D, BorelFeedback.Envelope ν r₀ D → ∀ q : ℝ, ∀ (hd_lp_exponent : 1 ≤ q),
      Tendsto (fun r => ∫ u, (D r u) ^ q ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0)) ∧
    BorelFeedback.ObservableAlgebra (BorelFeedback.H1 ν θ) ∧ BorelFeedback.ObservableAlgebra (BorelFeedback.H2b ν A θ)
""",
)

BOREL_FEEDBACK_CUTOFF = Claim(
    name="borel_feedback_cutoff",
    used_by="No rule reads it: a cutoff envelope for perturbations of singular-coordinate reconstructions",
    statement=("For a row law with all polynomial moments and joint oscillation (H2b) at (A,θ), a moving tail "
               "cutoff bounds the change in F for perturbations of both the linear map and parameter by δ ≤ "
               "min(r₀²,1), outside one null set. The envelope vanishes in mean as δ decreases to zero. "
               "Composition with a Borel family B continuous at θ with B(θ) = A gives H1."),
    terms=(),
    lean_identity="""
∀ {d e l : ℕ} {ν : Measure (BorelFeedback.Row d)} {θ : BorelFeedback.Row l}
    {A : BorelFeedback.Row d →L[ℝ] BorelFeedback.Row e}
    {F : (BorelFeedback.Row d × BorelFeedback.Row e) × BorelFeedback.Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (BorelFeedback.Row d)} {D : ℝ → BorelFeedback.Row d → ℝ}
    (hm : Programs.Measurable.PolyMoments ν) (h : BorelFeedback.Oscillation ν A θ F r₀ C p N D),
    (BorelFeedback.Envelope ν (min (r₀ ^ 2) 1) (BorelFeedback.cutoff A C p D) ∧
    ∀ δ, ∀ (hd_perturbation_radius : 0 < δ), ∀ (hd_cutoff_neighborhood : δ ≤ min (r₀ ^ 2) 1), ∀ u (hd_exceptional_set : u ∉ N), ∀ B : BorelFeedback.Row d →L[ℝ] BorelFeedback.Row e,
      ∀ (hd_perturbation_radius : ‖B - A‖ ≤ δ), ∀ t, ∀ (hd_perturbation_radius : ‖t - θ‖ ≤ δ), |F ((u,B u),t) - F ((u,A u),θ)| ≤ BorelFeedback.cutoff A C p D δ u) ∧
    ∀ B : BorelFeedback.Row l → (BorelFeedback.Row d →L[ℝ] BorelFeedback.Row e),
        ∀ (hr_measurable : Measurable B), ContinuousAt B θ → ∀ (hd_base_map : B θ = A),
      BorelFeedback.H1 ν θ (fun x => F ((x.1,B x.2 x.1),x.2))
""",
)

VARDIM_NULL_RATIO_INVARIANCE = Claim(
    name="vardim_null_ratio_invariance",
    used_by="No rule reads it: population laws under changes of width",
    statement=(
        "For fixed polynomially bounded Borel gates, arbitrary cross factors and nonzero scales constant within each "
        "matrix orientation, every prefix has the same population null sets, also after masking to a class. Retained "
        "sets and zero pivots agree; regression coefficients agree at zero pivots."
    ),
    terms=(),
    lean_identity="""
open Programs Programs.Measurable BorelFeedback.VarDim in
∀ {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {φ : (k : ℕ) → BorelFeedback.Row k → ℝ}
    {σ τ : Fin (2*M) → ℝ} {γ δ : ℕ → ℝ}, ∀ (hr_measurable : ∀ k, Measurable (φ k)), (∀ k, PolyBounded (φ k)) →
    (∀ w, σ w ≠ 0) → (∀ w, τ w ≠ 0) → ∀ k : ℕ,
  let s₁ := fun j => σ (cls mat tr j)
  let s₂ := fun j => τ (cls mat tr j)
  let μ := limLaw mat tr s₁ φ γ k
  let ν := limLaw mat tr s₂ φ δ k
  SameNull μ ν ∧
  (∀ w, retained mat tr s₁ φ μ w = retained mat tr s₂ φ ν w) ∧
  (qStar mat tr s₁ φ μ = 0 ↔ qStar mat tr s₂ φ ν = 0) ∧
  (qStar mat tr s₁ φ μ = 0 → cStar mat tr s₁ φ μ = cStar mat tr s₂ φ ν) ∧
  (∀ {C : Type} [DecidableEq C] (out : ℕ → C) (c : C),
    let mask : BorelFeedback.Row k → BorelFeedback.Row k := fun u j => if out j = c then u j else 0
    SameNull (μ.map mask) (ν.map mask))
""",
)

VARDIM_CLASS_FACTOR = Claim(
    name="vardim_class_factor",
    used_by="No rule reads it: localizing feedback tests to one width class",
    statement=(
        "At every prefix of a program valid under the restricted or hybrid hypotheses, positive population "
        "coordinates factor over width classes. A masked reconstruction uses only its own class at fixed parameters. "
        "For product probability laws, null sets have null sections almost everywhere, and integrating a measurable "
        "envelope over one factor preserves its integral at each admissible radius."
    ),
    terms=(),
    lean_identity="""
open BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K k : ℕ}
    {P : BorelFeedback.VarDim.Program C M L} {p : Scales} {q : BorelFeedback.StagePolicy L},
  Valid P p q K → ∀ (hd_program_prefix : k ≤ K),
    ((P.pop p k).law.map (splitPositive P p k) = Measure.pi (fun c => classPosLaw P p k c)) ∧
    (∀ dead b t (x y : BorelFeedback.Row k) c, ∀ (hd_class_mask : P.mask c x = P.mask c y),
      P.mask c (P.embed p dead b k t (BorelFeedback.pick (P.pos p k) x) (BorelFeedback.pick (P.deadAt p dead k) x)) =
      P.mask c (P.embed p dead b k t (BorelFeedback.pick (P.pos p k) y) (BorelFeedback.pick (P.deadAt p dead k) y))) ∧
    ∀ {e : ℕ} {ν : Measure (BorelFeedback.Row e)} {d : ℕ} {μ : Measure (BorelFeedback.Row d)}
      [hd_probability_space : IsProbabilityMeasure ν] [hd_probability_space : IsProbabilityMeasure μ] (r₀ : ℝ)
      (D : ℝ → BorelFeedback.Row d × BorelFeedback.Row e → ℝ)
      (N : Set (BorelFeedback.Row d × BorelFeedback.Row e)), ∀ (hd_measurable_event : MeasurableSet N), (μ.prod ν) N = 0 →
      ∀ (hr_measurable : (∀ r, Measurable (D r))), (∀ r, 0 < r → r ≤ r₀ → Integrable (D r) (μ.prod ν)) →
      ∃ N' : Set (BorelFeedback.Row d), MeasurableSet N' ∧ μ N' = 0 ∧
        (∀ u ∉ N', ∀ᵐ v ∂ν, (u,v) ∉ N) ∧
        ∃ D' : ℝ → BorelFeedback.Row d → ℝ, (∀ r, Measurable (D' r)) ∧
          (∀ r u, D' r u = ∫ v, D r (u,v) ∂ν) ∧
          ∀ r, 0 < r → r ≤ r₀ → (∫ u, D' r u ∂μ) = ∫ uv, D r uv ∂(μ.prod ν)
""",
)

VARDIM_BOREL_RANK_BOX = Claim(
    name="vardim_borel_rank_box",
    used_by="No rule reads it: rank stability without feature moments",
    statement=(
        "For moment-free programs with polynomially bounded Borel gates, normalize by source width and bound the "
        "largest width by R ≥ 1 times the minimum m. Relative to the equal-width class law, null-set avoidance, "
        "almost-sure linear relations and equality of the empirical Gram kernel and rank to the almost-sure kernel "
        "and its codimension fail with probability O(m⁻ˢ) for every s. Fixed Borel features need no moment bound."
    ),
    terms=(),
    lean_identity="""
open Programs.Measurable BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M K : ℕ} (c : C)
    (P₀ : BorelFeedback.VarDim.Program C M 0) {R : ℝ}, 1 ≤ R →
  ∀ (hr_measurable : (∀ k < K, Measurable (fun u => P₀.gate k u 0))),
  (∀ k < K, PolyBounded (fun u => P₀.gate k u 0)) →
  ZeroStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
  RelationsStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c) ∧
  GramStable P₀ .source c K (Filter.principal (widthBox R)) (P₀.classLaw (P₀.balanced 1) K c)
""",
)

VARDIM_FEEDBACK_LOCAL = Claim(
    name="vardim_feedback_local",
    used_by="No rule reads it: source normalization at one positive ratio",
    statement=(
        "At a positive ratio ρ assume regular scalar maps, exact reconstruction at zero pivots and polynomial H1 "
        "envelopes after composition for gates, moments and the class test. Near normalized ρ, fixed-tolerance "
        "deviations of the class average and scalars from their population values at ρ have probability O(m⁻ˢ) for "
        "every s in minimum width m. On ratio schedules the bound is O(w⁻ˢ) in base width w, giving convergence in "
        "probability as w grows and almost surely under any coupling if some inverse power is summable."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} {P : BorelFeedback.VarDim.Program C M L} {ρ : C → ℝ} {c : C} {f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ}
    (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f),
    LocalTails P ρ c f (allDraws M) ∧ RatioConclusions.{u} P .source c f ρ (allDraws M)
""",
)

VARDIM_HYBRID_LOCAL = Claim(
    name="vardim_hybrid_local",
    used_by="No rule reads it: source normalization with dead coordinates",
    statement=(
        "At a positive ratio ρ assume regular scalars, no later reuse of matrices at dead steps, exact "
        "reconstruction at other zero pivots and polynomial oscillation envelopes for gates, moments and the class "
        "test under dead-coordinate and scalar perturbations. Near normalized ρ the class average and scalars track "
        "the fixed population at ρ with O(m⁻ˢ) tails for every s in minimum width m. Ratio schedules give O(w⁻ˢ) "
        "tails in base width w, convergence in probability as w grows and almost-sure convergence under any coupling "
        "with a summable inverse power."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_nonempty_classes : Nonempty C] {M L K : ℕ}
    {P : BorelFeedback.VarDim.Program C M L} {ρ : C → ℝ} {c : C} {f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ}
    (hρ : ∀ b, 0 < ρ b) (h : HybridHyp P (P.balanced ρ) K c f),
    LocalTails P ρ c f (allDraws M) ∧ RatioConclusions.{u} P .source c f ρ (allDraws M)
""",
)

VARDIM_RANK_LOCAL = Claim(
    name="vardim_rank_local",
    used_by="No rule reads it: tracking restricted to a reference rank event",
    statement=(
        "At positive ratio ρ assume RestrictedHyp and zero-coordinate oscillation control for the class test. With "
        "source normalization, the probability of the reference rank event intersected with a fixed deviation of the "
        "average or scalars from the population at ρ is O(m⁻ˢ) locally for every s in minimum width m, and O(w⁻ˢ) on "
        "ratio schedules of base width w. Summability of some inverse power gives almost-sure tracking if the event "
        "eventually holds almost surely. Unrestricted convergence in probability needs w diverging and vanishing "
        "failure mass; unrestricted all-order tails follow from all-order failure bounds."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_nonempty_classes : Nonempty C] {M L K : ℕ}
    {P : BorelFeedback.VarDim.Program C M L} {ρ : C → ℝ} {c : C} {f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ}
    (hρ : ∀ b, 0 < ρ b) (h : RestrictedHyp P (P.balanced ρ) K)
    (hf : P.zeroOsc (P.balanced ρ) (P.classTest c f)),
    LocalTails P ρ c f (fun n => P.rankEvent (P.balanced ρ) .source n K) ∧
      RatioConclusions.{u} P .source c f ρ (fun n => P.rankEvent (P.balanced ρ) .source n K)
""",
)

VARDIM_FEEDBACK_BOX = Claim(
    name="vardim_feedback_box",
    used_by="No rule reads it: uniform exact feedback on balanced widths",
    statement=(
        "Assume regular scalar maps, exact reconstruction and H1 envelopes after composition for gates, moments and "
        "the test throughout the closed ratio box (R ≥ 1). Under source normalization the scalar and class-test "
        "centres are continuous. At actual ratios, deviations have uniform O(m⁻ˢ) tails for every s in minimum width "
        "m and vanish almost surely on schedules with a summable inverse power. Class rows are exchangeable. Bounded "
        "tests, or globally polynomial programs and tests, give all finite Lʳ average modes, row means, conditional "
        "L¹ and conditional almost-sure tracking on those schedules. Global program growth alone gives "
        "envelope moments in every class."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
    {R : ℝ} (hR : 1 ≤ R) (h : ∀ r ∈ ratioBox R, ExactHyp P (P.balanced r) K c f),
    CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) ∧
    BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1)) (allDraws M) ∧
    ClassExchangeable P .source K ∧
    (TestBounded f → BalancedModes.{u} P .source c f R) ∧
    (P.globalPoly K →
      (∀ b, EnvelopeMoments P .source b (K := K) (fun n : widthBox (C := C) R => n.val)) ∧
      (GlobalPoly f → BalancedModes.{u} P .source c f R))
""",
)

VARDIM_HYBRID_BOX = Claim(
    name="vardim_hybrid_box",
    used_by="No rule reads it: uniform hybrid feedback on balanced widths",
    statement=(
        "Throughout the closed ratio box (R ≥ 1) assume regular scalars and polynomial oscillation envelopes for "
        "gates, moments and test. The dead set may vary: its matrices are not reused later; other zero pivots "
        "require exact reconstruction. Source-normalized scalars and class averages track continuous centres at "
        "actual ratios with O(m⁻ˢ) tails for every s in minimum width m, almost surely on schedules with a summable "
        "inverse power. Class rows are exchangeable. Bounded tests or globally polynomial programs and tests give "
        "finite Lʳ average modes, row means, conditional L¹ and conditional almost-sure tracking on those schedules; "
        "global program growth alone gives envelope moments in every class."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_nonempty_classes : Nonempty C] {M L K : ℕ}
    (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
    {R : ℝ} (hd_ratio_box_bound : 1 ≤ R) (h : ∀ r ∈ ratioBox R, HybridHyp P (P.balanced r) K c f),
    CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) ∧
    BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1)) (allDraws M) ∧
    ClassExchangeable P .source K ∧
    (TestBounded f → BalancedModes.{u} P .source c f R) ∧
    (P.globalPoly K →
      (∀ b, EnvelopeMoments P .source b (K := K) (fun n : widthBox (C := C) R => n.val)) ∧
      (GlobalPoly f → BalancedModes.{u} P .source c f R))
""",
)

VARDIM_EXACT_RANK = Claim(
    name="vardim_exact_rank",
    used_by="No rule reads it: rank and kernel stability with scalar-dependent regression coefficients",
    statement=(
        "Fix a reference population. Assume exact reconstruction with no dead slots, regular scalars and joint "
        "oscillation control of the reconstructed inputs and moments, with the active scale limits along F. "
        "At each prefix, the rank event holds and each orientation's input span has dimension equal to its "
        "positive-pivot count, except with O(m⁻ˢ) probability for every s in minimum width m. The same failure "
        "bound holds for simultaneous active-row transfer of each Borel class relation valid after reconstruction "
        "for all nearby scalars off one reduced-law null set. For Borel features with the same oscillation control, "
        "suppose measurable lifts are continuous at the centre, form a basis of the population Gram kernel there "
        "and annihilate the features in this local sense. Then the empirical Gram has the population rank and "
        "kernel spanned by the lifts at the empirical scalars, with the same failure bounds."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ}
    (P : BorelFeedback.VarDim.Program C M L) (p : Scales) (v : Convention)
      (F : Filter (PosProfile C)) (b : BorelFeedback.Coefficients L),
    Valid P p (.hybrid ∅ b) K → ActiveLimits P v p F K →
    (∀ k (hd_program_prefix : k ≤ K), BorelFeedback.VarDim.Rate F fun n => matsLaw M (Width n) (P.rankEvent p v n k)ᶜ) ∧
    (∀ k (hd_program_prefix : k ≤ K), ∀ w : Fin (2*M), BorelFeedback.VarDim.Rate F fun n => matsLaw M (Width n) {W |
      Module.finrank ℝ (windowSpan P v k w n W) ≠ (liveInputs P p k w).card}) ∧
    (∀ k (hd_program_prefix : k ≤ K), ∀ c : C, ∀ A : Set (BorelFeedback.Row k × BorelFeedback.Row L),
      ∀ (hd_measurable_event : MeasurableSet A), LocalIdentity P p b c A →
      BorelFeedback.VarDim.Rate F fun n => matsLaw M (Width n) {W |
        ∃ i : Fin (Width n), i.val < n.1 c ∧ BorelFeedback.VarDim.Program.observe P v c n W i ∉ A}) ∧
    ∀ (c : C) (d r : ℕ) (Y : BorelFeedback.Row K × BorelFeedback.Row L → BorelFeedback.Row d)
      (a : Fin r → BorelFeedback.Row L → BorelFeedback.Row d),
      ∀ (hr_measurable : Measurable Y), (∀ i, P.osc p ∅ b (P.classTest c (fun x => Y x i))) →
      (∀ i, Measurable (a i) ∧ ContinuousAt (a i) (P.pop p K).θ) →
      LinearIndependent ℝ (fun i => a i (P.pop p K).θ) →
      Submodule.span ℝ (Set.range fun i => a i (P.pop p K).θ) = BorelFeedback.matrixKer (popGramOf P c p Y) →
      (∀ i, LocalIdentity P p b c {x | ∑ j, a i x.2 j * Y x j = 0}) →
      BorelFeedback.VarDim.Rate F fun n => matsLaw M (Width n) {W |
        (gram P v c Y n W).rank ≠ (popGramOf P c p Y).rank ∨
        BorelFeedback.matrixKer (gram P v c Y n W) ≠ Submodule.span ℝ (Set.range (fun j => a j (P.parameters v n K W)))}
""",
)

VARDIM_FEEDBACK_RANK_BOX = Claim(
    name="vardim_feedback_rank_box",
    used_by="No rule reads it: Gram stability with constant feedback regressions",
    statement=(
        "On the closed balanced ratio box (R ≥ 1), assume regular scalars, full-row H1 integrands and "
        "fixed-coefficient zero-pivot identities locally uniform in the scalars off a common null set at each ratio. "
        "Population null sets, retained sets, zero pivots and their coefficients are rigid. Under source "
        "normalization, relative to the equal-width class law, null-set avoidance, Borel linear relations and Gram "
        "kernel and rank stability have failure probability O(m⁻ˢ) for every s in minimum width m. Scalar-dependent "
        "relations require simultaneous identities on a common tube. Lifted kernels also require H1 features, "
        "constant nullity and measurable lifts independent and continuous at the scalar centres."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} (P : BorelFeedback.VarDim.Program C M L) (c : C)
    {R : ℝ} (hR : 1 ≤ R)
    (h : ∀ r ∈ ratioBox R, ConstantHyp P (P.balanced r) K),
    Rigid P (ratioBox R) P.balanced K ∧
    ZeroStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) ∧
    RelationsStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) ∧
    GramStable P .source c K (Filter.principal (widthBox R)) (P.classLaw (P.balanced 1) K c) ∧
    TubeRelations P c (R := R) K ∧ TubeGram P c (R := R) K
""",
)

VARDIM_DOMINATING_RANK_RIGIDITY = Claim(
    name="vardim_dominating_rank_rigidity",
    used_by="No rule reads it: when a common event forces a fixed zero pattern",
    statement=(
        "Assume RestrictedHyp at every balanced ratio and measurable events A on source-normalized draws. If near "
        "each reference ratio the probability of A outside its rank event tends to zero as minimum width grows, and "
        "A has eventually positive lower mass along the profiles ⌊(j+1)r⌋ for each ratio r, then the zero-pivot "
        "pattern is constant on the box."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} (P : BorelFeedback.VarDim.Program C M L) {R : ℝ}
    (A : ∀ n : PosProfile C, Set (Draw M n)) (hd_measurable_event : ∀ n, MeasurableSet (A n))
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hd : DominatesLocally P A K R) (hn : FloorNonvanishing A R),
    ConstantZeros P K R
""",
)

VARDIM_RANKFREE_BOX = Claim(
    name="vardim_rankfree_box",
    used_by="No rule reads it: balanced tracking without rank assumptions",
    statement=(
        "Assume regular scalar maps and joint oscillation control with linear growth for gates and quadratic growth "
        "for moment integrands and the class test throughout the closed balanced ratio box. With source "
        "normalization, scalar and test centres are continuous. Deviations of scalars and the class average from the "
        "centres at actual ratios have uniform O(m⁻ˢ) tails for every s in minimum width m and vanish almost surely "
        "on schedules with some summable inverse power."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_nonempty_classes : Nonempty C] {M L K : ℕ}
    (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
    {R : ℝ} (h : ∀ r ∈ ratioBox R, RankFreeHyp P (P.balanced r) K c f),
    CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) ∧
    BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1)) (allDraws M)
""",
)

VARDIM_DIRECTED_MOMENT_FREE = Claim(
    name="vardim_directed_moment_free",
    used_by="No rule reads it: input-normalized rank stability on directed width boxes",
    statement=(
        "For polynomially bounded Borel gates on a moment-free prefix, use input normalization and bound "
        "input/output ratios by R ≥ 1 on an edge set containing all Stein edges. Population null sets and zero-pivot "
        "data are rigid across edge scales. Each prefix avoids class-null sets locally at the reference edge vector. "
        "On the box, null-set avoidance, Borel relations and Gram kernel and rank stability relative to unit edge "
        "scales have O(m⁻ˢ) failure bounds for every s in minimum width m."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M K : ℕ} (P : BorelFeedback.VarDim.Program C M 0) (c : C)
    {E : Set (Edge C)} {R : ℝ} (hR : 1 ≤ R) (hE : P.steinEdges K ⊆ E)
    (h : MomentFreeRegular P K),
    Rigid P Set.univ P.edgeScales K ∧
    (∀ g : Edge C → ℝ, ∀ k (hd_program_prefix : k ≤ K), ZeroStable P .input c k (comap (edgeRatios E) (𝓝 g))
      (P.classLaw (P.edgeScales g) k c)) ∧
    ZeroStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) ∧
    RelationsStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c) ∧
    GramStable P .input c K (Filter.principal (directedBox E R)) (P.classLaw (P.edgeScales 1) K c)
""",
)

VARDIM_DIRECTED_RANKFREE = Claim(
    name="vardim_directed_rankfree",
    used_by="No rule reads it: input normalization without a rank condition",
    statement=(
        "Bound input/output width ratios on every used edge. On the entire closed image of these square-root ratios, "
        "including boundary points, assume regular scalars and joint oscillation control with linear-growth gates "
        "and quadratic-growth moment integrands and class test. The input-normalized scalar and test centres are "
        "continuous. Deviations of scalars and the class average from those centres at actual edge ratios have "
        "uniform O(m⁻ˢ) tails for every s in minimum width m."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
    {R : ℝ}
    (h : ∀ g ∈ gammaBox (P.allEdges K) R, RankFreeHyp P (P.edgeScales g) K c f),
    DirectedBoxRate P c f (P.allEdges K) R
""",
)

VARDIM_INITIAL_SCALARS = Claim(
    name="vardim_initial_scalars",
    used_by="No rule reads it: converging deterministic initial scalar values",
    statement=(
        "For either normalization and a filter satisfying the active scale, Gram and cross limits, override a fixed "
        "set of time-zero scalar slots by deterministic values converging along the filter. Assume exact-composed or "
        "hybrid admission of the program and class test at the limiting overrides and reference scales. The average "
        "and scalars track that fixed population with eventual O(m⁻ˢ) tails for every s in minimum width m at each "
        "positive tolerance."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_nonempty_classes : Nonempty C] {M L K : ℕ}
    (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
    {η : PosProfile C → Fin L → Option ℝ} {η₀ : Fin L → Option ℝ}
    {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
    (hη : InitialScalars P η η₀ F) (hl : ActiveLimits P v p F K)
    (h : ExactHyp (P.seeded η₀) p K c f ∨ HybridHyp (P.seeded η₀) p K c f),
    ∀ ε (hd_positive_tolerance : ε > (0 : ℝ)), Rate F fun n => matsLaw M (Width n) {W |
      ε ≤ |(P.seeded (η n)).average v n c f W - (P.seeded η₀).realLimit p c f| ∨
      ε ≤ ‖(P.seeded (η n)).parameters v n K W - ((P.seeded η₀).pop p K).θ‖}
""",
)

VARDIM_CONVENTION_I_DIRECTED = Claim(
    name="vardim_convention_i_directed",
    used_by="No rule reads it: source normalization at vanishing transpose scales",
    statement=(
        "Assume exact-composed or hybrid admission of the seeded companion and transformed test on the entire closed "
        "transpose-scale image. Companion scalar and test centres are continuous, including at the boundary, and "
        "agree with the source population at positive scales. On the directed box, source-normalized scalars and "
        "averages track the actual-scale centres with uniform O(m⁻ˢ) tails for every s in minimum width m and almost "
        "surely on each polynomial lattice. The test centre equals the balanced population at the actual width "
        "ratios."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
    {R : ℝ} (h : ∀ σ ∈ sigmaBox P K R, CompanionHyp P c f σ),
    ContinuousOn (companionCenter P c f) (sigmaBox P K R) ∧
    (∀ σ (hd_source_domain : σ ∈ sigmaBox P K R), (∀ m, 0 < σ m) →
      companionCenter P c f σ = ((P.pop (sourceScales P σ) K).θ, P.realLimit (sourceScales P σ) c f)) ∧
    P.Tails (Filter.principal (directedBox (conventionIEdges P K) R)) .source K c f
      (sourceScales P ∘ transposeScales P K) (allDraws M) ∧
    LatticeAS.{u} P c f .source (directedBox (conventionIEdges P K) R) (sourceScales P ∘ transposeScales P K) ∧
    ∀ n : PosProfile C, P.realLimit (sourceScales P (transposeScales P K n)) c f =
      P.realLimit (P.balanced (VardimRate.minimumRatios n.1)) c f
""",
)

VARDIM_FEEDBACK_RATIO_MODES = Claim(
    name="vardim_feedback_ratio_modes",
    used_by="No rule reads it: row and average limits at a fixed width ratio",
    statement=(
        "Assume exact-composed admission at positive ratio ρ and a source-normalized ratio schedule with diverging "
        "base width. Class rows are exchangeable; fixed arrays of distinct active rows converge weakly with the "
        "scalars to independent class laws and the frozen scalar at ρ. Bounded tests or globally polynomial programs "
        "and tests give finite Lʳ average convergence, active-row mean convergence and conditional L¹ at the "
        "population centre; conditional a.s. convergence is guaranteed if some inverse power is "
        "summable. Program growth "
        "alone gives envelope moments in every class. ConstantHyp also gives setwise row convergence."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
    {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f)
    (n : ℕ → PosProfile C) (w : ℕ → ℝ) (hn : RatioSchedule n w ρ) (hw : Tendsto w atTop atTop),
    ClassExchangeable P .source K ∧
    (TestBounded f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    (P.globalPoly K → ∀ b, EnvelopeMoments P .source b (K := K) n) ∧
    (P.globalPoly K → GlobalPoly f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    ((TestBounded f ∨ (P.globalPoly K ∧ GlobalPoly f)) →
      (∃ s : ℕ, Summable (fun j => (w j)⁻¹ ^ s)) →
      ConditionalAS.{u} P .source c f n (fun _ => P.balanced ρ)) ∧
    DistinctRows (K := K) P .source n (P.balanced ρ) ∧
    (ConstantHyp P (P.balanced ρ) K →
      ∀ N : Set (BorelFeedback.Row K), ∀ (hd_measurable_event : MeasurableSet N), ∀ (ε : ℝ) (hd_positive_tolerance : ε > 0), ∀ᶠ j in atTop,
      ∀ i : Fin (Width (n j)), i.val < (n j).1 c →
        |(matsLaw M (Width (n j)) {W | (Program.observe P .source c (k := K) (n j) W i).1 ∈ N}).toReal -
          (P.classLaw (P.balanced ρ) K c N).toReal| < ε)
""",
)

VARDIM_RANK_BOX = Claim(
    name="vardim_rank_box",
    used_by="No rule reads it: uniform restricted tracking with fixed zero pivots",
    statement=(
        "On a nonempty closed balanced ratio box assume a constant zero pattern, RestrictedHyp and zero-coordinate "
        "oscillation control of the class test at every ratio. Centres, regression data and surrogate maps are "
        "continuous. Under source normalization, deviations of scalars and averages from actual-ratio centres "
        "intersected with the reference rank event have uniform O(m⁻ˢ) probability for every s in minimum width m. A "
        "summable inverse power gives almost-sure tracking if the event eventually holds almost surely. Vanishing "
        "failure probability gives unrestricted convergence in probability as m grows; all-order failure bounds give "
        "unrestricted tails."
    ),
    terms=(),
    lean_identity="""
open Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_nonempty_classes : Nonempty C] {M L K : ℕ}
    (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ) {R : ℝ}
    {a : C → ℝ} (ha : a ∈ ratioBox R) (hz : ConstantZeros P K R)
    (h : ∀ r ∈ ratioBox R, RestrictedHyp P (P.balanced r) K)
    (hf : ∀ r ∈ ratioBox R, P.zeroOsc (P.balanced r) (P.classTest c f)),
    CentersContinuous P (ratioBox R) P.balanced c f ∧ SeedContinuity P K R ∧ SurrogateContinuity P K R ∧
    BoxTails P R c f (fun n => P.rankEvent (P.balanced a) .source n K) ∧
    BoxAS.{u} P .source c f (widthBox R) (fun n => P.balanced (minimumRatios n.1))
      (fun n => P.rankEvent (P.balanced a) .source n K) ∧
    RankBoxCorollaries P c f (R := R) (fun n => P.rankEvent (P.balanced a) .source n K)
""",
)

VARDIM_CONTROLLED_FORWARD = Claim(
    name="vardim_controlled_forward",
    used_by="No rule reads it: source normalization of forward controlled feedback",
    statement=(
        "For forward-only programs with regular scalars (Borel maps continuous at their population inputs), "
        "exact zero-pivot reconstruction and controlled subquadratic exponential "
        "envelopes after composition for gates, moments and test at unit scales, all prefix populations are centred "
        "Gaussian. With source normalization over arbitrary positive widths, scalars and the class average track the "
        "unit-scale population with uniform O(m⁻ˢ) tails for every s in minimum width m and almost surely on each "
        "polynomial lattice."
    ),
    terms=(),
    lean_identity="""
open ProbabilityTheory Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
    (h : CtrlHyp P c f unitScales) (hf : ∀ k < K, P.tr k = false),
    (∀ k (hd_program_prefix : k ≤ K), IsGaussian (Measure.map (WithLp.toLp 2) (P.pop unitScales k).law) ∧
      ∀ j : Fin k, ∫ u, u j ∂(P.pop unitScales k).law = 0) ∧
    P.Tails ⊤ .source K c f (fun _ => unitScales) (allDraws M) ∧
    LatticeAS.{u} P c f .source Set.univ (fun _ => unitScales)
""",
)

VARDIM_DIRECTED_FEEDBACK = Claim(
    name="vardim_directed_feedback",
    used_by="No rule reads it: input normalization with transpose reuse",
    statement=(
        "At nonnegative Stein ratios, exact or hybrid admission gives local tails at that fixed population; "
        "RestrictedHyp with test oscillation gives tails on the reference rank event. Exact or hybrid admission "
        "throughout the closed Stein-ratio image (R ≥ 1) gives continuous centres and uniform O(m⁻ˢ) tails for every "
        "s in minimum width m at actual ratios for scalars and class averages. Tracking holds in probability as m "
        "grows and almost surely on schedules with a summable inverse power and on polynomial lattices. Fixed "
        "bounded continuous row products and bounded-test marginal modes hold on the box; globally polynomial "
        "program and test upgrades are on polynomial lattices. Each of finitely many supplied "
        "reorderings must be admitted "
        "on its own closed image and preserve the specified class/test average on every draw and the scalar vector "
        "up to permutation. Centres agree on overlaps and tails are uniform on the union. ConstantHyp throughout "
        "the closed image gives rigidity and rank stability. "
        "With regular scalars, exact reconstruction, controlled envelopes and one orientation per matrix, "
        "unit-scale centred Gaussian populations "
        "give all-width tails and almost-sure lattice tracking."
    ),
    terms=(),
    lean_identity="""
open ProbabilityTheory Programs VardimReal VardimReal.Forward VardimRate BorelFeedback.VarDim in
∀ {C : Type} [Fintype C] [DecidableEq C] [hd_dimension_classes : Nonempty C] {M L K : ℕ} (P : BorelFeedback.VarDim.Program C M L) (c : C) (f : BorelFeedback.Row K × BorelFeedback.Row L → ℝ)
    {R : ℝ} (hR : 1 ≤ R),
    (∀ g : Edge C → ℝ, (∀ e, 0 ≤ g e) → DirectedLocal P c f (P.steinEdges K) g) ∧
    let E := P.steinEdges K
    (∀ _h : ∀ g ∈ gammaBox E R, ExactHyp P (P.edgeScales g) K c f ∨ HybridHyp P (P.edgeScales g) K c f,
      DirectedBoxRate P c f E R ∧
      BoxAS.{u} P .input c f (directedBox E R) (P.edgeScales ∘ edgeRatios E) (allDraws M) ∧
      LatticeAS.{u} P c f .input (directedBox E R) (P.edgeScales ∘ edgeRatios E) ∧
      (∀ n : ℕ → PosProfile C, (∀ j, n j ∈ directedBox E R) → Tendsto (fun j => minDim (n j).1) atTop atTop →
        InProbability P .input c f n (fun j => P.edgeScales (edgeRatios E (n j)))) ∧
      ClassExchangeable P .input K ∧ DirectedModes.{u} P c f E R) ∧
    (∀ {ι : Type*} [Fintype ι] (A : ι → Reordered P c f),
      (∀ i g, g ∈ gammaBox ((A i).program.steinEdges K) R →
        ExactHyp (A i).program ((A i).program.edgeScales g) K c (A i).test ∨
        HybridHyp (A i).program ((A i).program.edgeScales g) K c (A i).test) →
      ReorderingConclusion P c f A R) ∧
    ((∀ g ∈ gammaBox E R, ConstantHyp P (P.edgeScales g) K) → DirectedRigidity (K := K) P c R) ∧
    (OneOrientation P K → CtrlHyp P c f unitScales →
      (∀ k ≤ K, ProbabilityTheory.IsGaussian (Measure.map (WithLp.toLp 2) (P.pop unitScales k).law) ∧
        ∀ j : Fin k, ∫ u, u j ∂(P.pop unitScales k).law = 0) ∧
      P.Tails ⊤ .input K c f (fun _ => unitScales) (allDraws M) ∧
      LatticeAS.{u} P c f .input Set.univ (fun _ => unitScales))
""",
)

CLAIMS = (NETSOR_MEASURABLE_MASTER_RATE, NETSOR_MEASURABLE_PL_LIMIT, NETSOR_MEASURABLE_RANK_STABILITY,
          NETSOR_MEASURABLE_GRAM_RANK_STABILITY, NETSOR_MEASURABLE_WITNESS,
          NETSOR_CONTROLLED_MASTER_RATE, NETSOR_CONTROLLED_WITNESS, NETSOR_MEASURABLE_ZDOT_IDENTIFICATION,
          NETSOR_MEASURABLE_MASTER_TP3, ZDOT_AE_DERIVATIVE_COUNTEREXAMPLE, NETSOR_CONTROLLED_GAUSSIAN_LIMIT,
          NETSOR_BPLIKE_GAUSSIAN_LIMIT, BOREL_FEEDBACK_IDENTIFICATION, BOREL_FEEDBACK_SELECTOR,
          BOREL_FEEDBACK_MASTER,
          BOREL_FEEDBACK_CONSTANT,
          BOREL_FEEDBACK_RELATION,
          BOREL_FEEDBACK_PREFIX_RANK,
          BOREL_FEEDBACK_HYBRID,
          BOREL_FEEDBACK_SMOOTHING,
          BOREL_FEEDBACK_TRANSFER,
          BOREL_FEEDBACK_RANK_STABILITY,
          BOREL_FEEDBACK_MODES,
          BOREL_FEEDBACK_MODES_CONSTANT,
          BOREL_FEEDBACK_INTERPOLATION,
          BOREL_FEEDBACK_CUTOFF,
          VARDIM_NULL_RATIO_INVARIANCE, VARDIM_CLASS_FACTOR, VARDIM_BOREL_RANK_BOX,
          VARDIM_FEEDBACK_LOCAL,
          VARDIM_HYBRID_LOCAL,
          VARDIM_RANK_LOCAL,
          VARDIM_FEEDBACK_BOX,
          VARDIM_HYBRID_BOX,
          VARDIM_EXACT_RANK, VARDIM_FEEDBACK_RANK_BOX,
          VARDIM_DOMINATING_RANK_RIGIDITY,
          VARDIM_RANKFREE_BOX,
          VARDIM_DIRECTED_MOMENT_FREE,
          VARDIM_DIRECTED_RANKFREE,
          VARDIM_INITIAL_SCALARS,
          VARDIM_CONVENTION_I_DIRECTED,
          VARDIM_FEEDBACK_RATIO_MODES,
          VARDIM_RANK_BOX,
          VARDIM_CONTROLLED_FORWARD,
          VARDIM_DIRECTED_FEEDBACK)

__all__ = claim_exports(globals())
