"""The master theorem for Borel nonlinearities and tests: polynomially bounded with any transposes (NETSOR⊤, P76
Theorem A) and controlled with one orientation per matrix (NETSOR, P76 Theorem B).

Lean: statements generated into `formal/TensorEngine/Generated/ProgramsMeasurable.lean`; proofs in
`formal/TensorEngine/Proofs/ProgramsMeasurable.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Measurable/`).

Area Programs and ProgramsAS need pseudo-Lipschitz nonlinearities and tests; these claims drop continuity: relu's
derivative 𝟏{x > 0} in a backward pass and indicator tests are covered. The limit is the covariance-plus-Stein-
correction law μ_K of the resampled program (`Programs.Measurable.limLaw`), constructed by recursion over the
instructions, not a Gaussian process in general (Gaussian on paper with one orientation per matrix, P76 (6.6); not
formalised). No rule computes from them and they have no exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsMeasurable"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.Measurable.Limit",
                                 "TensorEngine.Proofs.Programs.Transpose.Defs",
                                 "TensorEngine.Proofs.Limits.Defs")
LEAN_OPENS = ("MeasureTheory",)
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


NETSOR_MEASURABLE_MASTER_RATE = Claim(
    name="netsor_measurable_master_rate",
    used_by=("reading init-time forward and backward passes with discontinuous nonlinearities (relu's derivative "
             "𝟏{x > 0}, sign) and discontinuous tests (indicators) as Θ(1) per coordinate with a deterministic limit, "
             "the premise of the engine's stability-at-init exponents beyond the pseudo-Lipschitz class of "
             "`netsor_general_master_as`"),
    statement=("General NETSOR⊤ with Gaussian n x n matrices, each used any number of times in either orientation "
               "(transposes in any order), no nondegeneracy; every nonlinearity φ_k Borel with |φ_k(u)| <= "
               "A(1 + ‖u‖)^p (P76 Theorem A, hypotheses: Borel measurability and polynomial bounds, no continuity). "
               "For every Borel polynomially bounded test ψ and ε > 0 there is C < ∞ with P(|(1/n) Σ_i ψ(g_i) − "
               "E ψ(Z)| >= ε) <= C/n² for every n >= 1, Z ~ μ_K the limit row law: μ_(k+1) is the law of (u, "
               "c_*ᵀY(u) + d_*ᵀU(u) + √q_* N), u ~ μ_k, N ~ N(0, 1) independent, with c_*, d_*, q_* the population "
               "regression of the new input on the retained same-class G-vars and opposite-class inputs (the Stein "
               "correction). Hence a.s. convergence under any coupling of the widths (any probability space with "
               "measurable maps W_n of law `matsLaw M n`), for each fixed test. Proof: the resampled program has "
               "the executed program's law at every width (`GenX.resampleGen_law`); on it an induction over the "
               "instructions carries prefix events of failure O(n⁻²) with restricted absolute continuity w.r.t. "
               "μ_k and the O(n⁻²) rate for every Borel polynomially bounded test (`prefixInvariant_all`): Gaussian "
               "smoothing of the new coordinate only, never continuity in the prefix, then first Borel–Cantelli. "
               "C is not explicit (the seed tolerances come from continuity of the regression in the Gram entries)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) → (∀ k, {_poly("φ k")}) →
  ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ), Measurable ψ → ({_poly("ψ")}) →
    ({_rate("M", "mat", "tr", "σ", "φ", "ψ", "K")}) ∧
    (∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),
      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw M n) →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_avg("mat", "tr", "σ", "φ", "ψ", "K", "(W n ω)")}) Filter.atTop
        (nhds ({_lim("mat", "tr", "σ", "φ", "ψ", "K")})))
""",
)

def _as(mat: str, tr: str, sig: str, phi: str, psi: str, K: str) -> str:
    return (f"(∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),\n"
            f"      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw M n) →\n"
            f"      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_avg(mat, tr, sig, phi, psi, K, '(W n ω)')}) Filter.atTop\n"
            f"        (nhds ({_lim(mat, tr, sig, phi, psi, K)})))")


NETSOR_CONTROLLED_MASTER_RATE = Claim(
    name="netsor_controlled_master_rate",
    used_by=("reading init-time forward passes through nonlinearities of subquadratic-exponential growth (e^{|x|}, "
             "discontinuous ones included) and tests of that growth on the G-vars as Θ(1) per coordinate with a "
             "deterministic limit, beyond the polynomially bounded class of `netsor_measurable_master_rate`"),
    statement=("NETSOR with Gaussian n x n matrices, each used any number of times in one orientation only (no "
               "transposes); every nonlinearity φ_k Borel and controlled, |φ_k(u)| <= A e^{B‖u‖^β} with 0 < β < 2 "
               "(TP1 `defn:controlled` with exponent 2 − ε, 0 < ε < 2; P76 Theorem B, no continuity). For every "
               "Borel controlled test ψ of the G-vars and ε > 0 there is C < ∞ with P(|(1/n) Σ_i ψ(g_i) − E ψ(Z)| "
               ">= ε) <= C/n² for every n >= 1, Z ~ μ_K the limit row law of `netsor_measurable_master_rate` (here "
               "with no Stein correction: no input is retained in the opposite class). Hence a.s. convergence under "
               "any coupling of the widths, for each fixed test. Proof: the same induction as Theorem A, run for the "
               "class of controlled tests (`TestClass`, `ctrlClass`): μ_k has every moment E e^{a‖u‖^β} along the "
               "recursion, Gaussian smoothing keeps tests controlled, and the twelfth-moment and Lipschitz envelopes "
               "are controlled (P76 (6.10)–(6.16)). Means of TP1's initial G-vars (N6) are not covered: the program "
               "has no separate initial G-vars. C is not explicit."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ j k, mat j = mat k → tr j = tr k) →
  (∀ k, Measurable (φ k)) → (∀ k, {_ctrl("φ k")}) →
  ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ), Measurable ψ → ({_ctrl("ψ")}) →
    ({_rate("M", "mat", "tr", "σ", "φ", "ψ", "K")}) ∧
    {_as("mat", "tr", "σ", "φ", "ψ", "K")}
""",
)

_W_MAT, _W_TR, _W_SIG = "(fun _ : ℕ => (0 : Fin 1))", "(fun k => decide (k = 1))", "(fun _ => 1)"

NETSOR_MEASURABLE_WITNESS = Claim(
    name="netsor_measurable_witness",
    used_by="non-vacuity of `netsor_measurable_master_rate` beyond the pseudo-Lipschitz class",
    statement=("φ_0 = 1, φ_k(u) = 𝟏{u_0 > 0} (k >= 1) and the test ψ(u) = 𝟏{u_1 > 0} are Borel and polynomially "
               "bounded (A = 1, p = 0), φ_1 is not pseudo-Lipschitz of any degree and ψ is not continuous; for the "
               "program with one matrix used forward then transposed (g⁰ = W1/√n, g¹ = Wᵀ𝟏{g⁰ > 0}/√n) the "
               "O(n⁻²) bound of `netsor_measurable_master_rate` holds for ψ."),
    terms=(),
    lean_identity=f"""
let φ : (k : ℕ) → (Fin k → ℝ) → ℝ := fun k u => if h : 0 < k then (if 0 < u ⟨0, h⟩ then 1 else 0) else 1
let ψ : (Fin 2 → ℝ) → ℝ := fun u => if 0 < u 1 then 1 else 0
(∀ k, Measurable (φ k)) ∧ (∀ k, {_poly("φ k")}) ∧
  Measurable ψ ∧ ({_poly("ψ")}) ∧
  (¬ ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ 1) L p) ∧ ¬ Continuous ψ ∧
  ({_rate("1", _W_MAT, _W_TR, _W_SIG, "φ", "ψ", "2")})
""",
)

_C_TR = "(fun _ => false)"

NETSOR_CONTROLLED_WITNESS = Claim(
    name="netsor_controlled_witness",
    used_by="non-vacuity of `netsor_controlled_master_rate` beyond the polynomially bounded class",
    statement=("φ_0 = 1, φ_k(u) = e^{|u_0|} (k >= 1) and the test ψ(u) = e^{|u_1|} are Borel and controlled (β = 1), "
               "φ_1 and ψ are not polynomially bounded; the program with one matrix used forward twice (g⁰ = W1/√n, "
               "g¹ = We^{|g⁰|}/√n) uses it in one orientation, and the O(n⁻²) bound of "
               "`netsor_controlled_master_rate` holds for ψ."),
    terms=(),
    lean_identity=f"""
let φ : (k : ℕ) → (Fin k → ℝ) → ℝ := fun k u => if h : 0 < k then Real.exp |u ⟨0, h⟩| else 1
let ψ : (Fin 2 → ℝ) → ℝ := fun u => Real.exp |u 1|
(∀ j k, {_W_MAT} j = {_W_MAT} k → {_C_TR} j = {_C_TR} k) ∧
  (∀ k, Measurable (φ k)) ∧ (∀ k, {_ctrl("φ k")}) ∧
  Measurable ψ ∧ ({_ctrl("ψ")}) ∧
  (¬ {_poly("φ 1")}) ∧ (¬ {_poly("ψ")}) ∧
  ({_rate("1", _W_MAT, _C_TR, _W_SIG, "φ", "ψ", "2")})
""",
)

CLAIMS = (NETSOR_MEASURABLE_MASTER_RATE, NETSOR_MEASURABLE_WITNESS, NETSOR_CONTROLLED_MASTER_RATE,
          NETSOR_CONTROLLED_WITNESS)

__all__ = claim_exports(globals())
