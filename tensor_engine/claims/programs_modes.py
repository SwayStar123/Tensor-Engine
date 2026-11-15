"""Tensor Programs III's other convergence modes for moment-free NETSOR⊤ (docs/papers/tp3.md §5.1, [X:11-116]).

Lean: statements generated into `formal/TensorEngine/Generated/ProgramsModes.lean`; proofs in
`formal/TensorEngine/Proofs/ProgramsModes.lean` (lemmas under `formal/TensorEngine/Proofs/ProgramsModes/`). The
program, hypotheses and limit are those of `netsor_general_master_as`. No rule computes from it; it has no exponent
reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsModes"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic",
                                 "TensorEngine.Proofs.Programs.General.Defs",
                                 "TensorEngine.Proofs.Programs.Transpose.Defs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "Filter", "Topology")
EXTRA_THEOREMS: tuple[str, ...] = ()

_ROW = "Programs.gvarsT mat tr σ φ n K Ws {0}"
_AVG = "(∑ i, ψ (" + _ROW.format("i") + ")) / n"
_AVGW = "(∑ i, ψ (Programs.gvarsT mat tr σ φ n K (W n ω) i)) / n"
_Z = "Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ"
_LIM = f"∫ ξ, ψ ({_Z}) ∂(Programs.stdPi K)"
_LAW = "∂(Programs.matsLaw M n)"

NETSOR_GENERAL_MODES = Claim(
    name="netsor_general_modes",
    used_by=("TP3's mean, conditional-mean and distributional modes of the master theorem behind the engine's "
             "stability-at-init exponents (one coordinate of a hidden vector, not only its average, is Θ(1) in "
             "law); strengthens `netsor_general_master_as` (same program, hypotheses and limit)"),
    statement=("TP3 `thm:NetsorTMeanConvergence`, `thm:NetsorTConvergenceInDistribution`, "
               "`thm:NetsorTMultiConvergenceInDistribution` for the program of `netsor_general_master_as` (φ_k "
               "pseudo-Lipschitz, limit Z). (1) Rows are exchangeable (permuting coordinates preserves their law). "
               "For pseudo-Lipschitz ψ: (2) the average → E ψ(Z) in every L^r (the PL case of the mean clause of "
               "TP3's `conj:NetsorTMeanConvergence`, whose a.s. conditional clause is covered for bounded ψ only); "
               "(3) E ψ(row_β) → E ψ(Z) uniformly in β; (4) under any coupling of the widths and any sub-σ-algebra B, "
               "E[average | B] → E ψ(Z) in L¹, and a.s. for bounded ψ. B is one σ-algebra for all n, while TP3 [X:24] "
               "takes a B_n per n; the a.s. form with B_n is not covered. (5) For "
               "every r, r distinct rows → r iid copies of Z in distribution (all bounded continuous tests of the "
               "r×k matrix), uniformly over injective tuples. Proof: the program is the one-class VarDim program "
               "(`netsor_master_vardim_real_pl`); conditional Jensen, dominated convergence of tail suprema; "
               "exchangeable sampling on products of bounded PL tests, tightness and a point-separating algebra. "
               "Open: initial vectors 𝒱; the a.s. clause with B_n; the NETSOR⊤⁺ and VarDim modes [X:148-149]; "
               "discontinuous ψ (G5)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) → ∀ (K : ℕ),
  (∀ (n : ℕ) (π : Equiv.Perm (Fin n)),
    (Programs.matsLaw M n).map (fun Ws i => {_ROW.format("(π i)")}) =
      (Programs.matsLaw M n).map (Programs.gvarsT mat tr σ φ n K)) ∧
  (∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
    (∀ r : ℕ, 1 ≤ r →
      (∀ᶠ n in atTop, Integrable (fun Ws => |{_AVG} - {_LIM}| ^ r) (Programs.matsLaw M n)) ∧
      Tendsto (fun n => ∫ Ws, |{_AVG} - {_LIM}| ^ r {_LAW}) atTop (𝓝 0)) ∧
    (∀ (ε : ℝ), 0 < ε → ∀ᶠ n in atTop, ∀ β : Fin n,
      Integrable (fun Ws => ψ ({_ROW.format("β")})) (Programs.matsLaw M n) ∧
      |∫ Ws, ψ ({_ROW.format("β")}) {_LAW} - {_LIM}| < ε) ∧
    (∀ {{Ω : Type*}} [mΩ : MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ),
      (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw M n) →
      ∀ B : MeasurableSpace Ω, B ≤ mΩ →
        Tendsto (fun n => ∫ ω, |condExp B P (fun ω => {_AVGW}) ω - {_LIM}| ∂P) atTop (𝓝 0) ∧
        ((∃ C, ∀ x, |ψ x| ≤ C) →
          ∀ᵐ ω ∂P, Tendsto (fun n => condExp B P (fun ω => {_AVGW}) ω) atTop (𝓝 ({_LIM}))))) ∧
  (∀ (r : ℕ) (F : BoundedContinuousFunction (Fin r → Fin K → ℝ) ℝ) (ε : ℝ), 0 < ε →
    ∀ᶠ n in atTop, ∀ β : Fin r → Fin n, Function.Injective β →
      |∫ Ws, F (fun i => {_ROW.format("(β i)")}) {_LAW}
        - ∫ ξ, F (fun i => {_Z.replace(" ξ", " (ξ i)")}) ∂(Measure.pi fun _ : Fin r => Programs.stdPi K)| < ε)
""",
)

CLAIMS: tuple[Claim, ...] = (NETSOR_GENERAL_MODES,)

__all__ = claim_exports(globals())
