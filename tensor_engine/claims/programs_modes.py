"""Tensor Programs III's mean, conditional and distributional limits (docs/papers/tp3.md §5.1)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsModes"
LEAN_IMPORTS: tuple[str, ...] = (
    "Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic",
    "TensorEngine.Proofs.Programs.General.Defs",
    "TensorEngine.Proofs.Programs.Transpose.Defs",
    "TensorEngine.Proofs.ProgramsModes.Feedback",
    "TensorEngine.Proofs.ProgramsModes.Initial",
    "TensorEngine.Proofs.ProgramsModes.VarDim",
    "TensorEngine.Proofs.ProgramsModes.WidthConditioning",
)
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
               "For pseudo-Lipschitz ψ: (2) the average → E ψ(Z) in every integer L^r, r ≥ 1 (the PL case of "
               "the mean clause of TP3's `conj:NetsorTMeanConvergence`); "
               "(3) E ψ(row_β) → E ψ(Z) uniformly in β; (4) under any coupling of the widths and any sub-σ-algebra B, "
               "E[average | B] → E ψ(Z) in L¹, and a.s. for bounded ψ. B is one σ-algebra for all n. "
               "`netsor_conditional_modes` proves the B_n form [X:24] for every PL ψ. (5) For "
               "every r, r distinct rows → r iid copies of Z in distribution (all bounded continuous tests of the "
               "r×k matrix), uniformly over injective tuples. Proof: the program is the one-class VarDim program "
               "(`netsor_master_vardim_real_pl`); conditional Jensen, dominated convergence of tail suprema; "
               "exchangeable sampling on products of bounded PL tests, tightness and a point-separating algebra. "
               "Discontinuous ψ remains open for these modes (G5)."),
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

NETSOR_CONDITIONAL_MODES = Claim(
    name="netsor_conditional_modes",
    used_by="No rule consumes this claim",
    statement=(
        "The conditional clause of TP3 [X:11-32] and [X:79-85] for moment-free square NETSOR⊤ with "
        "pseudo-Lipschitz nonlinearities and tests of any degree. Under any coupling of the Gaussian weights, "
        "the conditional mean of the row average converges in L¹ and almost surely to E ψ(Z) for any sequence "
        "of sub-σ-algebras B_n. The test may be unbounded. The general polynomially bounded class, including "
        "discontinuous tests, remains open."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type*} [mΩ : MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {B : ℕ → MeasurableSpace Ω} {M K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p)
  {f : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p)
  {V : ∀ n, Ω → Programs.Idx M n → ℝ}
  (hV : ∀ n, MeasurePreserving (V n) P (Programs.matsLaw M n)) (hB : ∀ n, B n ≤ mΩ),
  let X := ProgramsModes.avgT mat tr σ φ K f
  let ℓ := ProgramsModes.limT mat tr σ φ K f
  Tendsto (fun n => ∫ ω, |condExp (B n) P (X n ∘ V n) ω - ℓ| ∂P) atTop (𝓝 0) ∧
    ∀ᵐ ω ∂P, Tendsto (fun n => condExp (B n) P (X n ∘ V n) ω) atTop (𝓝 ℓ)
""",
    lean_identity_proof="ProgramsModes.netsor_conditional_modes",
)

NETSOR_INITIAL_VECTORS_MODES = Claim(
    name="netsor_initial_vectors_modes",
    used_by="No rule consumes this claim",
    statement=(
        "The TP3 modes [X:11-32], [X:79-85], [X:103-116] and [X:148-161] in square NETSOR⊤⁺ with "
        "iid Gaussian input rows independent of the weights, with arbitrary means and possibly singular "
        "covariance. For jointly pseudo-Lipschitz instructions, without rank assumptions, the rows consisting "
        "of inputs, G-vars and broadcast moments are exchangeable. Their pseudo-Lipschitz averages converge "
        "in every finite L^r, r ≥ 1, their single-row expectations converge uniformly, and the conditional "
        "averages given B_n converge in L¹ and almost surely under any coupling. Distinct rows converge "
        "jointly in law to iid limit rows, uniformly over the choices of indices. Non-PL tests and external "
        "scalar inputs are outside this result."
    ),
    terms=(),
    lean_identity="""
∀ {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ}
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)
  (hφ : Programs.IV.JointPLV φ) (hψ : Programs.IV.JointPLV ψ),
  (ProgramsModes.initialRowModel mat tr σ φ ψ μ S K).Modes.{0}
""",
    lean_identity_proof="ProgramsModes.netsor_initial_vectors_modes",
)

NETSOR_PLUS_MODES = Claim(
    name="netsor_plus_modes",
    used_by="No rule consumes this claim",
    statement=(
        "The jointly pseudo-Lipschitz (PL) square NETSOR⊤⁺ extension of TP3's mean and distributional modes "
        "[X:148-161], with moment feedback and no rank hypothesis. G-var rows with broadcast moments are "
        "exchangeable, their PL averages converge in every finite L^r, r ≥ 1, single-row expectations converge "
        "uniformly, and B_n-conditional averages converge in L¹ and almost surely under any coupling. "
        "Distinct rows converge jointly in law to iid limit rows, uniformly over the choices of indices. "
        "The paper's parameter-controlled, non-PL class and external scalar inputs are outside this result."
    ),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (K : ℕ)
  (hφ : Programs.GenX.JointPL φ) (hψ : Programs.GenX.JointPL ψ),
  (ProgramsModes.feedbackRowModel mat tr σ φ ψ K).Modes.{0}
""",
    lean_identity_proof="ProgramsModes.netsor_plus_modes",
)

VARDIM_MODES = Claim(
    name="vardim_modes",
    used_by="No rule consumes this claim",
    statement=(
        "The TP3 VarDim modes [X:148-161] for jointly pseudo-Lipschitz (PL) moment feedback on positive "
        "real-ratio schedules n_c(m)/m → ρ_c > 0, with no rank hypothesis. Within each class, executed rows "
        "with broadcast scalar moments are exchangeable. PL averages converge in every finite L^r, r ≥ 1, "
        "single-row expectations converge uniformly, and B_m-conditional averages converge in L¹ and "
        "almost surely under any coupling. Distinct rows in the class converge jointly in law to iid rows "
        "of the limit frozen at deterministic moment values, uniformly over the choices of indices. "
        "The result concerns one class at a time, with globally PL maps and no external input arrays."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {S : VardimReal.Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
  (P : VardimReal.FeedbackPLProgram S T L p) [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ}
  (hρ : ∀ a, 0 < ρ a) (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a))) (c : C),
  (ProgramsModes.classRowModel S T c ρ n).Modes.{0}
""",
    lean_identity_proof="ProgramsModes.vardim_modes",
)

VARDIM_MODES_REINDEX = Claim(
    name="vardim_modes_reindex",
    used_by="No rule consumes this claim",
    statement=(
        "Along any reindexing s(m) → ∞ of a positive real-ratio VarDim schedule, the exchangeability, finite "
        "L^r limits for r ≥ 1, uniform single-row means, L¹ conditional means given B_m and joint distribution "
        "of distinct rows from `vardim_modes` still hold within each class. This applies with jointly "
        "pseudo-Lipschitz moment feedback, with no rank hypothesis, and the limit freezes the same "
        "deterministic moments. This result gives no almost-sure clause for arbitrary reindexings."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {S : VardimReal.Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
  (P : VardimReal.FeedbackPLProgram S T L p) [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ}
  (hρ : ∀ a, 0 < ρ a) (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))
  (c : C) {s : ℕ → ℕ} (hs : Tendsto s atTop atTop),
  (ProgramsModes.classRowModel S T c ρ (n ∘ s)).MeanModes.{0}
""",
    lean_identity_proof="ProgramsModes.vardim_modes_reindex",
)

VARDIM_MOMENTFREE_MODES = Claim(
    name="vardim_moment_free_modes",
    used_by="No rule consumes this claim",
    statement=(
        "The TP3 VarDim modes [X:148-149] for the original moment-free program with pseudo-Lipschitz vector "
        "instructions and positive real ratios n_c(m)/m → ρ_c > 0. Within each class, history rows are "
        "exchangeable. Pseudo-Lipschitz averages converge in every finite L^r, r ≥ 1, single-row expectations "
        "converge uniformly, and B_m-conditional averages converge in L¹ and almost surely under any "
        "coupling. Distinct rows of a class converge jointly in law to iid copies of its real-ratio limit "
        "row, uniformly over the choices of indices. Non-PL maps and joint sampling across classes are "
        "outside this result."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {S : VardimReal.Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
  [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))
  (Q : VardimReal.PLProgram S T L p) (c : C),
  (ProgramsModes.historyRowModel S T c ρ n).Modes.{0}
""",
    lean_identity_proof="ProgramsModes.vardim_momentFree_modes",
)

VARDIM_MOMENTFREE_MODES_REINDEX = Claim(
    name="vardim_moment_free_modes_reindex",
    used_by="No rule consumes this claim",
    statement=(
        "Along any reindexing s(m) → ∞ of a positive real-ratio VarDim schedule, the exchangeability, finite "
        "L^r limits for r ≥ 1, uniform single-row means, L¹ conditional means given B_m and joint distribution "
        "of distinct rows from `vardim_momentFree_modes` still hold within each class. This uses the original "
        "moment-free execution and pseudo-Lipschitz maps. This result gives no almost-sure clause for arbitrary "
        "reindexings."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {S : VardimReal.Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
  [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))
  (Q : VardimReal.PLProgram S T L p) (c : C) {s : ℕ → ℕ} (hs : Tendsto s atTop atTop),
  (ProgramsModes.historyRowModel S T c ρ (n ∘ s)).MeanModes.{0}
""",
    lean_identity_proof="ProgramsModes.vardim_momentFree_modes_reindex",
)

CLAIMS: tuple[Claim, ...] = (
    NETSOR_GENERAL_MODES,
    NETSOR_CONDITIONAL_MODES,
    NETSOR_INITIAL_VECTORS_MODES,
    NETSOR_PLUS_MODES,
    VARDIM_MODES,
    VARDIM_MODES_REINDEX,
    VARDIM_MOMENTFREE_MODES,
    VARDIM_MOMENTFREE_MODES_REINDEX,
)

__all__ = claim_exports(globals())
