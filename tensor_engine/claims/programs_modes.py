"""Tensor Programs III's mean, conditional and distributional limits (docs/papers/tp3.md §5.1)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsModes"
LEAN_IMPORTS = ("TensorEngine.Proofs.ProgramsModes.Models", "TensorEngine.Proofs.Programs.Measurable.Moments")
LEAN_OPENS = ("Filter", "Topology")
LEAN_UNIVERSES = ("u",)
EXTRA_THEOREMS: tuple[str, ...] = ()

NETSOR_GENERAL_MODES = Claim(
    name="netsor_general_modes",
    used_by="TP3's row limits for the master theorem behind the engine's stability-at-init exponents",
    statement=(
        "For the moment-free square NETSOR⊤ program of `netsor_general_master_as` with pseudo-Lipschitz (PL) "
        "instructions, the executed G-var rows are exchangeable. For every PL test ψ, the average converges "
        "to E ψ(Z) in every finite L^r, r ≥ 1, and the single-row means converge uniformly in the row index "
        "(TP3 [X:11-32], PL case of [X:79-85]). Under any coupling, the conditional averages converge to "
        "E ψ(Z) in L¹ and almost surely for any sequence of sub-σ-algebras B_n, strengthening the fixed "
        "sub-σ-algebra in [X:24]. Any fixed number of distinct rows converges jointly in law to iid copies "
        "of Z, uniformly over the selected indices [X:103-116]. The mean modes for discontinuous tests remain open."
    ),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
  (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (K : ℕ),
  ProgramsModes.RowModel.Modes.{u} (ProgramsModes.momentFreeRowModel mat tr σ φ K)
""",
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
  ProgramsModes.RowModel.Modes.{u} (ProgramsModes.initialRowModel mat tr σ φ ψ μ S K)
""",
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
  ProgramsModes.RowModel.Modes.{u} (ProgramsModes.feedbackRowModel mat tr σ φ ψ K)
""",
)

VARDIM_MODES = Claim(
    name="vardim_modes",
    used_by="No rule consumes this claim",
    statement=(
        "Classwise PL extension of TP3 [X:148-161] to VarDim [A:366-379], with jointly PL moment feedback on positive "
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
  ProgramsModes.RowModel.Modes.{u} (ProgramsModes.classRowModel S T c ρ n)
""",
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
  ProgramsModes.RowModel.MeanModes.{u} (ProgramsModes.classRowModel S T c ρ (n ∘ s))
""",
)

VARDIM_MOMENTFREE_MODES = Claim(
    name="vardim_moment_free_modes",
    used_by="No rule consumes this claim",
    statement=(
        "Classwise extension of TP3 [X:11-32], [X:103-116] to VarDim [A:356-364], with pseudo-Lipschitz vector "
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
  ProgramsModes.RowModel.Modes.{u} (ProgramsModes.historyRowModel S T c ρ n)
""",
)

VARDIM_MOMENTFREE_MODES_REINDEX = Claim(
    name="vardim_moment_free_modes_reindex",
    used_by="No rule consumes this claim",
    statement=(
        "Along any reindexing s(m) → ∞ of a positive real-ratio VarDim schedule, the exchangeability, finite "
        "L^r limits for r ≥ 1, uniform single-row means, L¹ conditional means given B_m and joint distribution "
        "of distinct rows from `vardim_moment_free_modes` still hold within each class. This uses the original "
        "moment-free execution and pseudo-Lipschitz maps. This result gives no almost-sure clause for arbitrary "
        "reindexings."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {S : VardimReal.Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
  [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))
  (Q : VardimReal.PLProgram S T L p) (c : C) {s : ℕ → ℕ} (hs : Tendsto s atTop atTop),
  ProgramsModes.RowModel.MeanModes.{u} (ProgramsModes.historyRowModel S T c ρ (n ∘ s))
""",
)

_SQUARE_PROGRAM = (
    "The program has no initial vectors 𝒱; Gaussian 𝒱 encodes exactly, since a spare matrix applied to the "
    "constant vector (φ_k ≡ 1) gives iid N(0, σ_k²) coordinates that later nonlinearities combine linearly. Each "
    "step k has its own σ_k, more general than TP3's per-matrix σ_W."
)

NETSOR_MEASURABLE_MODES = Claim(
    name="netsor_measurable_modes",
    used_by="No rule consumes this claim",
    statement=(
        "TP3's modes [X:11-32], [X:89-96] and [X:103-116] for every bounded Borel test of square NETSOR⊤ (any reuse "
        "of each matrix in either orientation) with Borel polynomially bounded nonlinearities, with the limit row "
        "law μ_K of P76 (2.4). The executed rows are exchangeable. For every bounded Borel ψ the average converges "
        "to E_μ_K ψ in every finite L^r, r ≥ 1, and the single-row means converge uniformly in the row index, so "
        "each row's law converges setwise (stronger than convergence in law, [X:89-96]). Under any coupling, the "
        "conditional averages given any sequence of sub-σ-algebras B_n converge in L¹ and almost surely, extending "
        "the fixed sub-σ-algebra of [X:24]. Any fixed number of distinct rows converges jointly in law to iid μ_K "
        "rows, uniformly over the selected indices. That μ_K is the law of TP3's Z is a separate result. "
    ) + _SQUARE_PROGRAM,
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  (hφm : ∀ k, Measurable (φ k)) (hφ : ∀ k, Programs.Measurable.PolyBounded (φ k)) (K : ℕ),
  ProgramsModes.RowModel.Modes.{u} (ProgramsModes.measurableRowModel mat tr σ hφm K)
    {f : (Fin K → ℝ) → ℝ | Measurable f ∧ ∃ C, ∀ x, |f x| ≤ C}
""",
)

NETSOR_MEASURABLE_QUAD_MODES = Claim(
    name="netsor_measurable_quad_modes",
    used_by="No rule consumes this claim",
    statement=(
        "TP3 `thm:NetsorTMeanConvergenceLinearlyBounded` [X:50-71] for square NETSOR⊤ (any transposes) with Borel "
        "nonlinearities |φ(u)| ≤ C(1 + ‖u‖) and every Borel test |ψ(x)| ≤ C(1 + ‖x‖²), with the limit row law "
        "μ_K. The bounds are two-sided: TP3 [X:40] prints them one-sided, the linear bound in ℓ¹ and the quadratic "
        "one as a sum of squares (9a#11); the sup norm changes only the constants. Every mode of "
        "`netsor_measurable_modes` holds for these tests: L^r convergence of the averages for every finite r ≥ 1, "
        "uniform single-row means, conditional L¹ and almost-sure convergence under any coupling and any B_n (TP3 "
        "states one fixed conditioning), and distinct rows jointly in law to iid μ_K rows. "
    ) + _SQUARE_PROGRAM,
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  (hφm : ∀ k, Measurable (φ k)) (K : ℕ) (hφ : ∀ k, ∃ C, ∀ u, |φ k u| ≤ C * (1 + ‖u‖)),
  ProgramsModes.RowModel.Modes.{u} (ProgramsModes.measurableRowModel mat tr σ hφm K)
    {f : (Fin K → ℝ) → ℝ | Measurable f ∧ ∃ C, ∀ x, |f x| ≤ C * (1 + ‖x‖ ^ 2)}
""",
)

NETSOR_PL_POLY_MODES = Claim(
    name="netsor_pl_poly_modes",
    used_by="No rule consumes this claim",
    statement=(
        "TP3's conjecture `conj:NetsorTMeanConvergence` [X:79-85] (mean convergence for every polynomially "
        "bounded test) for pseudo-Lipschitz nonlinearities: in square NETSOR⊤ (any transposes), every Borel test "
        "with |ψ(x)| ≤ A(1 + ‖x‖)^p has every mode of `netsor_measurable_modes`, with the limit row law μ_K "
        "(hφm follows from hφ and only fixes the model). The conjecture with Borel polynomially bounded "
        "nonlinearities remains open. "
    ) + _SQUARE_PROGRAM,
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  (hφm : ∀ k, Measurable (φ k)) (K : ℕ) (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p),
  ProgramsModes.RowModel.Modes.{u} (ProgramsModes.measurableRowModel mat tr σ hφm K)
    {f : (Fin K → ℝ) → ℝ | Measurable f ∧ Programs.Measurable.PolyBounded f}
""",
)

CLAIMS: tuple[Claim, ...] = (
    NETSOR_GENERAL_MODES,
    NETSOR_INITIAL_VECTORS_MODES,
    NETSOR_PLUS_MODES,
    VARDIM_MODES,
    VARDIM_MODES_REINDEX,
    VARDIM_MOMENTFREE_MODES,
    VARDIM_MOMENTFREE_MODES_REINDEX,
    NETSOR_MEASURABLE_MODES,
    NETSOR_MEASURABLE_QUAD_MODES,
    NETSOR_PL_POLY_MODES,
)

__all__ = claim_exports(globals())
