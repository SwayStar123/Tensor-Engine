"""TP3's VarDim modes beyond proportional schedules (G9; P444 T1(c), T2)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "VardimModes"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.ProgramsModes.BoxModes",
    "TensorEngine.Proofs.ProgramsModes.CouplingEquiv",
    "TensorEngine.Proofs.VardimRate.SharedWitness",
)
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")
LEAN_UNIVERSES = ("u",)
EXTRA_THEOREMS: tuple[str, ...] = ()

VARDIM_RATIO_MODES = Claim(
    name="vardim_ratio_modes",
    used_by="No rule consumes this claim",
    statement=(
        "`vardim_modes` beyond proportional widths: on every schedule with n_c(m)/w_m → ρ_c > 0 and w_m → ∞ (any "
        "real normaliser, not necessarily monotone), for jointly PL moment feedback with transposes and no rank "
        "hypothesis, class rows with broadcast moments are exchangeable, PL averages converge to the limit at ρ in "
        "every real L^r, r ≥ 1, single-row means converge uniformly in the row, conditional means given any B_m "
        "converge in L¹ under any coupling, and distinct rows converge jointly in law to iid limit rows uniformly "
        "over the selected indices (P444 Thm 2.1, from `vardim_feedback_balanced_rate` and "
        "`uniform_moments_feedback`). No almost-sure clause."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {S : VardimReal.Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
  (P : VardimReal.FeedbackPLProgram S T L p) [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} {w : ℕ → ℝ}
  (hρ : ∀ a, 0 < ρ a) (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / w m) atTop (𝓝 (ρ a)))
  (hw : Tendsto w atTop atTop) (c : C),
  ProgramsModes.RowModel.MeanModes.{u} (ProgramsModes.classRowModel S T c ρ n)
""",
)

VARDIM_RATIO_MODES_AS = Claim(
    name="vardim_ratio_modes_as",
    used_by="No rule consumes this claim",
    statement=(
        "`vardim_ratio_modes` with the almost-sure clause when Σ_m w_m^(-s) < ∞ for some s: conditional means "
        "of PL class averages given any sequence of sub-σ-algebras B_m converge almost surely to the limit at ρ "
        "under any coupling (P444 Thm 2.1(6): (G1) at order 2s bounds each tail's square root by w_m^(-s))."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] {S : VardimReal.Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
  (P : VardimReal.FeedbackPLProgram S T L p) [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} {w : ℕ → ℝ}
  (hρ : ∀ a, 0 < ρ a) (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / w m) atTop (𝓝 (ρ a))) (c : C) {s : ℕ}
  (hs : (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ⊤),
  ProgramsModes.RowModel.Modes.{u} (ProgramsModes.classRowModel S T c ρ n)
""",
)

VARDIM_BOX_MODES = Claim(
    name="vardim_box_modes",
    used_by="No rule consumes this claim",
    statement=(
        "TP3's modes uniformly over a balanced box (all class widths in [ν, Rν]) as ν = min n → ∞, each profile "
        "centred at `classRowLimit` at its own ratios n/min n, for jointly PL moment feedback with transposes, "
        "rank-free: exchangeable class rows at every profile; PL averages in every real L^r, r ≥ 1; single-row "
        "means uniformly in the row; conditional means in L¹ under every coupling and every family of "
        "sub-σ-algebras; joint laws of r distinct rows against the iid limit rows at the profile's ratios, "
        "uniformly over injections. With one draw per box profile, conditional means converge almost surely, "
        "uniformly in the minimum width, under every coupling and every family of sub-σ-algebras "
        "(P444 Thm 2.2)."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] [Nonempty C] {S : VardimReal.Spec C} {T : ℕ} {L : ℝ} {p : ℕ}
  (P : VardimReal.FeedbackPLProgram S T L p) (c : C) (R : ℝ),
  ProgramsModes.BoxModes.{u} S T c R ∧ ProgramsModes.BoxConditionalAS.{u} S T c R
""",
)

EVERY_COUPLING_EQUIVALENCE = Claim(
    name="every_coupling_equivalence",
    used_by="No rule consumes this claim",
    statement=(
        "For fixed marginals μ_m, measurable X_m and moving centres ℓ_m, three conditions are equivalent: "
        "X_m − ℓ_m → 0 almost surely under every coupling, under the independent product coupling "
        "(`Measure.infinitePi`), and complete convergence Σ_m μ_m(|X_m − ℓ_m| ≥ ε) < ∞ for every ε > 0 (P444 "
        "T1(c), first and second Borel–Cantelli). So a.s. convergence for every coupling is complete convergence."
    ),
    terms=(),
    lean_identity="""
∀ {A : ℕ → Type u} [∀ m, MeasurableSpace (A m)] (μ : ∀ m, Measure (A m)) [∀ m, IsProbabilityMeasure (μ m)]
  {X : ∀ m, A m → ℝ}, (∀ m, Measurable (X m)) → ∀ ℓ : ℕ → ℝ,
  (ProgramsModes.EveryCouplingAS μ X ℓ ↔
    ∀ᵐ ω ∂Measure.infinitePi μ, Tendsto (fun m => X m (ω m) - ℓ m) atTop (𝓝 0)) ∧
  (ProgramsModes.EveryCouplingAS μ X ℓ ↔ ∀ ε > 0, ∑' m, μ m {a | ε ≤ |X m a - ℓ m|} ≠ ⊤)
""",
)

VARDIM_SHARED_ADVERSARIAL_FIELDS = Claim(
    name="vardim_shared_adversarial_fields",
    used_by="No rule consumes this claim",
    statement=(
        "Conditional a.s. convergence for every B_m needs more than a.s. convergence: for the two-layer witness "
        "of `vardim_shared_vs_product` on P72's shared-innovation coupling, whose minimum width ⌊log(k + 3)⌋ "
        "defeats complete convergence, the class average is integrable and converges a.s. to its limit 1/2, "
        "yet sub-σ-algebras generated by one set each keep its conditional means a fixed δ > 0 from 1/2 "
        "infinitely often, almost surely (P444 Prop T2.CE, B's typewriter sets cut from one Gaussian innovation)."
    ),
    terms=(),
    lean_identity="""
(∀ k, Integrable (VardimRate.slowMinShared (VardimRate.slowMinProfile k))
    (VardimReal.Forward.sharedLaw (VardimRate.slowMinInputs.d + 2))) ∧
  (∀ᵐ E ∂VardimReal.Forward.sharedLaw (VardimRate.slowMinInputs.d + 2),
    Tendsto (fun k => VardimRate.slowMinShared (VardimRate.slowMinProfile k) E) atTop (𝓝 (1 / 2))) ∧
  ∃ δ > (0 : ℝ), ∃ D : ℕ → Set (ℕ → Fin (VardimRate.slowMinInputs.d + 2) → ℝ), (∀ k, MeasurableSet (D k)) ∧
    ∀ᵐ E ∂VardimReal.Forward.sharedLaw (VardimRate.slowMinInputs.d + 2), ∃ᶠ k in atTop,
      δ ≤ |condExp (MeasurableSpace.generateFrom {D k})
        (VardimReal.Forward.sharedLaw (VardimRate.slowMinInputs.d + 2))
        (VardimRate.slowMinShared (VardimRate.slowMinProfile k)) E - 1 / 2|
""",
)

CLAIMS: tuple[Claim, ...] = (
    VARDIM_RATIO_MODES,
    VARDIM_RATIO_MODES_AS,
    VARDIM_BOX_MODES,
    EVERY_COUPLING_EQUIVALENCE,
    VARDIM_SHARED_ADVERSARIAL_FIELDS,
)

__all__ = claim_exports(globals())
