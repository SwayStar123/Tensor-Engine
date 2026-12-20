"""One weighted second-moment transfer for a value, a gradient and a finite change."""
from ..assumptions import CHART_LAW
from .core import Bounds, Claim, F, claim_exports

AREA = "Chart"
EXTRA_THEOREMS = ()
LEAN_IMPORTS = ("TensorEngine.Proofs.Core.Chart", "Mathlib.MeasureTheory.Integral.Bochner.Set")
LEAN_OPENS = ("MeasureTheory", "TensorEngine.Core.Chart")

CHART_TRANSFER = Claim(
    name="chart_transfer",
    used_by="scalar regions: value, change and pullback",
    statement=("P494: push the law weighted by the squared normalized multiplier onto the scalar argument. "
               "Given its moment and mass on a supported annulus, the computed chart gives mean square "
               "within constant factors of t^(2 degree). At unit scale use positive limiting second moment "
               "and convergence instead. The change reads a premised signed secant comparison, not a "
               "derivative inferred from a value envelope."),
    uniform_role="factor+profile",
    bounds=Bounds.EXACT,
    rests=(CHART_LAW,),
    terms=((("factor", F(1)), ("profile", F(1))),),
    lean_identity="""
∀ (code : List Code) (s : Rat) (r : Reply), compute code s = some r →
  ∃ f, eval reals code = some f ∧ r.value = s * r.witness.degree ∧
  ∀ ε A M p : ℝ, 0 < ε → 0 < A → 0 < M → 0 < p →
  ∃ T l u : ℝ, 0 < T ∧ 0 < l ∧ 0 < u ∧
  ∀ (t : ℝ), 0 < t → (if 0 < s then T ≤ t else t ≤ T) →
  ∀ (μ : Measure ℝ) [IsFiniteMeasure μ] (E : Set ℝ), MeasurableSet E → p ≤ μ.real E →
    (∀ x ∈ E, ∃ b z, r.witness.support b ∧ ε ≤ z ∧ z ≤ A ∧ x = side b z) →
    Integrable (fun x => scale (max 1 |x|) r.witness.growth ^ 2) μ →
    (∫ x, scale (max 1 |x|) r.witness.growth ^ 2 ∂μ) ≤ M →
    AEStronglyMeasurable (fun x => f (t*x) ^ 2) μ →
    Integrable (fun x => f (t*x) ^ 2) μ ∧
    l * scale t r.witness.degree ^ 2 ≤ ∫ x, f (t*x) ^ 2 ∂μ ∧
    (∫ x, f (t*x) ^ 2 ∂μ) ≤ u * scale t r.witness.degree ^ 2
""",
    lean_scaling="""
∀ (N a s : ℝ) (d : Rat), 0 < N →
  (N ^ a * scale (N ^ s) d) ^ 2 = (N ^ ({c0_factor} * a + {c0_profile} * (s * (d : ℝ)))) ^ 2
""",
    facts={"unit": """
∀ (f : ℝ → ℝ) (ν : Measure ℝ) (μ : ℕ → Measure ℝ),
  Integrable (fun x => f x ^ 2) ν → (∀ n, Integrable (fun x => f x ^ 2) (μ n)) →
  0 < (∫ x, f x ^ 2 ∂ν) →
  Filter.Tendsto (fun n => ∫ x, f x ^ 2 ∂μ n) Filter.atTop (nhds (∫ x, f x ^ 2 ∂ν)) →
  ∃ l u : ℝ, 0 < l ∧ 0 < u ∧ ∀ᶠ n in Filter.atTop,
    l ≤ (∫ x, f x ^ 2 ∂μ n) ∧ (∫ x, f x ^ 2 ∂μ n) ≤ u
"""},
)

CLAIMS = (CHART_TRANSFER,)
ATTAINS_ENTRIES = {
    ("pointwise", direction, CHART_TRANSFER.name, 0, prefix + CHART_TRANSFER.uniform_role):
        f"exact: given {CHART_LAW.name}"
    for direction, prefix in (("forward", ""), ("delta", ""), ("backward", "in0: "))
}
__all__ = claim_exports(globals())
