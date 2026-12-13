"""The width region of the two-use program: where every polynomial test tracks its moving centre."""
from .core import Claim, claim_exports

AREA = "WidthRegion"
LEAN_IMPORTS = ("TensorEngine.Proofs.WidthRegion.Uniform",)
LEAN_OPENS = ("Filter", "Topology")

TWO_USE_WIDTH_REGION = Claim(
    name="two_use_width_region",
    used_by="Validates the Convention II moving-centre limit's width region (Complete(d)P-style ratio schedules)",
    statement=(
        "Two-use program g = A 1 / sqrt(b), y = A^T h(g) / sqrt(a) on an a x b iid standard Gaussian matrix, "
        "gamma = sqrt(a/b), nu = min(a, b) -> infinity. For all Borel polynomially bounded h, f, v: the class-a "
        "average of f and the class-b average of v track their moving centres at every polynomial rate iff in "
        "probability iff log(1 + gamma) = o(log nu). The uniform form: miss probabilities are O(nu^-t) for every "
        "t, class b once (1 + gamma)^m <= nu. NOT covered: a non-unit constant first input, scalar feedback."
    ),
    terms=(),
    lean_identity="""
(∀ {a b : ℕ → ℕ}, (∀ j, 0 < a j) → (∀ j, 0 < b j) →
  Tendsto (fun j => min (a j) (b j)) atTop atTop →
  List.TFAE [WidthRegion.TwoUseFast a b, WidthRegion.TwoUseProb a b,
    Tendsto (fun j => Real.log (1 + √((a j : ℝ) / b j)) / Real.log (min (a j) (b j) : ℕ)) atTop (𝓝 0)]) ∧
WidthRegion.TwoUseUniform
""",
)

CLAIMS = (TWO_USE_WIDTH_REGION,)
EXTRA_THEOREMS = (
    "WidthRegion.two_use_law", "WidthRegion.width_necessity", "WidthRegion.classA_fast",
    "WidthRegion.classB_fast",
)

__all__ = claim_exports(globals())
