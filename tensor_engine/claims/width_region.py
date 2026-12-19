"""The width region of the two-use program: where every polynomial test tracks its moving centre."""
from .core import Claim, claim_exports

AREA = "WidthRegion"
LEAN_IMPORTS = ("TensorEngine.Proofs.WidthRegion.Region", "TensorEngine.Proofs.WidthRegion.Uniform")
LEAN_OPENS = ("Filter", "Topology")

TWO_USE_WIDTH_REGION = Claim(
    name="two_use_width_region",
    used_by="Validates the Convention II moving-centre limit's width region (Complete(d)P-style ratio schedules)",
    statement=(
        "Two-use program g = A 1 / sqrt(b), y = A^T h(g) / sqrt(a) on an a x b iid standard Gaussian matrix, "
        "gamma = sqrt(a/b), nu = min(a, b) -> infinity. For all Borel polynomially bounded h, f, v: the shipped "
        "program evaluator's class-a and class-b terminal averages of f and v (`Program.average`) track the "
        "Convention II limits (`realLimit`, Stein factor sqrt(a/b) on the transpose's (a -> b) edge) at every "
        "polynomial rate iff in probability iff log(1 + gamma) = o(log nu). The uniform form: miss probabilities "
        "are O(nu^-t) for every t, class b once nu >= N0 and (1 + gamma)^m <= nu, for some m, N0 depending on "
        "h, v, eps, t. NOT covered: a non-unit constant first input, scalar feedback."
    ),
    terms=(),
    lean_identity="""
(∀ {a b : ℕ → ℕ} (hr_at_least_one_term : ∀ j, 0 < a j) (hr_column_width : ∀ j, 0 < b j),
  Tendsto (fun j => min (a j) (b j)) atTop atTop →
  List.TFAE [WidthRegion.TwoUseFast a b hr_at_least_one_term hr_column_width,
    WidthRegion.TwoUseProb a b hr_at_least_one_term hr_column_width,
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
