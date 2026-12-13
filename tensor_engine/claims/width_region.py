"""The width region of the two-use program: where every polynomial test tracks its moving centre."""
from .core import Claim, claim_exports

AREA = "WidthRegion"
LEAN_IMPORTS = ("TensorEngine.Proofs.WidthRegion.Rates",)
LEAN_OPENS = ("Filter", "Topology")

TWO_USE_WIDTH_REGION = Claim(
    name="two_use_width_region",
    used_by="Validation of the subpower width region of the moving-centre limit; no rule consumes this claim",
    statement=(
        "The two-use program g = A 1 / sqrt(b), y = A^T h(g) / sqrt(a) on an a x b iid standard Gaussian matrix "
        "(a = n_out(g) rows, b = n_out(y) columns), gamma = sqrt(a/b), nu = min(a, b) -> infinity. Every Borel "
        "polynomially bounded h, class-a test f and class-b test v track their moving centres iff log(1 + gamma) = "
        "o(log nu). The centre of class a is E f(G); the centre of class b is E v(gamma E[Z h(Z)] + sqrt(E h(Z)^2) G). "
        "Three equivalent conditions: (1) for every s and eps > 0 the miss probability P(|average - centre| >= eps) "
        "is O(nu^-s); (2) it tends to 0; (3) log(1 + gamma)/log nu -> 0. Sufficiency uses the exact conditional "
        "law of y given g (a fresh iid z, y = gamma D(g) 1 + sqrt(V(g)) (z - mean z)), iid averages at every "
        "moment order, the sqrt(b) domination of the first b - 1 centred coordinates by iid ones, and Gaussian "
        "mean-shift and scale estimates for Borel tests; necessity uses h = sign and the monomials v = x^d."
    ),
    terms=(),
    lean_identity="""
∀ {a b : ℕ → ℕ}, (∀ j, 0 < a j) → (∀ j, 0 < b j) →
  Tendsto (fun j => min (a j) (b j)) atTop atTop →
  List.TFAE [WidthRegion.TwoUseFast a b, WidthRegion.TwoUseProb a b,
    Tendsto (fun j => Real.log (1 + √((a j : ℝ) / b j)) / Real.log (min (a j) (b j) : ℕ)) atTop (𝓝 0)]
""",
)

CLAIMS = (TWO_USE_WIDTH_REGION,)
EXTRA_THEOREMS = (
    "WidthRegion.two_use_law", "WidthRegion.width_necessity", "WidthRegion.classA_fast",
    "WidthRegion.classB_fast",
)

__all__ = claim_exports(globals())
