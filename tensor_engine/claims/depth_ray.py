"""Joint width-depth limit along the depth ray (task 45): the engine's depth exponents and what the limit proofs build on.

Lean: statements generated into `formal/TensorEngine/Generated/DepthRay.lean`; proofs in `Proofs/DepthRay.lean` (one
`<claim>_identity_holds` per claim, each applying a module theorem of `Proofs/DepthRay/`)."""
from __future__ import annotations

from fractions import Fraction

from .core import Claim, claim_exports

AREA = "DepthRay"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Pow.Real",)
LEAN_OPENS: tuple[str, ...] = ()

DEPTH_RAY_SGD_EXPONENTS = Claim(
    name="depth_ray_sgd_exponents",
    used_by="derive_for(prenorm_mlp_stack, SGD): the residual factor's and the hidden matrices' SGD lr depth exponents",
    statement=("With residual factor c = c0 L^-alpha and hidden-matrix SGD lr eta_W = eta0 L^(2 alpha - 1), the "
               "depth-invariant c^2 eta_W L = c0^2 eta0 holds at alpha = 1 (exponents -1, 1) and alpha = 1/2 "
               "(exponents -1/2, 0); at alpha = 1, |c| L = |c0|, and at alpha = 1/2, c^2 L = c0^2."),
    terms=(),
    constants=(("res_one", Fraction(-1)), ("lr_one", Fraction(1)),
               ("res_half", Fraction(-1, 2)), ("lr_half", Fraction(0))),
    lean_identity="""
∀ (L c0 η0 : ℝ), 0 < L →
  (c0 * L ^ {k_res_one}) ^ 2 * (η0 * L ^ {k_lr_one}) * L = c0 ^ 2 * η0 ∧
  |c0 * L ^ {k_res_one}| * L = |c0| ∧
  (c0 * L ^ {k_res_half}) ^ 2 * (η0 * L ^ {k_lr_half}) * L = c0 ^ 2 * η0 ∧
  (c0 * L ^ {k_res_half}) ^ 2 * L = c0 ^ 2
""",
)

CLAIMS = (DEPTH_RAY_SGD_EXPONENTS,)
EXTRA_THEOREMS: tuple[str, ...] = ()

__all__ = claim_exports(globals())
