"""Finite-dimensional algebra for a prescribed sign update of a zero matrix."""
from fractions import Fraction

from .core import Claim

AREA = "LoraLimit"
LEAN_IMPORTS = ("TensorEngine.Proofs.LoraLimit.Core",)
MATHLIB_IMPORT = "TensorEngine.MathSubset"
EXTRA_THEOREMS = ()

FIXED_RANK_ZERO_INIT = Claim(
    name="fixed_rank_zero_init",
    used_by="`provenance.first_steps` and `provenance.prescribed_sign_step_output`",
    statement=("For a prescribed first sign update, B₁u = −η sign(g) Σ|u|, including zero coordinates of g. "
               "B₀ = 0 blocks the upstream gradient."),
    terms=(),
    constants=(("first_step", Fraction(1)), ("blocked_step", Fraction(2)), ("sign", Fraction(-1))),
    lean_identity="""
(∀ {r m : ℕ} (η : ℝ) (u : Fin r → ℝ) (g : Fin m → ℝ),
    (∀ i, LoraLimit.out (LoraLimit.signStep η u g) u i = -η * Real.sign (g i) * ∑ k, |u k|) ∧
    LoraLimit.upstreamGrad (r := r) (fun (_ : Fin m) (_ : Fin r) => (0 : ℝ)) g = fun (_ : Fin r) => 0) ∧
    {k_first_step} = 1 ∧ {k_blocked_step} = 2 ∧ {k_sign} = -1
""",
)

CLAIMS = (FIXED_RANK_ZERO_INIT,)
