"""Finite-dimensional algebra for a prescribed sign update of a zero matrix."""
from .core import Claim

AREA = "LoraLimit"
LEAN_IMPORTS = ("TensorEngine.Proofs.LoraLimit.Core",)
EXTRA_THEOREMS = ()

FIXED_RANK_ZERO_INIT = Claim(
    name="fixed_rank_zero_init",
    used_by="validation of the finite prescribed-update identity in `tests/test_claims_lora_limit.py`",
    statement=("For a prescribed first sign update, B₁u = −η sign(g) Σ|u|, including zero coordinates of g. "
               "B₀ = 0 blocks the upstream gradient."),
    terms=(),
    lean_identity="""
(∀ {r m : ℕ} (η : ℝ) (u : Fin r → ℝ) (g : Fin m → ℝ),
    (∀ i, LoraLimit.out (LoraLimit.signStep η u g) u i = -η * Real.sign (g i) * ∑ k, |u k|) ∧
    LoraLimit.upstreamGrad (r := r) (fun (_ : Fin m) (_ : Fin r) => (0 : ℝ)) g = fun (_ : Fin r) => 0)
""",
)

CLAIMS = (FIXED_RANK_ZERO_INIT,)
