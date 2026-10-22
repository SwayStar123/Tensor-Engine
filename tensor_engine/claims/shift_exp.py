"""Taylor hypotheses for shifts through the executed smooth activations."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ShiftExp"
LEAN_IMPORTS = ("TensorEngine.Proofs.Coefficients",)

SHIFT_ACTIVATION_LIPSCHITZ = Claim(
    name="shift_activation_lipschitz",
    used_by="coefficient certificates: the executed activation satisfies the hypotheses of smooth_shift_lower",
    statement=("For tanh, sigmoid, SiLU, and exact GELU as executed by Ops, the VJP at one is the derivative and is "
               "respectively 4/5-, 1/10-, 1/2-, and 4/5-Lipschitz. Thus the pointwise SGD and Adam Taylor shift "
               "lemmas apply to the executed functions. Exact, deterministic, and non-vacuous (all four functions "
               "are defined on every real input)."),
    terms=(),
    lean_identity="""
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.tanhAct y) (Ops.tanhVjp 1 x) x) ∧
  (∀ x y : ℝ, |Ops.tanhVjp 1 x - Ops.tanhVjp 1 y| ≤ (4 / 5 : ℝ) * |x - y|)) ∧
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.sigmoid y) (Ops.sigmoidVjp 1 x) x) ∧
  (∀ x y : ℝ, |Ops.sigmoidVjp 1 x - Ops.sigmoidVjp 1 y| ≤ (1 / 10 : ℝ) * |x - y|)) ∧
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.silu y) (Ops.siluVjp 1 x) x) ∧
  (∀ x y : ℝ, |Ops.siluVjp 1 x - Ops.siluVjp 1 y| ≤ (1 / 2 : ℝ) * |x - y|)) ∧
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.gelu y) (Ops.geluVjp 1 x) x) ∧
  (∀ x y : ℝ, |Ops.geluVjp 1 x - Ops.geluVjp 1 y| ≤ (4 / 5 : ℝ) * |x - y|))
""",
)

CLAIMS = (SHIFT_ACTIVATION_LIPSCHITZ,)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
