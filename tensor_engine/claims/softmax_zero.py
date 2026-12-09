"""Structural zeros of a softmax read's logit gradient (P448 T1b D1): equal logits fix the weights, equal values fix the
read, and a depth read whose keys are all equal has an exactly zero query gradient.

Lean: statements generated into `formal/TensorEngine/Generated/SoftmaxZero.lean`; proofs in
`formal/TensorEngine/Proofs/SoftmaxZero.lean`."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "SoftmaxZero"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.Calculus.FDeriv.Const", "TensorEngine.Ops.ConvexRead",
                                 "TensorEngine.OpsReal")
EXTRA_THEOREMS: tuple[str, ...] = ()

SOFTMAX_READ_STRUCTURAL_ZERO = Claim(
    name="softmax_read_structural_zero",
    bounds=Bounds.EXACT,
    used_by=("DepthRead.positions_law (one source: a zero gradient, no update) and DepthRead.backward_zero (every "
             "source zero: a zero query gradient, a case of equal keys)"),
    statement=("On the executed softmax read (`Ops.softmaxRow`, `Ops.attend`): logits all equal give the same "
               "weights whatever their value, and values all equal to h give the read h whatever the logits (at "
               "least one slot). On the executed depth read (`Ops.depthRead`, keys `Ops.rmsnorm eps` of the sources) "
               "whose keys are all equal (one source, or all sources equal, are cases) the read does not depend on "
               "the query w, so the query's gradient of any linear readout is exactly zero, at every width and step "
               "(T1b D1: dw = sum_s dl_s k_s with sum_s dl_s = 0). Attention's analogue: a row whose visible keys "
               "are one tensor has a zero query gradient."),
    terms=(),
    lean_identity="""
(∀ (n : ℕ) (z z' : Fin n → ℝ), (∀ s s', z s = z s') → (∀ s s', z' s = z' s') →
  Ops.softmaxRow z = Ops.softmaxRow z') ∧
(∀ (n : ℕ) (z v : Fin n → ℝ) (h : ℝ), 0 < n → (∀ s, v s = h) → Ops.attend (Ops.softmaxRow z) v = h) ∧
∀ (S P F : ℕ) (eps : ℝ) (stack : Fin S → Fin F → ℝ) (part : Fin P → Fin F → ℝ),
  (∀ s s' : Fin (S + P), Ops.rmsnorm eps (Ops.depthSources stack part s) =
    Ops.rmsnorm eps (Ops.depthSources stack part s')) →
  (∀ w w' : Fin F → ℝ, Ops.depthRead eps stack part w = Ops.depthRead eps stack part w') ∧
  ∀ g w : Fin F → ℝ, fderiv ℝ (fun w' => ∑ f, g f * Ops.depthRead eps stack part w' f) w = 0
""",
)

CLAIMS = (SOFTMAX_READ_STRUCTURAL_ZERO,)

__all__ = claim_exports(globals())
