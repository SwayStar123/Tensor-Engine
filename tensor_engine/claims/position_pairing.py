"""First-step tested-use pairing for a linear weight used at several positions.

The deterministic claims replace the rank-one reading by the actual gradient
``G = sum_k delta_k x_k^T``.  They are coefficient foundations, not yet routed
into the certificate generator.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "PositionPairing"
LEAN_IMPORTS = (
    "Mathlib.Algebra.BigOperators.Ring.Finset",
    "TensorEngine.Proofs.AdamPositions.General",
)

_USE = ("first-step coefficient of a linear op whose gradient sums over K positions, tested at its own "
        "inputs averaged over positions; not routed into coefficient certificates in this round")

POSITION_BLOCK_PAIRING = Claim(
    name="position_block_pairing",
    used_by=_USE,
    statement=("For the first damped-Adam direction of the genuine multi-position gradient, the squared aggregate "
               "gradient pairing is bounded by backward-signal energy times the sum of squared actions. This is "
               "deterministic and makes no rank-one, architecture, or distributional assumption."),
    terms=(),
    lean_identity="""
∀ (m n K : ℕ) (δ : Fin K → Fin m → ℝ) (x : Fin K → Fin n → ℝ) (ε : ℝ), 0 ≤ ε →
  ∀ (G U : Fin m → Fin n → ℝ),
  (∀ i r, G i r = ∑ k, δ k i * x k r) →
  (∀ i r, U i r = G i r / (|G i r| + ε)) →
  0 ≤ (∑ i, ∑ r, |G i r|) - m * n * ε →
  ((∑ i, ∑ r, |G i r|) - m * n * ε) ^ 2 ≤
    (∑ k, ∑ i, δ k i ^ 2) * ∑ k, ∑ i, (∑ r, U i r * x k r) ^ 2
""",
)

POSITION_BLOCK_PAIRING_NNZ = Claim(
    name="position_block_pairing_nnz",
    used_by=_USE,
    statement=("The sharper deterministic form charges epsilon only for nonzero entries of the summed gradient. "
               "Its m*n corollary is `position_block_pairing`."),
    terms=(),
    lean_identity="""
∀ (m n K : ℕ) (δ : Fin K → Fin m → ℝ) (x : Fin K → Fin n → ℝ) (ε : ℝ), 0 ≤ ε →
  ∀ (G U : Fin m → Fin n → ℝ),
  (∀ i r, G i r = ∑ k, δ k i * x k r) →
  (∀ i r, U i r = G i r / (|G i r| + ε)) →
  0 ≤ (∑ i, ∑ r, |G i r|) - (∑ i, ∑ r, if G i r = 0 then (0 : ℝ) else 1) * ε →
  ((∑ i, ∑ r, |G i r|) - (∑ i, ∑ r, if G i r = 0 then (0 : ℝ) else 1) * ε) ^ 2 ≤
    (∑ k, ∑ i, δ k i ^ 2) * ∑ k, ∑ i, (∑ r, U i r * x k r) ^ 2
""",
)

CLAIMS = (POSITION_BLOCK_PAIRING, POSITION_BLOCK_PAIRING_NNZ)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
