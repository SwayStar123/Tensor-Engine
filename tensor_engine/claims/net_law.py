"""Exact network facts needed to transfer program-array limits to iid network weights."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "NetLaw"
LEAN_IMPORTS = ("TensorEngine.Proofs.Programs.General.X.MlpDefs",)
EXTRA_THEOREMS: tuple[str, ...] = ()

NETWORK_UNUSED_INPUT_COLUMN = Claim(
    name="network_unused_input_column",
    used_by=("the pending pushforward from the Tensor Program array law to the full iid network law; it permits "
             "the independently Gaussian second column of U to be integrated out"),
    statement=("Exact at every width and for arbitrary activation, derivative, loss derivative, learning rate, and "
               "weights. On the training input x0 = (1, 0), the first-layer gradient in U's second column is zero, "
               "one executed SGD step leaves that column unchanged, and replacing only that column leaves the "
               "network output unchanged. This proves the deterministic unused-column part of the network-law "
               "transfer. It is nondegenerate: every other entry of U, W, and v is arbitrary. The remaining "
               "network-law theorem requires the unproved measure-preserving pushforward identifying the program's "
               "Gaussian row sums and hidden matrix with their product Gaussian law."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (z : Fin n → ℝ),
  (∀ i, Programs.GenX.netGradU act dact dl W U v ![1, 0] i 1 = 0) ∧
  (∀ i, Programs.GenX.netStepU act dact dl η W U v ![1, 0] i 1 = U i 1) ∧
  Programs.GenX.netOut act W (fun i j => if j = 1 then z i else U i j) v ![1, 0]
    = Programs.GenX.netOut act W U v ![1, 0]
""",
)

CLAIMS: tuple[Claim, ...] = (NETWORK_UNUSED_INPUT_COLUMN,)

__all__ = claim_exports(globals())
