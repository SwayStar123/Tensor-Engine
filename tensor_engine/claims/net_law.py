"""Exact network facts needed to transfer program-array limits to iid network weights."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "NetLaw"
LEAN_IMPORTS = ("TensorEngine.Proofs.NetLaw.Defs",)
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

NETWORK_UNUSED_INPUT_COLUMN_RUN = Claim(
    name="network_unused_input_column_run",
    used_by=("integrating the independent second input column out of the pending iid-network-law transfer at any "
             "finite SGD horizon"),
    statement=("Exact at every width and every finite number of executed SGD steps on x0 = (1, 0). Replacing the "
               "second column of U by an arbitrary vector leaves W, v, and the first column of U identical along "
               "the entire run, preserves the replacement vector in U's second column, and leaves the output "
               "identical. No regularity hypotheses are required. This is nondegenerate because U's first column, "
               "W, v, the replacement column, and the step count are arbitrary. It proves the deterministic "
               "free-column transfer; the full network-law result still requires the measure-preserving joint "
               "pushforward for the program's first two G-vars and hidden matrix."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ) (t : ℕ),
  let a := Programs.GenX.sgdRun act dact dl η (U, W, v) t
  let b := Programs.GenX.sgdRun act dact dl η (Programs.GenX.replaceSecond U z, W, v) t
  b.2 = a.2 ∧ b.1 = Programs.GenX.replaceSecond a.1 z ∧
    Programs.GenX.netOut act b.2.1 b.1 b.2.2 ![1, 0]
      = Programs.GenX.netOut act a.2.1 a.1 a.2.2 ![1, 0]
""",
)

CLAIMS: tuple[Claim, ...] = (NETWORK_UNUSED_INPUT_COLUMN, NETWORK_UNUSED_INPUT_COLUMN_RUN)

__all__ = claim_exports(globals())
