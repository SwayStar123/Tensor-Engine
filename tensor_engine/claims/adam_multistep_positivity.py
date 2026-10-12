"""Exact ReLU dead-row invariant for the executed shallow Adam row program."""
from __future__ import annotations

from .core import Claim

AREA = "AdamMultistepPositivity"
LEAN_IMPORTS = ("TensorEngine.Proofs.Programs.Training.Defs", "TensorEngine.OpsReal.Elementwise")
EXTRA_THEOREMS: tuple[str, ...] = ()

ADAM_RELU_DEAD_ROW = Claim(
    name="adam_relu_dead_row",
    used_by=("the ReLU part of the B = 1 multistep Adam positivity argument: a positive-mass Gaussian half-space "
             "provides rows whose feature is exactly fixed, so any moving rows cannot be hidden by an "
             "almost-everywhere common translation"),
    statement=("Executed row-program statement, not a finite-width or limit theorem. For B = 1 with the same "
               "nonzero input at every step, ReLU and torch's derivative relu'(z) = 1[z > 0], a row whose initial "
               "preactivation is nonpositive remains exactly equal to its initial AdamRow state at every finite "
               "time. This holds for every loss-gradient history and all Adam scalars, including histories with "
               "zeros or sign changes. It is tied directly to Programs.Training.rsA, the row recursion identified "
               "with every row of Programs.Training.trajA by training_adam_t_steps_executed. A nondegenerate "
               "centered Gaussian preactivation gives the hypothesis probability 1/2, but that measure fact is "
               "not part of this algebraic claim. This invariant alone does not prove that another positive-mass "
               "set moves; the every-t positivity theorem remains open."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (η ε β₁ β₂ : ℝ) (ξ : Fin d → ℝ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ),
  Programs.Training.hu (Fin.init r) ξ ≤ 0 → ∀ t,
    Programs.Training.rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 (fun _ => ξ) t θ r =
      Programs.Training.rsA Ops.relu (Ops.reluVjp 1) η ε β₁ β₂ 1 (fun _ => ξ) 0 θ r
""",
)

CLAIMS = (ADAM_RELU_DEAD_ROW,)

__all__ = ["ADAM_RELU_DEAD_ROW"]
