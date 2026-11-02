"""Learning-rate transfer across width for the executed μP tanh MLP: an unconditional instance.

Lean: statement generated into `formal/TensorEngine/Generated/LrTransfer.lean`; proof in
`formal/TensorEngine/Proofs/LrTransfer.lean` (the work is in `Proofs/LearningRateTransfer/Instance/`)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "LrTransfer"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.LearningRateTransfer.TrainTransfer",)
LEAN_OPENS: tuple[str, ...] = ("MeasureTheory", "Set", "Filter", "Topology")
# headline theorems of the claim-less stacks imported by the proof root (axiom-checked, counted in the map)
EXTRA_THEOREMS: tuple[str, ...] = (
    "LearningRateTransfer.executed_adaptive_limit", "Programs.GenX.tExec_lipschitzOn_compact",
    "Programs.GenX.tExec_exists_argmin", "LearningRateTransfer.SP.gaussian_sp_argmin_selection_contrast",
    "LearningRateTransfer.SP.gaussianMinArgmin_cvp_zero", "LearningRateTransfer.SP.gaussianArgmin_not_cvp_zero",
    "LearningRateTransfer.ZeroReadout.gaussian_any_argmin_rate",
    "LearningRateTransfer.ZeroReadout.gaussian_compact_argmin_rate",
    "LearningRateTransfer.ZeroReadout.gaussian_compact_argmin_fourth_root",
)

TANH_ONE_STEP_LR_TRANSFER = Claim(
    name="tanh_one_step_lr_transfer",
    used_by=("a one-step, single-input, target-1/512 instance (argmin over [1/2, 2]) of transfer across width of the "
             "μP SGD learning rates the engine derives for the executed tanh MLP: GenX's lr "
             "η·n on raw U, W, v is the engine's (n, 1, 1/n) on weights scaled (1, n^-1/2, 1/n), one shared base "
             "constant η (tests/test_learning_rate_transfer_instance.py checks the exponents and the executed step)"),
    statement=("One squared-loss SGD step (target y = 1/512, input (1, 0)) of the executed Gaussian-initialised "
               "two-hidden-layer tanh MLP of `Programs.GenX`, base lr η on [1/2, 2]; the loss is the post-step loss on "
               "the training input, minimised over [1/2, 2]. Some η* in (1/2, 2) makes the Tensor-Program limit output "
               "hit the target, and misses it by at least |η − η*|/1024 elsewhere on [1/2, 2] (so η* is the unique root); a measurable argmin selector of the "
               "executed loss exists; every argmin selector converges to η* in probability as the width grows. No "
               "hypothesis."),
    terms=(),
    lean_identity="""
∃ ηStar ∈ Ioo (1 / 2 : ℝ) 2,
  LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 ηStar
    = 1 / 512 ∧
  (∀ η ∈ Icc (1 / 2 : ℝ) 2, (1 / 1024 : ℝ) * |η - ηStar| ≤
    |LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 η
      - 1 / 512|) ∧
  (∀ η ∈ Icc (1 / 2 : ℝ) 2,
    LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 η
      = 1 / 512 → η = ηStar) ∧
  (∃ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 1 + 1) n → ℝ) → ℝ, (∀ n, Measurable (eta n)) ∧ ∀ n Ws,
    LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh
      (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 (1 / 512) n Ws) (1 / 2) 2 (eta n Ws)) ∧
  ∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 1 + 1) n → ℝ) → ℝ,
    (∀ n Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh
      (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1 / 512) 1 1 (1 / 512) n Ws) (1 / 2) 2 (eta n Ws)) →
    ∀ δ > 0, Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK 1 + 1) n {Ws | δ ≤ |eta n Ws - ηStar|})
      atTop (𝓝 0)
""",
)

CLAIMS = (TANH_ONE_STEP_LR_TRANSFER,)
__all__ = claim_exports(globals())
