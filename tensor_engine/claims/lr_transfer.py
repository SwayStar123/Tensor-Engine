"""Learning-rate transfer across width for the executed μP tanh MLP: an unconditional instance.

Lean: statement generated into `formal/TensorEngine/Generated/LrTransfer.lean`; proof in
`formal/TensorEngine/Proofs/LrTransfer.lean` (the work is in `Proofs/LearningRateTransfer/Instance/`)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "LrTransfer"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.LearningRateTransfer.TrainTransfer",
                                 "TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep")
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
               "hit the target, and misses it by at least |η − η*|/1024 elsewhere on [1/2, 2] (so η* is the unique "
               "root); a measurable argmin selector of the executed loss exists; every argmin selector converges to η* "
               "in probability as the width grows. No hypothesis."),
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

TANH_ONE_STEP_LR_TRANSFER_ORDER_ONE = Claim(
    name="tanh_one_step_lr_transfer_order_one",
    used_by=("a one-step, single-input, target-1 instance (argmin of the post-step training loss over [1, 5], which "
             "contains the kernel prediction 1/K) of transfer across width of the base lr under the μP SGD "
             "parametrisation the engine derives for the executed tanh MLP: GenX's lr η·n on raw U, W, v is the "
             "engine's (n, 1, 1/n) on weights scaled (1, n^-1/2, 1/n), one shared base constant η (the "
             "identification is checked numerically by tests/test_learning_rate_transfer_instance.py, not in Lean)"),
    statement=("One squared-loss SGD step (target y = 1, input (1, 0)) of the executed Gaussian-initialised "
               "two-hidden-layer tanh MLP of `Programs.GenX`, base lr η on [1, 5]; the loss is the post-step squared "
               "loss on the training input, minimised over [1, 5]. The Tensor-Program limit output hits 1 at some η* "
               "in (3, 5), misses it by at least |η − η*|/1024 on [3, 5] and stays ≤ 19/20 on [1, 3], so η* is its "
               "unique root on [1, 5]. The limit output vanishes at η = 0 with slope K, so 1/K ∈ [1, 3/2] is the root "
               "of its linearisation (the kernel prediction), and η* − 1/K > 3/2. A measurable argmin selector of the "
               "executed loss on [1, 5] exists; every argmin selector converges to η* in probability as the width "
               "grows, and |η̂_n − η*| = O_P(n^(-1/3)) (an upper bound from a net argument; n^(-1/2) is not proved): "
               "limsup_n P*(n^(1/3)|η̂_n − η*| ≥ t) ≤ C/t³ for one non-explicit C, uniformly over selectors (P* is "
               "outer probability: selectors need not be measurable). No hypothesis (computer-assisted: an exact "
               "dyadic interval certificate checked by the kernel)."),
    terms=(),
    lean_identity="""
∃ ηStar ∈ Ioo (3 : ℝ) 5,
  LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
  (∀ η ∈ Icc (3 : ℝ) 5, (1 / 1024 : ℝ) * |η - ηStar| ≤
    |LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η - 1|) ∧
  (∀ η ∈ Icc (1 : ℝ) 3,
    LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η ≤ 19 / 20) ∧
  (∀ η ∈ Icc (1 : ℝ) 5,
    LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η = 1 →
      η = ηStar) ∧
  (LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 0 = 0 ∧
    HasDerivAt
      (fun η => LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η)
      LearningRateTransfer.Instance.K 0 ∧
    1 / LearningRateTransfer.Instance.K ∈ Icc (1 : ℝ) (3 / 2) ∧ 3 / 2 < ηStar - 1 / LearningRateTransfer.Instance.K) ∧
  (∃ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 1 + 1) n → ℝ) → ℝ, (∀ n, Measurable (eta n)) ∧ ∀ n Ws,
    LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh
      (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 1 n Ws) 1 5 (eta n Ws)) ∧
  (∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 1 + 1) n → ℝ) → ℝ,
    (∀ n Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh
      (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 1 n Ws) 1 5 (eta n Ws)) →
    ∀ δ > 0, Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK 1 + 1) n {Ws | δ ≤ |eta n Ws - ηStar|})
      atTop (𝓝 0)) ∧
  ∃ C : ℝ, ∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 1 + 1) n → ℝ) → ℝ,
    (∀ n Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh
      (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 1 n Ws) 1 5 (eta n Ws)) →
    ∀ t > 0, limsup (fun n => Programs.matsLaw (Programs.GenX.tK 1 + 1) n
      {Ws | t ≤ (n : ℝ) ^ ((1 : ℝ) / 3) * |eta n Ws - ηStar|}) atTop ≤ ENNReal.ofReal (C / t ^ 3)
""",
)

CLAIMS = (TANH_ONE_STEP_LR_TRANSFER, TANH_ONE_STEP_LR_TRANSFER_ORDER_ONE)
__all__ = claim_exports(globals())
