"""Learning-rate transfer across width for the executed tanh MLP: a μP instance and the SP contrast.

Lean: statement generated into `formal/TensorEngine/Generated/LrTransfer.lean`; proof in
`formal/TensorEngine/Proofs/LrTransfer.lean` (the work is in `Proofs/LearningRateTransfer/Instance/`)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "LrTransfer"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.LearningRateTransfer.TrainTransfer",
                                 "TensorEngine.Proofs.LearningRateTransfer.SPTanh.Rate")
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

_SP_USED_BY = ("the SP contrast to the engine's μP rules on the same tanh MLP graph "
               "(tests/test_learning_rate_transfer_sp_tanh.py checks a torch twin of `SPTanh.genxStep` on the "
               "engine's W_in / W_h1 init, fan-in W_out, one shared SGD lr)")

SP_TANH_MIN_ARGMIN_RATE = Claim(
    name="sp_tanh_min_argmin_rate",
    used_by=_SP_USED_BY,
    statement=("T ≥ 1 squared-loss SGD steps (any target y, input (1, 0)) of the executed Gaussian-initialised SP tanh "
               "MLP, all three groups at one shared lr η; the loss is the post-step loss on the training input, "
               "minimised over [0, η̄]. The smallest minimiser `minArgmin` is a measurable argmin below every "
               "argmin, and with K = χ + qβ (q = E tanh(Z)², χ = E tanh(√q Z)², β = E tanh'(√q Z)²), for "
               "n ≥ 2/(K η̄) and δ > 0, P(|n η̂_min − 1/K| > δ) ≤ D_T(y)/(n min(Kδ, 1/2)²), D_T = `SPTanh.rateConst`. "
               "The content is the rate n η̂_min = 1/K + O_P(n^-1/2); D_1(0) ≈ 3.2e5 (nontrivial from n ≈ 1.3e6 "
               "when Kδ ≥ 1/2), D_3(0) ≈ 1.4e8; D_T grows like T²·4^T, so for T ≥ 4 only at impractical width"),
    terms=(),
    lean_identity="""
∀ T : ℕ, 1 ≤ T → ∀ y ηbar : ℝ, 0 < ηbar → ∀ n : ℕ,
  Measurable (LearningRateTransfer.minArgmin (LearningRateTransfer.SPTanh.genxLoss y T n) 0 ηbar) ∧
  (∀ Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.SPTanh.genxLoss y T n Ws) 0 ηbar
    (LearningRateTransfer.minArgmin (LearningRateTransfer.SPTanh.genxLoss y T n) 0 ηbar Ws)) ∧
  (∀ Ws η, LearningRateTransfer.IsArgminOn (LearningRateTransfer.SPTanh.genxLoss y T n Ws) 0 ηbar η →
    LearningRateTransfer.minArgmin (LearningRateTransfer.SPTanh.genxLoss y T n) 0 ηbar Ws ≤ η) ∧
  (2 / (LearningRateTransfer.SPTanh.K * ηbar) ≤ n → ∀ δ : ℝ, 0 < δ →
    Programs.matsLaw 3 n {Ws | δ < |n * LearningRateTransfer.minArgmin (LearningRateTransfer.SPTanh.genxLoss y T n)
      0 ηbar Ws - 1 / LearningRateTransfer.SPTanh.K|}
      ≤ ENNReal.ofReal (LearningRateTransfer.SPTanh.rateConst T y
        / (n * min (LearningRateTransfer.SPTanh.K * δ) (1 / 2) ^ 2)))
""",
)

SP_TANH_NO_UNIFORM_TRANSFER = Claim(
    name="sp_tanh_no_uniform_transfer",
    used_by=_SP_USED_BY,
    statement=("For the same executed SP tanh MLP (T ≥ 1 steps, any target, loss minimised over [0, η̄]), it is false "
               "that every measurable argmin selector converges in probability to one η* > 0: the smallest minimiser "
               "converges to 0. Whether some other selector (e.g. the largest minimiser) has a positive limit is not "
               "decided here"),
    terms=(),
    lean_identity="""
∀ T : ℕ, 1 ≤ T → ∀ y ηbar : ℝ, 0 < ηbar →
  ¬ ∃ ηStar > 0, ∀ eta : ∀ n, (Programs.Idx 3 n → ℝ) → ℝ, (∀ n, Measurable (eta n)) →
    (∀ n Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.SPTanh.genxLoss y T n Ws) 0 ηbar (eta n Ws)) →
    Programs.CvP (fun n => Programs.matsLaw 3 n) eta ηStar
""",
)

CLAIMS = (TANH_ONE_STEP_LR_TRANSFER, SP_TANH_MIN_ARGMIN_RATE, SP_TANH_NO_UNIFORM_TRANSFER)
__all__ = claim_exports(globals())
