"""Learning-rate transfer across width for the executed tanh MLP. μP: small and order-one targets, argmin sets,
crossings, slope at zero, non-collapse; SP: the smallest argmin's rate and no uniform transfer.

Lean: statement generated into `formal/TensorEngine/Generated/LrTransfer.lean`; proof in
`formal/TensorEngine/Proofs/LrTransfer.lean`, and in `Proofs/LrTransferTwoStepCert.lean` for the claim the TwoStepCert
library builds (the work is in `Proofs/LearningRateTransfer/`)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "LrTransfer"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.LearningRateTransfer.Expansion.Horizon",
                                 "TensorEngine.Proofs.LearningRateTransfer.FrozenKernel",
                                 "TensorEngine.Proofs.LearningRateTransfer.SPTanh.Rate")
LEAN_OPENS: tuple[str, ...] = ("MeasureTheory", "Set", "Filter", "Topology")
# headline theorems of the claim-less stacks imported by the proof root (axiom-checked, counted in the map)
EXTRA_THEOREMS: tuple[str, ...] = (
    "LearningRateTransfer.executed_random_lr_limit", "LearningRateTransfer.SP.gaussian_sp_argmin_selection_contrast",
    "LearningRateTransfer.ZeroReadout.gaussian_any_argmin_rate",
    "LearningRateTransfer.ZeroReadout.gaussian_compact_argmin_rate",
    "LearningRateTransfer.Expansion.limitingOutput_indep",
    "LearningRateTransfer.Instance.tanh_two_step_order_one_displacement_of_bounds",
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
    used_by=("a one-step, single-input, target-1 instance (argmin of the post-step training loss over [1/4, 5], "
             "which contains the frozen-kernel optimum 1/K) of transfer across width of the base lr under the μP SGD "
             "parametrisation the engine derives for the executed tanh MLP: GenX's lr η·n on raw U, W, v is the "
             "engine's (n, 1, 1/n) on weights scaled (1, n^-1/2, 1/n), one shared base constant η (the "
             "identification is checked numerically by tests/test_learning_rate_transfer_instance.py, not in Lean)"),
    statement=("One squared-loss SGD step (target y = 1, input (1, 0)) of the executed Gaussian-initialised "
               "two-hidden-layer tanh MLP of `Programs.GenX`, base lr η on [1/4, 5]; the loss is the post-step "
               "squared loss on the training input, minimised over [1/4, 5]. The Tensor-Program limit output hits 1 "
               "at some η* in (3, 5), misses it by at least |η − η*|/1024 on [3, 5] and stays ≤ 19/20 on [1/4, 3], "
               "so η* is its unique root on [1/4, 5]. The limit output vanishes at η = 0 with slope K, so "
               "1/K ∈ [1, 3/2] is the root of its linearisation and the frozen-kernel optimum, and η* − 1/K > 3/2. "
               "A measurable argmin selector of the executed loss on [1/4, 5] exists; every argmin selector "
               "converges to η* in probability as the width grows, and |η̂_n − η*| = O_P(n^(-1/3)) (an upper bound "
               "from a net argument; n^(-1/2) is not proved): limsup_n P*(n^(1/3)|η̂_n − η*| ≥ t) ≤ C/t³ for one "
               "non-explicit C, uniformly over selectors (P* is outer probability: selectors need not be "
               "measurable). No hypothesis (computer-assisted: an exact dyadic interval certificate checked by the "
               "kernel)."),
    terms=(),
    lean_identity="""
∃ ηStar ∈ Ioo (3 : ℝ) 5,
  LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
  (∀ η ∈ Icc (3 : ℝ) 5, (1 / 1024 : ℝ) * |η - ηStar| ≤
    |LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η - 1|) ∧
  (∀ η ∈ Icc (1 / 4 : ℝ) 3,
    LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η ≤ 19 / 20) ∧
  (∀ η ∈ Icc (1 / 4 : ℝ) 5,
    LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η = 1 →
      η = ηStar) ∧
  (LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 0 = 0 ∧
    HasDerivAt
      (fun η => LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η)
      LearningRateTransfer.Instance.K 0 ∧
    1 / LearningRateTransfer.Instance.K ∈ Icc (1 : ℝ) (3 / 2) ∧ 3 / 2 < ηStar - 1 / LearningRateTransfer.Instance.K) ∧
  (∃ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 1 + 1) n → ℝ) → ℝ, (∀ n, Measurable (eta n)) ∧ ∀ n Ws,
    LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh
      (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 1 n Ws) (1 / 4) 5 (eta n Ws)) ∧
  (∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 1 + 1) n → ℝ) → ℝ,
    (∀ n Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh
      (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 1 n Ws) (1 / 4) 5 (eta n Ws)) →
    ∀ δ > 0, Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK 1 + 1) n {Ws | δ ≤ |eta n Ws - ηStar|})
      atTop (𝓝 0)) ∧
  ∃ C : ℝ, ∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 1 + 1) n → ℝ) → ℝ,
    (∀ n Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh
      (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 1 n Ws) (1 / 4) 5 (eta n Ws)) →
    ∀ t > 0, limsup (fun n => Programs.matsLaw (Programs.GenX.tK 1 + 1) n
      {Ws | t ≤ (n : ℝ) ^ ((1 : ℝ) / 3) * |eta n Ws - ηStar|}) atTop ≤ ENNReal.ofReal (C / t ^ 3)
""",
)

TANH_LR_TRANSFER_ORDER_ONE_EVERY_HORIZON = Claim(
    name="tanh_lr_transfer_order_one_every_horizon",
    used_by=("learning-rate-transfer theory for the executed μP tanh MLP only, single input (1, 0), target 1, base lr "
             "window [1/4, 5] containing the frozen-kernel optimum 1/K, every horizon T ≥ 1 evaluated at t = T; a "
             "set-transfer statement (every executed argmin selector approaches the limit argmin set), a "
             "unique-optimum claim only at T = 1. No rule computes from it; "
             "tests/test_learning_rate_transfer_instance.py checks the engine's exponents and two executed steps for "
             "this network, not these statements"),
    statement=("Same network and SGD as `tanh_one_step_lr_transfer_order_one`, target 1, window [1/4, 5] (p5c's "
               "global window; 1/K ∈ [1, 3/2] lies inside). At every horizon T ≥ 1 the T-step limit output is 0 with "
               "slope TK at η = 0, like the frozen-kernel model r_(t+1) = (1 − ηK) r_t, r_0 = −1, whose loss "
               "(1 − ηK)^(2T)/2 has the unique minimiser 1/K on the window. The one-step root η* ∈ (3, 5) "
               "(η* − 1/K > 3/2) is the unique minimiser of the one-step limit loss on the window (S_1 = {η*}) and "
               "stays a root at every step t ≥ 1 (a zero residual makes a zero update; proved through the executed "
               "network: for large n, on an init event of probability ≥ 1/2, |r_(t+1)| ≤ C_t |r_t| at every width, "
               "carried to the limit), so η* is a zero-loss minimiser of the T-step limit loss and lies in its argmin "
               "set S_T; hence S_T ≠ {1/K} (the weak form: whether 1/K ∈ S_T is not claimed). A measurable argmin "
               "selector of the executed T-step loss exists, and every argmin selector is within any δ > 0 of S_T "
               "with probability → 1 as the width grows. For T ≥ 2 set transfer, not a unique optimum: the other "
               "points of S_T (numerically a second root ≈ 1.52 at T = 2, near 1/K ≈ 1.28) are not claimed."),
    terms=(),
    lean_identity="""
∃ ηStar ∈ Ioo (3 : ℝ) 5,
  LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
  1 / LearningRateTransfer.Instance.K ∈ Icc (1 : ℝ) (3 / 2) ∧ 3 / 2 < ηStar - 1 / LearningRateTransfer.Instance.K ∧
  LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 1) (1 / 4) 5 = {ηStar} ∧
  ∀ T : ℕ, 1 ≤ T →
    LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 0 = 0 ∧
    HasDerivAt (LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T) (T * LearningRateTransfer.Instance.K) 0 ∧
    (∀ t, 1 ≤ t → t ≤ T → LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T t ηStar = 1) ∧
    LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1 ηStar = 0 ∧
    ηStar ∈ LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1) (1 / 4) 5 ∧
    (∀ η, LearningRateTransfer.frozenKernelResidual LearningRateTransfer.Instance.K η T ^ 2 / 2 = (1 - η * LearningRateTransfer.Instance.K) ^ (2 * T) / 2) ∧
    LearningRateTransfer.argminSet (fun η => LearningRateTransfer.frozenKernelResidual LearningRateTransfer.Instance.K η T ^ 2 / 2) (1 / 4) 5 = {1 / LearningRateTransfer.Instance.K} ∧
    LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1) (1 / 4) 5 ≠ {1 / LearningRateTransfer.Instance.K} ∧
    (∃ eta : ∀ n, (Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) → ℝ, (∀ n, Measurable (eta n)) ∧ ∀ n Ws,
      LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1 n Ws) (1 / 4) 5 (eta n Ws)) ∧
    ∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) → ℝ,
      (∀ n Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1 n Ws) (1 / 4) 5 (eta n Ws)) →
      ∀ δ > 0, Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | δ ≤ Metric.infDist (eta n Ws)
        (LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1) (1 / 4) 5)}) atTop (𝓝 0)
""",
)

_USED_BY = ("learning-rate-transfer theory for the executed μP tanh MLP only: no rule computes from it, and "
            "tests/test_learning_rate_transfer_instance.py checks the engine's exponents for this network, not these "
            "statements")

TANH_TWO_STEP_ORDER_ONE_DISPLACEMENT = Claim(
    name="tanh_two_step_order_one_displacement",
    used_by=("learning-rate-transfer theory for the executed μP tanh MLP only, two SGD steps, single input (1, 0), "
             "target 1, base lr window [1/4, 5]: the frozen-kernel optimum 1/K is excluded from the two-step optimal "
             "set (shown only within 1/15000; the order-one displacement 3/25 is of the extra root ρ), from the two-step "
             "certificate's bounds, checked in Lean by the TwoStepCert library (`Instance/TwoStep/Check/Final.lean`, "
             "data from tools/order_one_cert/two_step_cert.py). No rule computes from it"),
    statement=("Same network and SGD as `tanh_lr_transfer_order_one_every_horizon`, with J = [1250/979, 10000/7829]. "
               "No hypothesis: the two-step certificate (checked in Lean) bounds K and gives, on {7/5, 7/4} ∪ J, F < 1, "
               "ω > 0, f₂(7/5) < 1 < f₂(7/4) and f₂ < 49/50 on J, where f₂ is the closed two-step law "
               "(`Instance/TwoStep.lean`), the two-step limit output where F ≠ 1 and ω > 0 "
               "(`limitingOutput_two_step`). So 0.7829 < K < 0.7832 and 1/K ∈ J; the two-step limit output has a "
               "root ρ ∈ (7/5, 7/4) (IVT on the limit output's continuity) with ρ − 1/K > 3/25 and ρ ≠ η* ∈ (3, 5), "
               "the one-step root; the two-step limit loss exceeds 1/5000 on J, so every point of its optimal set S₂ "
               "on [1/4, 5] lies outside J and at least 1/15000 from 1/K; every executed two-step argmin selector lies "
               "in J with outer probability → 0 as the width grows; at every horizon T ≥ 2, ρ and η* are roots and "
               "zero-loss optima of the T-step limit loss."),
    terms=(),
    lean_identity="""
(7829 / 10 ^ 4 < LearningRateTransfer.Instance.K ∧ LearningRateTransfer.Instance.K < 7832 / 10 ^ 4) ∧
∃ ηStar ∈ Ioo (3 : ℝ) 5, ∃ ρ ∈ Ioo (7 / 5 : ℝ) (7 / 4),
  LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
  LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 ρ = 1 ∧
  3 / 25 < ρ - 1 / LearningRateTransfer.Instance.K ∧ ρ ≠ ηStar ∧
  1 / LearningRateTransfer.Instance.K ∈ Icc (1250 / 979 : ℝ) (10000 / 7829) ∧
  (∀ η ∈ Icc (1250 / 979 : ℝ) (10000 / 7829),
    1 / 5000 < LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1 η) ∧
  (∀ η ∈ LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1) (1 / 4) 5,
    η ∉ Icc (1250 / 979 : ℝ) (10000 / 7829) ∧ 1 / 15000 ≤ |η - 1 / LearningRateTransfer.Instance.K|) ∧
  (∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 2 + 1) n → ℝ) → ℝ,
    (∀ n Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 1 n Ws) (1 / 4) 5 (eta n Ws)) →
    Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK 2 + 1) n {Ws | eta n Ws ∈ Icc (1250 / 979 : ℝ) (10000 / 7829)}) atTop (𝓝 0)) ∧
  ∀ T : ℕ, 2 ≤ T →
    LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T ρ = 1 ∧
    LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T ηStar = 1 ∧
    ρ ∈ LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1) (1 / 4) 5 ∧
    ηStar ∈ LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) T T 1) (1 / 4) 5
""",
    library="TwoStepCert",
)

TANH_ARGMIN_SET_TRANSFER = Claim(
    name="tanh_argmin_set_transfer",
    used_by=_USED_BY,
    statement=("For every target y, interval [a, b] (a ≤ b), number of steps T and evaluation step t ≤ T of the "
               "executed Gaussian-initialised tanh MLP under squared-loss SGD on the single input (1, 0): the limit loss's argmin set on [a, b] "
               "is nonempty, an argmin selector of the executed loss exists, and every such selector is within any "
               "δ > 0 of the limit argmin set with probability → 1 as the width grows (one-sided, not Hausdorff). "
               "No uniqueness hypothesis."),
    terms=(),
    lean_identity="""
∀ (y a b : ℝ) (T t : ℕ) (hd_argmin_interval : a ≤ b) (hd_step_index : t ≤ T),
  (LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y) a b).Nonempty ∧
  (∃ eta : ∀ n, (Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) → ℝ, ∀ n Ws,
    LearningRateTransfer.IsArgminOn (LearningRateTransfer.executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y n Ws) a b (eta n Ws)) ∧
  ∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) → ℝ,
    ∀ (hd_argmin : ∀ n Ws, LearningRateTransfer.IsArgminOn
        (LearningRateTransfer.executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y n Ws) a b (eta n Ws)),
    ∀ (δ : ℝ) (hd_positive_tolerance : δ > 0), Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | δ ≤ Metric.infDist (eta n Ws)
      (LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y) a b)}) atTop (𝓝 0)
""",
)

TANH_CROSSING_ZERO_STABILITY = Claim(
    name="tanh_crossing_zero_stability",
    used_by=_USED_BY,
    statement=("Same network (single training input (1, 0)), any T and t ≤ T. If the limit output minus the target changes sign between ξ − h and "
               "ξ + h (h > 0), then with probability → 1 the executed output hits the target inside (ξ − h, ξ + h), "
               "so the executed argmin set on any [a, b] ⊇ [ξ − h, ξ + h] meets that interval. Only convergence at "
               "the two endpoints is used. The sign hypothesis is witnessed only at T = t = 1 (0 < y < 1/240, "
               "bracket [1/2, 2]); for T ≥ 2 no instance is formalised."),
    terms=(),
    lean_identity="""
(∀ (y ξ h a b : ℝ) (T t : ℕ) (hd_crossing_bracket : 0 < h) (hd_crossing_bracket : a ≤ ξ - h)
    (hd_crossing_bracket : ξ + h ≤ b) (hd_step_index : t ≤ T),
  (LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t (ξ - h) - y) * (LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t (ξ + h) - y) < 0 →
  Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ¬ ∃ ζ ∈ Ioo (ξ - h) (ξ + h),
    LearningRateTransfer.executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t n Ws ζ = y}) atTop (𝓝 0) ∧
  Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | Disjoint (Ioo (ξ - h) (ξ + h))
    (LearningRateTransfer.argminSet (LearningRateTransfer.executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y n Ws) a b)}) atTop (𝓝 0)) ∧
∀ y : ℝ, 0 < y → y < 1 / 240 →
  (LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 (1 / 2) - y) * (LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 2 - y) < 0
""",
)

TANH_HORIZON_NONCOLLAPSE = Claim(
    name="tanh_horizon_noncollapse",
    used_by=_USED_BY,
    statement=("Same network (single training input (1, 0)), every T and t ≤ T, any target y: f_t'(0) = tyK for the "
               "limit output f_t, with K = A(0) = χ + β(q + α) ∈ [2/3, 1] the one-step tangent coefficient. Proof: a "
               "deterministic finite-width expansion |f_t − f_0 − t(f_1 − f_0)| ≤ C_t|η|^(3/2) on an init event of "
               "probability ≥ 1/2 for large n, carried to the limit, plus T-independence of the step-t limit and the "
               "closed one-step law. The explicit constants carry no quantitative content: at y = 1/512, t = 2, "
               "C_t ≈ 2.7e8, the remainder beats the first-order term only for |η| < 1e-22, and the radius r_t ≈ 4e-25. "
               "So for y ≠ 0, t ≥ 1 the limit argmin set on [0, b] is nonempty and excludes (0, r_t], and executed "
               "argmin selectors (over the program arrays, same network and law) exceed r_t with probability → 1; "
               "the content is the slope tyK; r_t > 0 only certifies non-collapse and is not a localisation."),
    terms=(),
    lean_identity="""
2 / 3 ≤ LearningRateTransfer.Instance.K ∧ LearningRateTransfer.Instance.K ≤ 1 ∧
∀ (y : ℝ) (T t : ℕ) (hd_step_index : t ≤ T),
  LearningRateTransfer.Expansion.etaOne y t = 1 / (27 * (|y| + 3) * (t + 1)) ∧
  LearningRateTransfer.Expansion.firstOrderC y 36 t =
    2 * (50000 + 442 * 36) * (27 * (|y| + 3) * t) * Real.sqrt (27 * (|y| + 3) * t) ∧
  (∀ η : ℝ, |η| ≤ LearningRateTransfer.Expansion.etaOne y t →
    |LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t η - t * η * y * LearningRateTransfer.Instance.K| ≤
      LearningRateTransfer.Expansion.firstOrderC y 36 t * |η| * Real.sqrt |η| + 20 * t * (η * y) ^ 2) ∧
  HasDerivAt (LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t) (t * y * LearningRateTransfer.Instance.K) 0 ∧
  ∀ b : ℝ, y ≠ 0 → ∀ (hd_argmin_window : 0 < b) (hd_history_step : 1 ≤ t),
    LearningRateTransfer.Expansion.horizonRadius y b t = min b (min (LearningRateTransfer.Expansion.etaOne y t)
      (min (1 / (120 * |y|)) ((t * |y| / (6 * LearningRateTransfer.Expansion.firstOrderC y 36 t)) ^ 2))) / 16 ∧
    0 < LearningRateTransfer.Expansion.horizonRadius y b t ∧
    (LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y) 0 b).Nonempty ∧
    LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y) 0 b ⊆ Ioc (LearningRateTransfer.Expansion.horizonRadius y b t) b ∧
    ∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) → ℝ,
      ∀ (hd_argmin : ∀ n Ws, LearningRateTransfer.IsArgminOn
        (LearningRateTransfer.executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) T t y n Ws) 0 b (eta n Ws)),
      Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n
        {Ws | eta n Ws ≤ LearningRateTransfer.Expansion.horizonRadius y b t}) atTop (𝓝 0)
""",
)

TANH_ONE_STEP_NONCOLLAPSE = Claim(
    name="tanh_one_step_noncollapse",
    used_by=_USED_BY,
    statement=("One SGD step (T = t = 1), where the limit is the closed law F: |f(η) − ηyK| ≤ 20(ηy)² for all η. "
               "For y ≠ 0 and b > 0 every limit argmin on [0, b] lies in (c₀, b] with c₀ = min(b, 1/(60|y|), 1/2)/16, "
               "and every executed argmin selector exceeds c₀ with probability → 1. For 0 < |y| < 1/240 and "
               "2 ≤ b ≤ 1/(60|y|) the limit argmin set lies in [1/(K + 40|y|), 1/(K − 60|y|)]: the optimum is 1/K up to a "
               "factor 1 ± O(|y|)."),
    terms=(),
    lean_identity="""
∀ y : ℝ,
  (∀ η : ℝ, |LearningRateTransfer.limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 η - η * y * LearningRateTransfer.Instance.K| ≤ 20 * (η * y) ^ 2) ∧
  (∀ b : ℝ, y ≠ 0 → ∀ (hd_argmin_window : 0 < b),
    LearningRateTransfer.Instance.nonCollapseRadius y b = min b (min (1 / (60 * |y|)) (1 / 2)) / 16 ∧
    0 < LearningRateTransfer.Instance.nonCollapseRadius y b ∧
    LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 y) 0 b ⊆ Ioc (LearningRateTransfer.Instance.nonCollapseRadius y b) b ∧
    ∀ eta : ∀ n, (Programs.Idx (Programs.GenX.tK 1 + 1) n → ℝ) → ℝ,
      ∀ (hd_argmin : ∀ n Ws, LearningRateTransfer.IsArgminOn
        (LearningRateTransfer.executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 y n Ws) 0 b (eta n Ws)),
      Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK 1 + 1) n
        {Ws | eta n Ws ≤ LearningRateTransfer.Instance.nonCollapseRadius y b}) atTop (𝓝 0)) ∧
  ∀ b : ℝ, 0 < |y| → |y| < 1 / 240 → 2 ≤ b → b ≤ 1 / (60 * |y|) →
    LearningRateTransfer.argminSet (LearningRateTransfer.limitingSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) 1 1 y) 0 b ⊆
      Icc (1 / (LearningRateTransfer.Instance.K + 40 * |y|)) (1 / (LearningRateTransfer.Instance.K - 60 * |y|))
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
∀ (T : ℕ) (hd_history_step : 1 ≤ T) (y ηbar : ℝ) (hd_argmin_window : 0 < ηbar), ∀ n : ℕ,
  Measurable (LearningRateTransfer.minArgmin (LearningRateTransfer.SPTanh.genxLoss y T n) 0 ηbar) ∧
  (∀ Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.SPTanh.genxLoss y T n Ws) 0 ηbar
    (LearningRateTransfer.minArgmin (LearningRateTransfer.SPTanh.genxLoss y T n) 0 ηbar Ws)) ∧
  (∀ Ws η, ∀ (hd_argmin : LearningRateTransfer.IsArgminOn (LearningRateTransfer.SPTanh.genxLoss y T n Ws) 0 ηbar η),
    LearningRateTransfer.minArgmin (LearningRateTransfer.SPTanh.genxLoss y T n) 0 ηbar Ws ≤ η) ∧
  (∀ (hd_large_width : 2 / (LearningRateTransfer.SPTanh.K * ηbar) ≤ n) (δ : ℝ) (hd_positive_tolerance : 0 < δ),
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
∀ (T : ℕ) (hd_history_step : 1 ≤ T) (y ηbar : ℝ) (hd_argmin_window : 0 < ηbar),
  ¬ ∃ ηStar > 0, ∀ eta : ∀ n, (Programs.Idx 3 n → ℝ) → ℝ, (∀ n, Measurable (eta n)) →
    (∀ n Ws, LearningRateTransfer.IsArgminOn (LearningRateTransfer.SPTanh.genxLoss y T n Ws) 0 ηbar (eta n Ws)) →
    Programs.CvP (fun n => Programs.matsLaw 3 n) eta ηStar
""",
)

CLAIMS = (TANH_ONE_STEP_LR_TRANSFER, TANH_ONE_STEP_LR_TRANSFER_ORDER_ONE, TANH_LR_TRANSFER_ORDER_ONE_EVERY_HORIZON,
          TANH_TWO_STEP_ORDER_ONE_DISPLACEMENT, TANH_ARGMIN_SET_TRANSFER, TANH_CROSSING_ZERO_STABILITY,
          TANH_HORIZON_NONCOLLAPSE, TANH_ONE_STEP_NONCOLLAPSE, SP_TANH_MIN_ARGMIN_RATE, SP_TANH_NO_UNIFORM_TRANSFER)
__all__ = claim_exports(globals())
