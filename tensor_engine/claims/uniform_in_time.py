"""Long training (task 57): the executed μP tanh network's width limit holds for all time, and its features move.

One network: two hidden tanh layers in μP coordinates, one input, squared loss, Gaussian init, SGD or Adam at a fixed
lr. Proofs under `formal/TensorEngine/Proofs/UniformInTime/`, reduced to the fixed-time limits `tExec_out_limit_free`
(SGD) and `adam_out_limit_netLaw` (Adam). Constants are sufficient, not sharp: the init event's bound is vacuous below
n ≈ 2⁶⁴ (SGD order-one), 2¹⁵⁸ (SGD small target), 2⁷³ (Adam, ε = Y = 1; 2⁹² at ε = 10⁻³); Adam's η₀ ≈ 2⁻⁵³¹³
at ε = Y = 1, β₁ = 0.9 (`tools/adam_uniform_constants.py`; `docs/research/uniform_in_time.md` §9)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "UniformInTime"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.UniformInTime.Feature",
                                  "TensorEngine.Proofs.UniformInTime.Adam.Law")
LEAN_OPENS = ("MeasureTheory", "Filter", "TensorEngine.Programs", "TensorEngine.Programs.GenX",
              "TensorEngine.UniformInTime.Tanh")

_HORIZON = ("not yet consumed by the engine; would be read by solve.derive's width exponents read at every step count at a fixed lr, for one instance (the μP "
            "two-hidden-layer tanh MLP, one input, squared loss, SGD) on the stated (η, y) basin; outside a basin the "
            "reading can fail at log n steps (docs/research/uniform_in_time.md §5, unverified); not sde's duration "
            "factors (§6)")
_HORIZON_ADAM = ("not yet consumed by the engine; would be read by solve.derive's width exponents read at every step count at a fixed lr under Adam, for one instance "
                 "(the μP two-hidden-layer tanh MLP, one input, squared loss, Adam with bias correction and the μP "
                 "epsilons) for 0 < η ≤ η₀(ε, β₁, Y) ≈ 2⁻⁵³¹³ at ε = Y = 1, β₁ = 0.9 (no practical lr); "
                 "not sde's duration factors")
_NON_LAZY = ("not yet consumed by the engine; would be read by solve.Derivation.lazy, the non_lazy desideratum under SGD, for the first hidden activations after one "
             "SGD step of that instance (order one in width)")


def _uniform(hyps: str) -> str:
    return f"""
∀ η y : ℝ, 0 < η → {hyps} →
  ∀ ε > 0, Tendsto (fun n => weightsLaw n {{w | ∃ t, ε ≤
    |netOut Real.tanh (run η y w t).W (run η y w t).U (run η y w t).v input -
      fixedLimit η y t|}}) atTop (nhds 0)
"""


def _feature(hyps: str) -> str:
    return f"""
∀ η y : ℝ, 0 < η → {hyps} → y ≠ 0 →
  0 < featureMovementConstant ∧ (2 ^ 38 : ℝ)⁻¹ ≤ featureMovementConstant ∧
  Tendsto (fun n => weightsLaw n {{w | featureMovementConstant * η ^ 2 * y ^ 2 ≤
    norm₂ (x (coordinates (step η y w)) - x (coordinates w)) ^ 2}}) atTop (nhds 1)
"""


_NET = "μP two-hidden-layer tanh MLP, one input, squared loss, SGD at fixed lr η, Gaussian init. "
_SMALL = "η ≤ 1 / 784 → |y| ≤ (2 ^ 79 : ℝ)⁻¹"
_ORDER_ONE = "η ≤ (2 ^ 960 : ℝ)⁻¹ → |y| ≤ 1"

UNIFORM_IN_TIME = Claim(
    name="uniform_in_time",
    used_by=_HORIZON,
    statement=(_NET + "Small-target basin (0 < η ≤ 1/784, |y| ≤ 2⁻⁷⁹): the executed output converges to "
               "the repo's fixed-time limit uniformly over all steps t, in probability over the Gaussian init."),
    terms=(),
    lean_identity=_uniform(_SMALL),
)

UNIFORM_IN_TIME_ORDER_ONE = Claim(
    name="uniform_in_time_order_one",
    used_by=_HORIZON,
    statement=(_NET + "Order-one targets (|y| ≤ 1, 0 < η ≤ 2⁻⁹⁶⁰): the executed output converges to the "
               "repo's fixed-time limit uniformly over all steps t, in probability over the Gaussian init."),
    terms=(),
    lean_identity=_uniform(_ORDER_ONE),
)

FEATURE_LEARNING = Claim(
    name="feature_learning",
    used_by=_NON_LAZY,
    statement=(_NET + "For 0 < η, η|y| ≤ 1/98304 and y ≠ 0 (both basins above), one executed SGD step moves the "
               "first hidden activations by ‖x₁ − x₀‖ₙ² ≥ c η² y² with probability → 1, for a width-independent "
               "c ≥ 2⁻³⁸."),
    terms=(),
    lean_identity=_feature("η * |y| ≤ 1 / 98304"),
)

ADAM_UNIFORM_IN_TIME = Claim(
    name="adam_uniform_in_time",
    used_by=_HORIZON_ADAM,
    statement=("The executed μP Adam MLP (`AdamMlp.run`, tanh, squared loss, iid init `netLawD 2`) with 0 ≤ β₁ < 1, "
               "0 < β₂ < 1, ε > 0, |y| ≤ Y, Y ≥ 1, 0 < η ≤ η₀(ε, β₁, Y) (`eta0`, β₂-free) converges to its fixed-time "
               "limit (`adamLimit`) uniformly over all steps, in probability. At ε = Y = 1, β₁ = 0.9: η₀ ≈ "
               "2⁻⁵³¹³; the init event needs |f₀| ≤ α/4 ≈ 2⁻³⁷, so `event_bad_le` < 1 only for n ≳ 2⁷³."),
    terms=(),
    lean_identity="""
∀ η β₁ β₂ e0 Y y : ℝ, 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < e0 → 1 ≤ Y → |y| ≤ Y → 0 < η →
  η ≤ UniformInTime.Adam.eta0 e0 β₁ Y →
  let c := AdamMlp.Cfg.mk Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) η β₁ β₂ e0
  ∀ δ > 0, Tendsto (fun n => netLawD 2 n {θ | ∃ t, δ ≤
    |netOut c.act (AdamMlp.run c (AdamMlp.networkState θ) t).W (AdamMlp.run c (AdamMlp.networkState θ) t).U
        (AdamMlp.run c (AdamMlp.networkState θ) t).v AdamMlp.x0 - UniformInTime.Adam.adamLimit c t|}) atTop (nhds 0)
""",
)

CLAIMS = (UNIFORM_IN_TIME, UNIFORM_IN_TIME_ORDER_ONE, FEATURE_LEARNING, ADAM_UNIFORM_IN_TIME)
EXTRA_THEOREMS: tuple[str, ...] = ("UniformInTime.Adam.deterministic", "UniformInTime.Adam.adam_limit_tail",
                                   "UniformInTime.Adam.event_bad_le")

__all__ = claim_exports(globals())
