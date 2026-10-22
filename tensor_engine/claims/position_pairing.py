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
    "TensorEngine.Proofs.AdamPositions.Witness",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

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

ADAM_GAIN_ON_LARGE_SUM = Claim(
    name="adam_gain_on_large_sum",
    used_by=("Adam coefficient of a gain whose gradient sums over a growing dimension such as heads; "
             "this is the pointwise step in the pending Paley--Zygmund expectation bound"),
    statement=("On the Paley--Zygmund large-sum event, damping no larger than the event threshold leaves at least "
               "one quarter of the squared Adam gain. This isolates the deterministic optimizer step from the "
               "still-open probabilistic fourth-moment estimate."),
    terms=(),
    lean_identity="""
∀ (S eps theta V : ℝ), 0 ≤ eps → 0 < theta → 0 < V →
  eps ^ 2 ≤ theta * V → theta * V ≤ S ^ 2 →
  (1 / 4 : ℝ) ≤ (S / (|S| + eps)) ^ 2
""",
)

GAUSSIAN_ROW_ABS_SUM = Claim(
    name="gaussian_row_abs_sum",
    used_by=_USE,
    statement=("For a fixed nonzero backward-signal row and independent standard-Gaussian position inputs, the "
               "expected l1 norm of the summed gradient row is exactly n sqrt(2/pi) times the input scale and "
               "the row's Euclidean norm. Independence between input coordinates is not needed for this mean."),
    terms=(),
    lean_identity="""
∀ {Omega : Type} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
  (n K : ℕ) (c : Fin K → ℝ) (Z : Fin n → Fin K → Omega → ℝ) (s : ℝ),
  (∀ r, AdamPositions.StdNoise (Z r)) → 0 < s → (∑ k, c k * c k) ≠ 0 →
  (∫ omega, ∑ r, |∑ k, c k * (s * Z r k omega)|) =
    n * Real.sqrt (2 / Real.pi) * s * Real.sqrt (∑ k, c k * c k)
""",
)

POSITIVE_PART_SQUARE_JENSEN = Claim(
    name="positive_part_square_jensen",
    used_by=_USE,
    statement=("Jensen's inequality for the squared positive part used after deterministic position pairing. "
               "Both the random variable and its squared positive part are integrable; mere first-moment "
               "integrability would not make the right-hand expectation finite."),
    terms=(),
    lean_identity="""
∀ {Omega : Type} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
  (Y : Omega → ℝ) (C : ℝ), Integrable Y →
  Integrable (fun omega ↦ (max 0 (Y omega - C)) ^ 2) →
  (max 0 ((∫ omega, Y omega) - C)) ^ 2 ≤
    ∫ omega, (max 0 (Y omega - C)) ^ 2
""",
)

GAUSSIAN_FIXED_DELTA_PAIRING = Claim(
    name="gaussian_fixed_delta_pairing",
    used_by=_USE,
    statement=("For one fixed nonzero backward-signal row and Gaussian position inputs, deterministic pairing "
               "and conditional Jensen give the damped first-step action lower bound. The action is integrable "
               "because every update entry has magnitude at most one."),
    terms=(),
    lean_identity="""
∀ {Omega : Type} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
  (n K : ℕ) (c : Fin K → ℝ) (Z : Fin n → Fin K → Omega → ℝ) (s eps : ℝ),
  (∀ r, AdamPositions.StdNoise (Z r)) → 0 < s → 0 ≤ eps → (∑ k, c k * c k) ≠ 0 →
  n ^ 2 * (max 0 (Real.sqrt (2 / Real.pi) * s - eps / Real.sqrt (∑ k, c k * c k))) ^ 2 ≤
    ∫ omega, ∑ k, (∑ r, ((∑ q, c q * (s * Z r q omega)) /
      (|∑ q, c q * (s * Z r q omega)| + eps)) * (s * Z r k omega)) ^ 2
""",
)

GAUSSIAN_FIXED_DELTA_PAIRING_ZERO = Claim(
    name="gaussian_fixed_delta_pairing_zero",
    used_by=_USE,
    statement=("At zero damping, every fixed nonzero backward-signal row has the same positive Gaussian "
               "coherence lower bound; its magnitude cancels exactly."),
    terms=(),
    lean_identity="""
∀ {Omega : Type} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
  (n K : ℕ) (c : Fin K → ℝ) (Z : Fin n → Fin K → Omega → ℝ) (s : ℝ),
  (∀ r, AdamPositions.StdNoise (Z r)) → 0 < s → (∑ k, c k * c k) ≠ 0 →
  n ^ 2 * (2 / Real.pi) * s ^ 2 ≤
    ∫ omega, ∑ k, (∑ r, ((∑ q, c q * (s * Z r q omega)) /
      |∑ q, c q * (s * Z r q omega)|) * (s * Z r k omega)) ^ 2
""",
)

GAUSSIAN_FIXED_DELTA_WITNESS = Claim(
    name="gaussian_fixed_delta_witness",
    used_by=_USE,
    statement=("A deterministic nonzero backward signal on the explicit product-Gaussian noise space satisfies "
               "the zero-damping bound with a strictly positive left side whenever the tested width and input "
               "scale are positive. Thus the fixed-delta P2 hypotheses and conclusion are non-vacuous."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (s : ℝ), 0 < n → 0 < s →
  0 < n ^ 2 * (2 / Real.pi) * s ^ 2 ∧
  n ^ 2 * (2 / Real.pi) * s ^ 2 ≤
    ∫ omega : AdamPositions.NoiseSpace n 1, ∑ k : Fin 1,
      (∑ r, ((s * AdamPositions.noise n 1 r 0 omega) /
        |s * AdamPositions.noise n 1 r 0 omega|) *
        (s * AdamPositions.noise n 1 r k omega)) ^ 2
""",
)

CLAIMS = (POSITION_BLOCK_PAIRING, POSITION_BLOCK_PAIRING_NNZ, ADAM_GAIN_ON_LARGE_SUM,
          GAUSSIAN_ROW_ABS_SUM, POSITIVE_PART_SQUARE_JENSEN, GAUSSIAN_FIXED_DELTA_PAIRING,
          GAUSSIAN_FIXED_DELTA_PAIRING_ZERO, GAUSSIAN_FIXED_DELTA_WITNESS)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
