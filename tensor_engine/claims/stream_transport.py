"""Normalised-stream transport research steps behind the stated assumption `NORMALIZED_STREAM_TRANSPORT`
(`docs/research/hdepth_one_step.md`): the perturbation expansion of a trained product of tangent maps, the summation by
parts of the frame-rotation term, and Doob over intervals (init-suffix item 2) for independent products. Nothing in
the engine reads them: they verify research steps toward the assumption, not a rule.

Lean: statements generated into `formal/TensorEngine/Generated/StreamTransport.lean`; proofs in
`formal/TensorEngine/Proofs/StreamTransport.lean` from `Proofs/StreamTransport/{Insertion,Doob,IndepProduct}.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "StreamTransport"
LEAN_IMPORTS = ("TensorEngine.Proofs.StreamTransport.IndepProduct",)
LEAN_OPENS = ("MeasureTheory",)
EXTRA_THEOREMS: tuple[str, ...] = (
    "StreamTransport.seg_add_eq_sum_powerset", "StreamTransport.norm_insertion_part_le",
    "StreamTransport.norm_seg_add_le_exp", "StreamTransport.norm_seg_add_interval_le",
    "StreamTransport.lintegral_runMax_rpow_le", "StreamTransport.lintegral_sup_interval_rpow_le",
)

STREAM_TRANSPORT_PERTURBATION = Claim(
    name="stream_transport_perturbation",
    used_by="research toward NORMALIZED_STREAM_TRANSPORT (hdepth_one_step.md, Perturbation reduction)",
    statement=("In any normed ring, if every contiguous product of A_0, ..., A_(L-1), including the empty one, has "
               "norm at most K, the ordered product of the A_j + E_j has norm at most K + sum_(r>=1) B_r, B_r the "
               "norm of its r-insertion part, and at most K prod_j (1 + K ||E_j||). No hypothesis on the E_j."),
    terms=(),
    lean_identity="""
∀ {R : Type} [NormedRing R] (A E : ℕ → R) (L : ℕ) (K : ℝ),
  (∀ l k, l + k ≤ L → ‖StreamTransport.seg A l k‖ ≤ K) →
  ‖StreamTransport.seg (A + E) 0 L‖ ≤
      K + ∑ r ∈ Finset.range L,
        ‖∑ S ∈ (Finset.range L).powersetCard (r + 1), StreamTransport.seg (StreamTransport.pick A E S) 0 L‖ ∧
    ‖StreamTransport.seg (A + E) 0 L‖ ≤ K * ∏ j ∈ Finset.range L, (1 + K * ‖E j‖)
""",
)

STREAM_TRANSPORT_ROTATION_SUMMATION = Claim(
    name="stream_transport_rotation_summation",
    used_by="research toward NORMALIZED_STREAM_TRANSPORT (hdepth_one_step.md, Trained weighted-insertion lemma)",
    statement=("In any ring, for L = n + 1 blocks with suffix products A_(>j), prefix products A_(<j) and "
               "D_j = A_j - 1: sum_(j<L) A_(>j)(W_j - W_(j+1))A_(<j) = A_(>0) W_0 - W_L A_(<L-1) - "
               "sum_(j<L-1) A_(>j+1)(D_(j+1) W_(j+1) - W_(j+1) D_j)A_(<j). Exact, for arbitrary A and W."),
    terms=(),
    lean_identity="""
∀ {R : Type} [Ring R] (A W : ℕ → R) (n : ℕ),
  ∑ j ∈ Finset.range (n + 1), StreamTransport.seg A (j + 1) (n - j) * (W j - W (j + 1)) * StreamTransport.seg A 0 j =
    StreamTransport.seg A 1 n * W 0 - W (n + 1) * StreamTransport.seg A 0 n -
      ∑ j ∈ Finset.range n, StreamTransport.seg A (j + 2) (n - 1 - j) *
        ((A (j + 1) - 1) * W (j + 1) - W (j + 1) * (A j - 1)) * StreamTransport.seg A 0 j
""",
)

STREAM_TRANSPORT_DOOB_INTERVALS = Claim(
    name="stream_transport_doob_intervals",
    used_by="research toward NORMALIZED_STREAM_TRANSPORT (hdepth_one_step.md, Init suffix bound item 2)",
    statement=("For independent integrable random elements A_j of a second-countable Banach algebra with its Borel "
               "sigma-algebra, E A_j = lam 1, lam != 0, and g(l,m) = |lam|^-(m-l) ||A_(m-1)...A_l||: "
               "for every real p > 1, E sup_(l<=m<=L) g(l,m)^p <= (p/(p-1))^(2p) E g(0,L)^p (Doob over intervals). "
               "Item 1's moving frame, which supplies independence and the scalar mean, is a hypothesis."),
    terms=(),
    lean_identity="""
∀ {Ω R : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] [NormedRing R] [NormedAlgebra ℝ R]
  [CompleteSpace R] [MeasurableSpace R] [BorelSpace R] [SecondCountableTopology R] (A : ℕ → Ω → R) (lam : ℝ),
  (∀ j, Measurable (A j)) → ProbabilityTheory.iIndepFun A μ → (∀ j, Integrable (A j) μ) → lam ≠ 0 →
  (∀ j, ∫ ω, A j ω ∂μ = lam • (1 : R)) → ∀ (p : ℝ), 1 < p → ∀ L : ℕ,
  ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (StreamTransport.gnorm A lam l m ω ^ p) ∂μ ≤
    ENNReal.ofReal ((p / (p - 1)) ^ (2 * p)) * ∫⁻ ω, ENNReal.ofReal (StreamTransport.gnorm A lam 0 L ω ^ p) ∂μ
""",
)

CLAIMS = (STREAM_TRANSPORT_PERTURBATION, STREAM_TRANSPORT_ROTATION_SUMMATION, STREAM_TRANSPORT_DOOB_INTERVALS)

__all__ = claim_exports(globals())
