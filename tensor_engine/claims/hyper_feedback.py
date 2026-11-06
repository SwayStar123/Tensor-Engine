"""Hyper-residual feedback claims (`Proofs/HyperFeedback/`): the exact expansion of a block stack's change in the
number of mixer-feedback passes, the executed block's secant split, and a certified truncation of the expansion."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "HyperFeedback"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.HyperFeedback.Expansion",
                                 "TensorEngine.Proofs.HyperFeedback.Secant",
                                 "TensorEngine.Proofs.HyperFeedback.Executed",
                                 "TensorEngine.Proofs.HyperFeedback.Truncation")
# each instantiates its theorems' hypotheses (constant maps, the identity transport, zero feedback)
EXTRA_THEOREMS: tuple[str, ...] = (
    "HyperFeedback.curve_coeffs_hypotheses_witness", "HyperFeedback.quadratic_gram_hypotheses_witness",
    "HyperFeedback.hyperUpdate_hypotheses_witness", "HyperFeedback.stack_difference_hypotheses_witness",
    "HyperFeedback.truncation_hypotheses_witness")

_USED_BY = ("`hyper_residual`'s gain-1 cycle (findings 2026-11-06, `crossover.CYCLE_RATE`): a row there is a "
            "mixture over the number of passes round the cycle, set by path inner products, not by the exponents; "
            "this is why its law is reported undetermined and the mixture fitted (todo 27)")

HYPER_FEEDBACK_EXPANSION = Claim(
    name="hyper_feedback_expansion",
    used_by=_USED_BY,
    statement=("Blocks X_(l+1) = (A_l + z B_l) X_l + f_l, B_l the mixer feedback and z a marker, give X_L = "
               "sum_(k<=L) z^k V_(L,k) exactly, V_(L,k) the part with k feedback passes (zero for k > L). The squared "
               "norm of the change is sum_(i,j) <V_i, V_j> z^(i+j): a polynomial in z whose coefficients are path "
               "inner products, a positive semidefinite Gram form (cross terms may be negative); the coefficients "
               "are determined by the curve on any open interval of z. Every Gram triple (A, B, C) with A > 0, "
               "B >= 0, C^2 <= A B, so the constant, leading and cross coefficients of a two-part tie, is realised "
               "by some pair of vectors: nothing but that Gram constraint is forced on the cross term. The A_l, B_l "
               "are given operators; none is derived here for an engine mixer."),
    terms=(),
    lean_identity="""
(∀ {E : Type*} [AddCommGroup E] [Module ℝ E] (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E) (x : E) (L : ℕ) (z : ℝ),
    HyperFeedback.feedbackState A B f x L z =
      ∑ k ∈ Finset.range (L + 1), z ^ k • HyperFeedback.feedbackCoeff A B f x L k) ∧
  (∀ {E : Type*} [AddCommGroup E] [Module ℝ E] (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E) (x : E) {L k : ℕ},
    L < k → HyperFeedback.feedbackCoeff A B f x L k = 0) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (V : ℕ → E) (L : ℕ) (z : ℝ),
    ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ ^ 2 =
      ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1), inner ℝ (V i) (V j) * z ^ (i + j)) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (V : ℕ → E) (a : ℕ → ℝ) (L : ℕ),
    0 ≤ ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1), a i * a j * inner ℝ (V i) (V j)) ∧
  (∀ (N : ℕ) (h h' : ℕ → ℝ) (lo hi : ℝ), lo < hi →
    (∀ z ∈ Set.Ioo lo hi,
      ∑ s ∈ Finset.range (N + 1), h s * z ^ s = ∑ s ∈ Finset.range (N + 1), h' s * z ^ s) →
    ∀ s ≤ N, h s = h' s) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (U V : E) (z : ℝ),
    ‖U + z • V‖ ^ 2 = ‖U‖ ^ 2 + 2 * inner ℝ U V * z + ‖V‖ ^ 2 * z ^ 2) ∧
  (∀ {A B C : ℝ}, 0 < A → 0 ≤ B → C ^ 2 ≤ A * B →
    ∃ U V : EuclideanSpace ℝ (Fin 2), ‖U‖ ^ 2 = A ∧ ‖V‖ ^ 2 = B ∧ inner ℝ U V = C)
""",
)

HYPER_FEEDBACK_SECANT = Claim(
    name="hyper_feedback_secant",
    used_by=_USED_BY,
    statement=("A block `Ops.hyperUpdate` s X (M X) (c X) (b X) (`torch_ops.hyper_update`) with C^1 mixing M, write c "
               "and branch b read from the stream has, along a segment x + u D, derivative = transport plus write "
               "(M held, acting on D, plus the derivatives of c and b) + mixer feedback (the derivative of M acting "
               "on the stream); so the change over the segment is the integrated transport-plus-write map plus the "
               "integrated feedback map, both applied to D. Stacks whose step differences satisfy "
               "D_(l+1) = (A_l + B_l) D_l + f_l then have D_L = the expansion at z = 1: the sum over k of the "
               "k-feedback-pass parts. A_l, B_l are the secant operators of the two executed trajectories."),
    terms=(),
    lean_identity="""
(∀ {n d : ℕ} (σ : ℝ) (M : (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (c : (Fin n → Fin d → ℝ) → Fin n → ℝ) (β : (Fin n → Fin d → ℝ) → Fin d → ℝ)
    (M' : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin n → ℝ))
    (c' : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → ℝ))
    (β' : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) →L[ℝ] (Fin d → ℝ)),
    (∀ X, HasFDerivAt M (M' X) X) → (∀ X, HasFDerivAt c (c' X) X) → (∀ X, HasFDerivAt β (β' X) X) →
    ∀ (x Δ : Fin n → Fin d → ℝ) (t : ℝ),
    HasDerivAt (fun u : ℝ => Ops.hyperUpdate σ (x + u • Δ) (M (x + u • Δ)) (c (x + u • Δ)) (β (x + u • Δ)))
      (HyperFeedback.transportPart σ (M (x + t • Δ)) (c (x + t • Δ)) (c' (x + t • Δ) Δ) (β (x + t • Δ))
          (β' (x + t • Δ) Δ) Δ +
        HyperFeedback.feedbackPart (M' (x + t • Δ) Δ) (x + t • Δ)) t) ∧
  (∀ {n d : ℕ} (σ : ℝ) (M : (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (c : (Fin n → Fin d → ℝ) → Fin n → ℝ) (β : (Fin n → Fin d → ℝ) → Fin d → ℝ),
    ContDiff ℝ 1 M → ContDiff ℝ 1 c → ContDiff ℝ 1 β → ∀ (x Δ : Fin n → Fin d → ℝ),
    ∃ P Q : ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ),
      Continuous P ∧ Continuous Q ∧
      (∀ t U, P t U = HyperFeedback.transportPart σ (M (x + t • Δ)) (c (x + t • Δ))
          (fderiv ℝ c (x + t • Δ) U) (β (x + t • Δ)) (fderiv ℝ β (x + t • Δ) U) U) ∧
      (∀ t U, Q t U = HyperFeedback.feedbackPart (fderiv ℝ M (x + t • Δ) U) (x + t • Δ)) ∧
      Ops.hyperUpdate σ (x + Δ) (M (x + Δ)) (c (x + Δ)) (β (x + Δ)) -
          Ops.hyperUpdate σ x (M x) (c x) (β x) =
        HyperFeedback.secantOperator P Δ + HyperFeedback.secantOperator Q Δ) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (Xplus Xminus : ℕ → E)
    (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E),
    (∀ l, Xplus (l + 1) - Xminus (l + 1) = (A l + B l) (Xplus l - Xminus l) + f l) →
    ∀ L, Xplus L - Xminus L = HyperFeedback.feedbackState A B f (Xplus 0 - Xminus 0) L 1) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (Xplus Xminus : ℕ → E)
    (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E),
    (∀ l, Xplus (l + 1) - Xminus (l + 1) = (A l + B l) (Xplus l - Xminus l) + f l) → ∀ L : ℕ,
    Xplus L - Xminus L =
      ∑ k ∈ Finset.range (L + 1), HyperFeedback.feedbackCoeff A B f (Xplus 0 - Xminus 0) L k)
""",
)

HYPER_FEEDBACK_TRUNCATION = Claim(
    name="hyper_feedback_truncation",
    used_by=_USED_BY + ("; a theory-only cutoff on the pass count needs a derived cumulative feedback gain, which the "
                        "engine does not have for any mixer"),
    statement=("Assume ||A_l|| <= a_l with a_l >= 1 and ||B_l|| <= b_l (hypotheses: no such bound is derived for any "
               "engine mixer). With S = ||x|| + sum ||f_l||, P = prod a_l and lambda = sum b_l / a_l, the part with "
               "k feedback passes has norm at most S P lambda^k / k!, and for z >= 0 truncating the expansion after "
               "r passes errs by at most S P e^(z lambda) (z lambda)^(r+1) / (r+1)!. If sum (a_l - 1) <= A0, "
               "sum b_l <= B0 and S <= S0, the error is at most S0 e^(A0 + z B0) (z B0)^(r+1) / (r+1)!, uniformly "
               "in depth. That bound needs the sums bounded uniformly in depth; a per-block size b_l that does not "
               "shrink with depth gives sum b_l growing with L, so no such cutoff (a remark, not proved)."),
    terms=(),
    lean_identity="""
(∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E)
    (a b : ℕ → ℝ) (ha1 : ∀ l, 1 ≤ a l) (hA : ∀ l, ‖A l‖ ≤ a l) (hB : ∀ l, ‖B l‖ ≤ b l) (L k : ℕ),
    ‖HyperFeedback.feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      (‖x‖ + ∑ l ∈ Finset.range L, ‖f l‖) * (∏ l ∈ Finset.range L, a l) *
        (∑ l ∈ Finset.range L, b l / a l) ^ k / k.factorial) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E)
    (a b : ℕ → ℝ) (ha1 : ∀ l, 1 ≤ a l) (hA : ∀ l, ‖A l‖ ≤ a l) (hB : ∀ l, ‖B l‖ ≤ b l) (L r : ℕ) (z : ℝ)
    (hz : 0 ≤ z),
    ‖HyperFeedback.feedbackState (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L z -
        ∑ k ∈ Finset.range (r + 1),
          z ^ k • HyperFeedback.feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      (‖x‖ + ∑ l ∈ Finset.range L, ‖f l‖) * (∏ l ∈ Finset.range L, a l) *
        Real.exp (z * ∑ l ∈ Finset.range L, b l / a l) *
        (z * ∑ l ∈ Finset.range L, b l / a l) ^ (r + 1) / (r + 1).factorial) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E)
    (a b : ℕ → ℝ) (ha1 : ∀ l, 1 ≤ a l) (hA : ∀ l, ‖A l‖ ≤ a l) (hB : ∀ l, ‖B l‖ ≤ b l) (L r : ℕ)
    (z A0 B0 S0 : ℝ) (hz : 0 ≤ z) (hb0 : ∀ l, 0 ≤ b l) (hAs : ∑ l ∈ Finset.range L, (a l - 1) ≤ A0)
    (hBs : ∑ l ∈ Finset.range L, b l ≤ B0) (hS : ‖x‖ + ∑ l ∈ Finset.range L, ‖f l‖ ≤ S0),
    ‖HyperFeedback.feedbackState (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L z -
        ∑ k ∈ Finset.range (r + 1),
          z ^ k • HyperFeedback.feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      S0 * Real.exp (A0 + z * B0) * (z * B0) ^ (r + 1) / (r + 1).factorial)
""",
)

CLAIMS = (HYPER_FEEDBACK_EXPANSION, HYPER_FEEDBACK_SECANT, HYPER_FEEDBACK_TRUNCATION)

__all__ = claim_exports(globals())
