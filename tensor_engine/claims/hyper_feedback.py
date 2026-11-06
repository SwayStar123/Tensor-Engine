"""Hyper-residual feedback claims (`Proofs/HyperFeedback/`): the exact expansion of a block stack's change in the
number of mixer-feedback passes, the executed block's secant split, and a certified truncation of the expansion."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "HyperFeedback"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.HyperFeedback.Expansion",
                                 "TensorEngine.Proofs.HyperFeedback.Secant",
                                 "TensorEngine.Proofs.HyperFeedback.Executed",
                                 "TensorEngine.Proofs.HyperFeedback.Truncation")
EXTRA_THEOREMS: tuple[str, ...] = (
    "HyperFeedback.quadratic_gram_hypotheses_witness", "HyperFeedback.hyperUpdate_hypotheses_witness",
    "HyperFeedback.truncation_hypotheses_witness")

_USED_BY = ("research context for the 2026-11-06 gain-1-cycle finding, not a rule: the squared norm of the change is a "
            "Gram polynomial in the pass marker z with signed cross terms; the finding's nonnegative mixture "
            "sum_k w_k y^(k mu/p) bounds the norm from above and equals it, with w_k = ||V_k||, only when the passes "
            "are aligned; z is not identified with y^(mu/p)")

HYPER_FEEDBACK_EXPANSION = Claim(
    name="hyper_feedback_expansion",
    used_by=_USED_BY,
    statement=("Blocks X_(l+1) = (A_l + z B_l) X_l + f_l, B_l the mixer feedback and z a marker, give X_L = "
               "sum_(k<=L) z^k V_(L,k) exactly, V_(L,k) the part with k feedback passes (zero for k > L). The squared "
               "norm of the change is sum_(i,j) <V_i, V_j> z^(i+j): a polynomial in z whose coefficients are path "
               "inner products, a positive semidefinite Gram form (cross terms may be negative); the coefficients "
               "are determined by the curve on any open interval of z. The norm is at most the nonnegative mixture "
               "sum_k |z|^k ||V_k||, with equality for z >= 0 when the V_k lie on a common ray (weights ||V_k||). "
               "For two parts, every Gram triple with ||V_0||^2 = A > 0, ||V_1||^2 = B and cross coefficient 2C, "
               "C^2 <= A B, is realised by some pair in R^2: nothing but the Gram constraint is forced on the cross "
               "term. The A_l, B_l are given operators; none is derived here for an engine mixer."),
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
  (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (V V' : ℕ → E) (L : ℕ)
    (lo hi : ℝ), lo < hi →
    (∀ z ∈ Set.Ioo lo hi,
      ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ ^ 2 =
        ‖∑ k ∈ Finset.range (L + 1), z ^ k • V' k‖ ^ 2) → ∀ s : ℕ,
    ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1),
        (if i + j = s then inner ℝ (V i) (V j) else 0) =
      ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1),
        if i + j = s then inner ℝ (V' i) (V' j) else 0) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (V : ℕ → E) (L : ℕ) (z : ℝ),
    (HyperFeedback.gramPolynomial V L).eval z = ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ ^ 2) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (V : ℕ → E) (L s : ℕ),
    (HyperFeedback.gramPolynomial V L).coeff s =
      ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1),
        if i + j = s then inner ℝ (V i) (V j) else 0) ∧
  (∀ {A B C : ℝ}, 0 < A → C ^ 2 ≤ A * B →
    ∃ U V : EuclideanSpace ℝ (Fin 2), ‖U‖ ^ 2 = A ∧ ‖V‖ ^ 2 = B ∧ inner ℝ U V = C) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (V : ℕ → E) (L : ℕ) (z : ℝ),
    ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ ≤ ∑ k ∈ Finset.range (L + 1), |z| ^ k * ‖V k‖) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (V : ℕ → E) (u : E),
    (∀ k, ∃ c : ℝ, 0 ≤ c ∧ V k = c • u) → ∀ (L : ℕ) {z : ℝ}, 0 ≤ z →
    ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ = ∑ k ∈ Finset.range (L + 1), z ^ k * ‖V k‖)
""",
)

HYPER_FEEDBACK_SECANT = Claim(
    name="hyper_feedback_secant",
    used_by=_USED_BY,
    statement=("A block `Ops.hyperUpdate` s X (M X) (c X) (b X) (`torch_ops.hyper_update`) with mixing M, write c "
               "and branch b read from the stream has, along a segment x + u D, derivative = transport plus write "
               "(M held, acting on D, plus the derivatives of c and b) + mixer feedback (the derivative of M acting "
               "on the stream). With M, c, b C^1, the change over the segment is the integrated transport-plus-write "
               "map plus the integrated feedback map, both applied to D. C^1 excludes ReLU branches, such as the MLP "
               "of the engine's mHC conformance graph, which are not differentiable at their kinks. For two "
               "executed stacks, D_(l+1) = (A_l + B_l) D_l + f_l, so D_L is the expansion at z = 1: A_l and B_l "
               "integrate the plus block's transport-plus-write and feedback parts along the segment from X-_l to "
               "X+_l, and f_l is the plus block minus the minus block at X-_l."),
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
  (∀ {n d : ℕ} (σ : ℕ → ℝ)
    (Mplus Mminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (cplus cminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → ℝ)
    (βplus βminus : ℕ → (Fin n → Fin d → ℝ) → Fin d → ℝ),
    (∀ l, ContDiff ℝ 1 (Mplus l)) → (∀ l, ContDiff ℝ 1 (cplus l)) →
    (∀ l, ContDiff ℝ 1 (βplus l)) →
    ∀ (Xplus Xminus : ℕ → Fin n → Fin d → ℝ),
    (∀ l, Xplus (l + 1) = Ops.hyperUpdate (σ l) (Xplus l) (Mplus l (Xplus l))
      (cplus l (Xplus l)) (βplus l (Xplus l))) →
    (∀ l, Xminus (l + 1) = Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
      (cminus l (Xminus l)) (βminus l (Xminus l))) → ∀ L : ℕ,
    ∃ P Q : ℕ → ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ),
      (∀ l, Continuous (P l) ∧ Continuous (Q l)) ∧
      (∀ l t U, P l t U = HyperFeedback.transportPart (σ l) (Mplus l (HyperFeedback.seg Xminus Xplus l t))
        (cplus l (HyperFeedback.seg Xminus Xplus l t))
        (fderiv ℝ (cplus l) (HyperFeedback.seg Xminus Xplus l t) U)
        (βplus l (HyperFeedback.seg Xminus Xplus l t))
        (fderiv ℝ (βplus l) (HyperFeedback.seg Xminus Xplus l t) U) U) ∧
      (∀ l t U, Q l t U = HyperFeedback.feedbackPart
        (fderiv ℝ (Mplus l) (HyperFeedback.seg Xminus Xplus l t) U) (HyperFeedback.seg Xminus Xplus l t)) ∧
      Xplus L - Xminus L =
        HyperFeedback.feedbackState (fun l => (HyperFeedback.secantOperator (P l) : _ →ₗ[ℝ] _))
          (fun l => (HyperFeedback.secantOperator (Q l) : _ →ₗ[ℝ] _))
          (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
              (cplus l (Xminus l)) (βplus l (Xminus l)) -
            Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
              (cminus l (Xminus l)) (βminus l (Xminus l)))
          (Xplus 0 - Xminus 0) L 1 ∧
      Xplus L - Xminus L =
        ∑ k ∈ Finset.range (L + 1),
          HyperFeedback.feedbackCoeff (fun l => (HyperFeedback.secantOperator (P l) : _ →ₗ[ℝ] _))
            (fun l => (HyperFeedback.secantOperator (Q l) : _ →ₗ[ℝ] _))
            (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
                (cplus l (Xminus l)) (βplus l (Xminus l)) -
              Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
                (cminus l (Xminus l)) (βminus l (Xminus l)))
            (Xplus 0 - Xminus 0) L k) ∧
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
               "in depth. Neither sum is derived for any engine stack, and a per-block b_l that does not shrink "
               "with depth makes sum b_l grow with L, giving no depth-uniform cutoff."),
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
    (z A0 B0 S0 : ℝ) (hz : 0 ≤ z) (hAs : ∑ l ∈ Finset.range L, (a l - 1) ≤ A0)
    (hBs : ∑ l ∈ Finset.range L, b l ≤ B0) (hS : ‖x‖ + ∑ l ∈ Finset.range L, ‖f l‖ ≤ S0),
    ‖HyperFeedback.feedbackState (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L z -
        ∑ k ∈ Finset.range (r + 1),
          z ^ k • HyperFeedback.feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      S0 * Real.exp (A0 + z * B0) * (z * B0) ^ (r + 1) / (r + 1).factorial)
""",
)

CLAIMS = (HYPER_FEEDBACK_EXPANSION, HYPER_FEEDBACK_SECANT, HYPER_FEEDBACK_TRUNCATION)

__all__ = claim_exports(globals())
