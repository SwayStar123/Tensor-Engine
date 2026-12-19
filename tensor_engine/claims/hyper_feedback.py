"""Hyper-residual feedback claims (`Proofs/HyperFeedback/`): the exact expansion of a block stack's change in the
number of mixer-feedback passes, the executed block's secant split, and a certified truncation of the expansion."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "HyperFeedback"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops.Sinkhorn", "TensorEngine.Proofs.HyperFeedback.Executed",
                                 "TensorEngine.Proofs.HyperFeedback.Rms")
EXTRA_THEOREMS: tuple[str, ...] = (
    "HyperFeedback.quadratic_gram_hypotheses_witness", "HyperFeedback.hyperUpdate_hypotheses_witness",
    "HyperFeedback.truncation_hypotheses_witness")

_USED_BY = ("research context for the 2026-11-06 gain-1-cycle finding, not a rule: the engine's row is a law in y, and "
            "the pass marker z is not identified with y^(mu/p); the expansion in z bounds the state's norm and RMS by "
            "the nonnegative mixture sum_k |z|^k ||V_k||, with equality on a common ray")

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
               "term. On the stream state (n streams of d features, carrying the sup norm), the Gram statements hold "
               "for its RMS, sqrt((1/(n d)) sum of squared entries): RMS^2 of the expansion is (1/(n d)) times the "
               "Gram polynomial of its coefficients in the entrywise l2 view, RMS is at most sum_k |z|^k RMS(V_k), "
               "with equality for z >= 0 on a common ray. On two executed `Ops.hyperUpdate` stacks (A_l, B_l the "
               "secant operators of `hyper_feedback_secant`), the RMS of their difference is at most the sum of its "
               "feedback-pass parts' RMS, with equality when the parts lie on a common ray. Otherwise the A_l, B_l "
               "are given operators, and no bound on them is derived here for an engine mixer."),
    terms=(),
    lean_identity="""
(∀ {E : Type*} [AddCommGroup E] [Module ℝ E] (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E) (x : E) (L : ℕ) (z : ℝ),
    HyperFeedback.feedbackState A B f x L z =
      ∑ k ∈ Finset.range (L + 1), z ^ k • HyperFeedback.feedbackCoeff A B f x L k) ∧
  (∀ {E : Type*} [AddCommGroup E] [Module ℝ E] (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E) (x : E) {L k : ℕ},
    ∀ (hd_excess_passes : L < k), HyperFeedback.feedbackCoeff A B f x L k = 0) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (V : ℕ → E) (L : ℕ) (z : ℝ),
    ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ ^ 2 =
      ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1), inner ℝ (V i) (V j) * z ^ (i + j)) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (V : ℕ → E) (a : ℕ → ℝ) (L : ℕ),
    0 ≤ ∑ i ∈ Finset.range (L + 1), ∑ j ∈ Finset.range (L + 1), a i * a j * inner ℝ (V i) (V j)) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (V V' : ℕ → E) (L : ℕ)
    (lo hi : ℝ), ∀ (hd_open_interval : lo < hi),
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
    ‖∑ k ∈ Finset.range (L + 1), z ^ k • V k‖ = ∑ k ∈ Finset.range (L + 1), z ^ k * ‖V k‖) ∧
  (∀ {n d : ℕ} (A B : ℕ → (Fin n → Fin d → ℝ) →ₗ[ℝ] (Fin n → Fin d → ℝ)) (f : ℕ → Fin n → Fin d → ℝ)
    (x : Fin n → Fin d → ℝ) (L : ℕ) (z : ℝ),
    HyperFeedback.stateRMS (HyperFeedback.feedbackState A B f x L z) ^ 2 =
      (HyperFeedback.gramPolynomial
        (fun k => HyperFeedback.l2State (HyperFeedback.feedbackCoeff A B f x L k)) L).eval z / (n * d)) ∧
  (∀ {n d : ℕ} (A B : ℕ → (Fin n → Fin d → ℝ) →ₗ[ℝ] (Fin n → Fin d → ℝ)) (f : ℕ → Fin n → Fin d → ℝ)
    (x : Fin n → Fin d → ℝ) (L : ℕ) (z : ℝ),
    HyperFeedback.stateRMS (HyperFeedback.feedbackState A B f x L z) ≤
      ∑ k ∈ Finset.range (L + 1), |z| ^ k * HyperFeedback.stateRMS (HyperFeedback.feedbackCoeff A B f x L k)) ∧
  (∀ {n d : ℕ} (A B : ℕ → (Fin n → Fin d → ℝ) →ₗ[ℝ] (Fin n → Fin d → ℝ)) (f : ℕ → Fin n → Fin d → ℝ)
    (x u : Fin n → Fin d → ℝ) (L : ℕ),
    (∀ k, ∃ c : ℝ, 0 ≤ c ∧ HyperFeedback.feedbackCoeff A B f x L k = c • u) → ∀ {z : ℝ}, 0 ≤ z →
    HyperFeedback.stateRMS (HyperFeedback.feedbackState A B f x L z) =
      ∑ k ∈ Finset.range (L + 1), z ^ k * HyperFeedback.stateRMS (HyperFeedback.feedbackCoeff A B f x L k)) ∧
  (∀ {n d : ℕ} (σ : ℕ → ℝ)
    (Mplus Mminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (cplus cminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → ℝ)
    (βplus βminus : ℕ → (Fin n → Fin d → ℝ) → Fin d → ℝ),
    (∀ l, ContDiff ℝ 1 (Mplus l)) → (∀ l, ContDiff ℝ 1 (cplus l)) →
    (∀ l, ContDiff ℝ 1 (βplus l)) →
    ∀ (Xplus Xminus : ℕ → Fin n → Fin d → ℝ),
    ∀ (hd_layer_step : ∀ l, Xplus (l + 1) = Ops.hyperUpdate (σ l) (Xplus l) (Mplus l (Xplus l))
      (cplus l (Xplus l)) (βplus l (Xplus l))),
    ∀ (hd_layer_step : ∀ l, Xminus (l + 1) = Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
      (cminus l (Xminus l)) (βminus l (Xminus l))), ∀ L : ℕ,
    ∃ P Q : ℕ → ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ),
      (∀ l, Continuous (P l) ∧ Continuous (Q l)) ∧
      (∀ l t U, P l t U = HyperFeedback.transportPart (σ l) (Mplus l (HyperFeedback.seg Xminus Xplus l t))
        (cplus l (HyperFeedback.seg Xminus Xplus l t))
        (fderiv ℝ (cplus l) (HyperFeedback.seg Xminus Xplus l t) U)
        (βplus l (HyperFeedback.seg Xminus Xplus l t))
        (fderiv ℝ (βplus l) (HyperFeedback.seg Xminus Xplus l t) U) U) ∧
      (∀ l t U, Q l t U = HyperFeedback.feedbackPart
        (fderiv ℝ (Mplus l) (HyperFeedback.seg Xminus Xplus l t) U) (HyperFeedback.seg Xminus Xplus l t)) ∧
      HyperFeedback.stateRMS (Xplus L - Xminus L) ≤
        ∑ k ∈ Finset.range (L + 1), HyperFeedback.stateRMS (HyperFeedback.feedbackCoeff (fun l => (HyperFeedback.secantOperator (P l) : _ →ₗ[ℝ] _))
          (fun l => (HyperFeedback.secantOperator (Q l) : _ →ₗ[ℝ] _))
          (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
            (cplus l (Xminus l)) (βplus l (Xminus l)) -
          Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
            (cminus l (Xminus l)) (βminus l (Xminus l)))
          (Xplus 0 - Xminus 0) L k) ∧
      ∀ u : Fin n → Fin d → ℝ, (∀ k, ∃ c : ℝ, 0 ≤ c ∧
          HyperFeedback.feedbackCoeff (fun l => (HyperFeedback.secantOperator (P l) : _ →ₗ[ℝ] _))
          (fun l => (HyperFeedback.secantOperator (Q l) : _ →ₗ[ℝ] _))
          (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
            (cplus l (Xminus l)) (βplus l (Xminus l)) -
          Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
            (cminus l (Xminus l)) (βminus l (Xminus l)))
          (Xplus 0 - Xminus 0) L k = c • u) →
        HyperFeedback.stateRMS (Xplus L - Xminus L) =
          ∑ k ∈ Finset.range (L + 1), HyperFeedback.stateRMS (HyperFeedback.feedbackCoeff (fun l => (HyperFeedback.secantOperator (P l) : _ →ₗ[ℝ] _))
          (fun l => (HyperFeedback.secantOperator (Q l) : _ →ₗ[ℝ] _))
          (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
            (cplus l (Xminus l)) (βplus l (Xminus l)) -
          Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
            (cminus l (Xminus l)) (βminus l (Xminus l)))
          (Xplus 0 - Xminus 0) L k))
""",
)

HYPER_FEEDBACK_SECANT = Claim(
    name="hyper_feedback_secant",
    used_by=_USED_BY,
    statement=("A block `Ops.hyperUpdate` s X (M X) (c X) (b X) (`torch_ops.hyper_update`) with mixing M, write c "
               "and branch b read from the stream has, along a segment x + u D, derivative = transport plus write "
               "(M held, acting on D, plus the derivatives of c and b) + mixer feedback (the derivative of M acting "
               "on the stream). With M, c, b C^1, the change over the segment is the integrated transport-plus-write "
               "map plus the integrated feedback map, both applied to D. The executed Sinkhorn `Ops.sinkhorn` "
               "(`torch_ops.sinkhorn`) is C^k in its logits for eps >= 0 (its softmax's max shift cancels), so a "
               "Sinkhorn mixing is C^1 when its logit map is; that is not proved for any engine graph. C^1 excludes "
               "ReLU branches, such as the MLP of the engine's mHC conformance graph, which are not differentiable "
               "at their kinks. For two "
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
    ∀ (hd_layer_step : ∀ l, Xplus (l + 1) = Ops.hyperUpdate (σ l) (Xplus l) (Mplus l (Xplus l))
      (cplus l (Xplus l)) (βplus l (Xplus l))),
    ∀ (hd_layer_step : ∀ l, Xminus (l + 1) = Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
      (cminus l (Xminus l)) (βminus l (Xminus l))), ∀ L : ℕ,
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
    ∀ (hd_forced_response : ∀ l, Xplus (l + 1) - Xminus (l + 1) = (A l + B l) (Xplus l - Xminus l) + f l),
    ∀ L, Xplus L - Xminus L = HyperFeedback.feedbackState A B f (Xplus 0 - Xminus 0) L 1) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (Xplus Xminus : ℕ → E)
    (A B : ℕ → E →ₗ[ℝ] E) (f : ℕ → E),
    ∀ (hd_forced_response : ∀ l, Xplus (l + 1) - Xminus (l + 1) = (A l + B l) (Xplus l - Xminus l) + f l), ∀ L : ℕ,
    Xplus L - Xminus L =
      ∑ k ∈ Finset.range (L + 1), HyperFeedback.feedbackCoeff A B f (Xplus 0 - Xminus 0) L k) ∧
  (∀ {n : ℕ} {k : WithTop ℕ∞} (iters : ℕ) {eps : ℝ} (hf_sinkhorn_epsilon : 0 ≤ eps),
    ContDiff ℝ k (Ops.sinkhorn (n := n) iters eps))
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
               "in depth. A secant operator's norm is at most the sup over [0, 1] of its integrand's norms, so for two "
               "executed `Ops.hyperUpdate` stacks the truncation bound holds with a_l = max(1, sup_t ||P_l(t)||) and b_l = "
               "sup_t ||Q_l(t)||, the sups of the plus block's transport-plus-write and feedback part norms on the "
               "segment from X-_l to X+_l (finite by continuity; sup norm on the state). Neither sum is derived for "
               "any engine stack, and a per-block b_l that does not shrink with depth makes sum b_l grow with L, "
               "giving no depth-uniform cutoff."),
    terms=(),
    lean_identity="""
(∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E)
    (a b : ℕ → ℝ) (ha1 : ∀ l, 1 ≤ a l)
    (hd_norm_envelope : ∀ l, ‖A l‖ ≤ a l) (hd_norm_envelope : ∀ l, ‖B l‖ ≤ b l) (L k : ℕ),
    ‖HyperFeedback.feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      (‖x‖ + ∑ l ∈ Finset.range L, ‖f l‖) * (∏ l ∈ Finset.range L, a l) *
        (∑ l ∈ Finset.range L, b l / a l) ^ k / k.factorial) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E)
    (a b : ℕ → ℝ) (ha1 : ∀ l, 1 ≤ a l)
    (hd_norm_envelope : ∀ l, ‖A l‖ ≤ a l) (hd_norm_envelope : ∀ l, ‖B l‖ ≤ b l) (L r : ℕ) (z : ℝ)
    (hz : 0 ≤ z),
    ‖HyperFeedback.feedbackState (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L z -
        ∑ k ∈ Finset.range (r + 1),
          z ^ k • HyperFeedback.feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      (‖x‖ + ∑ l ∈ Finset.range L, ‖f l‖) * (∏ l ∈ Finset.range L, a l) *
        Real.exp (z * ∑ l ∈ Finset.range L, b l / a l) *
        (z * ∑ l ∈ Finset.range L, b l / a l) ^ (r + 1) / (r + 1).factorial) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (A B : ℕ → E →L[ℝ] E) (f : ℕ → E) (x : E)
    (a b : ℕ → ℝ) (ha1 : ∀ l, 1 ≤ a l)
    (hd_norm_envelope : ∀ l, ‖A l‖ ≤ a l) (hd_norm_envelope : ∀ l, ‖B l‖ ≤ b l) (L r : ℕ)
    (z A0 B0 S0 : ℝ) (hz : 0 ≤ z) (hd_feedback_budget : ∑ l ∈ Finset.range L, (a l - 1) ≤ A0)
    (hd_feedback_budget : ∑ l ∈ Finset.range L, b l ≤ B0) (hd_norm_envelope : ‖x‖ + ∑ l ∈ Finset.range L, ‖f l‖ ≤ S0),
    ‖HyperFeedback.feedbackState (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L z -
        ∑ k ∈ Finset.range (r + 1),
          z ^ k • HyperFeedback.feedbackCoeff (fun l => (A l : E →ₗ[ℝ] E)) (fun l => (B l : E →ₗ[ℝ] E)) f x L k‖ ≤
      S0 * Real.exp (A0 + z * B0) * (z * B0) ^ (r + 1) / (r + 1).factorial) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (P : ℝ → E →L[ℝ] E) {C : ℝ},
    (∀ t ∈ Set.Icc (0 : ℝ) 1, ‖P t‖ ≤ C) → ‖HyperFeedback.secantOperator P‖ ≤ C) ∧
  (∀ {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (P : ℝ → E →L[ℝ] E), Continuous P →
    ‖HyperFeedback.secantOperator P‖ ≤ HyperFeedback.segmentSup P) ∧
  (∀ {n d : ℕ} (σ : ℕ → ℝ)
    (Mplus Mminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (cplus cminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → ℝ)
    (βplus βminus : ℕ → (Fin n → Fin d → ℝ) → Fin d → ℝ),
    (∀ l, ContDiff ℝ 1 (Mplus l)) → (∀ l, ContDiff ℝ 1 (cplus l)) →
    (∀ l, ContDiff ℝ 1 (βplus l)) →
    ∀ (Xplus Xminus : ℕ → Fin n → Fin d → ℝ),
    ∀ (hd_layer_step : ∀ l, Xplus (l + 1) = Ops.hyperUpdate (σ l) (Xplus l) (Mplus l (Xplus l))
      (cplus l (Xplus l)) (βplus l (Xplus l))),
    ∀ (hd_layer_step : ∀ l, Xminus (l + 1) = Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
      (cminus l (Xminus l)) (βminus l (Xminus l))), ∀ L : ℕ,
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
      ∀ (r : ℕ) (z : ℝ), 0 ≤ z →
        ‖HyperFeedback.feedbackState (fun l => (HyperFeedback.secantOperator (P l) : _ →ₗ[ℝ] _))
            (fun l => (HyperFeedback.secantOperator (Q l) : _ →ₗ[ℝ] _))
            (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
                (cplus l (Xminus l)) (βplus l (Xminus l)) -
              Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
                (cminus l (Xminus l)) (βminus l (Xminus l)))
            (Xplus 0 - Xminus 0) L z -
          ∑ k ∈ Finset.range (r + 1), z ^ k •
            HyperFeedback.feedbackCoeff (fun l => (HyperFeedback.secantOperator (P l) : _ →ₗ[ℝ] _))
              (fun l => (HyperFeedback.secantOperator (Q l) : _ →ₗ[ℝ] _))
              (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
                  (cplus l (Xminus l)) (βplus l (Xminus l)) -
                Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
                  (cminus l (Xminus l)) (βminus l (Xminus l)))
              (Xplus 0 - Xminus 0) L k‖ ≤
          (‖Xplus 0 - Xminus 0‖ + ∑ l ∈ Finset.range L,
              ‖Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l)) (cplus l (Xminus l))
                  (βplus l (Xminus l)) -
                Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l)) (cminus l (Xminus l))
                  (βminus l (Xminus l))‖) *
            (∏ l ∈ Finset.range L, max 1 (HyperFeedback.segmentSup (P l))) *
            Real.exp (z * ∑ l ∈ Finset.range L,
              HyperFeedback.segmentSup (Q l) / max 1 (HyperFeedback.segmentSup (P l))) *
            (z * ∑ l ∈ Finset.range L,
              HyperFeedback.segmentSup (Q l) / max 1 (HyperFeedback.segmentSup (P l))) ^ (r + 1) /
              (r + 1).factorial)
""",
)

CLAIMS = (HYPER_FEEDBACK_EXPANSION, HYPER_FEEDBACK_SECANT, HYPER_FEEDBACK_TRUNCATION)

__all__ = claim_exports(globals())
