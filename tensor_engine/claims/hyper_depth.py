"""Multi-stream depth claims (`Proofs/HyperDepth/`): the executed Sinkhorn mixer leaks mass, so the executed
`Ops.hyperUpdate` stack contracts in the sup norm; under bounded logits its column defect is at most 4 exp(8 H) eps,
which, with an assumed contraction and stream radius, bounds disagreement and (given a derivative bound) feedback."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "HyperDepth"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops.Sinkhorn", "TensorEngine.Proofs.HyperDepth.Stack")
# a lazy doubly stochastic mixer (not Sinkhorn: zero column defect) with the mixer's scale derivative instantiates the
# generic stack lemmas; zero logits instantiate the executed disagreement bound with a nonzero defect term
EXTRA_THEOREMS: tuple[str, ...] = ("HyperDepth.depth_scaled_stack_witness", "HyperDepth.sinkhorn_zero_logit_witness")

SINKHORN_LEAKAGE = Claim(
    name="sinkhorn_leakage",
    used_by=("a special case of the \"Sinkhorn leakage over depth\" assumption (primitives/sinkhorn.py `_leakage`, "
             "iters >= 2); no rule reads it"),
    statement=("For at least two iterations and any logits, every column sum of the executed mixer is at most "
               "n/(n+eps), so each column leaks at least eps/(n+eps) of a copy-constant stream."),
    terms=(),
    lean_identity="""
∀ {n iters : ℕ} {eps : ℝ}, 1 ≤ n → 0 < eps → 2 ≤ iters → ∀ (Z : Fin n → Fin n → ℝ) (j : Fin n),
  ∑ i, Ops.sinkhorn iters eps Z i j ≤ (n : ℝ) / (n + eps)
""",
)

SINKHORN_STACK_SUP = Claim(
    name="sinkhorn_stack_sup",
    used_by=("a special case of the \"Sinkhorn leakage over depth\" assumption (primitives/sinkhorn.py `_leakage`, "
             "its \"only if\"); no rule reads it"),
    statement=("Executed stack: with mixers Ops.sinkhorn iters eps Z_l (eps > 0, iters >= 2, any logits) the "
               "sup norm of the streams obeys |X_l| <= q^l |X_0| + sum_{j<l} q^(l-1-j) |write_j|, "
               "q = n/(n+eps), and, writes bounded by W, |X_l| <= q^l |X_0| + W (n+eps)/eps (gpt-6-pro p21 "
               "Lemma 2). So the stream collapses once eps L / n -> infinity and W n / eps -> 0 (any depth-scaled "
               "write at fixed eps, not if eps shrinks with depth); the factor is large: (n+eps)/eps ~ 4.0e6 at the "
               "default eps = 1e-6 with n = 4 streams (mHC), and the bound halves a write-free stream in "
               "ln 2 / ln(1+eps/n) ~ 2.8e6 blocks; executed column sums measure 1 - eps (|Z| <= 1, float64), not "
               "n/(n+eps), so a copy-constant stream halves about n = 4 times sooner (~6.9e5 blocks)."),
    terms=(),
    lean_identity="""
(∀ {n d iters : ℕ} {eps σ : ℝ}, 0 < eps → 2 ≤ iters → ∀ (Z : ℕ → Fin n → Fin n → ℝ)
    (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ),
    (∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)) →
    ∀ l, ‖X l‖ ≤ ((n : ℝ) / (n + eps)) ^ l * ‖X 0‖ +
      ∑ j ∈ Finset.range l, ((n : ℝ) / (n + eps)) ^ (l - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖) ∧
  (∀ {n d iters : ℕ} {eps σ : ℝ}, 0 < eps → 2 ≤ iters → ∀ (Z : ℕ → Fin n → Fin n → ℝ)
    (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (W : ℝ),
    (∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)) →
    (∀ j, ‖fun k r => σ * (c j k * b j r)‖ ≤ W) →
    ∀ l, ‖X l‖ ≤ ((n : ℝ) / (n + eps)) ^ l * ‖X 0‖ + W * ((n + eps) / eps))
""",
)

SINKHORN_STACK_CONSENSUS = Claim(
    name="sinkhorn_stack_consensus",
    conditional_on=("the feedback operator's norm bound (not from the Sinkhorn Jacobian)",),
    used_by="nothing reads it",
    statement=("Executed stack, bounded logits |Z| <= H with 4 exp(8 H) eps <= 1, iters >= 2: every column sum of "
               "Ops.sinkhorn is within delta = 4 exp(8 H) eps of one (proved from SINKHORN_EXECUTED's pre-final "
               "floor); at eps = 1e-6 the hypothesis allows H <= ln(1/(4 eps))/8 ~ 1.55, where delta ~ 1 and the "
               "bound is vacuous; delta <= 0.01 needs H <= ln(0.01/(4 eps))/8 ~ 0.98. "
               "If the mixers' transposes contract zero-sum vectors by 1 - g h_beta (assumed, undischarged: "
               "sinkhorn_entries_uniform's entry floor gives a Doeblin contraction in the oscillation norm, not "
               "this l2 one), the streams' sup norm stays <= R and centred writes are <= h_gamma W0, the "
               "disagreement obeys pointwise and depth-summed bounds with per-block forcing "
               "h_gamma W0 + sqrt(n d) delta R. The defect term is O(eps) only if R = O(1) comes from elsewhere: "
               "SINKHORN_STACK_SUP's radius ~ |X_0| + W (n+eps)/eps makes delta R ~ 4 exp(8 H) W (n+eps), O(W) and "
               "eps-free. Given an arbitrary Dm with zero column sums and operator norm DM alpha h_beta on zero-sum "
               "vectors (hop; not derived from the Sinkhorn Jacobian), the summed feedback through Dm is at most "
               "DM alpha / g times the summed bound. Witness (HyperDepth.sinkhorn_zero_logit_witness): at zero logits "
               "the executed mixer has equal entries, so it annihilates zero-sum vectors (the contraction holds for "
               "any g h_beta <= 1), its column defect is >= eps/(n+eps) > 0, and with a centred nonzero write and "
               "SINKHORN_STACK_SUP's radius the forcing sqrt(n d) 4 eps R is positive."),
    terms=(),
    lean_identity="""
(∀ {n iters : ℕ} {eps H : ℝ}, 1 ≤ n → 2 ≤ iters → 0 ≤ eps → 4 * Real.exp (8 * H) * eps ≤ 1 →
    ∀ (Z : Fin n → Fin n → ℝ), (∀ i j, |Z i j| ≤ H) →
    ∀ j, |∑ i, Ops.sinkhorn iters eps Z i j - 1| ≤ 4 * Real.exp (8 * H) * eps) ∧
  (∀ {n d iters : ℕ} (L : ℕ) {eps H : ℝ}, 1 ≤ n → 2 ≤ iters → 0 ≤ eps → 4 * Real.exp (8 * H) * eps ≤ 1 →
    ∀ (Z : ℕ → Fin n → Fin n → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
      (σ g hβ hγ W0 R : ℝ),
    (∀ l i j, |Z l i j| ≤ H) → 0 < g → 0 < hβ → g * hβ ≤ 1 → 0 ≤ W0 → 0 ≤ hγ → (∀ l, ‖X l‖ ≤ R) →
    (∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)) →
    (∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Ops.sinkhorn iters eps (Z l) j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2) →
    (∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) →
    (∀ l ≤ L, HyperDepth.frob (HyperDepth.dev (X l)) ≤ (1 - g * hβ) ^ l * HyperDepth.frob (HyperDepth.dev (X 0)) +
        (hγ * W0 + Real.sqrt n * Real.sqrt d * (4 * Real.exp (8 * H) * eps * R)) / (g * hβ)) ∧
      hβ * ∑ l ∈ Finset.range L, HyperDepth.frob (HyperDepth.dev (X l)) ≤
        (HyperDepth.frob (HyperDepth.dev (X 0)) +
          L * (hγ * W0 + Real.sqrt n * Real.sqrt d * (4 * Real.exp (8 * H) * eps * R))) / g) ∧
  (∀ {n d iters : ℕ} (L : ℕ) {eps H : ℝ}, 1 ≤ n → 2 ≤ iters → 0 ≤ eps → 4 * Real.exp (8 * H) * eps ≤ 1 →
    ∀ (Z : ℕ → Fin n → Fin n → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (Dm : ℕ → Fin n → Fin n → ℝ)
      (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 R DM α : ℝ),
    (∀ l i j, |Z l i j| ≤ H) → 0 < g → 0 < hβ → g * hβ ≤ 1 → 0 ≤ DM * α → (∀ l, ‖X l‖ ≤ R) →
    (∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)) →
    (∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Ops.sinkhorn iters eps (Z l) j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2) →
    (∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) →
    (∀ l k, ∑ j, Dm l j k = 0) →
    (∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2) →
    ∑ l ∈ Finset.range L, HyperDepth.frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (HyperDepth.frob (HyperDepth.dev (X 0)) +
        L * (hγ * W0 + Real.sqrt n * Real.sqrt d * (4 * Real.exp (8 * H) * eps * R))))
""",
)

CLAIMS = (SINKHORN_LEAKAGE, SINKHORN_STACK_SUP, SINKHORN_STACK_CONSENSUS)

__all__ = claim_exports(globals())
