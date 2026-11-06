"""Multi-stream depth claims (`Proofs/HyperDepth/`): the executed Sinkhorn mixer leaks mass, and R1 mixings keep the
stream disagreement and the mixer feedback bounded over depth."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "HyperDepth"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.HyperDepth.Leakage", "TensorEngine.Proofs.HyperDepth.Stack")
# the uniform mixer satisfies the R1 hypotheses (rho = 0), so the hypotheses are not vacuous
EXTRA_THEOREMS: tuple[str, ...] = ("HyperDepth.uniform_mixer_witness", "HyperDepth.lazy_uniform_stack_witness")

SINKHORN_LEAKAGE = Claim(
    name="sinkhorn_leakage",
    used_by=("positive-epsilon Sinkhorn transfer and the hyper-residual depth rules"),
    statement=("For at least two iterations, every column retains at most n/(n+eps) of the constant stream, "
               "so each column leaks at least eps/(n+eps). This is also the infinity-norm bound for the "
               "transpose on nonnegative inputs; a product of L such maps has upper bound (n/(n+eps))^L. "
               "This does not bound the mean of a general stream, which depends on row sums."),
    terms=(),
    lean_identity="""
(∀ {n iters : ℕ} {eps : ℝ}, 1 ≤ n → 0 < eps → 2 ≤ iters → ∀ (Z : Fin n → Fin n → ℝ) (j : Fin n),
    ∑ i, Ops.sinkhorn iters eps Z i j ≤ (n : ℝ) / (n + eps)) ∧
  (∀ {n iters : ℕ} {eps : ℝ}, 1 ≤ n → 0 < eps → 2 ≤ iters → ∀ (Z : Fin n → Fin n → ℝ),
    ∀ j, eps / (n + eps) ≤ 1 - ∑ i, Ops.sinkhorn iters eps Z i j)
""",
)

HYPER_CONSENSUS_FEEDBACK = Claim(
    name="hyper_consensus_feedback",
    used_by=("hyper_residual's `FIXED_MIXING` stated assumption (the mixing's dependence on the stream does not "
             "accumulate over depth in the R1 regime)"),
    statement=("An abstract sequence of exactly doubly stochastic mixers, assumed to contract zero-sum vectors, "
               "gives pointwise and accumulated disagreement bounds. An assumed zero-column-sum derivative bound "
               "then controls only its accumulated feedback over depth. These hypotheses are not established for "
               "the finite-iteration executed Sinkhorn, and the result does not discharge FIXED_MIXING."),
    terms=(),
    lean_identity="""
(∀ {n d : ℕ} (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0) (hγ0 : 0 ≤ hγ)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, c l k ^ 2) * Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0),
    (∀ l ≤ L, HyperDepth.frob (HyperDepth.dev (X l)) ≤
        (1 - g * hβ) ^ l * HyperDepth.frob (HyperDepth.dev (X 0)) + (W0 / g) * (hγ / hβ)) ∧
      hβ * ∑ l ∈ Finset.range L, HyperDepth.frob (HyperDepth.dev (X l)) ≤
        (HyperDepth.frob (HyperDepth.dev (X 0)) + W0 * L * hγ) / g) ∧
  (∀ {n d : ℕ} (L : ℕ) (X : ℕ → Fin n → Fin d → ℝ) (M Dm : ℕ → Fin n → Fin n → ℝ)
    (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 DM α : ℝ) (hg : 0 < g) (hβpos : 0 < hβ)
    (hgβ : g * hβ ≤ 1) (hDM : 0 ≤ DM * α)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, c l k ^ 2) * Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0)
    (hzero : ∀ l k, ∑ j, Dm l j k = 0)
    (hop : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2),
    ∑ l ∈ Finset.range L, HyperDepth.frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (HyperDepth.frob (HyperDepth.dev (X 0)) + W0 * L * hγ)) ∧
  (∀ {n d : ℕ} (L : ℕ), 1 ≤ L → ∀ (X : ℕ → Fin n → Fin d → ℝ)
    (M Dm : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (σ g W0 DM α β γ : ℝ), 0 < g → 0 < (1 / (L : ℝ)) ^ β →
    g * (1 / (L : ℝ)) ^ β ≤ 1 → 0 ≤ W0 → 0 ≤ (1 / (L : ℝ)) ^ γ → 0 ≤ DM * α →
    (∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l)) →
    (∀ l j, ∑ k, M l j k = 1) → (∀ l k, ∑ j, M l j k = 1) →
    (∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤
        (1 - g * (1 / (L : ℝ)) ^ β) ^ 2 * ∑ j, v j ^ 2) →
    (∀ l, |σ| * Real.sqrt (∑ k, c l k ^ 2) * Real.sqrt (∑ r, b l r ^ 2) ≤
      (1 / (L : ℝ)) ^ γ * W0) →
    (∀ l k, ∑ j, Dm l j k = 0) →
    (∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤
        (DM * α * (1 / (L : ℝ)) ^ β) ^ 2 * ∑ j, v j ^ 2) →
    ((1 / (L : ℝ)) ^ β) * ∑ l ∈ Finset.range L, HyperDepth.frob (HyperDepth.dev (X l)) ≤
        (HyperDepth.frob (HyperDepth.dev (X 0)) + W0 * (L : ℝ) ^ (1 - γ)) / g ∧
      ∑ l ∈ Finset.range L, HyperDepth.frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
        (DM * α / g) * (HyperDepth.frob (HyperDepth.dev (X 0)) + W0 * (L : ℝ) ^ (1 - γ)))
""",
)

CLAIMS = (SINKHORN_LEAKAGE, HYPER_CONSENSUS_FEEDBACK)

__all__ = claim_exports(globals())
