"""Multi-stream depth claims (`Proofs/HyperDepth/`): the executed Sinkhorn mixer leaks mass, and R1 mixings keep the
stream disagreement and the mixer feedback bounded over depth."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "HyperDepth"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.HyperDepth.Leakage", "TensorEngine.Proofs.HyperDepth.Stack")
# the uniform mixer satisfies the R1 hypotheses (rho = 0), so the hypotheses are not vacuous
EXTRA_THEOREMS: tuple[str, ...] = ("HyperDepth.uniform_mixer_witness", "HyperDepth.uniform_contracts")

SINKHORN_LEAKAGE = Claim(
    name="sinkhorn_leakage",
    used_by=("the sinkhorn primitive's positive-eps transfer (`sinkhorn.POSITIVE_EPS_TRANSFER`: per block the mean "
             "keeps at most n / (n + eps), so over L blocks at most (n / (n + eps))^L, which is why eps L is held "
             "fixed) and the hyper_residual depth rules"),
    statement=("The executed Sinkhorn (`torch_ops.sinkhorn`, the Lean `Ops.sinkhorn`) with iters >= 2 and eps > 0 has "
               "every column sum at most n / (n + eps), its transpose action has infinity norm at most that and the "
               "all-ones vector's column defect is at least eps / (n + eps); n / (n + eps) is at most the factor of "
               "`sinkhorn_executed`. This sharpens its column bound for iters >= 2: an executed mixer can never "
               "approach the identity (no I + L^-beta G expansion)."),
    terms=(),
    lean_identity="""
(∀ {n iters : ℕ} {eps : ℝ}, 1 ≤ n → 0 < eps → 2 ≤ iters → ∀ (Z : Fin n → Fin n → ℝ) (j : Fin n),
    ∑ i, Ops.sinkhorn iters eps Z i j ≤ (n : ℝ) / (n + eps)) ∧
  (∀ {n iters : ℕ} {eps : ℝ}, 1 ≤ n → 0 < eps → 2 ≤ iters → ∀ (Z : Fin n → Fin n → ℝ) (j : Fin n),
    ∑ i, |Ops.sinkhorn iters eps Z i j| ≤ (n : ℝ) / (n + eps)) ∧
  (∀ {n iters : ℕ} {eps : ℝ}, 1 ≤ n → 0 < eps → 2 ≤ iters → ∀ (Z : Fin n → Fin n → ℝ),
    ∃ j, eps / (n + eps) ≤ |(∑ i, Ops.sinkhorn iters eps Z i j) - 1|) ∧
  (∀ {n : ℕ} {eps : ℝ}, 1 ≤ n → 0 < eps →
    (n : ℝ) / (n + eps) ≤ 1 - eps / (n * (1 + n * eps) + eps))
""",
)

HYPER_CONSENSUS_FEEDBACK = Claim(
    name="hyper_consensus_feedback",
    used_by=("hyper_residual's `FIXED_MIXING` stated assumption (the mixing's dependence on the stream does not "
             "accumulate over depth in the R1 regime)"),
    statement=("R1 on the executed stack X_(l+1) = `Ops.hyperUpdate` s X_l M_l c_l b_l: exactly doubly stochastic "
               "mixings that contract zero-sum vectors by 1 - g h^beta and writes of size at most h^gamma W0 give "
               "the disagreement (5.3) y_l <= (1 - g h^beta)^l y_0 + (W0 / g) h^(gamma - beta) and (5.4) h^beta "
               "sum_l y_l <= (y_0 + W0 L h^gamma) / g; a mixer derivative, abstracted as a zero-column-sum matrix "
               "of operator norm at most D_M alpha h^beta, has total feedback at most (D_M alpha / g) (y_0 + W0 L "
               "h^gamma), depth-free at gamma = 1. The executed eps > 0 mixer is not doubly stochastic "
               "(`sinkhorn_leakage`): this verifies the assumption only in the R1 regime (eps = 0)."),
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
    (hgβ : g * hβ ≤ 1) (hW0 : 0 ≤ W0) (hγ0 : 0 ≤ hγ) (hDM : 0 ≤ DM * α)
    (hX : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (M l) (c l) (b l))
    (hrow : ∀ l j, ∑ k, M l j k = 1) (hcol : ∀ l k, ∑ j, M l j k = 1)
    (hcontr : ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, M l j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2)
    (hw : ∀ l, |σ| * Real.sqrt (∑ k, c l k ^ 2) * Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0)
    (hzero : ∀ l k, ∑ j, Dm l j k = 0)
    (hop : ∀ l (v : Fin n → ℝ), ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2),
    ∑ l ∈ Finset.range L, HyperDepth.frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (HyperDepth.frob (HyperDepth.dev (X 0)) + W0 * L * hγ))
""",
)

CLAIMS = (SINKHORN_LEAKAGE, HYPER_CONSENSUS_FEEDBACK)

__all__ = claim_exports(globals())
