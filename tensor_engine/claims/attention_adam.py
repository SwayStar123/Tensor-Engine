"""Exact rank-S outer-event algebra needed for Adam in the attention tensor program."""
from __future__ import annotations

from .core import Claim

AREA = "AttentionAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.AttentionAdam.OuterRegular",)
EXTRA_THEOREMS: tuple[str, ...] = ()

ATTENTION_ADAM_RANK_S_OUTER = Claim(
    name="attention_adam_rank_s_outer",
    used_by=("the missing execution induction for an Adam-trained attention program: each Q/K/V/O matrix gradient "
             "is a sum of S position-wise outer products"),
    statement=("Exact at every finite width, for arbitrary dimensions, position count S, horizon t, values and Adam "
               "configuration. If each entry's gradient at step r is the sum over positions p of left[r,p,i] "
               "right[r,p,j], and the matrix takes the shipped bias-corrected Adam direction with epsilon outside "
               "the square root at every step, both its forward and transposed actions equal the initial action "
               "minus an explicit outer sum over rows. This bounds the executed matrix action, not a limit and not "
               "yet the complete AttnNet execution. No probabilistic hypotheses are needed; Gaussian initialization "
               "and real training therefore cannot invalidate the identity. The S-tuples and arbitrary histories "
               "make it nondegenerate rather than a one-point, zero, or constant-history witness."),
    terms=(),
    lean_identity="""
∀ (S t m n : ℕ) (c : Programs.AdamMlp.Cfg) (W₀ : Fin m → Fin n → ℝ)
  (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
  (lr scale : ℝ) (x : Fin n → ℝ) (y : Fin m → ℝ),
  (∀ i, Ops.linear scale (Programs.AttentionAdam.trained c W₀ left right lr) x i =
    Ops.linear scale W₀ x i - scale * lr * ∑ j, Programs.AttentionAdam.directions c left right i j * x j) ∧
  (∀ j, Ops.linearT scale (Programs.AttentionAdam.trained c W₀ left right lr) y j =
    Ops.linearT scale W₀ y j - scale * lr * ∑ i, Programs.AttentionAdam.directions c left right i j * y i)
""",
)

ATTENTION_ADAM_RANK_S_OUTER_REGULAR = Claim(
    name="attention_adam_rank_s_outer_regular",
    used_by=("the still-open construction of consistent outer functions for the attention Adam GenX program"),
    statement=("For every finite position count S and history length t, summing the S position contributions at "
               "each step and applying the shipped bias-corrected Adam map is bounded and globally Lipschitz in "
               "the complete S-tuple history when 0 < beta2 < 1 and epsilon > 0. The Lipschitz constant is at most "
               "S times one for the scalar-history Adam map. This proves regularity of the entrywise rank-S Adam "
               "nonlinearity, not consistency of the limit outer functions and not the AttnNet execution program. "
               "The hypotheses can fail for pure-sign Adam (epsilon = 0), but not at Gaussian initialization merely "
               "because a gradient is zero. Arbitrary S-tuples and histories make the result nondegenerate."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg), 0 < c.β₂ → c.β₂ < 1 → 0 < c.ε → ∀ (S t : ℕ),
  (∃ B, 0 ≤ B ∧ ∀ z : Fin t → Fin S → ℝ, |Programs.AttentionAdam.rankSMap c z| ≤ B) ∧
  (∃ L, 0 ≤ L ∧ ∀ z z' : Fin t → Fin S → ℝ,
    |Programs.AttentionAdam.rankSMap c z - Programs.AttentionAdam.rankSMap c z'| ≤ L * ‖z - z'‖)
""",
)

CLAIMS = (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR)
