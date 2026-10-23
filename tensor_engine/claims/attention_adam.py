"""Exact rank-S Adam algebra needed for the attention tensor program."""
from __future__ import annotations

from .core import Claim

AREA = "AttentionAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.AttentionAdam.MatrixInvariant",
                "TensorEngine.Proofs.AttentionAdam.OuterRegular",
                "TensorEngine.Proofs.AttentionAdam.Run",
                "TensorEngine.Proofs.AttentionAdam.Bridge")
EXTRA_THEOREMS: tuple[str, ...] = ()

ATTENTION_ADAM_RANK_S_OUTER = Claim(
    name="attention_adam_rank_s_outer",
    used_by="the open GenX execution induction for Adam-trained attention",
    statement=("For rank-S gradient histories and a valid Adam configuration, the finite-width trained matrix's "
               "forward and transposed actions equal the initial actions minus the summed Adam corrections."),
    terms=(),
    lean_identity="""
∀ (S t m n : ℕ) (c : Programs.AdamMlp.Cfg) (W₀ : Fin m → Fin n → ℝ)
  (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
  (lr scale : ℝ) (x : Fin n → ℝ) (y : Fin m → ℝ),
  0 ≤ c.β₁ → c.β₁ < 1 → 0 < c.β₂ → c.β₂ < 1 → 0 < c.ε →
  (∀ i, Ops.linear scale (Programs.AttentionAdam.trained c W₀ left right lr) x i =
    Ops.linear scale W₀ x i - scale * lr * ∑ j, Programs.AttentionAdam.directions c left right i j * x j) ∧
  (∀ j, Ops.linearT scale (Programs.AttentionAdam.trained c W₀ left right lr) y j =
    Ops.linearT scale W₀ y j - scale * lr * ∑ i, Programs.AttentionAdam.directions c left right i j * y i)
""",
)

ATTENTION_ADAM_RANK_S_OUTER_REGULAR = Claim(
    name="attention_adam_rank_s_outer_regular",
    used_by="the open construction of consistent outer functions for the attention Adam GenX program",
    statement=("When `0 < beta2 < 1` and epsilon is positive, the rank-S scalar-history map is bounded and globally Lipschitz; "
               "its Lipschitz constant is at most S times the scalar-history Lipschitz constant."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg), 0 < c.β₂ → c.β₂ < 1 → 0 < c.ε → ∀ (S t : ℕ),
  (∃ B, 0 ≤ B ∧ ∀ z : Fin t → Fin S → ℝ, |Programs.AttentionAdam.rankSMap c z| ≤ B) ∧
  (∃ L, 0 ≤ L ∧ ∀ z z' : Fin t → Fin S → ℝ,
    |Programs.AttentionAdam.rankSMap c z - Programs.AttentionAdam.rankSMap c z'| ≤ L * ‖z - z'‖)
""",
)

ATTENTION_ADAM_MATRIX_INVARIANT = Claim(
    name="attention_adam_matrix_invariant",
    used_by="the open AttnNet-wide GenX execution induction",
    statement=("For a valid Adam configuration, a finite-width matrix run on rank-S gradients equals its explicit "
               "trained weight-history formula."),
    terms=(),
    lean_identity="""
∀ (S t m n : ℕ) (c : Programs.AdamMlp.Cfg) (lr : ℝ)
  (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
  (W₀ : Fin m → Fin n → ℝ),
  0 ≤ c.β₁ → c.β₁ < 1 → 0 < c.β₂ → c.β₂ < 1 → 0 < c.ε →
  (Programs.AttentionAdam.matrixRun c lr
    (fun r i j => if h : r < t then ∑ p, left ⟨r, h⟩ p i * right ⟨r, h⟩ p j else 0) W₀ t).weight =
    Programs.AttentionAdam.trained c W₀ left right lr
""",
)

ATTENTION_ADAM_RUN_EXECUTED = Claim(
    name="attention_adam_run_executed",
    used_by=("the remaining conversion of the executed attention run to the rank-S GenX outer-event program"),
    statement=("For valid shared beta values and supplied positive epsilons, all five finite-width attention "
               "parameters equal independent Adam runs on their preceding executed gradient histories."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (lr eps : Fin 5 → ℝ) (S n : ℕ)
  (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ)
  (W₀ : Programs.AttnNet.NW n) (t : ℕ),
  0 ≤ c.β₁ → c.β₁ < 1 → 0 < c.β₂ → c.β₂ < 1 → (∀ u, 0 < eps u) →
  let hist := fun r => (Programs.AttentionAdam.run c lr eps dl H W₀ r).weights
  (Programs.AttentionAdam.run c lr eps dl H W₀ t).WQ =
      Programs.AttentionAdam.matrixRun ({ c with ε := eps 0 }) (lr 0)
        (fun r => Programs.AttnNet.gWQ dl (hist r) H) W₀.WQ t ∧
  (Programs.AttentionAdam.run c lr eps dl H W₀ t).WK =
      Programs.AttentionAdam.matrixRun ({ c with ε := eps 1 }) (lr 1)
        (fun r => Programs.AttnNet.gWK dl (hist r) H) W₀.WK t ∧
  (Programs.AttentionAdam.run c lr eps dl H W₀ t).WV =
      Programs.AttentionAdam.matrixRun ({ c with ε := eps 2 }) (lr 2)
        (fun r => Programs.AttnNet.gWV dl (hist r) H) W₀.WV t ∧
  (Programs.AttentionAdam.run c lr eps dl H W₀ t).WO =
      Programs.AttentionAdam.matrixRun ({ c with ε := eps 3 }) (lr 3)
        (fun r => Programs.AttnNet.gWO dl (hist r) H) W₀.WO t ∧
  (Programs.AttentionAdam.run c lr eps dl H W₀ t).v =
      Programs.AttentionAdam.matrixRun ({ c with ε := eps 4 }) (lr 4)
        (fun r i _ => Programs.AttnNet.gv dl (hist r) H i) (fun i _ => W₀.v i) t
""",
)

ATTENTION_ADAM_WEIGHTS_RANK_S = Claim(
    name="attention_adam_weights_rank_s",
    used_by="the open GenX packaging and execution induction for Adam-trained attention",
    statement=("For valid shared beta values and supplied positive epsilons, all five finite-width attention "
               "parameters equal their rank-S Adam weight-history formulas."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (lr eps : Fin 5 → ℝ) (S n : ℕ)
  (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ)
  (W₀ : Programs.AttnNet.NW n) (t : ℕ),
  0 ≤ c.β₁ → c.β₁ < 1 → 0 < c.β₂ → c.β₂ < 1 → (∀ u, 0 < eps u) →
  let hist := fun r ↦ (Programs.AttentionAdam.run c lr eps dl H W₀ r).weights
  let current := (Programs.AttentionAdam.run c lr eps dl H W₀ t).weights
  current.WQ = Programs.AttentionAdam.trained ({ c with ε := eps 0 }) W₀.WQ
    (fun r : Fin t ↦ Programs.AttentionAdam.qLeft dl H (hist r)) (fun _ : Fin t ↦ H) (lr 0) ∧
  current.WK = Programs.AttentionAdam.trained ({ c with ε := eps 1 }) W₀.WK
    (fun r : Fin t ↦ Programs.AttentionAdam.kLeft dl H (hist r)) (fun _ : Fin t ↦ H) (lr 1) ∧
  current.WV = Programs.AttentionAdam.trained ({ c with ε := eps 2 }) W₀.WV
    (fun r : Fin t ↦ Programs.AttentionAdam.vLeft dl H (hist r)) (fun _ : Fin t ↦ H) (lr 2) ∧
  current.WO = Programs.AttentionAdam.trained ({ c with ε := eps 3 }) W₀.WO
    (fun r : Fin t ↦ Programs.AttentionAdam.oLeft dl H (hist r))
    (fun r : Fin t ↦ Programs.AttnNet.nA (hist r) H) (lr 3) ∧
  (fun i _ ↦ current.v i) = Programs.AttentionAdam.trained ({ c with ε := eps 4 })
    (fun i _ ↦ W₀.v i) (fun r : Fin t ↦ Programs.AttentionAdam.readoutLeft dl H (hist r))
    (fun _ : Fin t ↦ Programs.AttentionAdam.unitRight) (lr 4)
""",
)

CLAIMS = (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
          ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
          ATTENTION_ADAM_WEIGHTS_RANK_S)
