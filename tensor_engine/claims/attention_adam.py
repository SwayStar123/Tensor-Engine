"""Exact rank-S outer-event algebra needed for Adam in the attention tensor program."""
from __future__ import annotations

from .core import Claim

AREA = "AttentionAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.AttentionAdam.MatrixInvariant",
                "TensorEngine.Proofs.AttentionAdam.OuterRegular",
                "TensorEngine.Proofs.AttentionAdam.Layout",
                "TensorEngine.Proofs.AttentionAdam.Run",
                "TensorEngine.Proofs.AttentionAdam.Bridge")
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

ATTENTION_ADAM_MATRIX_INVARIANT = Claim(
    name="attention_adam_matrix_invariant",
    used_by=("the open AttnNet-wide execution induction, instantiated uniformly for W_Q, W_K, W_V, and W_O"),
    statement=("Exact at every finite width, for arbitrary dimensions, position count, horizon, gradient histories, "
               "and Adam configuration. Executing the shipped bias-corrected Adam recurrence from zero EMA states "
               "on a matrix whose gradient is a sum of S position-wise outer products gives exactly the rank-S "
               "trained matrix used by the outer-event formulas. The reusable induction also proves internally that "
               "both carried moment arrays are the corresponding EMAs. This is the per-matrix execution invariant, "
               "not yet the tagged GenX layout or the complete AttnNet execution theorem. No probabilistic hypothesis "
               "can fail at Gaussian initialization; arbitrary nonconstant histories make the statement nondegenerate."),
    terms=(),
    lean_identity="""
∀ (S t m n : ℕ) (c : Programs.AdamMlp.Cfg) (lr : ℝ)
  (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
  (W₀ : Fin m → Fin n → ℝ),
  (Programs.AttentionAdam.matrixRun c lr
    (fun r i j => if h : r < t then ∑ p, left ⟨r, h⟩ p i * right ⟨r, h⟩ p j else 0) W₀ t).weight =
    Programs.AttentionAdam.trained c W₀ left right lr
""",
)

ATTENTION_ADAM_GENX_LAYOUT = Claim(
    name="attention_adam_genx_layout",
    used_by=("the still-open AttnNet-wide induction for `attention_adam_t_steps_executed`"),
    statement=("Exact finite combinatorial layout, for arbitrary position count S, token dimension d, and horizon "
               "T. It reuses the attention GenX Gaussian instruction tags and numbering, and separately numbers "
               "the finite-width outer events for Q/K/V/O matrix actions and the readout. Both numberings are "
               "injective, every event index is in range, and an event from an earlier block has a smaller index. "
               "This proves the tagged layout and its causal order, not the instruction-input formulas or the "
               "AttnNet-wide execution induction. It is deterministic, so no Gaussian-init or training hypothesis "
               "can fail; arbitrary S and T make it more than a one-point witness."),
    terms=(),
    lean_identity="""
∀ (S d T : ℕ),
  Function.Injective (Programs.AttnNet.numbering S d T).idx ∧
  Function.Injective (Programs.AttentionAdam.Event.idx (S := S) (T := T)) ∧
  (∀ a : Programs.AttentionAdam.Event S T,
    Programs.AttentionAdam.Event.idx a < Fintype.card (Programs.AttentionAdam.Event S T)) ∧
  (∀ a b : Programs.AttentionAdam.Event S T,
    Programs.AttentionAdam.Event.rk a < Programs.AttentionAdam.Event.rk b →
    Programs.AttentionAdam.Event.idx a < Programs.AttentionAdam.Event.idx b)
""",
)


ATTENTION_ADAM_RUN_EXECUTED = Claim(
    name="attention_adam_run_executed",
    used_by=("the remaining conversion of the executed attention run to the rank-S GenX outer-event program"),
    statement=("Exact at every finite width and every step. The AttnNet Adam state carries zero-initialized first and "
               "second moments for W_Q, W_K, W_V, W_O and v; the readout uses Adam, not SGD. Each parameter may use "
               "its engine-derived learning rate and epsilon, while beta1 and beta2 are shared. Running the executed "
               "AttnNet forward/backward gradients proves all four matrix states and the readout equal independent "
               "applications of the shipped Adam recurrence to their complete preceding gradient histories. The "
               "event input is also a well-founded recursion that can inspect only lower-numbered causal events. "
               "This is the AttnNet-wide optimizer execution invariant, not yet the equality with a GenX program: "
               "the next missing lemma rewrites each recorded gradient history as its rank-S outer factors and maps "
               "the forward/backward actions to the tagged events. No probabilistic hypotheses are present, and "
               "arbitrary tokens, weights, losses, histories, and five separate scalings make the statement nondegenerate."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (lr eps : Fin 5 → ℝ) (S n : ℕ)
  (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ)
  (W₀ : Programs.AttnNet.NW n) (t : ℕ),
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

ATTENTION_ADAM_T_STEPS_EXECUTED = Claim(
    name="attention_adam_t_steps_executed",
    used_by=("the tagged action equations and subsequent GenX execution induction for Adam-trained attention"),
    statement=("Exact at every finite width and horizon t. After t shipped Adam steps, each of the four AttnNet "
               "matrices and the readout (which also uses Adam) is exactly its initial parameter minus the rank-S "
               "outer-history Adam corrections generated by all earlier executed network states. Thus every "
               "linear or transposed use is identified by `linear_trained` or `linearT_trained` with the "
               "corresponding finite-width outer event; this is the executed outer-average program, not yet a "
               "GenX limit theorem. Learning rates and epsilons are supplied independently for all five parameters. "
               "No probabilistic hypothesis can fail at Gaussian initialization, and arbitrary tokens, losses, "
               "states, position count and horizon exclude a zero or constant-history witness."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (lr eps : Fin 5 → ℝ) (S n : ℕ)
  (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ)
  (W₀ : Programs.AttnNet.NW n) (t : ℕ),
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

ATTENTION_ADAM_OUTER_CONSISTENT = Claim(
    name="attention_adam_outer_consistent",
    used_by=("the open GenX limit theorem for Adam-trained attention"),
    statement=("For arbitrary finite S and history length, the outer nonlinearity used by every rank-S attention "
               "Adam matrix event is bounded and globally Lipschitz, hence supplies the analytic consistency "
               "condition needed by the GenX outer-event template. This establishes consistency of the shared "
               "entrywise outer map, not construction or convergence of the complete attention program. It assumes "
               "0 < beta2 < 1 and epsilon > 0, which exclude pure-sign Adam but are unaffected by zero gradients at "
               "Gaussian initialization. Arbitrary S-tuples and histories make the statement nondegenerate."),
    terms=(),
    lean_identity=ATTENTION_ADAM_RANK_S_OUTER_REGULAR.lean_identity,
)

CLAIMS = (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
          ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_GENX_LAYOUT,
          ATTENTION_ADAM_RUN_EXECUTED, ATTENTION_ADAM_T_STEPS_EXECUTED,
          ATTENTION_ADAM_OUTER_CONSISTENT)
