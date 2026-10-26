"""Exact rank-S Adam algebra needed for the attention tensor program."""
from __future__ import annotations

from .core import Claim

AREA = "AttentionAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.AttentionAdam.Bridge",
                "TensorEngine.Proofs.AttentionAdam.Limit")
EXTRA_THEOREMS: tuple[str, ...] = ()

ATTENTION_ADAM_RANK_S_OUTER = Claim(
    name="attention_adam_rank_s_outer",
    used_by="standalone finite-width identity (the execution proof uses `Prog`'s own step lemmas)",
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
    used_by="`attention_adam_outer_consistent` and `attention_adam_t_steps_limit`: Lipschitz outer functions",
    statement=("When `0 < beta2 < 1` and epsilon is positive, the rank-S scalar-history map is bounded and globally "
               "Lipschitz; its Lipschitz constant is at most S times the scalar-history Lipschitz constant."),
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
    used_by="standalone finite-width identity; its matrix form gives `attention_adam_weights_rank_s`",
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
    used_by="`attention_adam_t_steps_executed` and `attention_adam_weights_rank_s`: per-matrix Adam runs",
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
    used_by="standalone finite-width identity (not used by `attention_adam_t_steps_executed`)",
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


_A = "Programs.AttentionAdam.Prog.aA c T Ws"
_Z = "Programs.AttentionAdam.Prog.aZ c T Ws"

ATTENTION_ADAM_T_STEPS_EXECUTED = Claim(
    name="attention_adam_t_steps_executed",
    used_by="`attention_adam_t_steps_limit`: T executed Adam steps of attention are a GenX program with outer events",
    statement=("Exact, every width n and every weight value. The attention network of `attention_limit` (frozen tokens "
               "H_p = Σ_c x_pc u_c, one causal head, W_Q, W_K, W_V, W_O with multiplier 1/√n, outputs f_p = ⟨v, "
               "Y_p⟩_n, loss derivatives `dl p`) trained by `AttentionAdam.run` (the shipped Adam) with lr η/√n, eps "
               "ε/(n√n) on the matrices and lr η, eps ε/n on v (`Prog.lrv`, `Prog.epsv`: the engine's μP Adam rules in "
               "this gauge, tests/test_claims_attention_adam.py) is the GenX program `Prog.Xexec`: every G-var is the "
               "executed op on its input, every event is its exact average over the rows (the outer averages of the "
               "rank-S Adam updates and the moments), and after t ≤ T steps the outputs and scores are the program's "
               "moments, the attention weights their causal softmax, Y_tp and v_t its rows, and (t < T) attendBackP "
               "the moment ⟨gA_tp, V_tq⟩_n. The program's arrays (`Prog.W0`, `Prog.Htok`) are the weights; that they "
               "have the iid N(0, 1) law is not formalized. The Lean update reads x/0 as 0 (torch's update when 1 − "
               "β^t ≠ 0)."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : Programs.AttentionAdam.Prog.Cfg S d) (T : ℕ) {{n : ℕ}}
  (Ws : Programs.Idx (Programs.AttentionAdam.Prog.K S d T + 4) n → ℝ),
  (∀ k, k < Programs.AttentionAdam.Prog.K S d T → ∀ i : Fin n,
    {_A} i k = (if Programs.AttentionAdam.Prog.aTr S d k then
        Ops.linearT (1 / Real.sqrt n) (Programs.blk Ws (Programs.AttentionAdam.Prog.aMat S d T k))
          (fun j => Programs.AttentionAdam.Prog.phiRow c k ({_A} j) ({_Z} j))
      else Ops.linear (1 / Real.sqrt n) (Programs.blk Ws (Programs.AttentionAdam.Prog.aMat S d T k))
          (fun j => Programs.AttentionAdam.Prog.phiRow c k ({_A} j) ({_Z} j))) i) ∧
  (∀ (s : Programs.AttentionAdam.Prog.Slot S d) (i : Fin n),
    {_Z} i (Programs.AttentionAdam.Prog.idx s) = Programs.AttentionAdam.Prog.evSlot c ({_A}) ({_Z}) s i) ∧
  ∀ t ≤ T, let W := (Programs.AttentionAdam.Prog.exRun c T Ws t).weights
    let H := Programs.AttentionAdam.Prog.Htok c T Ws
    (∀ p, Programs.AttnNet.nF W H p = (∑ l, Programs.AttentionAdam.Prog.vR c ({_A} l) ({_Z} l) t
        * Programs.AttentionAdam.Prog.yR c ({_A} l) ({_Z} l) t p) / n) ∧
    (∀ p q, Programs.AttnNet.nSc W H p q = (∑ l, Programs.AttentionAdam.Prog.xR c ({_A} l) ({_Z} l) 0 t p
        * Programs.AttentionAdam.Prog.xR c ({_A} l) ({_Z} l) 1 t q) / n) ∧
    (∀ p q, Programs.AttnNet.nP W H p q = Ops.causalSoftmaxRow p (fun k =>
        (∑ l, Programs.AttentionAdam.Prog.xR c ({_A} l) ({_Z} l) 0 t p
          * Programs.AttentionAdam.Prog.xR c ({_A} l) ({_Z} l) 1 t k) / n) q) ∧
    (∀ p i, Programs.AttnNet.nY W H p i = Programs.AttentionAdam.Prog.yR c ({_A} i) ({_Z} i) t p) ∧
    (∀ i, W.v i = Programs.AttentionAdam.Prog.vR c ({_A} i) ({_Z} i) t) ∧
    (t < T → ∀ p q, Programs.AttnNet.bPm c.dl W H p q = (∑ l, Programs.AttentionAdam.Prog.gAR c ({_A} l) ({_Z} l) t p
        * Programs.AttentionAdam.Prog.xR c ({_A} l) ({_Z} l) 2 t q) / n)
""",
)

ATTENTION_ADAM_OUTER_CONSISTENT = Claim(
    name="attention_adam_outer_consistent",
    used_by="the ideal program of `attention_adam_t_steps_limit` exists",
    statement=("If every ℓ_p' is Lipschitz, 0 < β₂ < 1 and ε > 0 (`Prog.Reg`), the family `Prog.Ostar` of limit outer "
               "functions (one per outer event: the forward uses of W_Q, W_K, W_V, W_O at each step and position, the "
               "transposed use of W_O at each step; each a function of the row's history in ℝ^(tS)) is Lipschitz "
               "(`Prog.OuterPL`) and consistent (`Prog.Consistent`): each is the expectation of its rank-S Adam outer "
               "form under the limit law of the ideal NETSOR⊤+ program it defines."),
    terms=(),
    lean_identity="""
∀ {S d : ℕ} (c : Programs.AttentionAdam.Prog.Cfg S d) (T : ℕ), Programs.AttentionAdam.Prog.Reg c →
  Programs.AttentionAdam.Prog.OuterPL (Programs.AttentionAdam.Prog.Ostar c T) ∧
    Programs.AttentionAdam.Prog.Consistent c T (Programs.AttentionAdam.Prog.Ostar c T)
""",
)

ATTENTION_ADAM_T_STEPS_LIMIT = Claim(
    name="attention_adam_t_steps_limit",
    used_by="the width limit of softmax attention along T μP Adam steps (conditional on the W_O pivots)",
    statement=("Probabilistic, n → ∞ with S, d, T fixed, the program's arrays iid N(0, 1). The run of "
               "`attention_adam_t_steps_executed`, under `Prog.Reg`, LINEARLY INDEPENDENT token inputs x_p, and "
               "nonzero limit pivots (`Prog.pPiv`, ideal program of `Prog.Ostar`) of the W_O uses of the steps t ≥ 1 "
               "(forward on A_tp, transposed on v_t). Then for t ≤ T the executed outputs, scores and attention "
               "weights, and for t < T the executed attendBackP, converge in probability to `Prog.momLim` and to the "
               "causal softmax of the limit scores. Independence forces S ≤ d; with it the step-0 W_O pivots hold "
               "(`attention_adam_init_pivots`), so for T = 0 the limit needs nothing beyond `Prog.Reg` and "
               "independence. At one position the hypothesis holds for every T (`attention_adam_one_position_limit`), "
               "but for S ≥ 2 and T ≥ 1 it FAILS for every configuration (`attention_adam_step1_pivots_fail`), so "
               "there this theorem is vacuous: the limit needs `RankStableG` without nonzero pivots (the step-1 W_O "
               "inputs read the moments, so the moment-free route of `GenX.rankStableG_of_degMomentFree` does not "
               "apply) or a master theorem without rank stability. Checked numerically, not proved: when rank X < S "
               "some step-0 pivot vanishes (the limit Gram of the step-0 W_O inputs is (P X)(P X)ᵀ, P lower "
               "triangular, then singular). Remark, not a result: at a stationary point (ℓ' ≡ 0, so v_1 = v_0) a step-1 transposed pivot vanishes. NOT "
               "proved: the limit for S ≥ 2, T ≥ 1; S → ∞; several heads; a trained embedding."),
    terms=(),
    lean_identity="""
∀ {S d : ℕ} (c : Programs.AttentionAdam.Prog.Cfg S d) (T : ℕ), Programs.AttentionAdam.Prog.Reg c →
  LinearIndependent ℝ c.x →
  (∀ t', 1 ≤ t' →
    (∀ p : Fin S, Programs.AttentionAdam.Prog.idx (.fo t' p : Programs.AttentionAdam.Prog.Slot S d)
        < Programs.AttentionAdam.Prog.K S d T →
      Programs.AttentionAdam.Prog.pPiv c T
        (Programs.AttentionAdam.Prog.idx (.fo t' p : Programs.AttentionAdam.Prog.Slot S d))) ∧
    (Programs.AttentionAdam.Prog.idx (.bo t' : Programs.AttentionAdam.Prog.Slot S d)
        < Programs.AttentionAdam.Prog.K S d T →
      Programs.AttentionAdam.Prog.pPiv c T
        (Programs.AttentionAdam.Prog.idx (.bo t' : Programs.AttentionAdam.Prog.Slot S d)))) →
  ∀ t ≤ T,
    (∀ p, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.nF
        (Programs.AttentionAdam.Prog.exRun c T Ws t).weights (Programs.AttentionAdam.Prog.Htok c T Ws) p)
      (Programs.AttentionAdam.Prog.momLim c T (.fm t p))) ∧
    (∀ p q, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.nSc
        (Programs.AttentionAdam.Prog.exRun c T Ws t).weights (Programs.AttentionAdam.Prog.Htok c T Ws) p q)
      (Programs.AttentionAdam.Prog.momLim c T (.sc t p q))) ∧
    (∀ p q, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.nP
        (Programs.AttentionAdam.Prog.exRun c T Ws t).weights (Programs.AttentionAdam.Prog.Htok c T Ws) p q)
      (Ops.causalSoftmaxRow p (fun k => Programs.AttentionAdam.Prog.momLim c T (.sc t p k)) q)) ∧
    (t < T → ∀ p q, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.bPm c.dl
        (Programs.AttentionAdam.Prog.exRun c T Ws t).weights (Programs.AttentionAdam.Prog.Htok c T Ws) p q)
      (Programs.AttentionAdam.Prog.momLim c T (.dp t p q)))
""",
)

ATTENTION_ADAM_INIT_PIVOTS = Claim(
    name="attention_adam_init_pivots",
    used_by="the step-0 part of the pivot hypothesis of `attention_adam_t_steps_limit`",
    statement=("If every ℓ_p' is Lipschitz, 0 < β₂ < 1, ε > 0 (`Prog.Reg`) and the token inputs x_p are linearly "
               "independent, the limit pivots (`Prog.pPiv`) of the step-0 forward uses of W_O (on A_0p) are nonzero, "
               "and so is that of the step-0 transposed use (on v_0) when T ≥ 1. The W_V inputs H_p are linear in the "
               "embedding coordinates with coefficients x_p, and A_0p = Σ_(q ≤ p) P_pq V_0q is triangular with "
               "diagonal P_pp L_pp ≠ 0 in the W_V coordinates (`GenX.pivot_ne_of_linear`); v_0 is the first input of "
               "its class, a Gaussian coordinate (`GenX.pivot_first_ne`)."),
    terms=(),
    lean_identity="""
∀ {S d : ℕ} (c : Programs.AttentionAdam.Prog.Cfg S d) (T : ℕ), Programs.AttentionAdam.Prog.Reg c →
  LinearIndependent ℝ c.x →
  (∀ p : Fin S, Programs.AttentionAdam.Prog.pPiv c T
      (Programs.AttentionAdam.Prog.idx (.fo 0 p : Programs.AttentionAdam.Prog.Slot S d))) ∧
  (0 < T → Programs.AttentionAdam.Prog.pPiv c T
      (Programs.AttentionAdam.Prog.idx (.bo 0 : Programs.AttentionAdam.Prog.Slot S d)))
""",
)

ATTENTION_ADAM_ONE_POSITION_LIMIT = Claim(
    name="attention_adam_one_position_limit",
    used_by="witness that the pivot hypothesis of `attention_adam_t_steps_limit` is satisfiable (one position)",
    statement=("Probabilistic, n → ∞, the program's arrays iid N(0, 1). One position (S = 1, any d), any number of "
               "steps T: under `Prog.Reg`, a nonzero token x_0, η ≠ 0, 0 ≤ β₁ < 1 and a loss derivative ℓ'_0 that "
               "never vanishes (e.g. the logistic loss), the executed outputs, scores and attention weights (≡ 1 at "
               "one position) after t ≤ T steps and attendBackP for t < T of `attention_adam_t_steps_executed` "
               "converge in probability to `Prog.momLim`, with no pivot hypothesis: every W_O pivot is nonzero "
               "(`pivots_one`). Forward at t + 1: the newest W_V history entry is affine in the Gaussian G-var v̂_t of "
               "the transposed use at t, which comes after every earlier forward use, and flipping its sign moves "
               "Adam's update by a term of the sign of the entry (`adS_flip_pos`), so E[Uf_(t+1)(h H) H] changes. "
               "Transposed at t + 1: v_(t+1) reads the forward G-var Ŷ_t through its newest readout gradient, which "
               "none of v_0, ..., v_t reads, so v_(t+1) is no fixed combination of them. The softmax is trivial at "
               "one position; for S ≥ 2 the hypothesis fails (`attention_adam_step1_pivots_fail`). The hypotheses "
               "hold for d = 1, x = 1, the logistic loss with label 1, η = 1, β = (0.9, 0.999), ε = 10⁻³ (first "
               "conjunct)."),
    terms=(),
    lean_identity="""
(∃ c : Programs.AttentionAdam.Prog.Cfg 1 1, Programs.AttentionAdam.Prog.Reg c ∧ LinearIndependent ℝ c.x ∧
  c.adam.η ≠ 0 ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧ ∀ f, c.dl 0 f ≠ 0) ∧
∀ {d : ℕ} (c : Programs.AttentionAdam.Prog.Cfg 1 d), Programs.AttentionAdam.Prog.Reg c →
  LinearIndependent ℝ c.x → c.adam.η ≠ 0 → 0 ≤ c.adam.β₁ → c.adam.β₁ < 1 → (∀ f, c.dl 0 f ≠ 0) →
  ∀ T t, t ≤ T →
    (∀ p, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.nF
        (Programs.AttentionAdam.Prog.exRun c T Ws t).weights (Programs.AttentionAdam.Prog.Htok c T Ws) p)
      (Programs.AttentionAdam.Prog.momLim c T (.fm t p))) ∧
    (∀ p q, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.nSc
        (Programs.AttentionAdam.Prog.exRun c T Ws t).weights (Programs.AttentionAdam.Prog.Htok c T Ws) p q)
      (Programs.AttentionAdam.Prog.momLim c T (.sc t p q))) ∧
    (∀ p q, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.nP
        (Programs.AttentionAdam.Prog.exRun c T Ws t).weights (Programs.AttentionAdam.Prog.Htok c T Ws) p q)
      (Ops.causalSoftmaxRow p (fun k => Programs.AttentionAdam.Prog.momLim c T (.sc t p k)) q)) ∧
    (t < T → ∀ p q, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.bPm c.dl
        (Programs.AttentionAdam.Prog.exRun c T Ws t).weights (Programs.AttentionAdam.Prog.Htok c T Ws) p q)
      (Programs.AttentionAdam.Prog.momLim c T (.dp t p q)))
""",
)

ATTENTION_ADAM_STEP1_PIVOTS_FAIL = Claim(
    name="attention_adam_step1_pivots_fail",
    used_by="statement quality of `attention_adam_t_steps_limit` (its pivot hypothesis is unsatisfiable for S ≥ 2)",
    statement=("For every configuration with `Prog.Reg`, at least two positions (S ≥ 2) and T ≥ 1, the pivot "
               "hypothesis of `attention_adam_t_steps_limit` fails: the limit pivots of the step-1 forward uses of "
               "W_O at positions 0 and 1 are not both nonzero. The step-0 W_V gradient is rank one (every position's "
               "backward signal is ℓ'_p(f_0p) times the transposed G-var v̂_0 = W_Oᵀ v_0/√n), so the step-1 W_V event "
               "at q is G_q(κ v̂_0) with G_q(a) = E[ψ(Σ_p a_p H_p) H_q]; H_q − λ_q c is uncorrelated with c = Σ_p κ_p "
               "H_p, hence averages out (reflection symmetry of the Gaussian image law), so G_q(κ y) = λ_q g(y) for "
               "one g. The inputs A_1p = Σ_q P_1,pq (V_0q − η λ_q g(v̂_0)) then add at most one direction to "
               "span{V_0q} = span{A_0q}: A_10 or A_11 is a fixed combination of earlier inputs of the class, a zero "
               "pivot (`GenX.pivot_zero_of_comb`). Checked on the shipped run in tests/test_claims_attention_adam.py."),
    terms=(),
    lean_identity="""
∀ {S d : ℕ} (c : Programs.AttentionAdam.Prog.Cfg S d) (T : ℕ), Programs.AttentionAdam.Prog.Reg c → 2 ≤ S → 1 ≤ T →
  ¬ ∀ t', 1 ≤ t' →
    (∀ p : Fin S, Programs.AttentionAdam.Prog.idx (.fo t' p : Programs.AttentionAdam.Prog.Slot S d)
        < Programs.AttentionAdam.Prog.K S d T →
      Programs.AttentionAdam.Prog.pPiv c T
        (Programs.AttentionAdam.Prog.idx (.fo t' p : Programs.AttentionAdam.Prog.Slot S d))) ∧
    (Programs.AttentionAdam.Prog.idx (.bo t' : Programs.AttentionAdam.Prog.Slot S d)
        < Programs.AttentionAdam.Prog.K S d T →
      Programs.AttentionAdam.Prog.pPiv c T
        (Programs.AttentionAdam.Prog.idx (.bo t' : Programs.AttentionAdam.Prog.Slot S d)))
""",
)

CLAIMS = (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
          ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
          ATTENTION_ADAM_WEIGHTS_RANK_S, ATTENTION_ADAM_T_STEPS_EXECUTED,
          ATTENTION_ADAM_OUTER_CONSISTENT, ATTENTION_ADAM_T_STEPS_LIMIT,
          ATTENTION_ADAM_INIT_PIVOTS, ATTENTION_ADAM_ONE_POSITION_LIMIT,
          ATTENTION_ADAM_STEP1_PIVOTS_FAIL)
