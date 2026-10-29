"""Exact rank-S Adam algebra needed for the attention tensor program."""
from __future__ import annotations

from .core import Claim

AREA = "AttentionAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.AttentionAdam.Bridge",
                "TensorEngine.Proofs.AttentionAdam.MomLim",
                "TensorEngine.Proofs.AttentionAdam.Relation",
                "TensorEngine.Proofs.Programs.General.X.YLogistic",
                "TensorEngine.Proofs.Programs.InProb.Prob")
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
    used_by="`attention_adam_outer_consistent` and the limit lemmas: Lipschitz outer functions",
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
    used_by="`attention_adam_limit`: the executed run is a GenX program",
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
    used_by="the ideal program of `attention_adam_limit` exists",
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

ATTENTION_ADAM_INIT_PIVOTS = Claim(
    name="attention_adam_init_pivots",
    used_by="the W_Q, W_K, W_V and step-0 W_O pivots of `attention_adam_limit`",
    statement=("If every ℓ_p' is Lipschitz, 0 < β₂ < 1, ε > 0 (`Prog.Reg`) and the token inputs x_p are linearly "
               "independent, the limit pivots (`Prog.pPiv`) of the uses of W_Q, W_K, W_V (on H_p, `Prog.pivot_fw`) "
               "and of the step-0 forward uses of W_O (on A_0p) are nonzero, and so is that of the step-0 transposed "
               "use (on v_0) when T ≥ 1. The inputs H_p are linear in the "
               "embedding coordinates with coefficients x_p, and A_0p = Σ_(q ≤ p) P_pq V_0q is triangular with "
               "diagonal P_pp L_pp ≠ 0 in the W_V coordinates (`GenX.pivot_ne_of_linear`); v_0 is the first input of "
               "its class, a Gaussian coordinate (`GenX.pivot_first_ne`)."),
    terms=(),
    lean_identity="""
∀ {S d : ℕ} (c : Programs.AttentionAdam.Prog.Cfg S d) (T : ℕ), Programs.AttentionAdam.Prog.Reg c →
  LinearIndependent ℝ c.x →
  (∀ (μ : Fin 3) (q : Fin S), Programs.AttentionAdam.Prog.pPiv c T
      (Programs.AttentionAdam.Prog.idx (.fw μ q : Programs.AttentionAdam.Prog.Slot S d))) ∧
  (∀ p : Fin S, Programs.AttentionAdam.Prog.pPiv c T
      (Programs.AttentionAdam.Prog.idx (.fo 0 p : Programs.AttentionAdam.Prog.Slot S d))) ∧
  (0 < T → Programs.AttentionAdam.Prog.pPiv c T
      (Programs.AttentionAdam.Prog.idx (.bo 0 : Programs.AttentionAdam.Prog.Slot S d)))
""",
)

_P = "Programs.AttentionAdam.Prog"


def _limits(T: str) -> str:
    """The conclusion of the limit theorems after t ≤ T steps."""
    return f"""
    (∀ p, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.nF
        ({_P}.exRun c {T} Ws t).weights ({_P}.Htok c {T} Ws) p) ({_P}.momLim c {T} (.fm t p))) ∧
    (∀ p q, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.nSc
        ({_P}.exRun c {T} Ws t).weights ({_P}.Htok c {T} Ws) p q) ({_P}.momLim c {T} (.sc t p q))) ∧
    (∀ p q, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.nP
        ({_P}.exRun c {T} Ws t).weights ({_P}.Htok c {T} Ws) p q)
      (Ops.causalSoftmaxRow p (fun k => {_P}.momLim c {T} (.sc t p k)) q)) ∧
    (t < {T} → ∀ p q, Programs.InProb.ToConst (fun _ Ws => Programs.AttnNet.bPm c.dl
        ({_P}.exRun c {T} Ws t).weights ({_P}.Htok c {T} Ws) p q) ({_P}.momLim c {T} (.dp t p q)))"""


def _converge(T: str) -> str:
    """The prose of `_limits(T)`."""
    return (f"the executed outputs, scores and attention weights after t ≤ {T} steps and attendBackP for t < {T} of "
            "`attention_adam_t_steps_executed` converge in probability (n → ∞, the program's arrays iid N(0, 1)) "
            "to `Prog.momLim` (the attention weights to the causal softmax of the limit scores)")

ATTENTION_ADAM_LIMIT = Claim(
    name="attention_adam_limit",
    used_by=("`attention_adam_pos0_limit`, `attention_adam_step1_limit` and `attention_adam_step2_limit`, which "
             "discharge its W_O hypothesis"),
    statement=("Probabilistic. Under `Prog.Reg` (every ℓ_p' Lipschitz, 0 < β₂ < 1, ε > 0) and linearly independent "
               "tokens x_p, if every W_O use of a step t' ≥ 1 inside the program satisfies: forward at (t', p), its "
               "limit pivot (`Prog.pPiv`) is nonzero OR `Prog.StructRel c t' p m` holds for every moment vector m "
               "near the limit moments (`Prog.mStar`); transposed at t', its limit pivot is nonzero, then "
               + _converge("T") + ". `StructRel c t p m`: for some a = P_tp − Σ_(p'<p) γ_p' P_tp' (P_t = "
               "`Prog.attnW m t`), the W_V event `Prog.evt` of a equals, along every history, Σ_(t'<t) of the "
               "events of fixed combinations Σ_p' δ_t'p' P_t'p'. Then the limit input A_tp is an exact combination "
               "of earlier inputs of its class at every row (`Prog.fo_rel`), so in the ideal program its pivot is 0 "
               "with probability → 1 (`GenX.rankStableG_of_localRel`; the executed run's pivot is only small). "
               "Orthogonality of w_p − Σ γ_p' w_p' to every k_r gives it (`Prog.PerpRel`, "
               "`attention_adam_step2_relation`). The other pivots are "
               "nonzero: W_Q, W_K, W_V and step 0 (`attention_adam_init_pivots`); every other matrix is used once. "
               "With S ≥ 2 the StructRel branch is needed (`attention_adam_step1_pivot_vanishes`)."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T : ℕ), {_P}.Reg c → LinearIndependent ℝ c.x →
  (∀ t', 1 ≤ t' →
    (∀ p : Fin S, {_P}.idx (.fo t' p : {_P}.Slot S d) < {_P}.K S d T →
      {_P}.pPiv c T ({_P}.idx (.fo t' p : {_P}.Slot S d)) ∨
        ∀ᶠ m in nhds ({_P}.mStar c T ({_P}.Ostar c T)), {_P}.StructRel c t' p m) ∧
    ({_P}.idx (.bo t' : {_P}.Slot S d) < {_P}.K S d T →
      {_P}.pPiv c T ({_P}.idx (.bo t' : {_P}.Slot S d)))) →
  ∀ t ≤ T,{_limits("T")}
""",
)

ATTENTION_ADAM_POS0_LIMIT = Claim(
    name="attention_adam_pos0_limit",
    used_by="instance of `attention_adam_limit` (every S, every T); satisfiability witness",
    statement=("Probabilistic. A satisfiability case, not an attention-learning result: only position 0 carries "
               "loss (ℓ'_p = 0 for p ≠ 0), and row 0 of a causal softmax attends to itself only, so W_Q, W_K never "
               "move and every W_V gradient direction is x_0. For every S ≥ 1, d and T, under `Prog.Reg`, linearly "
               "independent tokens, η ≠ 0, 0 ≤ β₁ < 1 and ℓ'_0 nonzero at the limit outputs f_t0 (t < T), "
               + _converge("T") + ". The W_O pivots at position 0 and the transposed ones are nonzero (`pivots_pos0`: "
               "moving the newest Gaussian G-var moves Adam's update by a term of its sign, `adS_flip_pos`); at "
               "p ≥ 1 StructRel holds at every m (every k_r ∝ x_0, `perpRel_loss0`). Remark, not a result: at a "
               "stationary point (ℓ'_0(f_t) = 0) a transposed pivot vanishes, which is why ℓ'_0 ≠ 0 is assumed. "
               "First conjunct: the hypotheses hold at every S ≥ 1 for d = S, the standard-basis tokens, the "
               "logistic loss with label 1 at position 0, η = 1, β = (0.9, 0.999), ε = 10⁻³."),
    terms=(),
    lean_identity=f"""
(∀ (S : ℕ) [NeZero S], ∃ c : {_P}.Cfg S S, (∀ p : Fin S, p ≠ 0 → c.dl p = 0) ∧ {_P}.Reg c ∧
  LinearIndependent ℝ c.x ∧ c.adam.η ≠ 0 ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧
  ∀ T, ∀ t < T, c.dl 0 ({_P}.momLim c T (.fm t 0)) ≠ 0) ∧
∀ {{S d : ℕ}} [NeZero S] (c : {_P}.Cfg S d) (T : ℕ), (∀ p : Fin S, p ≠ 0 → c.dl p = 0) → {_P}.Reg c →
  LinearIndependent ℝ c.x → c.adam.η ≠ 0 → 0 ≤ c.adam.β₁ → c.adam.β₁ < 1 →
  (∀ t < T, c.dl 0 ({_P}.momLim c T (.fm t 0)) ≠ 0) →
  ∀ t ≤ T,{_limits("T")}
""",
)

ATTENTION_ADAM_STEP1_LIMIT = Claim(
    name="attention_adam_step1_limit",
    used_by="instance of `attention_adam_limit` (T = 1, every S, every loss); satisfiability witness",
    statement=("Probabilistic. The generic multi-position result after one Adam step: for every S ≥ 1, d and every "
               "Lipschitz loss, under `Prog.Reg`, linearly independent tokens, η ≠ 0, 0 ≤ β₁ < 1 and ⟨x_0, k_0⟩ ≠ 0 "
               "(k_0 = Σ_q κ_0,q x_q, κ_0,q = Σ_p P_0,pq ℓ'_p(f_0p) at the limit moments `Prog.mStar`: `Prog.kTok`, "
               "`Prog.kapW`), " + _converge("1") + ". The pivot of A_10 is nonzero (`pivot_fo1_pos0`: A_10 = "
               "P_1,00 (V_00 − η λ_0 g(v̂_0)), v̂_0 Gaussian; the proof uses only g(1) > g(−1), `gStep_flip_pos`); "
               "A_1p, p ≥ 1, satisfies StructRel near the limit (`perpRel_one`, a continuity argument); there "
               "is no transposed use at step 1 when T = 1. First conjunct: the hypotheses hold at every S ≥ 1 for "
               "d = S, the standard-basis tokens, the logistic loss with label 1 at every position (then ⟨x_0, k_0⟩ = κ_0,0 < 0), η = 1, β = (0.9, 0.999), ε = 10⁻³."),
    terms=(),
    lean_identity=f"""
(∀ (S : ℕ) [NeZero S], ∃ c : {_P}.Cfg S S, (∀ p, c.dl p = Programs.GenX.ylogistic 1) ∧ {_P}.Reg c ∧
  LinearIndependent ℝ c.x ∧ c.adam.η ≠ 0 ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧
  ∀ T, ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c T ({_P}.Ostar c T)) 0) b ≠ 0) ∧
∀ {{S d : ℕ}} [NeZero S] (c : {_P}.Cfg S d), {_P}.Reg c → LinearIndependent ℝ c.x → c.adam.η ≠ 0 →
  0 ≤ c.adam.β₁ → c.adam.β₁ < 1 →
  ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c 1 ({_P}.Ostar c 1)) 0) b ≠ 0 →
  ∀ t ≤ 1,{_limits("1")}
""",
)

ATTENTION_ADAM_STEP2_PIVOTS = Claim(
    name="attention_adam_step2_pivots",
    used_by="the step-1 transposed and step-2 forward W_O pivots of `attention_adam_step2_limit`",
    statement=("Under `Prog.Reg`, η ≠ 0 and 0 ≤ β₁ < 1, for every loss: (1) the transposed pivot at step t + 1 is "
               "nonzero when ℓ'_p(f_tp) ≠ 0 at the limit outputs for some p, ℓ'_p'(f_tp') = 0 for every later p', "
               "and the forward pivot at (t, p) is nonzero; (2) the pivot of the step-2 forward use at p is nonzero "
               "when `Prog.StructRel c 2 p` fails at the limit moments `Prog.mStar` and the step-1 transposed pivot "
               "is nonzero: a zero pivot makes A_2p a fixed combination of earlier inputs at every Gaussian row, and "
               "moving the step-0 and step-1 transposed G-vars turns it into StructRel's event identity at every "
               "history. The former form (¬ orthogonality, with (β₁ > 0 or ⟨k_0, k_1⟩ ≠ 0) and k_1 ≠ 0) follows by "
               "`Prog.perpRel_of_structRel_two`."),
    terms=(),
    lean_identity=f"""
(∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T t : ℕ) (p : Fin S), {_P}.Reg c → c.adam.η ≠ 0 → 0 ≤ c.adam.β₁ →
  c.adam.β₁ < 1 → c.dl p ({_P}.momLim c T (.fm t p)) ≠ 0 →
  (∀ p', p < p' → c.dl p' ({_P}.momLim c T (.fm t p')) = 0) →
  {_P}.idx (.bo (t + 1) : {_P}.Slot S d) < {_P}.K S d T → {_P}.pPiv c T ({_P}.idx (.fo t p : {_P}.Slot S d)) →
  {_P}.pPiv c T ({_P}.idx (.bo (t + 1) : {_P}.Slot S d))) ∧
∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T : ℕ) (p : Fin S), {_P}.Reg c → c.adam.η ≠ 0 →
  {_P}.idx (.fo 2 p : {_P}.Slot S d) < {_P}.K S d T →
  {_P}.pPiv c T ({_P}.idx (.bo 1 : {_P}.Slot S d)) →
  ¬ {_P}.StructRel c 2 p ({_P}.mStar c T ({_P}.Ostar c T)) →
  {_P}.pPiv c T ({_P}.idx (.fo 2 p : {_P}.Slot S d))
""",
)

ATTENTION_ADAM_STEP2_LIMIT = Claim(
    name="attention_adam_step2_limit",
    used_by="instance of `attention_adam_limit` (T = 2, every S, every loss); satisfiability witness",
    statement=("Probabilistic. After two Adam steps, for every S ≥ 1, d and every Lipschitz loss, under `Prog.Reg`, "
               "linearly independent tokens, η ≠ 0, 0 ≤ β₁ < 1, ⟨x_0, k_0⟩ ≠ 0 at the limit moments `Prog.mStar`, "
               "and for each position p `Prog.StructRel c 2 p` false at the limit moments or true at every moment "
               "vector near them, " + _converge("2") + ". A use where StructRel fails at the limit has a nonzero "
               "pivot (`attention_adam_step2_pivots`), so the only uncovered case is StructRel true at the limit "
               "moments but on no neighbourhood (open). The β₁ = 0 corner of `attention_adam_step2_relation` falls "
               "there generically (⟨k_0, k_1⟩ = 0 is codimension one). First conjunct, a satisfiability case "
               "only, one `attention_adam_pos0_limit` already covers: the hypotheses hold at every S ≥ 1 for d = S, "
               "the standard-basis tokens, the logistic loss with label 1 at position 0 and no loss elsewhere, "
               "η = 1, β = (0.9, 0.999), ε = 10⁻³ (StructRel fails at p = 0 and holds everywhere at p ≠ 0). A case "
               "with loss at every position is `attention_adam_step2_witness`."),
    terms=(),
    lean_identity=f"""
(∀ (S : ℕ) [NeZero S], ∃ c : {_P}.Cfg S S, {_P}.Reg c ∧ LinearIndependent ℝ c.x ∧ c.adam.η ≠ 0 ∧
  0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧
  ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c 2 ({_P}.Ostar c 2)) 0) b ≠ 0 ∧
  ∀ p : Fin S, ¬ {_P}.StructRel c 2 p ({_P}.mStar c 2 ({_P}.Ostar c 2)) ∨
    ∀ᶠ m in nhds ({_P}.mStar c 2 ({_P}.Ostar c 2)), {_P}.StructRel c 2 p m) ∧
∀ {{S d : ℕ}} [NeZero S] (c : {_P}.Cfg S d), {_P}.Reg c → LinearIndependent ℝ c.x → c.adam.η ≠ 0 →
  0 ≤ c.adam.β₁ → c.adam.β₁ < 1 →
  ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c 2 ({_P}.Ostar c 2)) 0) b ≠ 0 →
  (∀ p : Fin S, ¬ {_P}.StructRel c 2 p ({_P}.mStar c 2 ({_P}.Ostar c 2)) ∨
    ∀ᶠ m in nhds ({_P}.mStar c 2 ({_P}.Ostar c 2)), {_P}.StructRel c 2 p m) →
  ∀ t ≤ 2,{_limits("2")}
""",
)

ATTENTION_ADAM_STEP2_RELATION = Claim(
    name="attention_adam_step2_relation",
    used_by=("statement quality: why `StructRel` is the right relation for `attention_adam_limit` (orthogonality "
             "outside the β₁ = 0 corner, strictly wider in it)"),
    statement=("Under `Prog.Reg`: (1) for every t, p and m, `Prog.PerpRel c t p m` (some w_p − Σ_(p'<p) γ_p' w_p' "
               "⊥ every k_r, r < t, w_p = Σ_q P_tpq x_q) gives `Prog.StructRel c t p m` with δ = 0; (2) for "
               "0 ≤ β₁ < 1, (β₁ > 0 or ⟨k_0, k_1⟩ ≠ 0) and k_1 ≠ 0 at m, `StructRel c 2 p m` gives "
               "`PerpRel c 2 p m` (Adam's second update reads k_1·g, `Prog.newDir`); (3) the β₁ = 0 corner: for "
               "β₁ = 0, ⟨k_0, k_1⟩ = 0 and ⟨x_0, k_0⟩ ≠ 0 at m, every γ supported below p with "
               "w_p − Σ γ_p' w_p' ⊥ k_1 gives `StructRel c 2 p m` (the second update is odd in k_1·g, so "
               "A_2p − Σ γ_p' A_2p' is a combination of A_10 and the V_0q); (4) (3)'s hypotheses are satisfiable at "
               "a moment vector (not shown at the limit moments) and StructRel is strictly wider than PerpRel "
               "pointwise: S = d = 2, standard-basis tokens, ℓ'_0(f) = f − 1, ℓ'_1 ≡ 1, β₁ = 0, at the moment vector "
               "with zero scores, f_10 = 1 and every other moment 0, (3)'s hypotheses hold at p = 1 and PerpRel "
               "fails (step-2 determinant −¼). At a limit in the corner StructRel generically holds on no "
               "neighbourhood (⟨k_0, k_1⟩ = 0 is codimension one), the open case of `attention_adam_step2_limit`."),
    terms=(),
    lean_identity=f"""
(∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (t : ℕ) (p : Fin S) (m : ℕ → ℝ), {_P}.Reg c →
  {_P}.PerpRel c t p m → {_P}.StructRel c t p m) ∧
(∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (p : Fin S) (m : ℕ → ℝ), {_P}.Reg c → 0 ≤ c.adam.β₁ → c.adam.β₁ < 1 →
  (0 < c.adam.β₁ ∨ ∑ b, {_P}.kTok c ({_P}.kapW c m 0) b * {_P}.kTok c ({_P}.kapW c m 1) b ≠ 0) →
  {_P}.kTok c ({_P}.kapW c m 1) ≠ 0 → {_P}.StructRel c 2 p m → {_P}.PerpRel c 2 p m) ∧
(∀ {{S d : ℕ}} [NeZero S] (c : {_P}.Cfg S d) (p : Fin S) (m : ℕ → ℝ) (γ : Fin S → ℝ), {_P}.Reg c →
  c.adam.β₁ = 0 → ∑ b, {_P}.kTok c ({_P}.kapW c m 0) b * {_P}.kTok c ({_P}.kapW c m 1) b = 0 →
  ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c m 0) b ≠ 0 → (∀ p', p ≤ p' → γ p' = 0) →
  ∑ b, ({_P}.kTok c ({_P}.attnW (d := d) m 2 p) b - ∑ p', γ p' * {_P}.kTok c ({_P}.attnW (d := d) m 2 p') b) *
    {_P}.kTok c ({_P}.kapW c m 1) b = 0 →
  {_P}.StructRel c 2 p m) ∧
∃ (c : {_P}.Cfg 2 2) (m : ℕ → ℝ), {_P}.Reg c ∧ c.adam.β₁ = 0 ∧
  ∑ b, {_P}.kTok c ({_P}.kapW c m 0) b * {_P}.kTok c ({_P}.kapW c m 1) b = 0 ∧
  ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c m 0) b ≠ 0 ∧
  (∃ γ : Fin 2 → ℝ, (∀ p', 1 ≤ p' → γ p' = 0) ∧
    ∑ b, ({_P}.kTok c ({_P}.attnW (d := 2) m 2 1) b - ∑ p', γ p' * {_P}.kTok c ({_P}.attnW (d := 2) m 2 p') b) *
      {_P}.kTok c ({_P}.kapW c m 1) b = 0) ∧
  {_P}.StructRel c 2 1 m ∧ ¬ {_P}.PerpRel c 2 1 m
""",
)

# one line: a structure instance continued on a new line must align with its first field
_WIT2 = ("{ adam := { act := id, dact := fun _ => 1, dl := id, η := 1, β₁ := 9 / 10, β₂ := 999 / 1000, "
         "ε := 1 / 1000 }, dl := ![fun f => f - 1, fun _ => 1], x := Pi.basisFun ℝ (Fin 2) }")

ATTENTION_ADAM_STEP1_OUTPUT_SIGN = Claim(
    name="attention_adam_step1_output_sign",
    used_by="`attention_adam_step2_witness`: its step-2 determinant is nonzero because f*_10 ≠ 0",
    statement=("For every S ≥ 1, d, T ≥ 1 and every Lipschitz loss, under `Prog.Reg`, linearly independent tokens, "
               "0 ≤ β₁ < 1 and η⟨x_0, k_0⟩ ≠ 0 (k_0 at the limit moments, as in `attention_adam_step1_limit`), the "
               "step-1 limit output at position 0 has the sign of −η⟨x_0, k_0⟩: η⟨x_0, k_0⟩ f*_10 < 0. "
               "f*_10 = E[v_1 Y_10] is a sum of three terms of that sign: the Onsager term of Ŷ_10 = W_O A_10/√n "
               "through the step-0 transposed use of W_O, the step-1 W_O event at position 0 and the step-0 readout "
               "update (`Prog.out10_sign`). Checked on the shipped run in tests/test_claims_attention_adam.py."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} [NeZero S] (c : {_P}.Cfg S d) (T : ℕ), {_P}.Reg c → LinearIndependent ℝ c.x → 0 ≤ c.adam.β₁ →
  c.adam.β₁ < 1 → 1 ≤ T →
  c.adam.η * ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c T ({_P}.Ostar c T)) 0) b ≠ 0 →
  c.adam.η * (∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c T ({_P}.Ostar c T)) 0) b)
    * {_P}.momLim c T (.fm 1 0) < 0
""",
)

# one line: a structure instance continued on a new line must align with its first field
_WIT2 = ("{ adam := { act := id, dact := fun _ => 1, dl := id, η := 1, β₁ := 9 / 10, β₂ := 999 / 1000, "
         "ε := 1 / 1000 }, dl := ![fun f => f - 1, fun _ => 1], x := Pi.basisFun ℝ (Fin 2) }")

ATTENTION_ADAM_STEP2_WITNESS = Claim(
    name="attention_adam_step2_witness",
    used_by="instance of `attention_adam_step2_limit` with loss at every position; satisfiability witness",
    statement=("Probabilistic. `attention_adam_step2_limit` on S = d = 2, the standard-basis tokens, ℓ'_0(f) = f − 1 "
               "(squared loss with target 1), ℓ'_1 ≡ 1 (linear loss), η = 1, β = (0.9, 0.999), ε = 10⁻³: first "
               "conjunct, its hypotheses hold; second, its conclusion, " + _converge("2") + ". There "
               "⟨x_0, k_0⟩ = −P_0,11 ≠ 0 (f*_00 = 0), so f*_10 ≠ 0 (`attention_adam_step1_output_sign`) and the step-2 "
               "determinant P_2,11 (f*_00 P_1,11 − f*_10 P_0,11) is nonzero; with β₁ > 0, `StructRel` then fails at "
               "p = 0, 1 at the limit moments (`Prog.structRel_det_cases`)."),
    terms=(),
    lean_identity=f"""
let c : {_P}.Cfg 2 2 := {_WIT2}
({_P}.Reg c ∧ LinearIndependent ℝ c.x ∧ c.adam.η ≠ 0 ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧
  ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c 2 ({_P}.Ostar c 2)) 0) b ≠ 0 ∧
  ∀ p : Fin 2, ¬ {_P}.StructRel c 2 p ({_P}.mStar c 2 ({_P}.Ostar c 2)) ∨
    ∀ᶠ m in nhds ({_P}.mStar c 2 ({_P}.Ostar c 2)), {_P}.StructRel c 2 p m) ∧
∀ t ≤ 2,{_limits("2")}
""",
)

ATTENTION_ADAM_STEP1_PIVOT_VANISHES = Claim(
    name="attention_adam_step1_pivot_vanishes",
    used_by="statement quality: why `attention_adam_limit` needs the StructRel branch for S ≥ 2",
    statement=("For every configuration with `Prog.Reg`, at least two positions (S ≥ 2) and every T (for T ≥ 1 these "
               "uses are in the program), the limit pivots of the step-1 forward uses of W_O at positions 0 and 1 are "
               "not both nonzero. The step-0 W_V gradient is "
               "rank one (every position's backward signal is ℓ'_p(f_0p) times the transposed G-var v̂_0 = W_Oᵀ "
               "v_0/√n), so the step-1 W_V event at q is G_q(κ v̂_0) with G_q(a) = E[ψ(Σ_p a_p H_p) H_q]; H_q − λ_q "
               "c is uncorrelated with c = Σ_p κ_p H_p, hence averages out (reflection symmetry of the Gaussian image "
               "law), so G_q(κ y) = λ_q g(y) for one g. The inputs A_1p = Σ_q P_1,pq (V_0q − η λ_q g(v̂_0)) then "
               "add at most one direction to span{V_0q} = span{A_0q}: A_10 or A_11 is a fixed combination of "
               "earlier inputs of the class, a zero pivot (`GenX.pivot_zero_of_comb`). Checked on the shipped run "
               "in tests/test_claims_attention_adam.py."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T : ℕ) (hS : 2 ≤ S), {_P}.Reg c →
  ¬ ({_P}.pPiv c T ({_P}.idx (.fo 1 ⟨0, by omega⟩ : {_P}.Slot S d)) ∧
    {_P}.pPiv c T ({_P}.idx (.fo 1 ⟨1, by omega⟩ : {_P}.Slot S d)))
""",
)

CLAIMS = (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
          ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
          ATTENTION_ADAM_WEIGHTS_RANK_S, ATTENTION_ADAM_T_STEPS_EXECUTED,
          ATTENTION_ADAM_OUTER_CONSISTENT,
          ATTENTION_ADAM_INIT_PIVOTS, ATTENTION_ADAM_LIMIT, ATTENTION_ADAM_POS0_LIMIT,
          ATTENTION_ADAM_STEP1_LIMIT, ATTENTION_ADAM_STEP2_PIVOTS, ATTENTION_ADAM_STEP2_LIMIT,
          ATTENTION_ADAM_STEP2_RELATION, ATTENTION_ADAM_STEP1_OUTPUT_SIGN, ATTENTION_ADAM_STEP2_WITNESS,
          ATTENTION_ADAM_STEP1_PIVOT_VANISHES)
