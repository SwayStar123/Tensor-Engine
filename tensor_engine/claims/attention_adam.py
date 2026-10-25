"""Exact rank-S Adam algebra needed for the attention tensor program."""
from __future__ import annotations

from .core import Claim

AREA = "AttentionAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.AttentionAdam.Bridge",
                "TensorEngine.Proofs.AttentionAdam.Limit")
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


_A = "Programs.AttentionAdam.Prog.aA c T Ws"
_Z = "Programs.AttentionAdam.Prog.aZ c T Ws"

ATTENTION_ADAM_T_STEPS_EXECUTED = Claim(
    name="attention_adam_t_steps_executed",
    used_by=("the executed half of the Adam attention limit: T executed Adam steps of attention are a GenX program "
             "with outer events (the consistency, limit and pivot halves are open)"),
    statement=("Exact, every width n, every weight value. Network: the attention network of `attention_limit` "
               "(`Programs.AttnNet`: S positions, frozen tokens H_p = Σ_c x_pc u_c from the embedding G-vars, one "
               "causal head, W_Q, W_K, W_V, W_O with multiplier 1/√n, scores ⟨Q_p, K_q⟩_n, outputs f_p = ⟨v, Y_p⟩_n, "
               "loss derivatives ℓ_p' = `dl p`), trained by `AttentionAdam.run` (the shipped entrywise Adam, "
               "`Training.adamUpd`, on every matrix and the readout, each with its own moments) with lr η/√n, eps "
               "ε/(n√n) on the four matrices and lr η, eps ε/n on v (`Prog.lrv`, `Prog.epsv`: the engine's μP Adam "
               "rules, W init n^-1/2 with lr, eps ∝ 1/n and readout init 1/n with lr ∝ 1/n, eps Θ(1), in the "
               "multiplier gauge, tests/test_claims_attention_adam.py). The program (`Prog.Xexec`, a `GenX` program "
               "with an abstract input map; layout `Prog.Slot`: one slot per instruction and event, index major·R + "
               "minor; matrices 0-3 = W_Q, W_K, W_V, W_O, every other slot its own matrix with input 1): G-vars "
               "W_Q/K/V H_p/√n, W_O A_tp/√n, W_Oᵀ v_t/√n (t < T; one transposed use per step, since every output "
               "signal gy_tp = ℓ_p'(f_tp) v_t is proportional to v_t and gA_tp = ℓ_p'(f_tp) (W_Oᵀ v_t/√n − η za_t)); events: "
               "the OUTER averages zf_(μ,t,p),i = (1/n) Σ_j (Σ_(s<t) qM_ij(s)) rgt_tp,j and za_t,j = (1/n) Σ_l "
               "(Σ_(s<t) qM_lj(s)) v_t,l with qM_ij(s) = "
               "adS(Σ_p lft_rp,i rgt_rp,j, r ≤ s) (an entrywise nonlinearity of two rows: lft = gQ, gK, gV, gy, "
               "rgt = H, H, H, A), and the moments ⟨Q_tp, K_tq⟩_n, f_tp = ⟨v_t, Y_tp⟩_n and ⟨gA_tp, V_tq⟩_n. "
               "Starting from the program's arrays (`Prog.W0`, `Prog.Htok`, zero Adam moments), every G-var is the "
               "executed op on its input, every event is its exact average over the rows, and after t ≤ T executed "
               "steps (`Prog.exRun`) the outputs are the output moments, the scores the score moments, the attention "
               "weights their causal softmax, the attention outputs Y_tp and readout v_t the program rows, and (t < T) "
               "the executed attendBackP is ⟨gA_tp, V_tq⟩_n. Proof: induction on the entry form W_t = W_0 − (η/√n) "
               "Σ_(s<t) qM(s) (`Prog.EF`); the executed gradients are the program's outer products over n√n (n for "
               "v, `Prog.grad_of_ef`) and Adam's width factors cancel (`Prog.adS_scale`). No hypothesis: the Lean "
               "update reads x/0 as 0, so it is torch's update when 1 − β₁^t ≠ 0 and 1 − β₂^t ≠ 0 (e.g. "
               "0 ≤ β₁ < 1, 0 < β₂ < 1). Not formalized: that the arrays have the iid N(0, 1) law of the weights."),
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
    used_by=("the limit outer functions of the attention Adam program exist (its ideal program is well defined); "
             "non-vacuity of the consistency hypothesis of the attention Adam limit"),
    statement=("For every problem with Lipschitz loss derivatives ℓ_p', 0 < β₂ < 1 and ε > 0 (`Prog.Reg`) and every T, "
               "the family of limit outer functions `Prog.Ostar` (one per outer event of `attention_adam_t_steps_executed`: "
               "the forward uses of W_Q, W_K, W_V, W_O at each step t and position p and the transposed use of W_O at each step t, "
               "each a function of the row's flattened history in ℝ^(tS); defined by recursion over the event "
               "index, `Prog.outerRec`) is Lipschitz (`Prog.OuterPL`) and CONSISTENT (`Prog.Consistent`): Of_(o,t)(a) "
               "= E[Q_t(a, Φ_(o,t))] with Q_t(u, w) = Uf_t(u ⊙ w) w_c the accumulated rank-S Adam update acting on "
               "the summed row (`Prog.Q`, `Outer.Regular` by `Prog.regular_Q`) and Φ_(o,t) the limit row of the "
               "event (`Prog.PhiRow`: the master theorem's limit row map of the ideal NETSOR⊤+ program `Prog.idealPhi`, "
               "`Prog.idealPsi`, in which every outer average is replaced by Of of the row and every moment event by the "
               "program's moment; jointly pseudo-Lipschitz, `Prog.jointPL_idealPhi`). Well-founded because the limit "
               "law of the instructions an event reads depends only on the earlier outer functions "
               "(`Prog.star_fam`, from `GenX.thetaStarG_congr`, `GenX.zG_lt_congr`)."),
    terms=(),
    lean_identity="""
∀ {S d : ℕ} (c : Programs.AttentionAdam.Prog.Cfg S d) (T : ℕ), Programs.AttentionAdam.Prog.Reg c →
  Programs.AttentionAdam.Prog.OuterPL (Programs.AttentionAdam.Prog.Ostar c T) ∧
    Programs.AttentionAdam.Prog.Consistent c T (Programs.AttentionAdam.Prog.Ostar c T)
""",
)

ATTENTION_ADAM_T_STEPS_LIMIT = Claim(
    name="attention_adam_t_steps_limit",
    used_by=("the width limit of softmax attention along T muP Adam steps (Tensor Programs IVb): outputs, scores, "
             "attention weights and the attendBackP moments converge; conditional on the W_O pivots"),
    statement=("Probabilistic, width n → ∞ with S, d, T fixed. The network, run and program of "
               "`attention_adam_t_steps_executed`, with the program's arrays iid N(0, 1) (`Programs.matsLaw`). "
               "Hypotheses: `Prog.Reg` (every ℓ_p' Lipschitz, 0 < β₂ < 1, ε > 0) and NONZERO LIMIT PIVOTS of the "
               "W_O uses (`Prog.IsWO`: the forward uses on A_tp and the transposed uses on v_t; the Cholesky pivot "
               "`cholRec` of the limit Gram of the ideal program built from the consistent family `Prog.Ostar` of "
               "`attention_adam_outer_consistent`: A_tp is not in the L² span of the earlier forward inputs of W_O, "
               "v_t not in that of the earlier v_r). The W_Q, W_K, W_V uses need no pivot condition (their inputs H_p "
               "do not read the moments, `Prog.rankStable_of_pivots`), so dependent token inputs x_p are allowed. "
               "Then for every t ≤ T the executed outputs f_tp = `AttnNet.nF`, scores `AttnNet.nSc` and attention "
               "weights `AttnNet.nP` after t executed Adam steps, and for t < T the executed attendBackP "
               "`AttnNet.bPm`, converge in probability (`InProb.ToConst`) to `Prog.momLim` (the expectation of the "
               "moment's summand over the limit rows of the ideal program) and to the causal softmax of the limit "
               "scores. Proof: the executed program is close to the ideal one at every index (`Prog.good_all`: "
               "outer events by `InProb.close_outer` and `Outer.outer_lln` with the consistency of `Prog.Ostar`, "
               "moments as averages of products of close rows, scalars of moments by Lipschitz maps "
               "(`InProb.SCl`), G-vars by `Stab.gvars_msClose'`), and the ideal moments obey the LLN "
               "(`InProb.lln_mom`). NOT proved: that the pivot hypothesis holds for some nondegenerate configuration "
               "with T ≥ 1 (the nonzero-pivot witness is open); S → ∞; several heads; a trained embedding."),
    terms=(),
    lean_identity="""
∀ {S d : ℕ} (c : Programs.AttentionAdam.Prog.Cfg S d) (T : ℕ), Programs.AttentionAdam.Prog.Reg c →
  (∀ u < Programs.AttentionAdam.Prog.K S d T, Programs.AttentionAdam.Prog.IsWO S d u →
    Programs.cholRec (Programs.cls (Programs.AttentionAdam.Prog.aMat S d T) (Programs.AttentionAdam.Prog.aTr S d))
      (Programs.GenX.gramG (Programs.AttentionAdam.Prog.aMat S d T) (Programs.AttentionAdam.Prog.aTr S d)
        (fun _ => 1) (Programs.AttentionAdam.Prog.idealPhi c (Programs.AttentionAdam.Prog.Ostar c T)) u
        (Programs.GenX.thetaStarG (Programs.AttentionAdam.Prog.aMat S d T) (Programs.AttentionAdam.Prog.aTr S d)
          (fun _ => 1) (Programs.AttentionAdam.Prog.idealPhi c (Programs.AttentionAdam.Prog.Ostar c T))
          (Programs.AttentionAdam.Prog.idealPsi c (Programs.AttentionAdam.Prog.Ostar c T))
          (Programs.AttentionAdam.Prog.K S d T) u)) u u ≠ 0) →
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

CLAIMS = (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
          ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
          ATTENTION_ADAM_WEIGHTS_RANK_S, ATTENTION_ADAM_T_STEPS_EXECUTED,
          ATTENTION_ADAM_OUTER_CONSISTENT, ATTENTION_ADAM_T_STEPS_LIMIT)
