"""Exact rank-S Adam algebra needed for the attention tensor program."""
from __future__ import annotations

from .core import Claim

AREA = "AttentionAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.AttentionAdam.Bridge",
                "TensorEngine.Proofs.AttentionAdam.Limit",
                "TensorEngine.Proofs.AttentionAdam.OuterRegular",
                "TensorEngine.Proofs.AttentionAdam.PivotVanish",
                "TensorEngine.Proofs.Programs.General.X.YLogistic")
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
               "this gauge, tests/test_claims_attention_adam.py, but W_Q, W_K, W_V's eps, which the shipped engine "
               "sizes at their init reading, below these by seq^-1/2 n^-1/2, seq^-1/2 n^-1/2 and seq^-1/2: not "
               "covered) is the GenX program `Prog.Xexec`: every G-var is the "
               "executed op on its input, every event is its exact average over the rows (the outer averages of the "
               "rank-S Adam updates and the moments), and after t ≤ T steps the outputs and scores are the program's "
               "moments, the attention weights their causal softmax, Y_tp and v_t its rows, and (t < T) attendBackP "
               "the moment ⟨gA_tp, V_tq⟩_n. The program's arrays (`Prog.W0`, `Prog.Htok`) are the weights; the "
               "network's own iid N(0, 1) initialization is `attention_adam_network_law`. The Lean update reads x/0 "
               "as 0 (torch's update when 1 − β^t ≠ 0)."),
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
    used_by="the infinite-width limit of the attention Adam program (every S, T and loss with Lipschitz ℓ')",
    statement=("Probabilistic. Under `Prog.Reg` only (every ℓ_p' Lipschitz, 0 < β₂ < 1, ε > 0), for every S, d, T, "
               "tokens x_p and loss with Lipschitz ℓ', " + _converge("T") + ". No pivot or rank hypothesis: the executed "
               "program is compared with the frozen ideal program, whose inputs read the limit moments m* "
               "(`Prog.mStar`) in place of its own (`GenX.phiFrozen`), so it is moment-free and obeys the master "
               "theorem with no rank hypothesis (`GenX.good_frozen_of_jointPL`), with the same limit rows; every "
               "executed column, event and moment is close to the frozen one, the executed moments converging to "
               "m* (`Prog.good_all`). The ideal program that reads its own moments is not rank stable for S ≥ 2 "
               "(`attention_adam_step1_pivot_vanishes`), which is why the frozen one is used."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T : ℕ), {_P}.Reg c →
  ∀ t ≤ T,{_limits("T")}
""",
)

ATTENTION_ADAM_AVG_LIMIT = Claim(
    name="attention_adam_avg_limit",
    used_by="the infinite-width limit of the attention Adam program: the trained rows, not only the moments",
    statement=("Probabilistic. Under `Prog.Reg` only (every ℓ_p' Lipschitz, 0 < β₂ < 1, ε > 0), for every S, d, T, "
               "tokens x_p and loss with Lipschitz ℓ': every degree-1 pseudo-Lipschitz average (1/n) Σ_i f(q_i) of the "
               "executed NETWORK's fields (`Prog.netFld`: Q_tp, K_tp, V_tp, A_tp, Y_tp and v_t for t ≤ T, and n times "
               "the backward signals ∂L/∂Y_tp, ∂L/∂A_tp, ∂L/∂V_tp, ∂L/∂Q_tp, ∂L/∂K_tp for t < T, `Prog.Fld.InRange`; "
               "same run as `attention_adam_t_steps_executed`) converges in probability (n → ∞, the program's arrays "
               "iid N(0, 1)) to its expectation over the limit rows (`Prog.fldR` at `Prog.uStar`, `Prog.zStar` of "
               "`Prog.Ostar`, ξ ~ N(0, I_K)), e.g. the feature change ms(Q_tp − Q_0p). No pivot or rank hypothesis. "
               "Not covered: test functions of degree > 1. Under the network's own iid initialization: "
               "`attention_adam_network_law`."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T : ℕ), {_P}.Reg c →
  ∀ {{D : ℕ}} (sel : Fin D → {_P}.Fld × ℕ × Fin S), (∀ k, (sel k).1.InRange T (sel k).2.1) →
  ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 →
  Programs.InProb.ToConst (M := {_P}.K S d T + 4)
    (fun n Ws => (∑ i, f fun k => {_P}.netFld c T Ws (sel k).1 (sel k).2.1 (sel k).2.2 i) / n)
    (∫ ξ, f (fun k => {_P}.fldR c (sel k).1 (sel k).2.1 (sel k).2.2 ({_P}.uStar c T ({_P}.Ostar c T) ξ)
      ({_P}.zStar c T ({_P}.Ostar c T) ξ)) ∂(Programs.stdPi ({_P}.K S d T)))
""",
)

ATTENTION_ADAM_STEP1_OUTPUT_SIGN = Claim(
    name="attention_adam_step1_output_sign",
    used_by="a sign law of the limit of `attention_adam_limit` (the step-1 output at position 0)",
    statement=("For every S ≥ 1, d, T ≥ 1 and every loss with Lipschitz ℓ', under `Prog.Reg`, linearly independent tokens, "
               "0 ≤ β₁ < 1 and η⟨x_0, k_0⟩ ≠ 0 (k_0 = Σ_q κ_0,q x_q, κ_0,q = Σ_p P_0,pq ℓ'_p(f_0p) at the limit "
               "moments `Prog.mStar`: `Prog.kTok`, `Prog.kapW`), the "
               "step-1 limit output at position 0 has the sign of −η⟨x_0, k_0⟩: η⟨x_0, k_0⟩ f*_10 < 0. "
               "f*_10 = E[v_1 Y_10] is a sum of three terms of that sign: the Onsager term of Ŷ_10 = W_O A_10/√n "
               "through the step-0 transposed use of W_O, the step-1 W_O event at position 0 and the step-0 readout "
               "update (`Prog.out10_sign`). Checked on the shipped run in tests/test_claims_attention_adam.py. First "
               "conjunct: the hypotheses hold at every S ≥ 1 for d = S, the standard-basis tokens, the logistic loss "
               "with label 1 at every position (then ⟨x_0, k_0⟩ = κ_0,0 < 0), η = 1, β = (0.9, 0.999), ε = 10⁻³."),
    terms=(),
    lean_identity=f"""
(∀ (S : ℕ) [NeZero S], ∃ c : {_P}.Cfg S S, (∀ p, c.dl p = Programs.GenX.ylogistic 1) ∧ {_P}.Reg c ∧
  LinearIndependent ℝ c.x ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧ c.adam.η ≠ 0 ∧
  ∀ T, c.adam.η * ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c T ({_P}.Ostar c T)) 0) b ≠ 0) ∧
∀ {{S d : ℕ}} [NeZero S] (c : {_P}.Cfg S d) (T : ℕ), {_P}.Reg c → LinearIndependent ℝ c.x → 0 ≤ c.adam.β₁ →
  c.adam.β₁ < 1 → 1 ≤ T →
  c.adam.η * ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c T ({_P}.Ostar c T)) 0) b ≠ 0 →
  c.adam.η * (∑ b, c.x 0 b * {_P}.kTok c ({_P}.kapW c ({_P}.mStar c T ({_P}.Ostar c T)) 0) b)
    * {_P}.momLim c T (.fm 1 0) < 0
""",
)

ATTENTION_ADAM_STEP1_PIVOT_VANISHES = Claim(
    name="attention_adam_step1_pivot_vanishes",
    used_by="statement quality: why `attention_adam_limit` uses the frozen ideal program for S ≥ 2",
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

ENTRY_ATTENTION_FLD_AVG_LIMIT = Claim(
    name="entry_attention_fld_avg_limit",
    used_by="The entry-form program limit in the attention network",
    statement=(
        "For a causal softmax head with fixed token embeddings, degree-one pseudo-Lipschitz averages of trained "
        "program fields converge in probability to their ideal row-law integrals. Q, K, V and O share one bounded "
        "Lipschitz matrix history direction U and retain cW with increment −η U/√n. The readout retains cv and "
        "adds −η times its own bounded Lipschitz history direction."
    ),
    terms=(),
    lean_identity=r"""
∀ {S d : ℕ} (c : Programs.AttentionAdam.Prog.Cfg S d) (p : Programs.AdamMlp.Plan c.adam),
  letI : Programs.AdamMlp.Plan c.adam := p
  ∀ (T : ℕ), Programs.AttentionAdam.Prog.EntryReg c →
    ∀ {D : ℕ} (sel : Fin D → Programs.AttentionAdam.Prog.Fld × ℕ × Fin S), (∀ j, (sel j).1.InRange T (sel j).2.1) →
      ∀ {f : (Fin D → ℝ) → ℝ} {L : ℝ}, Limits.PseudoLipschitz f L 1 →
      Programs.InProb.ToConst (M := Programs.AttentionAdam.Prog.K S d T + 4)
        (fun n Ws => (∑ i, f fun j => Programs.AttentionAdam.Prog.fldR c (sel j).1 (sel j).2.1 (sel j).2.2 (Programs.AttentionAdam.Prog.aA c T Ws i) (Programs.AttentionAdam.Prog.aZ c T Ws i)) / n)
        (∫ ξ, f (fun j => Programs.AttentionAdam.Prog.fldR c (sel j).1 (sel j).2.1 (sel j).2.2
          (Programs.AttentionAdam.Prog.uStar c T (Programs.AttentionAdam.Prog.Ostar c T) ξ) (Programs.AttentionAdam.Prog.zStar c T (Programs.AttentionAdam.Prog.Ostar c T) ξ)) ∂(Programs.stdPi (Programs.AttentionAdam.Prog.K S d T)))
""",
)

CLAIMS = (ENTRY_ATTENTION_FLD_AVG_LIMIT, ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
          ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
          ATTENTION_ADAM_WEIGHTS_RANK_S, ATTENTION_ADAM_T_STEPS_EXECUTED,
          ATTENTION_ADAM_OUTER_CONSISTENT, ATTENTION_ADAM_LIMIT, ATTENTION_ADAM_AVG_LIMIT,
          ATTENTION_ADAM_STEP1_OUTPUT_SIGN, ATTENTION_ADAM_STEP1_PIVOT_VANISHES)
