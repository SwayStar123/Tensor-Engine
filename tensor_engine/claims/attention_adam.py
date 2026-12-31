"""Exact rank-S Adam algebra needed for the attention tensor program."""
from __future__ import annotations

from .core import Claim

AREA = "AttentionAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.AttentionAdam.Bridge", "TensorEngine.Proofs.AttentionAdam.NetSign",
                "TensorEngine.Proofs.AttentionAdam.OuterRegular")
EXTRA_THEOREMS: tuple[str, ...] = ()

ATTENTION_ADAM_RANK_S_OUTER = Claim(
    name="attention_adam_rank_s_outer",
    used_by="standalone finite-width identity",
    statement=("For rank-S gradient histories and a valid Adam configuration, the finite-width trained matrix's "
               "forward and transposed actions equal the initial actions minus the summed Adam corrections."),
    terms=(),
    lean_identity="""
∀ (S t m n : ℕ) (c : Programs.AdamMlp.Cfg) (W₀ : Fin m → Fin n → ℝ)
  (left : Fin t → Fin S → Fin m → ℝ) (right : Fin t → Fin S → Fin n → ℝ)
  (lr scale : ℝ) (x : Fin n → ℝ) (y : Fin m → ℝ),
  ∀ (hf_optimizer_betas : 0 ≤ c.β₁) (hf_optimizer_betas : c.β₁ < 1), 0 < c.β₂ →
  ∀ (hf_optimizer_betas : c.β₂ < 1), 0 < c.ε →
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
∀ (c : Programs.AdamMlp.Cfg), 0 < c.β₂ → ∀ (hf_optimizer_betas : c.β₂ < 1), 0 < c.ε → ∀ (S t : ℕ),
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
  ∀ (hf_optimizer_betas : 0 ≤ c.β₁) (hf_optimizer_betas : c.β₁ < 1), 0 < c.β₂ →
  ∀ (hf_optimizer_betas : c.β₂ < 1), 0 < c.ε →
  (Programs.AttentionAdam.matrixRun c lr
    (fun r i j => if h : r < t then ∑ p, left ⟨r, h⟩ p i * right ⟨r, h⟩ p j else 0) W₀ t).weight =
    Programs.AttentionAdam.trained c W₀ left right lr
""",
)

ATTENTION_ADAM_RUN_EXECUTED = Claim(
    name="attention_adam_run_executed",
    used_by="`attention_adam_weights_rank_s`: per-matrix Adam runs",
    statement=("For valid shared beta values and supplied positive epsilons, all five finite-width attention "
               "parameters equal independent Adam runs on their preceding executed gradient histories."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (lr eps : Fin 5 → ℝ) (S n : ℕ)
  (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ)
  (W₀ : Programs.AttnNet.NW n) (t : ℕ),
  ∀ (hf_optimizer_betas : 0 ≤ c.β₁) (hf_optimizer_betas : c.β₁ < 1), 0 < c.β₂ →
  ∀ (hf_optimizer_betas : c.β₂ < 1), (∀ u, 0 < eps u) →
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
    used_by="standalone finite-width identity",
    statement=("For valid shared beta values and supplied positive epsilons, all five finite-width attention "
               "parameters equal their rank-S Adam weight-history formulas."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (lr eps : Fin 5 → ℝ) (S n : ℕ)
  (dl : Fin S → ℝ → ℝ) (H : Fin S → Fin n → ℝ)
  (W₀ : Programs.AttnNet.NW n) (t : ℕ),
  ∀ (hf_optimizer_betas : 0 ≤ c.β₁) (hf_optimizer_betas : c.β₁ < 1), 0 < c.β₂ →
  ∀ (hf_optimizer_betas : c.β₂ < 1), (∀ u, 0 < eps u) →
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


_P = "Programs.AttentionAdam.AsNet"

ATTENTION_ADAM_OUTER_CONSISTENT = Claim(
    name="attention_adam_outer_consistent",
    used_by="the ideal program of `attention_adam_limit` exists",
    statement=("If every ℓ_p' is Lipschitz, 0 < β₂ < 1 and ε > 0 (`AsNet.Reg`), the net's limit outer functions "
               "`Net.Ostar` (one per outer event: the forward uses of W_Q, W_K, W_V, W_O at each step and position, "
               "the transposed use of W_O at each step; each a function of the row's history in ℝ^(tS)) are Lipschitz "
               "(`Net.OuterPL`) and consistent (`Net.Consistent`): each is the expectation of its rank-S Adam outer "
               "form under the limit law of the ideal NETSOR⊤+ program it defines. The net (`AsNet.net`) is the "
               "attention network as an `AdamNet.Net`: matrices W_Q, W_K, W_V, W_O, the embedding columns (zero "
               "gradient: frozen) and the readout v."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T : ℕ), {_P}.Reg c →
  ({_P}.net c).OuterPL (({_P}.net c).Ostar T) ∧ ({_P}.net c).Consistent T (({_P}.net c).Ostar T)
""",
)


def _limits(T: str) -> str:
    """The conclusion of the limit theorems after t ≤ T steps."""
    return f"""
    (∀ p, Programs.CvP (Programs.matsLaw (({_P}.net c).nMat {T})) (fun _ Ws => Programs.AttnNet.nF
        ({_P}.exec c {T} Ws t).weights ({_P}.Htok c {T} Ws) p) ({_P}.momLim c {T} t (.f p))) ∧
    (∀ p q, Programs.CvP (Programs.matsLaw (({_P}.net c).nMat {T})) (fun _ Ws => Programs.AttnNet.nSc
        ({_P}.exec c {T} Ws t).weights ({_P}.Htok c {T} Ws) p q) ({_P}.momLim c {T} t (.s p q))) ∧
    (∀ p q, Programs.CvP (Programs.matsLaw (({_P}.net c).nMat {T})) (fun _ Ws => Programs.AttnNet.nP
        ({_P}.exec c {T} Ws t).weights ({_P}.Htok c {T} Ws) p q)
      (Ops.causalSoftmaxRow p (fun k => {_P}.momLim c {T} t (.s p k)) q)) ∧
    (∀ p q, Programs.CvP (Programs.matsLaw (({_P}.net c).nMat {T})) (fun _ Ws => Programs.AttnNet.bPm c.dl
        ({_P}.exec c {T} Ws t).weights ({_P}.Htok c {T} Ws) p q) ({_P}.momLim c {T} t (.dp p q)))"""


ATTENTION_ADAM_LIMIT = Claim(
    name="attention_adam_limit",
    used_by="the infinite-width limit of the attention Adam program (every S, T and loss with Lipschitz ℓ')",
    statement=("Probabilistic. Under `AsNet.Reg` only (every ℓ_p' Lipschitz, 0 < β₂ < 1, ε > 0), for every S, d, T, "
               "tokens x_p and loss with Lipschitz ℓ': the outputs, scores, attention weights and attendBackP after "
               "t ≤ T steps of the shipped Adam run (`AsNet.exec`: lr η/√n, eps ε/(n√n) on the matrices, lr η, eps "
               "ε/n on v, the engine's μP Adam rules in this gauge, but W_Q, W_K, W_V's eps, which the shipped "
               "engine sizes at their init reading, below these by seq^-1/2 n^-1/2, seq^-1/2 n^-1/2 and "
               "seq^-1/2: not covered; the embedding U is not trained, its gradient is zero in the Lean run; "
               "the Lean update reads x/0 as 0 (torch's update when 1 − β^t ≠ 0); the run from the net's "
               "arrays is the net's executed run, `AsNet.toIR_run`) converge in probability (n → ∞, the arrays "
               "iid N(0, 1)) to the "
               "net's limit moments `AsNet.momLim` (the attention weights to the causal softmax of the limit "
               "scores). No pivot or rank hypothesis: the generic AdamNet limit (`Net.mom_limit`) compares the "
               "executed program with the frozen ideal program, whose inputs read the limit moments in place of "
               "its own, so it is moment-free and obeys the master theorem. The ideal program that reads its own "
               "moments is not rank stable: at the frozen-token uses (their inputs repeat at every step, so their "
               "pivots vanish, `Net.pRow_repeat`, `GenX.ParamControlled.Spec.not_piv_of_comb`) and, beyond "
               "duplicates, at the step-1 W_O uses for S ≥ 2 (`attention_adam_step1_pivot_vanishes`). This is why "
               "the frozen one is used."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T : ℕ), {_P}.Reg c →
  ∀ (t : ℕ) (hd_step_index : t ≤ T),{_limits("T")}
""",
)

ATTENTION_ADAM_AVG_LIMIT = Claim(
    name="attention_adam_avg_limit",
    used_by="the infinite-width limit of the attention Adam program: the trained rows, not only the moments",
    statement=("Probabilistic. Under `AsNet.Reg` only (every ℓ_p' Lipschitz, 0 < β₂ < 1, ε > 0), for every S, d, T, "
               "tokens x_p and loss with Lipschitz ℓ': every degree-1 pseudo-Lipschitz average (1/n) Σ_i f(q_i) of "
               "the executed network's fields (`AsNet.fldW`: Q_tp, K_tp, V_tp, A_tp, Y_tp and v_t, and n times the "
               "backward signals ∂L/∂Y_tp, ∂L/∂A_tp, ∂L/∂V_tp, ∂L/∂Q_tp, ∂L/∂K_tp, for t ≤ T; same run as "
               "`attention_adam_limit`) converges in probability (n → ∞, the arrays iid N(0, 1)) to its "
               "expectation over the net's limit rows (`AsNet.fldLim`: `Net.reR` at `Net.uStar`, `Net.zStar` of "
               "`Net.Ostar`, ξ ~ N(0, I_K)), e.g. the feature change ms(Q_tp − Q_0p). No pivot or rank hypothesis. "
               "Not covered: test functions of degree > 1. Under the network's own iid initialization: "
               "`attention_adam_network_law`."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T : ℕ), {_P}.Reg c →
  ∀ {{D : ℕ}} (sel : Fin D → {_P}.Fld × ℕ × Fin S) (hd_step_index : ∀ k, (sel k).2.1 ≤ T),
  ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 →
  Programs.CvP (Programs.matsLaw (({_P}.net c).nMat T))
    (fun n Ws => (∑ i, f fun k => {_P}.fldW c ({_P}.exec c T Ws (sel k).2.1).weights ({_P}.Htok c T Ws)
      (sel k).1 (sel k).2.2 i) / n)
    ({_P}.fldLim c T sel f)
""",
)

ATTENTION_ADAM_STEP1_OUTPUT_SIGN = Claim(
    name="attention_adam_step1_output_sign",
    used_by="a sign law of the limit of `attention_adam_limit` (the step-1 output at position 0)",
    statement=("For every S ≥ 1, d, T ≥ 1 and every loss with Lipschitz ℓ', under `AsNet.Reg`, linearly independent "
               "tokens, 0 ≤ β₁ < 1 and η⟨x_0, k_0⟩ ≠ 0 (κ_0,q = Σ_p P_0,pq ℓ'_p(f_0p) at the net's step-0 limit "
               "scores and outputs (`kap0`, from `momLim`), k_0 = Σ_q κ_0,q x_q (`kTok`)), the step-1 limit output at "
               "position 0 has the sign of −η⟨x_0, k_0⟩: η⟨x_0, k_0⟩ f*_10 < 0. The conclusion is about "
               "`momLim c T 1 (.f 0)`, the limit of the executed f_10 (`attention_adam_limit`). f*_10 = E[v_1 Y_10] "
               "is a sum of three terms of that sign: the Onsager term of Ŷ_10 = W_O A_10/√n, which runs through the "
               "step-0 transposed use of W_O (`bO`, with bA_p = ℓ'_p(f_0p)·bO, whose G-var is v̂_0), the step-1 W_O "
               "event at position 0 and the step-0 readout update (`AsNet.out10_sign`). First conjunct: the "
               "hypotheses hold at every S ≥ 1 for "
               "d = S, the standard-basis tokens, the logistic loss with label 1 at every position (then "
               "⟨x_0, k_0⟩ = κ_0,0 < 0), η = 1, β = (0.9, 0.999), ε = 10⁻³."),
    terms=(),
    lean_identity=f"""
(∀ (S : ℕ) [hr_at_least_one_term : NeZero S], ∃ c : {_P}.Cfg S S, (∀ p, c.dl p = Programs.GenX.ylogistic 1) ∧
  {_P}.Reg c ∧
  LinearIndependent ℝ c.x ∧ 0 ≤ c.adam.β₁ ∧ c.adam.β₁ < 1 ∧ c.adam.η ≠ 0 ∧
  ∀ T, c.adam.η * ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kap0 c T) b ≠ 0) ∧
∀ {{S d : ℕ}} [hr_at_least_one_term : NeZero S] (c : {_P}.Cfg S d) (T : ℕ), {_P}.Reg c → LinearIndependent ℝ c.x →
  ∀ (hf_optimizer_betas : 0 ≤ c.adam.β₁),
  ∀ (hf_optimizer_betas : c.adam.β₁ < 1) (hd_step_index : 1 ≤ T),
  c.adam.η * ∑ b, c.x 0 b * {_P}.kTok c ({_P}.kap0 c T) b ≠ 0 →
  c.adam.η * (∑ b, c.x 0 b * {_P}.kTok c ({_P}.kap0 c T) b) * {_P}.momLim c T 1 (.f 0) < 0
""",
)

ATTENTION_ADAM_STEP1_PIVOT_VANISHES = Claim(
    name="attention_adam_step1_pivot_vanishes",
    used_by="statement quality: why `attention_adam_limit` uses the frozen ideal program",
    statement=("For every configuration with `AsNet.Reg`, every T ≥ 1 and any two distinct positions p ≠ p' (so "
               "S ≥ 2), the limit pivots (`GenX.ParamControlled.Spec.piv` of `Net.limP`) of the step-1 forward uses "
               "of W_O at p and p' are not both nonzero. In the net encoding the inputs of the frozen-token uses of "
               "W_Q, W_K, W_V repeat at every step, so their pivots vanish (`Net.pRow_repeat`, "
               "`GenX.ParamControlled.Spec.not_piv_of_comb`; not part of this claim). "
               "This claim is about the W_O forward class, which has no duplicates: for S ≥ 2 and T ≥ 1 the "
               "step-1 inputs A_1p = Σ_q P_1,pq (V_0q − η λ_q g(v̂_0)) add at most one direction "
               "to span{A_0q}, so at most one step-1 W_O pivot is nonzero, in any order of the step-1 uses. The step-0 "
               "W_V gradient is rank one (every position's backward signal is ℓ'_p(f_0p) times the transposed G-var "
               "v̂_0 = W_Oᵀ v_0/√n), so the step-1 W_V event at q is G_q(κ v̂_0) with G_q(a) = E[ψ(Σ_p a_p H_p) H_q]; "
               "H_q − λ_q c is uncorrelated with c = Σ_p κ_p H_p, hence averages out (reflection symmetry of the "
               "Gaussian image law), so G_q(κ y) = λ_q g(y) for one g (`AsNet.Ostar_prop`); span{V_0q} = span{A_0q} "
               "since P_0 is lower triangular with positive diagonal. The ideal program is therefore not rank stable "
               "even after removing duplicate uses."),
    terms=(),
    lean_identity=f"""
∀ {{S d : ℕ}} (c : {_P}.Cfg S d) (T : ℕ) (hd_step_index : 1 ≤ T), {_P}.Reg c → ∀ p p' : Fin S,
  ∀ (hd_distinct_indices : p ≠ p'),
  ¬ ((({_P}.net c).limP T).piv (({_P}.net c).slot (.Y p) 1) ∧
    (({_P}.net c).limP T).piv (({_P}.net c).slot (.Y p') 1))
""",
)

CLAIMS = (ATTENTION_ADAM_RANK_S_OUTER, ATTENTION_ADAM_RANK_S_OUTER_REGULAR,
          ATTENTION_ADAM_MATRIX_INVARIANT, ATTENTION_ADAM_RUN_EXECUTED,
          ATTENTION_ADAM_WEIGHTS_RANK_S,
          ATTENTION_ADAM_OUTER_CONSISTENT, ATTENTION_ADAM_LIMIT, ATTENTION_ADAM_AVG_LIMIT,
          ATTENTION_ADAM_STEP1_OUTPUT_SIGN, ATTENTION_ADAM_STEP1_PIVOT_VANISHES)
