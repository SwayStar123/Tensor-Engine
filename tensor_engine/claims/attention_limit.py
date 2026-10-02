"""Softmax attention over a finite number of positions as a Tensor Program (Yang's treatment): limits at init and in
training.

Lean: statements generated into `formal/TensorEngine/Generated/AttentionLimit.lean`; proofs in
`formal/TensorEngine/Proofs/AttentionLimit.lean` (lemmas under `formal/TensorEngine/Proofs/AttentionLimit/`).
Formalization round 4.

The network (`Programs.AttnNet`): S fixed positions, fixed token representations H_p = Σ_c x_pc u_c (u_c iid N(0, 1)^n
columns of the embedding; frozen, not trained), one causal head, n x n matrices W_Q, W_K, W_V, W_O with iid N(0, 1)
entries, the muP forward `Ops.linear (1/√n)`, scores `Ops.contract (1/n)` (the 1/d attention scaling), `Ops.causalSoftmax`,
`Ops.attendMap`, readout f_p = `Ops.linear (1/n) [v]` of W_O A_p at every position, loss Σ_p ℓ_p(f_p), SGD with learning
rate η n on W_Q, W_K, W_V, W_O and the readout v. tests/test_claims_attention_limit.py checks that the engine's derived
muP SGD rules for this architecture (scores multiplier 1/n; W_q/k/v/o init n^-1/2, lr 1; readout init 1/n, lr 1/n) are
this network in another gauge.
"""
from __future__ import annotations

from .core import Claim

AREA = "AttentionLimit"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AttentionLimit.Limit", "TensorEngine.Proofs.AttentionLimit.Grad")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Programs.AttnNet.linprog_limit", "Programs.AttnNet.attn_wellOrdered", "Programs.AttnNet.attn_regular",
    "Programs.AttnNet.softmaxRow_lip", "Programs.AttnNet.net_hasDerivAt_dir", "Programs.AttnNet.cvp_zero_of_odd",
    "Programs.AttnNet.inv_all")

_NET = ("Network (`Programs.AttnNet`; S, d, T fixed, only the width n → ∞): inputs x_p ∈ ℝ^d (p < S positions), token "
        "representations H_p = Σ_c x_pc u_c with u_c the iid N(0, 1)^n columns of a FROZEN Gaussian embedding (the "
        "embedding is not trained); one causal head; W_Q, W_K, W_V, W_O : n x n with iid N(0, 1) entries; Q_p = "
        "`Ops.linear (1/√n) W_Q H_p` (K, V alike), scores S = `Ops.contract (1/n) Q K` (the muP 1/d attention scaling), "
        "P = `Ops.causalSoftmax S`, A = `Ops.attendMap P V`, Y_p = `Ops.linear (1/√n) W_O A_p`, outputs f_p = `Ops.linear "
        "(1/n) [v] Y_p` at every position (`nQ`, `nK`, `nV`, `nSc`, `nP`, `nA`, `nY`, `nF`); loss Σ_p ℓ_p(f_p) with "
        "ℓ_p' = `dl p`; the backward pass is the executed backward maps (`Ops.linearT`, `attendBackV`, `attendBackP`, "
        "`causalSoftmaxBack`, `contractBackA`, `contractBackB`; `bY`, ..., `bK`), one SGD step has learning rate η n on "
        "W_Q, W_K, W_V, W_O and v (`nStep`). Gaussian weights; S, d, T fixed. Gauge: a single head with head_dim = n. "
        "This is the engine's muP SGD rule set (`derive_for`; tests/test_claims_attention_limit.py::"
        "test_engine_rules_are_this_network) in another gauge: scores multiplier 1/n, W_q/k/v/o init n^-1/2 with lr 1, "
        "readout init 1/n with lr 1/n (W~ = W/√n, v~ = v/n). The engine also trains the embedding (lr n); it is frozen "
        "here.")

_PROGRAM = ("The program (`Programs.AttnNet.attnSpec`, a linear-coefficient NETSOR⊤+ program `Programs.AttnNet.Spec`): "
            "the instructions are the labels `Tag S d T` (embedding columns, the readout v_0, the moments "
            "⟨H_p, H_p'⟩_n, the G-vars W_Q H_p/√n, W_K H_p/√n, W_V H_p/√n, and in each block t ≤ T the score moments "
            "⟨Q_tp, K_tq⟩_n, the update moments ⟨A_rp', A_tp⟩_n and ⟨gy_rp', gy_tp⟩_n, the G-vars W_O A_tp/√n and "
            "W_Oᵀ gy_tp/√n, the outputs f_tp = ⟨v_t, Y_tp⟩_n and ⟨gA_tp, V_tq⟩_n), numbered by `Programs.AttnNet."
            "numbering` (rank, then encoding; dependencies go to smaller rank). Every vector of the trained network is "
            "a linear form in the G-vars with coefficients that are functions of the moments (`qF`, `kF`, `vvF`, `aF`, "
            "`yF`, `rdF`, `gyF`, `gAF`, `gVF`, `gQF`, `gKF`, recursion `sdF` over the blocks): Q_tp = fq_p − η Σ_(r<t,p') "
            "⟨H_p', H_p⟩ gQ_rp', P_tp = causal softmax of the score moments, A_tp = Σ_q P_tpq V_tq, Y_tp = fo_tp − η "
            "Σ ⟨A_rp', A_tp⟩ gy_rp', v_t = rd − η Σ ℓ_p'(f_rp') Y_rp', gy_tp = ℓ_p'(f_tp) v_t, gA_tp = bo_tp − η Σ "
            "⟨gy_rp', gy_tp⟩ A_rp', dS = P (dP − Σ dP P), gV = Σ_p P gA, gQ = Σ_q dS K, gK = Σ_p dS Q (gy, gA, gV, gQ, "
            "gK are n times the true gradients at Y, A, V, Q, K).")

ATTENTION_T_STEPS_EXECUTED = Claim(
    name="attention_t_steps_executed",
    used_by=("makes `attention_limit` / `attention_t_steps_limit` statements about T executed SGD steps of the attention "
             "network computed with the executed ops (contract, causalSoftmax, attendMap, linear and their backward maps)"),
    statement=("Exact, every width n, every weight value, by induction on the steps. " + _NET + " " + _PROGRAM + " Starting "
               "from the program's arrays as weights (W_Q, W_K, W_V, W_O = the four shared matrices, v = the G-var of "
               "`rd`, H_p from the embedding G-vars; `Programs.AttnNet.exSt` iterates `nStep`), after t ≤ T executed steps "
               "the weights have the outer-product form `Programs.AttnNet.Inv` (each matrix is its initial value minus "
               "η Σ_(r<t,p') g ⊗ in/√n with the scaled backward signal g and the input of event (r, p'); v_t is the form "
               "`rdF`), and the executed network computes the program: the output at position p is the program moment "
               "f_tp, the scores are the moments ⟨Q_tp, K_tq⟩_n, the attention weights are the causal softmax of the "
               "score moments (`pw`), the executed attendBackP of the backward signal is the moment ⟨gA_tp, V_tq⟩_n "
               "(exact identities: `Programs.AttnNet.inv_all`, `exec_out`, `exec_score`, `exec_attn`, `bwd_Pm`). Proof: "
               "the G-vars are the executed ops on the evaluated forms (`gvar_use`, `g_fq`, ..., `g_bo`: the program is "
               "well ordered, `attn_wellOrdered`: the forms of an instruction read only G-vars and moments of smaller "
               "rank), every moment is the average of the product of its two forms (`m_*`), a matrix of outer-product "
               "form acts by W z/√n = W_0 z/√n − η Σ ⟨in, z⟩_n g (`act_of_outer`, `actT_of_outer`), the executed "
               "backward maps give 1/n times the program's scaled signals (`bwd_*`) and one SGD step of learning rate η n "
               "extends the outer-product form by the event of step t (`inv_succ`). Not formalized: that the program's "
               "arrays have the iid N(0, 1) law of the weights (the row sums used for u_c and v_0 are iid N(0, 1), "
               "true)."),
    terms=(),
    lean_identity="""
∀ {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Programs.Idx (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n → ℝ) (t : Fin (T + 1)),
  Programs.AttnNet.Inv x η dl Ws t ∧ ∀ p q : Fin S,
    Programs.AttnNet.nF (Programs.AttnNet.exSt x η dl Ws t.val) (Programs.AttnNet.Htok x η dl Ws) p
      = Programs.GenX.momF (Programs.AttnNet.pPsi (Programs.AttnNet.numbering S d T)
            (Programs.AttnNet.attnSpec x η dl))
          (Programs.AttnNet.pG (Programs.AttnNet.numbering S d T) (Programs.AttnNet.attnSpec x η dl) Ws)
          ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.fm t p)) ∧
    Programs.AttnNet.nSc (Programs.AttnNet.exSt x η dl Ws t.val) (Programs.AttnNet.Htok x η dl Ws) p q
      = Programs.GenX.momF (Programs.AttnNet.pPsi (Programs.AttnNet.numbering S d T)
            (Programs.AttnNet.attnSpec x η dl))
          (Programs.AttnNet.pG (Programs.AttnNet.numbering S d T) (Programs.AttnNet.attnSpec x η dl) Ws)
          ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.sc t p q)) ∧
    Programs.AttnNet.nP (Programs.AttnNet.exSt x η dl Ws t.val) (Programs.AttnNet.Htok x η dl Ws) p q
      = Programs.AttnNet.pw (Programs.AttnNet.mtA x η dl Ws) t p q ∧
    Programs.AttnNet.bPm dl (Programs.AttnNet.exSt x η dl Ws t.val) (Programs.AttnNet.Htok x η dl Ws) p q
      = Programs.GenX.momF (Programs.AttnNet.pPsi (Programs.AttnNet.numbering S d T)
            (Programs.AttnNet.attnSpec x η dl))
          (Programs.AttnNet.pG (Programs.AttnNet.numbering S d T) (Programs.AttnNet.attnSpec x η dl) Ws)
          ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.dp t p q))
""",
)

ATTENTION_BACKWARD_IS_GRADIENT = Claim(
    name="attention_backward_is_gradient",
    used_by=("`attention_t_steps_executed`: the executed backward pass used by the SGD step is the gradient of the loss "
             "through softmax attention"),
    statement=("Exact, every width n, every weight value. The executed attention network of `attention_t_steps_executed` "
               "(S positions fixed, tokens H : Fin S → Fin n → ℝ given, weights `Programs.AttnNet.NW n`: W_Q, W_K, W_V, "
               "W_O, v) with the loss Σ_p ℓ_p(f_p) (`lossN`), where each ℓ_p is differentiable with derivative `dl p`. The "
               "executed backward pass (`bY`: ℓ_p'(f_p) v/n; `bA` = `Ops.linearT`; `bV` = `Ops.attendBackV`; `bPm` = "
               "`Ops.attendBackP`; `bSc` = `Ops.causalSoftmaxBack`; `bQ`, `bK` = `Ops.contractBackA`, `contractBackB` with "
               "factor 1/n; weight gradients `gWQ`, ..., `gWO`, `gv`) is the gradient: for every direction D (all five weight "
               "groups at once) the derivative of t ↦ loss(W + t D) at 0 is Σ (gradient entry) (direction entry) "
               "(`gradDot`). Proof: forward-mode differentiation through the network (tangents `tQ`, ..., `tF`; the softmax "
               "along a curve of scores, `softmaxRow_hasDerivAt_curve`) and the adjoint identity (`adjoint`: the linear / "
               "linearT, attendMap / attendBackP, attendBackV, the symmetric softmax Jacobian (`back_symm`) and contract / "
               "contractBackA, contractBackB adjoint pairs). Coordinate derivatives are the special case D = one entry."),
    terms=(),
    lean_identity="""
∀ {S n : ℕ} (ℓ dl : Fin S → ℝ → ℝ), (∀ p f, HasDerivAt (ℓ p) (dl p f) f) →
  ∀ (W D : Programs.AttnNet.NW n) (H : Fin S → Fin n → ℝ),
    HasDerivAt (fun t => Programs.AttnNet.lossN ℓ (W.line D t) H) (Programs.AttnNet.gradDot dl W D H) 0
""",
)

ATTENTION_LIMIT = Claim(
    name="attention_limit",
    used_by=("the width limit of softmax attention along T muP SGD steps: scores, attention weights, outputs and the "
             "backward moments converge to Gaussian expectations; `attention_t_steps_limit`, `attention_init_uniform`"),
    statement=(_NET + " " + _PROGRAM + " Hypotheses: every loss derivative `dl p` is Lipschitz (e.g. the squared loss "
               "f − y_p, witnessed in Lean by `Programs.AttnNet.lip_sub`; other Lipschitz derivatives, e.g. the logistic loss, are covered by the hypothesis but not witnessed in Lean); nothing else (no rank, pivot or nondegeneracy hypothesis; the softmax "
               "is 2-Lipschitz in the scores, `softmaxRow_lip`, and the weights are bounded). Then every degree-1 "
               "pseudo-Lipschitz average (1/n) Σ_i f(g_i) of the G-vars of the program and every moment (the scores "
               "⟨Q_tp, K_tq⟩_n, the update inner products, the outputs f_tp, ⟨gA_tp, V_tq⟩_n) converges in "
               "probability to the limit row-map value (`attnLimAvg`, `attnMomStar`: the Gaussian expectation under the "
               "limit row map of `Programs.GenX.netsorGenM_master_frozen`, whose Gram-Schmidt coefficients and Ż terms "
               "are the NETSOR⊤+ limit). Proof: the program is a linear-coefficient program (`Programs.AttnNet.Spec`): "
               "every coefficient is pseudo-Lipschitz in the moments (`attn_regular`: sums, products, the Lipschitz loss "
               "derivative of an output moment, the 2-Lipschitz softmax of score moments), so the inputs are mean-square "
               "stable and the moment averages have stable averages (`linprog_limit`, via `msStab_lev`, `avgStab_psi`) "
               "and `netsorGenM_master_frozen` applies. Scores are moments (averages of products of G-vars): "
               "in the limit they are expectations of products of Gaussian coordinates. NOT covered: S → ∞ (S, d, T "
               "fixed; the engine's −keys softmax reading assumes spread attention, round-3 engine finding 1: here every "
               "attention weight is a continuous function of the score moments, and for S fixed the weights are "
               "bounded below on every compact set of scores, so the reading holds, but nothing is claimed as S grows); "
               "test functions of degree > 1; trained embeddings (frozen here); Adam and several heads; "
               "non-Gaussian weights; rates."),
    terms=(),
    lean_identity="""
(∀ y : ℝ, Programs.GenX.Lip (fun f : ℝ => f - y)) ∧
∀ {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ), (∀ p, Programs.GenX.Lip (dl p)) →
  (∀ (f : (Fin (Programs.AttnNet.nIns (Programs.AttnNet.numbering S d T)) → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n
          {Ws | ε ≤ |(∑ i, f (Programs.AttnNet.pG (Programs.AttnNet.numbering S d T)
              (Programs.AttnNet.attnSpec x η dl) Ws i)) / n - Programs.AttnNet.attnLimAvg x η dl f|})
        Filter.atTop (nhds 0)) ∧
  (∀ b ≤ Programs.AttnNet.nIns (Programs.AttnNet.numbering S d T), ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n
        {Ws | ε ≤ |Programs.GenX.momF (Programs.AttnNet.pPsi (Programs.AttnNet.numbering S d T)
            (Programs.AttnNet.attnSpec x η dl))
          (Programs.AttnNet.pG (Programs.AttnNet.numbering S d T) (Programs.AttnNet.attnSpec x η dl) Ws) b
          - Programs.AttnNet.attnMomStar T x η dl b|})
      Filter.atTop (nhds 0))
""",
)

ATTENTION_T_STEPS_LIMIT = Claim(
    name="attention_t_steps_limit",
    used_by=("validation (tests/test_claims_attention_limit.py::test_limit_numeric): the executed attention network "
             "trained by SGD converges at infinite width, including attention weights and the backward signal of the "
             "attention probabilities"),
    statement=(_NET + " Hypotheses: every `dl p` Lipschitz. NOT assumed: any nondegeneracy; the executed network's weights "
               "start at the program's arrays (`attention_t_steps_executed`). Then for every step t ≤ T and positions p, q: "
               "(1) the executed output f_tp, (2) the executed score s_tpq = ⟨Q_tp, K_tq⟩_n, (3) the executed attention "
               "weight P_tpq = `Ops.causalSoftmax`, and (4) the executed `Ops.attendBackP` of the backward signal "
               "(the gradient of the loss w.r.t. P_tpq) each converge in probability, to the limit moments m*_(fm t p), "
               "m*_(sc t p q), the causal softmax of the limit scores, and m*_(dp t p q) respectively "
               "(`attnMomStar`). Proof: `attention_t_steps_executed` (they ARE program moments at every width) and "
               "`attention_limit`; (3) by continuity of the 2-Lipschitz softmax. Numerically (Monte Carlo of the limit "
               "row map, tests/test_claims_attention_limit.py::test_feature_learning_in_attention; NOT proved) the "
               "limit scores are still 0 after one SGD step and nonzero after two (numerical; Monte Carlo of the limit "
               "confirmed against the executed width 512 / 2048 program in test_limit_numeric_after_training): the "
               "first-step loss gradient at the attention probabilities dP_0 = ⟨gA_0, V_0⟩_n is a contraction of "
               "independent Gaussians (limit 0). So the engine's maximal-update envelope for W_Q / W_K is not attained "
               "at step 1, because this alignment coefficient dP_0 vanishes (feature learning in attention is delayed "
               "by one step); W_V / W_O attain theirs at step 0. Not covered: S → ∞, trained embeddings (frozen here), Adam, several heads."),
    terms=(),
    lean_identity="""
∀ {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ), (∀ p, Programs.GenX.Lip (dl p)) →
  ∀ (t : Fin (T + 1)) (p q : Fin S),
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n)
      (fun n Ws => Programs.AttnNet.nF (Programs.AttnNet.exSt x η dl Ws t.val) (Programs.AttnNet.Htok x η dl Ws) p)
      (Programs.AttnNet.attnMomStar T x η dl ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.fm t p))) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n)
      (fun n Ws => Programs.AttnNet.nSc (Programs.AttnNet.exSt x η dl Ws t.val) (Programs.AttnNet.Htok x η dl Ws) p q)
      (Programs.AttnNet.attnMomStar T x η dl ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.sc t p q))) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n)
      (fun n Ws => Programs.AttnNet.nP (Programs.AttnNet.exSt x η dl Ws t.val) (Programs.AttnNet.Htok x η dl Ws) p q)
      (Ops.causalSoftmaxRow p (fun j => Programs.AttnNet.attnMomStar T x η dl
        ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.sc t p j))) q) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n)
      (fun n Ws => Programs.AttnNet.bPm dl (Programs.AttnNet.exSt x η dl Ws t.val) (Programs.AttnNet.Htok x η dl Ws) p q)
      (Programs.AttnNet.attnMomStar T x η dl ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.dp t p q)))
""",
)

ATTENTION_INIT_UNIFORM = Claim(
    name="attention_init_uniform",
    used_by=("the engine's softmax-at-init reading (`softmax_uniform_init`): at initialisation attention is exactly "
             "uniform over the causal window in the infinite-width limit when W_Q and W_K are independent; "
             "tests/test_claims_attention_limit.py::test_init_scores_vanish"),
    statement=(_NET + " At initialisation (step 0, W_Q and W_K independent iid N(0, 1)): the score moment "
               "⟨Q_0p, K_0q⟩_n = (1/n) Σ_i (W_Q H_p/√n)_i (W_K H_q/√n)_i has limit 0 (`attnMomStar_sc_zero`), so the "
               "limit attention is exactly uniform over the causal window: the executed attention weight P_pq of the "
               "network (before any step) converges in probability to 1/(p+1) for q ≤ p and to 0 for q > p (the "
               "masked keys). Hypotheses: every `dl p` Lipschitz (the program contains the backward pass; the "
               "forward quantities at step 0 do not depend on `dl`). Proof: the score moment is a limit in "
               "probability (`attention_limit`) of a sequence that is ODD under the flip W_Q ↦ −W_Q (the G-var of "
               "`fq p` flips sign, those of `fk q` and of the embedding columns do not, `score_odd`) and the Gaussian "
               "law of the matrices is invariant under the flip (`flipE_measurePreserving`), and a limit in "
               "probability of a sequence with a measure-preserving sign-reversing symmetry is 0 "
               "(`cvp_zero_of_odd`); then the softmax of the constant scores 0 is uniform "
               "(`causalSoftmaxRow_const`). Fixed S: this says nothing about S → ∞ (the engine's −keys reading "
               "assumes spread attention, round-3 engine finding 1; at init the limit attention IS spread, with "
               "K_eff = p + 1). Frozen embeddings; Gaussian init; width limit only."),
    terms=(),
    lean_identity="""
∀ {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ), (∀ p, Programs.GenX.Lip (dl p)) →
  ∀ (p q : Fin S),
    Programs.AttnNet.attnMomStar T x η dl ((Programs.AttnNet.numbering S d T).idx
      (Programs.AttnNet.Tag.sc (Programs.AttnNet.t0 T) p q)) = 0 ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n)
      (fun n Ws => Programs.AttnNet.nSc (Programs.AttnNet.exSt x η dl Ws 0) (Programs.AttnNet.Htok x η dl Ws) p q) 0 ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n)
      (fun n Ws => Programs.AttnNet.nP (Programs.AttnNet.exSt x η dl Ws 0) (Programs.AttnNet.Htok x η dl Ws) p q)
      (if q ≤ p then 1 / (((p : ℕ) : ℝ) + 1) else 0)
""",
)

CLAIMS: tuple[Claim, ...] = (ATTENTION_T_STEPS_EXECUTED, ATTENTION_BACKWARD_IS_GRADIENT, ATTENTION_LIMIT,
                             ATTENTION_T_STEPS_LIMIT, ATTENTION_INIT_UNIFORM)
