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
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AttentionLimit.Chain", "TensorEngine.Proofs.AttentionLimit.Limit",
                                 "TensorEngine.Proofs.UpdateActions.Adam")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Programs.AttnNet.Step2.score2_closed", "Programs.AttnNet.Step2.score2_ne_zero", "Programs.AttnNet.Step2.score2_leading",
    "Programs.AttnNet.Step2.score2_example", "Rules.Actions.adamDir_one_step", "Rules.Actions.row_sign",
    "Rules.Actions.row_small", "Programs.AttnNet.linprog_limit", "Programs.AttnNet.attn_wellOrdered", "Programs.AttnNet.attn_regular",
    "Programs.AttnNet.softmaxRow_lip", "Programs.AttnNet.net_hasDerivAt_dir", "Programs.AttnNet.cvp_zero_of_odd",
    "Programs.AttnNet.inv_all", "Programs.AttnNet.gen_isq", "Programs.AttnNet.gen_invn",
    "Programs.AttnNet.gen_forward", "Programs.AttnNet.gen_backward", "Programs.AttnNet.gen_step",
    "Programs.AttnNet.Step2G.score2_rep")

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
               "f − y_p, witnessed in Lean by `Programs.GenX.lip_sub`; other Lipschitz derivatives, e.g. the logistic loss, are covered by the hypothesis but not witnessed in Lean); nothing else (no rank, pivot or nondegeneracy hypothesis; the softmax "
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
               "`attention_limit`; (3) by continuity of the 2-Lipschitz softmax. For any token matrix and the squared loss the "
               "step-1 limit scores are 0 and the step-2 limit scores equal −2η G dS₁ G (`attention_step2_tokens`; "
               "nonzero on its witness; orthonormal case `attention_step2_limit_general`): at step 1 the "
               "first-step loss gradient at the attention probabilities dP_0 = ⟨gA_0, V_0⟩_n is a contraction of "
               "independent Gaussians (limit 0). So the engine's maximal-update envelope for W_Q / W_K is not attained "
               "at step 1, because this alignment coefficient dP_0 vanishes (feature learning in attention is delayed "
               "by one step); W_V / W_O attain theirs at step 0. Not covered: S → ∞, trained embeddings (frozen here), several heads; Adam: "
               "`attention_adam_limit` (every S, T and loss with Lipschitz ℓ', under `Prog.Reg` only)."),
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

ATTENTION_STEP2_CLOSED_FORM = Claim(
    name="attention_step2_closed_form",
    used_by=("the second-step scores of the muP attention limit: the exact coefficient (tests/test_claims_attention_limit.py::"
             "test_step2_closed_form, experiments/attn_step2.py) and the unit_scores resolution"),
    statement=("THE ALGEBRA OF THE LIMIT CALCULUS for the network of `Programs.AttnNet` with S = 2 positions, orthonormal "
               "frozen token representations <H_p, H_p'> = delta and the squared loss, T = 2 SGD steps; this claim is only "
               "the polynomial algebra (`ring` on hand-defined polynomials); that these polynomials ARE the limit moments "
               "`attnMomStar` is the separate claim `attention_step2_limit` (derived from the limit row map). Calculus rules "
               "(the hand derivation; each is a lemma of the Gram evaluation in `attention_step2_limit`): fresh Gaussian vectors are orthonormal; W^T W / n = I on vectors independent "
               "of W; G = W_O^T v_0 / sqrt n is fresh with <G, G> = 1; the first-step gradient dP_0 and the scores of steps "
               "0, 1 vanish (`attention_init_uniform`; the step-1 zeros are re-derived in `attention_step2_limit`), so P is the causal uniform window. "
               "Then (c_0 = -y, M_(pp') = sum_q P_pq P_p'q, g_q = sum_p P_pq c_0p, m = M c_0): f_1 = -3 eta m "
               "(the readout update, the W_O update and the change of V_1 through G contribute eta m each), c_1 = f_1 - y, "
               "gA_1p = c_1p [G - 2 eta sum_p' c_0p' A_0p'], V_1q = fv_q - eta g_q G, dP_1(p, q) = <gA_1p, V_1q> = "
               "-3 eta c_1p g_q, dS_1(p, .) = P_p (dP_1(p, .) - <dP_1(p, .), P_p>), and Q_2p = fq_p - eta sum_q dS_1pq fk_q, "
               "K_2q = fk_q - eta sum_p dS_1pq fq_p give score_2(p, q) = -2 eta dS_1(p, q). In Lean (`Step2`): for S = 2, "
               "score_2(1, 0) = (3 eta^2 / 2) y_0 [(1 - 3 eta / 2) y_1 - (3 eta / 2) y_0] = (3/2) eta^2 y_0 y_1 + O(eta^3), "
               "score_2(1, 1) = -score_2(1, 0), score_2(0, .) = 0, and the score is nonzero unless eta = 0, y_0 = 0 or "
               "(1 - 3 eta / 2) y_1 = (3 eta / 2) y_0 (e.g. eta = 1/2, y = (1, 1): -3/16). The same formulas hold for a "
               "non-uniform causal P (unit-scaled scores: the scores do not move at step 1 either, P = softmax of the init "
               "scores): `experiments/attn_unit_scores.py`. Validation: the closed form agrees with the Monte Carlo of the "
               "NETSOR-plus limit row map (eta = 0.2, 0.5, 1.0: f_1, dP_1, score_2 within 1-3%) and with width 256 / 1024 / 4096 "
               "runs (3 seeds)."),
    terms=(),
    lean_identity="""
∀ (η : ℝ) (y : Fin 2 → ℝ),
  Programs.AttnNet.Step2.score2 η y 1 0
      = (3 * η ^ 2 / 2) * y 0 * ((1 - 3 * η / 2) * y 1 - (3 * η / 2) * y 0) ∧
  Programs.AttnNet.Step2.score2 η y 1 1 = - Programs.AttnNet.Step2.score2 η y 1 0 ∧
  (∀ q, Programs.AttnNet.Step2.score2 η y 0 q = 0) ∧
  (η ≠ 0 → y 0 ≠ 0 → (1 - 3 * η / 2) * y 1 ≠ (3 * η / 2) * y 0 → Programs.AttnNet.Step2.score2 η y 1 0 ≠ 0)
""",
)

ATTENTION_STEP2_LIMIT_GENERAL = Claim(
    name="attention_step2_limit_general",
    used_by=("the second-step scores of the muP attention limit are nonzero for any sequence length: a theorem about "
             "the limit object (`attnMomStar`) and the executed network (tests/test_claims_attention_limit.py::"
             "test_step2_general_s_closed_form, experiments/attn_step2.py)"),
    statement=("Setting: any S positions, d = S orthonormal frozen tokens (x = identity: <H_p, H_p'>_n -> delta in the "
               "limit), T = 2 SGD steps, squared loss dl p f = f - y p (Lipschitz: `lip_sub`), the network of "
               "`attention_limit`, ANY target y (no pivot hypothesis). THEOREM ABOUT THE LIMIT OBJECT: (1) the limit Gram "
               "table Gt(a, b) = E[Z_a Z_b] of the G-vars agrees with `Ch.gramEntry` at G = `Step2G.δ` on every entry the moments read "
               "(<emb, emb>, <rd, rd>, <fq, fq>, <fk, fk>, <fv, fv>, <fq, fk> = 0, <rd, fo_0> = 0, <bo_0, fv> = 0, "
               "<rd, fo_1p> = -eta (M c)_p, <fo_0p', fo_1p> = M_p'p, <bo_1p, fv_q> = -eta dl_1p (c P)_q, "
               "<bo_1p, bo_0p'> = c_p' dl_1p, with P the causal uniform window, M = P P^T, c = -y); (2) the limit "
               "moments `attnMomStar` are the step-1 scores 0 (attention still uniform after one step), the step-1 outputs f_1 = `Step2G.f1` (= -3 eta M c), the step-1 attention "
               "derivatives dP_1(p, q) = `Step2G.dP1` (= -3 eta c_1p g_q, g = P^T c) and the step-2 scores "
               "`Step2G.score2` = 6 eta^2 c_1p P_pq (g_q - <g, P_p>); (3) the EXECUTED step-2 score nSc converges in "
               "probability to `Step2G.score2`; (4) the limit score is nonzero when eta, c_1p, P_pq and g_q - <g, P_p> "
               "are; witness at a position >= 2 for every S >= 3 (eta = 1/2, y = e_0): attnMomStar of score_2(2, 1) = "
               "1/12 and the executed score converges in probability to 1/12. Proof: the table is evaluated from the "
               "limit row map (`Gram2`, `Gram3`): every G-var is its Gaussian part, whose Gram is that of its inputs "
               "(`Gm.lin_gauss_cls_eq`, zero pivots allowed), plus Z-dot terms that are inputs of earlier opposite uses "
               "(`Gm.Z_gauss`), so no pivot hypothesis is needed; this claim is the G = delta case of "
               "`attention_step2_tokens` (same proof). Limits: limit in probability (no finite-width rate); two SGD "
               "steps; orthonormal tokens here (any token matrix: `attention_step2_tokens`); one head; frozen "
               "embeddings; SGD."),
    terms=(),
    lean_identity="""
(∀ {S : ℕ} (η : ℝ) (y : Fin S → ℝ),
  (∀ e : Programs.AttnNet.Ch.GramQuery S S,
    Programs.AttnNet.Ch.GT Programs.AttnNet.Ch.xI η y (Programs.AttnNet.Ch.queryTags e).1 (Programs.AttnNet.Ch.queryTags e).2
      = Programs.AttnNet.Ch.gramEntry η y Programs.AttnNet.Step2G.δ e) ∧
  (∀ p q : Fin S, Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering S S 2).idx (Programs.AttnNet.Tag.sc 1 p q)) = 0) ∧
  (∀ p : Fin S, Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering S S 2).idx (Programs.AttnNet.Tag.fm 1 p)) = Programs.AttnNet.Step2G.f1 Programs.AttnNet.Step2G.δ η y p) ∧
  (∀ p q : Fin S, Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering S S 2).idx (Programs.AttnNet.Tag.dp 1 p q))
      = Programs.AttnNet.Step2G.dP1 Programs.AttnNet.Step2G.δ η y p q) ∧
  (∀ p q : Fin S, Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering S S 2).idx (Programs.AttnNet.Tag.sc 2 p q))
      = Programs.AttnNet.Step2G.score2 Programs.AttnNet.Step2G.δ η y p q) ∧
  (∀ p q : Fin S, Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S S 2) 4) n)
      (fun n Ws => Programs.AttnNet.nSc (Programs.AttnNet.exSt Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y) Ws
          ((2 : Fin 3) : ℕ)) (Programs.AttnNet.Htok Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y) Ws) p q)
      (Programs.AttnNet.Step2G.score2 Programs.AttnNet.Step2G.δ η y p q)) ∧
  (∀ p q : Fin S, η ≠ 0 → Programs.AttnNet.Step2G.c1 Programs.AttnNet.Step2G.δ η y p ≠ 0 → Programs.AttnNet.Step2G.P p q ≠ 0 →
    Programs.AttnNet.Step2G.g y q ≠ ∑ q', Programs.AttnNet.Step2G.g y q' * Programs.AttnNet.Step2G.P p q' →
    Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering S S 2).idx (Programs.AttnNet.Tag.sc 2 p q)) ≠ 0)) ∧
(∀ {S : ℕ} (hS : 3 ≤ S),
  Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI (1 / 2 : ℝ)
      (Programs.AttnNet.Ch.dlY fun p : Fin S => if p.val = 0 then 1 else 0)
      ((Programs.AttnNet.numbering S S 2).idx (Programs.AttnNet.Tag.sc 2 ⟨2, hS⟩ ⟨1, by omega⟩)) = 1 / 12 ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S S 2) 4) n)
      (fun n Ws => Programs.AttnNet.nSc (Programs.AttnNet.exSt Programs.AttnNet.Ch.xI (1 / 2 : ℝ)
          (Programs.AttnNet.Ch.dlY fun p : Fin S => if p.val = 0 then 1 else 0) Ws ((2 : Fin 3) : ℕ))
        (Programs.AttnNet.Htok Programs.AttnNet.Ch.xI (1 / 2 : ℝ)
          (Programs.AttnNet.Ch.dlY fun p : Fin S => if p.val = 0 then 1 else 0) Ws) ⟨2, hS⟩ ⟨1, by omega⟩)
      (1 / 12))
""",
)

ATTENTION_STEP2_TOKENS = Claim(
    name="attention_step2_tokens",
    used_by=("the second-step scores of the muP attention limit with frozen embeddings for ANY token matrix (repeated "
             "one-hot tokens included); `attention_step2_limit_general` is its G = delta case "
             "(tests/test_claims_attention_limit.py::test_step2_tokens_oracle, tests/tp_helpers.py `_limit_exact`)"),
    statement=("Setting: S positions, ANY frozen inputs x_p in R^d (any d; one-hot x_p = e_tok(p) with repeated tokens "
               "included) with token Gram G = x x^T (`AttnNet.Gx x`), T = 2 SGD steps, squared loss dl p f = f - y p, the "
               "network of `attention_limit`, ANY target y. THEOREM ABOUT THE LIMIT OBJECT: (1) the limit Gram table "
               "Gt(a, b) of the G-vars agrees with `Ch.gramEntry` at G on every entry the moments read (<emb, emb> = "
               "delta over the embedding columns, <fq, fq> = <fk, fk> = <fv, fv> = G, <fq, fk> = <rd, fo_0> = <bo_0, fv> "
               "= 0, <rd, fo_1p> = -eta (M_G c)_p, <fo_0p', fo_1p> = (M_G)_p'p, <bo_1p, fv_q> = -eta c_1p (G g)_q, "
               "<bo_1p, bo_0p'> = c_p' c_1p, with P the causal uniform window, M_G = P G P^T, c = -y, g = P^T c); "
               "(2) the limit moments `attnMomStar` are the step-1 scores 0, f_1 = `Step2G.f1 G` = -3 eta M_G c, "
               "dP_1 = `Step2G.dP1 G` = -3 eta c_1 (G g)^T and score_2 = `Step2G.score2 G` = -2 eta G dS_1 G, "
               "dS_1 = P (dP_1 - sum dP_1 P); (3) the EXECUTED step-2 score converges in probability to it. "
               "Repeated-token witness (S = 3, tokens (0, 0, 1), eta = 1/2, y = e_0): the last position's limit score "
               "on itself is 1/3 and on both positions of the repeated token -1/3, and the executed score converges to "
               "1/3. Proof: as `attention_step2_limit_general` (Gaussian parts with the Gram of their inputs, "
               "`Gm.lin_gauss_cls_eq`, zero pivots allowed, so a singular G needs no hypothesis; Z-dot terms "
               "`Gm.Z_gauss`), with the token Gram carried through every entry (`Gram2`, `Gram3`, `Chain`). Limits: "
               "limit in probability (no finite-width rate); two SGD steps; one head; frozen embeddings; SGD; S, d "
               "fixed."),
    terms=(),
    lean_identity="""
(∀ {S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ),
  (∀ e : Programs.AttnNet.Ch.GramQuery S d,
    Programs.AttnNet.Ch.GT x η y (Programs.AttnNet.Ch.queryTags e).1 (Programs.AttnNet.Ch.queryTags e).2
      = Programs.AttnNet.Ch.gramEntry η y (Programs.AttnNet.Gx x) e) ∧
  (∀ p q : Fin S, Programs.AttnNet.attnMomStar 2 x η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering S d 2).idx (Programs.AttnNet.Tag.sc 1 p q)) = 0) ∧
  (∀ p : Fin S, Programs.AttnNet.attnMomStar 2 x η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering S d 2).idx (Programs.AttnNet.Tag.fm 1 p))
      = Programs.AttnNet.Step2G.f1 (Programs.AttnNet.Gx x) η y p) ∧
  (∀ p q : Fin S, Programs.AttnNet.attnMomStar 2 x η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering S d 2).idx (Programs.AttnNet.Tag.dp 1 p q))
      = Programs.AttnNet.Step2G.dP1 (Programs.AttnNet.Gx x) η y p q) ∧
  (∀ p q : Fin S, Programs.AttnNet.attnMomStar 2 x η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering S d 2).idx (Programs.AttnNet.Tag.sc 2 p q))
      = Programs.AttnNet.Step2G.score2 (Programs.AttnNet.Gx x) η y p q) ∧
  (∀ p q : Fin S, Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d 2) 4) n)
      (fun n Ws => Programs.AttnNet.nSc (Programs.AttnNet.exSt x η (Programs.AttnNet.Ch.dlY y) Ws ((2 : Fin 3) : ℕ))
        (Programs.AttnNet.Htok x η (Programs.AttnNet.Ch.dlY y) Ws) p q)
      (Programs.AttnNet.Step2G.score2 (Programs.AttnNet.Gx x) η y p q))) ∧
(Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Step2G.xRep (1 / 2 : ℝ)
    (Programs.AttnNet.Ch.dlY Programs.AttnNet.Step2G.e03)
    ((Programs.AttnNet.numbering 3 2 2).idx (Programs.AttnNet.Tag.sc 2 2 2)) = 1 / 3 ∧
  Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Step2G.xRep (1 / 2 : ℝ)
    (Programs.AttnNet.Ch.dlY Programs.AttnNet.Step2G.e03)
    ((Programs.AttnNet.numbering 3 2 2).idx (Programs.AttnNet.Tag.sc 2 2 0)) = -1 / 3 ∧
  Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Step2G.xRep (1 / 2 : ℝ)
    (Programs.AttnNet.Ch.dlY Programs.AttnNet.Step2G.e03)
    ((Programs.AttnNet.numbering 3 2 2).idx (Programs.AttnNet.Tag.sc 2 2 1)) = -1 / 3 ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering 3 2 2) 4) n)
    (fun n Ws => Programs.AttnNet.nSc (Programs.AttnNet.exSt Programs.AttnNet.Step2G.xRep (1 / 2 : ℝ)
        (Programs.AttnNet.Ch.dlY Programs.AttnNet.Step2G.e03) Ws ((2 : Fin 3) : ℕ))
      (Programs.AttnNet.Htok Programs.AttnNet.Step2G.xRep (1 / 2 : ℝ)
        (Programs.AttnNet.Ch.dlY Programs.AttnNet.Step2G.e03) Ws) 2 2)
    (1 / 3))
""",
)

ATTENTION_STEP2_LIMIT = Claim(
    name="attention_step2_limit",
    used_by=("the second-step scores of the muP attention limit for two positions in explicit closed form "
             "(tests/test_claims_attention_limit.py::test_step2_closed_form, experiments/attn_step2.py, "
             "experiments/attn_step2_gap.py)"),
    statement=("The S = 2 corollary of `attention_step2_limit_general` (S = d = T = 2, orthonormal frozen tokens, "
               "squared loss, any target; Gram table: see the general claim), in the closed forms of `Step2`: the limit "
               "moments `attnMomStar` are score_2 = `Step2.score2` (score_2(1, 0) = (3 eta^2/2) y_0 [(1 - 3 eta/2) y_1 - "
               "(3 eta/2) y_0], score_2(1, 1) = -score_2(1, 0), score_2(0, .) = 0), f_1 = `Step2.f1`, dP_1 = `Step2.dP1`; "
               "the EXECUTED step-2 score converges in probability to `Step2.score2` (no finite-width rate); the limit "
               "score is nonzero when eta != 0, y_0 != 0 and (1 - 3 eta/2) y_1 != (3 eta/2) y_0 (witness eta = 1/2, "
               "y = (1, 1): -3/16)."),
    terms=(),
    lean_identity="""
∀ (η : ℝ) (y : Fin 2 → ℝ),
  (∀ p q : Fin 2, Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering 2 2 2).idx (Programs.AttnNet.Tag.sc 2 p q))
      = Programs.AttnNet.Step2.score2 η y p q) ∧
  (∀ p : Fin 2, Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering 2 2 2).idx (Programs.AttnNet.Tag.fm 1 p)) = Programs.AttnNet.Step2.f1 η y p) ∧
  (∀ p q : Fin 2, Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering 2 2 2).idx (Programs.AttnNet.Tag.dp 1 p q))
      = Programs.AttnNet.Step2.dP1 η y p q) ∧
  (∀ p q : Fin 2, Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering 2 2 2) 4) n)
      (fun n Ws => Programs.AttnNet.nSc (Programs.AttnNet.exSt Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y) Ws
          ((2 : Fin 3) : ℕ)) (Programs.AttnNet.Htok Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y) Ws) p q)
      (Programs.AttnNet.Step2.score2 η y p q)) ∧
  (η ≠ 0 → y 0 ≠ 0 → (1 - 3 * η / 2) * y 1 ≠ (3 * η / 2) * y 0 →
    Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((Programs.AttnNet.numbering 2 2 2).idx (Programs.AttnNet.Tag.sc 2 1 0)) ≠ 0) ∧
  (Programs.AttnNet.attnMomStar 2 Programs.AttnNet.Ch.xI (1 / 2 : ℝ) (Programs.AttnNet.Ch.dlY ![1, 1])
      ((Programs.AttnNet.numbering 2 2 2).idx (Programs.AttnNet.Tag.sc 2 1 0)) = -3 / 16)
""",
)

ATTENTION_STEP2_GENERAL_CLOSED_FORM = Claim(
    name="attention_step2_general_closed_form",
    used_by=("the general-S numerical check in tests/test_claims_attention_limit.py::"
             "test_step2_general_s_closed_form; the closed form of attention_step2_limit_general"),
    statement=("For the orthonormal-token, squared-loss, uniform-attention calculus, the general-S step-2 score "
               "`Step2G.score2` has the displayed factorisation, agrees with `Step2.score2` at S=2, and has "
               "a nonzero (1, 0) score for every S≥2 when the target is supported at position 0 (the S = 2 witness "
               "embedded). Consumed by `attention_step2_limit_general`."),
    terms=(),
    lean_identity="""
(∀ {S : ℕ} (η : ℝ) (y : Fin S → ℝ) (p q : Fin S),
  Programs.AttnNet.Step2G.score2 Programs.AttnNet.Step2G.δ η y p q =
    6 * η ^ 2 * Programs.AttnNet.Step2G.c1 Programs.AttnNet.Step2G.δ η y p * Programs.AttnNet.Step2G.P p q *
      (Programs.AttnNet.Step2G.g y q - ∑ q', Programs.AttnNet.Step2G.g y q' * Programs.AttnNet.Step2G.P p q')) ∧
(∀ (η : ℝ) (y : Fin 2 → ℝ) (p q : Fin 2),
  Programs.AttnNet.Step2G.score2 Programs.AttnNet.Step2G.δ η y p q = Programs.AttnNet.Step2.score2 η y p q) ∧
(∀ {S : ℕ} (η : ℝ) (y : Fin S → ℝ) (p q : Fin S), η ≠ 0 →
  Programs.AttnNet.Step2G.c1 Programs.AttnNet.Step2G.δ η y p ≠ 0 → Programs.AttnNet.Step2G.P p q ≠ 0 →
  Programs.AttnNet.Step2G.g y q ≠ ∑ q', Programs.AttnNet.Step2G.g y q' * Programs.AttnNet.Step2G.P p q' →
  Programs.AttnNet.Step2G.score2 Programs.AttnNet.Step2G.δ η y p q ≠ 0) ∧
(∀ {S : ℕ} (hS : 2 ≤ S), Programs.AttnNet.Step2G.score2 Programs.AttnNet.Step2G.δ (1 / 2)
  (fun p : Fin S => if p.val = 0 then 1 else 0) ⟨1, hS⟩ ⟨0, by omega⟩ ≠ 0)
""",
)


ATTENTION_ADAM_FIRST_STEP = Claim(
    name="attention_adam_first_step",
    used_by=("Adam in the attention limit: the update calculus behind 'attention learns one step late' under Adam, and "
             "its breakdown for sign-like Adam (experiments/attn_adam_limit.py, tests/test_claims_attention_limit.py::"
             "test_adam_first_step_regimes)"),
    statement=("Lean proves the first-step algebra. The shipped Adam's FIRST update (count 1, any beta_1, beta_2 < "
               "1, any "
               "gradient sequence) is exactly `adamDir b1 b2 eps g 1 = g_0 / (|g_0| + eps)`. Hence (eps = 0) it is "
               "sign(g_0) when g_0 != 0, whatever the size of g_0; for a rank-one gradient g_j = a b_j, a != 0, it "
               "acts "
               "on the input b with the coherent gain sum_j |b_j| times sign(a); (eps > 0) it is at most |g_0| / eps "
               "and "
               "1, so that gain is at most |a| sum_j b_j^2 / eps. Interpretation (measured, not proved: "
               "experiments/attn_adam_limit.py, tests/test_claims_attention_limit.py::test_adam_first_step_regimes): "
               "the "
               "limit gradient dS_0 of W_Q, W_K is 0 (`attention_init_uniform`, `heads_first_step_attention`), so at "
               "finite width a is an n^(-1/2) fluctuation with random signs. For eps at the engine's scale the update "
               "is ~ a / eps = O(n^(-1/2)) and the scores do not move at step 1, as under SGD; for eps << the "
               "fluctuation (sign-like Adam) the update is lr sign(a b_j), coherent of size lr n, and attention does "
               "NOT learn one step late; the crossover is eps0 ~ n^(-1/2). The Tensor Programs limit with a zero "
               "limit gradient (`tensor_engine/tp`) describes the first regime only. This claim does not extend the "
               "NETSOR-plus attention program (`attention_limit`) to Adam (Adam's entrywise nonlinearity destroys the "
               "outer-product form of the weights; Tensor Programs IVb's outer nonlinearities, as in `adam_limit` for "
               "the MLP, would be needed)."),
    terms=(),
    lean_identity="""
∀ {b1 b2 : ℝ}, b1 < 1 → b2 < 1 → ∀ (ε : ℝ) (g : ℕ → ℝ),
  Rules.Actions.adamDir b1 b2 ε g 1 = g 0 / (|g 0| + ε) ∧
  (g 0 ≠ 0 → Rules.Actions.adamDir b1 b2 0 g 1 = if 0 < g 0 then 1 else -1) ∧
  (0 < ε → |Rules.Actions.adamDir b1 b2 ε g 1| ≤ |g 0| / ε ∧ |Rules.Actions.adamDir b1 b2 ε g 1| ≤ 1) ∧
  (∀ {n : ℕ} (a : ℝ), a ≠ 0 → ∀ (b : Fin n → ℝ) (gs : Fin n → ℕ → ℝ), (∀ j, gs j 0 = a * b j) →
    ∑ j, Rules.Actions.adamDir b1 b2 0 (gs j) 1 * b j = (if 0 < a then 1 else -1) * ∑ j, |b j|) ∧
  (0 < ε → ∀ {n : ℕ} (a : ℝ) (b : Fin n → ℝ) (gs : Fin n → ℕ → ℝ), (∀ j, gs j 0 = a * b j) →
    |∑ j, Rules.Actions.adamDir b1 b2 ε (gs j) 1 * b j| ≤ |a| / ε * ∑ j, b j ^ 2)
""",
)


ATTENTION_FILTER_LIMIT = Claim(
    name="attention_filter_limit",
    used_by="the fixed-embedding single-head limit with linear gradient-history updates",
    statement=("For fixed tokens and training horizon, the output, scores and backward signals at the attention "
               "probabilities of a causal softmax head converge in probability. One matrix filter is shared across "
               "Q, K, V and O; its diagonal span coefficients are constant in the Gram moments. The readout uses "
               "a linear entry filter and the loss derivatives are Lipschitz. "
               "The token embeddings are fixed. Heavy ball with decoupled weight decay is an instance."),
    terms=(),
    lean_identity="""
∀ {S d T : ℕ} (x : Fin S → Fin d → ℝ) (upd : Programs.Training) (dl : Fin S → ℝ → ℝ),
  (∀ p, Programs.GenX.Lip (dl p)) →
  ∀ (t : Fin (T + 1)) (p q : Fin S),
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n)
      (fun _ Ws => Programs.AttnNet.nF (Programs.AttnNet.exStWith x upd dl Ws t.val)
        (Programs.AttnNet.HtokWith x upd dl Ws) p)
      (Programs.AttnNet.attnMomStarWith T x upd dl ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.fm t p))) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n)
      (fun _ Ws => Programs.AttnNet.nSc (Programs.AttnNet.exStWith x upd dl Ws t.val)
        (Programs.AttnNet.HtokWith x upd dl Ws) p q)
      (Programs.AttnNet.attnMomStarWith T x upd dl ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.sc t p q))) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (Programs.AttnNet.numbering S d T) 4) n)
      (fun _ Ws => Programs.AttnNet.bPm dl (Programs.AttnNet.exStWith x upd dl Ws t.val)
        (Programs.AttnNet.HtokWith x upd dl Ws) p q)
      (Programs.AttnNet.attnMomStarWith T x upd dl ((Programs.AttnNet.numbering S d T).idx (Programs.AttnNet.Tag.dp t p q)))
""",
)

CLAIMS: tuple[Claim, ...] = (ATTENTION_FILTER_LIMIT, ATTENTION_T_STEPS_EXECUTED, ATTENTION_BACKWARD_IS_GRADIENT, ATTENTION_LIMIT,
                             ATTENTION_T_STEPS_LIMIT, ATTENTION_INIT_UNIFORM, ATTENTION_STEP2_CLOSED_FORM,
                             ATTENTION_STEP2_LIMIT_GENERAL, ATTENTION_STEP2_TOKENS, ATTENTION_STEP2_LIMIT,
                             ATTENTION_STEP2_GENERAL_CLOSED_FORM, ATTENTION_ADAM_FIRST_STEP)
