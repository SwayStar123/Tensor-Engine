"""Multi-head causal attention and a trained one-hot embedding as Tensor Programs: limits in training.

Lean: statements generated into `formal/TensorEngine/Generated/AttentionHeads.lean`; proofs in
`formal/TensorEngine/Proofs/AttentionHeads.lean` (lemmas under `formal/TensorEngine/Proofs/AttentionHeads/`, namespace
`TensorEngine.Programs.Heads`). Formalization round 5. This extends round 4's single frozen-embedding head
(`attention_limit.py`, namespace `Programs.AttnNet`; the Lean development is an adaptation of it, with its generic
linear-coefficient program library `LinProg` / `ExecGen` / `Softmax` reused unchanged).

The network (`Programs.Heads`): H heads (H fixed), each head_dim = n; S positions, inputs x_p in R^d fixed (d = vocabulary
size and x_p = e_(tok p) for one-hot tokens); the token embedding is a TRAINED matrix E (n x d) applied to the input,
H_p = `Ops.linear 1 E x_p` (the engine identifies this layer by its one-hot input geometry, `param_geometry` "ℓ1": a
fixed-fan-in input layer, init O(1), lr proportional to the width: `derive_for` on the engine graph gives E init 1 and
lr n under muP SGD; tests/test_claims_attention_heads.py::test_engine_rules); per head W_Q^h, W_K^h, W_V^h, W_O^h (n x n,
iid N(0, 1), multiplier 1/√n), scores `Ops.contract (1/n)` per head, per-head `Ops.causalSoftmax` and `Ops.attendMap`,
output projection W_O acting on the concatenation of the heads' outputs (`mergeH`, `woCat`; `heads_merge_projection`: it
is the sum over heads of the per-head n x n projections), readout f_p = `Ops.linear (1/n) [v]` of the projected output,
loss Σ_p ℓ_p(f_p), SGD with learning rate η n on EVERY weight (E, W_Q^h, W_K^h, W_V^h, W_O^h, v). Gauge: the head
projection's multiplier is 1/√n rather than 1/√(H n) (H is a fixed constant: a gauge constant, exponents unchanged).
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "AttentionHeads"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AttentionHeads.Limit",
                                 "TensorEngine.Proofs.AttentionHeads.OneHot",
                                 "TensorEngine.Proofs.AttentionHeads.Step2H",
                                 "TensorEngine.Proofs.AttentionLimit.Chain")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Programs.Heads.attn_wellOrdered", "Programs.Heads.attn_regular", "Programs.Heads.inv_all",
    "Programs.Heads.net_hasDerivAt_dir", "Programs.Heads.merge_linear", "Programs.Heads.hdMomStar_sc_zero",
    "Programs.Heads.inv_E_oneHot", "Programs.Heads.E_unseen", "Programs.Heads.heads_limit",
    "Programs.Heads.Fz.momStar_cvp_frozen", "Programs.Heads.hdMomStar_dp_zero", "Programs.Heads.hdMomStar_sc_one_zero",
    "Programs.Heads.Step2H.score2_witness", "Programs.Heads.Step2H.score2_rep", "Programs.AttnNet.Gm.gs_horizon", "Programs.AttnNet.Gm.Z_gauss",
    "Programs.AttnNet.Gm.lin_gauss_cls_eq")


def _lean(text: str) -> str:
    """`§` abbreviates the Lean namespace `Programs.Heads.`."""
    return text.replace("§", "Programs.Heads.")


_NET = ("Network (`Programs.Heads`; H heads, S, d, T fixed, only the width n -> ∞): inputs x_p ∈ ℝ^d (p < S positions), "
        "H_p = `Ops.linear 1 E x_p` with a TRAINED embedding E : n x d whose initial columns u_c are iid N(0, 1)^n (for "
        "one-hot x_p = e_(tok p) this is the column lookup H_p = E_(tok p)); per head h: W_Q^h, W_K^h, W_V^h, W_O^h : "
        "n x n iid N(0, 1); Z^k_hp = `Ops.linear (1/√n) W_k^h H_p` (k = Q, K, V), scores S^h = `Ops.contract (1/n) Q^h "
        "K^h`, P^h = `Ops.causalSoftmax S^h`, A^h = `Ops.attendMap P^h V^h`, Y_p = Σ_h `Ops.linear (1/√n) W_O^h A^h_p` "
        "(= the output projection of the concatenated heads, `heads_merge_projection`), f_p = `Ops.linear (1/n) [v] Y_p`; "
        "loss Σ_p ℓ_p(f_p), ℓ_p' = `dl p`; the backward pass is the executed backward maps (`Ops.linearT`, "
        "`attendBackV`, `attendBackP`, `causalSoftmaxBack`, `contractBackA`, `contractBackB`; `bY`, `bA`, ..., `bZ`, "
        "`bH` = the gradient at the embedding output Σ_h Σ_k `linearT` of the head matrices), one SGD step has learning "
        "rate η n on E, every W_k^h, W_O^h and v (`nStep`; the gradient of E is gE_ic = Σ_p bH_pi x_pc: a sum over "
        "positions of the backward vectors at the embedding output, for one-hot inputs over the positions holding token "
        "c). Gaussian weights; H, S, d, T fixed. Gauge: head_dim = n, this is the engine's muP SGD rule set in another "
        "gauge (scores multiplier 1/n, W_q/k/v/o init n^-1/2 and lr 1, embedding init 1 and lr n, readout init 1/n and "
        "lr 1/n; W~ = W/√n, v~ = v/n).")

_PROGRAM = ("The program (`Programs.Heads.attnSpec`, a linear-coefficient NETSOR⊤+ program `Programs.AttnNet.Spec` with "
            "4H shared n x n matrices W_Q^h, W_K^h, W_V^h, W_O^h; the embedding columns and the readout are G-vars of "
            "fresh matrices): the instructions are the labels `Tag H S d T` (embedding columns emb c, the readout rd, and "
            "in each block t ≤ T the G-vars fz k h t p of W_k^h applied to the INPUT H_tp, the Gram moments gh t r p' p = "
            "⟨H_rp', H_tp⟩_n of the trained embedding outputs (r < t), the score moments sc h t p q, the update moments "
            "aa ⟨A^h_rp', A^h_tp⟩_n, yy ⟨gy_rp', gy_tp⟩_n, zz ⟨gZ^k_rp', gZ^k_tp⟩_n (r < t), the G-vars fo / bo of "
            "W_O^h (forward on A^h_tp, transposed on gy_tp), bz k h t p of W_k^h TRANSPOSED on the scaled backward signal "
            "gZ^k_h,tp, the outputs fm t p = ⟨v_t, Σ_h Y^h_tp⟩_n and dp h t p q = ⟨gA^h_tp, V^h_tq⟩_n), numbered by "
            "`Programs.Heads.numbering` (rank, then an encoding increasing in the position within each family; dependencies go "
            "to smaller rank). Every vector "
            "of the trained network is a linear form in the G-vars with coefficients that are functions of the moments "
            "(`hfF`, `zF`, `aF`, `yF`, `rdF`, `gyF`, `gAF`, `gQF`, `gKF`, `gVF`, `gHF`, recursion `sdF` over the blocks): "
            "H_tp = h0_p − η Σ_(r<t,p') ⟨x_p, x_p'⟩ gH_rp' (the trained embedding), Z^k_tp = fz^k_tp − η Σ ⟨H_rp', "
            "H_tp⟩ gZ^k_rp', P^h_tp = causal softmax of the score moments, A^h = Σ_q P^h V^h, Y^h_tp = fo^h_tp − η Σ "
            "⟨A^h_rp', A^h_tp⟩ gy_rp', v_t = rd − η Σ ℓ'(f_rp') Σ_h Y^h_rp', gy = ℓ'(f) v_t (shared by all heads: the "
            "only coupling between the heads besides the shared embedding), gA^h = bo^h − η Σ ⟨gy_rp', gy_tp⟩ A^h_rp', "
            "dS = P (dP − Σ dP P), gV^h = Σ_p P gA, gQ^h = Σ_q dS K, gK^h = Σ_p dS Q, gH_tp = Σ_h Σ_k (bz^k_h,tp − η "
            "Σ ⟨gZ^k_rp', gZ^k_tp⟩ H_rp') (gy, gA, gZ, gH are n times the true gradients at Y, A, Z, H).")

_PER_HEAD = ("Per head: W_Q^h, W_K^h, W_V^h, W_O^h, the score / softmax / attend maps, the forms Z^k_h, A^h, Y^h, "
             "gA^h, gZ^k_h and the moments sc, aa, dp, zz. Coupling the heads: the shared embedding H_p (every head reads "
             "it, and every head's gZ flows back into the one gradient gH), the output sum Y = Σ_h Y^h that enters the "
             "readout f, the shared backward signal gy = ℓ'(f) v (the same vector reaches every head's W_O^h), the "
             "readout v, and the moments gh, yy, fm.")

HEADS_MERGE_PROJECTION = Claim(
    name="heads_merge_projection",
    used_by="the multi-head network's output projection: the per-head n x n blocks W_O^h acting on the heads' own outputs "
            "is the engine's reshape/merge of the heads followed by one linear layer",
    statement=("Exact, every n, H, weights and head outputs. For W_O : n x (H n) whose blocks are the W_O^h (`woCat`) and "
               "the concatenation of the heads' vectors (`mergeH`, the engine's reshape/merge via `finProdFinEquiv`), "
               "`Ops.linear f W_O (mergeH A) = Σ_h Ops.linear f W_O^h A_h` coordinatewise. Used with f = 1/√n: the "
               "network's output projection reads the concatenation of the heads and is a sum of per-head n x n "
               "projections, so the program has 4H shared n x n matrices. (The 1/√(H n) fan-in multiplier of the "
               "engine would differ from 1/√n by the fixed constant √H, a gauge constant.)"),
    terms=(),
    lean_identity=_lean("""
∀ {H n : ℕ} (f : ℝ) (WO : Fin H → Fin n → Fin n → ℝ) (A : Fin H → Fin n → ℝ) (i : Fin n),
  Ops.linear f (§woCat WO) (§mergeH A) i = ∑ hd, Ops.linear f (WO hd) (A hd) i
"""),
)

HEADS_T_STEPS_EXECUTED = Claim(
    name="heads_t_steps_executed",
    used_by=("makes `heads_limit` / `heads_t_steps_limit` statements about T executed SGD steps of the multi-head "
             "attention network with a trained embedding, computed with the executed ops"),
    statement=("Exact, every width n, every weight value, by induction on the steps. " + _NET + " " + _PROGRAM + " "
               + _PER_HEAD + " Starting from the program's arrays as weights (E_c = the G-var of `emb c`, the 4H matrices, "
               "v = the G-var of `rd`; `Programs.Heads.exSt` iterates `nStep`), after t ≤ T executed steps the weights "
               "have the outer-product form `Programs.Heads.Inv` (the embedding is its initial value minus η Σ_(r<t,p') "
               "x_p'c gH_rp'; each head matrix is its initial value minus η Σ_(r<t,p') g ⊗ in/√n with the scaled "
               "backward signal g and the input of event (r, p'), where the inputs of W_Q^h, W_K^h, W_V^h are the "
               "trained embedding outputs H_rp' of the step r; v_t is the form `rdF`), and the executed network computes "
               "the program: the output at position p is the program moment f_tp, every head's scores are the moments "
               "⟨Q^h_tp, K^h_tq⟩_n, the attention weights are the causal softmax of the score moments (`pw`), the "
               "executed attendBackP of the backward signal is the moment ⟨gA^h_tp, V^h_tq⟩_n, and the Gram of the "
               "executed trained embedding outputs at two steps r < t is the moment gh (`Programs.Heads.inv_all`, "
               "`exec_out`, `exec_score`, `exec_attn`, `exec_dP`, `exec_gh`). Proof: the G-vars are the executed ops on "
               "the evaluated forms (`gvar_use`: the program is well ordered, `attn_wellOrdered`: the forms of an "
               "instruction read only G-vars and moments of smaller rank), every moment is the average of the product "
               "of its two forms (`m_*`), a matrix of outer-product form acts by W z/√n = W_0 z/√n − η Σ ⟨in, z⟩_n g and "
               "Wᵀ z/√n = W_0ᵀ z/√n − η Σ ⟨g, z⟩_n in (`act_of_outer`, `actT_of_outer`; the transposed action produces the "
               "gradient at the embedding output, `bwd_H`), the executed backward maps give 1/n times the program's scaled "
               "signals (`bwd_*`) and one SGD step of learning rate η n extends the outer-product form by the event of "
               "step t, the embedding step included (`inv_succ`). Not formalized: that the program's arrays have the iid "
               "N(0, 1) law of the weights (the row sums used for u_c and v_0 are iid N(0, 1), true)."),
    terms=(),
    lean_identity=_lean("""
∀ {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Programs.Idx (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n → ℝ) (t : Fin (T + 1)),
  §Inv x η dl Ws t ∧ ∀ (hd : Fin H) (p q : Fin S),
    §nF (§exSt x η dl Ws t.val) x p = §mtA x η dl Ws (§Tag.fm t p) ∧
    §nSc hd (§exSt x η dl Ws t.val) x p q = §mtA x η dl Ws (§Tag.sc hd t p q) ∧
    §nP hd (§exSt x η dl Ws t.val) x p q = §pw (§mtA x η dl Ws) t hd p q ∧
    §bPm dl hd (§exSt x η dl Ws t.val) x p q = §mtA x η dl Ws (§Tag.dp hd t p q) ∧
    ∀ r : Fin (T + 1), r.val < t.val →
      (∑ i, §nH (§exSt x η dl Ws r.val) x q i * §nH (§exSt x η dl Ws t.val) x p i) / n
        = §mtA x η dl Ws (§Tag.gh t r q p)
"""),
)

HEADS_BACKWARD_IS_GRADIENT = Claim(
    name="heads_backward_is_gradient",
    used_by=("`heads_t_steps_executed`: the executed backward pass used by the SGD step (all heads, and the gradient at the "
             "embedding) is the gradient of the loss through softmax attention"),
    statement=("Exact, every width n, every weight value. The executed multi-head network of `heads_t_steps_executed` "
               "(S positions fixed, inputs x : Fin S → Fin d → ℝ, weights `Programs.Heads.NW H d n`: E, W_Q^h, W_K^h, "
               "W_V^h, W_O^h, v) with the loss Σ_p ℓ_p(f_p) (`lossN`), where each ℓ_p is differentiable with derivative "
               "`dl p`. The executed backward pass (`bY`: ℓ_p'(f_p) v/n, shared by the heads; per head `bA` = `Ops.linearT`, "
               "`bV` = `Ops.attendBackV`, `bPm` = `Ops.attendBackP`, `bSc` = `Ops.causalSoftmaxBack`, `bQ`, `bK` = "
               "`Ops.contractBackA`, `contractBackB` with factor 1/n; weight gradients `gWZ`, `gWO`, `gv`; the gradient at "
               "the embedding output `bH` = Σ_h Σ_k `linearT` (1/√n) W_k^h of `bZ`, and the embedding gradient `gE_ic = Σ_p "
               "bH_pi x_pc`) is the gradient: for every direction D (all weight groups at once, E included) the derivative "
               "of t ↦ loss(W + t D) at 0 is Σ (gradient entry) (direction entry) (`gradDot`). Proof: forward-mode "
               "differentiation through the network (tangents `tH`, `tZ`, ..., `tF`; the softmax along a curve of scores, "
               "`softmaxRow_hasDerivAt_curve`) and the adjoint identity (`adjoint`: linear / linearT, attendMap / "
               "attendBackP, attendBackV, the symmetric softmax Jacobian and contract / contractBackA, contractBackB "
               "adjoint pairs, summed over heads; the E-direction enters through the tangent of H and the adjoint pair "
               "of the embedding output)."),
    terms=(),
    lean_identity=_lean("""
∀ {H S d n : ℕ} (ℓ dl : Fin S → ℝ → ℝ), (∀ p f, HasDerivAt (ℓ p) (dl p f) f) →
  ∀ (W D : §NW H d n) (x : Fin S → Fin d → ℝ),
    HasDerivAt (fun t => §lossN ℓ (W.line D t) x) (§gradDot dl W D x) 0
"""),
)

HEADS_LIMIT = Claim(
    name="heads_limit",
    used_by=("the width limit of multi-head softmax attention with a trained embedding along T muP SGD steps: scores, "
             "attention weights, outputs, backward moments and the embedding Gram moments converge to Gaussian "
             "expectations; `heads_t_steps_limit`, `heads_init_uniform`"),
    statement=(_NET + " " + _PROGRAM + " " + _PER_HEAD + " Hypotheses: every loss derivative `dl p` is Lipschitz (e.g. the "
               "squared loss f − y_p, witnessed in Lean by `Programs.GenX.lip_sub`; other Lipschitz derivatives, e.g. "
               "the logistic loss, are covered by the hypothesis but not witnessed in Lean); nothing else (no rank, pivot "
               "or nondegeneracy hypothesis; the softmax is 2-Lipschitz in the scores and the weights are bounded; no "
               "assumption on the inputs x, so repeated tokens and d > S are covered). Then every degree-1 "
               "pseudo-Lipschitz average (1/n) Σ_i f(g_i) of the G-vars of the program and every moment (the scores, the "
               "update inner products, the outputs f_tp, ⟨gA^h_tp, V^h_tq⟩_n, the embedding Gram moments) converges in "
               "probability to the limit row-map value (`hdLimAvg`, `hdMomStar`: the Gaussian expectation under the limit "
               "row map of `Programs.GenX.netsorGenM_master_frozen`, whose Gram-Schmidt coefficients and Ż terms are the "
               "NETSOR⊤+ limit). Proof: the program is a linear-coefficient program: every coefficient is pseudo-Lipschitz "
               "in the moments (`attn_regular`: sums, products, the Lipschitz loss derivative of an output moment, the "
               "2-Lipschitz softmax of score moments, the constant input Grams), so the inputs are mean-square stable and "
               "the moment averages have stable averages (`linprog_limit`) and `netsorGenM_master_frozen` applies. NOT "
               "covered: S → ∞ (the engine's −keys softmax reading assumes spread attention, round-3 engine finding 1; S "
               "fixed here); the number of heads H → ∞ (H fixed; head_dim = n is the width); test functions of degree > 1; "
               "Adam; non-Gaussian weights; rates; the lr η is the SGD one on every parameter."),
    terms=(),
    lean_identity=_lean("""
(∀ y : ℝ, Programs.GenX.Lip (fun f : ℝ => f - y)) ∧
∀ {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ), (∀ p, Programs.GenX.Lip (dl p)) →
  (∀ (f : (Fin (Programs.AttnNet.nIns (§numbering H S d T)) → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n
          {Ws | ε ≤ |(∑ i, f (Programs.AttnNet.pG (§numbering H S d T)
              (§attnSpec x η dl) Ws i)) / n - §hdLimAvg H T x η dl f|})
        Filter.atTop (nhds 0)) ∧
  (∀ b ≤ Programs.AttnNet.nIns (§numbering H S d T), ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n
        {Ws | ε ≤ |Programs.GenX.momF (Programs.AttnNet.pPsi (§numbering H S d T) (§attnSpec x η dl))
          (Programs.AttnNet.pG (§numbering H S d T) (§attnSpec x η dl) Ws) b
          - §hdMomStar H T x η dl b|})
      Filter.atTop (nhds 0))
"""),
)

HEADS_T_STEPS_LIMIT = Claim(
    name="heads_t_steps_limit",
    used_by=("validation (tests/test_claims_attention_heads.py::test_limit_numeric): the executed multi-head attention "
             "network with a trained embedding, trained by SGD, converges at infinite width, including every head's "
             "attention weights, the backward signal of the attention probabilities and the Gram moments of the trained "
             "embedding"),
    statement=(_NET + " Hypotheses: every `dl p` Lipschitz. NOT assumed: any nondegeneracy; the executed network's weights "
               "start at the program's arrays (`heads_t_steps_executed`). Then for every step t ≤ T, head h and positions "
               "p, q: (1) the executed output f_tp, (2) the executed score s^h_tpq = ⟨Q^h_tp, K^h_tq⟩_n, (3) the executed "
               "attention weight P^h_tpq = `Ops.causalSoftmax`, (4) the executed `Ops.attendBackP` of the backward signal "
               "(the gradient of the loss w.r.t. P^h_tpq), and (5) for r < t the Gram ⟨H_rq, H_tp⟩_n of the executed "
               "TRAINED embedding outputs at steps r and t each converge in probability, to the limit moments m*_(fm t p), "
               "m*_(sc h t p q), the causal softmax of the limit scores, m*_(dp h t p q) and m*_(gh t r q p) respectively "
               "(`hdMomStar`). Proof: `heads_t_steps_executed` (they ARE program moments at every width) and "
               "`heads_limit`; (3) by continuity of the 2-Lipschitz softmax. So the embedding is a trained layer of the "
               "limit: its change is a Θ(1) update with the stated Gram limit, under the engine's rule (init 1, lr n). "
               "The delayed-attention finding (round-4 engine finding 9) for H heads with a trained embedding is "
               "split in two: that the limit scores are still 0 after ONE SGD step is PROVED (`heads_first_step_attention`), "
               "and after two steps the limit scores have a proved closed form for any token matrix and the squared "
               "loss (`heads_step2_tokens`, `heads_step2_limit`; nonzero at witnesses, they can vanish at particular "
               "eta), with "
               "nonzero step-2 scores otherwise only numerical (tests/test_claims_attention_heads.py::test_scores_delayed). "
               "Not covered: S → ∞, Adam."),
    terms=(),
    lean_identity=_lean("""
∀ {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ), (∀ p, Programs.GenX.Lip (dl p)) →
  ∀ (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S),
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun n Ws => §nF (§exSt x η dl Ws t.val) x p)
      (§hdMomStar H T x η dl ((§numbering H S d T).idx (§Tag.fm t p))) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun n Ws => §nSc hd (§exSt x η dl Ws t.val) x p q)
      (§hdMomStar H T x η dl ((§numbering H S d T).idx (§Tag.sc hd t p q))) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun n Ws => §nP hd (§exSt x η dl Ws t.val) x p q)
      (Ops.causalSoftmaxRow p (fun j => §hdMomStar H T x η dl
        ((§numbering H S d T).idx (§Tag.sc hd t p j))) q) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun n Ws => §bPm dl hd (§exSt x η dl Ws t.val) x p q)
      (§hdMomStar H T x η dl ((§numbering H S d T).idx (§Tag.dp hd t p q))) ∧
    ∀ r : Fin (T + 1), r.val < t.val →
      Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
        (fun n Ws => (∑ i, §nH (§exSt x η dl Ws r.val) x q i * §nH (§exSt x η dl Ws t.val) x p i) / n)
        (§hdMomStar H T x η dl ((§numbering H S d T).idx (§Tag.gh t r q p)))
"""),
)

HEADS_INIT_UNIFORM = Claim(
    name="heads_init_uniform",
    used_by=("the engine's softmax-at-init reading (`softmax_uniform_init`) for several heads: at initialisation attention "
             "is exactly uniform over the causal window in every head in the infinite-width limit; "
             "tests/test_claims_attention_heads.py::test_init_scores_vanish"),
    statement=(_NET + " At initialisation (step 0, W_Q^h and W_K^h independent iid N(0, 1)): the score moment of head h, "
               "⟨Q^h_0p, K^h_0q⟩_n = (1/n) Σ_i (W_Q^h H_p/√n)_i (W_K^h H_q/√n)_i with the init embedding outputs H_p, has "
               "limit 0 (`hdMomStar_sc_zero`), so the limit attention of every head is exactly uniform over the causal "
               "window: the executed attention weight P^h_pq of the network (before any step) converges in probability to "
               "1/(p+1) for q ≤ p and to 0 for q > p. Hypotheses: every `dl p` Lipschitz (the program contains the "
               "backward pass; the forward quantities at step 0 do not depend on `dl`). Proof: the score moment is a "
               "limit in probability (`heads_limit`) of a sequence that is ODD under the flip W_Q^h ↦ −W_Q^h (the G-var "
               "of `fz 0 h 0 p` flips sign, those of `fz 1 h 0 q` (W_K^h) and of the embedding columns do not, "
               "`score_odd`) and the Gaussian law of the matrices is invariant under the flip "
               "(`flipE_measurePreserving`), and a limit in probability of a sequence with a measure-preserving "
               "sign-reversing symmetry is 0 (`cvp_zero_of_odd`); then the softmax of the constant scores 0 is uniform. "
               "Fixed S: nothing about S → ∞ (the engine's −keys reading assumes spread attention; at init the limit "
               "attention IS spread, with K_eff = p + 1). Gaussian init; width limit only. The other heads and the "
               "trained embedding do not matter at step 0 (no update has happened)."),
    terms=(),
    lean_identity=_lean("""
∀ {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ), (∀ p, Programs.GenX.Lip (dl p)) →
  ∀ (hd : Fin H) (p q : Fin S),
    §hdMomStar H T x η dl ((§numbering H S d T).idx (§Tag.sc hd (§t0 T) p q)) = 0 ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun n Ws => §nSc hd (§exSt x η dl Ws 0) x p q) 0 ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun n Ws => §nP hd (§exSt x η dl Ws 0) x p q)
      (if q ≤ p then 1 / (((p : ℕ) : ℝ) + 1) else 0)
"""),
)

HEADS_FIRST_STEP_ATTENTION = Claim(
    name="heads_first_step_attention",
    used_by=("round-4 engine finding 9 (attention learning is delayed by one step in the muP limit), proved for H heads "
             "with a trained embedding: the first SGD update of W_Q, W_K vanishes in the limit and the scores after one "
             "step are still 0; tests/test_claims_attention_heads.py::test_scores_delayed (numerics; the step-2 closed form "
             "is `heads_step2_limit`, nonzero at a witness)"),
    statement=(_NET + " Hypotheses: every `dl p` Lipschitz; nothing else (any inputs x, any H, S, d, T; the squared loss and "
               "any Lipschitz loss derivative). Claim, for every head h and positions p, q: (1) the limit of dP^h_0pq = "
               "⟨gA^h_0p, V^h_0q⟩_n is 0 (`hdMomStar_dp_zero`), so the executed `Ops.attendBackP` gradient at the attention "
               "probabilities after 0 steps tends to 0 and so does the executed gradient at the attention LOGITS "
               "(`Ops.causalSoftmaxBack` of it: bSc = P (dP − Σ dP P) with P bounded and dP → 0): W_Q^h and W_K^h receive no "
               "Θ(1) first update (their scaled backward signal gQ = Σ_q dS K, gK = Σ_p dS Q has coefficients dS → 0), while "
               "W_V^h, W_O^h and the embedding do (gV = Σ_p P gA and gH are not small: tests); (2) after ONE executed SGD "
               "step the limit scores of every head are still 0 (`hdMomStar_sc_one_zero`), the executed scores "
               "⟨Q^h_1p, K^h_1q⟩_n tend to 0 and the executed attention weights are still exactly uniform over the causal "
               "window, 1/(p+1) for q ≤ p and 0 for q > p. NOT covered here: the scores after two or more steps (step 2 is "
               "`heads_step2_tokens`: closed form for any token matrix and the squared loss, nonzero at witnesses), "
               "S → ∞, Adam (round 6: `attention_adam_first_step` shows the one-step delay is an SGD / "
               "eps-above-noise statement: sign-like Adam moves W_Q, W_K at step 1). Proof (assumption-free): by "
               "`Programs.GenX.netsorGenM_master_frozen`'s frozen program (`phiFrozen`: every moment in the inputs replaced "
               "by its limit value, same limit by `thetaStar_frozen`, whose averages of pseudo-Lipschitz functions converge, "
               "`good_frozen`) the limit moment of a tag is the limit of (1/n) Σ_i of the product of the two frozen forms "
               "(`momStar_cvp_frozen`); the frozen program is a NETSOR⊤ program with constant-coefficient forms, on which a "
               "sign flip of a Gaussian block acts exactly even though it is NOT a symmetry of the program itself "
               "(the loss derivative and the softmax are not odd): (1) in the frozen program gA_0p = (W_O^h)ᵀ(c_p v_0)/√n "
               "with the constant c_p = ℓ_p'(f*_0p), so the frozen dP_0 average is odd under the flip of the fresh Gaussian "
               "block of the readout v_0 and V_0q does not involve it; (2) with dS_0* = 0 the frozen G-vars of the backward "
               "uses of W_Q^h, W_K^h at step 0 are 0 (their input form is zero), so the input H_1 of block 1 reaches W_Q^h, "
               "W_K^h only through the transposed use of W_V (not involving W_Q^h, W_K^h), and the frozen average of "
               "⟨fz^Q_1p, fz^K_1q⟩ is odd under W_Q^h ↦ −W_Q^h (`cvp_zero_of_odd`, `flipE_measurePreserving`). The executed "
               "statements follow from `heads_t_steps_executed` (the executed quantities ARE program moments) and the limit "
               "theorems."),
    terms=(),
    lean_identity=_lean("""
∀ {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ), (∀ p, Programs.GenX.Lip (dl p)) →
  ∀ (hd : Fin H) (p q : Fin S),
    §hdMomStar H T x η dl ((§numbering H S d T).idx (§Tag.dp hd (§t0 T) p q)) = 0 ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun n Ws => §bPm dl hd (§exSt x η dl Ws 0) x p q) 0 ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun n Ws => §bSc dl hd (§exSt x η dl Ws 0) x p q) 0 ∧
    ∀ t : Fin (T + 1), t.val = 1 →
      §hdMomStar H T x η dl ((§numbering H S d T).idx (§Tag.sc hd t p q)) = 0 ∧
      Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
        (fun n Ws => §nSc hd (§exSt x η dl Ws t.val) x p q) 0 ∧
      Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
        (fun n Ws => §nP hd (§exSt x η dl Ws t.val) x p q)
        (if q ≤ p then 1 / (((p : ℕ) : ℝ) + 1) else 0)
"""),
)

HEADS_ONEHOT_EMBEDDING = Claim(
    name="heads_onehot_embedding",
    used_by=("the engine's reading of the embedding as an input layer with ONE-HOT INPUT GEOMETRY (`param_geometry` ℓ1: "
             "a column lookup, fixed fan-in d = vocabulary): for one-hot inputs the trained embedding of "
             "`heads_t_steps_executed` is a lookup table whose entries move only through the positions that hold them"),
    statement=("Exact, every width n and weight value. Inputs x_p = e_(tok p) (`oneHotX`, tok : positions → vocabulary). (1) "
               "The executed embedding output is the column of the token: H_p = `Ops.linear 1 E x_p` = E_(tok p) "
               "(`nH_oneHot`); the Gram matrix of the inputs is the token-equality indicator (`gx_oneHot`: positions "
               "holding the same token have the same embedding at every step, and the program's embedding forms H_tp "
               "differ from h0_p only through the tokens' shared update). (2) After t executed SGD steps (the "
               "executed training of `heads_t_steps_executed`, whose invariant `inv_all` holds for every t ≤ T) the "
               "column of token c is E_ic = u_c,i − η Σ_(r<t) Σ_(p': tok p' = c) gH_rp',i: its initial value minus η times "
               "the sum over the steps and the positions holding the token of the scaled backward vectors n ∂L/∂H at "
               "those positions (`inv_E_oneHot`), in the engine's gauge for this layer (init 1, lr η n). (3) The column of a "
               "token that does not occur never moves (`E_unseen`). The one-hot structure enters nowhere else: the "
               "limit theorems hold for arbitrary x (`heads_limit`)."),
    terms=(),
    lean_identity=_lean("""
∀ {H S d T : ℕ} (tok : Fin S → Fin d) (η : ℝ) (dl : Fin S → ℝ → ℝ) {n : ℕ}
  (Ws : Programs.Idx (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n → ℝ) (t : Fin (T + 1)),
  (∀ (W : §NW H d n) (p : Fin S) (i : Fin n), §nH W (§oneHotX tok) p i = W.E i (tok p)) ∧
  (∀ p p' : Fin S, Programs.AttnNet.Gx (§oneHotX tok) p p' = if tok p = tok p' then 1 else 0) ∧
  (∀ (i : Fin n) (c : Fin d), (§exSt (§oneHotX tok) η dl Ws t.val).E i c
      = §rwA (§oneHotX tok) η dl Ws i ((§numbering H S d T).idx (§Tag.emb c))
        - η * ∑ r : Fin t.val, ∑ p' ∈ Finset.univ.filter (fun p' => tok p' = c),
            §evA (§oneHotX tok) η dl Ws ((§sdA (§oneHotX tok) η dl Ws (§stp t r)).gH p') i) ∧
  (∀ (i : Fin n) (c : Fin d), (∀ p, tok p ≠ c) → (§exSt (§oneHotX tok) η dl Ws t.val).E i c
      = §rwA (§oneHotX tok) η dl Ws i ((§numbering H S d T).idx (§Tag.emb c)))
"""),
)

HEADS_STEP2_LIMIT = Claim(
    name="heads_step2_limit",
    used_by=("the second-step scores of the muP limit of multi-head attention with a trained one-hot embedding: a theorem "
             "about the limit object (`hdMomStar`) and the executed network for any number of heads and any sequence "
             "length (tests/test_claims_attention_heads.py::test_step2_closed_form_oracle, tests/tp_helpers.py `_limit_exact`)"),
    statement=("Setting: H heads, S positions (any H, S), d = S distinct one-hot tokens (x = identity, "
               "`Programs.AttnNet.Ch.xI`), T = 2 SGD steps, squared loss dl p f = f - y_p, the network of `heads_limit` "
               "(trained embedding), ANY target y (no pivot hypothesis). Limit moments `hdMomStar`: (1) step-1 scores 0 in "
               "every head (P = causal uniform window); (2) step-1 outputs f_1 = `Step2H.f1 Step2G.δ` = -4 H eta P P^T c_0 (c_0 = -y); "
               "(3) dP_1 = `Step2H.dP1` = -4 eta c_1 g (c_1 = f_1 - y, g = P^T c_0); (4) embedding Grams <H_0p', H_1p> = "
               "delta and <H_1r, H_2p> = `Step2H.Gam` (p, r) = delta + eta^2 H g_r (g_p + 4 (P^T c_1)_p): the cross-Gram "
               "of steps 1 and 2 is no longer the identity; (5) step-2 scores of every head `Step2H.score2` = -eta (Gam dS_1 "
               "+ dS_1 Gam^T + 2 Gam dS_1 Gam^T), dS_1 = P (dP_1 - sum dP_1 P). The EXECUTED step-2 scores and Gram "
               "<H_1r, H_2p>_n converge in probability to these. For S = 2, y = e_0: score_2(1, 0) = 2 H eta^3 (60 H^2 eta^3 "
               "- 15 H eta^2 - 4) for every H (it vanishes at particular eta); at eta = 1/2 it is H (30 H^2 - 15 H - 16) / 16 "
               "!= 0 for every H >= 1, and the executed score converges to it. Proof: every G-var is a linear form in the "
               "Gaussian row of the limit map: a Gaussian part with the Gram of its inputs (`Gm.lin_gauss_cls_eq`, zero "
               "pivots allowed, `Gm.gs_horizon`) plus Z-dot terms from earlier opposite-class uses (`Gm.Z_gauss`: W W^T x / "
               "n = x + fresh); moments are bilinear forms of two forms (`RE.mstar_eq_bil`), evaluated in program order "
               "(`GramH0`-`GramH4`); this claim is the G = delta case of `heads_step2_tokens` (same proof). Limits: limit in "
               "probability (no finite-width rate); two SGD steps; distinct one-hot tokens here (any token matrix: "
               "`heads_step2_tokens`); squared loss; SGD (no Adam); H, S fixed (nothing about H -> inf or S -> inf)."),
    terms=(),
    lean_identity=_lean("""
(∀ {H S : ℕ} (η : ℝ) (y : Fin S → ℝ),
  (∀ (hd : Fin H) (p q : Fin S), §hdMomStar H 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S S 2).idx (§Tag.sc hd 1 p q)) = 0) ∧
  (∀ p : Fin S, §hdMomStar H 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S S 2).idx (§Tag.fm 1 p)) = §Step2H.f1 Programs.AttnNet.Step2G.δ H η y p) ∧
  (∀ (hd : Fin H) (p q : Fin S), §hdMomStar H 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S S 2).idx (§Tag.dp hd 1 p q)) = §Step2H.dP1 Programs.AttnNet.Step2G.δ H η y p q) ∧
  (∀ p' p : Fin S, §hdMomStar H 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S S 2).idx (§Tag.gh 1 0 p' p)) = if p' = p then 1 else 0) ∧
  (∀ r p : Fin S, §hdMomStar H 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S S 2).idx (§Tag.gh 2 1 r p)) = §Step2H.Gam Programs.AttnNet.Step2G.δ H η y p r) ∧
  (∀ (hd : Fin H) (p q : Fin S), §hdMomStar H 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S S 2).idx (§Tag.sc hd 2 p q)) = §Step2H.score2 Programs.AttnNet.Step2G.δ H η y p q) ∧
  (∀ (hd : Fin H) (p q : Fin S),
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S S 2) (4 * H)) n)
      (fun _ Ws => §nSc hd (§exSt Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y) Ws ((2 : Fin 3) : ℕ))
        Programs.AttnNet.Ch.xI p q)
      (§Step2H.score2 Programs.AttnNet.Step2G.δ H η y p q)) ∧
  (∀ r p : Fin S,
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S S 2) (4 * H)) n)
      (fun n Ws => (∑ i, §nH (§exSt Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y) Ws ((1 : Fin 3) : ℕ))
          Programs.AttnNet.Ch.xI r i
        * §nH (§exSt Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY y) Ws ((2 : Fin 3) : ℕ))
          Programs.AttnNet.Ch.xI p i) / n)
      (§Step2H.Gam Programs.AttnNet.Step2G.δ H η y p r))) ∧
(∀ (H : ℕ) (η : ℝ) (hd : Fin H),
  §hdMomStar H 2 Programs.AttnNet.Ch.xI η (Programs.AttnNet.Ch.dlY §Step2H.e0) ((§numbering H 2 2 2).idx (§Tag.sc hd 2 1 0))
    = 2 * H * η ^ 3 * (60 * H ^ 2 * η ^ 3 - 15 * H * η ^ 2 - 4)) ∧
(∀ (H : ℕ), 1 ≤ H → ∀ hd : Fin H,
  §hdMomStar H 2 Programs.AttnNet.Ch.xI (1 / 2) (Programs.AttnNet.Ch.dlY §Step2H.e0)
      ((§numbering H 2 2 2).idx (§Tag.sc hd 2 1 0)) = H * (30 * H ^ 2 - 15 * H - 16) / 16 ∧
  (H * (30 * H ^ 2 - 15 * H - 16) / 16 : ℝ) ≠ 0 ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H 2 2 2) (4 * H)) n)
    (fun _ Ws => §nSc hd (§exSt Programs.AttnNet.Ch.xI (1 / 2) (Programs.AttnNet.Ch.dlY §Step2H.e0) Ws ((2 : Fin 3) : ℕ))
      Programs.AttnNet.Ch.xI 1 0)
    (H * (30 * H ^ 2 - 15 * H - 16) / 16))
"""),
)

HEADS_STEP2_TOKENS = Claim(
    name="heads_step2_tokens",
    used_by=("the second-step scores of the muP limit of multi-head attention with a trained embedding for ANY token matrix "
             "(repeated one-hot tokens included); `heads_step2_limit` is its G = delta case "
             "(tests/test_claims_attention_heads.py::test_step2_closed_form_oracle, tests/tp_helpers.py `_limit_exact`)"),
    statement=("Setting: H heads, S positions, ANY inputs x_p in R^d (any d; one-hot x_p = e_tok(p) with repeated tokens "
               "included) with token Gram G = x x^T (`AttnNet.Gx x`), T = 2 SGD steps, squared loss dl p f = f - y_p, the network "
               "of `heads_limit` (trained embedding), ANY target y. Limit moments `hdMomStar`: (1) step-1 scores 0 in "
               "every head; (2) f_1 = `Step2H.f1 G` = -4 H eta P G P^T c_0 (c_0 = -y, P the causal uniform window); "
               "(3) dP_1 = `Step2H.dP1 G` = -4 eta c_1 (G g)^T (c_1 = f_1 - y, g = P^T c_0); (4) embedding Grams "
               "<H_0p', H_1p> = G_p'p and <H_1r, H_2p> = `Step2H.Gam G` (p, r) = G_pr + eta^2 H (G w)_p (G g)_r, "
               "w = g + 4 P^T c_1; (5) step-2 scores of every head `Step2H.score2 G` = -eta (Gam dS_1 G + G dS_1 Gam^T + "
               "2 Gam dS_1 Gam^T), dS_1 = P (dP_1 - sum dP_1 P). The EXECUTED step-2 scores and Gram <H_1r, H_2p>_n "
               "converge in probability to these. Repeated-token witness (S = 3, tokens (0, 0, 1), eta = 1/2, y = e_0): "
               "for every H >= 1 the last position's limit score on itself is 32 H (H^2 + 3) / 81 != 0, its scores on the "
               "two positions of the repeated token are equal, and the executed score converges to the limit. Proof: as "
               "`heads_step2_limit` (Gaussian parts with the Gram of their inputs, `Gm.lin_gauss_cls_eq`, zero pivots "
               "allowed, so a singular G needs no hypothesis; Z-dot terms `Gm.Z_gauss`), with the token Gram carried "
               "through every entry (`GramH0`-`GramH4`). Limits: limit in probability (no finite-width rate); two SGD "
               "steps; squared loss; SGD (no Adam); H, S, d fixed (nothing about H -> inf or S -> inf)."),
    terms=(),
    lean_identity=_lean("""
(∀ {H S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ),
  (∀ (hd : Fin H) (p q : Fin S), §hdMomStar H 2 x η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S d 2).idx (§Tag.sc hd 1 p q)) = 0) ∧
  (∀ p : Fin S, §hdMomStar H 2 x η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S d 2).idx (§Tag.fm 1 p)) = §Step2H.f1 (Programs.AttnNet.Gx x) H η y p) ∧
  (∀ (hd : Fin H) (p q : Fin S), §hdMomStar H 2 x η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S d 2).idx (§Tag.dp hd 1 p q)) = §Step2H.dP1 (Programs.AttnNet.Gx x) H η y p q) ∧
  (∀ p' p : Fin S, §hdMomStar H 2 x η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S d 2).idx (§Tag.gh 1 0 p' p)) = Programs.AttnNet.Gx x p' p) ∧
  (∀ r p : Fin S, §hdMomStar H 2 x η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S d 2).idx (§Tag.gh 2 1 r p)) = §Step2H.Gam (Programs.AttnNet.Gx x) H η y p r) ∧
  (∀ (hd : Fin H) (p q : Fin S), §hdMomStar H 2 x η (Programs.AttnNet.Ch.dlY y)
      ((§numbering H S d 2).idx (§Tag.sc hd 2 p q)) = §Step2H.score2 (Programs.AttnNet.Gx x) H η y p q) ∧
  (∀ (hd : Fin H) (p q : Fin S),
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d 2) (4 * H)) n)
      (fun _ Ws => §nSc hd (§exSt x η (Programs.AttnNet.Ch.dlY y) Ws ((2 : Fin 3) : ℕ)) x p q)
      (§Step2H.score2 (Programs.AttnNet.Gx x) H η y p q)) ∧
  (∀ r p : Fin S,
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d 2) (4 * H)) n)
      (fun n Ws => (∑ i, §nH (§exSt x η (Programs.AttnNet.Ch.dlY y) Ws ((1 : Fin 3) : ℕ)) x r i
        * §nH (§exSt x η (Programs.AttnNet.Ch.dlY y) Ws ((2 : Fin 3) : ℕ)) x p i) / n)
      (§Step2H.Gam (Programs.AttnNet.Gx x) H η y p r))) ∧
(∀ (H : ℕ), 1 ≤ H → ∀ hd : Fin H,
  §hdMomStar H 2 Programs.AttnNet.Step2G.xRep (1 / 2) (Programs.AttnNet.Ch.dlY Programs.AttnNet.Step2G.e03)
      ((§numbering H 3 2 2).idx (§Tag.sc hd 2 2 2)) = 32 * H * (H ^ 2 + 3) / 81 ∧
  (32 * H * (H ^ 2 + 3) / 81 : ℝ) ≠ 0 ∧
  §hdMomStar H 2 Programs.AttnNet.Step2G.xRep (1 / 2) (Programs.AttnNet.Ch.dlY Programs.AttnNet.Step2G.e03)
      ((§numbering H 3 2 2).idx (§Tag.sc hd 2 2 0))
    = §hdMomStar H 2 Programs.AttnNet.Step2G.xRep (1 / 2) (Programs.AttnNet.Ch.dlY Programs.AttnNet.Step2G.e03)
      ((§numbering H 3 2 2).idx (§Tag.sc hd 2 2 1)) ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H 3 2 2) (4 * H)) n)
    (fun _ Ws => §nSc hd (§exSt Programs.AttnNet.Step2G.xRep (1 / 2) (Programs.AttnNet.Ch.dlY Programs.AttnNet.Step2G.e03)
        Ws ((2 : Fin 3) : ℕ))
      Programs.AttnNet.Step2G.xRep 2 2)
    (32 * H * (H ^ 2 + 3) / 81))
"""),
)

HEADS_FILTER_LIMIT = Claim(
    name="heads_filter_limit",
    used_by="fixed-head μP attention with a trained embedding and linear gradient-history updates",
    statement=("At fixed H, token count and horizon, the outputs, scores and backward signals at the attention "
               "probabilities converge in probability as the head width grows. Matrix updates act independently on "
               "each n × n block and are diagonal span forms with constant coefficients; embedding and readout "
               "updates are linear entry filters. The loss derivatives are Lipschitz. Includes heavy-ball momentum "
               "with decoupled weight decay in the same gauge as SGD."),
    terms=(),
    lean_identity=_lean("""
(∀ {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (upd : Programs.Training) (dl : Fin S → ℝ → ℝ),
  (∀ p, Programs.GenX.Lip (dl p)) →
  ∀ (t : Fin (T + 1)) (hd : Fin H) (p q : Fin S),
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun _ Ws => §nF (§exStWith x upd dl Ws t.val) x p)
      (§hdMomStarWith H T x upd dl ((§numbering H S d T).idx (§Tag.fm t p))) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun _ Ws => §nSc hd (§exStWith x upd dl Ws t.val) x p q)
      (§hdMomStarWith H T x upd dl ((§numbering H S d T).idx (§Tag.sc hd t p q))) ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.AttnNet.nMat (§numbering H S d T) (4 * H)) n)
      (fun _ Ws => §bPm dl hd (§exStWith x upd dl Ws t.val) x p q)
      (§hdMomStarWith H T x upd dl ((§numbering H S d T).idx (§Tag.dp hd t p q)))) ∧
(∀ (η β wd : ℝ), (Programs.LinearFilter.heavyBall η β wd).ent = Programs.heavyBallEnt η β wd ∧
    (Programs.LinearFilter.heavyBall η β wd).mat = Programs.heavyBallMat η β wd)
"""),
)

CLAIMS: tuple[Claim, ...] = (HEADS_MERGE_PROJECTION, HEADS_T_STEPS_EXECUTED, HEADS_BACKWARD_IS_GRADIENT, HEADS_LIMIT,
                             HEADS_T_STEPS_LIMIT, HEADS_INIT_UNIFORM, HEADS_FIRST_STEP_ATTENTION, HEADS_ONEHOT_EMBEDDING,
                             HEADS_STEP2_LIMIT, HEADS_STEP2_TOKENS, HEADS_FILTER_LIMIT)

__all__ = claim_exports(globals())
