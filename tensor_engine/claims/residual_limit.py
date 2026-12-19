"""Residual streams with the engine's depth multiplier as Tensor Programs: limits at init and in training.

Lean: statements generated into `formal/TensorEngine/Generated/ResidualLimit.lean`; proofs in
`formal/TensorEngine/Proofs/ResidualLimit.lean` (lemmas under `formal/TensorEngine/Proofs/ResidualLimit/`, namespace
`TensorEngine.Programs.ResNet`). Formalization round 4.

The network is the engine's residual stream: x_0 = (the embedding U x of a fixed input), x_(l+1) = x_l + c W_l act(x_l) /
sqrt(n) with c = c0 L^-alpha (the engine's derived `factors["res"]` for an imposed depth exponent; for SGD the hidden
learning rate is L^(2 alpha - 1), tests/test_claims_residual_limit.py), width n -> infinity first at fixed depth L.
Statements about depth are about the LIMIT's dependence on L. Weights are Gaussian. The branch reads the stream through
an elementwise activation only: no norm in the branch (a pre-norm stream would add a moment instruction; not covered).
"""
from __future__ import annotations

from .core import Claim

AREA = "ResidualLimit"
LEAN_IMPORTS: tuple[str, ...] = (
                                 "TensorEngine.Proofs.ResidualLimit.ExecInv", "TensorEngine.Proofs.ResidualLimit.Init")
EXTRA_THEOREMS: tuple[str, ...] = ()

_INIT_NET = (
    "Network (width n, L blocks, multiplier c, activation act, no norm): the embedding vector x_0 = g^0 = "
    "`Ops.linear` (s0/√n) W^0 1 (iid N(0, s0²) coordinates: the embedding U x of a fixed input, encoded as an initial "
    "G-var), x_(l+1) = `Ops.residualAdd` x_l (`Ops.linear` (σw/√n) W^(l+1) (act x_l)) c, executed "
    "(`Programs.ResNet.execX`); W^0, W^1, ... independent n × n matrices with iid N(0, 1) entries "
    "(`Limits.progLaw`). It is the NETSOR program of `Limits.gvars` (every matrix used once, no transposes): instruction "
    "k ∈ [1, L] has input x̃^k_j = act(x_(k-1),j), x_(k-1) = u_0 + c Σ_(1 ≤ j < k) u_j, a function of all earlier G-vars "
    "(`Programs.ResNet.initφ`, `initσ`; the readout vector of a trained net is one more initial G-var).")

RESIDUAL_INIT_LIMIT = Claim(
    name="residual_init_limit",
    used_by=("validation of the engine's depth rule for the no-norm residual stream at the infinite-width limit (tests/test_claims_residual_limit.py): "
             "the executed residual stream is the NETSOR program, its coordinates converge to N(0, q_l) with the "
             "explicit recursion q_(l+1) = q_l + c² σw² E act(√q_l Z)²: the Θ(1) stream scale the rules assume"),
    statement=(
        _INIT_NET + " Hypotheses: act pseudo-Lipschitz of degree p (`Programs.ResNet.PL1`: |act x − act y| ≤ La "
        "(1 + |x| + |y|)^p |x − y|; relu is discharged in Lean (`pl1_relu`); tanh, silu, gelu satisfy it (not formalised)), width n → ∞ at FIXED L, c, s0, σw. (1) At every width and every "
        "weight value the executed stream x_l (`execX`, built from the executed `Ops.linear` and `Ops.residualAdd`) is the "
        "weighted sum u_0 + c Σ_(1≤j≤l) u_j of the program's G-vars (`strmL`; exact identity). (2) Let q_0 = s0², q_(l+1) = "
        "q_l + c² σw² F(q_l), F(q) = E act(√q Z)² (`resQ`, Gaussian average `Limits.gaussAvg`; q_l is ≥ 0 so the "
        "non-negative part used for the variance is exact). For every l ≤ L, every pseudo-Lipschitz f (degree p_f; "
        "f = z² gives the mean square ms(x_l)) and ε > 0: P(|(1/n) Σ_i f(x_l,i) − E f(√q_l Z)| ≥ ε) → 0 as n → ∞ "
        "(Z ~ N(0, 1)). Proof: the master theorem for programs in which every matrix is used once (`Limits.netsor_master`) "
        "gives independent N(0, v_k) limits with v_k = σ_k² E x̃^k²; x_l is a fixed linear combination of the first l + 1 "
        "of them, so by induction on the number of terms (Gaussian convolution: E_x E_z f(x + c z) = E f at variance "
        "q + c² v) its law is N(0, Σ cf_j² v_j) and the variances satisfy the recursion. The Gaussian weights are the "
        "stated hypothesis (not an approximation); the limit is in probability, with no rate; the width is the only "
        "parameter sent to infinity (depth L fixed)."),
    terms=(),
    lean_identity="""
∀ (act : ℝ → ℝ) (s0 σw σv c : ℝ) (L : ℕ),
  (∀ {n : ℕ} (l : ℕ), ∀ (hd_layer_index : l ≤ L), ∀ (ω : Limits.PSpace n (l + 1)) (i : Fin n),
    Programs.ResNet.execX act s0 σw c l ω i = Programs.ResNet.strmL c
      (Limits.gvars (Programs.ResNet.initσ s0 σw σv L) (Programs.ResNet.initφ act c L) n (l + 1) ω i)) ∧
  Programs.ResNet.resQ act s0 σw c 0 = s0 ^ 2 ∧
  (∀ l : ℕ, Programs.ResNet.resQ act s0 σw c (l + 1) = Programs.ResNet.resQ act s0 σw c l
    + c ^ 2 * σw ^ 2 * Limits.gaussAvg (fun z => act z ^ 2) (Programs.ResNet.resQ act s0 σw c l).toNNReal) ∧
  (∀ {La : ℝ} {pa : ℕ}, 0 ≤ La → Programs.ResNet.PL1 act La pa →
    ∀ l : ℕ, ∀ (hd_layer_index : l ≤ L), ∀ (f : ℝ → ℝ) (Lf : ℝ) (pf : ℕ), 0 ≤ Lf → Programs.ResNet.PL1 f Lf pf → ∀ ε : ℝ,
      ∀ (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun n => Limits.progLaw n (l + 1)
        {ω | ε ≤ |(∑ i, f (Programs.ResNet.execX act s0 σw c l ω i)) / n
          - Limits.gaussAvg f (Programs.ResNet.resQ act s0 σw c l).toNNReal|}) Filter.atTop (nhds 0))
""",
)

RESIDUAL_INIT_DEPTH = Claim(
    name="residual_init_depth",
    used_by=("the depth exponent of the no-norm residual stream at the infinite-width limit: the engine's multiplier "
             "c0 L^-α gives a stream whose growth is governed by L^(1 − 2α), the same coefficient as the finite-width "
             "independent stack `residual_depth_bound` (tests/test_claims_residual_limit.py compares the exponents)"),
    statement=(
        "The limit recursion q_0 = s0², q_(l+1) = q_l + c² σw² F(q_l) of `residual_init_limit` (`Programs.ResNet.resQ`, F(q) = "
        "E act(√q Z)²) with the engine's multiplier c = c0 L^-α, L ≥ 1 blocks, l ≤ L, any real α. (1) Sandwich: if "
        "C' q ≤ F(q) ≤ C q for q ≥ 0 (0 ≤ C'; act² ≤ C z² and E act² ≥ C' q: relu has both with C = C' = 1/2 (formalised, `fsq_relu_bounds`); silu C' = "
        "1/4 and C = 1/2, tanh C = 1 with no linear lower bound (not formalised)), then s0² (1 + C' c0² σw² (l/L) L^(1−2α)) ≤ q_l ≤ s0² "
        "exp(C c0² σw² (l/L) L^(1−2α)). (2) α ≥ 1/2: q_l ≤ s0² exp(C c0² σw²) for every L and l ≤ L: bounded "
        "uniformly in depth. (3) α < 1/2, s0 ≠ 0, c0 σw ≠ 0 and C' > 0: for every bound B there is L0 with q_L > B for all "
        "L ≥ L0: the limit stream diverges with depth. (4) relu (`Ops.relu`): F(q) = q/2 exactly (`Core.Moment.relu_second`), so "
        "q_l = s0² (1 + c² σw²/2)^l. All are statements about the deterministic limit recursion, i.e. about the n → ∞ "
        "limit at fixed L, as a function of L; `residual_init_limit` is what identifies q_l with the executed network. "
        "Pre-norm and non-activation branches are not covered."),
    terms=(),
    lean_identity="""
(∀ (act : ℝ → ℝ) (s0 σw c0 α C' C : ℝ),
  (∀ q : ℝ, 0 ≤ q → C' * q ≤ Programs.ResNet.Fsq act q) → (∀ q : ℝ, 0 ≤ q → Programs.ResNet.Fsq act q ≤ C * q) →
  0 ≤ C' → ∀ {L : ℕ}, ∀ (hr_at_least_one_term : 1 ≤ L), ∀ {l : ℕ}, ∀ (hd_layer_index : l ≤ L),
    s0 ^ 2 * (1 + C' * (c0 ^ 2 * σw ^ 2) * ((l : ℝ) / L) * (L : ℝ) ^ (1 - 2 * α))
        ≤ Programs.ResNet.resQ act s0 σw (c0 * (L : ℝ) ^ (-α)) l ∧
      Programs.ResNet.resQ act s0 σw (c0 * (L : ℝ) ^ (-α)) l
        ≤ s0 ^ 2 * Real.exp (C * (c0 ^ 2 * σw ^ 2) * ((l : ℝ) / L) * (L : ℝ) ^ (1 - 2 * α)) ∧
      (1 / 2 ≤ α → Programs.ResNet.resQ act s0 σw (c0 * (L : ℝ) ^ (-α)) l
        ≤ s0 ^ 2 * Real.exp (C * (c0 ^ 2 * σw ^ 2)))) ∧
  (∀ (act : ℝ → ℝ) (s0 σw c0 α C' : ℝ), α < 1 / 2 → s0 ≠ 0 → c0 * σw ≠ 0 → 0 < C' →
    (∀ q : ℝ, 0 ≤ q → C' * q ≤ Programs.ResNet.Fsq act q) → ∀ B : ℝ, ∃ L0 : ℕ, ∀ L : ℕ, L0 ≤ L → 1 ≤ L →
      B < Programs.ResNet.resQ act s0 σw (c0 * (L : ℝ) ^ (-α)) L) ∧
  (∀ (s0 σw c : ℝ) (l : ℕ), Programs.ResNet.resQ Ops.relu s0 σw c l
      = s0 ^ 2 * (1 + c ^ 2 * σw ^ 2 * (1 / 2)) ^ l) ∧
  Programs.ResNet.PL1 Ops.relu 1 0 ∧
  (∀ q : ℝ,
    ∀ (hd_variance_domain : 0 ≤ q), 1 / 2 * q ≤ Programs.ResNet.Fsq Ops.relu q ∧ Programs.ResNet.Fsq Ops.relu q ≤ 1 / 2 * q)
""",
)

_TRAIN_NET = (
    "Network (`Programs.ResNet`, width n, L blocks): the embedding vector u : n (the embedding U x of a fixed unit input), "
    "blocks W_0, ..., W_(L-1) : n × n, readout v : n; forward as executed, x_0 = u, x_(l+1) = `Ops.residualAdd` x_l "
    "(`Ops.linear` (1/√n) W_l (act x_l)) c (`netX`), f = `Ops.linear` (1/n) [v] x_L (`netOut`), loss ℓ(f). One SGD step "
    "with learning rate η n per weight group (η_u on u, η_W on every block, η_v on v; the gradient is the backprop "
    "recursion δ_L = ℓ'(f) v, δ_l = δ_(l+1) + c act'(x_l) ⊙ `Ops.linearT` (1/√n) W_l δ_(l+1), `netDk`; ∂L/∂u = δ_0/n, "
    "∂L/∂W_l,ij = c δ_(l+1),i act(x_l,j)/(n√n), ∂L/∂v = ℓ'(f) x_L/n: these are the derivatives of ℓ ∘ f, "
    "`residual_sgd_gradients`; `netStep`). The hidden init std is the unit gauge (matrices N(0,1) with the multiplier 1/√n "
    "fused into `Ops.linear`; the engine's σ_W = n^-1/2); u = g^0 and v = g^1 are initial G-vars (iid N(s0²), N(σv²) "
    "coordinates), as in the MLP programs. The engine's SGD rule for an imposed multiplier c = c0 L^-α is η_W = η0 L^(2α-1), "
    "η_u = η_v = η0 (tests/test_claims_residual_limit.py checks the table and a torch run in the engine's gauge). NO "
    "NORMALISATION in the branch (pre-norm not covered): the claim is about the no-norm residual graph, whose engine rule "
    "(η_W = η0 L^(2α−1), unit init) is the one quoted. A branch with a trained weight upstream of its stream-writer (e.g. "
    "a two-matrix MLP branch, with or without a norm) gets an init factor L^(α−1) on the writer when α < 1 is imposed and "
    "init is free (effective branch scale L^-1 for every α); the single-matrix branch here has none (its W is lazy for "
    "α < 1 instead).")

RESIDUAL_T_STEPS_EXECUTED = Claim(
    name="residual_t_steps_executed",
    used_by=("makes `residual_t_steps_limit` a statement about T EXECUTED SGD steps of the no-norm residual network "
             "(tests/test_claims_residual_limit.py: transcription of the row recursion `Programs.ResNet.val`, finite width)"),
    statement=(
        _TRAIN_NET + " The program (`Programs.ResNet.rPhi`, `rPsi`, `rMat`, `rTr`, `rSig`, layout `Layout.lean`: instructions 0, 1 "
        "are u and v; then T + 1 steps, in each the forward uses of W_0..W_(L-1) on act(x_l^t) (G-var W_l act(x_l^t)/√n), "
        "the output moment f_t = ⟨v_t, x_L^t⟩_n, the transposed uses of W_(L-1)..W_0 on δ_(l+1)^t, and the Gram moments "
        "P(l,r,t) = ⟨act x_l^r, act x_l^t⟩_n and Q(l,r,t) = ⟨δ_(l+1)^r, δ_(l+1)^t⟩_n hosted before the use that reads them; "
        "matrix l is W_l, matrices L and L+1 give u and v, every other instruction uses one dummy matrix on the constant 1) "
        "is a `GenX` program: its inputs are the row recursion `Programs.ResNet.val` of earlier G-vars and moments. "
        "Exact statement, every width n, every weight value (Ws = the program's arrays), NO hypothesis on act, act', ℓ': "
        "starting the executed network from the program's arrays (u = g^0, W_l = matrix l, v = g^1; `rState`), after t ≤ T "
        "executed SGD steps (`rState t`) (1) the output is the program's moment f_t (`rMo` at `iO t`), (2) the stream "
        "x_l (l ≤ L) is `val` of the program's rows and moments at (t, l), (3) the readout weights are `val` at (t, L+1). "
        "Proof: induction over steps of an invariant on the weights (u = x_0^t, v = v_t, and each block acts on any vector as "
        "its initial value minus the sum of its own rank-one updates, forward and transposed, `rInv`); the G-var of a "
        "use is the executed `Ops.linear` / `Ops.linearT` of the INITIAL matrix on the input's rows (`rG_iF`, `rG_iB`: "
        "the program reads a prefix of the rows, `val_congr`), the moments are the Gram averages (`rMo_P`, `rMo_Q`, `rMo_O`). "
        "Not covered: the law of u, v in network form (the program's arrays are the weights by definition, as in the MLP "
        "programs), a normalisation inside the branch (pre-norm), batch size > 1."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (c ηu ηW ηv s0 σv : ℝ) (L T n : ℕ) (Ws : Programs.Idx (L + 3) n → ℝ) (t : ℕ),
  ∀ (hd_step_index : t ≤ T),
  Programs.ResNet.netOut act c L (Programs.ResNet.rState act dact dl c ηu ηW ηv s0 σv L T Ws t).2.1
      (Programs.ResNet.rState act dact dl c ηu ηW ηv s0 σv L T Ws t).1
      (Programs.ResNet.rState act dact dl c ηu ηW ηv s0 σv L T Ws t).2.2
    = Programs.ResNet.rMo act dact dl c ηu ηW ηv s0 σv L T Ws (Programs.ResNet.iO L T t) ∧
  (∀ l, ∀ (hd_layer_index : l ≤ L),
    ∀ i, Programs.ResNet.netX act c (Programs.ResNet.rState act dact dl c ηu ηW ηv s0 σv L T Ws t).2.1
      (Programs.ResNet.rState act dact dl c ηu ηW ηv s0 σv L T Ws t).1 l i
    = Programs.ResNet.val act dact dl c ηu ηW ηv L T
        (Programs.ResNet.rRw act dact dl c ηu ηW ηv s0 σv L T Ws i)
        (Programs.ResNet.rMo act dact dl c ηu ηW ηv s0 σv L T Ws) t l) ∧
  (∀ i, (Programs.ResNet.rState act dact dl c ηu ηW ηv s0 σv L T Ws t).2.2 i
    = Programs.ResNet.val act dact dl c ηu ηW ηv L T
        (Programs.ResNet.rRw act dact dl c ηu ηW ηv s0 σv L T Ws i)
        (Programs.ResNet.rMo act dact dl c ηu ηW ηv s0 σv L T Ws) t (L + 1))
""",
)

RESIDUAL_SGD_GRADIENTS = Claim(
    name="residual_sgd_gradients",
    used_by=("`residual_t_steps_executed` / `residual_t_steps_limit`: the executed SGD step uses the backprop recursion; "
             "this says it is the gradient of the loss, so the program is training the loss ℓ(f)"),
    statement=(
        "The executed residual network of `residual_t_steps_executed` (`Programs.ResNet.netX`, `netOut`). Hypotheses: act "
        "differentiable with derivative act' and ℓ differentiable with derivative ℓ' (for every point); no other regularity, "
        "any L, n, weights. Then the coordinate derivatives at 0 of t ↦ ℓ(f) with one weight entry shifted by t are the "
        "backprop formulas: ∂/∂u_i = δ_0,i/n (`gradU`), ∂/∂v_i = ℓ'(f) x_L,i/n (`gradV`), and for every block l < L, "
        "∂/∂W_l,ij = c δ_(l+1),i act(x_l,j)/(n √n) (`gradW`), with δ the backprop signals (`netDk`, `Ops.linearT`). Proof: "
        "the loss as a function of the stream with k blocks remaining (`tailF`) is Fréchet differentiable with gradient "
        "`tailG` (chain rule through the block map, `blockMap_hasFDerivAt`, `tail_hasFDerivAt`), and along the forward "
        "trajectory `tailG` is δ/n (`tailG_netX`); the weight derivatives are the chain rule along a one-entry line, the "
        "blocks before the shifted one and the tail after it being unchanged (`netX_congr`, `tailF_congr`). Deterministic, "
        "finite width; no probability."),
    terms=(),
    lean_identity="""
∀ (act dact dl ℓ : ℝ → ℝ), (∀ x, HasDerivAt act (dact x) x) → (∀ f, HasDerivAt ℓ (dl f) f) →
  ∀ (c : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ),
    (∀ i : Fin n, HasDerivAt (fun t => ℓ (Programs.ResNet.netOut act c L W (fun k => u k + if k = i then t else 0) v))
        (Programs.ResNet.gradU act dact dl c L W u v i) 0) ∧
    (∀ i : Fin n, HasDerivAt (fun t => ℓ (Programs.ResNet.netOut act c L W u (fun k => v k + if k = i then t else 0)))
        (Programs.ResNet.gradV act dl c L W u v i) 0) ∧
    (∀ l, ∀ (hd_layer_index : l < L), ∀ i j : Fin n, HasDerivAt (fun t => ℓ (Programs.ResNet.netOut act c L
          (fun l' k m => W l' k m + if l' = l ∧ k = i ∧ m = j then t else 0) u v))
        (Programs.ResNet.gradW act dact dl c L W u v l i j) 0)
""",
)

RESIDUAL_T_STEPS_LIMIT = Claim(
    name="residual_t_steps_limit",
    used_by=("the training dynamics of the engine's no-norm residual stream at the infinite-width limit (fixed depth L): every "
             "degree-1 average of the program's G-vars and every moment converge, and so does the executed network's "
             "output along T SGD steps (tests/test_claims_residual_limit.py: Monte Carlo over the limit row map)"),
    statement=(
        _TRAIN_NET + " The program of `residual_t_steps_executed`. Hypotheses: act, act' (`dact`) and ℓ' (`dl`) Lipschitz and "
        "act' bounded (tanh with the logistic loss; relu is excluded: act' is not Lipschitz); NOT assumed: act injective or "
        "bounded, act' never 0, ℓ' never 0, any nondegeneracy, any relation between η's, any value of c, L, T, s0, σv. "
        "Then (1) every degree-1 pseudo-Lipschitz average (1/n) Σ_i f(g^0_i, ..., g^(K-1)_i) of the G-vars, K = `tK L T`, "
        "converges in probability to its Gaussian expectation under the limit row map `Programs.GenX.zG` (a pseudo-"
        "Lipschitz map of a standard Gaussian with the Ż coefficients; in general not jointly Gaussian), (2) every moment m_b "
        "converges in probability to `momStar`, (3) for every t ≤ T the executed output after t SGD steps converges in "
        "probability to the limit moment `momStar … (iO t)`. Width n → ∞ at FIXED depth L and fixed c, η's (depth "
        "statements are about this limit's dependence on L, not a double limit). Proof: the program's inputs are mean-"
        "square stable at every moment vector (`msStab_val`, `msStab_rPhi`, by induction over (step, slot): sums, "
        "Lipschitz compositions, moment-continuous coefficients, products with the bounded act'), and its moment nonlinearity has stable averages (`avgStab_rPsi`), so the "
        "NETSOR⊤+ master theorem for stable programs (`netsor_moment_master_stable`) applies; (3) is (2) with `residual_t_steps_executed` (the output is a "
        "moment). Gaussian weights, square blocks, no rate, no explicit limit value (the limit row map is the abstract "
        "TP4 one); depth-uniformity of the limit is `residual_step_depth_uniform`. Witness: tanh and the logistic loss "
        "meet every hypothesis (`tanh_logistic_regular`), for every L and T."),
    terms=(),
    lean_identity="""
(∀ (act dact dl : ℝ → ℝ) (B c ηu ηW ηv s0 σv : ℝ) (L T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact →
  (∀ x, |dact x| ≤ B) → Programs.GenX.Lip dl →
  (∀ (f : (Fin (Programs.ResNet.tK L T) → ℝ) → ℝ) (Lf : ℝ), Limits.PseudoLipschitz f Lf 1 → ∀ ε : ℝ,
    ∀ (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT
        (Programs.ResNet.rMat L T) (Programs.ResNet.rTr L T) (Programs.GenX.xM (Programs.ResNet.rSig s0 σv)
          (Programs.ResNet.rPhi act dact dl c ηu ηW ηv L T) (Programs.ResNet.rPsi act dact dl c ηu ηW ηv L T))
        n (Programs.ResNet.tK L T) Ws i)) / n
      - ∫ ξ, f (Programs.GenX.zG (Programs.ResNet.rMat L T) (Programs.ResNet.rTr L T) (Programs.ResNet.rSig s0 σv)
          (Programs.ResNet.rPhi act dact dl c ηu ηW ηv L T) (Programs.ResNet.tK L T)
          (Programs.GenX.thetaStarG (Programs.ResNet.rMat L T) (Programs.ResNet.rTr L T) (Programs.ResNet.rSig s0 σv)
            (Programs.ResNet.rPhi act dact dl c ηu ηW ηv L T) (Programs.ResNet.rPsi act dact dl c ηu ηW ηv L T)
            (Programs.ResNet.tK L T) (Programs.ResNet.tK L T)) ξ) ∂(Programs.stdPi (Programs.ResNet.tK L T))|})
      Filter.atTop (nhds 0)) ∧
  (∀ b (hd_moment_index : b ≤ Programs.ResNet.tK L T), ∀ ε : ℝ, ∀ (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {Ws | ε ≤ |Programs.GenX.momF
        (Programs.ResNet.rPsi act dact dl c ηu ηW ηv L T)
        (Programs.GenX.gvarsT (Programs.ResNet.rMat L T) (Programs.ResNet.rTr L T)
          (Programs.GenX.xM (Programs.ResNet.rSig s0 σv) (Programs.ResNet.rPhi act dact dl c ηu ηW ηv L T)
            (Programs.ResNet.rPsi act dact dl c ηu ηW ηv L T)) n (Programs.ResNet.tK L T) Ws) b
      - Programs.GenX.momStar (Programs.ResNet.rMat L T) (Programs.ResNet.rTr L T) (Programs.ResNet.rSig s0 σv)
          (Programs.ResNet.rPhi act dact dl c ηu ηW ηv L T) (Programs.ResNet.rPsi act dact dl c ηu ηW ηv L T)
          (Programs.ResNet.tK L T) b|}) Filter.atTop (nhds 0)) ∧
  (∀ t (hd_step_index : t ≤ T), ∀ ε : ℝ, ∀ (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {Ws | ε ≤ |Programs.ResNet.netOut act c L
        (Programs.ResNet.rState act dact dl c ηu ηW ηv s0 σv L T Ws t).2.1
        (Programs.ResNet.rState act dact dl c ηu ηW ηv s0 σv L T Ws t).1
        (Programs.ResNet.rState act dact dl c ηu ηW ηv s0 σv L T Ws t).2.2
      - Programs.GenX.momStar (Programs.ResNet.rMat L T) (Programs.ResNet.rTr L T) (Programs.ResNet.rSig s0 σv)
          (Programs.ResNet.rPhi act dact dl c ηu ηW ηv L T) (Programs.ResNet.rPsi act dact dl c ηu ηW ηv L T)
          (Programs.ResNet.tK L T) (Programs.ResNet.iO L T t)|}) Filter.atTop (nhds 0))) ∧
  (Programs.GenX.Lip Real.tanh ∧ Programs.GenX.Lip (fun y => 1 - Real.tanh y ^ 2) ∧
    (∃ B : ℝ, ∀ x, |1 - Real.tanh x ^ 2| ≤ B) ∧ Programs.GenX.Lip Programs.GenX.dlogistic)
""",
)

RESIDUAL_STEP_DEPTH_UNIFORM = Claim(
    name="residual_step_depth_uniform",
    used_by=("the depth claim of the engine's SGD rule for the no-norm residual stream: with the multiplier c0 L^-α and hidden learning rate η0 L^(2α-1), "
             "one SGD step moves the stream x_L by an amount bounded uniformly in L when α = 1 "
             "(tests/test_claims_residual_limit.py: the bound against the measured change)"),
    statement=(
        _TRAIN_NET + " Deterministic finite-width estimate plus its probability. Pointwise hypotheses (`Programs.ResNet.Bounds`): "
        "act(0) = 0, |act x − act y| ≤ A|x − y|, |act'| ≤ B_d, |ℓ'| ≤ B_ℓ (relu, tanh with the logistic loss). "
        "(1) For every weights with ‖W_l/√n‖ ≤ 8 for all l < L (`Stab.OpNormLe`) and any u, v, with S ≥ |c| L and Θ ≥ "
        "|c|²|η_W| L: the root-mean-square change of the stream after ONE executed SGD step satisfies "
        "nrm(x_L^1 − x_L^0) ≤ exp(8 S A + Θ D̄ A² X̄) (|η_u| D̄ + Θ D̄ A² X̄²), D̄ = exp(8 S B_d) B_ℓ nrm(v), X̄ = exp(8 S A) nrm(u): "
        "a bound independent of L and n except through nrm u, nrm v. The engine's rule gives |c|²|η_W| L = c0² η0 for EVERY "
        "α (the blocks' own updates add coherently: c² η_W L = c0² η0), and |c| L = c0 L^(1−α): S is bounded in L iff α = 1 (not formalised: only the bound is). "
        "So for α = 1 the change of the stream is uniformly bounded in depth; for α < 1 the bound grows like "
        "exp(8 c0 A L^(1−α)) (not formalised as a growth statement; the bound is what is proved): this worst-case (spectral) argument does NOT prove depth-uniformity for α ∈ [1/2, 1) — the "
        "engine's claim there rests on the propagated changes being incoherent, which is not covered. (2) The operator-norm "
        "event holds except with probability ≤ L (81 e^(-8))^n (`gaussian_matrix_operator_norm`, union bound over the L blocks "
        "of the program's matrices), which → 0 as n → ∞ at fixed L; it is < 1 iff n > ln L/(8 − ln 81) ≈ 0.28 ln L, so the one-step result holds with probability → 1 whenever the width exceeds a multiple of ln L, not only at fixed L; ms(u), ms(v) enter as the explicit nrm u, nrm v. "
        "(3) Witness: relu with the logistic loss meets the pointwise hypotheses (A = B_d = B_ℓ = 1; the derivative used is torch's relu'(0) = 0, i.e. the EXECUTED step, not a loss gradient: `residual_sgd_gradients` excludes relu; the tanh/logistic derivative pairing is not witnessed in Lean for this claim), and along the ray "
        "c = c0 L^(-α), η_W = η0 L^(2α−1) one has c² η_W L = c0² η0 for all L ≥ 1 and α, and |c| L = c0 at α = 1. "
        "This is a statement about ONE step from random init (not T steps) and about the network, not the engine's rules."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
  (∀ (c ηu ηW ηv : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ),
    (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) → ∀ (S Θ : ℝ),
      ∀ (hd_depth_envelope : |c| * L ≤ S), ∀ (hd_depth_envelope : |c| * (|ηW| * |c|) * L ≤ Θ),
      Programs.ResNet.nrm (fun i => Programs.ResNet.netX act c
          (Programs.ResNet.netStep act dact dl c L ηu ηW ηv (u, W, v)).2.1
          (Programs.ResNet.netStep act dact dl c L ηu ηW ηv (u, W, v)).1 L i - Programs.ResNet.netX act c W u L i)
        ≤ Real.exp (8 * S * A + Θ * (Real.exp (8 * S * Bd) * (Bl * Programs.ResNet.nrm v)) * (A * A)
              * (Real.exp (8 * S * A) * Programs.ResNet.nrm u))
          * (|ηu| * (Real.exp (8 * S * Bd) * (Bl * Programs.ResNet.nrm v))
            + Θ * (Real.exp (8 * S * Bd) * (Bl * Programs.ResNet.nrm v)) * (A * A)
              * (Real.exp (8 * S * A) * Programs.ResNet.nrm u) * (Real.exp (8 * S * A) * Programs.ResNet.nrm u))) ∧
  (∀ (L n : ℕ), Programs.matsLaw (L + 3) n {Ws | ¬ ∀ l, l < L → Programs.Stab.OpNormLe
      (fun i j => Programs.ResNet.rW0 L Ws l i j / Real.sqrt n) 8} ≤ ENNReal.ofReal (L * (81 * Real.exp (-8)) ^ n)) ∧
  (∀ L : ℕ, Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {Ws | ¬ ∀ l, l < L → Programs.Stab.OpNormLe
      (fun i j => Programs.ResNet.rW0 L Ws l i j / Real.sqrt n) 8}) Filter.atTop (nhds 0)) ∧
  Programs.ResNet.Bounds Ops.relu (fun x => if 0 < x then (1 : ℝ) else 0) Programs.GenX.dlogistic 1 1 1 ∧
  (∀ (c0 η0 α : ℝ), 0 ≤ c0 → 0 ≤ η0 → ∀ {L : ℕ}, ∀ (hr_at_least_one_term : 1 ≤ L),
    |c0 * (L : ℝ) ^ (-α)| * (|η0 * (L : ℝ) ^ (2 * α - 1)| * |c0 * (L : ℝ) ^ (-α)|) * L = c0 ^ 2 * η0) ∧
  (∀ (c0 : ℝ), 0 ≤ c0 → ∀ {L : ℕ}, ∀ (hr_at_least_one_term : 1 ≤ L), |c0 * (L : ℝ) ^ (-(1 : ℝ))| * L = c0)
""",
)

RESIDUAL_STEP_ALPHA1_UNIFORM = Claim(
    name="residual_step_alpha1_uniform",
    used_by=("corollary of `residual_step_depth_uniform` at the engine's α = 1 rule for the no-norm residual stream "
             "(c = c0/L, η_W = η0 L, η_u = η0): the one-step change of the stream is bounded independently of the depth"),
    statement=(
        _TRAIN_NET + " Hypotheses: `Programs.ResNet.Bounds` (act(0) = 0, act A-Lipschitz, |act'| ≤ B_d, |ℓ'| ≤ B_ℓ); c0, η0 ≥ 0; "
        "any depth L ≥ 1; c = c0 L^-1, η_W = η0 L, η_u = η0, any η_v; weights with ‖W_l/√n‖ ≤ 8 for all l < L. Conclusion: "
        "nrm(x_L^1 − x_L^0) ≤ K, K = exp(8 c0 A + c0² η0 D̄ A² X̄)(η0 D̄ + c0² η0 D̄ A² X̄²), D̄ = exp(8 c0 B_d) B_ℓ nrm(v), "
        "X̄ = exp(8 c0 A) nrm(u): K depends on c0, η0, A, B_d, B_ℓ, nrm u, nrm v only, NOT on L or n. The event holds except "
        "with probability ≤ L (81 e^(-8))^n (`gaussian_matrix_operator_norm`, union bound), i.e. with probability ≥ 1 − L (81 e^(-8))^n, "
        "which is positive iff n > ln L/(8 − ln 81) ≈ 0.28 ln L: the bound is depth-uniform for width ≳ ln L, not only at fixed "
        "L. A worst-case (spectral) bound for ONE step; α < 1 is not covered (see `residual_step_depth_uniform`)."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
  (∀ (c0 η0 ηv : ℝ), 0 ≤ c0 → 0 ≤ η0 → ∀ {L : ℕ}, ∀ (hr_at_least_one_term : 1 ≤ L),
    ∀ {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ),
    (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) →
    Programs.ResNet.nrm (fun i => Programs.ResNet.netX act (c0 * (L : ℝ) ^ (-(1 : ℝ)))
        (Programs.ResNet.netStep act dact dl (c0 * (L : ℝ) ^ (-(1 : ℝ))) L η0 (η0 * L) ηv (u, W, v)).2.1
        (Programs.ResNet.netStep act dact dl (c0 * (L : ℝ) ^ (-(1 : ℝ))) L η0 (η0 * L) ηv (u, W, v)).1 L i
          - Programs.ResNet.netX act (c0 * (L : ℝ) ^ (-(1 : ℝ))) W u L i)
      ≤ Real.exp (8 * c0 * A + c0 ^ 2 * η0 * (Real.exp (8 * c0 * Bd) * (Bl * Programs.ResNet.nrm v)) * (A * A)
            * (Real.exp (8 * c0 * A) * Programs.ResNet.nrm u))
        * (η0 * (Real.exp (8 * c0 * Bd) * (Bl * Programs.ResNet.nrm v))
          + c0 ^ 2 * η0 * (Real.exp (8 * c0 * Bd) * (Bl * Programs.ResNet.nrm v)) * (A * A)
            * (Real.exp (8 * c0 * A) * Programs.ResNet.nrm u) * (Real.exp (8 * c0 * A) * Programs.ResNet.nrm u))) ∧
  ∀ (L n : ℕ), Programs.matsLaw (L + 3) n {Ws | ¬ ∀ l, l < L → Programs.Stab.OpNormLe
      (fun i j => Programs.ResNet.rW0 L Ws l i j / Real.sqrt n) 8} ≤ ENNReal.ofReal (L * (81 * Real.exp (-8)) ^ n)
""",
)

CLAIMS: tuple[Claim, ...] = (RESIDUAL_INIT_LIMIT, RESIDUAL_INIT_DEPTH, RESIDUAL_T_STEPS_EXECUTED, RESIDUAL_SGD_GRADIENTS,
                             RESIDUAL_T_STEPS_LIMIT, RESIDUAL_STEP_DEPTH_UNIFORM, RESIDUAL_STEP_ALPHA1_UNIFORM)
