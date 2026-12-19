"""Pre-norm residual blocks (norm -> branch -> residual add, L blocks) as Tensor Programs: limits at init and in training, depth bounds.

Lean: statements generated into `formal/TensorEngine/Generated/PreNormLimit.lean`; proofs in
`formal/TensorEngine/Proofs/PreNormLimit.lean` (lemmas under `formal/TensorEngine/Proofs/PreNormLimit/`, namespace
`TensorEngine.Programs.PreNorm`). Formalization round 5.

The network is the engine's pre-norm residual stream: x_0 = u (the embedding of a fixed input, an initial G-var),
a_l = `Ops.rmsnormGain` ε (γ, ..., γ) x_l = γ x_l / sqrt(ms(x_l) + ε) (a norm with a FIXED scalar gain γ), x_(l+1) = x_l + c W_l
act(a_l)/sqrt(n) (`Ops.residualAdd` with factor c, executed `Ops.linear`), readout f = <v, x_L>/n (no final norm), loss ℓ(f),
c = c0 L^-alpha (the engine's `factors["res"]` for an imposed depth exponent) and SGD with learning rate eta n on every
weight in the unit gauge: eta_W = eta0 L^(2 alpha - 1), eta_u = eta_v = eta0 (the engine's SGD rule for the pre-norm
stream with a non-trained gain is the no-norm one, tests/test_claims_prenorm_limit.py::test_engine_rules). Width n -> infinity
first at fixed depth L. Statements about depth are about the LIMIT's dependence on L (`prenorm_init_depth`) or about
finite-width bounds uniform in L on the operator-norm event (`prenorm_step_*`). Weights are Gaussian (a block std σw is
absorbed in c). The only moment instructions are scalar: the norm moment M(l,t) = ms(x_l^t), the Gram moments of the branch inputs
and of the backprop signals, the output, and the radial moment τ(l,t) = <w_l^t, x_l^t>_n of the norm's backward; the norm's
scale sc(M) = 1/sqrt(M + ε) enters the rows as a coefficient continuous in the moment (needs ε > 0 for the training
statements: the scale is Lipschitz; ε = 0 is covered only by the explicit recursion `prenorm_init_depth`).
"""
from __future__ import annotations

from .core import Claim, DEPTH_SUM, claim_exports

AREA = "PreNormLimit"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.PreNormLimit.Eps0",
                                 "TensorEngine.Proofs.PreNormLimit.StepIncoherent")
EXTRA_THEOREMS: tuple[str, ...] = ()

_NET = (
    "Network (`Programs.PreNorm`, width n, L blocks): the embedding vector u : n, blocks W_0, ..., W_(L-1) : n × n, "
    "readout v : n; forward as executed: x_0 = u, a_l = `PreNorm.nz` ε γ x_l = `Ops.rmsnormGain` ε (γ, ..., γ) x_l, x_(l+1) = "
    "`Ops.residualAdd` x_l (`Ops.linear` (1/√n) W_l (act a_l)) c (`netX`), f = `Ops.linear` (1/n) [v] x_L (`netOut`), loss ℓ(f). "
    "One SGD step with learning rate η n per weight group (η_u on u, η_W on every block, η_v on v; the gradient is the backprop "
    "recursion δ_L = ℓ'(f) v, δ_l = δ_(l+1) + `Ops.rmsnormGainVjp` ε γ (c act'(a_l) ⊙ `Ops.linearT` (1/√n) W_l δ_(l+1)) x_l "
    "(`netDk`, the executed norm backward), ∂L/∂u = δ_0/n, ∂L/∂W_l,ij = c δ_(l+1),i act(a_l,j)/(n√n), ∂L/∂v = ℓ'(f) x_L/n: "
    "the derivatives of ℓ ∘ f, `prenorm_sgd_gradients`; `netStep`). The gain γ is a fixed scalar (not trained) and there is "
    "no final norm before the readout. Gauge: the μP unit gauge of the MLP programs (u, v and the blocks have iid N(0, 1) entries, "
    "the 1/√n multiplier is fused into `Ops.linear`, learning rate η n); the engine's SGD rule for the imposed multiplier "
    "c = c0 L^-α is this network with η_W = η0 L^(2α−1), η_u = η_v = η0 (a torch run in the engine's own gauge, W' = W/√n and "
    "v' = v/n, is this run: tests/test_claims_prenorm_limit.py::test_engine_rules).")

PRENORM_INIT_DEPTH = Claim(
    name="prenorm_init_depth",
    used_by=("the depth exponent of the PRE-norm residual stream at the infinite-width limit (tests/test_claims_prenorm_limit.py): "
             "the stream's mean square grows LINEARLY in the number of blocks, bounded uniformly in L iff α ≥ ½ (compare "
             "`residual_init_depth`: the no-norm stream grows geometrically, exp(c0² L^(1−2α)))"),
    statement=(
        "The limit recursion of the pre-norm stream's mean square at initialisation (`Programs.PreNorm.preQ`): q_0 = s0², q_(l+1) = "
        "q_l + c² F_ε(q_l), F_ε(q) = E act(γ sqrt(q/(q+ε)) Z)² = `ResNet.Fsq` act (γ² q/(q+ε)) (`preFsq`; Lean's 0/0 = 0): if ms(x_l) → q_l, "
        "the branch input a_l = γ x_l/sqrt(ms(x_l) + ε) has mean square → γ² q_l/(q_l + ε), so the norm makes the branch "
        "input's scale γ (≤ γ for every ε ≥ 0) whatever the stream's scale is. That the executed stream converges to N(0, q_l) "
        "with this recursion is `prenorm_init_limit` (ε > 0); the statements here are about the deterministic recursion. "
        "(1) Definition: preQ 0 = s0², preQ (l+1) = preQ l + c² Fsq act (γ² preQ l/(preQ l + ε)). (2) Sandwich: if "
        "C' q ≤ Fsq act q ≤ C q for q ≥ 0 (0 ≤ C'; relu: C = C' = 1/2, `fsq_relu_bounds`), ε ≥ 0, c = c0 L^-α, any real α, "
        "then s0² + l (L^-α)² c0² C' γ² s0²/(s0² + ε) ≤ q_l ≤ s0² + l (L^-α)² c0² C γ²: the growth is ADDITIVE in l (the "
        "branch's scale is bounded by γ), not exponential. (3) α ≥ ½: q_l ≤ s0² + c0² C γ² for every L and l ≤ L: bounded "
        "uniformly in depth. (4) α < ½, s0 ≠ 0, c0 ≠ 0, γ ≠ 0, C' > 0: for every bound B there is L0 with q_L > B for all L ≥ L0: "
        "the limit stream diverges with depth (as L^(1−2α)). (5) ε = 0, s0 ≠ 0: q_l = s0² + l c² Fsq act (γ²) EXACTLY, so "
        "at α = ½ (c = c0 L^(-1/2)) q_L = s0² + c0² Fsq act (γ²) for every depth L ≥ 1; relu: q_l = s0² + l c² γ²/2. "
        "All are statements about the limit recursion, i.e. about the n → ∞ limit at fixed L as a function of L, given "
        "`prenorm_init_limit`. The depth threshold α = ½ is the same as for the no-norm stream, but the pre-norm stream "
        "never grows geometrically; the 1/sqrt(q) Jacobian of the norm is not part of the init statements (it enters the "
        "backward pass, `prenorm_step_depth_uniform`)."),
    terms=(),
    lean_identity="""
(∀ (act : ℝ → ℝ) (ε γ s0 c : ℝ), Programs.PreNorm.preQ act ε γ s0 c 0 = s0 ^ 2 ∧
    ∀ l : ℕ, Programs.PreNorm.preQ act ε γ s0 c (l + 1) = Programs.PreNorm.preQ act ε γ s0 c l
      + c ^ 2 * Programs.ResNet.Fsq act (γ ^ 2 * (Programs.PreNorm.preQ act ε γ s0 c l
        / (Programs.PreNorm.preQ act ε γ s0 c l + ε)))) ∧
  (∀ (act : ℝ → ℝ) (ε γ s0 C' C : ℝ), ∀ (hf_norm_epsilon : 0 ≤ ε), (∀ q : ℝ, 0 ≤ q → C' * q ≤ Programs.ResNet.Fsq act q) →
    (∀ q : ℝ, 0 ≤ q → Programs.ResNet.Fsq act q ≤ C * q) → 0 ≤ C' → ∀ (c0 α : ℝ) {L : ℕ},
      ∀ (hr_at_least_one_term : 1 ≤ L), ∀ {l : ℕ}, ∀ (hd_layer_index : l ≤ L),
      (s0 ^ 2 + l * ((L : ℝ) ^ (-α)) ^ 2 * (c0 ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε))))
          ≤ Programs.PreNorm.preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) l ∧
        Programs.PreNorm.preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) l
          ≤ s0 ^ 2 + l * ((L : ℝ) ^ (-α)) ^ 2 * (c0 ^ 2 * (C * γ ^ 2))) ∧
      (1 / 2 ≤ α → Programs.PreNorm.preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) l ≤ s0 ^ 2 + c0 ^ 2 * (C * γ ^ 2))) ∧
  (∀ (act : ℝ → ℝ) (ε γ s0 c0 α C' : ℝ), ∀ (hf_norm_epsilon : 0 ≤ ε), s0 ≠ 0 → c0 ≠ 0 → γ ≠ 0 → 0 < C' →
    (∀ q : ℝ, 0 ≤ q → C' * q ≤ Programs.ResNet.Fsq act q) → α < 1 / 2 → ∀ B : ℝ, ∃ L0 : ℕ, ∀ L : ℕ, L0 ≤ L → 1 ≤ L →
      B < Programs.PreNorm.preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) L) ∧
  (∀ (act : ℝ → ℝ) (γ s0 c : ℝ), s0 ≠ 0 → ∀ l : ℕ,
    Programs.PreNorm.preQ act 0 γ s0 c l = s0 ^ 2 + l * c ^ 2 * Programs.ResNet.Fsq act (γ ^ 2)) ∧
  (∀ (act : ℝ → ℝ) (γ s0 : ℝ), s0 ≠ 0 → ∀ (c0 : ℝ) {L : ℕ}, ∀ (hr_at_least_one_term : 1 ≤ L),
    Programs.PreNorm.preQ act 0 γ s0 (c0 * (L : ℝ) ^ (-(1 / 2 : ℝ))) L
      = s0 ^ 2 + c0 ^ 2 * Programs.ResNet.Fsq act (γ ^ 2)) ∧
  (∀ (γ s0 c : ℝ), s0 ≠ 0 → ∀ l : ℕ, Programs.PreNorm.preQ Ops.relu 0 γ s0 c l = s0 ^ 2 + l * c ^ 2 * γ ^ 2 / 2) ∧
  (∀ q : ℝ,
    ∀ (hd_variance_domain : 0 ≤ q), 1 / 2 * q ≤ Programs.ResNet.Fsq Ops.relu q ∧ Programs.ResNet.Fsq Ops.relu q ≤ 1 / 2 * q)
""",
)

_ZERO = "(fun _ => (0 : ℝ))"
_INIT_STATE = (f"(Programs.PreNorm.rState act {_ZERO} {_ZERO} (Programs.NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0)")
_INIT_NET = (f"Programs.PreNorm.netX act ε γ c {_INIT_STATE}.2.1 {_INIT_STATE}.1")

PRENORM_INIT_LIMIT = Claim(
    name="prenorm_init_limit",
    used_by=("validation of the engine's norm rule `rms_norm_output` and of the pre-norm depth recursion at the infinite-width "
             "limit (tests/test_claims_prenorm_limit.py::test_init_stream_follows_the_limit_recursion): the executed pre-norm "
             "stream's coordinates converge to N(0, q_l) with the explicit recursion of `prenorm_init_depth`"),
    statement=(
        _NET + " At INITIALISATION: the T = 0 training program (`Programs.PreNorm.rPhi`, `rPsi`, ... of `prenorm_t_steps_executed` with "
        "T = 0, all learning rates 0 and act' = ℓ' = 0, which do not enter the forward stream; the master theorem needs them Lipschitz), "
        "sc = `NormNet.sN` ε, started from the program's Gaussian arrays: u = g^0 (iid N(0, s0²) coordinates: the embedding U x of a "
        "fixed input encoded as an initial G-var), W_l = matrix l (iid N(0, 1) entries). Hypotheses: ε > 0, act Lipschitz "
        "(`Programs.GenX.Lip`); every L, c, γ, s0, σv. (1) EXACT, at every width and weight value: the executed stream x_l (l ≤ L) is "
        "the program's G-var combination `x0Row`: x_l = g_0 + c Σ_(j<l) g_(iF j 0) (u plus c times the G-vars W_j z_j/√n of the "
        "forward uses of the blocks; no moment enters at step 0; `val_x0`, `rState_exec`). (2) Let q_0 = s0², q_(l+1) = q_l + c² "
        "Fsq act (γ² q_l/(q_l + ε)) (`preQ`, `prenorm_init_depth`). For every l ≤ L, every degree-1 pseudo-Lipschitz f (`ResNet.PL1 f Lf 1`: "
        "|f x − f y| ≤ Lf (1 + |x| + |y|)|x − y|; f = z² gives the mean square, every Lipschitz f is included) and ζ > 0: "
        "P(|(1/n) Σ_i f(x_l,i) − E f(√q_l Z)| ≥ ζ) → 0 as n → ∞ (Z ~ N(0, 1)): the stream's coordinates are N(0, q_l) in the limit with "
        "the explicit recursion. (3) For l < L (the norm's input) ms(x_l) → q_l in probability. Proof: the master theorem for the program "
        "(`preT_limit`, applied to f ∘ `x0Row`, pseudo-Lipschitz of degree 1: `pl_x0Row`) gives the limit under the row map `zG`; at step 0 "
        "every instruction that enters `x0Row` is the FIRST use of its matrix (`first_use_iF`), so its coordinate of the row map is its "
        "pivot times its own standard Gaussian coordinate (`zG_first_use`), pivot² = the limit Gram entry E[act(γ sc(M*) x_j)²] with "
        "x_j a combination of earlier DISTINCT coordinates (hence N(0, q_j)) and sc(M*) = 1/sqrt(q_j + ε), i.e. `preFsq`; induction over the "
        "depth gives M*(l,0) = q_l (`momStar_iM_preQ`) and the law of the stream (`x0Row_law`, `Stab.map_sum_gaussian`). The Gaussian "
        "weights are the stated hypothesis (not an approximation); the limit is in probability, with no rate, at FIXED depth (the "
        "recursion's dependence on L is `prenorm_init_depth`); σw is absorbed in c. The test functions have degree 1 only (the GenX "
        "master theorem); the plain NETSOR program of `residual_init_limit` handles every degree but has no moment instructions. The "
        "limit moment at the readout slot l = L is the output moment (0), the stream's law at l = L is still given by (2). "
        "Not covered: ε = 0 (the scale is not Lipschitz; the recursion `prenorm_init_depth` holds for ε ≥ 0 but its identification "
        "with the executed stream does not), a trained gain, a final norm, depth growing with the width."),
    terms=(),
    lean_identity=f"""
∀ (act : ℝ → ℝ) (c γ s0 σv ε : ℝ) (L : ℕ), 0 < ε → Programs.GenX.Lip act →
  (∀ (n : ℕ) (Ws : Programs.Idx (L + 3) n → ℝ) (l : ℕ), ∀ (hd_layer_index : l ≤ L), ∀ i,
    {_INIT_NET} l i = Programs.PreNorm.x0Row c L 0 l
      (Programs.PreNorm.rG act {_ZERO} {_ZERO} (Programs.NormNet.sN ε) c 0 0 0 γ s0 σv L 0 Ws i)) ∧
  (∀ (f : ℝ → ℝ) (Lf : ℝ), 0 ≤ Lf → Programs.ResNet.PL1 f Lf 1 → ∀ l : ℕ, ∀ (hd_layer_index : l ≤ L), ∀ ζ : ℝ,
    ∀ (hd_positive_tolerance : 0 < ζ),
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {{Ws | ζ ≤ |(∑ i, f ({_INIT_NET} l i)) / n
        - Limits.gaussAvg f (Programs.PreNorm.preQ act ε γ s0 c l).toNNReal|}}) Filter.atTop (nhds 0)) ∧
  (∀ l : ℕ, ∀ (hd_layer_index : l < L), ∀ ζ : ℝ, ∀ (hd_positive_tolerance : 0 < ζ),
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {{Ws | ζ ≤ |Ops.meanSquare n ({_INIT_NET} l)
        - Programs.PreNorm.preQ act ε γ s0 c l|}}) Filter.atTop (nhds 0))
""",
)

PRENORM_T_STEPS_EXECUTED = Claim(
    name="prenorm_t_steps_executed",
    used_by=("makes `prenorm_t_steps_limit` a statement about T EXECUTED SGD steps of the pre-norm residual network "
             "(tests/test_claims_prenorm_limit.py: transcription of the row recursion `Programs.PreNorm.val`, finite width, "
             "against torch autograd)"),
    statement=(
        _NET + " The program (`Programs.PreNorm.rPhi`, `rPsi`, `rMat`, `rTr`, `rSig`, layout `Layout.lean`: instructions 0, 1 are "
        "u and v; then T + 1 steps, in each, for every block the norm moment M(l,t) = ms(x_l^t) (hosted before the use that reads "
        "it), the Gram moments P(l,r,t) = ⟨z_l^r, z_l^t⟩_n, z = act(γ sc(M) x), and the forward use of W_l on z_l^t (G-var "
        "W_l z_l^t/√n); the output moment f_t = ⟨v_t, x_L^t⟩_n; for every block downwards the Gram moments Q(l,r,t) = "
        "⟨δ_(l+1)^r, δ_(l+1)^t⟩_n, the transposed use of W_l on δ_(l+1)^t and the radial moment τ(l,t) = ⟨w_l^t, x_l^t⟩_n, "
        "w_l^t = c act'(a_l^t) ⊙ (the gradient arriving through W_l); matrix l is W_l, matrices L, L+1 give u, v, every other "
        "instruction uses one dummy matrix on the constant 1) is a `GenX` program: its inputs are the row recursion "
        "`Programs.PreNorm.val` of earlier G-vars and moments, with the norm's scale function sc = `NormNet.sN` ε "
        "(sN ε m = 1/sqrt(max m 0 + ε)) and the norm's Jacobian in the backward rows, δ_l = δ_(l+1) + γ sc(M)(w_l − x_l sc(M)² τ). "
        "Exact statement, every width n, every weight value (Ws = the program's arrays), NO hypothesis on act, act', ℓ', "
        "ε > 0: starting the executed network from the program's arrays (u = g^0, W_l = matrix l, v = g^1; `rState`), after t ≤ T "
        "executed SGD steps (1) the output is the program's moment f_t, (2) the stream x_l (l ≤ L) is `val` of the program's rows and "
        "moments at (t, l), (3) the readout weights are `val` at (t, L+1). Proof: induction over steps of an invariant on the weights "
        "(u = x_0^t, v = v_t, and each block acts on any vector as its initial value minus the sum of its own rank-one updates "
        "with the branch inputs z_l^s, forward and transposed, `rInv`); the executed norm output of x_l^t is γ sc(M(l,t)) x_l^t "
        "because the moment M(l,t) IS ms(x_l^t) (`rMo_M`, `nz_eq`, the scale hypothesis `ScaleOK` holds for sN ε), and the executed "
        "norm backward `Ops.rmsnormGainVjp` of the branch gradient is γ sc(M)(w − x sc(M)² τ) with τ the program's radial "
        "moment (`vjp_eq`, `rMo_A`); the G-var of a use is the executed `Ops.linear` / `Ops.linearT` of the INITIAL matrix on the "
        "input's rows (`rG_iF`, `rG_iB`: the program reads a prefix of the rows, `val_congr`, `zRow_congr`, `wRow_congr`). "
        "Not covered: the law of u, v in network form (the program's arrays are the weights by definition, as in the residual and "
        "MLP programs), a trained or per-coordinate gain, a final norm before the readout, ε = 0 (the scale 1/sqrt(M) is "
        "not Lipschitz at 0), batch size > 1."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (c ηu ηW ηv γ s0 σv ε : ℝ) (L T n : ℕ) (Ws : Programs.Idx (L + 3) n → ℝ) (t : ℕ), 0 < ε →
  ∀ (hd_step_index : t ≤ T),
  Programs.PreNorm.netOut act ε γ c L
      (Programs.PreNorm.rState act dact dl (Programs.NormNet.sN ε) ε c ηu ηW ηv γ s0 σv L T Ws t).2.1
      (Programs.PreNorm.rState act dact dl (Programs.NormNet.sN ε) ε c ηu ηW ηv γ s0 σv L T Ws t).1
      (Programs.PreNorm.rState act dact dl (Programs.NormNet.sN ε) ε c ηu ηW ηv γ s0 σv L T Ws t).2.2
    = Programs.PreNorm.rMo act dact dl (Programs.NormNet.sN ε) c ηu ηW ηv γ s0 σv L T Ws (Programs.PreNorm.iO L T t) ∧
  (∀ l, ∀ (hd_layer_index : l ≤ L), ∀ i, Programs.PreNorm.netX act ε γ c
      (Programs.PreNorm.rState act dact dl (Programs.NormNet.sN ε) ε c ηu ηW ηv γ s0 σv L T Ws t).2.1
      (Programs.PreNorm.rState act dact dl (Programs.NormNet.sN ε) ε c ηu ηW ηv γ s0 σv L T Ws t).1 l i
    = Programs.PreNorm.val act dact dl (Programs.NormNet.sN ε) c ηu ηW ηv γ L T
        (Programs.PreNorm.rRw act dact dl (Programs.NormNet.sN ε) c ηu ηW ηv γ s0 σv L T Ws i)
        (Programs.PreNorm.rMo act dact dl (Programs.NormNet.sN ε) c ηu ηW ηv γ s0 σv L T Ws) t l) ∧
  (∀ i, (Programs.PreNorm.rState act dact dl (Programs.NormNet.sN ε) ε c ηu ηW ηv γ s0 σv L T Ws t).2.2 i
    = Programs.PreNorm.val act dact dl (Programs.NormNet.sN ε) c ηu ηW ηv γ L T
        (Programs.PreNorm.rRw act dact dl (Programs.NormNet.sN ε) c ηu ηW ηv γ s0 σv L T Ws i)
        (Programs.PreNorm.rMo act dact dl (Programs.NormNet.sN ε) c ηu ηW ηv γ s0 σv L T Ws) t (L + 1))
""",
)

PRENORM_SGD_GRADIENTS = Claim(
    name="prenorm_sgd_gradients",
    used_by=("`prenorm_t_steps_executed` / `prenorm_t_steps_limit`: the executed SGD step uses the backprop recursion through the "
             "executed norm backward; this says it is the gradient of the loss, so the program is training the loss ℓ(f)"),
    statement=(
        "The executed pre-norm network of `prenorm_t_steps_executed` (`Programs.PreNorm.netX`, `netOut`). Hypotheses: act "
        "differentiable with derivative act' and ℓ differentiable with derivative ℓ' (for every point), ε > 0 (so ms(x) + ε > 0 "
        "and the norm is differentiable); no other regularity, any L, n, weights, any γ. Then the coordinate derivatives at 0 of "
        "t ↦ ℓ(f) with one weight entry shifted by t are the backprop formulas: ∂/∂u_i = δ_0,i/n (`gradU`), ∂/∂v_i = ℓ'(f) x_L,i/n "
        "(`gradV`), and for every block l < L, ∂/∂W_l,ij = c δ_(l+1),i act(a_l,j)/(n √n) (`gradW`), with δ the backprop signals "
        "(`netDk`: through `Ops.rmsnormGainVjp`, the executed norm backward). Proof: the loss as a function of the stream with k blocks "
        "remaining (`tailF`) has the derivative along every differentiable path given by `tailG` (induction over k; the block "
        "map's derivative along a path uses the derivative of the executed norm along a path, `NormNet.hasDerivAt_rmsGain_path`, "
        "and the symmetry of the norm's Jacobian, `nzD_adjoint`), and along the forward trajectory `tailG` is δ/n (`tailG_netX`); "
        "the weight derivatives are the chain rule along a one-entry line, the blocks before the shifted one and the tail after it "
        "being unchanged (`netX_congr`, `tailF_congr`). Deterministic, finite width; no probability."),
    terms=(),
    lean_identity="""
∀ (act dact dl ℓ : ℝ → ℝ), (∀ x, HasDerivAt act (dact x) x) → (∀ f, HasDerivAt ℓ (dl f) f) →
  ∀ (ε γ c : ℝ), 0 < ε → ∀ (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ),
    (∀ i : Fin n, HasDerivAt (fun t => ℓ (Programs.PreNorm.netOut act ε γ c L W (fun k => u k + if k = i then t else 0) v))
        (Programs.PreNorm.gradU act dact dl ε γ c L W u v i) 0) ∧
    (∀ i : Fin n, HasDerivAt (fun t => ℓ (Programs.PreNorm.netOut act ε γ c L W u (fun k => v k + if k = i then t else 0)))
        (Programs.PreNorm.gradV act dl ε γ c L W u v i) 0) ∧
    (∀ l, ∀ (hd_layer_index : l < L), ∀ i j : Fin n, HasDerivAt (fun t => ℓ (Programs.PreNorm.netOut act ε γ c L
          (fun l' k m => W l' k m + if l' = l ∧ k = i ∧ m = j then t else 0) u v))
        (Programs.PreNorm.gradW act dact dl ε γ c L W u v l i j) 0)
""",
)

# Lean fragments shared by the statements below (the program of the pre-norm network with the norm's scale sN ε)
_SC = "(Programs.NormNet.sN ε)"
_PHI = f"(Programs.PreNorm.rPhi act dact dl {_SC} c ηu ηW ηv γ L T)"
_PSI = f"(Programs.PreNorm.rPsi act dact dl {_SC} c ηu ηW ηv γ L T)"
_STATE = f"(Programs.PreNorm.rState act dact dl {_SC} ε c ηu ηW ηv γ s0 σv L T Ws t)"
_G = (f"(Programs.GenX.gvarsT (Programs.PreNorm.rMat L T) (Programs.PreNorm.rTr L T) (Programs.GenX.xM "
      f"(Programs.PreNorm.rSig s0 σv) {_PHI} {_PSI}) n (Programs.PreNorm.tK L T) Ws)")
_THETA = (f"(Programs.GenX.thetaStarG (Programs.PreNorm.rMat L T) (Programs.PreNorm.rTr L T) (Programs.PreNorm.rSig s0 σv) "
          f"{_PHI} {_PSI} (Programs.PreNorm.tK L T) (Programs.PreNorm.tK L T))")
_MOMSTAR = ("Programs.GenX.momStar (Programs.PreNorm.rMat L T) (Programs.PreNorm.rTr L T) (Programs.PreNorm.rSig s0 σv) "
            f"{_PHI} {_PSI} (Programs.PreNorm.tK L T)")
_MO = f"(Programs.PreNorm.rMo act dact dl {_SC} c ηu ηW ηv γ s0 σv L T Ws)"

PRENORM_T_STEPS_LIMIT = Claim(
    name="prenorm_t_steps_limit",
    used_by=("the training dynamics of the engine's pre-norm residual stream at the infinite-width limit (fixed depth L): every "
             "degree-1 average of the program's G-vars and every moment converge, and so do the executed network's output "
             "and the mean square of its stream (the norm's input) along T SGD steps "
             "(tests/test_claims_prenorm_limit.py: the finite-width program against torch autograd, the limits against "
             "executed runs at growing width)"),
    statement=(
        _NET + " The program of `prenorm_t_steps_executed`, with sc = `NormNet.sN` ε. Hypotheses: act, act' (`dact`) and ℓ' (`dl`) "
        "Lipschitz and act' bounded (tanh with the logistic loss; relu is excluded: act' is not Lipschitz), ε > 0 (the scale "
        "sN ε = 1/sqrt(max m 0 + ε) is Lipschitz, `NormNet.sN_lip`); NOT assumed: act injective or bounded, act' never 0, ℓ' never 0, "
        "any pivot / rank / nondegeneracy condition, any relation between the η's, any value of c, γ, L, T, s0, σv, ε. "
        "Then (1) every degree-1 pseudo-Lipschitz average (1/n) Σ_i f(g^0_i, ..., g^(K-1)_i) of the G-vars, K = `tK L T`, converges in "
        "probability to its Gaussian expectation under the limit row map `Programs.GenX.zG` (a pseudo-Lipschitz map of a standard "
        "Gaussian with the Ż coefficients; in general not jointly Gaussian), (2) every moment m_b (the norm moments M(l,t), the Gram moments, "
        "the outputs f_t, the radial moments τ(l,t)) converges in probability to `momStar`, (3) for every t ≤ T the executed output after "
        "t SGD steps converges in probability to the limit moment `momStar … (iO t)`, (4) for every t ≤ T and l < L the mean square of "
        "the executed stream x_l^t, the norm's input, converges to `momStar … (iM l t)` =: M*(l,t), and (5) the executed norm's output a_l^t has mean "
        "square EXACTLY γ² M/(M + ε) at every width (M the program's moment = ms(x_l^t)), hence → γ² M*/(M* + ε) ≤ γ²: the engine's "
        "`rms_norm_output` reading (output scale = the gain's, γ, up to the factor M*/(M* + ε) = 1 − O(ε/M*)) is exact in the limit "
        "for every block at every step. Width n → ∞ at FIXED depth L and fixed c, η's, γ (depth statements are about this limit's "
        "dependence on L, not a double limit). Proof: the program's inputs are mean-square stable at every moment vector "
        "(`msStab_val`, `msStab_rPhi`: induction over (step, slot) of `val`; the norm enters as the coefficient γ sc(M) / sc(M)² τ "
        "continuous in the moments, products with the bounded act'), its moment nonlinearity has stable averages "
        "(`avgStab_rPsi`), so the NETSOR⊤+ master theorem for stable programs (`netsorGenM_master_frozen`) applies "
        "(`preT_limit`); (3), (4) are (2) with `prenorm_t_steps_executed` (the output and the mean square are moments), (5) is the "
        "exact identity ms(a) = γ² sc(M)² ms(x) with sc(M)² = 1/(M + ε) (`preExec_norm_output_ms`). Gaussian weights, square blocks, "
        "no rate, no explicit limit value (the limit row map is the abstract TP4 one, explicit at step 0 in `prenorm_init_limit`). "
        "Witness: tanh and the logistic loss meet every hypothesis for every ε > 0 (`tanh_logistic_prenorm_regular`), for every L and T. "
        "Not covered: ε = 0, a trained gain, a final norm, Adam / Muon, depth growing with the width, the rate."),
    terms=(),
    lean_identity=f"""
(∀ (act dact dl : ℝ → ℝ) (B c ηu ηW ηv γ s0 σv ε : ℝ) (L T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact →
  (∀ x, |dact x| ≤ B) → Programs.GenX.Lip dl → 0 < ε →
  (∀ (f : (Fin (Programs.PreNorm.tK L T) → ℝ) → ℝ) (Lf : ℝ), Limits.PseudoLipschitz f Lf 1 → ∀ ζ : ℝ,
    ∀ (hd_positive_tolerance : 0 < ζ),
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {{Ws | ζ ≤ |(∑ i, f ({_G} i)) / n
        - ∫ ξ, f (Programs.GenX.zG (Programs.PreNorm.rMat L T) (Programs.PreNorm.rTr L T) (Programs.PreNorm.rSig s0 σv) {_PHI}
            (Programs.PreNorm.tK L T) {_THETA} ξ) ∂(Programs.stdPi (Programs.PreNorm.tK L T))|}})
      Filter.atTop (nhds 0)) ∧
  (∀ b (hd_moment_index : b ≤ Programs.PreNorm.tK L T), ∀ ζ : ℝ, ∀ (hd_positive_tolerance : 0 < ζ),
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {{Ws | ζ ≤ |Programs.GenX.momF {_PSI} {_G} b
        - {_MOMSTAR} b|}}) Filter.atTop (nhds 0)) ∧
  (∀ t (hd_step_index : t ≤ T), ∀ ζ : ℝ, ∀ (hd_positive_tolerance : 0 < ζ),
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {{Ws | ζ ≤ |Programs.PreNorm.netOut act ε γ c L {_STATE}.2.1 {_STATE}.1 {_STATE}.2.2
        - {_MOMSTAR} (Programs.PreNorm.iO L T t)|}}) Filter.atTop (nhds 0)) ∧
  (∀ t (hd_step_index : t ≤ T), ∀ l, ∀ (hd_layer_index : l < L), ∀ ζ : ℝ, ∀ (hd_positive_tolerance : 0 < ζ),
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {{Ws | ζ ≤ |Ops.meanSquare n
        (Programs.PreNorm.netX act ε γ c {_STATE}.2.1 {_STATE}.1 l)
        - {_MOMSTAR} (Programs.PreNorm.iM L T l t)|}}) Filter.atTop (nhds 0)) ∧
  (∀ (n : ℕ) (Ws : Programs.Idx (L + 3) n → ℝ), ∀ t (hd_step_index : t ≤ T), ∀ l, ∀ (hd_layer_index : l < L),
    Ops.meanSquare n (Programs.PreNorm.nz ε γ (Programs.PreNorm.netX act ε γ c {_STATE}.2.1 {_STATE}.1 l))
      = γ ^ 2 * ({_MO} (Programs.PreNorm.iM L T l t) / ({_MO} (Programs.PreNorm.iM L T l t) + ε)))) ∧
  (Programs.GenX.Lip Real.tanh ∧ Programs.GenX.Lip (fun y => 1 - Real.tanh y ^ 2) ∧
    (∃ B : ℝ, ∀ x, |1 - Real.tanh x ^ 2| ≤ B) ∧ Programs.GenX.Lip Programs.GenX.dlogistic ∧
    ∀ ε : ℝ, 0 < ε → Programs.GenX.Lip (Programs.NormNet.sN ε))
""",
)

_K = "(2 * |γ| / Real.sqrt ε)"
_NU = "Programs.ResNet.nrm"
_STEPD = ("(Programs.PreNorm.netStep act dact dl ε γ c L ηu ηW ηv (u, W, v))")
_CHANGE = (f"{_NU} (fun i => Programs.PreNorm.netX act ε γ c {_STEPD}.2.1 {_STEPD}.1 L i "
           f"- Programs.PreNorm.netX act ε γ c W u L i)")
_EVENT = ("{Ws | ¬ ∀ l, l < L → Programs.Stab.OpNormLe (fun i j => Programs.PreNorm.rW0 L Ws l i j / Real.sqrt n) 8}")

_STEP_TEXT = (
    "Deterministic finite-width estimate plus its probability. Pointwise hypotheses (`Programs.ResNet.Bounds`): act(0) = 0, "
    "|act x − act y| ≤ A|x − y|, |act'| ≤ B_d, |ℓ'| ≤ B_ℓ (relu, tanh with the logistic loss), and ε > 0. Notation: nrm = root mean "
    "square, K = 2|γ|/√ε. The norm bounds the branch input: nrm(a_l) ≤ |γ| for every stream (`nrm_nz_le`; nrm x ≤ sqrt(ms(x) + ε)), "
    "the norm is K-Lipschitz in nrm (`nrm_nz_sub_le`) and its executed backward map is K-bounded (`nrm_vjp_le`: the Jacobian "
    "γ sc (I − x xᵀ sc²/n) has norm ≤ γ/√ε, the 1/sqrt(q_l) of the engine's reading with q_l ≥ ε worst case). "
    "(1) For every weights with ‖W_l/√n‖ ≤ 8 for all l < L (`Stab.OpNormLe`) and any u, v, with S ≥ |c| L and Θ ≥ |c|²|η_W| L: the "
    "root-mean-square change of the stream after ONE executed SGD step satisfies nrm(x_L^1 − x_L^0) ≤ exp(8 S A K) "
    "(|η_u| + Θ A² γ²) exp(8 S B_d K) B_ℓ nrm(v): a bound independent of L, n, and even of nrm(u) (the branch's own update is bounded "
    "by nrm(z)² ≤ (A γ)²). The engine's rule gives |c|²|η_W| L = c0² η0 for EVERY α (the blocks' own updates add coherently: c² η_W L = "
    "c0² η0), and |c| L = c0 L^(1−α): S is bounded in L iff α = 1 (not formalised: only the bound is). So for α = 1 the change of the "
    "stream is uniformly bounded in depth; for α < 1 the bound grows like exp(8 c0 A K L^(1−α)): this worst-case (spectral) argument "
    "does NOT prove depth-uniformity for α ∈ [1/2, 1). What it would take (not proved): the propagated changes W_l(z_l^1 − z_l^0)/√n "
    "of different blocks must add in quadrature (orthogonality across blocks, engine finding 8: true for independently initialised "
    "blocks, measured coherence ≈ 1/L) and the norm's Jacobian (1/sqrt(q_l) ≤ 1/sqrt(s0²) at ε = 0) must act on the stream change "
    "with its typical, not worst-case, gain; both are statements about the trained network, not covered here. "
    "(2) The operator-norm event holds except with probability ≤ L (81 e^(-8))^n (`gaussian_matrix_operator_norm`, union bound over "
    "the L blocks of the program's matrices), which → 0 as n → ∞ at fixed L; it is < 1 iff n > ln L/(8 − ln 81) ≈ 0.28 ln L, so the "
    "one-step result holds with probability → 1 whenever the width exceeds a multiple of ln L, not only at fixed L (no growing-ray "
    "law is stated; the bounds hold for every L, n). "
    "(3) Witness: relu with the logistic loss meets the pointwise hypotheses (A = B_d = B_ℓ = 1; the derivative used is torch's "
    "relu'(0) = 0, the EXECUTED step), and along the ray c = c0 L^(-α), η_W = η0 L^(2α−1) one has c² η_W L = c0² η0 for all L ≥ 1 and "
    "α, and |c| L = c0 at α = 1. This is a statement about ONE step from random init (not T steps) and about the network, "
    "not the engine's rules.")

PRENORM_STEP_DEPTH_UNIFORM = Claim(
    name="prenorm_step_depth_uniform",
    used_by=("the depth claim of the engine's SGD rule for the pre-norm stream: with the multiplier c0 L^-α and hidden learning rate "
             "η0 L^(2α-1), one SGD step moves the stream x_L by an amount bounded uniformly in L when α = 1 "
             "(tests/test_claims_prenorm_limit.py: the bound against the measured change)"),
    statement=(_NET + " " + _STEP_TEXT),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
  (∀ (ε γ c ηu ηW ηv : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ), 0 < ε →
    (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) → ∀ (S Θ : ℝ),
      ∀ (hd_depth_envelope : |c| * L ≤ S), ∀ (hd_depth_envelope : |c| * (|ηW| * |c|) * L ≤ Θ),
      {_CHANGE} ≤ Real.exp (8 * S * A * {_K})
        * ((|ηu| + Θ * (A * A * γ ^ 2)) * (Real.exp (8 * S * Bd * {_K}) * (Bl * {_NU} v)))) ∧
  (∀ (L n : ℕ), Programs.matsLaw (L + 3) n {_EVENT} ≤ ENNReal.ofReal (L * (81 * Real.exp (-8)) ^ n)) ∧
  (∀ L : ℕ, Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {_EVENT}) Filter.atTop (nhds 0)) ∧
  Programs.ResNet.Bounds Ops.relu (fun x => if 0 < x then (1 : ℝ) else 0) Programs.GenX.dlogistic 1 1 1 ∧
  (∀ (c0 η0 α : ℝ), 0 ≤ c0 → 0 ≤ η0 → ∀ {{L : ℕ}}, ∀ (hr_at_least_one_term : 1 ≤ L),
    |c0 * (L : ℝ) ^ (-α)| * (|η0 * (L : ℝ) ^ (2 * α - 1)| * |c0 * (L : ℝ) ^ (-α)|) * L = c0 ^ 2 * η0) ∧
  (∀ (c0 : ℝ), 0 ≤ c0 → ∀ {{L : ℕ}}, ∀ (hr_at_least_one_term : 1 ≤ L), |c0 * (L : ℝ) ^ (-(1 : ℝ))| * L = c0)
""",
)

PRENORM_STEP_ALPHA1_UNIFORM = Claim(
    name="prenorm_step_alpha1_uniform",
    used_by=("corollary of `prenorm_step_depth_uniform` at the engine's α = 1 rule for the pre-norm stream "
             "(c = c0/L, η_W = η0 L, η_u = η0): the one-step change of the stream is bounded independently of the depth"),
    statement=(
        _NET + " Hypotheses: `Programs.ResNet.Bounds` (act(0) = 0, act A-Lipschitz, |act'| ≤ B_d, |ℓ'| ≤ B_ℓ); ε > 0; c0, η0 ≥ 0; any depth "
        "L ≥ 1; c = c0 L^-1, η_W = η0 L, η_u = η0, any η_v; weights with ‖W_l/√n‖ ≤ 8 for all l < L. Conclusion: nrm(x_L^1 − x_L^0) ≤ "
        "exp(8 c0 A K) (η0 + c0² η0 A² γ²) exp(8 c0 B_d K) B_ℓ nrm(v), K = 2|γ|/√ε: depends on c0, η0, A, B_d, B_ℓ, γ, ε, nrm v only, NOT on "
        "L, n or nrm u. The event holds except with probability ≤ L (81 e^(-8))^n (`gaussian_matrix_operator_norm`, union bound), "
        "positive iff n > ln L/(8 − ln 81) ≈ 0.28 ln L: the bound is depth-uniform for width ≳ ln L, not only at fixed L. A worst-case "
        "(spectral) bound for ONE step, with the 1/√ε worst case of the norm's Jacobian; α < 1 is not covered (see "
        "`prenorm_step_depth_uniform`)."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
  (∀ (ε γ c0 η0 ηv : ℝ), 0 < ε → 0 ≤ c0 → 0 ≤ η0 → ∀ {{L : ℕ}}, ∀ (hr_at_least_one_term : 1 ≤ L),
    ∀ {{n : ℕ}} (W : ℕ → Fin n → Fin n → ℝ)
    (u v : Fin n → ℝ), (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) →
    {_NU} (fun i => Programs.PreNorm.netX act ε γ (c0 * (L : ℝ) ^ (-(1 : ℝ)))
        (Programs.PreNorm.netStep act dact dl ε γ (c0 * (L : ℝ) ^ (-(1 : ℝ))) L η0 (η0 * L) ηv (u, W, v)).2.1
        (Programs.PreNorm.netStep act dact dl ε γ (c0 * (L : ℝ) ^ (-(1 : ℝ))) L η0 (η0 * L) ηv (u, W, v)).1 L i
          - Programs.PreNorm.netX act ε γ (c0 * (L : ℝ) ^ (-(1 : ℝ))) W u L i)
      ≤ Real.exp (8 * c0 * A * {_K})
        * ((η0 + c0 ^ 2 * η0 * (A * A * γ ^ 2)) * (Real.exp (8 * c0 * Bd * {_K}) * (Bl * {_NU} v)))) ∧
  ∀ (L n : ℕ), Programs.matsLaw (L + 3) n {_EVENT} ≤ ENNReal.ofReal (L * (81 * Real.exp (-8)) ^ n)
""",
)

_KR = "(2 * |γ| / ρ)"
_ZST = ("(Programs.PreNorm.rState act' (fun _ => (0 : ℝ)) (fun _ => (0 : ℝ)) (Programs.NormNet.sN ε) ε c 0 0 0 γ s0 σv L 0 Ws 0)")
_OPN = "∀ l, l < L → Programs.Stab.OpNormLe (fun i j => Programs.PreNorm.rW0 L Ws l i j / Real.sqrt n) 8"

_SCALED_TEXT = (
    "Same network, hypotheses and notation as `prenorm_step_depth_uniform`, but the norm's gain is read at the stream's OWN scale "
    "instead of the worst case 1/√ε (which, at the engine's default ε = 1e-12, puts K ≈ 2|γ| 10^6 inside an exponential: valid "
    "but useless). The norm's Jacobian at x has gain ≤ 2|γ|/r(x), r(x) = sqrt(ms(x) + ε) ≥ nrm(x), and only the BASE stream (the "
    "network before the step) needs a lower bound: if ρ > 0 and ρ ≤ nrm(x^0_l) for every l < L, then nrm(nz y − nz x^0_l) ≤ "
    "(2|γ|/ρ) nrm(y − x^0_l) for EVERY y, in particular for the stepped stream (`nrm_nz_sub_le_rho`: the divisor of y cancels against "
    "nrm y ≤ r(y), so y needs no lower bound), and the executed norm backward at x^0_l is (2|γ|/ρ)-bounded (`nrm_vjp_le_rho`). K = "
    "2|γ|/ρ is uniform in ε ≥ 0, ε = 0 included. (1) HYPOTHESIS FORM: for ε ≥ 0, ρ > 0, weights with ‖W_l/√n‖ ≤ 8 for l < L, "
    "ρ ≤ nrm(x^0_l) for all l < L, |c| L ≤ S, c²|η_W| L ≤ Θ: nrm(x_L^1 − x_L^0) ≤ exp(8 S A K)(|η_u| + Θ A² γ²) exp(8 S B_d K) B_ℓ nrm(v), "
    "K = 2|γ|/ρ (independent of L, n, nrm u and ε). (2) EMBEDDING FORM: the lower bound is derived from the embedding on the "
    "operator-norm event: the norm bounds the branch input, nrm(x_(l+1) − x_l) ≤ 8|c|A|γ| (`nrm_netX_ge`), so nrm(x^0_l) ≥ nrm(u) − 8 S A|γ| for "
    "l ≤ L (|c| L ≤ S) and the bound of (1) holds under the explicit condition ρ + 8 S A|γ| ≤ nrm(u) (the embedding's scale against the "
    "branch multiplier; S = c0 at α = 1, S = c0 L^(1−α) for the engine's multiplier c0 L^-α, so for α < 1 this condition needs the embedding scale "
    "to grow with L: use (1) there). (3) PROBABILITY: at the program's Gaussian arrays with act Lipschitz, ε > 0, for every L ≥ 1 and 0 ≤ m < "
    "|s0| the event {all ‖W_l/√n‖ ≤ 8 and nrm(u) ≥ m} has probability → 1 as n → ∞ (`scaled_event_tendsto`: ms(u) → s0², union with the "
    "operator-norm bound L(81e^-8)^n), and for every 0 ≤ ρ < |s0| and any depth L, c, γ the event {all ‖W_l/√n‖ ≤ 8 and "
    "nrm(x^0_l) ≥ ρ for ALL l < L} has probability → 1 (`base_scale_tendsto`: ms(x_l) → q_l ≥ s0², `preInit_ms_limit`, `sq_le_preQ`; fixed depth), "
    "so the hypotheses are not vacuous and ρ can be taken just below the embedding's scale |s0|: K ≈ 2|γ|/|s0|. NOT covered: depth-uniformity for "
    "α ∈ [1/2, 1) (S = c0 L^(1−α) still enters the exponential; see `prenorm_step_depth_uniform`), a lower bound ρ on the stepped stream "
    "(not needed), T > 1 steps, a deterministic guarantee that the stream keeps its scale along L at finite width without the stated condition.")

PRENORM_STEP_DEPTH_UNIFORM_SCALED = Claim(
    name="prenorm_step_depth_uniform_scaled",
    used_by=("the depth claim of the engine's SGD rule for the pre-norm stream at the engine's own eps (tests/test_claims_prenorm_limit.py: the "
             "bound against the measured change at eps = 1e-12, and against the worst-case bound of `prenorm_step_depth_uniform`)"),
    statement=(_NET + " " + _SCALED_TEXT),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
  (∀ (ε γ c ηu ηW ηv ρ : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ), ∀ (hf_norm_epsilon : 0 ≤ ε), 0 < ρ →
    (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) →
    (∀ l, l < L → ρ ≤ {_NU} (Programs.PreNorm.netX act ε γ c W u l)) → ∀ (S Θ : ℝ),
      ∀ (hd_depth_envelope : |c| * L ≤ S), ∀ (hd_depth_envelope : |c| * (|ηW| * |c|) * L ≤ Θ),
      {_CHANGE} ≤ Real.exp (8 * S * A * {_KR})
        * ((|ηu| + Θ * (A * A * γ ^ 2)) * (Real.exp (8 * S * Bd * {_KR}) * (Bl * {_NU} v)))) ∧
  (∀ (ε γ c ηu ηW ηv ρ : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ), ∀ (hf_norm_epsilon : 0 ≤ ε), 0 < ρ →
    (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) → ∀ (S Θ : ℝ),
      ∀ (hd_depth_envelope : |c| * L ≤ S),
        ∀ (hd_depth_envelope : |c| * (|ηW| * |c|) * L ≤ Θ), ρ + 8 * S * A * |γ| ≤ {_NU} u →
      {_CHANGE} ≤ Real.exp (8 * S * A * {_KR})
        * ((|ηu| + Θ * (A * A * γ ^ 2)) * (Real.exp (8 * S * Bd * {_KR}) * (Bl * {_NU} v)))) ∧
  (∀ (act' : ℝ → ℝ) (c γ s0 σv ε : ℝ) (L : ℕ), 0 < ε → Programs.GenX.Lip act' → ∀ (hr_at_least_one_term : 0 < L),
    ∀ m : ℝ, 0 ≤ m → m < |s0| →
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {{Ws | ¬ (({_OPN}) ∧ m ≤ {_NU} {_ZST}.1)}})
      Filter.atTop (nhds 0)) ∧
  (∀ (act' : ℝ → ℝ) (c γ s0 σv ε : ℝ) (L : ℕ), 0 < ε → Programs.GenX.Lip act' → ∀ ρ : ℝ, 0 ≤ ρ → ρ < |s0| →
    Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n {{Ws | ¬ (({_OPN}) ∧ ∀ l, l < L → ρ ≤ {_NU}
        (Programs.PreNorm.netX act' ε γ c {_ZST}.2.1 {_ZST}.1 l))}}) Filter.atTop (nhds 0))
""",
)

PRENORM_STEP_ALPHA1_UNIFORM_SCALED = Claim(
    name="prenorm_step_alpha1_uniform_scaled",
    used_by=("corollary of `prenorm_step_depth_uniform_scaled` at the engine's α = 1 rule for the pre-norm stream (c = c0/L, η_W = η0 L, "
             "η_u = η0) at the engine's own eps: the one-step change of the stream is bounded independently of the depth, with K = 2|γ|/ρ"),
    statement=(
        _NET + " Hypotheses: `Programs.ResNet.Bounds`; ε ≥ 0 (ε = 0 allowed); ρ > 0; c0, η0 ≥ 0; any depth L ≥ 1; c = c0 L^-1, η_W = η0 L, "
        "η_u = η0, any η_v; weights with ‖W_l/√n‖ ≤ 8 for all l < L; and the embedding condition ρ + 8 c0 A|γ| ≤ nrm(u). Conclusion: "
        "nrm(x_L^1 − x_L^0) ≤ exp(8 c0 A K)(η0 + c0² η0 A² γ²) exp(8 c0 B_d K) B_ℓ nrm(v), K = 2|γ|/ρ: depends on c0, η0, A, B_d, B_ℓ, γ, ρ and nrm v "
        "only, NOT on L, n, nrm u or ε. The embedding condition is the explicit comparison of the embedding's scale with the branch multiplier "
        "(the stream cannot lose more than 8 c0 A|γ| of its root mean square over the L blocks, because the norm bounds the branch input by "
        "A|γ| and |c| L = c0); it holds with probability → 1 whenever |s0| > ρ + 8 c0 A|γ| (`prenorm_step_depth_uniform_scaled` (3)). "
        "A worst-case (spectral) bound for ONE step; α < 1 is not covered (see `prenorm_step_depth_uniform`)."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
  ∀ (ε γ c0 η0 ηv ρ : ℝ), ∀ (hf_norm_epsilon : 0 ≤ ε), 0 < ρ → 0 ≤ c0 → 0 ≤ η0 → ∀ {{L : ℕ}},
    ∀ (hr_at_least_one_term : 1 ≤ L), ∀ {{n : ℕ}} (W : ℕ → Fin n → Fin n → ℝ)
    (u v : Fin n → ℝ), (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) →
    ρ + 8 * c0 * A * |γ| ≤ {_NU} u →
    {_NU} (fun i => Programs.PreNorm.netX act ε γ (c0 * (L : ℝ) ^ (-(1 : ℝ)))
        (Programs.PreNorm.netStep act dact dl ε γ (c0 * (L : ℝ) ^ (-(1 : ℝ))) L η0 (η0 * L) ηv (u, W, v)).2.1
        (Programs.PreNorm.netStep act dact dl ε γ (c0 * (L : ℝ) ^ (-(1 : ℝ))) L η0 (η0 * L) ηv (u, W, v)).1 L i
          - Programs.PreNorm.netX act ε γ (c0 * (L : ℝ) ^ (-(1 : ℝ))) W u L i)
      ≤ Real.exp (8 * c0 * A * {_KR})
        * ((η0 + c0 ^ 2 * η0 * (A * A * γ ^ 2)) * (Real.exp (8 * c0 * Bd * {_KR}) * (Bl * {_NU} v)))
""",
)

PRENORM_INIT_DEPTH_THETA = Claim(
    name="prenorm_init_depth_theta",
    used_by=("the forward depth exponent of the pre-norm stream for the imposed multiplier c0 L^-alpha, alpha in [1/2, 1] "
             "(CompleteP alpha = 1 and Complete(d)P alpha = 1/2 and everything between): the stream's mean-square INCREMENT "
             "over the whole depth is Theta(L^(1-2 alpha)), the stream itself Theta(1) "
             "(tests/test_claims_prenorm_depth.py: executed networks, the recursion with relu / tanh)"),
    statement=(
        "The limit recursion `prenorm_init_depth` at l = L, with explicit constants (the sandwich of `prenorm_init_depth` (2), "
        "using L (L^-alpha)^2 = L^(1-2 alpha)). (1) For every real alpha, every L >= 1, eps >= 0, when C' q <= Fsq act q <= C q on "
        "q >= 0 (0 <= C'): c0² C' γ² (s0²/(s0² + ε)) L^(1-2α) <= q_L − s0² <= c0² C γ² L^(1-2α): the increment of the stream's "
        "mean square over the whole depth is Theta(L^(1-2α)) with these constants (relu: C = C' = 1/2). (2) alpha = 1/2: the "
        "increment is Theta(1) INDEPENDENT of the depth (between c0² C' γ² s0²/(s0² + ε) and c0² C γ²): the stream's scale "
        "changes by a depth-independent amount (Complete(d)P's alpha = 1/2: the summed branch contributions are Theta(1) at "
        "init, a non-trivial signal), and `prenorm_init_depth` (3) gives q_l <= s0² + c0² C γ² for every l <= L. (3) alpha > 1/2: "
        "q_L → s0² as L → ∞ (the increment is at most c0² C γ² L^(1-2α) → 0 and q_L >= s0²): at alpha > 1/2 (CompleteP's "
        "alpha = 1 included) the stream keeps its embedding scale at init: the blocks' summed contribution vanishes with "
        "depth, which is why the blocks' updates, not their init, carry the signal there (`prenorm_depth_incoherence`). "
        "(4) relu, eps = 0, s0 ≠ 0: q_L − s0² = (c0² γ²/2) L^(1-2α) EXACTLY, every L, every alpha. These are statements about "
        "the n → ∞ limit recursion as a function of L (the executed stream converges to it at fixed L, `prenorm_init_limit`), "
        "not a double limit; the lower constant needs s0 ≠ 0, c0 ≠ 0, γ ≠ 0, C' > 0 to be positive. Not covered: the "
        "Euler-scheme limit L → ∞ at alpha = 1/2 (an ODE q' = c0² F(q)), a trained gain, a final norm."),
    terms=(),
    lean_identity="""
(∀ (act : ℝ → ℝ) (ε γ s0 C' C : ℝ), ∀ (hf_norm_epsilon : 0 ≤ ε), (∀ q : ℝ, 0 ≤ q → C' * q ≤ Programs.ResNet.Fsq act q) →
    (∀ q : ℝ, 0 ≤ q → Programs.ResNet.Fsq act q ≤ C * q) → 0 ≤ C' → ∀ (c0 α : ℝ) {L : ℕ}, ∀ (hr_at_least_one_term : 1 ≤ L),
      c0 ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε))) * (L : ℝ) ^ (1 - 2 * α)
          ≤ Programs.PreNorm.preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) L - s0 ^ 2 ∧
        Programs.PreNorm.preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) L - s0 ^ 2
          ≤ c0 ^ 2 * (C * γ ^ 2) * (L : ℝ) ^ (1 - 2 * α)) ∧
  (∀ (act : ℝ → ℝ) (ε γ s0 C' C : ℝ), ∀ (hf_norm_epsilon : 0 ≤ ε), (∀ q : ℝ, 0 ≤ q → C' * q ≤ Programs.ResNet.Fsq act q) →
    (∀ q : ℝ, 0 ≤ q → Programs.ResNet.Fsq act q ≤ C * q) → 0 ≤ C' → ∀ (c0 : ℝ) {L : ℕ}, ∀ (hr_at_least_one_term : 1 ≤ L),
      c0 ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε)))
          ≤ Programs.PreNorm.preQ act ε γ s0 (c0 * (L : ℝ) ^ (-(1 / 2 : ℝ))) L - s0 ^ 2 ∧
        Programs.PreNorm.preQ act ε γ s0 (c0 * (L : ℝ) ^ (-(1 / 2 : ℝ))) L - s0 ^ 2 ≤ c0 ^ 2 * (C * γ ^ 2)) ∧
  (∀ (act : ℝ → ℝ) (ε γ s0 C : ℝ), ∀ (hf_norm_epsilon : 0 ≤ ε), (∀ q : ℝ, 0 ≤ q → Programs.ResNet.Fsq act q ≤ C * q) →
    ∀ (c0 : ℝ) {α : ℝ}, 1 / 2 < α →
      Filter.Tendsto (fun L : ℕ => Programs.PreNorm.preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) L) Filter.atTop
        (nhds (s0 ^ 2))) ∧
  (∀ (γ s0 c0 α : ℝ), s0 ≠ 0 → ∀ {L : ℕ}, ∀ (hr_at_least_one_term : 1 ≤ L),
    Programs.PreNorm.preQ Ops.relu 0 γ s0 (c0 * (L : ℝ) ^ (-α)) L - s0 ^ 2
      = c0 ^ 2 * γ ^ 2 / 2 * (L : ℝ) ^ (1 - 2 * α))
""",
)

_EPS0_STATE = ("(Programs.PreNorm.rState act dact dl (Programs.NormNet.sD δ) 0 c ηu ηW ηv γ s0 σv L T Ws t)")
_MOMSD = "(Programs.PreNorm.momSD act dact dl c ηu ηW ηv γ s0 σv δ L T"
_EPS0_INIT = ("(Programs.PreNorm.rState act (fun _ : ℝ => (0 : ℝ)) (fun _ : ℝ => (0 : ℝ)) "
              "(Programs.NormNet.sD (s0 ^ 2 / 2)) 0 c 0 0 0 γ s0 σv L 0 Ws 0)")

PRENORM_T_STEPS_EPS0 = Claim(
    name="prenorm_t_steps_eps0",
    used_by=("the pre-norm stream's training limit at the engine's default eps = 1e-12 (`prenorm_t_steps_limit` needs eps > 0, "
             "the scale 1/sqrt(m) being non-Lipschitz at 0): executed eps = 0 networks "
             "(tests/test_claims_prenorm_depth.py::test_eps0_norm_output_exact_and_moments_stay_positive)"),
    statement=(
        _NET + " The norm has eps = 0 (`Ops.rmsnormGain 0`; Lean's 1/0 = 0 where a stream's mean square is 0), T executed "
        "SGD steps. Method (as `norm_mlp_init_eps0`): the program with the TRUNCATED scale s_δ(m) = 1/sqrt(max(m, δ)) "
        "(`NormNet.sD`, Lipschitz for δ > 0) has the limits of `prenorm_t_steps_limit` (`preT_limit` with sc = s_δ; limit moments "
        "`momSD`), and the executed eps = 0 network started from the program's arrays coincides with it on the event G = "
        "{ms(x_l^t) = the program's norm moment M(l,t) >= δ for every l < L, t <= T} (`GoodMom`: there s_δ(M) = 1/sqrt(M), the "
        "scale hypothesis `ScaleOK` and the divisor M + 0 > 0, `ScalePos`; the invariant of `prenorm_t_steps_executed` is "
        "generalised from ε > 0 to `ScalePos`, its only use of ε > 0). (1) Hypotheses: act, act', ℓ' Lipschitz, act' bounded, δ > 0, and "
        "HPOS: every LIMIT norm moment exceeds δ (δ < m*(iM l t) for all l < L, t <= T; a statement about the explicit limit "
        "object). Then P(G^c) → 0 (a finite union bound over the (t, l) coordinates, each converging to a limit above δ), "
        "(2) the executed output after t steps → the limit moment f*_t, (3) ms(x_l^t) → M*(l,t), (4) on G the executed norm's "
        "output has mean square EXACTLY γ² (no ε correction; the engine's `rms_norm_output`). (5) HPOS holds at t = 0 "
        "(initialisation): for s0 ≠ 0 and δ = s0²/2 (T = 0, act Lipschitz) the limit norm moment is q_l = `preQ` act 0 γ s0 c l >= "
        "s0² > δ (`momStar_iM_preQ` with sc = s_δ, `ScaleLim` from q_l >= s0²), so the executed eps = 0 stream's mean square "
        "converges to q_l = s0² + l c² Fsq act (γ²): `prenorm_init_limit` (3) at ε = 0. NOT covered, and not derivable by "
        "theory alone: HPOS for t >= 1 (training could in principle drive a limit norm moment to 0; the statement reports the "
        "limit moments and asks they be positive, rather than filling in a lower bound), the degree-1 average convergence "
        "(1) of `prenorm_init_limit` at ε = 0, a trained gain, a final norm, Adam / Muon."),
    terms=(),
    lean_identity=f"""
(∀ (act dact dl : ℝ → ℝ) (B c ηu ηW ηv γ s0 σv δ : ℝ) (L T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact →
  (∀ x, |dact x| ≤ B) → Programs.GenX.Lip dl → 0 < δ →
  (∀ t ≤ T, ∀ l < L, δ < {_MOMSD} (Programs.PreNorm.iM L T l t))) →
  (∀ t (hd_step_index : t ≤ T), Programs.CvP (fun n => Programs.matsLaw (L + 3) n)
      (fun n Ws => Programs.PreNorm.netOut act 0 γ c L {_EPS0_STATE}.2.1 {_EPS0_STATE}.1 {_EPS0_STATE}.2.2)
      {_MOMSD} (Programs.PreNorm.iO L T t))) ∧
  (∀ t (hd_step_index : t ≤ T), ∀ l (hd_layer_index : l < L), Programs.CvP (fun n => Programs.matsLaw (L + 3) n)
      (fun n Ws => Ops.meanSquare n (Programs.PreNorm.netX act 0 γ c {_EPS0_STATE}.2.1 {_EPS0_STATE}.1 l))
      {_MOMSD} (Programs.PreNorm.iM L T l t))) ∧
  Filter.Tendsto (fun n => Programs.matsLaw (L + 3) n
      {{Ws | ¬ Programs.PreNorm.GoodMom act dact dl c ηu ηW ηv γ s0 σv δ L T Ws}}) Filter.atTop (nhds 0)) ∧
  (∀ (act dact dl : ℝ → ℝ) (c ηu ηW ηv γ s0 σv δ : ℝ) (L T : ℕ), 0 < δ → ∀ (n : ℕ) (Ws : Programs.Idx (L + 3) n → ℝ),
    ∀ (hd_truncation_event : Programs.PreNorm.GoodMom act dact dl c ηu ηW ηv γ s0 σv δ L T Ws),
      ∀ t (hd_step_index : t ≤ T), ∀ l (hd_layer_index : l < L),
      Ops.meanSquare n (Programs.PreNorm.nz 0 γ (Programs.PreNorm.netX act 0 γ c {_EPS0_STATE}.2.1 {_EPS0_STATE}.1 l))
        = γ ^ 2) ∧
  (∀ (act : ℝ → ℝ) (c γ s0 σv : ℝ) (L : ℕ), Programs.GenX.Lip act → s0 ≠ 0 → ∀ l (hd_layer_index : l < L),
    Programs.CvP (fun n => Programs.matsLaw (L + 3) n)
      (fun n Ws => Ops.meanSquare n (Programs.PreNorm.netX act 0 γ c {_EPS0_INIT}.2.1 {_EPS0_INIT}.1 l))
      (Programs.PreNorm.preQ act 0 γ s0 c l))
""",
)

_INC_P = ("(fun i => ∑ l ∈ Finset.range j, Programs.PreNorm.propBlk act dact dl ε γ c ηu ηW ηv L W u v l i)")
_INC_SUM = "∑ l ∈ Finset.range j, Programs.ResNet.nrm (Programs.PreNorm.propBlk act dact dl ε γ c ηu ηW ηv L W u v l) ^ 2"
_INC_DLT = "Programs.PreNorm.dlt act dact dl ε γ c ηu ηW ηv L W u v L"
_INC_HYP = f"""(∀ j, j ≤ L → Programs.ResNet.nrm {_INC_P} ^ 2 ≤ κ * {_INC_SUM})"""
_BACK = "(∀ k, k ≤ L → Programs.ResNet.nrm (Programs.PreNorm.netDk act dact dl ε γ c L W u v k) ≤ D)"

PRENORM_DEPTH_INCOHERENCE = Claim(
    name="prenorm_depth_incoherence",
    conditional_on=(DEPTH_SUM,),
    used_by=("the depth claim of the engine's SGD rule for the pre-norm stream at alpha in [1/2, 1): what makes one step's "
             "stream change depth-uniform. The CompleteP (alpha = 1) vs Complete(d)P (alpha = 1/2) difference on the limit "
             "side (tests/test_claims_prenorm_depth.py::test_incoherence_bound_holds_and_kappa_is_order_one, "
             "experiments/prenorm_depth_alpha.py)"),
    statement=(
        _NET + " ONE SGD step at finite width. The stream's change Δ_j = x_j¹ − x_j⁰ obeys EXACTLY (`delta_eq`) Δ_j = Δ_0 + c "
        "Σ_(l<j) P_l + Σ_(l<j) own_l, with the PROPAGATED parts P_l = W_l (z¹_l − z⁰_l)/√n (`propBlk`: the init matrix acting on "
        "the changed branch input) and the blocks' OWN updates own_l = −c (η_W c <z⁰_l, z¹_l>_n) δ_(l+1) (`ownBlk`). Hypotheses "
        "(`oneStep_incoherent`): Bounds on act, act', ℓ' (act(0) = 0, A-Lipschitz, |act'| <= B_d, |ℓ'| <= B_ℓ), ε > 0, K = "
        "2|γ|/√ε, blocks with ‖W_l/√n‖ <= 8, (BACK) a bound D of the backward signals, nrm δ_k <= D for k <= L, and (INC_κ) the "
        "INCOHERENCE of the propagated changes: ‖Σ_(l<j) P_l‖² <= κ Σ_(l<j) ‖P_l‖² for j <= L (κ = 1: pairwise orthogonal; κ = "
        "L: coherent). Conclusion: ‖x_L¹ − x_L⁰‖² <= 2 (|η_u| D + L κ_own)² exp(L · 128 c² κ A² K²), κ_own = |c| (|η_W||c|) A² γ² D. "
        "So the change is bounded in the depth iff κ c² L = O(1) (and D = O(1)). (1) κ = L ALWAYS holds (`hinc_trivial`, "
        "Cauchy–Schwarz); (2) the engine's ray c = c0 L^-α, η_W = η0 L^(2α−1), η_u = η0 with κ <= κ0 L^(2α−1): ‖x_L¹ − x_L⁰‖² <= 2 D² "
        "(η0 + c0² η0 A² γ²)² exp(128 κ0 c0² A² K²), independent of L and n (`oneStep_incoherent_ray`: c² L = c0² L^(1−2α), "
        "|c|(|η_W||c|) L = c0² η0 for EVERY α); (3) alpha = 1: κ = L, κ0 = 1: NO hypothesis on the propagated changes (this is "
        "CompleteP: the blocks' own updates add coherently (c² η_W L = c0² η0) and the propagated part is bounded whatever its "
        "coherence, because c² L² = c0²) (`oneStep_incoherent_alpha1`). WHAT alpha = 1/2 NEEDS (Complete(d)P): κ <= κ0, i.e. "
        "the propagated changes of different blocks are orthogonal up to a constant; for alpha in (1/2, 1) the allowed "
        "coherence grows like κ0 L^(2α−1), interpolating between the two. This is a hypothesis on the network, exactly the "
        "limit-side twin of HDEPTH in `prenorm_adam_trained_alpha_half`: NOT derived here for SGD (the step's own dependence "
        "on W through the backward pass is what an incoherence proof must control). Also not derived: the uniform bound D of "
        "the backward signals for alpha < 1 (the worst-case bound `nrm_netDk_le` is exp(8 |c| L B_d K) B_ℓ nrm v: uniform in "
        "depth only at alpha = 1). Numerics (experiments/prenorm_depth_alpha.py): the measured κ = ‖Σ P_l‖² / Σ ‖P_l‖² is 1.0-1.3 at "
        "every depth 4..64, every alpha in {1, 3/4, 1/2}, SGD and Adam, so the hypothesis holds with κ0 ≈ 1.3 on small trained "
        "networks."),
    terms=(),
    lean_identity=f"""
(∀ (act dact dl : ℝ → ℝ) (ε γ c ηu ηW ηv : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (j : ℕ) (i : Fin n),
    Programs.PreNorm.dlt act dact dl ε γ c ηu ηW ηv L W u v j i
      = Programs.PreNorm.dlt act dact dl ε γ c ηu ηW ηv L W u v 0 i
        + c * ∑ l ∈ Finset.range j, Programs.PreNorm.propBlk act dact dl ε γ c ηu ηW ηv L W u v l i
        + ∑ l ∈ Finset.range j, Programs.PreNorm.ownBlk act dact dl ε γ c ηu ηW ηv L W u v l i) ∧
  (∀ (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
    ∀ (ε γ c ηu ηW ηv D κ : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ), 0 < ε →
      (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) → 0 ≤ κ → {_BACK} →
      {_INC_HYP} →
      Programs.ResNet.nrm ({_INC_DLT.replace(" L W u v L", " L W u v L")}) ^ 2
        ≤ 2 * (|ηu| * D + L * (|c| * (|ηW| * |c|) * (A * A * γ ^ 2) * D)) ^ 2
          * Real.exp (L * (128 * c ^ 2 * κ * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2))) ∧
  (∀ (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
    ∀ (ε γ c ηu ηW ηv D κ κ0 c0 η0 α : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ), 0 < ε →
      (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) → 0 ≤ κ → 0 ≤ c0 → 0 ≤ η0 →
        ∀ (hr_at_least_one_term : 1 ≤ L),
      ∀ (hd_depth_multiplier : c = c0 * (L : ℝ) ^ (-α)), ∀ (hd_depth_rates : ηW = η0 * (L : ℝ) ^ (2 * α - 1)),
        ∀ (hd_depth_rates : ηu = η0), κ ≤ κ0 * (L : ℝ) ^ (2 * α - 1) →
      {_BACK} → {_INC_HYP} →
      Programs.ResNet.nrm ({_INC_DLT}) ^ 2
        ≤ 2 * (η0 * D + c0 ^ 2 * η0 * (A * A * γ ^ 2) * D) ^ 2
          * Real.exp (128 * (κ0 * c0 ^ 2) * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2)) ∧
  (∀ (act dact dl : ℝ → ℝ) (ε γ c ηu ηW ηv : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) (j : ℕ),
    ∀ (hd_layer_index : j ≤ L),
    Programs.ResNet.nrm {_INC_P} ^ 2 ≤ (L : ℝ) * {_INC_SUM}) ∧
  (∀ (act dact dl : ℝ → ℝ) (A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
    ∀ (ε γ c ηu ηW ηv D c0 η0 : ℝ) (L n : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ), 0 < ε →
      (∀ l, l < L → Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) 8) → 0 ≤ c0 → 0 ≤ η0 →
        ∀ (hr_at_least_one_term : 1 ≤ L),
      ∀ (hd_depth_multiplier : c = c0 * (L : ℝ) ^ (-(1 : ℝ))),
        ∀ (hd_depth_rates : ηW = η0 * (L : ℝ) ^ (2 * (1 : ℝ) - 1)), ∀ (hd_depth_rates : ηu = η0), {_BACK} →
      Programs.ResNet.nrm ({_INC_DLT}) ^ 2
        ≤ 2 * (η0 * D + c0 ^ 2 * η0 * (A * A * γ ^ 2) * D) ^ 2
          * Real.exp (128 * (1 * c0 ^ 2) * A ^ 2 * (2 * |γ| / Real.sqrt ε) ^ 2))
""",
)

CLAIMS: tuple[Claim, ...] = (PRENORM_INIT_DEPTH, PRENORM_INIT_LIMIT, PRENORM_T_STEPS_EXECUTED, PRENORM_SGD_GRADIENTS, PRENORM_T_STEPS_LIMIT,
                             PRENORM_STEP_DEPTH_UNIFORM, PRENORM_STEP_ALPHA1_UNIFORM,
                             PRENORM_STEP_DEPTH_UNIFORM_SCALED, PRENORM_STEP_ALPHA1_UNIFORM_SCALED,
                             PRENORM_INIT_DEPTH_THETA, PRENORM_T_STEPS_EPS0, PRENORM_DEPTH_INCOHERENCE)

__all__ = claim_exports(globals())
