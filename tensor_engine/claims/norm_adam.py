"""Infinite-width limit of T executed muP Adam steps of the RMS-normalised MLP with a trained gain, Tensor Programs IVb.

Lean: statements generated into `formal/TensorEngine/Generated/NormAdam.lean`; proofs in
`formal/TensorEngine/Proofs/NormAdam.lean` (lemmas under `formal/TensorEngine/Proofs/NormAdam/`). The network is
that of `norm_mlp_t_steps_limit` (claims/norm_limit.py) with its RMSNorm gain a per-coordinate parameter, trained by
the shipped Adam with the muP learning rates and epsilons of `adam_mlp_t_steps_limit` (claims/adam_limit.py) and, for
the gain, learning rate eta_G and epsilon eps_Adam/n; the proofs reuse the Adam template (`Programs.AdamMlp`).
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "NormAdam"
LEAN_IMPORTS = ("TensorEngine.Proofs.NormAdam.Grad",
                "TensorEngine.Proofs.NormAdam.Moments",
                "TensorEngine.Proofs.NormAdam.Observables",
                "TensorEngine.Proofs.NormAdam.Limit",
                "TensorEngine.Proofs.NormAdam.Rank")
EXTRA_THEOREMS: tuple[str, ...] = ()

P = "Programs.NormAdamExec"
_A = f"{P}.aA c T Ws"
_Z = f"{P}.aZ c T Ws"
_S = f"(Programs.NormAdam.run c ({P}.init c T Ws) t)"
_X0 = "Programs.NormAdam.x0"
_FG = f"({P}.Fstar c T) ({P}.Gstar c T)"
_US = f"({P}.uStar c T {_FG} ξ)"
_ZS = f"({P}.zStar c T {_FG} ξ)"


def _row(f: str, i: str, t: str = "t") -> str:
    return f"{P}.{f} c ({_A} {i}) ({_Z} {i}) {t}"


_PIVOTS = f"{P}.AllPivots c T {_FG}"

_LIMITS = f"""(∀ t : ℕ, t ≤ T → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw ({P}.K T + 1) n {{Ws | ε ≤ |Programs.NormAdam.outN c {_S}
      - ∫ ξ, {P}.vv c {_US} {_ZS} t * c.act ({P}.h2 c {_US} {_ZS} t) ∂(Programs.stdPi ({P}.K T))|}}) Filter.atTop (nhds 0)) ∧
  (∀ {{D : ℕ}} (sel : Fin D → Fin 6 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw ({P}.K T + 1) n {{Ws | ε ≤ |(∑ i, f fun d =>
        {P}.netQ c T Ws (sel d).1 (sel d).2 i) / n
      - ∫ ξ, f (fun d => {P}.trainQ c (sel d).1 (sel d).2 {_US} {_ZS}) ∂(Programs.stdPi ({P}.K T))|}})
      Filter.atTop (nhds 0))"""

_GAIN = "(∀ t : ℕ, t ≤ T → ∀ p : Fin t → ℝ, |c.ηG * Programs.AdamMlp.Uf c.adam t p| < |c.γ|)"

_NET = ("Network (`Programs.NormAdam`, configuration `Cfg` = (act, act', ℓ', η, β₁, β₂, ε_Adam, ε_norm, γ, η_G)): "
        "x ↦ f = ⟨v, act(W x1/√n)⟩_n with x1 = `Ops.rmsnormGain ε_norm g` of act(U x) (`NormAdam.x1N`, `h2N`, "
        "`outN`: readout multiplier 1/n, the engine's pre-norm placement), U : n × 2, W : n × n, v : n and the "
        "per-coordinate gain g : n (initial value γ) trained on x0 = (1, 0) by T steps of the shipped Adam with the "
        "μP learning rates and epsilons of `adam_mlp_t_steps_limit` (lr η, eps ε_Adam/n on U and v; lr η/√n, eps "
        "ε_Adam/(n√n) on W) and lr η_G, eps ε_Adam/n on g (`NormAdam.step`, `NormAdam.run`; η_G = 0 is a frozen gain), "
        "the gradients `NormAdam.gradU/W/V/G` being the coordinate derivatives of ℓ(f(x0)) through the executed norm "
        "backward `Ops.rmsnormGainVjp` when act' and ℓ' are the derivatives (`norm_mlp_adam_gradient_is_derivative`).")

_PROG = ("The executed program `NormAdamExec.Xexec` (`K T = 5T + 5` instructions; matrix 0 = W_0, used forward on "
         "x1_t at `fI t`, t ≤ T, and transposed on δh2_t at `bI t`, t < T; every other instruction has its own matrix "
         "with input 1 and hosts a moment) has per step t the events μ_t = (1/n) Σ_j act(h1_t,j)² (5t), the forward "
         "outer term yF_t,i = (1/n) Σ_j (Σ_(s<t) qW_ij(s)) x1_t,j (5t + 1), f_t = (1/n) Σ_l v_t,l act(h2_t,l) "
         "(5t + 2), the transposed outer term yB_t,j = (1/n) Σ_l (Σ_(s<t) qW_lj(s)) δh2_t,l (5t + 3) and the radial "
         "moment τ_t = (1/n) Σ_j g_t,j δx1_t,j act(h1_t,j) (5t + 4), with qW_ij(s) = adS((δh2_r,i x1_r,j)_(r≤s)) the "
         "Adam update of entry (i, j) of W; its row functions are x1_t = g_t act(h1_t) s(μ_t), s = `NormNet.sN ε_norm` "
         "(1/sqrt(max μ 0 + ε_norm), equal to the executed 1/sqrt(μ + ε_norm) at every μ ≥ 0), h2_t = g^(fI t) − η yF_t, "
         "δh2_t = ℓ'(f_t) v_t act'(h2_t), δx1_t = g^(bI t) − η yB_t, dA_t = g_t δx1_t s(μ_t) − act(h1_t) τ_t s(μ_t)³, "
         "h1_(t+1) = h1_t − η adS((act'(h1_r) dA_r)_(r≤t)) and the gain g_0 = γ, "
         "g_(t+1) = g_t − η_G adS((δx1_r act(h1_r) s(μ_r))_(r≤t)) (`NormAdamExec.gm`).")

_HYP = ("act, act', ℓ' Lipschitz, act and act' bounded, 0 < β₂ < 1, ε_Adam > 0, ε_norm > 0 (`NormAdamExec.Reg`)")

NORM_MLP_ADAM_T_STEPS_EXECUTED = Claim(
    name="norm_mlp_adam_t_steps_executed",
    used_by=("makes `norm_mlp_adam_t_steps_limit` a statement about T executed Adam steps of the normalised "
             "network with a trained gain, computed with `Ops.linear`, `Ops.linearT`, `Ops.rmsnormGain` and "
             "`Ops.rmsnormGainVjp`"),
    statement=("Exact, every width n, every weight value, no analytic hypothesis. " + _NET + " " + _PROG +
               " Every G-var of `Xexec` is the executed op on its input (`Ops.linear (1/√n)` of its matrix, "
               "`Ops.linearT` for the transposed uses, applied to phiRow: x1_t at `fI t`, δh2_t at `bI t`, 1 "
               "otherwise) and its events are the exact finite-n averages above. Starting from the program's arrays "
               "as weights (`NormAdamExec.init`: U = [g0, 0], W = W_0, v = g1, gain γ, Adam moments 0), after t ≤ T "
               "executed Adam steps (`run_identity`) the output on x0 is f_t, the first layer is h1_t, the RMS "
               "statistic ms(act(h1_t)) is the event μ_t, the gain is g_t, the executed RMSNorm output is x1_t, the "
               "second layer is h2_t, the readout weights are v_t and the backprop signal at h2 is δh2_t; for t < T the signal at x1 is δx1_t "
               "and the executed norm backward `Ops.rmsnormGainVjp` is dA_t; all are row functions of the program's "
               "rows and events. The event identities are stated for the steps the program covers (μ_t, yF_t, f_t "
               "for t ≤ T; yB_t, τ_t for t < T). Proof invariant (as `adam_mlp_t_steps_executed`): W_t x/√n = W_0 x/√n − η (1/n) Σ_j "
               "(Σ_(s<t) qW_ij(s)) x_j and its transpose, and every Adam moment of U_i0, W_ij, v_i, g_i is the EMA of "
               "its gradient history scaled by 1/n, 1/(n√n), 1/n, 1/n. The iid N(0, 1) network initialization: "
               "`norm_mlp_adam_t_steps_network_law`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ) {{n : ℕ}} (Ws : Programs.Idx ({P}.K T + 1) n → ℝ),
  (∀ (k : ℕ), k < {P}.K T → ∀ i : Fin n,
    {_A} i k = (if {P}.aTr k then
        Ops.linearT (1 / Real.sqrt n) (Programs.blk Ws ({P}.aMat T k)) (fun j => {P}.phiRow c k ({_A} j) ({_Z} j))
      else Ops.linear (1 / Real.sqrt n) (Programs.blk Ws ({P}.aMat T k))
        (fun j => {P}.phiRow c k ({_A} j) ({_Z} j))) i) ∧
  (∀ (i : Fin n) (t : ℕ), t ≤ T →
    {_Z} i (5 * t) = (∑ j, {_row("aa", "j")} ^ 2) / n ∧
    {_Z} i (5 * t + 1) = (∑ j, (∑ s : Fin t, {P}.qW c ({_A}) ({_Z}) i j s) * {_row("x1", "j")}) / n ∧
    {_Z} i (5 * t + 2) = (∑ l, {_row("vv", "l")} * c.act ({_row("h2", "l")})) / n ∧
    (t < T → {_Z} i (5 * t + 3) = (∑ l, (∑ s : Fin t, {P}.qW c ({_A}) ({_Z}) l i s) * {_row("dd", "l")}) / n ∧
      {_Z} i (5 * t + 4) = (∑ j, {_row("gm", "j")} * {_row("dx", "j")} * {_row("aa", "j")}) / n)) ∧
  (∀ t : ℕ, t ≤ T →
    Programs.NormAdam.outN c {_S} = (∑ l, {_row("vv", "l")} * c.act ({_row("h2", "l")})) / n ∧
      (∀ i, Programs.GenX.netH1 {_S}.U {_X0} i = {_row("h1", "i")}) ∧
      (∀ i, Ops.meanSquare n (Programs.NormAdam.actN c {_S}) = {_Z} i (5 * t)) ∧
      (∀ i, {_S}.g i = {_row("gm", "i")}) ∧
      (∀ i, Programs.NormAdam.x1N c {_S} i = {_row("x1", "i")}) ∧
      (∀ i, Programs.NormAdam.h2N c {_S} i = {_row("h2", "i")}) ∧
      (∀ i, {_S}.v i = {_row("vv", "i")}) ∧
      (∀ i, Programs.NormAdam.delta2N c {_S} i = {_row("dd", "i")}) ∧
      (t < T → ∀ i, Programs.NormAdam.dx1N c {_S} i = {_row("dx", "i")} ∧
        Programs.NormAdam.dAN c {_S} i = {_row("dA", "i")}))
""",
)

NORM_MLP_ADAM_OUTER_CONSISTENT = Claim(
    name="norm_mlp_adam_outer_consistent",
    used_by=("the limit outer functions of `norm_mlp_adam_t_steps_limit` exist (its ideal program is well defined)"),
    statement=("For every configuration with " + _HYP + " and every T, the pair of limit outer functions "
               "(`NormAdamExec.Fstar`, `Gstar`, defined by recursion over the events, `AdamMlp.recPair`) is Lipschitz "
               "(`AdamMlp.OuterPL`) and CONSISTENT (`NormAdamExec.Consistent`): Fs_t(a) = E[Uf_t(a ⊙ X1_(<t)) X1_t] "
               "and Gs_t(b) = E[Uf_t(Δ_(<t) ⊙ b) Δ_t] (`Outer.outerLim` of the Adam outer forms `AdamMlp.QF`, `QG`, "
               "Uf_t(p) = Σ_(s<t) adS(p_0..p_s)), where (X1_r, Δ_r) = (x1_r, δh2_r) of the limit row (`uStar`, "
               "`zStar`) of the ideal NETSOR⊤+ program built from the same pair (`idealPhi`, `idealPsi`: each outer "
               "average of `norm_mlp_adam_t_steps_executed` replaced by Fs_t / Gs_t of the row, each average μ_t, f_t, "
               "τ_t by the program's moment). Here x1_r is the NORMALISED limit activation g_r act(h1_r) s(μ*_r), g_r "
               "the limit row's trained gain. The norm's scale enters as s = `NormNet.sN ε_norm`, Lipschitz for ε_norm > 0, so the ideal program's "
               "nonlinearities are jointly pseudo-Lipschitz in (moments, row)."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {P}.Reg c →
  Programs.AdamMlp.OuterPL ({P}.Fstar c T) ∧ Programs.AdamMlp.OuterPL ({P}.Gstar c T) ∧
    {P}.Consistent c T ({P}.Fstar c T) ({P}.Gstar c T)
""",
)

NORM_MLP_ADAM_T_STEPS_LIMIT = Claim(
    name="norm_mlp_adam_t_steps_limit",
    used_by=("the infinite-width limit of T executed μP Adam steps of a network with an RMS normalisation exists "
             "and is the ideal NETSOR⊤+ program's limit (Tensor Programs IVb): the engine's μP Adam rules keep a "
             "normalised network's training dynamics finite and width-independent; that the limit moves (Θ(1) "
             "feature learning) is not proved here"),
    statement=("For the network and programs of `norm_mlp_adam_t_steps_executed`, the consistent pair of "
               "`norm_mlp_adam_outer_consistent`, " + _HYP + ", and `NormAdamExec.AllPivots` (every use of W in the "
               "ideal program has a nonzero limit pivot: forward fI t for t ≤ T, transposed bI t for t < T; a named "
               "def rather than the expanded `cholRec` clause of `adam_mlp_t_steps_limit` because four claims share "
               "it). The forward pivots are needed, unlike for `adam_mlp_t_steps_limit`, because x1_t reads the "
               "moment μ_t; they give `GenX.RankStableG` (`NormAdamExec.rankStable_of_pivots`) and are discharged by "
               "`norm_mlp_adam_pivots`. Then (1) the executed output after t ≤ T steps converges in probability to "
               "E[v*_t act(h2*_t)] over the limit rows (`uStar`, `zStar`; ξ ~ N(0, I_K)); (2) every degree-1 "
               "pseudo-Lipschitz average of the network's h1_t = netH1, x1_t = x1N, h2_t = h2N, v_t, "
               "δh2_t = delta2N and the trained gain g_t (t ≤ T, `NormAdamExec.netQ`) converges in probability to its "
               "limit expectation (`trainQ`). Not among the converging averages: δx1_t, dA_t, and the trained W or its "
               "updates (the proof makes their program rows close to the ideal ones, but no averages of them are "
               "stated). Proof: as `adam_mlp_t_steps_limit`, with μ_t, f_t, τ_t as converging random scalars "
               "(`NormAdamExec.CQ_ev_mul`) and the gain a bounded row (`gm_bound`: Adam's updates are bounded). "
               "Not covered: ε_norm = 0, ε_Adam → 0, relu, batch > 1."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {P}.Reg c →
  {_PIVOTS} →
  {_LIMITS}
""",
)

NORM_MLP_ADAM_PIVOTS = Claim(
    name="norm_mlp_adam_pivots",
    used_by="discharges the pivot hypothesis of `norm_mlp_adam_t_steps_limit` (with `norm_mlp_adam_tanh_logistic`)",
    statement=("`NormAdamExec.AllPivots` holds for the consistent pair of `norm_mlp_adam_outer_consistent` under "
               + _HYP + ", η ≠ 0, a gain that cannot reach 0 within T steps (|η_G Uf_t(p)| < |γ| for every t ≤ T and "
               "every history p, Uf_t the accumulated Adam update; for η_G = 0 this is γ ≠ 0), η_G = 0 or act has a "
               "zero, act injective, act' never 0 and not constant, ℓ' never 0, 0 ≤ β₁ < 1 "
               "(`NormAdamExec.allPivots_star`). Proof as `adam_transposed_pivots`: fI 0, bI 0 are first uses "
               "(x1_0 ≠ 0 somewhere since γ ≠ 0, s > 0); later x1_t depends on the coordinate of bI (t − 1) through "
               "Adam's newest U-gradient entry, affine with slope act'(h1) g_(t-1) s ≠ 0, taken at a row where the "
               "gain's newest update is frozen (η_G = 0, or act(h1_(t-1)) = 0, reached by the intermediate value "
               "theorem in h1_0: `piv_base`), and δh2_t on that of fI t through act'(h2_t)."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {P}.Reg c → c.η ≠ 0 → {_GAIN} → (c.ηG = 0 ∨ ∃ z, c.act z = 0) →
  Function.Injective c.act →
  (∀ x, c.dact x ≠ 0) → (∃ y1 y2, c.dact y1 ≠ c.dact y2) → (∀ f, c.dl f ≠ 0) → 0 ≤ c.β₁ → c.β₁ < 1 →
  {_PIVOTS}
""",
)

NORM_MLP_ADAM_TANH_LOGISTIC = Claim(
    name="norm_mlp_adam_tanh_logistic",
    used_by=("non-vacuity of `norm_mlp_adam_t_steps_limit`: for tanh with the logistic loss its conclusions hold "
             "under hyperparameter ranges only"),
    statement=("For c = (tanh, 1 − tanh², `GenX.dlogistic`, η, β₁, β₂, ε_Adam, ε_norm, γ, η_G) with η ≠ 0, γ ≠ 0, "
               "0 ≤ β₁ < 1, 0 < β₂ < 1, ε_Adam > 0, ε_norm > 0, there is η₀ > 0 such that for every gain learning "
               "rate |η_G| < η₀ (the frozen gain η_G = 0 included; `NormAdamExec.gain_small`): `Reg c`, `AllPivots`, "
               "and both conclusions of `norm_mlp_adam_t_steps_limit` hold. The network is initialized from the "
               "program's Gaussian arrays (`NormAdamExec.init`); from iid N(0, 1) weights: "
               "`norm_mlp_adam_tanh_network_law`."),
    terms=(),
    lean_identity=f"""
∀ (η β₁ β₂ εA εN γ : ℝ) (T : ℕ), η ≠ 0 → γ ≠ 0 → 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < εA → 0 < εN →
  ∃ η₀ : ℝ, 0 < η₀ ∧ ∀ ηG : ℝ, |ηG| < η₀ →
  let c := Programs.NormAdam.Cfg.mk Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η β₁ β₂ εA εN γ
    ηG
  {P}.Reg c ∧ {_PIVOTS} ∧
  {_LIMITS}
""",
)

NORM_MLP_ADAM_MOMENTS_EXECUTED = Claim(
    name="norm_mlp_adam_moments_executed",
    used_by=("the moment clauses of the invariant of `norm_mlp_adam_t_steps_executed`, for an arbitrary start "
             "with zero Adam moments"),
    statement=("Exact at every width and every parameter value. For the norm network "
               "x1 = g act(Ux)/sqrt(ms(act(Ux)) + ε_norm), with trained gain g, `NormAdam.run` applies the "
               "executed gradients `NormAdam.gradU/W/V/G` and shipped Adam's EMA, bias correction, and μP "
               "learning-rate/epsilon placement. From zero accumulators, after every t its eight stored first/second "
               "moments for U, W, v and g are exactly the EMAs of the complete entrywise gradient history."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) {n : ℕ} (S₀ : Programs.NormAdam.Net n),
  Programs.NormAdam.zeroMoments S₀ → ∀ t : ℕ,
    (∀ i j, (Programs.NormAdam.run c S₀ t).mU i j = Programs.AdamMlp.ema c.β₁
      (fun r : Fin t => Programs.NormAdam.gradU c (Programs.NormAdam.run c S₀ r) i j)) ∧
    (∀ i j, (Programs.NormAdam.run c S₀ t).wU i j = Programs.AdamMlp.ema c.β₂ (fun r : Fin t =>
      Programs.NormAdam.gradU c (Programs.NormAdam.run c S₀ r) i j *
        Programs.NormAdam.gradU c (Programs.NormAdam.run c S₀ r) i j)) ∧
    (∀ i j, (Programs.NormAdam.run c S₀ t).mW i j = Programs.AdamMlp.ema c.β₁
      (fun r : Fin t => Programs.NormAdam.gradW c (Programs.NormAdam.run c S₀ r) i j)) ∧
    (∀ i j, (Programs.NormAdam.run c S₀ t).wW i j = Programs.AdamMlp.ema c.β₂ (fun r : Fin t =>
      Programs.NormAdam.gradW c (Programs.NormAdam.run c S₀ r) i j *
        Programs.NormAdam.gradW c (Programs.NormAdam.run c S₀ r) i j)) ∧
    (∀ i, (Programs.NormAdam.run c S₀ t).mv i = Programs.AdamMlp.ema c.β₁
      (fun r : Fin t => Programs.NormAdam.gradV c (Programs.NormAdam.run c S₀ r) i)) ∧
    (∀ i, (Programs.NormAdam.run c S₀ t).wv i = Programs.AdamMlp.ema c.β₂ (fun r : Fin t =>
      Programs.NormAdam.gradV c (Programs.NormAdam.run c S₀ r) i *
        Programs.NormAdam.gradV c (Programs.NormAdam.run c S₀ r) i)) ∧
    (∀ i, (Programs.NormAdam.run c S₀ t).mg i = Programs.AdamMlp.ema c.β₁
      (fun r : Fin t => Programs.NormAdam.gradG c (Programs.NormAdam.run c S₀ r) i)) ∧
    (∀ i, (Programs.NormAdam.run c S₀ t).wg i = Programs.AdamMlp.ema c.β₂ (fun r : Fin t =>
      Programs.NormAdam.gradG c (Programs.NormAdam.run c S₀ r) i *
        Programs.NormAdam.gradG c (Programs.NormAdam.run c S₀ r) i))
""",
)

NORM_MLP_ADAM_PARAMETERS_EXECUTED = Claim(
    name="norm_mlp_adam_parameters_executed",
    used_by=("with `norm_mlp_adam_moments_executed`, the complete finite-width Adam state of `NormAdam.run` "
             "from an arbitrary start"),
    statement=("Exact at every width and every parameter value, without analytic hypotheses. After t executed "
               "steps of the normalised network, every entry of U, W, v and g is its initial value minus the sum "
               "of the shipped, bias-corrected Adam updates computed from the stored first and second moments "
               "after each step, with precisely the executed μP learning rates and epsilons. Combined with the "
               "eight-EMA theorem, these are the complete gradient histories. An algebraic identity about the executed "
               "run; the program identity is `norm_mlp_adam_t_steps_executed`."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) {n : ℕ} (S₀ : Programs.NormAdam.Net n) (t : ℕ),
  (∀ i j, (Programs.NormAdam.run c S₀ t).U i j = S₀.U i j - c.η * ∑ s : Fin t,
    Programs.NormAdam.updateU c (Programs.NormAdam.run c S₀ s) s i j) ∧
  (∀ i j, (Programs.NormAdam.run c S₀ t).W i j = S₀.W i j - c.η / Real.sqrt n * ∑ s : Fin t,
    Programs.NormAdam.updateW c (Programs.NormAdam.run c S₀ s) s i j) ∧
  (∀ i, (Programs.NormAdam.run c S₀ t).v i = S₀.v i - c.η * ∑ s : Fin t,
    Programs.NormAdam.updateV c (Programs.NormAdam.run c S₀ s) s i) ∧
  (∀ i, (Programs.NormAdam.run c S₀ t).g i = S₀.g i - c.ηG * ∑ s : Fin t,
    Programs.NormAdam.updateG c (Programs.NormAdam.run c S₀ s) s i)
""",
)

NORM_MLP_ADAM_GRADIENT_FACTORIZATION = Claim(
    name="norm_mlp_adam_gradient_factorization",
    used_by=("the row functions and outer-average events of the program of `norm_mlp_adam_t_steps_executed`"),
    statement=("Exact at every finite width and every parameter value, without distributional or analytic "
               "hypotheses. The RMS statistic in the executed normalised MLP is the empirical second moment "
               "of its activation rows. Its U, v and gain gradients are width-scaled row functions, and its W "
               "gradient is a width-scaled outer product of a left backprop row and a right normalised-activation "
               "row: the moments and outer events of the program of `norm_mlp_adam_t_steps_executed`."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) {n : ℕ} (S : Programs.NormAdam.Net n),
  Ops.meanSquare n (Programs.NormAdam.actN c S) = Programs.NormAdam.normMoment c S ∧
  ((∀ i j, Programs.NormAdam.gradU c S i j = (1 / (n : ℝ)) *
      Programs.NormAdam.scaledGradU c S i * Programs.NormAdam.x0 j) ∧
   (∀ i j, Programs.NormAdam.gradW c S i j = (1 / (n : ℝ)) *
      Programs.NormAdam.scaledGradWLeft c S i * Programs.NormAdam.scaledGradWRight c S j *
        (1 / Real.sqrt n)) ∧
   (∀ i, Programs.NormAdam.gradV c S i = (1 / (n : ℝ)) * Programs.NormAdam.scaledGradV c S i) ∧
   (∀ i, Programs.NormAdam.gradG c S i = (1 / (n : ℝ)) * Programs.NormAdam.scaledGradG c S i))
""",
)

NORM_MLP_ADAM_GRADIENT_IS_DERIVATIVE = Claim(
    name="norm_mlp_adam_gradient_is_derivative",
    used_by=("`norm_mlp_adam_t_steps_executed`: the Adam step uses the backward formulas `NormAdam.gradU/W/V/G` "
             "(δh2, δx1 = `Ops.linearT`, dA = `Ops.rmsnormGainVjp`); this is that they are the gradient of ℓ ∘ f, the "
             "gain's included"),
    statement=("For act differentiable with derivative act' and ℓ differentiable with derivative ℓ' (every point), "
               "every width n and every state S of the network of `norm_mlp_adam_t_steps_executed`: the derivative "
               "at 0 of t ↦ ℓ(f(x0)) with one coordinate of a parameter shifted by t is the formula: ∂/∂v_i = "
               "ℓ'(f) act(h2_i)/n (`gradV`), ∂/∂W_ij = δh2_i x1_j/(n√n) (`gradW`), ∂/∂g_j = δx1_j rms(a)_j/n "
               "(`gradG`) and, for n > 0 and ms(a) + ε_norm > 0, ∂/∂U_ij = act'(h1_i) dA_i x0_j/n (`gradU`). Proof: "
               "x1 = g ⊙ rms(a), so the network is `norm_mlp_gradient_is_derivative`'s with gain 1 and matrix "
               "W diag g (`NormAdam.outN_eq_net`); the gain's shift is differentiated directly. Deterministic."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) (ℓ : ℝ → ℝ), (∀ x, HasDerivAt c.act (c.dact x) x) → (∀ f, HasDerivAt ℓ (c.dl f) f) →
  ∀ {n : ℕ} (S : Programs.NormAdam.Net n),
  (∀ i, HasDerivAt (fun t => ℓ (Programs.NormAdam.outN c { S with v := fun k => S.v k + if k = i then t else 0 }))
      (Programs.NormAdam.gradV c S i) 0) ∧
  (∀ i j, HasDerivAt (fun t => ℓ (Programs.NormAdam.outN c
      { S with W := fun k l => S.W k l + if k = i ∧ l = j then t else 0 })) (Programs.NormAdam.gradW c S i j) 0) ∧
  (∀ j, HasDerivAt (fun t => ℓ (Programs.NormAdam.outN c { S with g := fun k => S.g k + if k = j then t else 0 }))
      (Programs.NormAdam.gradG c S j) 0) ∧
  (0 < n → 0 < Ops.meanSquare n (Programs.NormAdam.actN c S) + c.εNorm → ∀ (i : Fin n) (j : Fin 2),
    HasDerivAt (fun t => ℓ (Programs.NormAdam.outN c
      { S with U := fun k l => S.U k l + if k = i ∧ l = j then t else 0 })) (Programs.NormAdam.gradU c S i j) 0)
""",
)

CLAIMS: tuple[Claim, ...] = (
    NORM_MLP_ADAM_T_STEPS_EXECUTED,
    NORM_MLP_ADAM_OUTER_CONSISTENT,
    NORM_MLP_ADAM_T_STEPS_LIMIT,
    NORM_MLP_ADAM_PIVOTS,
    NORM_MLP_ADAM_TANH_LOGISTIC,
    NORM_MLP_ADAM_MOMENTS_EXECUTED,
    NORM_MLP_ADAM_PARAMETERS_EXECUTED,
    NORM_MLP_ADAM_GRADIENT_FACTORIZATION,
    NORM_MLP_ADAM_GRADIENT_IS_DERIVATIVE,
)

__all__ = claim_exports(globals())
