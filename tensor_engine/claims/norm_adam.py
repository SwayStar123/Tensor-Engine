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
LEAN_IMPORTS = ("TensorEngine.Proofs.NormAdam.Moments",
                "TensorEngine.Proofs.NormAdam.Observables",
                "TensorEngine.Proofs.NormAdam.Sigmoid",
                "TensorEngine.Proofs.NormAdam.ReluLimit")
EXTRA_THEOREMS: tuple[str, ...] = ()

P = "Programs.NormAdamExec"
_A = f"{P}.aA c T Ws"
_Z = f"{P}.aZ c T Ws"
_S = f"(Programs.NormAdam.run c ({P}.init c T Ws) t)"
_X0 = "Programs.NormAdam.x0"
_CLIP = f"({P}.clip c δ)"


def _fg(q: str) -> str:
    return f"({P}.Fstar {q} T) ({P}.Gstar {q} T)"


def _us(q: str, x: str = "ξ") -> str:
    return f"({P}.uStar {q} T {_fg(q)} {x})"


def _zs(q: str, x: str = "ξ") -> str:
    return f"({P}.zStar {q} T {_fg(q)} {x})"


_FG = _fg("c")


def _row(f: str, i: str, t: str = "t") -> str:
    return f"{P}.{f} c ({_A} {i}) ({_Z} {i}) {t}"


_PIVOTS = f"{P}.AllPivots c T {_FG}"


def _limits(q: str) -> str:
    """The output and averages of the network c converge to the limit of program q."""
    us, zs = _us(q), _zs(q)
    return f"""(∀ t : ℕ, t ≤ T → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw ({P}.K T + 1) n {{Ws | ε ≤ |Programs.NormAdam.outN c {_S}
      - ∫ ξ, {P}.vv {q} {us} {zs} t * c.act ({P}.h2 {q} {us} {zs} t) ∂(Programs.stdPi ({P}.K T))|}}) Filter.atTop (nhds 0)) ∧
  (∀ {{D : ℕ}} (sel : Fin D → Fin 6 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw ({P}.K T + 1) n {{Ws | ε ≤ |(∑ i, f fun d =>
        {P}.netQ c T Ws (sel d).1 (sel d).2 i) / n
      - ∫ ξ, f (fun d => {P}.trainQ {q} (sel d).1 (sel d).2 {us} {zs}) ∂(Programs.stdPi ({P}.K T))|}})
      Filter.atTop (nhds 0))"""


_LIMITS = _limits("c")


# Shared with the network-law claims (claims/net_law.py).
_HALF_LINE = "(∃ y₀ m : ℝ, 0 < m ∧ ((∀ y, y₀ ≤ y → m ≤ |c.act y|) ∨ ∀ y, y ≤ y₀ → m ≤ |c.act y|)) →"
EPS0_HYPS = f"""Programs.AdamMlp.RegA c.adam → (∃ B, ∀ x, |c.dact x| ≤ B) → Programs.GenX.Lip c.dact → 0 ≤ c.εNorm →
  {_HALF_LINE}"""

# For every floor δ ∈ (0, δ₀]: δ is below the limit moment μ*_t that the clipped scale reads, μ*_t = E act(h1*_t)².
EPS0_FLOOR = f"""∃ δ₀ : ℝ, 0 < δ₀ ∧ ∀ δ : ℝ, 0 < δ → δ ≤ δ₀ →
  (∀ t : ℕ, t ≤ T → ∀ ξ, δ < {_zs(_CLIP)} (5 * t) ∧ {_zs(_CLIP)} (5 * t)
    = ∫ ξ', {P}.aa {_CLIP} {_us(_CLIP, "ξ'")} {_zs(_CLIP, "ξ'")} t ^ 2 ∂(Programs.stdPi ({P}.K T))) ∧"""

_EPS0 = f"""{EPS0_FLOOR}
  Filter.Tendsto (fun n => Programs.matsLaw ({P}.K T + 1) n
    {{Ws | ∃ t : ℕ, t ≤ T ∧ Ops.meanSquare n (Programs.NormAdam.actN c {_S}) < δ}}) Filter.atTop (nhds 0) ∧
  {_limits(_CLIP)}"""

_HPAR = """∀ (η β₁ β₂ εA εN γ ηG : ℝ) (T : ℕ), 0 < β₂ → β₂ < 1 → 0 < εA →"""
# The extra hyperparameter conditions of the tanh and sigmoid pivots.
_PIV_HPAR = "η ≠ 0 → γ ≠ 0 → 0 ≤ β₁ → β₁ < 1 →"
_TANH_C = f"let c := {P}.tanhCfg η β₁ β₂ εA εN γ ηG"
_SIGMOID_C = f"let c := {P}.sigmoidCfg η β₁ β₂ εA εN γ ηG"

_NET = ("Network (`Programs.NormAdam`, configuration `Cfg` = (act, act', ℓ', η, β₁, β₂, ε_Adam, ε_norm, γ, η_G)): "
        "x ↦ f = ⟨v, act(W x1/√n)⟩_n with x1 = `Ops.rmsnormGain ε_norm g` of act(U x) (`NormAdam.x1N`, `h2N`, "
        "`outN`: `NormNet`'s network at the state's gain, readout multiplier 1/n, the engine's pre-norm placement), U : n × 2, W : n × n, v : n and the "
        "per-coordinate gain g : n (initial value γ) trained on x0 = (1, 0) by T steps of the shipped Adam with the "
        "μP learning rates and epsilons of `adam_mlp_t_steps_limit` (lr η, eps ε_Adam/n on U and v; lr η/√n, eps "
        "ε_Adam/(n√n) on W) and lr η_G, eps ε_Adam/n on g (`NormAdam.step`, `NormAdam.run`; η_G = 0 is a frozen gain), "
        "the gradients `NormAdam.gradU/W/V/G` being `NormNet`'s at the state's gain, hence the coordinate derivatives "
        "of ℓ(f(x0)) through the executed norm backward `Ops.rmsnormGainVjp` when act' and ℓ' are the derivatives "
        "(`norm_mlp_gradient_is_derivative` at gain g).")

_PROG = ("The executed program `NormAdamExec.Xexec` (`K T = 5T + 5` instructions; matrix 0 = W_0, used forward on "
         "x1_t at `fI t`, t ≤ T, and transposed on δh2_t at `bI t`, t < T; every other instruction has its own matrix "
         "with input 1 and hosts a moment) has per step t the events μ_t = (1/n) Σ_j act(h1_t,j)² (5t), the forward "
         "outer term yF_t,i = (1/n) Σ_j (Σ_(s<t) qW_ij(s)) x1_t,j (5t + 1), f_t = (1/n) Σ_l v_t,l act(h2_t,l) "
         "(5t + 2), the transposed outer term yB_t,j = (1/n) Σ_l (Σ_(s<t) qW_lj(s)) δh2_t,l (5t + 3) and the radial "
         "moment τ_t = (1/n) Σ_j g_t,j δx1_t,j act(h1_t,j) (5t + 4), with qW_ij(s) = adS((δh2_r,i x1_r,j)_(r≤s)) the "
         "Adam update of entry (i, j) of W; its row functions are x1_t = g_t act(h1_t) s(μ_t), s the program's norm "
         "scale (`NormAdamExec.Cfg.scale`; the network's program, the coercion `Cfg.ofNet c`, has s = `NormNet.sN "
         "ε_norm` = 1/sqrt(max μ 0 + ε_norm), equal to the executed 1/sqrt(μ + ε_norm) at every μ ≥ 0), "
         "h2_t = g^(fI t) − η yF_t, "
         "δh2_t = ℓ'(f_t) v_t act'(h2_t), δx1_t = g^(bI t) − η yB_t, dA_t = g_t δx1_t s(μ_t) − act(h1_t) τ_t s(μ_t)³, "
         "h1_(t+1) = h1_t − η adS((act'(h1_r) dA_r)_(r≤t)) and the gain g_0 = γ, "
         "g_(t+1) = g_t − η_G adS((δx1_r act(h1_r) s(μ_r))_(r≤t)) (`NormAdamExec.gm`).")

_HYP = ("act, act', ℓ' Lipschitz, act and act' bounded, 0 < β₂ < 1, ε_Adam > 0 (`AdamMlp.Reg c.adam`) and "
        "ε_norm > 0 (together `NormAdamExec.Reg` of the network's program, `reg_ofNet_iff`)")

_HYP_A = ("act and ℓ' Lipschitz, 0 < β₂ < 1, ε_Adam > 0 (`AdamMlp.RegA c.adam`) and ε_norm > 0 (together "
          "`NormAdamExec.RegA` of the network's program, `regA_ofNet`; its norm scale `NormNet.sN ε_norm` is "
          "Lipschitz and positive)")

_PWE = ("act' bounded and equal to e, a piecewise expression whose function nodes are Lipschitz "
        "(`NonSmooth.PExpr.LipWF`: Lipschitz maps and unit steps 1[κ > 0], relu'(0) = 0 as torch)")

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
               "its gradient history scaled by 1/n, 1/(n√n), 1/n, 1/n. (In Lean `run_identity` holds for any program "
               "whose scale is the executed one at its moments, `ScaleOK`; here it is applied to the network's "
               "program.) The iid N(0, 1) network initialization: "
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
    statement=("For every configuration with " + _HYP_A + " and act' a well-formed piecewise expression e "
               "(`NonSmooth.PExpr`: pseudo-Lipschitz functions and unit steps, so act' may jump, e.g. relu' = step(var 0); "
               "a Lipschitz act' is `fnE act' (var 0)`), and every T, the pair of limit outer functions "
               "(`NormAdamExec.Fstar`, `Gstar`, defined by recursion over the events, `AdamMlp.recPair`) is Lipschitz "
               "(`AdamMlp.OuterPL`) and CONSISTENT (`NormAdamExec.Consistent`): Fs_t(a) = E[Uf_t(a ⊙ X1_(<t)) X1_t] "
               "and Gs_t(b) = E[Uf_t(Δ_(<t) ⊙ b) Δ_t] (`Outer.outerLim` of the Adam outer forms `AdamMlp.QF`, `QG`, "
               "Uf_t(p) = Σ_(s<t) adS(p_0..p_s)), where (X1_r, Δ_r) = (x1_r, δh2_r) of the limit row (`uStar`, "
               "`zStar`) of the ideal NETSOR⊤+ program built from the same pair (`idealPhi`, `idealPsi`: each outer "
               "average of `norm_mlp_adam_t_steps_executed` replaced by Fs_t / Gs_t of the row, each average μ_t, f_t, "
               "τ_t by the program's moment). Here x1_r is the NORMALISED limit activation g_r act(h1_r) s(μ*_r), g_r "
               "the limit row's trained gain. The norm's scale enters as s = `NormNet.sN ε_norm`, Lipschitz for "
               "ε_norm > 0. Lipschitz with act and act' unbounded or discontinuous: the rows x1_r, δh2_r are "
               "piecewise expressions of the limit row map (no atom condition), measurable with polynomial growth "
               "(`NonSmooth.ProgWF.pb_row`), hence square integrable, so the limit of an outer average of the Adam "
               "form is Lipschitz in the outer row (`Outer.outerLim_pl`)."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), Programs.AdamMlp.RegA c.adam →
  0 < c.εNorm → e.WF → (∀ x, e.eval ![x] = c.dact x) →
  Programs.AdamMlp.OuterPL ({P}.Fstar c T) ∧ Programs.AdamMlp.OuterPL ({P}.Gstar c T) ∧
    {P}.Consistent c T ({P}.Fstar c T) ({P}.Gstar c T)
""",
)

_CONCL = ("Then (1) the executed output after t ≤ T steps converges in probability to "
          "E[v*_t act(h2*_t)] over the limit rows (`uStar`, `zStar`; ξ ~ N(0, I_K)); (2) every degree-1 "
          "pseudo-Lipschitz average of the network's h1_t = netH1, x1_t = x1N, h2_t = h2N, v_t, "
          "δh2_t = delta2N and the trained gain g_t (t ≤ T, `NormAdamExec.netQ`) converges in probability to its "
          "limit expectation (`trainQ`). Not among the converging averages: δx1_t, dA_t, and the trained W or its "
          "updates (the proof makes their program rows close to the ideal ones, but no averages of them are "
          "stated). ")

_PROOF = ("Proof: as `adam_mlp_pw_limit` (the executed program is compared with the frozen ideal program, "
          "moment-free, whose nonlinearities are piecewise expressions with the kinks of e along h1*_r, h2*_r "
          "(`NormAdamExec.kinksBelow_top`), so its rows obey the piecewise LLN with no pivot hypothesis, "
          "`NonSmooth.frozen_rows_lln_pw`), with μ_t, f_t, τ_t as random scalars converging to the limit moments "
          "the frozen events read (`NormAdamExec.CQ_ev_mul`, `mStar_psi`), the gain a bounded row (`gm_bound`: "
          "Adam's updates are bounded) whose update reads the product δx1_r s(μ_r) · act(h1_r) of two unbounded "
          "close rows under the bounded Lipschitz Adam map (`InProb.close_lip_bdd_mul`: only the products where both "
          "factors are moderate matter), the moments μ_t, τ_t averages of products of two unbounded close rows "
          "(`RowsLLN.avg_mul_close`), and act' of a close pre-activation close through the kinks of e "
          "(`NormAdamExec.CQ_dact`, `NonSmooth.rowClose_expr`). ")

NORM_MLP_ADAM_PW_LIMIT = Claim(
    name="norm_mlp_adam_pw_limit",
    used_by=("the act-generic limit of T executed μP Adam steps of a network with an RMS normalisation and a "
             "trained gain: `norm_mlp_adam_t_steps_limit` (Lipschitz act') is its instance, and relu' = step(var 0) "
             "is covered when its no-atom hypothesis holds (it does for relu: `norm_mlp_adam_relu_limit`)"),
    statement=("For the network and programs of `norm_mlp_adam_t_steps_executed`. Hypotheses: " + _HYP_A + "; "
               + _PWE + "; NO ATOM of e along the limit pre-activations it is applied to (`NormAdamExec.KinkFree`: "
               "every step of e has P(κ(h1*_r) = 0) = 0 for r < T and P(κ(h2*_t) = 0) = 0 for t ≤ T under the limit "
               "law of the constructed pair). act need not be bounded. NO pivot or rank condition. The no-atom "
               "hypothesis is a sufficient proof device (`rowClose_expr` needs it), not a claim that the limit fails "
               "without it; without it the limit is not proved. " + _CONCL + _PROOF + "ε_norm = 0: `norm_mlp_adam_pw_eps0_limit`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), Programs.AdamMlp.RegA c.adam →
  (∃ B, ∀ x, |c.dact x| ≤ B) → e.LipWF → (∀ x, e.eval ![x] = c.dact x) → 0 < c.εNorm →
  {P}.KinkFree c T e ({P}.Fstar c T) ({P}.Gstar c T) →
  {_LIMITS}
""",
)

NORM_MLP_ADAM_T_STEPS_LIMIT = Claim(
    name="norm_mlp_adam_t_steps_limit",
    used_by=("the infinite-width limit of T executed μP Adam steps of a network with an RMS normalisation exists "
             "and is the ideal NETSOR⊤+ program's limit (Tensor Programs IVb): the engine's μP Adam rules keep a "
             "normalised network's training dynamics finite and width-independent; that the limit moves (Θ(1) "
             "feature learning) is not proved here"),
    statement=("The instance of `norm_mlp_adam_pw_limit` with the step-free expression e = `fnE act' (var 0)` "
               "(no kink, so its no-atom hypothesis holds): " + _HYP_A + ", act' bounded and Lipschitz (act need not "
               "be bounded). Conclusions and proof as `norm_mlp_adam_pw_limit`; ε_norm = 0: "
               "`norm_mlp_adam_eps0_limit`; relu: `norm_mlp_adam_relu_limit`. Not covered: ε_Adam → 0, batch > 1."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), Programs.AdamMlp.RegA c.adam → (∃ B, ∀ x, |c.dact x| ≤ B) →
  Programs.GenX.Lip c.dact → 0 < c.εNorm →
  {_LIMITS}
""",
)

NORM_MLP_ADAM_PIVOTS = Claim(
    name="norm_mlp_adam_pivots",
    used_by=("structure of the limit of `norm_mlp_adam_t_steps_limit` (which needs no pivots): the limit inputs of "
             "the uses of W are linearly independent in L² (with `norm_mlp_adam_tanh_logistic`, "
             "`norm_mlp_adam_sigmoid_logistic`)"),
    statement=("`NormAdamExec.AllPivots` holds for the consistent pair of `norm_mlp_adam_outer_consistent` under "
               "`AdamMlp.Reg c.adam` (act, act', ℓ' Lipschitz, act and act' bounded, 0 < β₂ < 1, ε_Adam > 0) and "
               "ε_norm > 0, η ≠ 0, γ ≠ 0, act injective, act' never 0 and not constant, ℓ' ≠ 0 at the limit outputs "
               "f*_t = `NormAdamExec.fLim`, t < T (implied by ℓ' never 0), "
               "0 ≤ β₁ < 1 (`NormAdamExec.allPivots_star`); any T and any η_G; act need not have a zero (e.g. "
               "sigmoid). Proof as `adam_transposed_pivots`: fI 0, bI 0 are first uses (x1_0 ≠ 0 somewhere "
               "since γ ≠ 0, s > 0); later x1_t depends on the coordinate of bI (t − 1) through Adam's newest "
               "U-gradient entry, affine with slope act'(h1) g_(t-1) s ≠ 0, and δh2_t on that of fI t through "
               "act'(h2_t). With η_G = 0 the gain stays γ and Adam's newest U-entry takes opposite values at two row "
               "values. With η_G ≠ 0, at a `zeroRow` row (earlier gain gradients 0) with h1 in a window where act is near "
               "its nonzero limit (`window_of_inj`), the newest gain update separates two row values (`sep_aux`)."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), Programs.AdamMlp.Reg c.adam → 0 < c.εNorm → c.η ≠ 0 → c.γ ≠ 0 →
  Function.Injective c.act →
  (∀ x, c.dact x ≠ 0) → (∃ y1 y2, c.dact y1 ≠ c.dact y2) →
  (∀ t < T, c.dl ({P}.fLim c T {_FG} t) ≠ 0) → 0 ≤ c.β₁ → c.β₁ < 1 →
  {_PIVOTS}
""",
)

NORM_MLP_ADAM_TANH_LOGISTIC = Claim(
    name="norm_mlp_adam_tanh_logistic",
    used_by=("non-vacuity of `norm_mlp_adam_t_steps_limit` and `norm_mlp_adam_t_steps_network_law` (tanh with the "
             "logistic loss, every η, β₁, γ, η_G) and of `norm_mlp_adam_pivots`"),
    statement=("For c = `NormAdamExec.tanhCfg` (tanh, 1 − tanh², `GenX.dlogistic`, η, β₁, β₂, ε_Adam, ε_norm, γ, "
               "η_G) with 0 < β₂ < 1, ε_Adam > 0: `AdamMlp.Reg c.adam` holds, so with ε_norm > 0 the limits of "
               "`norm_mlp_adam_t_steps_limit` hold for every η, β₁, γ and η_G (for Lean's update; it is torch's "
               "when 1 − β₁^t ≠ 0); if also η ≠ 0, γ ≠ 0 and 0 ≤ β₁ < 1, every T has `AllPivots` (any η_G, frozen "
               "included; `allPivots_tanhCfg`, which needs ε_norm > 0)."),
    terms=(),
    lean_identity=f"""
{_HPAR}
  {_TANH_C}
  Programs.AdamMlp.Reg c.adam ∧ (0 < εN → {_PIV_HPAR} {_PIVOTS})
""",
)

NORM_MLP_ADAM_SIGMOID_LOGISTIC = Claim(
    name="norm_mlp_adam_sigmoid_logistic",
    used_by=("non-vacuity of `norm_mlp_adam_pivots` for an act without a zero, and of "
             "`norm_mlp_adam_t_steps_limit` for sigmoid with the logistic loss"),
    statement=("For c = `NormAdamExec.sigmoidCfg` (σ = `Real.sigmoid` > 0, σ (1 − σ), `GenX.dlogistic`, η, β₁, β₂, "
               "ε_Adam, ε_norm, γ, η_G) with 0 < β₂ < 1, ε_Adam > 0: `AdamMlp.Reg c.adam` holds (`sigmoid_hyps`: "
               "σ and σ (1 − σ) Lipschitz and bounded), so with ε_norm > 0 the limits of "
               "`norm_mlp_adam_t_steps_limit` hold for every η, β₁, γ and η_G (for Lean's update; it is torch's "
               "when 1 − β₁^t ≠ 0); if also η ≠ 0, γ ≠ 0 and 0 ≤ β₁ < 1, every T has `AllPivots` (any η_G, frozen "
               "included; σ (1 − σ) never 0 and not constant, σ injective)."),
    terms=(),
    lean_identity=f"""
{_HPAR}
  {_SIGMOID_C}
  Programs.AdamMlp.Reg c.adam ∧ (0 < εN → {_PIV_HPAR} {_PIVOTS})
""",
)

_EPS0_ROUTE = ("Route: where every moment of `clip c δ` is ≥ δ the network is that program "
               "(`scaleOK_clip`, `run_identity`); bounded Adam updates and the half-line bound give a δ-free ramp "
               "lower bound on the moments (`ramp_le_aa`), so the bad event vanishes (`InProb.toConst_of_eq_off`).")

NORM_MLP_ADAM_PW_EPS0_LIMIT = Claim(
    name="norm_mlp_adam_pw_eps0_limit",
    used_by=("the act-generic limit of `norm_mlp_adam_pw_limit` without the norm epsilon: the engine's μP Adam rules "
             "keep the training of a network with an exact RMS normalisation (ε_norm = 0) finite and "
             "width-independent for act' a piecewise expression; `norm_mlp_adam_eps0_limit` is its instance"),
    statement=("Hypotheses: the network of `norm_mlp_adam_t_steps_executed` with ε_norm ≥ 0 (ε_norm = 0 included), "
               "act and ℓ' Lipschitz, 0 < β₂ < 1, ε_Adam > 0 (`AdamMlp.RegA c.adam`); " + _PWE + "; act bounded "
               "away from 0 on a half-line (|act| ≥ m > 0 on [y₀, ∞) or on (−∞, y₀]; a sufficient proof device: what "
               "is needed is a lower bound on the limit moments uniform in δ); and a no-atom hypothesis for the "
               "clipped programs only for small floors: for some δ₁ > 0 and every δ ∈ (0, δ₁], e has no atom along "
               "the limit pre-activations of `NormAdamExec.clip c δ` (`KinkFree`, a sufficient proof device); no "
               "pivot condition. Conclusion: some δ₀ > 0 (the minimum of δ₁ and the half-line bound's constant) such "
               "that for every δ ∈ (0, δ₀]: δ is below every limit moment μ*_t = E[act(h1*_t)²] (t ≤ T) that the "
               "limit of the clipped program `NormAdamExec.clip c δ` (scale 1/sqrt(max μ δ + ε_norm)) reads (so its "
               "clip is inactive), the network's moments ms(act(h1_t)) (t ≤ T) are all ≥ δ with probability → 1 "
               "(Lean's x/0 = 0 at ms = 0, where torch gives NaN, does not matter), and the output and every "
               "degree-1 pseudo-Lipschitz average (`netQ`) after t ≤ T steps converge in probability to the limit of "
               "`clip c δ`. " + _EPS0_ROUTE),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), Programs.AdamMlp.RegA c.adam →
  (∃ B, ∀ x, |c.dact x| ≤ B) → e.LipWF → (∀ x, e.eval ![x] = c.dact x) → 0 ≤ c.εNorm →
  {_HALF_LINE}
  (∃ δ₁ : ℝ, 0 < δ₁ ∧ ∀ δ : ℝ, 0 < δ → δ ≤ δ₁ →
    {P}.KinkFree {_CLIP} T e ({P}.Fstar {_CLIP} T) ({P}.Gstar {_CLIP} T)) →
  {_EPS0}
""",
)

NORM_MLP_ADAM_EPS0_LIMIT = Claim(
    name="norm_mlp_adam_eps0_limit",
    used_by=("the infinite-width limit of `norm_mlp_adam_t_steps_limit` without the norm epsilon: the engine's μP "
             "Adam rules keep the training of a network with an exact RMS normalisation (ε_norm = 0) finite and "
             "width-independent"),
    statement=("The instance of `norm_mlp_adam_pw_eps0_limit` with the step-free expression e = `fnE act' (var 0)` "
               "(no kink, so its no-atom hypothesis holds for every δ): ε_norm ≥ 0, `AdamMlp.RegA c.adam`, act' "
               "bounded and Lipschitz (act need not be bounded), act bounded away from 0 on a half-line. Conclusion "
               "and route as `norm_mlp_adam_pw_eps0_limit`; relu: `norm_mlp_adam_relu_eps0_limit`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {EPS0_HYPS}
  {_EPS0}
""",
)

NORM_MLP_ADAM_TANH_EPS0 = Claim(
    name="norm_mlp_adam_tanh_eps0",
    used_by=("non-vacuity of `norm_mlp_adam_eps0_limit` and `norm_mlp_adam_eps0_network_law`: tanh with the "
             "logistic loss meets their hypotheses at every ε_norm ≥ 0 (ε_norm = 0 included)"),
    statement=("For c = `NormAdamExec.tanhCfg` with any η, β₁, γ, η_G, ε_norm and 0 < β₂ < 1, ε_Adam > 0: "
               "`AdamMlp.Reg c.adam` holds (it implies `RegA` and the act' hypotheses of `norm_mlp_adam_eps0_limit`) "
               "and |tanh y| ≥ 1/2 for y ≥ 1 (`tanh_eps0_hyps`, `ActLower.half_le_abs_tanh`)."),
    terms=(),
    lean_identity=f"""
{_HPAR}
  {_TANH_C}
  Programs.AdamMlp.Reg c.adam ∧
    ∃ y₀ m : ℝ, 0 < m ∧ ((∀ y, y₀ ≤ y → m ≤ |c.act y|) ∨ ∀ y, y ≤ y₀ → m ≤ |c.act y|)
""",
)

_RELU_HYP = ("act = `Ops.relu`, act' = 1[· > 0] = `NonSmooth.heav` (relu'(0) = 0 as torch), ℓ' Lipschitz and nonzero at "
             "the limit outputs f*_t = E[v*_t relu(h2*_t)] of the program (t < T; implied by ℓ' never 0, as for the "
             "logistic loss), η ≠ 0 or η_G ≠ 0 (a proof device, `sep_cond`: not both frozen; at η = η_G = 0 nothing "
             "trains and the limit is the initial forward pass, not excluded by theory), γ ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε_Adam > 0, any T")


def dl_star_n(q: str, v: str = "c") -> str:
    """ℓ' of the network v nonzero at the limit outputs f*_t (t < T) of the program q."""
    us, zs = _us(q), _zs(q)
    return (f"(∀ t : ℕ, t < T → {v}.dl (∫ ξ, {P}.vv {q} {us} {zs} t * {v}.act ({P}.h2 {q} {us} {zs} t) "
            f"∂(Programs.stdPi ({P}.K T))) ≠ 0)")


def _relu_hyp_l(hne: str) -> str:
    return ("c.act = Ops.relu → c.dact = Programs.GenX.NonSmooth.heav → Programs.GenX.Lip c.dl → " + hne +
            " → (c.η ≠ 0 ∨ c.ηG ≠ 0) → c.γ ≠ 0 → 0 ≤ c.β₁ → c.β₁ < 1 → 0 < c.β₂ → c.β₂ < 1 → 0 < c.εAdam →")


RELU_HYP_L = _relu_hyp_l(dl_star_n("c"))
# ε_norm = 0: the no-atom argument runs on the clipped programs `clip c δ` for small floors, so ℓ' ≠ 0 is asked at
# their limit outputs for all δ ≤ δ₁.
RELU_HYP_L0 = _relu_hyp_l(f"(∃ δ₁ : ℝ, 0 < δ₁ ∧ ∀ δ : ℝ, 0 < δ → δ ≤ δ₁ → {dl_star_n(_CLIP)[1:-1]})")
_RELU_DEVICES = ("The no-atom hypothesis is a sufficient proof device, not a claim that the limit fails without it. "
                 "ℓ' ≠ 0 at the limit outputs (excluding, e.g., the squared loss with a limit output at its target), "
                 "η ≠ 0 or η_G ≠ 0 and 0 ≤ β₁ are used only to prove it; γ ≠ 0 is "
                 "used by it (γ = 0 makes x1_0 ≡ 0 and h2*_0 ≡ 0, an atom at 0; not formalized). ")

NORM_MLP_ADAM_RELU_NULL_TOP = Claim(
    name="norm_mlp_adam_relu_null_top",
    used_by=("discharges the no-atom hypothesis (`KinkFree` of e = step(var 0), `kinkFree_step_iff`) of "
             "`norm_mlp_adam_pw_limit` for relu, for every program scale and so for `clip c δ` at every δ > 0 "
             "(`norm_mlp_adam_relu_eps0_limit`)"),
    statement=("For a program p of `norm_mlp_adam_t_steps_executed` with ANY norm scale (every hypothesis is on p, "
               "`NormAdamExec.Cfg` with its scale: the network's program or `clip c δ`): `NormAdamExec.RegA p` (the "
               "scale Lipschitz and positive), " + _RELU_HYP + ". Then for the constructed pair the limit "
               "pre-activations h1*_r (r < T) and h2*_t (t ≤ T) have no atom at 0 (`NormAdamExec.NullTop`). " +
               _RELU_DEVICES + "Proof: the nonzero pivots (`relu_piv_all`) make h2*_t affine "
               "and the level sets of h1*, g* null along a Gaussian coordinate (`Proofs/NormAdam/ReluNull.lean`)."),
    terms=(),
    lean_identity=f"""
∀ (p : {P}.Cfg) (T : ℕ), {P}.RegA p → p.act = Ops.relu → p.dact = Programs.GenX.NonSmooth.heav →
  {dl_star_n("p", "p")} → (p.η ≠ 0 ∨ p.ηG ≠ 0) → p.γ ≠ 0 → 0 ≤ p.β₁ → p.β₁ < 1 → {P}.NullTop p T
""",
)

NORM_MLP_ADAM_RELU_LIMIT = Claim(
    name="norm_mlp_adam_relu_limit",
    used_by=("the infinite-width limit of T executed μP Adam steps of a relu network with an RMS normalisation and "
             "a trained gain, with no atom hypothesis (only the ranges of `norm_mlp_adam_relu_null_top`, which "
             "include ℓ' ≠ 0 at the limit outputs): the engine's μP Adam rules keep its training finite and width-independent "
             "(validation: tests/test_claims_norm_adam.py)"),
    statement=("The instance of `norm_mlp_adam_pw_limit` with e = step(var 0) whose no-atom hypothesis is "
               "`norm_mlp_adam_relu_null_top` (for the network's program, ε_norm > 0): the network of "
               "`norm_mlp_adam_t_steps_executed` with " + _RELU_HYP + " and ε_norm > 0. Conclusions and proof as "
               "`norm_mlp_adam_pw_limit`. " + _RELU_DEVICES + "ε_norm = 0: `norm_mlp_adam_relu_eps0_limit`. "
               "Trained on the single input x0 = (1, 0), batch 1."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {RELU_HYP_L} 0 < c.εNorm →
  {_LIMITS}
""",
)

NORM_MLP_ADAM_RELU_EPS0_LIMIT = Claim(
    name="norm_mlp_adam_relu_eps0_limit",
    used_by=("the relu limit of `norm_mlp_adam_relu_limit` without the norm epsilon: the engine's μP Adam rules keep "
             "the training of a relu network with an exact RMS normalisation (ε_norm = 0) finite and "
             "width-independent"),
    statement=("The instance of `norm_mlp_adam_pw_eps0_limit` with e = step(var 0): the network of "
               "`norm_mlp_adam_t_steps_executed` with " + _RELU_HYP + " and ε_norm ≥ 0 (ε_norm = 0 included). relu "
               "meets the half-line bound (|relu y| ≥ 1 for y ≥ 1, y₀ = m = 1) and the no-atom hypothesis holds for "
               "every clipped program `clip c δ` (`norm_mlp_adam_relu_null_top` at p = `clip c δ`), "
               "so here ℓ' ≠ 0 is asked at the limit outputs of `clip c δ` for all small floors 0 < δ ≤ δ₁ (the "
               "programs the no-atom argument runs on; these are not the network's own outputs when the clip is "
               "active, so ℓ' never 0 is the only discharge proved). Conclusion and route as `norm_mlp_adam_pw_eps0_limit`. " + _RELU_DEVICES + "Trained on the single input x0 = (1, 0), batch 1."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {RELU_HYP_L0} 0 ≤ c.εNorm →
  {_EPS0}
""",
)

NORM_MLP_ADAM_RELU_LOGISTIC = Claim(
    name="norm_mlp_adam_relu_logistic",
    used_by=("non-vacuity of `norm_mlp_adam_relu_limit` and `norm_mlp_adam_relu_eps0_limit`: relu with the logistic "
             "loss meets their function hypotheses"),
    statement=("For c = `NormAdamExec.reluCfg` (relu, 1[· > 0], `GenX.dlogistic`, η, β₁, β₂, ε_Adam, ε_norm, γ, η_G): "
               "act = relu, act' = heav, ℓ' Lipschitz and never 0 (so nonzero at every limit output), so both limits "
               "hold for every η, η_G with η ≠ 0 or η_G ≠ 0, γ ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε_Adam > 0 and ε_norm (> 0, resp. ≥ 0)."),
    terms=(),
    lean_identity=f"""
∀ η β₁ β₂ εA εN γ ηG : ℝ,
  let c := {P}.reluCfg η β₁ β₂ εA εN γ ηG
  c.act = Ops.relu ∧ c.dact = Programs.GenX.NonSmooth.heav ∧ Programs.GenX.Lip c.dl ∧ ∀ f, c.dl f ≠ 0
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

CLAIMS: tuple[Claim, ...] = (
    NORM_MLP_ADAM_T_STEPS_EXECUTED,
    NORM_MLP_ADAM_OUTER_CONSISTENT,
    NORM_MLP_ADAM_PW_LIMIT,
    NORM_MLP_ADAM_T_STEPS_LIMIT,
    NORM_MLP_ADAM_PIVOTS,
    NORM_MLP_ADAM_TANH_LOGISTIC,
    NORM_MLP_ADAM_SIGMOID_LOGISTIC,
    NORM_MLP_ADAM_PW_EPS0_LIMIT,
    NORM_MLP_ADAM_EPS0_LIMIT,
    NORM_MLP_ADAM_TANH_EPS0,
    NORM_MLP_ADAM_RELU_NULL_TOP,
    NORM_MLP_ADAM_RELU_LIMIT,
    NORM_MLP_ADAM_RELU_EPS0_LIMIT,
    NORM_MLP_ADAM_RELU_LOGISTIC,
    NORM_MLP_ADAM_MOMENTS_EXECUTED,
    NORM_MLP_ADAM_PARAMETERS_EXECUTED,
    NORM_MLP_ADAM_GRADIENT_FACTORIZATION,
)

__all__ = claim_exports(globals())
