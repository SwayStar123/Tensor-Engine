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
_S = f"(Programs.NormAdam.run c ({P}.init c T Ws) t)"
_CLIP = f"({P}.clip c δ)"


def _fg(q: str) -> str:
    return f"({P}.Fstar {q} T) ({P}.Gstar {q} T)"


def _us(q: str, x: str = "ξ") -> str:
    return f"({P}.uStar {q} T {_fg(q)} {x})"


def _zs(q: str, x: str = "ξ") -> str:
    return f"({P}.zStar {q} T {_fg(q)} {x})"


_FG = _fg("c")


_PIVOTS = f"{P}.AllPivots c T {_FG}"


def _limits(q: str) -> str:
    """The output and averages of the network c converge to the limit of program q."""
    us, zs = _us(q), _zs(q)
    return f"""(∀ (t : ℕ) (hd_step_index : t ≤ T) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.matsLaw ({P}.K T + 1) n {{Ws | ε ≤ |Programs.NormAdam.outN c {_S}
      - ∫ ξ, {P}.vv {q} {us} {zs} t * c.act ({P}.h2 {q} {us} {zs} t) ∂(Programs.stdPi ({P}.K T))|}}) Filter.atTop (nhds 0)) ∧
  (∀ {{D : ℕ}} (sel : Fin D → Fin 6 × ℕ) (hd_step_index : ∀ d, (sel d).2 ≤ T) (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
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

_HPAR = """∀ (η β₁ β₂ εA εN γ ηG : ℝ) (T : ℕ), 0 < β₂ → ∀ (hf_optimizer_betas : β₂ < 1), 0 < εA →"""
# The extra hyperparameter conditions of the tanh and sigmoid pivots.
_PIV_HPAR = "η ≠ 0 → γ ≠ 0 → 0 ≤ β₁ → β₁ < 1 →"
_TANH_C = f"let c := {P}.tanhCfg η β₁ β₂ εA εN γ ηG"
_SIGMOID_C = f"let c := {P}.sigmoidCfg η β₁ β₂ εA εN γ ηG"

_NET = ("the network (`Programs.NormAdam`, `Cfg` = (act, act', ℓ', η, β₁, β₂, ε_Adam, ε_norm, γ, η_G)): "
        "f = ⟨v, act(W x1/√n)⟩_n with x1 = `Ops.rmsnormGain ε_norm g` of act(U x) (`NormAdam.x1N`, `h2N`, `outN`: "
        "`NormNet`'s network at the state's gain, readout multiplier 1/n; U : n × 2, W : n × n, v : n, "
        "per-coordinate gain g : n with initial value γ) trained on x0 = (1, 0) by T steps of the shipped Adam with "
        "the μP lr / eps of `adam_mlp_t_steps_limit` on U, v, W and lr η_G, eps ε_Adam/n on g (`NormAdam.step`, "
        "`run`; η_G = 0 freezes the gain); the gradients `NormAdam.gradU/W/V/G` are `NormNet`'s, i.e. the derivatives "
        "through the executed `Ops.rmsnormGainVjp` when act', ℓ' are derivatives (`norm_mlp_gradient_is_derivative`).")

_NETPROG = ("The network is the AdamNet net `NormAdamExec.AsNet.net` over K T + 1 independent n × n arrays "
            "(`K T = 5T + 8`: three initial slots for the rows of U, the readout v and the gain, then five slots "
            "per step t ≤ T: the events μ_t = (1/n) Σ_j act(h1_t,j)², yF_t, f_t, yB_t and "
            "τ_t = (1/n) Σ_j g_t,j δx1_t,j act(h1_t,j); matrix 0 = W_0, used forward on x1_t and transposed on "
            "δh2_t), with the norm scale s of the program `NormAdamExec.Cfg.scale` (the network's program "
            "`Cfg.ofNet c` has s = `NormNet.sN ε_norm` = 1/sqrt(max μ 0 + ε_norm), equal to the executed "
            "1/sqrt(μ + ε_norm) at every μ ≥ 0). From the arrays as weights (`NormAdamExec.init`, `initUWv`: "
            "W = matrix 0, U = [row sum of matrix 1 / √n, 0], v = row sum of matrix 2 / √n, gain γ, Adam "
            "moments 0), at every width the executed run is the net's run (`NormAdamExec.AsNet.toIR_run`: no "
            "analytic hypothesis, only that the program's scale is the executed one at the states of the run, "
            "`ScaleOK`, which holds for the network's program at every state).")

_HYP = ("act, act', ℓ' Lipschitz, act and act' bounded, 0 < β₂ < 1, ε_Adam > 0 (`AdamMlp.Reg c.adam`) and "
        "ε_norm > 0 (together `NormAdamExec.Reg` of the network's program, `reg_ofNet_iff`)")

_HYP_A = ("act and ℓ' Lipschitz, 0 < β₂ < 1, ε_Adam > 0 (`AdamMlp.RegA c.adam`) and ε_norm > 0 (together "
          "`NormAdamExec.RegA` of the network's program, `regA_ofNet`; its norm scale `NormNet.sN ε_norm` is "
          "Lipschitz and positive)")

_PWE = ("act' bounded and equal to e, a piecewise expression whose function nodes are Lipschitz "
        "(`NonSmooth.PExpr.LipWF`: Lipschitz maps and unit steps 1[κ > 0], relu'(0) = 0 as torch)")

NORM_MLP_ADAM_OUTER_CONSISTENT = Claim(
    name="norm_mlp_adam_outer_consistent",
    used_by=("the limit outer functions of `norm_mlp_adam_t_steps_limit` exist (its ideal program is well defined)"),
    statement=("For every configuration with " + _HYP_A + ", act' bounded and equal to a Lipschitz-well-formed "
               "piecewise expression e (`NonSmooth.PExpr.LipWF`: Lipschitz maps and unit steps, so act' may jump, e.g. "
               "relu' = step(var 0); a Lipschitz act' is `fnE act' (var 0)`), and every T, the limit outer functions "
               "(`NormAdamExec.Fstar`, `Gstar`: the `AdamNet.Net.Ostar` of the network's net `AsNet.net` read at h2 "
               "and at d1, with e = `fnE act' (var 0)`) are Lipschitz (`AdamMlp.OuterPL`) and CONSISTENT "
               "(`NormAdamExec.Consistent`): Fs_t(a) = E[Uf_t(a ⊙ X1_(<t)) X1_t] and "
               "Gs_t(b) = E[Uf_t(Δ_(<t) ⊙ b) Δ_t] (`Outer.outerLim` of the Adam outer forms `AdamMlp.QF`, `QG`, "
               "Uf_t(p) = Σ_(s<t) adS(p_0..p_s)), where (X1_r, Δ_r) = (x1_r, δh2_r) of the limit row (`uStar`, "
               "`zStar`) of the ideal NETSOR⊤+ program built from the same pair (`idealPhi`, `idealPsi`: each outer "
               "average of the net's program replaced by Fs_t / Gs_t of the row, each average μ_t, f_t, "
               "τ_t by the program's moment); x1_r is the NORMALISED limit activation g_r act(h1_r) s(μ*_r) with the "
               "limit row's trained gain g_r and s = `NormNet.sN ε_norm`, Lipschitz for ε_norm > 0. Consistency holds "
               "with no hypothesis on Fs or Gs. act need not be bounded."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), Programs.AdamMlp.RegA c.adam →
  (∃ B, ∀ x, |c.dact x| ≤ B) → 0 < c.εNorm → e.LipWF → ∀ (hd_derivative_expression : ∀ x, e.eval ![x] = c.dact x),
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

NORM_MLP_ADAM_PW_LIMIT = Claim(
    name="norm_mlp_adam_pw_limit",
    used_by=("the act-generic limit of T executed μP Adam steps of a network with an RMS normalisation and a "
             "trained gain: `norm_mlp_adam_t_steps_limit` (Lipschitz act') is its instance, and relu' = step(var 0) "
             "is covered when its no-atom hypothesis holds (it does for relu: `norm_mlp_adam_relu_limit`)"),
    statement=("For " + _NET + " " + _NETPROG + " Hypotheses: " + _HYP_A + "; "
               + _PWE + "; NO ATOM of e along the limit pre-activations it is applied to (`NormAdamExec.KinkFree`: "
               "every step of e has P(κ(h1*_r) = 0) = 0 for r < T and P(κ(h2*_t) = 0) = 0 for t ≤ T under the limit "
               "law of the constructed pair). act need not be bounded. NO pivot or rank condition. The no-atom "
               "hypothesis is a sufficient proof device (`rowClose_expr` needs it), not a claim that the limit fails "
               "without it; without it the limit is not proved. " + _CONCL + "ε_norm = 0: `norm_mlp_adam_pw_eps0_limit`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), Programs.AdamMlp.RegA c.adam →
  (∃ B, ∀ x, |c.dact x| ≤ B) → e.LipWF → ∀ (hd_derivative_expression : ∀ x, e.eval ![x] = c.dact x), 0 < c.εNorm →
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
               "be bounded). Conclusions as `norm_mlp_adam_pw_limit`; ε_norm = 0: "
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
             "the uses of W the run reads are linearly independent in L² (with `norm_mlp_adam_tanh_logistic`, "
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
  (∀ t < T, c.dl ({P}.fLim c T {_FG} t) ≠ 0) →
  ∀ (hf_optimizer_betas : 0 ≤ c.β₁) (hf_optimizer_betas : c.β₁ < 1), {_PIVOTS}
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

NORM_MLP_ADAM_PW_EPS0_LIMIT = Claim(
    name="norm_mlp_adam_pw_eps0_limit",
    used_by=("the act-generic limit of `norm_mlp_adam_pw_limit` without the norm epsilon: the engine's μP Adam rules "
             "keep the training of a network with an exact RMS normalisation (ε_norm = 0) finite and "
             "width-independent for act' a piecewise expression; `norm_mlp_adam_eps0_limit` is its instance"),
    statement=("Hypotheses: the network of `norm_mlp_adam_pw_limit` with ε_norm ≥ 0 (ε_norm = 0 included), "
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
               "`clip c δ`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ) (e : Programs.GenX.NonSmooth.PExpr 1), Programs.AdamMlp.RegA c.adam →
  (∃ B, ∀ x, |c.dact x| ≤ B) → e.LipWF → ∀ (hd_derivative_expression : ∀ x, e.eval ![x] = c.dact x),
  ∀ (hf_norm_epsilon : 0 ≤ c.εNorm), {_HALF_LINE}
  (∃ δ₁ : ℝ, 0 < δ₁ ∧ ∀ δ : ℝ, 0 < δ → δ ≤ δ₁ →
    {P}.KinkFree {_CLIP} T e ({P}.Fstar {_CLIP} T) ({P}.Gstar {_CLIP} T)) →
  {_EPS0}
""",
)

# NetLaw consumes the untagged fragments too.
_EPS0_NORM = EPS0_HYPS.replace("0 ≤ c.εNorm →", "∀ (hf_norm_epsilon : 0 ≤ c.εNorm),")

NORM_MLP_ADAM_EPS0_LIMIT = Claim(
    name="norm_mlp_adam_eps0_limit",
    used_by=("the infinite-width limit of `norm_mlp_adam_t_steps_limit` without the norm epsilon: the engine's μP "
             "Adam rules keep the training of a network with an exact RMS normalisation (ε_norm = 0) finite and "
             "width-independent"),
    statement=("The instance of `norm_mlp_adam_pw_eps0_limit` with the step-free expression e = `fnE act' (var 0)` "
               "(no kink, so its no-atom hypothesis holds for every δ): ε_norm ≥ 0, `AdamMlp.RegA c.adam`, act' "
               "bounded and Lipschitz (act need not be bounded), act bounded away from 0 on a half-line. Conclusion "
               "as `norm_mlp_adam_pw_eps0_limit`; relu: `norm_mlp_adam_relu_eps0_limit`."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {_EPS0_NORM}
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
    statement=("For a program p of `norm_mlp_adam_pw_limit` with ANY norm scale (every hypothesis is on p, "
               "`NormAdamExec.Cfg` with its scale: the network's program or `clip c δ`): `NormAdamExec.RegA p` (the "
               "scale Lipschitz and positive), " + _RELU_HYP + ". Then for the constructed pair the limit "
               "pre-activations h1*_r (r < T) and h2*_t (t ≤ T) have no atom at 0 (`NormAdamExec.NullTop`). " +
               _RELU_DEVICES + "Proof: the nonzero pivots (`relu_piv_all`) make h2*_t affine "
               "and the level sets of h1*, g* null along a Gaussian coordinate (`Proofs/NormAdam/ReluNull.lean`)."),
    terms=(),
    lean_identity=f"""
∀ (p : {P}.Cfg) (T : ℕ), {P}.RegA p →
  ∀ (hd_relu_activation : p.act = Ops.relu) (hd_relu_derivative : p.dact = Programs.GenX.NonSmooth.heav),
  {dl_star_n("p", "p")} → (p.η ≠ 0 ∨ p.ηG ≠ 0) → p.γ ≠ 0 →
  ∀ (hf_optimizer_betas : 0 ≤ p.β₁) (hf_optimizer_betas : p.β₁ < 1), {P}.NullTop p T
""",
)

def _relu_norm(hyp: str) -> str:
    return (hyp.replace("c.act = Ops.relu → c.dact = Programs.GenX.NonSmooth.heav →",
                        "∀ (hd_relu_activation : c.act = Ops.relu) (hd_relu_derivative : c.dact = Programs.GenX.NonSmooth.heav),")
            .replace("0 ≤ c.β₁ → c.β₁ < 1 →", "∀ (hf_optimizer_betas : 0 ≤ c.β₁) (hf_optimizer_betas : c.β₁ < 1),")
            .replace("c.β₂ < 1 →", "∀ (hf_optimizer_betas : c.β₂ < 1),"))


NORM_MLP_ADAM_RELU_LIMIT = Claim(
    name="norm_mlp_adam_relu_limit",
    used_by=("the infinite-width limit of T executed μP Adam steps of a relu network with an RMS normalisation and "
             "a trained gain, with no atom hypothesis (only the ranges of `norm_mlp_adam_relu_null_top`, which "
             "include ℓ' ≠ 0 at the limit outputs): the engine's μP Adam rules keep its training finite and width-independent "
             "(validation: tests/test_claims_norm_adam.py)"),
    statement=("The instance of `norm_mlp_adam_pw_limit` with e = step(var 0) whose no-atom hypothesis is "
               "`norm_mlp_adam_relu_null_top` (for the network's program, ε_norm > 0): the network of "
               "`norm_mlp_adam_pw_limit` with " + _RELU_HYP + " and ε_norm > 0. Conclusions and proof as "
               "`norm_mlp_adam_pw_limit`. " + _RELU_DEVICES + "ε_norm = 0: `norm_mlp_adam_relu_eps0_limit`. "
               "Trained on the single input x0 = (1, 0), batch 1."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {_relu_norm(RELU_HYP_L)} 0 < c.εNorm →
  {_LIMITS}
""",
)

NORM_MLP_ADAM_RELU_EPS0_LIMIT = Claim(
    name="norm_mlp_adam_relu_eps0_limit",
    used_by=("the relu limit of `norm_mlp_adam_relu_limit` without the norm epsilon: the engine's μP Adam rules keep "
             "the training of a relu network with an exact RMS normalisation (ε_norm = 0) finite and "
             "width-independent"),
    statement=("The instance of `norm_mlp_adam_pw_eps0_limit` with e = step(var 0): the network of "
               "`norm_mlp_adam_pw_limit` with " + _RELU_HYP + " and ε_norm ≥ 0 (ε_norm = 0 included). relu "
               "meets the half-line bound (|relu y| ≥ 1 for y ≥ 1, y₀ = m = 1) and the no-atom hypothesis holds for "
               "every clipped program `clip c δ` (`norm_mlp_adam_relu_null_top` at p = `clip c δ`), "
               "so here ℓ' ≠ 0 is asked at the limit outputs of `clip c δ` for all small floors 0 < δ ≤ δ₁ (the "
               "programs the no-atom argument runs on; these are not the network's own outputs when the clip is "
               "active, so ℓ' never 0 is the only discharge proved). Conclusion and route as `norm_mlp_adam_pw_eps0_limit`. " + _RELU_DEVICES + "Trained on the single input x0 = (1, 0), batch 1."),
    terms=(),
    lean_identity=f"""
∀ (c : Programs.NormAdam.Cfg) (T : ℕ), {_relu_norm(RELU_HYP_L0)} ∀ (hf_norm_epsilon : 0 ≤ c.εNorm),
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
    used_by=("the moment clauses of the executed run that `NormAdamExec.AsNet.toIR_run` identifies with the net's, "
             "for an arbitrary start with zero Adam moments"),
    statement=("Exact at every width and every parameter value. For the norm network "
               "x1 = g act(Ux)/sqrt(ms(act(Ux)) + ε_norm), with trained gain g, `NormAdam.run` applies the "
               "executed gradients `NormAdam.gradU/W/V/G` and shipped Adam's EMA, bias correction, and μP "
               "learning-rate/epsilon placement. From zero accumulators, after every t its eight stored first/second "
               "moments for U, W, v and g are exactly the EMAs of the complete entrywise gradient history."),
    terms=(),
    lean_identity="""
∀ (c : Programs.NormAdam.Cfg) {n : ℕ} (S₀ : Programs.NormAdam.Net n),
  ∀ (hd_zero_state : Programs.NormAdam.zeroMoments S₀), ∀ t : ℕ,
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
               "run; the net identity is `NormAdamExec.AsNet.toIR_run`."),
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
    used_by=("the row functions and outer-average events of the net of `norm_mlp_adam_pw_limit`"),
    statement=("Exact at every finite width and every parameter value, without distributional or analytic "
               "hypotheses. The RMS statistic in the executed normalised MLP is the empirical second moment "
               "of its activation rows. Its U, v and gain gradients are width-scaled row functions, and its W "
               "gradient is a width-scaled outer product of a left backprop row and a right normalised-activation "
               "row: the moments and outer events of the net of `norm_mlp_adam_pw_limit`."),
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
