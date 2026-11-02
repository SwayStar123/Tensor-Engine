"""Adam training limits with relu (non-smooth) activations on n x n hidden matrices.

Lean: statements generated into `formal/TensorEngine/Generated/AdamRelu.lean`; proofs in
`formal/TensorEngine/Proofs/AdamRelu.lean` (lemmas under `formal/TensorEngine/Proofs/AdamRelu/`).
Formalization round 4.

The network is that of `adam_limit.py` (x -> <v, act(W act(U x)/sqrt(n))>_n, readout multiplier 1/n, trained on one
input by the shipped Adam with the muP learning rates / epsilons of that gauge) with act = relu and act' = 1[. > 0]
(torch's backward, relu'(0) = 0): the configuration `Programs.AdamRelu.rcfg dl eta b1 b2 eps` of
`Programs.AdamMlp.Cfg`. The executed identity of `adam_mlp_t_steps_executed` holds for every configuration, so
it is the identity of this network too (tests/test_claims_adam_relu.py checks it against the shipped optimizer).
Round 5: the no-atom hypothesis on the limit first-layer pre-activations is discharged for every 0 <= beta1 < 1
(momentum): `adam_relu_null_h1`, `adam_relu_t_steps_limit_momentum`, `adam_relu_logistic` (lemmas in
`Proofs/AdamRelu/MomZero.lean`, `NullMom.lean`, `Momentum.lean`).
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "AdamRelu"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AdamRelu.Cfg", "TensorEngine.Proofs.Programs.Adam.Limit")
EXTRA_THEOREMS: tuple[str, ...] = ()

AR = "Programs.AdamRelu"
GX = "Programs.GenX"


def _c(dl="dl", eta="η", b1="β₁", b2="β₂", eps="ε"):
    return f"({AR}.rcfg {dl} {eta} {b1} {b2} {eps})"


_NET = ("Network: f = ⟨v, relu(W relu(U x)/√n)⟩_n (`GenX.netOut`, U : n × 2, W : n × n, v : n) trained on x0 = (1, 0) "
        "by T steps of the shipped Adam with the μP lr / eps of `adam_mlp_t_steps_limit` (`AdamMlp.run` of "
        "`AdamRelu.rcfg dl η β₁ β₂ ε`: act = `Ops.relu`, act' = 1[· > 0] = `NonSmooth.heav` = `Ops.reluVjp 1`, "
        "relu'(0) = 0 as torch; ℓ' = dl); exact at every width (`adam_mlp_t_steps_executed`). The ideal program "
        "replaces every outer average of the Adam update by its limit F_t / G_t (`AdamMlp.Fstar`, `Gstar`, "
        "`AdamMlp.consistent_star`); relu' enters as unit steps of h1_r and h2_r, so its nonlinearities are piecewise "
        "(`NonSmooth.PExpr`), not pseudo-Lipschitz. LINK TO TORCH (not proved): the Lean run uses hand-coded "
        "gradients (`GenX.netGradU/W/V`, act' = heav) whose `HasDerivAt` identification excludes the relu kink; "
        "relu'(0) = 0 is a definition matching torch's convention, checked numerically (tests/test_claims_adam_relu.py, "
        "n = 64, one seed) and by torch.relu's autograd giving 0 at 0.")


_NET_REF = "Network, optimizer and ideal program of `adam_relu_outer_pair`."

ADAM_RELU_OUTER_PAIR = Claim(
    name="adam_relu_outer_pair",
    used_by=("makes `adam_relu_t_steps_limit` a statement about a program that exists: the limit outer functions of "
             "the relu Adam program"),
    statement=(_NET + " Hypotheses: ℓ' Lipschitz, 0 < β₂ < 1, ε > 0 (no condition on β₁, η, T). Then the pair of limit "
               "outer functions (Fstar, Gstar) of `adam_outer_consistent` is Lipschitz (`OuterPL`) and CONSISTENT "
               "(Fs_t(a) = E[Uf_t(a ⊙ X1_(<t)) X1_t], Gs_t(b) = E[Uf_t(Δ_(<t) ⊙ b) Δ_t] over the limit row): the "
               "instance of `adam_outer_consistent` with act' = relu' = step(var 0). The rows x1_r = relu(h1_r) and "
               "δh2_r = ℓ'(f) v_r relu'(h2_r) are unbounded and discontinuous but piecewise expressions of the limit "
               "row map (no atom condition), square integrable."),
    terms=(),
    lean_identity=f"""
∀ (dl : ℝ → ℝ) (η β₁ β₂ ε : ℝ) (T : ℕ), Programs.GenX.Lip dl → 0 < β₂ → β₂ < 1 → 0 < ε →
  Programs.AdamMlp.OuterPL (Programs.AdamMlp.Fstar {_c()} T) ∧ Programs.AdamMlp.OuterPL (Programs.AdamMlp.Gstar {_c()} T) ∧
    Programs.AdamMlp.Consistent {_c()} T (Programs.AdamMlp.Fstar {_c()} T) (Programs.AdamMlp.Gstar {_c()} T)
""",
)

_ULT = (f"(Programs.AdamMlp.uStar {_c()} T (Programs.AdamMlp.Fstar {_c()} T) (Programs.AdamMlp.Gstar {_c()} T) ξ)")
_ZST = (f"(Programs.AdamMlp.zStar {_c()} T (Programs.AdamMlp.Fstar {_c()} T) (Programs.AdamMlp.Gstar {_c()} T) ξ)")

def dl_star(eps="ε"):
    """ℓ' nonzero at the limit outputs f*_t = E[v*_t relu(h2*_t)] (t < T) of the constructed pair."""
    c, P = _c(eps=eps), "Programs.AdamMlp"
    U = f"({P}.uStar {c} T ({P}.Fstar {c} T) ({P}.Gstar {c} T) ξ)"
    Z = f"({P}.zStar {c} T ({P}.Fstar {c} T) ({P}.Gstar {c} T) ξ)"
    return f"(∀ t < T, dl (∫ ξ, {P}.vv {c} {U} {Z} t * {c}.act ({P}.h2 {c} {U} {Z} t) ∂(Programs.stdPi ({P}.K T))) ≠ 0)"


_DL_STAR = dl_star()
_DL_TEXT = ("ℓ'(f*_t) ≠ 0 at the limit outputs f*_t = E[v*_t relu(h2*_t)], t < T (implied by ℓ' never 0; a proof "
            "device, checkable only through ℓ' never 0 or at t = 0 (f*_0 = 0), so for T ≥ 2 and an ℓ' with a zero no "
            "instance is proved)")
_HYP = f"Programs.GenX.Lip dl → {_DL_STAR} → η ≠ 0 → 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < ε"

ADAM_RELU_NULL_H2 = Claim(
    name="adam_relu_null_h2",
    used_by=("the h2 half of the no-atom hypothesis (`AdamMlp.KinkFree`) of `adam_mlp_pw_limit` for relu; its pivots "
             "are the slopes the no-atom proof of h1* (`adam_relu_null_h1`) reads"),
    statement=(_NET_REF + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + ", η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0. Then for "
               "the constructed pair (Fstar, Gstar) (`adam_relu_outer_pair`) and every t ≤ T the limit pre-activation "
               "h2*_t = Z_(fI t) − η Fs_t(…) has no atom at 0 (P(h2*_t = 0) = 0 under the limit law): it is affine in "
               "the coordinate of the forward use of W at step t with slope its limit pivot, nonzero by "
               "`AdamRelu.relu_piv_all`."),
    terms=(),
    lean_identity=f"""
∀ (dl : ℝ → ℝ) (η β₁ β₂ ε : ℝ) (T : ℕ), {_HYP} →
  ∀ t ≤ T, Programs.stdPi (Programs.AdamMlp.K T) {{ξ | Programs.AdamMlp.h2 {_c()} {_ULT} {_ZST} t = 0}} = 0
""",
)


def _concl(c):
    P = "Programs.AdamMlp"
    U = f"({P}.uStar {c} T ({P}.Fstar {c} T) ({P}.Gstar {c} T) ξ)"
    Z = f"({P}.zStar {c} T ({P}.Fstar {c} T) ({P}.Gstar {c} T) ξ)"
    return f"""(∀ t ≤ T, Programs.InProb.ToConst (M := {P}.K T + 1) (fun n Ws => {GX}.netOut {c}.act
      ({P}.run {c} ({P}.init {c} T Ws) t).W ({P}.run {c} ({P}.init {c} T Ws) t).U ({P}.run {c} ({P}.init {c} T Ws) t).v
        {P}.x0)
    (∫ ξ, {P}.vv {c} {U} {Z} t * {c}.act ({P}.h2 {c} {U} {Z} t) ∂(Programs.stdPi ({P}.K T)))) ∧
  (∀ {{D : ℕ}} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ),
    Limits.PseudoLipschitz f L 1 →
    Programs.InProb.ToConst (M := {P}.K T + 1)
      (fun n Ws => (∑ i, f fun d => {P}.netQ {c} T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => {P}.trainQ {c} (sel d).1 (sel d).2 {U} {Z}) ∂(Programs.stdPi ({P}.K T))))"""


_CONCL_TEXT = ("Conclusions: (1) for every t ≤ T the executed output f_t after t Adam steps converges in probability "
               "to E[v*_t relu(h2*_t)] over the limit rows (`AdamMlp.uStar`, `zStar` of the ideal program of the pair "
               "(Fstar, Gstar), ξ ~ N(0, I_(K T))); (2) every degree-1 pseudo-Lipschitz average (1/n) Σ_i f(q(row i)) "
               "of the network's trained quantities q ∈ {netH1, relu(netH1), netH2, v, netDelta2 : t ≤ T} "
               "(`AdamMlp.netQ`) converges in probability to E f(q(limit row)) (`trainQ`). The network starts from the "
               "program's Gaussian arrays (`AdamMlp.init`); iid N(0, 1) weights: `adam_relu_t_steps_network_law`. "
               "ε → 0 (pure sign) is excluded. ")

ADAM_RELU_T_STEPS_LIMIT = Claim(
    name="adam_relu_t_steps_limit",
    used_by=("validation (tests/test_claims_adam_relu.py): the infinite-width limit of T executed μP Adam steps "
             "(entrywise, with ε) of a relu MLP with an n x n hidden matrix exists and is the ideal NETSOR⊤+ "
             "program's limit (Tensor Programs IVb with the non-smooth activation): under the engine's μP Adam "
             "rules the training dynamics of a hidden matrix have a finite width-independent limit; that the limit "
             "moves is checked numerically"),
    statement=(_NET_REF + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + "; η ≠ 0; 0 ≤ β₁ < 1; 0 < β₂ < 1; ε > 0; and NO "
               "ATOM AT 0 of the limit first-layer pre-activations: P(h1*_r = 0) = 0 for every r < T under the limit "
               "law of the ideal program of the constructed pair (proved for every 0 ≤ β₁ < 1 by "
               "`adam_relu_null_h1`, so `adam_relu_t_steps_limit_momentum` is this theorem without the hypothesis). "
               "The no-atom condition of h2* is `adam_relu_null_h2`; the pair exists (`adam_relu_outer_pair`). The "
               "instance of `adam_mlp_pw_limit` with act' = relu' = step(var 0) (`AdamMlp.noKink_step_var`). "
               + _CONCL_TEXT),
    terms=(),
    lean_identity=f"""
∀ (dl : ℝ → ℝ) (η β₁ β₂ ε : ℝ) (T : ℕ), {_HYP} →
  (∀ r < T, Programs.stdPi (Programs.AdamMlp.K T) {{ξ | Programs.AdamMlp.h1 {_c()} {_ULT} {_ZST} r = 0}} = 0) →
  {_concl(_c())}
""",
)

ADAM_RELU_T_STEPS_LIMIT_BETA0 = Claim(
    name="adam_relu_t_steps_limit_beta0",
    used_by=("non-vacuity of `adam_relu_t_steps_limit`: Adam without momentum (β₁ = 0, RMSProp-like second "
             "moment with bias correction) on the relu MLP, no atom hypothesis (the remaining limit condition is "
             "ℓ'(f*_t) ≠ 0, t < T: automatic for ℓ' never 0, at T = 1 it is ℓ'(0) ≠ 0)"),
    statement=(_NET_REF + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + "; η ≠ 0; β₁ = 0; 0 < β₂ < 1; ε > 0. Then the "
               "conclusions of `adam_relu_t_steps_limit` hold with no atom hypothesis (`NullRelu.null_h1_beta0`: with "
               "β₁ = 0, h1* is frozen on {h1* ≤ 0} and strictly monotone in the Gaussian coordinate of the transposed "
               "use on {h1* > 0}, `ratio_inj`). " + _CONCL_TEXT),
    terms=(),
    lean_identity=f"""
∀ (dl : ℝ → ℝ) (η β₁ β₂ ε : ℝ) (T : ℕ), Programs.GenX.Lip dl → {_DL_STAR} → η ≠ 0 → β₁ = 0 →
  0 < β₂ → β₂ < 1 → 0 < ε →
  {_concl(_c())}
""",
)

ADAM_RELU_LOGISTIC_BETA0 = Claim(
    name="adam_relu_logistic_beta0",
    used_by=("the β₁ = 0 relu limit with the logistic loss, stated with no hypothesis beyond the hyperparameter "
             "ranges (η ≠ 0, 0 < β₂ < 1, ε > 0; ℓ' never 0 gives ℓ'(f*_t) ≠ 0)"),
    statement=(_NET_REF + " Instance of `adam_relu_t_steps_limit_beta0` with ℓ(f) = log(1 + e^(−f)), ℓ' = `GenX.dlogistic` "
               "(Lipschitz, never 0: ℓ'(f) = −(1 + e^f)⁻¹ < 0) and β₁ = 0. Hypotheses: η ≠ 0, 0 < β₂ < 1, ε > 0. "
               "Conclusions as in `adam_relu_t_steps_limit_beta0`. "),
    terms=(),
    lean_identity=f"""
∀ (η β₂ ε : ℝ) (T : ℕ), η ≠ 0 → 0 < β₂ → β₂ < 1 → 0 < ε →
  {_concl(_c("Programs.GenX.dlogistic", "η", "0", "β₂", "ε"))}
""",
)

_H1NULL = (f"(∀ r ≤ T, Programs.stdPi (Programs.AdamMlp.K T) {{ξ | Programs.AdamMlp.h1 {_c()} {_ULT} {_ZST} r = 0}} "
           f"= 0)")

ADAM_RELU_NULL_H1 = Claim(
    name="adam_relu_null_h1",
    used_by=("discharges the no-atom hypothesis of `adam_relu_t_steps_limit` (the h1 half of `KinksOK`) for every "
             "0 ≤ β₁ < 1, i.e. Adam with momentum; with `adam_relu_null_h2` (h2 half) it makes "
             "`adam_relu_t_steps_limit_momentum` free of atom hypotheses"),
    statement=(_NET_REF + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + ", η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0. Then "
               "for every r ≤ T the limit first-layer pre-activation h1*_r of the ideal program of the constructed pair "
               "has no atom at 0: P(h1*_r = 0) = 0 under ξ ~ N(0, I_(K T)). With momentum h1* keeps moving after its "
               "row became inactive (the first moment is nonzero while relu'(h1) = 0), so the β₁ = 0 argument "
               "(`adam_relu_t_steps_limit_beta0`) does not apply; the proof uses the frozen-history trajectory "
               "(`AdamRelu.traj`, `frz_null`) and relu' ∈ {0, 1} with relu'(0) = 0 (torch's convention). Not covered: "
               "ε = 0 (pure sign; ε > 0 keeps each denominator analytic and positive); β₁ = 1."),
    terms=(),
    lean_identity=f"""
∀ (dl : ℝ → ℝ) (η β₁ β₂ ε : ℝ) (T : ℕ), {_HYP} →
  {_H1NULL}
""",
)

ADAM_RELU_T_STEPS_LIMIT_MOMENTUM = Claim(
    name="adam_relu_t_steps_limit_momentum",
    used_by=("validation (tests/test_claims_adam_relu.py): the infinite-width limit of T executed μP Adam steps "
             "WITH momentum (any 0 ≤ β₁ < 1, e.g. the shipped default β₁ = 0.9) of the relu MLP exists and is the "
             "ideal NETSOR⊤+ program's limit, with no atom hypothesis: Tensor Programs IVb for Adam with "
             "a non-smooth activation, hyperparameter ranges, ℓ' Lipschitz and ℓ'(f*_t) ≠ 0 (t < T)"),
    statement=(_NET_REF + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + "; η ≠ 0; 0 ≤ β₁ < 1; 0 < β₂ < 1; ε > 0. No atom "
               "hypothesis: the no-atom condition of h1* is `adam_relu_null_h1`, that of h2* is `adam_relu_null_h2`, "
               "the pair exists (`adam_relu_outer_pair`); this is `adam_relu_t_steps_limit` with its no-atom hypothesis "
               "discharged (it contains `adam_relu_t_steps_limit_beta0` as β₁ = 0). " + _CONCL_TEXT),
    terms=(),
    lean_identity=f"""
∀ (dl : ℝ → ℝ) (η β₁ β₂ ε : ℝ) (T : ℕ), {_HYP} →
  {_concl(_c())}
""",
)

ADAM_RELU_LOGISTIC = Claim(
    name="adam_relu_logistic",
    used_by=("the relu Adam limit with momentum and the logistic loss, stated with no hypothesis beyond the "
             "hyperparameter ranges (η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0; ℓ' never 0 gives ℓ'(f*_t) ≠ 0)"),
    statement=(_NET_REF + " Instance of `adam_relu_t_steps_limit_momentum` with ℓ(f) = log(1 + e^(−f)), ℓ' = "
               "`GenX.dlogistic` (Lipschitz, never 0: ℓ'(f) = −(1 + e^f)⁻¹ < 0). Hypotheses: η ≠ 0, 0 ≤ β₁ < 1, "
               "0 < β₂ < 1, ε > 0 (e.g. the shipped β = (0.9, 0.999)). Conclusions as in "
               "`adam_relu_t_steps_limit_momentum`. "),
    terms=(),
    lean_identity=f"""
∀ (η β₁ β₂ ε : ℝ) (T : ℕ), η ≠ 0 → 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < ε →
  {_concl(_c("Programs.GenX.dlogistic", "η", "β₁", "β₂", "ε"))}
""",
)

ADAM_RELU_SQUARED = Claim(
    name="adam_relu_squared",
    used_by=("non-vacuity of `adam_relu_t_steps_limit_momentum` for a loss whose ℓ' has a zero: the squared loss with "
             "a nonzero target at T = 1"),
    statement=(_NET_REF + " Instance of `adam_relu_t_steps_limit_momentum` at T = 1 with the squared loss ℓ(f) = (f − y)²/2, "
               "ℓ'(f) = f − y, target y ≠ 0 (ℓ' vanishes at f = y, so ℓ' is NOT nowhere 0). Its only hypothesis on "
               "the limit outputs is ℓ'(f*_0) ≠ 0, and f*_0 = E[ξ_1 relu(P ξ_2 − η F_0)] = 0 (v*_0 = ξ_1 and h2*_0 "
               "read independent coordinates; the integrand is odd in ξ_1, `AdamMlp.outStar_zero`), so "
               "ℓ'(f*_0) = −y ≠ 0. Hypotheses: y ≠ 0, η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0. Conclusions as in "
               "`adam_relu_t_steps_limit_momentum`. For T ≥ 2 the later limit outputs f*_t would have to avoid y "
               "(a condition on the limit, not proved for any nonzero target). "),
    terms=(),
    lean_identity=f"""
∀ (y η β₁ β₂ ε : ℝ), y ≠ 0 → η ≠ 0 → 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < ε →
  let T := 1
  {_concl(_c("(fun f => f - y)"))}
""",
)

CLAIMS: tuple[Claim, ...] = (ADAM_RELU_OUTER_PAIR, ADAM_RELU_NULL_H2, ADAM_RELU_T_STEPS_LIMIT,
                             ADAM_RELU_T_STEPS_LIMIT_BETA0, ADAM_RELU_LOGISTIC_BETA0, ADAM_RELU_NULL_H1,
                             ADAM_RELU_T_STEPS_LIMIT_MOMENTUM, ADAM_RELU_LOGISTIC, ADAM_RELU_SQUARED)

__all__ = claim_exports(globals())
