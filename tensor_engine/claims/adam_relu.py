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


_NET = ("Network: x ↦ f = ⟨v, relu(W relu(U x)/√n)⟩_n (`GenX.netOut`, U : n × 2, W : n × n, v : n), trained on x0 = "
        "(1, 0) by T steps of the shipped Adam with the μP learning rates and epsilons of `adam_mlp_t_steps_limit` "
        "(`AdamMlp.run` of the configuration `AdamRelu.rcfg dl η β₁ β₂ ε`: act = `Ops.relu`, act' = 1[· > 0] = "
        "`NonSmooth.heav` = `Ops.reluVjp 1`, i.e. relu'(0) = 0 as torch; ℓ' = dl). Its executed program is exact at "
        "every width (`adam_mlp_t_steps_executed`, any act and act'). Ideal program: the NETSOR⊤+ program in which "
        "every outer average (1/n) Σ_j Q(R_i, R_j) of the Adam update is replaced by its limit F_t / G_t of the row "
        "(`AdamMlp.Fstar`, `Gstar`, consistent by `AdamMlp.consistent_star`); its nonlinearities contain relu' as "
        "unit steps of the pre-activations h1_r (in the Adam history of the first layer) and h2_r (in δh2_r), so "
        "they are piecewise (`NonSmooth.PExpr`), not pseudo-Lipschitz. LINK TO TORCH (not proved): the Lean run "
        "uses hand-coded gradients (`GenX.netGradU/W/V` with act' = heav), and the `HasDerivAt` identification of "
        "these with the derivative of the loss excludes the relu kink; relu'(0) = 0 is a definition matching torch's "
        "convention. That the Lean run is the run of torch autograd + the shipped optimizer rests on the numerical "
        "test tests/test_claims_adam_relu.py (n = 64, one seed) and on a check that torch.relu's autograd gives 0 at "
        "0.")

ADAM_RELU_OUTER_PAIR = Claim(
    name="adam_relu_outer_pair",
    used_by=("makes `adam_relu_t_steps_limit` a statement about a program that exists: the limit outer functions of "
             "the relu Adam program"),
    statement=(_NET + " Hypotheses: ℓ' Lipschitz, 0 < β₂ < 1, ε > 0 (no condition on β₁, η, T). Then the pair of limit "
               "outer functions (Fstar, Gstar) of `adam_outer_consistent`, constructed by recursion over the events "
               "from the limit of the program defined by the earlier ones, is Lipschitz (`OuterPL`) and CONSISTENT "
               "(Fs_t(a) = E[Uf_t(a ⊙ X1_(<t)) X1_t], Gs_t(b) = E[Uf_t(Δ_(<t) ⊙ b) Δ_t] over the limit row). "
               "The instance of `adam_outer_consistent` with act' = relu' = step(var 0): the rows of the outer "
               "averages, x1_r = relu(h1_r) and δh2_r = ℓ'(f) v_r relu'(h2_r), are unbounded and discontinuous, but "
               "they are piecewise expressions of the limit row map (no atom condition), which is measurable with "
               "polynomial growth (`NonSmooth.pb_stG`), hence square integrable under the Gaussian, so that the limit "
               "of an outer average of the Adam form is Lipschitz in the outer row (`Outer.outerLim_pl`)."),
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
_DL_TEXT = ("ℓ'(f*_t) ≠ 0 at the limit outputs f*_t = E[v*_t relu(h2*_t)], t < T (a condition on the program's own "
            "constants; ℓ' never 0, as for the logistic loss, implies it). It is a proof device (the transposed pivot reads "
            "ℓ'(f*_t)), not claimed necessary; it is checkable only through ℓ' never 0 or at t = 0 (f*_0 = 0), so "
            "for T ≥ 2 and an ℓ' with a zero no instance is proved")
_HYP = f"Programs.GenX.Lip dl → {_DL_STAR} → η ≠ 0 → 0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < ε"

ADAM_RELU_NULL_H2 = Claim(
    name="adam_relu_null_h2",
    used_by=("the h2 half of the no-atom hypothesis (`AdamMlp.KinkFree`) of `adam_mlp_pw_limit` for relu; its pivots "
             "are the slopes the no-atom proof of h1* (`adam_relu_null_h1`) reads"),
    statement=(_NET + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + ", η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0. Then for "
               "the constructed pair (Fstar, Gstar) (`adam_relu_outer_pair`) and every t ≤ T the limit pre-activation "
               "h2*_t = Z_(fI t) − η Fs_t(…) has no atom at 0 (P(h2*_t = 0) = 0 under the limit law). Proof: h2*_t is "
               "affine in the coordinate of the forward use of W at step t with slope its limit pivot, the other terms "
               "reading earlier coordinates only (`stdPi_zero_null_of_affine`); that pivot is nonzero "
               "(`AdamRelu.relu_piv_all`): each pivot is the L² norm of the Gram-Schmidt residual "
               "(`NonSmooth.pivot_ne_pw`), nonzero because the residual is nonzero on a set of positive Gaussian "
               "measure, by Fubini over the coordinate of the previous use (`stdPi_pos_of_sections`): for the forward "
               "use at step t ≥ 1, along the coordinate of the transposed use at step t − 1, on {h1_(t-1) > |η| B} "
               "(positive measure, `pos_h1_R`; B bounds Adam's update) h1_t = h1_(t-1) − η adS(…, newest entry affine "
               "in the coordinate) stays positive and is a continuous function of the coordinate that is not constant, "
               "since Adam's update separates a newest gradient entry from its negative when 0 ≤ β₁ < 1 "
               "(`piv_adS_flip`); for the transposed use at step t, the input ℓ'(f*_t) v_t relu'(h2_t) (the "
               "output event reads the limit moment f*_t, a constant of the row) jumps along the coordinate of the "
               "forward use (h2_t affine in it with slope the forward pivot) on {v_t ≠ 0} ⊇ {ξ_1 > |η| B'}."),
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


_CONCL_TEXT = ("Conclusions: (1) for every t ≤ T the executed output f_t = netOut after t Adam steps converges in "
               "probability to E[v*_t relu(h2*_t)] over the limit rows (`AdamMlp.uStar`, `zStar` of the ideal "
               "program of the consistent pair (Fstar, Gstar), ξ ~ N(0, I_(K T))); (2) every degree-1 "
               "pseudo-Lipschitz average (1/n) Σ_i f(q(row i)) of the network's trained quantities q ∈ {netH1, "
               "relu(netH1), netH2, v, netDelta2 : t ≤ T} (`AdamMlp.netQ`, the executed rows by "
               "`adam_mlp_t_steps_executed`) converges in probability to E f(q(limit row)) (`trainQ` on the limit "
               "rows), e.g. the first-layer feature change ms(h1_t − h1_0). The network is initialised from the program's "
               "Gaussian arrays (`AdamMlp.init`); from iid N(0, 1) weights: `adam_relu_t_steps_network_law`. ε → 0 "
               "(pure sign) is excluded. ")

_PROOF = ("Proof: the instance of `adam_mlp_pw_limit` with act' = relu' = step(var 0), whose no-atom hypothesis is "
          "exactly P(h1*_r = 0) = 0 (r < T) and P(h2*_t = 0) = 0 (t ≤ T) (`AdamMlp.noKink_step_var`).")

ADAM_RELU_T_STEPS_LIMIT = Claim(
    name="adam_relu_t_steps_limit",
    used_by=("validation (tests/test_claims_adam_relu.py): the infinite-width limit of T executed μP Adam steps "
             "(entrywise, with ε) of a relu MLP with an n x n hidden matrix exists and is the ideal NETSOR⊤+ "
             "program's limit (Tensor Programs IVb with the non-smooth activation): under the engine's μP Adam "
             "rules the training dynamics of a hidden matrix have a finite width-independent limit; that the limit "
             "moves is checked numerically"),
    statement=(_NET + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + "; η ≠ 0; 0 ≤ β₁ < 1; 0 < β₂ < 1; "
               "ε > 0; and, for the limit pre-activations of the first layer, NO ATOM AT 0: for every r < T, "
               "P(h1*_r = 0) = 0 under the limit law of the ideal program of the constructed pair (round 4 stated "
               "it as a hypothesis on the limit; round 5 proves it for every 0 ≤ β₁ < 1 under the other hypotheses "
               "(`adam_relu_null_h1`), so `adam_relu_t_steps_limit_momentum` is this theorem with the hypothesis "
               "removed). The no-atom condition of h2* is proved (`adam_relu_null_h2`), the pair exists "
               "(`adam_relu_outer_pair`). " + _CONCL_TEXT + _PROOF),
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
    statement=(_NET + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + "; η ≠ 0; β₁ = 0; 0 < β₂ < 1; ε > 0. Then the "
               "conclusions of `adam_relu_t_steps_limit` hold with no atom hypothesis: with β₁ = 0, Adam's update of a "
               "history whose newest entry is a is a/(√(D + δa²) + ε) (D ≥ 0, δ > 0 depend on the earlier entries), "
               "strictly increasing in a (`ratio_inj`), and equal to 0 when a = 0; so h1*_(s+1) = h1*_s on "
               "{h1*_s ≤ 0} and on {h1*_s > 0} it is h1*_s − η (an injective function of the Gaussian coordinate "
               "ξ_(bI s) of the transposed use, at most one zero per section), hence by induction P(h1*_s = 0) = 0 "
               "(`NullRelu.null_h1_beta0`). " + _CONCL_TEXT + _PROOF),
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
    statement=(_NET + " Instance of `adam_relu_t_steps_limit_beta0` with ℓ(f) = log(1 + e^(−f)), ℓ' = `GenX.dlogistic` "
               "(Lipschitz, never 0: ℓ'(f) = −(1 + e^f)⁻¹ < 0) and β₁ = 0. Hypotheses: η ≠ 0, 0 < β₂ < 1, ε > 0. "
               "Conclusions as in `adam_relu_t_steps_limit_beta0`. " + _CONCL_TEXT),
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
    statement=(_NET + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + ", η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0. Then "
               "for every r ≤ T the limit first-layer pre-activation h1*_r of the ideal program of the constructed pair "
               "has no atom at 0: P(h1*_r = 0) = 0 under ξ ~ N(0, I_(K T)). Why momentum is harder than β₁ = 0: "
               "on {h1*_s ≤ 0} the newest gradient entry is 0 (relu'(h1) = 0) but the first moment is not, so "
               "h1* keeps moving after its row became inactive. Proof: (1) trajectory (pure algebra, "
               "`AdamRelu.traj`): if r is the LAST step ≤ s with h1_r > 0, the first-layer gradient history up to "
               "step s is the frozen history (g_0, …, g_(r−1), d1_r, 0, …, 0) (`frz`), so h1_(s+1) = h1_r − η "
               "Σ_(k ∈ [r, s]) adS(frozen history of length k + 1) (`frzSum`); if no step ≤ s is active, "
               "h1_(s+1) = h1_0 = ξ_0. Hence {h1_(s+1) = 0} ⊆ {ξ_0 = 0} ∪ ⋃_(r ≤ s) {h1_r > 0, h1_r − η "
               "frzSum(g_(<r); d1_r) = 0}. (2) Along the Gaussian coordinate x = ξ_(bI r) of the transposed use at "
               "step r, h1_r and g_(<r) are constant and d1_r = α + L x with L the limit pivot of that use "
               "(nonzero, `AdamRelu.relu_piv_all`), so each section is the zero set of x ↦ C − η "
               "frzSum(g; α + L x). (3) That zero set is Lebesgue-null (`AdamRelu.frz_null`): the EMA moments of "
               "a frozen history are β₁^(k−r)(M + (1 − β₁)a) and β₂^(k−r)(V + (1 − β₂)a²), M, V moments of the "
               "earlier entries (`adS_frz`). If V > 0 every summand is real-analytic in a on all of ℝ (√ of a "
               "positive analytic function; ε > 0 outside the root), and the function is not identically 0 because "
               "its values at a = 1 and a = −1 differ by 2η Σ_k β₁^(k−r)(1 − β₁)/((1 − β₁^(k+1))(√(…) + ε)) ≠ 0 "
               "(the k = r term is positive), so by the identity theorem its zero set is discrete "
               "(`AnalyticOnNhd.preimage_zero_mem_codiscrete`) hence null (`ae_restrict_le_codiscreteWithin`); "
               "if V = 0 all earlier entries are 0, so M = 0 and every summand is p_k a/(√(δ_k a²) + ε), strictly "
               "increasing (k = r) or nondecreasing (k > r): at most one zero. (4) Fubini over that coordinate "
               "(`stdPi_null_of_sections`) and a finite union. Exact, no approximation; the argument uses "
               "relu' ∈ {0, 1} with relu'(0) = 0 (torch's convention) and the fresh Gaussian coordinate of each "
               "transposed use. Not covered: ε = 0 (pure sign; ε > 0 keeps each denominator analytic and positive); "
               "β₁ = 1 (no first-moment update)."),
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
    statement=(_NET + " Hypotheses: ℓ' Lipschitz and " + _DL_TEXT + "; η ≠ 0; 0 ≤ β₁ < 1; 0 < β₂ < 1; "
               "ε > 0. No atom hypothesis (the remaining limit condition is ℓ'(f*_t) ≠ 0, t < T: automatic for ℓ' never 0, at T = 1 it is ℓ'(0) ≠ 0): the no-atom condition of h1* is `adam_relu_null_h1`, that of h2* "
               "is `adam_relu_null_h2`, the pair exists (`adam_relu_outer_pair`); "
               "this is `adam_relu_t_steps_limit` with its no-atom hypothesis discharged (and contains "
               "`adam_relu_t_steps_limit_beta0` as β₁ = 0). " + _CONCL_TEXT + _PROOF),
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
    statement=(_NET + " Instance of `adam_relu_t_steps_limit_momentum` with ℓ(f) = log(1 + e^(−f)), ℓ' = "
               "`GenX.dlogistic` (Lipschitz, never 0: ℓ'(f) = −(1 + e^f)⁻¹ < 0). Hypotheses: η ≠ 0, 0 ≤ β₁ < 1, "
               "0 < β₂ < 1, ε > 0 (e.g. the shipped β = (0.9, 0.999)). Conclusions as in "
               "`adam_relu_t_steps_limit_momentum`. " + _CONCL_TEXT),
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
    statement=(_NET + " Instance of `adam_relu_t_steps_limit_momentum` at T = 1 with the squared loss ℓ(f) = (f − y)²/2, "
               "ℓ'(f) = f − y, target y ≠ 0 (ℓ' vanishes at f = y, so ℓ' is NOT nowhere 0). Its only hypothesis on "
               "the limit outputs is ℓ'(f*_0) ≠ 0, and f*_0 = E[ξ_1 relu(P ξ_2 − η F_0)] = 0 (v*_0 = ξ_1 and h2*_0 "
               "read independent coordinates; the integrand is odd in ξ_1, `AdamMlp.outStar_zero`), so "
               "ℓ'(f*_0) = −y ≠ 0. Hypotheses: y ≠ 0, η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, ε > 0. Conclusions as in "
               "`adam_relu_t_steps_limit_momentum`. For T ≥ 2 the later limit outputs f*_t would have to avoid y "
               "(a condition on the limit, not proved for any nonzero target). " + _CONCL_TEXT),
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
