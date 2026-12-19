"""Joint width-depth limit along the depth ray (task 45): the engine's depth exponents, the alpha = 1 SGD stability and
lower bounds on the executed single-matrix pre-norm stack, the depth-coherence predicate, the init stream's scale and its
joint limit, the init backward signal, the trained two-matrix MLP stack under AdamW and the normalised (nGPT) stream.

Lean: statements generated into `formal/TensorEngine/Generated/DepthRay.lean`; proofs in `Proofs/DepthRay.lean` (one
`<claim>_identity_holds` per claim, each applying a module theorem of `Proofs/DepthRay/`)."""
from __future__ import annotations

import textwrap
from fractions import Fraction

from .core import Claim, PROBABILITY, claim_exports

AREA = "DepthRay"
LEAN_IMPORTS: tuple[str, ...] = (
    "Mathlib.Analysis.SpecialFunctions.Pow.Real", "TensorEngine.Proofs.DepthRay.AdamMlp",
    "TensorEngine.Proofs.DepthRay.DriftHalfBridge", "TensorEngine.Proofs.DepthRay.InitLimit",
    "TensorEngine.Proofs.DepthRay.Lower", "TensorEngine.Proofs.DepthRay.OneStepJoint",
    "TensorEngine.Proofs.DepthRay.Prefix", "TensorEngine.Proofs.DepthRay.SphereInit",
    "TensorEngine.Proofs.NormStreamJoint.Floor")
LEAN_OPENS = ("MeasureTheory",)

DEPTH_RAY_SGD_EXPONENTS = Claim(
    name="depth_ray_sgd_exponents",
    used_by="derive_for(prenorm_mlp_stack, SGD): the residual factor's and the hidden matrices' SGD lr depth exponents",
    statement=("With residual factor c = c0 L^-alpha and hidden-matrix SGD lr eta_W = eta0 L^(2 alpha - 1), the "
               "depth-invariant c^2 eta_W L = c0^2 eta0 holds at alpha = 1 (exponents -1, 1) and alpha = 1/2 "
               "(exponents -1/2, 0); at alpha = 1, |c| L = |c0|, and at alpha = 1/2, c^2 L = c0^2."),
    terms=(),
    constants=(("res_one", Fraction(-1)), ("lr_one", Fraction(1)),
               ("res_half", Fraction(-1, 2)), ("lr_half", Fraction(0))),
    lean_identity="""
∀ (L c0 η0 : ℝ) (hd_positive_scale_base : 0 < L),
  (c0 * L ^ {k_res_one}) ^ 2 * (η0 * L ^ {k_lr_one}) * L = c0 ^ 2 * η0 ∧
  |c0 * L ^ {k_res_one}| * L = |c0| ∧
  (c0 * L ^ {k_res_half}) ^ 2 * (η0 * L ^ {k_lr_half}) * L = c0 ^ 2 * η0 ∧
  (c0 * L ^ {k_res_half}) ^ 2 * L = c0 ^ 2
""",
)


# ---------------------------------------------------------------------------------------------------------------------
# the depth-averaged operator-norm event
# ---------------------------------------------------------------------------------------------------------------------

AVG_OPNORM_EVENT = Claim(
    name="avg_opnorm_event",
    used_by=("the operator-norm hypothesis of `prenorm_sgd_t_steps_alpha_one` and `_rho` (per-block R_l, Σ R_l <= R̄ L), "
             "discharged for the Gaussian init of the engine's hidden matrices (the 1/√n fused into `Ops.linear`)"),
    statement=("For L independent n × n standard Gaussian blocks (`Programs.matsLaw`, n > 0), every level r = t/(1 - 2a) "
               "of the a-net argument (0 < a < ½, t >= 0; per block P(‖W/√n‖ > r) <= q^n with q = (1 + 2/a)² e^(-t²/2)) and "
               "every δ > 0: with probability at least 1 - √n √(q^n)/δ, independently of L, there are R_l >= 0 with "
               "‖W_l/√n‖ <= R_l for every block and Σ_{l<L} R_l <= (r + δ) L (blocks above r contribute their Frobenius "
               "norm, whose first moment on that event is small). Instances: a = 1/10, t = 18/5, δ = ½ gives R̄ = 5 with "
               "q = 441 e^(-6.48) ≈ 0.68; a = 1/10, t = 4, δ = 1 gives R̄ = 6 with q = 441 e^-8 ≈ 0.15; the net argument "
               "cannot go below r ≈ 4.3 (true average ≈ 2: that needs the sharp operator-norm concentration, since L = 1 "
               "is covered). This is the hypothesis of the alpha = 1 SGD theorems on every ray n -> infinity, with no "
               "width-depth relation; the bound ‖W_l/√n‖ <= r for every block at once needs a union bound that grows "
               "with L. Gaussian init blocks only: nothing about trained weights."),
    terms=(),
    lean_identity="""∀ (L n : ℕ) (a t δ : ℝ) (hr_at_least_one_term : 0 < n)
    (hd_net_radius : 0 < a) (hd_net_radius : 2 * a < 1) (hd_tail_threshold : 0 ≤ t) (hd_positive_tolerance : 0 < δ),
  Programs.matsLaw L n {Ws | ¬ ∃ R : ℕ → ℝ, (∀ l, 0 ≤ R l) ∧
      (∀ w : Fin L, Programs.Stab.OpNormLe (fun i j => Programs.blk Ws w i j / Real.sqrt n) (R w)) ∧
      ∑ l ∈ Finset.range L, R l ≤ (t / (1 - 2 * a) + δ) * L}
    ≤ ENNReal.ofReal (Real.sqrt n * Real.sqrt (((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n) / δ)""",
)

# ---------------------------------------------------------------------------------------------------------------------
# T SGD steps at alpha = 1
# ---------------------------------------------------------------------------------------------------------------------

_SGD_RUN = "DepthRay.run act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t"
_SGD_ARGS = "act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t"
_SGD_CONCLUSIONS = f"""∀ t ≤ T,
  (∀ l ≤ L, Programs.ResNet.nrm (fun i => DepthRay.xRun {_SGD_ARGS} l i
      - Programs.PreNorm.netX act ε γ (c0 / L) W u l i) ≤ C) ∧
  |Programs.PreNorm.netOut act ε γ (c0 / L) L ({_SGD_RUN}).2.1 ({_SGD_RUN}).1 ({_SGD_RUN}).2.2| ≤ C ∧
  (∀ l < L, Programs.ResNet.nrm (DepthRay.ownRun {_SGD_ARGS} l) ≤ C * (1 + R l) / L) ∧
  Programs.ResNet.nrm (fun i => ∑ l ∈ Finset.range L, DepthRay.ownRun {_SGD_ARGS} l i) ≤ C ∧
  (∀ l < L, Programs.ResNet.nrm (fun i => DepthRay.xRun {_SGD_ARGS} L i
      - DepthRay.xReset {_SGD_ARGS} l i) ≤ C * (1 + R l) / L)"""

_SGD_HEAD = """∀ ({outer} : ℝ){pre1}
    (hd_bound_constant : 0 ≤ A) (hd_bound_constant : 0 ≤ Bd) (hd_bound_constant : 0 ≤ Bl){pre2},
  ∀ (c0 η0{ebar} Rbar U V : ℝ) (T : ℕ), 0 ≤ c0 → 0 ≤ η0 →{ebar_hyp}
    ∀ (hd_norm_envelope : 0 ≤ Rbar){uv},
  ∃ C : ℝ, 0 ≤ C ∧ ∀ (act dact dl : ℝ → ℝ) ({inner} : ℝ),
    Programs.ResNet.Bounds act dact dl A Bd Bl → {eps}0 ≤ ω → ω ≤ 1 →{theta}
    ∀ (n L : ℕ), 0 < n → 0 < L → ∀ (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (R : ℕ → ℝ),
    Programs.ResNet.nrm u ≤ U → Programs.ResNet.nrm v ≤ V → (∀ l, 0 ≤ R l) →
    (∀ l < L, Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) → ∑ l ∈ Finset.range L, R l ≤ Rbar * L →{scale}
    """

_SGD_SCOPE = (
    "Network and step (`Programs.PreNorm`, `DepthRay.run`): one input, one embedding vector u, L blocks W_l with a single "
    "matrix each, a readout v, residual factor c = c0/L (`depth_ray_sgd_exponents` at alpha = 1), hidden lr η0 L, "
    "embedding and readout lr η0, and one coupled decay ω in [0, 1] on every group; ‖u‖, ‖v‖ <= U, V and the "
    "activation and loss derivative are bounded (`Bounds`). ")

PRENORM_SGD_T_STEPS_ALPHA_ONE = Claim(
    name="prenorm_sgd_t_steps_alpha_one",
    used_by=("derive_for(prenorm_mlp_stack-like single-matrix graph, SGD) at alpha = 1 (residual L^-1, hidden lr L: the "
             "constants of `depth_ray_sgd_exponents`): the depth exponents of the executed stream and of each block's own update"),
    statement=(_SGD_SCOPE + "For eps > 0, on an init with ‖W_l/√n‖ <= R_l and Σ R_l <= R̄ L, at every step t <= T the "
               "executed stream moves from the init stream by at most C and the output is at most C; each block's own update "
               "moves its block output, and block l's update moves the final stream, by at most C (1 + R_l)/L; the depth sum "
               "of the own updates is at most C; C depends only on T, c0, η0, A, Bd, Bl, γ, ε, R̄, U, V, not on n or L. "
               "Exponents only: upper bounds, constants exponential in the norm's gain |γ|/√ε (vacuous at realistic "
               "eps; `_rho` reads the gain at the stream's scale); a single-matrix block, not the engine's two-matrix MLP."),
    terms=(),
    lean_identity=(_SGD_HEAD.format(outer="ε γ A Bd Bl", pre1=", 0 < ε → ∀", pre2="", ebar="", ebar_hyp="", uv="",
                                    inner="ω", eps="", theta="", scale="") + _SGD_CONCLUSIONS),
)

PRENORM_SGD_T_STEPS_ALPHA_ONE_RHO = Claim(
    name="prenorm_sgd_t_steps_alpha_one_rho",
    used_by=("derive_for(prenorm_mlp_stack-like single-matrix graph, SGD) at alpha = 1 (residual L^-1, hidden lr L: the "
             "constants of `depth_ray_sgd_exponents`): the same exponents at the engine's eps, in terms of the stream's scale"),
    statement=(_SGD_SCOPE + "As `prenorm_sgd_t_steps_alpha_one` for eps >= 0 (eps = 0 allowed) with the norm's gain read at "
               "the stream's scale: if every init stream has r(x_l) = √(ms x_l + ε) >= 2ρ, η0 <= η̄ and η0 + ω <= "
               "thetaStar (depending only on T, c0, η̄, A, Bd, Bl, γ, ρ, R̄, U, V), the norm's divisor stays >= ρ along all "
               "T steps and the five bounds hold with C independent of n, L, ω and the activation. Exponents only: with the "
               "gain |γ|/ρ the threshold is about 3e-5/T at c0 = A = Bd = Bl = |γ| = V = 1, U = 1.1, ρ = 0.45, R̄ = 2 and "
               "η̄ = η0 (about 5e-11/T at R̄ = 5, the proved average; exp(2 c0 R̄ |γ|/ρ) from the forward Gronwall and "
               "backward factors), so "
               "it does not cover engine learning rates; it is sufficient, not shown necessary; r >= 2ρ at init is a "
               "hypothesis (`stream_min_ms`); single-matrix block, one input, one decay for all groups."),
    terms=(),
    lean_identity=(_SGD_HEAD.format(
        outer="γ A Bd Bl ρ", pre1="", pre2=" (hd_divisor_floor : 0 < ρ)", ebar=" ηbar", ebar_hyp=" η0 ≤ ηbar →",
        uv=" (hd_norm_envelope : 0 ≤ U) (hd_norm_envelope : 0 ≤ V)",
        inner="ε ω", eps="0 ≤ ε → ",
        theta="\n    η0 + ω ≤ DepthRay.thetaStar c0 ηbar A Bd Bl γ ρ Rbar T U V →",
        scale="\n    (∀ l ≤ L, 2 * ρ ≤ Programs.PreNorm.rr ε (Programs.PreNorm.netX act ε γ (c0 / L) W u l)) →")
        + _SGD_CONCLUSIONS),
)

# ---------------------------------------------------------------------------------------------------------------------
# the first step's lower bounds
# ---------------------------------------------------------------------------------------------------------------------

_LOWER_ARGS = "act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v"
_ALIGN = """(∀ l < L, θ * Programs.ResNet.nrm (Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L W u v 0) ^ 2
      ≤ (∑ i, Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L W u v (L - (l + 1)) i
          * Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L W u v 0 i) / n)"""

PRENORM_ONE_STEP_LOWER_ALPHA_ONE = Claim(
    name="prenorm_one_step_lower_alpha_one",
    used_by=("`rules.depth_coherence` reading the blocks' own updates (`shared`) as aligned, and the Theta(1/L) per-block "
             "exponent, on the executed single-matrix pre-norm stack at alpha = 1 (`depth_ray_sgd_exponents`), first step"),
    statement=("The alignment core of one SGD step at alpha = 1 (c = c0/L, hidden lr η0 L, others η0; `Programs.PreNorm`, "
               "single-matrix block): if every backward signal δ_(l+1) has inner product at least θ ‖δ_L‖² with δ_L (θ >= 0) "
               "and every own-update coefficient ⟨z⁰_l, z¹_l⟩_n is at least ζ >= 0, each block's own update has norm at least "
               "c0² η0 ζ θ ‖δ_L‖/L and their sum at least c0² η0 ζ θ ‖δ_L‖: Θ(1/L) per block and an aligned Θ(1) depth "
               "sum, matching the upper bounds of `prenorm_sgd_t_steps_alpha_one` at t = 1. The backward alignment θ and the "
               "coefficient bound ζ are hypotheses; nothing here derives them (see `prenorm_one_step_lower_alpha_one_small`) "
               "and nothing about steps t > 1."),
    terms=(),
    lean_identity=f"""∀ (act dact dl : ℝ → ℝ) (ε γ : ℝ) (n L : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
    (hr_at_least_one_term : 0 < L) (c0 η0 θ ζ : ℝ), 0 ≤ η0 → 0 ≤ θ → 0 ≤ ζ →
    {_ALIGN} →
    (∀ l < L, ζ ≤ DepthRay.ipBlk {_LOWER_ARGS} l) →
    (∀ (l : ℕ) (hd_layer_index : l < L), c0 ^ 2 * η0 * ζ * θ * Programs.ResNet.nrm (Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L W u v 0) / L
        ≤ Programs.ResNet.nrm (Programs.PreNorm.ownBlk {_LOWER_ARGS} l)) ∧
    c0 ^ 2 * η0 * ζ * θ * Programs.ResNet.nrm (Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L W u v 0)
      ≤ Programs.ResNet.nrm (fun i => ∑ l ∈ Finset.range L, Programs.PreNorm.ownBlk {_LOWER_ARGS} l i)""",
)

_THETA = "(2 - Real.exp (c0 * Rbar * Bd * (|γ| / ρ)))"

PRENORM_ONE_STEP_LOWER_ALPHA_ONE_SMALL = Claim(
    name="prenorm_one_step_lower_alpha_one_small",
    conditional_on=("zeta, mu, nu nonvanishing",),
    used_by=("the same reading as `prenorm_one_step_lower_alpha_one` in the small-c0 regime: the alignment θ derived from "
             "the per-block operator norms and the stream's scale"),
    statement=("The core with θ discharged: for per-block ‖W_l/√n‖ <= R_l (Σ R_l <= R̄ L), the stream's scale ρ <= r(x⁰_l) and "
               "c0 R̄ Bd |γ|/ρ < log 2, the backward alignment holds with θ = 2 - exp(c0 R̄ Bd |γ|/ρ) > 0, so with μ <= |ℓ'(f)|, "
               "ν <= ‖v‖ and ζ as before each own update has norm at least c0² η0 ζ θ μ ν/L and their sum at least "
               "c0² η0 ζ θ μ ν. The smallness is a restriction on c0 R̄ Bd |γ|/ρ: alignment at c0 = O(1) is open, and ζ, μ, "
               "ν are hypotheses (nonvanishing is not derived)."),
    terms=(),
    lean_identity=f"""∀ (act dact dl : ℝ → ℝ) (A Bd Bl ε γ ρ : ℝ) (n L : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
    (R : ℕ → ℝ) (hr_at_least_one_term : 0 < L) (hf_norm_epsilon : 0 ≤ ε),
  Programs.ResNet.Bounds act dact dl A Bd Bl →
  ∀ (hd_divisor_floor : 0 < ρ) (hd_norm_envelope : ∀ l, 0 ≤ R l),
  (∀ l < L, Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) →
  ∀ (Rbar c0 η0 μ ν ζ : ℝ), ∑ l ∈ Finset.range L, R l ≤ Rbar * L → 0 ≤ c0 → 0 ≤ η0 →
    (∀ l < L, ρ ≤ Programs.PreNorm.rr ε (Programs.PreNorm.netX act ε γ (c0 / L) W u l)) →
    c0 * Rbar * Bd * (|γ| / ρ) < Real.log 2 →
    ∀ (hp_zeta_mu_nu_nonvanishing : 0 ≤ ν) (hp_zeta_mu_nu_nonvanishing : 0 ≤ ζ)
      (hp_zeta_mu_nu_nonvanishing : μ ≤ |dl (Programs.PreNorm.netOut act ε γ (c0 / L) L W u v)|)
      (hp_zeta_mu_nu_nonvanishing : ν ≤ Programs.ResNet.nrm v)
      (hp_zeta_mu_nu_nonvanishing : ∀ l < L, ζ ≤ DepthRay.ipBlk {_LOWER_ARGS} l),
    (∀ (l : ℕ) (hd_layer_index : l < L), c0 ^ 2 * η0 * ζ * {_THETA} * μ * ν / L
        ≤ Programs.ResNet.nrm (Programs.PreNorm.ownBlk {_LOWER_ARGS} l)) ∧
    c0 ^ 2 * η0 * ζ * {_THETA} * μ * ν
      ≤ Programs.ResNet.nrm (fun i => ∑ l ∈ Finset.range L, Programs.PreNorm.ownBlk {_LOWER_ARGS} l i)""",
)

# ---------------------------------------------------------------------------------------------------------------------
# the depth-coherence predicate
# ---------------------------------------------------------------------------------------------------------------------

_TD = "Rules.TrainedDeep"
_DB = f"fun l => (S l).db ({_TD}.subx S k x0 s0 l) ({_TD}.subs S k x0 s0 l) 2"
_MS_S = f"{_TD}.mxs T n ({_TD}.subs S k x0 s0 j)"

DEPTH_COHERENCE_SLACK = Claim(
    name="depth_coherence_slack",
    used_by=("`assumptions.DEPTH_COHERENCE` / `rules.depth_coherence` (the prop channel read independently over depth) as "
             "a formal predicate with additive slack; at alpha = 1 the engine's `prop` entry L^-1/2"),
    statement=("`PrefixSlack S k x0 s0 v L K0 y` says mxs(Σ_{l<j} k v_l) <= K0 k² (Σ_{l<j} mxs s_l + L y) for every j <= L on "
               "the exact sublayer stack, the additive-slack form of the stated prop-channel coherence, uniform in alpha. "
               "Under it, with the own channels' depth sums at most c2, the stream displacement satisfies mxs s_j <= "
               "(4 mxs s_0 + 4 c2 + 4 K0 k² L y) exp(4 K0 k² L) (Gronwall; uniform in depth if k² L = O(1)); a ReLU prop "
               "channel is DC(2γ² K0) up to an additive 2 c3 given DC of the base maps on the moved input and an additive "
               "remainder bound c3; and at k = c0/L with mxs s_l <= M the prop sum has mxs at most K0 c0² (M + y)/L, "
               "the engine's L^-1/2 root-mean-square entry (Cauchy-Schwarz alone gives O(1)). That the predicate holds "
               "for gradient histories is NOT proved (open); K0, y, c2, c3 are hypotheses."),
    terms=(),
    lean_identity=f"""(∀ (T n : ℕ) (S : ℕ → {_TD}.Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (c2 K0 y : ℝ) (L : ℕ)
    (hr_at_least_one_term : 0 < L) (hd_bound_constant : 0 ≤ K0) (hd_bound_constant : 0 ≤ y),
    (∀ j ≤ L, k ^ 2 * {_TD}.mxs T n ({_TD}.subsum S k x0 s0 j 0) + k ^ 2 * {_TD}.mxs T n ({_TD}.subsum S k x0 s0 j 1) ≤ c2) →
    {_TD}.PrefixSlack S k x0 s0 ({_DB}) L K0 y →
    ∀ (j : ℕ) (hd_layer_index : j ≤ L), {_MS_S} ≤ (4 * {_TD}.mxs T n s0 + 4 * c2 + 4 * K0 * k ^ 2 * L * y) * Real.exp (4 * K0 * k ^ 2 * L)) ∧
  (∀ (T n : ℕ) (S : ℕ → {_TD}.Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (L : ℕ) (γ K0 y c3 : ℝ),
    {_TD}.PrefixSlack S k x0 s0 ({_TD}.initProp S k x0 s0) L K0 y →
    k ^ 2 * L * ∑ l ∈ Finset.range L, {_TD}.mxs T n ({_TD}.remProp S k x0 s0 γ l) ≤ c3 →
    ∀ (j : ℕ) (hd_layer_index : j ≤ L), {_TD}.mxs T n (fun i a => ∑ l ∈ Finset.range j, k * (S l).db ({_TD}.subx S k x0 s0 l) ({_TD}.subs S k x0 s0 l) 2 i a)
      ≤ 2 * γ ^ 2 * K0 * k ^ 2 * (∑ l ∈ Finset.range j, {_TD}.mxs T n ({_TD}.subs S k x0 s0 l) + L * y) + 2 * c3) ∧
  (∀ (T n : ℕ) (S : ℕ → {_TD}.Sub T n) (x0 s0 : Fin T → Fin n → ℝ) (v : ℕ → Fin T → Fin n → ℝ) (L : ℕ)
    (hr_at_least_one_term : 0 < L) (c0 K0 y M : ℝ) (hd_bound_constant : 0 ≤ K0)
    (hd_norm_envelope : ∀ l < L, {_TD}.mxs T n ({_TD}.subs S (c0 / L) x0 s0 l) ≤ M),
    {_TD}.PrefixSlack S (c0 / L) x0 s0 v L K0 y →
    ∀ (j : ℕ) (hd_layer_index : j ≤ L), {_TD}.mxs T n (fun i a => ∑ l ∈ Finset.range j, c0 / L * v l i a) ≤ K0 * c0 ^ 2 * (M + y) / L)""",
)

_ORTH = "(∀ l j, l ≠ j → ∫ ω, inner ℝ (ξ l ω) (ξ j ω) = 0)"

PREFIX_L2 = Claim(
    name="prefix_l2",
    used_by=("`assumptions.DEPTH_COHERENCE` / `rules.depth_coherence`: the abstract martingale route to the depth-coherence "
             "predicate in expectation (the independent prop sum plus a coherent drift)"),
    statement=("If the innovations ξ_l are pairwise orthogonal in L² with E‖ξ_l‖² <= (V/L) E d_l² for l < L, and the drifts "
               "b_l satisfy Σ_{l<j} E‖b_l‖² <= (B/L²) Σ_{l<j} E d_l² for j <= L, then E‖Σ_{l<j}(ξ_l + b_l)‖² <= "
               "(√V + √B)² / L · Σ_{l<j} E d_l² for every j <= L (the 1/L scalings of k = c0 L^-α). This is the "
               "expectation form of the predicate of `depth_coherence_slack`, with an abstract orthogonal part and an abstract "
               "drift budget: that the network's prop innovations are orthogonal and its drift obeys the budget is open."),
    terms=(),
    lean_identity=f"""∀ {{Ω : Type*}} [MeasureSpace Ω] {{n L : ℕ}} (hr_at_least_one_term : 0 < L)
    (ξ b : ℕ → Ω → EuclideanSpace ℝ (Fin n)) (d : ℕ → Ω → ℝ) (V B : ℝ)
    (hd_bound_constant : 0 ≤ V) (hd_bound_constant : 0 ≤ B)
    (hr_memlp_two : ∀ l, MemLp (ξ l) 2 volume) (hr_memlp_two : ∀ l, MemLp (b l) 2 volume), {_ORTH} →
    (∀ l < L, ∫ ω, ‖ξ l ω‖ ^ 2 ≤ V / L * ∫ ω, d l ω ^ 2) →
    (∀ j ≤ L, ∑ l ∈ Finset.range j, ∫ ω, ‖b l ω‖ ^ 2 ≤ B / L ^ 2 * ∑ l ∈ Finset.range j, ∫ ω, d l ω ^ 2) →
    ∀ (j : ℕ) (hd_layer_index : j ≤ L), ∫ ω, ‖∑ l ∈ Finset.range j, (ξ l ω + b l ω)‖ ^ 2
      ≤ (Real.sqrt V + Real.sqrt B) ^ 2 / L * ∑ l ∈ Finset.range j, ∫ ω, d l ω ^ 2""",
)

PREFIX_MAX_SLACK = Claim(
    name="prefix_max_slack",
    used_by=("`assumptions.DEPTH_COHERENCE` / `rules.depth_coherence`: the abstract martingale route to the depth-coherence "
             "predicate pathwise (Doob's maximal inequality)"),
    statement=("If the orthogonal part's squared partial sums ‖Σ_{l<j} ξ_l‖² form a submartingale, then for y > 0 the running "
               "maximum of ‖Σ_{l<j}(ξ_l + b_l)‖² over j <= L exceeds y with probability at most "
               "4 (Σ E‖ξ_l‖² + L Σ E‖b_l‖²)/y (Doob plus Markov): the additive L·y slack of `PrefixSlack` is what a "
               "martingale maximal bound delivers. The orthogonal part and the drift are abstract: that the network's prop "
               "innovations form such a submartingale and its drift is small is open."),
    terms=(),
    lean_identity=f"""{PROBABILITY} {{n L : ℕ}}
    (ℱ : Filtration ℕ (inferInstance : MeasurableSpace Ω)) (ξ b : ℕ → Ω → EuclideanSpace ℝ (Fin n))
    (hr_memlp_two : ∀ l, MemLp (ξ l) 2 volume) (hr_memlp_two : ∀ l, MemLp (b l) 2 volume), {_ORTH} →
  Submartingale (fun j ω => ‖∑ l ∈ Finset.range j, ξ l ω‖ ^ 2) ℱ volume →
  ∀ (y : ℝ) (hd_markov_threshold : 0 < y),
    volume {{ω | ∃ j ≤ L, y < ‖∑ l ∈ Finset.range j, (ξ l ω + b l ω)‖ ^ 2}}
      ≤ ENNReal.ofReal (4 * ((∑ l ∈ Finset.range L, ∫ ω, ‖ξ l ω‖ ^ 2) + L * ∑ l ∈ Finset.range L, ∫ ω, ‖b l ω‖ ^ 2) / y)""",
)

# ---------------------------------------------------------------------------------------------------------------------
# the stream keeps its embedding scale at init
# ---------------------------------------------------------------------------------------------------------------------

_MS = "Programs.Stab.ms"

STREAM_MIN_MS = Claim(
    name="stream_min_ms",
    used_by=("the forward alpha >= 1/2 stream reading (the residual stream's RMS stays at least the embedding's at every "
             "depth) and the eps-free branch of a stream norm's rule (`defn.normalise.through_floor`) at "
             "init, on every ray"),
    statement=("A stream x_(k+1) = x_k + c B_k y_k(x_k)/√n with fresh Gaussian blocks B_k, causal branches y_k and "
               "ms y_k <= Y has, with probability at least 1 - 4 c² L Y (ms u + c² L Y)/(n t²), ms(x_l) >= ms(u) - t for every "
               "l <= L (Kolmogorov's inequality on orthogonal increments, no depth-dependent union bound). On the engine's ray "
               "c = c0 L^-α with α >= 1/2 the bound is independent of L and tends to 0 as n -> infinity, for the "
               "single-matrix pre-norm stack (Y = A²γ²) and, with Y = 1 and no truncation, the two-matrix block with a relu branch "
               "(n >= 2, t < ms u, failure probability at most e^(c² L/(2 (ms u - t))) (4 c² L (ms u + c² L) + (13/4) c⁴ L)/(n t²)). "
               "The stream's second moment is then at least the embedding's up to t, so a norm of it is above its "
               "floor (ε below the normalising second moment) at init whenever ms u - t exceeds a multiple of ε; "
               "covered at init only (not the trained stream) and for these two block shapes."),
    terms=(),
    lean_identity=f"""(∀ (L n : ℕ) (hr_at_least_one_term : 0 < n) (c Y t : ℝ)
    (hd_positive_tolerance : 0 < t) (hd_norm_envelope : 0 ≤ Y) (u : Fin n → ℝ)
    (y : ℕ → (Programs.Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ),
    ∀ (hr_measurable : ∀ k, Measurable (fun p : (Programs.Idx (2 * L) n → ℝ) × (Fin n → ℝ) => y k p.1 p.2)),
    (∀ k Ws Ws' x, (∀ p : Programs.Idx (2 * L) n, ((p.1 : ℕ) < k ∨ L ≤ (p.1 : ℕ)) → Ws p = Ws' p) → y k Ws x = y k Ws' x) →
    (∀ k Ws x, {_MS} (y k Ws x) ≤ Y) →
    Programs.matsLaw (2 * L) n {{Ws | ∃ l ≤ L, {_MS} (DepthRay.gstream c u y Ws l) < {_MS} u - t}}
      ≤ ENNReal.ofReal (4 * c ^ 2 * L * Y * ({_MS} u + c ^ 2 * L * Y) / (n * t ^ 2))) ∧
  (∀ (L n : ℕ) (hr_at_least_one_term : 0 < n) (act : ℝ → ℝ) (A ε γ c₀ α t : ℝ)
    (hf_norm_epsilon : 0 ≤ ε) (hd_positive_tolerance : 0 < t) (hd_bound_constant : 0 ≤ A), act 0 = 0 →
    (∀ x y, |act x - act y| ≤ A * |x - y|) → ∀ (hr_measurable : Measurable act),
    1 / 2 ≤ α → ∀ (hr_at_least_one_term : 1 ≤ L) (u : Fin n → ℝ),
    Programs.matsLaw (2 * L) n {{Ws | ∃ l ≤ L,
        {_MS} (Programs.PreNorm.netX act ε γ (c₀ * (L : ℝ) ^ (-α)) (DepthRay.wOf Ws) u l) < {_MS} u - t}}
      ≤ ENNReal.ofReal (4 * c₀ ^ 2 * (A ^ 2 * γ ^ 2) * ({_MS} u + c₀ ^ 2 * (A ^ 2 * γ ^ 2)) / (n * t ^ 2))) ∧
  (∀ (L n : ℕ), 2 ≤ n → ∀ (ε c t : ℝ) (hf_norm_epsilon : 0 ≤ ε)
    (hd_positive_tolerance : 0 < t) (u : Fin n → ℝ), t < {_MS} u →
    Programs.matsLaw (2 * L) n {{Ws | ∃ l ≤ L, {_MS} (DepthRay.gstream c u (DepthRay.yRaw ε) Ws l) < {_MS} u - t}}
      ≤ ENNReal.ofReal (Real.exp (c ^ 2 * L / (2 * ({_MS} u - t))) *
          (4 * c ^ 2 * L * ({_MS} u + c ^ 2 * L) + 2 * c ^ 4 * L + 5 / 4 * c ^ 4 * L) / (n * t ^ 2)))""",
)

# ---------------------------------------------------------------------------------------------------------------------
# the executed backward signal at init, alpha = 1/2
# ---------------------------------------------------------------------------------------------------------------------

INIT_BACKWARD_ALPHA_HALF = Claim(
    name="init_backward_alpha_half",
    used_by=("`rules.depth_coherence` at alpha = 1/2 (the init-weight prop channel read independently) and the BACK hypothesis "
             "of `oneStep_incoherent` (`Proofs/PreNormLimit/StepIncoherent.lean`): the executed backward signal of the "
             "single-matrix pre-norm stack at init"),
    statement=("For the single-matrix pre-norm network at c = c0/√L with Gaussian blocks, every executed backward signal "
               "δ_(L-k) (`PreNorm.netDk`) has root mean square at most 2 exp(c0² q² + s/2) B_ℓ ‖v‖, q = B_d |γ|/ρ, for all k at "
               "once, except on the event that some stream has r(x_l) < ρ and with probability (L+1)² 5^n "
               "exp(-n min(s²/16, L s/8)/(c0² q²)): O(1) uniformly in depth, and small whenever log L = O(n) (the "
               "(L+1)² 5^n factor). Init only: the backward signal at trained points is not covered."),
    terms=(),
    lean_identity="""∀ (act dact dl : ℝ → ℝ) (A Bd Bl ε γ : ℝ) (n L : ℕ) (u v : Fin n → ℝ)
    (hf_norm_epsilon : 0 ≤ ε), Programs.ResNet.Bounds act dact dl A Bd Bl →
  ∀ (hr_measurable : Measurable dact) (hr_at_least_one_term : 0 < n) (hr_at_least_one_term : 0 < L)
    (c0 ρ s : ℝ), 0 < c0 → ∀ (hd_divisor_floor : 0 < ρ) (hd_tail_threshold : 0 ≤ s),
    Programs.matsLaw L n {Ws | ∃ k ≤ L,
        2 * Real.exp (c0 ^ 2 * (Bd * (|γ| / ρ)) ^ 2 + s / 2) * Bl * Programs.ResNet.nrm v
          < Programs.ResNet.nrm (Programs.PreNorm.netDk act dact dl ε γ (c0 / Real.sqrt L) L (DepthRay.wOf Ws) u v k)}
      ≤ ENNReal.ofReal ((L + 1) ^ 2 * 5 ^ n * Real.exp (-(n * min (s ^ 2 / 16) (L * s / 8))
            / (c0 ^ 2 * (Bd * (|γ| / ρ)) ^ 2)))
        + Programs.matsLaw L n {Ws | ∃ l < L,
            Programs.PreNorm.rr ε (Programs.PreNorm.netX act ε γ (c0 / Real.sqrt L) (DepthRay.wOf Ws) u l) < ρ}""",
)

# ---------------------------------------------------------------------------------------------------------------------
# the stream's mean square at init as a joint width-depth limit, alpha = 1/2
# ---------------------------------------------------------------------------------------------------------------------

_MSX = "Programs.Stab.ms"

INIT_STREAM_MS_JOINT_RAY = Claim(
    name="init_stream_ms_joint_ray",
    used_by=("the forward alpha = 1/2 exponents of `Rules.PreNorm.valsHalf` (the residual stream is Theta(1) at every depth): "
             "a joint width-depth limit at init for the engine's two-matrix relu block relu ∘ W_a ∘ rmsnorm_ε"),
    statement=("With c = c0/√L, the stream's mean square ms(x_l) follows q(l/L) for all l <= L, q' = c0² F(q), "
               "F(M) = M/(2(M + ε)) (q(0) = ms u; the solution q is a hypothesis), up to δ with probability at least "
               "1 - 4 exp(2 c0²/(8m)) (4 c0² (ms u + c0²) + 4 c0⁴)/(n δ²) for L >= L0(δ, c0, m), square blocks: the bound "
               "does not depend on L, so n and L may go to infinity in any order (the order-independent form that Hayou-Yang and Hayou prove for the plain "
               "relu ResNet, `docs/papers/width_depth_commute.md`, `docs/papers/commutative_width_depth.md`, here for the "
               "normalised two-matrix block). Init only; L small against 1/δ is excluded; resolving the ODE's excursion "
               "c0²/2 to δ = 0.1 at c0 = 1 needs n of order 10^5."),
    terms=(),
    lean_identity="""∀ (n L : ℕ), 2 ≤ n → ∀ (hr_at_least_one_term : 0 < L) (ε c₀ m δ : ℝ)
    (hf_norm_epsilon : 0 ≤ ε) (hd_divisor_floor : 0 < m) (hd_positive_tolerance : 0 < δ) (u : Fin n → ℝ),
  δ < MSX u - m → ∀ (q : ℝ → ℝ) (hd_ode_initial : q 0 = MSX u)
    (hd_ode_solution : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt q (c₀ ^ 2 * DepthRay.reluF ε (q s)) (Set.Icc 0 1) s)
    (hd_depth_threshold : 2 * (c₀ ^ 4 * (1 / (8 * m)) * (1 / 2) * Real.exp (c₀ ^ 2 * (1 / (8 * m)))) ≤ δ * L),
    Programs.matsLaw (2 * L) n {Ws | ∃ l ≤ L,
        δ < |MSX (DepthRay.gstream (c₀ / Real.sqrt L) u (DepthRay.yRaw ε) Ws l) - q (l / L)|}
      ≤ ENNReal.ofReal (4 * Real.exp (2 * (c₀ ^ 2 * (1 / (8 * m)))) *
          (4 * c₀ ^ 2 * (MSX u + c₀ ^ 2) + 4 * c₀ ^ 4) / (n * δ ^ 2))""".replace("MSX", _MSX),
)

# ---------------------------------------------------------------------------------------------------------------------
# the trained MLP stack at alpha = 1 under AdamW
# ---------------------------------------------------------------------------------------------------------------------

_OPS_ROW = "(Rules.PreNorm.ops.map fun g => g.p.map fun p => (p.sigma, p.mu))"

PRENORM_MLP_TRAINED_ALPHA_ONE = Claim(
    name="prenorm_mlp_trained_alpha_one",
    used_by=("solve.evaluate on `prenorm_mlp_stack` at alpha = 1 under AdamW (the scales of `Rules.PreNorm.ops`: W_e init and "
             "step 1, W_a and W_b init width^-1/2 and step width^-1, branch factor depth^-1): the executed stream stays within "
             "O(1) of its init stream, each block's own update is O(1/L) and the depth sum of the own updates is O(1)"),
    statement=("The conjunction of the rule table's scales (`mlp_rule_scales`, read from `Rules.PreNorm.ops`) and the trained "
               "network: `PNTf` with its attention fields unused, `PMStack` (those scales, AdamW's executed steps, positive "
               "norm epsilon, an `ActOK` activation), Gaussian init on `PMEvent`. For each such network (its AdamW histories "
               "included) there are S, Xs, B with: the displacement and the init stream bounded, every block's own update "
               "(measured at the init stream) and its increment of the displacement at most B/L² in mean square, and the own "
               "updates summing to at most B, uniformly in width, depth, sequence length and bounded inputs; the stated tail "
               "bounds the event's complement. Exponents only: upper bounds with constants exponential in 1/eps; other "
               "optimizers and alpha are not covered."),
    terms=(),
    lean_identity=("(" + _OPS_ROW + """[0]? = some (some (some Rules.Exp.one, some Rules.Exp.one)) ∧
    """ + _OPS_ROW + """[3]?
      = some (some (some (Rules.PreNorm.width (-1/2)), some (Rules.PreNorm.width (-1)))) ∧
    """ + _OPS_ROW + """[5]?
      = some (some (some (Rules.PreNorm.width (-1/2)), some (Rules.PreNorm.width (-1)))) ∧
    (Rules.PreNorm.ops.map fun g => g.ctx.factor)[6]? = some (some (Rules.PreNorm.depth (-1)))) ∧
  ∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [hd_probability_space : ∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (d0 n m D : ℝ → ℕ) (H : ℕ) (Mt : Rules.TrainedDeep.PNTf Ω d0 n m H D) (Lb : ℝ → ℕ),
  Rules.TrainedDeep.PMStack Mt Lb A r (Rules.PreNorm.width (-1)) (Rules.PreNorm.depth (-1)) 0 →
  ∀ (Z : Rules.TrainedDeep.PMZ Ω d0 n m) (hd_scaled_draws : Rules.TrainedDeep.PMIsGauss Mt Lb Z),
  Rules.TrainedDeep.PMLaw Lb Z → ∀ Cx : ℝ,
  (∃ S Xs B : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ Rules.TrainedDeep.PMEvent Lb Z N, ∀ (T : ℕ) (X : Fin T → Fin (d0 N) → ℝ),
    (∀ i, Rules.TrainedDeep.ms (d0 N) (X i) ≤ Cx) →
    (∀ j ≤ Lb N, Rules.TrainedDeep.mxs T (n N) (Mt.mdisp N ω X j) ≤ S ∧
        Rules.TrainedDeep.mxs T (n N) (Mt.mfwd false N ω X j) ≤ Xs) ∧
    (∀ l < Lb N, Rules.TrainedDeep.mxs T (n N) (Mt.mown N ω X l) ≤ B / (Lb N : ℝ) ^ 2 ∧
        Rules.TrainedDeep.mxs T (n N) (Mt.minc N ω X l) ≤ B / (Lb N : ℝ) ^ 2) ∧
    ∀ j ≤ Lb N, Rules.TrainedDeep.mxs T (n N) (fun i a => ∑ l ∈ Finset.range j, Mt.mown N ω X l i a) ≤ B) ∧
  ∀ N : ℝ, volume (Rules.TrainedDeep.PMEvent Lb Z N)ᶜ ≤ Rules.TrainedDeep.gtail (d0 N) (n N)
    + (Lb N : ENNReal) * (2 * Rules.TrainedDeep.gtail (n N) (m N))"""),
)

# ---------------------------------------------------------------------------------------------------------------------
# the normalised stream (nGPT) at alpha = 1
# ---------------------------------------------------------------------------------------------------------------------

_NG = "DepthRay.ngptStream eps epsB factor"
_NGM = "DepthRay.ngptMlp"

NGPT_MLP_TRANSPORT = Claim(
    name="ngpt_mlp_transport",
    used_by=("the engine's alpha = 1 normalised-stream (nGPT) rows on `prenorm_mlp_stack(stream=\"normalized\")`: step init L^-1, "
             "step lr L^-1, block matrices as in the pre-norm table (init width^-1/2, per-unit movement O(λ))"),
    statement=("For the executed normalised stream (`Ops.normResidual` with the branch normalised by rmsnorm, branch W_b relu(W_a x)) "
               "with steps |factor·step_l| <= A/L moving by at most λS/L, operator envelopes aA, aB and per-unit block "
               "movements λ dA, λ dB, if the init branch RMS is at least 2β at the init states (BF0, a hypothesis here) and "
               "the small-lr condition λ(Δ + K·2(2S + AΔ/β)e^C) <= β holds (K = aB aA, Δ = dB aA + aB dA), the trained final "
               "stream is within λ·2(2S + AΔ/β) e^C of the init one in RMS and each block's own update, at the init stream, "
               "moves its output by at most λ·2(2S + AΔ/β)/L, with C independent of n, m and L (L >= 32A); the embedding is "
               "not trained. The envelopes and the movements are hypotheses of the trained history; BF0 at a Gaussian init "
               "is `ngpt_mlp_transport_init`. Exponents only: at the init constants (aA = 8, β = 1/64) the small-lr "
               "condition admits only tiny λ; upper bounds, no lower bound on any change."),
    terms=(),
    lean_identity="""∀ (n m L : ℕ) (ka kb eps epsB factor A S β lam d0 aA aB dA dB : ℝ) (step step' : ℕ → Fin n → ℝ) (x0 : Fin n → ℝ)
    (Wa Wa' : ℕ → Fin m → Fin n → ℝ) (Wb Wb' : ℕ → Fin n → Fin m → ℝ),
  (∀ l < L, ∀ i, |factor * step l i| ≤ A / L) → (∀ l < L, ∀ i, |factor * step' l i| ≤ A / L) →
  (∀ l < L, ∀ i, |factor * step' l i - factor * step l i| ≤ lam * S / L) →
  ∀ (hd_norm_envelope : 0 ≤ aA) (hd_norm_envelope : 0 ≤ aB) (hd_bound_constant : 0 ≤ dA) (hd_bound_constant : 0 ≤ dB),
  (∀ l < L, Rules.TrainedDeep.OpG ka (Wa l) aA) → (∀ l < L, Rules.TrainedDeep.OpG ka (Wa' l) aA) →
  (∀ l < L, Rules.TrainedDeep.OpG kb (Wb' l) aB) →
  (∀ l < L, Rules.TrainedDeep.OpG ka (fun r a => Wa' l r a - Wa l r a) (lam * dA)) →
  (∀ l < L, Rules.TrainedDeep.OpG kb (fun a r => Wb' l a r - Wb l a r) (lam * dB)) →
  ∀ (hf_residual_epsilon : 0 ≤ eps) (hf_residual_epsilon : eps ≤ 1 / 4)
    (hf_norm_epsilon : 0 ≤ epsB) (hd_bound_constant : 0 ≤ A), 32 * A ≤ L →
    ∀ (hd_bound_constant : 0 ≤ d0), d0 ≤ 1 / 8 → DepthRay.SInv eps d0 x0 →
  ∀ (hd_bound_constant : 0 ≤ S) (hd_divisor_floor : 0 < β), 0 ≤ lam →
  (∀ l < L, 2 * β ≤ Programs.ResNet.nrm (NGM ka kb (Wa l) (Wb l)
    (NG step (fun l => NGM ka kb (Wa l) (Wb l)) x0 l))) →
  lam * ((dB * aA + aB * dA) + aB * aA * ((2 * (2 * S + A * (dB * aA + aB * dA) / β))
    * Real.exp (4 * d0 + (18 + 2 * (aB * aA) / β) * A))) ≤ β →
    Programs.ResNet.nrm (fun i => NG step' (fun l => NGM ka kb (Wa' l) (Wb' l)) x0 L i
        - NG step (fun l => NGM ka kb (Wa l) (Wb l)) x0 L i)
        ≤ lam * (2 * (2 * S + A * (dB * aA + aB * dA) / β)) * Real.exp (4 * d0 + (18 + 2 * (aB * aA) / β) * A) ∧
      ∀ (l : ℕ) (hd_layer_index : l < L),
        Programs.ResNet.nrm (fun i => DepthRay.ngptBlock eps epsB factor (step' l) (NGM ka kb (Wa' l) (Wb' l))
            (NG step (fun l => NGM ka kb (Wa l) (Wb l)) x0 l) i
          - DepthRay.ngptBlock eps epsB factor (step l) (NGM ka kb (Wa l) (Wb l))
            (NG step (fun l => NGM ka kb (Wa l) (Wb l)) x0 l) i)
        ≤ lam * (2 * (2 * S + A * (dB * aA + aB * dA) / β)) / L""".replace("NGM", _NGM).replace("NG ", _NG + " "),
)

NGPT_TRANSPORT_LOCAL = Claim(
    name="ngpt_transport_local",
    used_by=("a special case of NORMALIZED_STREAM_TRANSPORT (its `special_cases`): the transport bound at alpha = 1 (p27 "
             "Thm 8, deterministic core) on the executed `ngptStream`, conditional on the realised average of K_l Λ_l "
             "being O(1), the assumption's own average clause; step init and lr L^-1, so |factor·step| <= A/L with A "
             "growing with the number of Adam steps"),
    statement=("For the executed normalised stream with |factor·step_l| <= A/L, L >= 32A, stream eps in [0, 1/4], "
               "eps_B > 0, K_l-Lipschitz branches (a metric bound: no Jacobians, ReLU included) and starts with "
               "ms <= 1, ms + eps >= 1 - d0, d0 + 4A/L <= 1/8: the distance of two streams grows from block j to m by at "
               "most exp(4(d0 + 4A/L) + (A/L) sum_(j<=k<m) (17 + K_k Λ_k)), Λ_k = min(1/√eps_B, 2/max(r(F x_k), r(F y_k))) "
               "the branch normaliser's local constant at the realised states, r = √(ms + eps_B). Free of width and depth "
               "given the realised average of K_k Λ_k is O(1): that average (p27 (5.2)) is probabilistic and open here. "
               "No lower bound on the raw branch RMS is assumed; the global floor Λ <= 1/√eps_B is a corollary, vacuous "
               "at eps_B = 1e-12."),
    terms=(),
    lean_identity="""∀ (n L : ℕ) (eps epsB factor A d0 : ℝ) (step : ℕ → Fin n → ℝ) (F : ℕ → (Fin n → ℝ) → Fin n → ℝ) (K : ℕ → ℝ)
    (x0 y0 : Fin n → ℝ),
  ∀ (hf_residual_epsilon : 0 ≤ eps) (hf_residual_epsilon : eps ≤ 1 / 4),
  0 < epsB → ∀ (hd_bound_constant : 0 ≤ A), 32 * A ≤ L → ∀ (hd_bound_constant : 0 ≤ d0), d0 + 4 * (A / L) ≤ 1 / 8 →
  DepthRay.SInv eps d0 x0 → DepthRay.SInv eps d0 y0 → (∀ l < L, ∀ i, |factor * step l i| ≤ A / L) →
  ∀ (hd_bound_constant : ∀ l < L, 0 ≤ K l),
  (∀ l < L, ∀ x y, Programs.ResNet.nrm (fun i => F l x i - F l y i) ≤ K l * Programs.ResNet.nrm (fun i => x i - y i)) →
  ∀ (j m : ℕ) (hd_layer_index : j ≤ m) (hd_layer_index : m ≤ L),
    Programs.ResNet.nrm (fun i => NG step F x0 m i - NG step F y0 m i)
      ≤ Real.exp (4 * (d0 + 4 * (A / L)) + A / L * ∑ k ∈ Finset.Ico j m,
          (17 + K k * NormStreamJoint.branchLam epsB (F k (NG step F x0 k)) (F k (NG step F y0 k))))
        * Programs.ResNet.nrm (fun i => NG step F x0 j i - NG step F y0 j i)""".replace("NG ", _NG + " "),
)

NGPT_MLP_TRANSPORT_INIT = Claim(
    name="ngpt_mlp_transport_init",
    used_by=("the same alpha = 1 normalised-stream rows as `ngpt_mlp_transport` at a Gaussian init (iid N(0,1) blocks, the "
             "engine's 1/√n and 1/√m factors): its BF0 branch lower bound and W_a envelope hold with high probability"),
    statement=("On an init event of probability at least 1 - L(2 e^(-n/8) + (81 e^-8)^n) (square blocks m = n), the W_a envelope "
               "8 and BF0 with β = 1/64 hold, so `ngpt_mlp_transport`'s bounds hold for every trained history meeting its "
               "remaining deterministic hypotheses; the failure probability tends to 0 when log L = o(n). For general m, n "
               "the branch RMS at every init state is below 1/32 with probability at most 2L e^(-min(n, m)/8). Init only; the "
               "operator-norm event is proved for square blocks only."),
    terms=(),
    lean_identity="""(∀ (n L : ℕ) (A d0 eps epsB factor S lam : ℝ) (step : ℕ → Fin n → ℝ) (x0 : Fin n → ℝ),
    ∀ (hr_at_least_one_term : 0 < n) (hf_residual_epsilon : 0 ≤ eps) (hf_residual_epsilon : eps ≤ 1 / 4),
    ∀ (hf_norm_epsilon : 0 ≤ epsB) (hd_bound_constant : 0 ≤ A), 32 * A ≤ L →
    ∀ (hd_bound_constant : 0 ≤ d0), d0 ≤ 1 / 8 → DepthRay.SInv eps d0 x0 → ∀ (hd_bound_constant : 0 ≤ S), 0 ≤ lam →
    (∀ l < L, ∀ i, |factor * step l i| ≤ A / L) →
    ∃ G : Set (Fin L → DepthRay.MBlk n n),
      (Measure.pi fun _ : Fin L => DepthRay.blkLaw n n) Gᶜ
          ≤ ENNReal.ofReal (L * (2 * Real.exp (-(n : ℝ) / 8) + (81 * Real.exp (-8)) ^ n)) ∧
      ∀ ω ∈ G, ∀ (step' : ℕ → Fin n → ℝ) (Wa' Wb' : ℕ → Fin n → Fin n → ℝ) (aB dA dB : ℝ),
        (∀ l < L, ∀ i, |factor * step' l i| ≤ A / L) →
        (∀ l < L, ∀ i, |factor * step' l i - factor * step l i| ≤ lam * S / L) →
        0 ≤ aB → 0 ≤ dA → 0 ≤ dB →
        (∀ l < L, Rules.TrainedDeep.OpG (1 / Real.sqrt n) (Wa' l) 8) →
        (∀ l < L, Rules.TrainedDeep.OpG (1 / Real.sqrt n) (Wb' l) aB) →
        (∀ l < L, Rules.TrainedDeep.OpG (1 / Real.sqrt n) (fun r a => Wa' l r a - DepthRay.wa ω l r a) (lam * dA)) →
        (∀ l < L, Rules.TrainedDeep.OpG (1 / Real.sqrt n) (fun a r => Wb' l a r - DepthRay.wb ω l a r) (lam * dB)) →
        lam * ((dB * 8 + aB * dA) + aB * 8 * ((2 * (2 * S + A * (dB * 8 + aB * dA) / (1 / 64)))
          * Real.exp (4 * d0 + (18 + 2 * (aB * 8) / (1 / 64)) * A))) ≤ 1 / 64 →
        Programs.ResNet.nrm (fun i => DepthRay.ngptStream eps epsB factor step'
              (fun l => DepthRay.ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt n) (Wa' l) (Wb' l)) x0 L i
            - DepthRay.initStream eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt n) step x0 ω L i)
            ≤ lam * (2 * (2 * S + A * (dB * 8 + aB * dA) / (1 / 64)))
              * Real.exp (4 * d0 + (18 + 2 * (aB * 8) / (1 / 64)) * A) ∧
          ∀ l < L, Programs.ResNet.nrm (fun i => DepthRay.ngptBlock eps epsB factor (step' l)
                (DepthRay.ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt n) (Wa' l) (Wb' l))
                (DepthRay.initStream eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt n) step x0 ω l) i
              - DepthRay.ngptBlock eps epsB factor (step l)
                (DepthRay.ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt n) (DepthRay.wa ω l) (DepthRay.wb ω l))
                (DepthRay.initStream eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt n) step x0 ω l) i)
            ≤ lam * (2 * (2 * S + A * (dB * 8 + aB * dA) / (1 / 64))) / L) ∧
  (∀ (n m L : ℕ) (A d0 eps epsB factor : ℝ) (step : ℕ → Fin n → ℝ) (x0 : Fin n → ℝ),
    ∀ (hr_at_least_one_term : 0 < n) (hr_at_least_one_term : 0 < m)
      (hf_residual_epsilon : 0 ≤ eps) (hf_residual_epsilon : eps ≤ 1 / 4),
    ∀ (hf_norm_epsilon : 0 ≤ epsB) (hd_bound_constant : 0 ≤ A), 32 * A ≤ L →
    ∀ (hd_bound_constant : 0 ≤ d0), d0 ≤ 1 / 8 → DepthRay.SInv eps d0 x0 →
    (∀ l < L, ∀ i, |factor * step l i| ≤ A / L) →
    (Measure.pi fun _ : Fin L => DepthRay.blkLaw m n)
        {ω | ∃ l < L, Programs.ResNet.nrm (DepthRay.ngptMlp (1 / Real.sqrt n) (1 / Real.sqrt m) (DepthRay.wa ω l) (DepthRay.wb ω l)
          (DepthRay.initStream eps epsB factor (1 / Real.sqrt n) (1 / Real.sqrt m) step x0 ω l)) < 2 * (1 / 64)}
      ≤ ENNReal.ofReal (L * (2 * Real.exp (-(min n m : ℕ) / 8))))""",
)

# ---------------------------------------------------------------------------------------------------------------------
# alpha = 1 at init: the init-weight channel vanishes; the first step's zero-branch Euler scheme
# ---------------------------------------------------------------------------------------------------------------------

INIT_STREAM_LIMIT_ALPHA_ONE = Claim(
    name="init_stream_limit_alpha_one",
    used_by=("the engine's alpha = 1 `prop` entry L^-1/2 (`rules.depth_coherence`) at trajectory level at init, and the "
             "first step of the alpha = 1 limit: with the init branches removed, one SGD step is a zero-branch Euler scheme"),
    statement=("(1) At c = c0/L on the single-matrix pre-norm network, P(∃ l <= L, ms(x_l - u) >= t) <= c0² A² γ²/(L t) for every "
               "n: the init-weight channel vanishes as L -> infinity, uniformly in n and l. (2) With every W_l = 0, one SGD "
               "step with decay ω gives the stream (1 - ω) u + β_l v exactly, β_l the Euler recursion `zbeta` (step "
               "c0² η0 ℓ'(f)/L at c = c0/L, η_W = η0 L). One SGD step of the trained network is compared with it in "
               "`trained_limit_one_step_alpha_one` (on the operator-norm event, ε > 0, one input); T >= 2 steps are NOT."),
    terms=(),
    lean_identity="""(∀ (n L : ℕ) (hr_at_least_one_term : 0 < n) (act : ℝ → ℝ) (A ε γ c₀ t : ℝ)
    (hf_norm_epsilon : 0 ≤ ε) (hd_positive_tolerance : 0 < t) (hd_bound_constant : 0 ≤ A), act 0 = 0 →
    (∀ x y, |act x - act y| ≤ A * |x - y|) →
    ∀ (hr_measurable : Measurable act) (hr_at_least_one_term : 0 < L) (u : Fin n → ℝ),
    Programs.matsLaw (2 * L) n {Ws | ∃ l ≤ L, t ≤ Programs.Stab.ms
        (fun i => Programs.PreNorm.netX act ε γ (c₀ / L) (DepthRay.wOf Ws) u l i - u i)}
      ≤ ENNReal.ofReal (c₀ ^ 2 * (A ^ 2 * γ ^ 2) / (L * t))) ∧
  (∀ (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) (n : ℕ)
    (hr_at_least_one_term : 0 < n) (u v : Fin n → ℝ) (l : ℕ),
    DepthRay.xRun act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v) 1 l
      = fun i => (1 - ω) * u i + DepthRay.zbeta act dl ε γ c ηu ηW ω u v l * v i)""",
)

# ---------------------------------------------------------------------------------------------------------------------
# the one-step trained limit at alpha = 1: backward leave-one-out, Euler scheme, ODE and width LLN
# ---------------------------------------------------------------------------------------------------------------------

BACKWARD_LEAVE_ONE_OUT = Claim(
    name="backward_leave_one_out",
    used_by=("the engine's alpha = 1 `prop` entry L^-1/2 (`rules.depth_coherence`): the init-weight channel vanishes along "
             "the backward pass of the single-matrix pre-norm stack"),
    statement=("At c = c0/L with Gaussian blocks truncated to ‖W_k/√n‖ <= R (`DepthRay.tW`) and any set S of blocks removed, "
               "removing one more block m moves every backward signal δ_(L-k) by at most C/L in root mean square, "
               "E ms(δ_k(S) - δ_k(S ∪ {m})) <= (C/L)², uniformly in n and L, for ε > 0, C depending on c0, R, ‖v‖ and the "
               "bounds, exponential in |γ|/√ε (exponents only: vacuous at realistic ε). This is the first lemma of the "
               "one-step trained limit "
               "(`trained_limit_one_step_alpha_one`): the backward pass has O(1/L) sensitivity to one block. One input; the "
               "truncation event's probability is bounded in `trained_limit_joint_ray_alpha_one` (`event_compl_le`)."),
    terms=(),
    lean_identity=(
        """∀ (act dact dl : ℝ → ℝ) (A Bd Bl Bd2 Bl2 ε γ c0 R V : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
  (∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|) → (∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) → 0 < ε → 0 ≤ c0 →
  ∀ (hd_norm_envelope : 0 ≤ R), ∃ C : ℝ, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ (u v : Fin n → ℝ), Programs.ResNet.nrm v ≤ V →
    ∀ (S : Finset ℕ) (m : ℕ), m ∉ S → ∀ k ≤ L,
      ∫ Ws : Programs.Idx L n → ℝ, Programs.Stab.ms (fun i =>
          Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L (DepthRay.tW R S Ws) u v k i
          - Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L (DepthRay.tW R (insert m S) Ws) u v k i)
        ∂Programs.matsLaw L n ≤ (C / L) ^ 2"""),
)

_ONE_STEP_E = "{Ws : Programs.Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => DepthRay.wOf Ws k i j / Real.sqrt n) R}"


def _step(w: str) -> str:
    return f"act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, {w}, v) 1"


def _step_out(w: str) -> str:
    a = _step(w)
    return f"Programs.PreNorm.netOut act ε γ (c0 / L) L (DepthRay.run {a}).2.1 (DepthRay.run {a}).1 (DepthRay.run {a}).2.2"


_W_TRAINED, _W_ZERO = "DepthRay.wOf Ws", "fun _ _ _ => 0"
_EULER_X = "((1 - ω) * u i + DepthRay.zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l * v i)"
_EULER_OUT = ("Rules.TrainedDeep.crossN (fun i => (1 - ω) * v i - ηv * (dl (Rules.TrainedDeep.crossN v u) * u i)) "
              "(fun i => (1 - ω) * u i + DepthRay.zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v L * v i)")


def _one_step(body: str) -> str:
    body = textwrap.fill(body, 110, subsequent_indent="        ", break_long_words=False, break_on_hyphens=False)
    return f"""∀ (act dact dl : ℝ → ℝ) (A Bd Bl Bd2 Bl2 ε γ c0 R U V : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
    (∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|) → (∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) → 0 < ε → 0 ≤ c0 →
    ∀ (hd_norm_envelope : 0 ≤ R) (ηu η0 ηv ω : ℝ), ∃ C : ℝ, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ (u v : Fin n → ℝ),
      Programs.ResNet.nrm u ≤ U → Programs.ResNet.nrm v ≤ V → ∀ l ≤ L,
      {body}"""


def _event_mean(integrand: str) -> str:
    return f"∫ Ws : Programs.Idx L n → ℝ, {_ONE_STEP_E}.indicator (fun Ws => {integrand}) Ws ∂Programs.matsLaw L n"


_ZERO_GAP_X = _event_mean(
    f"Programs.Stab.ms (fun i => DepthRay.xRun {_step(_W_TRAINED)} l i - DepthRay.xRun {_step(_W_ZERO)} l i)")
_ZERO_GAP_OUT = _event_mean(f"({_step_out(_W_TRAINED)} - {_step_out(_W_ZERO)}) ^ 2")
_EULER_GAP_X = _event_mean(f"Programs.Stab.ms (fun i => DepthRay.xRun {_step(_W_TRAINED)} l i - {_EULER_X})")
_EULER_GAP_OUT = _event_mean(f"({_step_out(_W_TRAINED)} - {_EULER_OUT}) ^ 2")

TRAINED_LIMIT_ONE_STEP_ALPHA_ONE = Claim(
    name="trained_limit_one_step_alpha_one",
    used_by=("`derive_for(single-matrix pre-norm, SGD)` at alpha = 1 (`depth_ray_sgd_exponents`: residual L^-1, hidden lr L): "
             "the executed one-step trained network has a depth limit, the zero-init-branch Euler scheme"),
    statement=("On the event that every block has ‖W_k/√n‖ <= R, one SGD step (c = c0/L, η_W = η0 L, decay ω, "
               "embedding and readout lr ηu, ηv) of the executed single-matrix pre-norm network is within C/L in mean "
               "square (O(L^-1/2) in root mean square) of the same step from zero init branches, for the stream at every "
               "l <= L and for the output, uniformly in the width n. That counterpart is the exact Euler scheme "
               "(1 - ω) u + β_l v of `zbeta` (output ⟨ṽ¹, (1 - ω) u + β_L v⟩_n). Exponents only: C is double-exponential "
               "in |γ|/√ε and R. One step and one input, one decay ω for all groups, ε > 0, dact Lipschitz; the "
               "event's probability is bounded in `trained_limit_joint_ray_alpha_one` (`event_compl_le`) and T >= 2 steps are NOT "
               "covered."),
    terms=(),
    lean_identity=f"""({_one_step(f"{_ZERO_GAP_X} + {_ZERO_GAP_OUT} ≤ C / L")}) ∧
  ({_one_step(f"{_EULER_GAP_X} ≤ C / L ∧ {_EULER_GAP_OUT} ≤ C / L")})""",
)

ZERO_BRANCH_ODE_ALPHA_ONE = Claim(
    name="zero_branch_ode_alpha_one",
    used_by=("`derive_for(single-matrix pre-norm, SGD)` at alpha = 1: the Euler scheme `zbeta` of the one-step trained "
             "network as an ODE in depth, and its coefficient κ_n at a fixed β as a width limit"),
    statement=("At c = c0/L, η_W = η0 L, `zbeta` tracks a solution β of β' = -c0² η0 ℓ'(⟨v, u⟩_n) κ_n(β), β(0) = "
               "-ηu ℓ'(⟨v, u⟩_n), within C/L for every l <= L and every width. For rows (u_i, v_i) iid N(0, I₂) and a fixed β, "
               "E|κ_n(β) - κ(β)|, E|⟨v, u⟩_n|, E|ms u - 1| and E|ms v - 1| are at most C/√n, κ_n(β) = ⟨act(nz u), act(nz((1 - ω) u "
               "+ β v))⟩_n and κ its Gaussian expectation. Not covered: the LLN uniform in β (the joint limit in n and L "
               "avoids it: `trained_limit_joint_ray_alpha_one`)."),
    terms=(),
    lean_identity="""(∀ (act dact dl : ℝ → ℝ) (A Bd Bl ε γ ω : ℝ), 0 < ε → Programs.ResNet.Bounds act dact dl A Bd Bl →
    ∀ (c0 ηu η0 V : ℝ), ∃ C : ℝ, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → ∀ (u v : Fin n → ℝ), Programs.ResNet.nrm v ≤ V →
      ∃ β : ℝ → ℝ, β 0 = DepthRay.zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v 0 ∧
        (∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt β
          (-(c0 ^ 2 * η0 * dl (Rules.TrainedDeep.crossN v u)) * DepthRay.kap act ε γ ω u v (β t)) (Set.Icc 0 1) t) ∧
        ∀ l ≤ L, |DepthRay.zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l - β (l / L)| ≤ C / L) ∧
  (∀ (act dact dl : ℝ → ℝ) (A Bd Bl ε γ : ℝ), 0 < ε → Programs.ResNet.Bounds act dact dl A Bd Bl → ∀ (ω β : ℝ),
    ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, 0 < n →
      ∫ X : Fin n → Fin 2 → ℝ, |DepthRay.kap act ε γ ω (fun i => X i 0) (fun i => X i 1) β - DepthRay.kapLim act ε γ ω β|
        ∂DepthRay.rowLaw n ≤ C / Real.sqrt n) ∧
  (∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, 0 < n →
    ∫ X : Fin n → Fin 2 → ℝ, |Rules.TrainedDeep.crossN (fun i => X i 1) (fun i => X i 0)| ∂DepthRay.rowLaw n
      ≤ C / Real.sqrt n) ∧
  (∀ a : Fin 2, ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, 0 < n →
    ∫ X : Fin n → Fin 2 → ℝ, |Programs.Stab.ms (fun i => X i a) - 1| ∂DepthRay.rowLaw n ≤ C / Real.sqrt n)""",
)

TRAINED_LIMIT_JOINT_RAY_ALPHA_ONE = Claim(
    name="trained_limit_joint_ray_alpha_one",
    used_by=("`derive_for(single-matrix pre-norm, SGD)` at alpha = 1 (`depth_ray_sgd_exponents`): the one-step trained "
             "output has a joint width-depth limit"),
    statement=("At Gaussian init (embedding and readout rows iid N(0, I₂), blocks iid N(0, 1)), the output after one SGD step "
               "at c = c0/L, η_W = η0 L converges in probability to (1 - ω)(β*(1) - ηv ℓ'(0)), β* the solution of "
               "β' = -c0² η0 ℓ'(0) κ(β), β*(0) = -ηu ℓ'(0), as n, L → ∞ along every ray with L q^n → 0 (q < 1 needs "
               "operator-norm level >= 4.27; any log L = O(n), e.g. n = L, by choosing the level). One input, ε > 0, one decay "
               "ω for all groups, dact and ℓ' Lipschitz (bounded ℓ' excludes the squared loss). Not covered: T >= 2 steps; "
               "the limit's dependence on the hidden-block lr is proved for act = id only "
               "(`trained_limit_joint_ray_nondegenerate`)."),
    terms=(),
    lean_identity="""∀ (act dact dl : ℝ → ℝ) (A Bd Bl Bd2 Bl2 ε γ c0 : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl →
  (∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|) → (∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) → 0 < ε → 0 ≤ c0 →
  ∀ (ηu η0 ηv ω : ℝ), ∃ βs : ℝ → ℝ, βs 0 = -(ηu * dl 0) ∧
    (∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt βs (-(c0 ^ 2 * η0 * dl 0) * DepthRay.kapLim act ε γ ω (βs t))
      (Set.Icc 0 1) t) ∧
    ∀ (a t : ℝ), 0 < a → 2 * a < 1 → 0 ≤ t → ∀ nN LN : ℕ → ℕ, Filter.Tendsto nN Filter.atTop Filter.atTop →
      Filter.Tendsto LN Filter.atTop Filter.atTop →
      Filter.Tendsto (fun N => (LN N : ℝ) * ((1 + 2 / a) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) Filter.atTop (nhds 0) →
      ∀ r > 0, Filter.Tendsto (fun N => ((DepthRay.rowLaw (nN N)).prod (Programs.matsLaw (LN N) (nN N)))
        {p | r ≤ |DepthRay.fOne act dact dl ε γ c0 ηu η0 ηv ω (LN N) (nN N) p - (1 - ω) * (βs 1 - ηv * dl 0)|})
        Filter.atTop (nhds 0)""",
)

_JOINT_ODE = ("∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt {b} (-(c0 ^ 2 * {lr} * dl 0) * DepthRay.kapLim id ε γ ω ({b} t)) "
              "(Set.Icc 0 1) t")

TRAINED_LIMIT_JOINT_RAY_NONDEGENERATE = Claim(
    name="trained_limit_joint_ray_nondegenerate",
    used_by=("the joint limit of `trained_limit_joint_ray_alpha_one` is nondegenerate: the hidden blocks' alpha = 1 lr "
             "moves it"),
    statement=("For act = id (an instance of `trained_limit_joint_ray_alpha_one`), ε > 0, γ ≠ 0, ω < 1, c0 > 0 and ℓ'(0) ≠ 0, "
               "the limit f* = (1 - ω)(β*(1) - ηv ℓ'(0)) with hidden-block lr η0 ≠ 0 differs from the limit with η0 = 0 "
               "(frozen hidden blocks) in the direction -sign(η0 ℓ'(0)): η0 ℓ'(0) (f* - f*₀) < 0. This is κ > 0 for act = id "
               "(E g₀² = 1, E g₀g₁ = 0), so β*(1) - β*(0) = -c0² η0 ℓ'(0) ∫κ(β*) ≠ 0."),
    terms=(),
    lean_identity=f"""∀ (dl : ℝ → ℝ) (Bl Bl2 ε γ c0 ηu η0 ηv ω : ℝ) (βs β0 : ℝ → ℝ),
  Programs.ResNet.Bounds id (fun _ => 1) dl 1 1 Bl → (∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) → 0 < ε → γ ≠ 0 → 0 < c0 →
  ω < 1 → η0 ≠ 0 → dl 0 ≠ 0 →
  ∀ (hd_ode_initial : βs 0 = -(ηu * dl 0)) (hd_ode_initial : β0 0 = -(ηu * dl 0))
    (hd_ode_solution : {_JOINT_ODE.format(b="βs", lr="η0")})
    (hd_ode_solution : {_JOINT_ODE.format(b="β0", lr="0")}),
  η0 * dl 0 * ((1 - ω) * (βs 1 - ηv * dl 0) - (1 - ω) * (β0 1 - ηv * dl 0)) < 0""",
)

# ---------------------------------------------------------------------------------------------------------------------
# the prop channel's prefix bound on the executed linear Gaussian stack, alpha = 1/2
# ---------------------------------------------------------------------------------------------------------------------

_DH = "DepthRay.DriftHalf"

PREFIX_LINEAR_ONE_STEP_ALPHA_HALF = Claim(
    name="prefix_linear_one_step_alpha_half",
    used_by=("`assumptions.DEPTH_COHERENCE` / `rules.depth_coherence` at alpha = 1/2 (the prop channel read independently): "
             "the prefix bound on the executed linear Gaussian residual stack"),
    statement=("For the executed linear residual network (`ResNet.netX` / `netStep` with act = id, blocks W_l/√n with W_l "
               "iid N(0, 1)), the linear loss ℓ' ≡ -1 and a Gaussian readout, let δx_l be the derivative at t = 0 of the stream "
               "after one executed SGD step at rates (tη, tηE/n). At c = c0/√L the prop increments Q_l = c B_l δx_l satisfy "
               "E‖Σ_(l<j) Q_l‖² <= e^(3 c0²) c0² (5 + 3 c0²)/L · Σ_(l<j) E‖δx_l‖² for every j <= L, width n and depth L: the "
               "expectation form of `PrefixSlack` with no slack. Not covered: nonlinear blocks, several inputs, T > 1 steps, "
               "finite rates and the pathwise max-over-j form."),
    terms=(),
    lean_identity=f"""∀ (n L : ℕ) [hr_at_least_one_term : NeZero n] (η ηE : ℝ) (e : Fin n → ℝ)
    (hr_at_least_one_term : 0 < L) (c0 ηv : ℝ) (j : ℕ) (hd_layer_index : j ≤ L),
  ∫ ω : {_DH}.Idx n L → ℝ, dotProduct
      (∑ l ∈ Finset.range j, (c0 / Real.sqrt L) • ({_DH}.Bof ({_DH}.Zof L ω) l).mulVec
        ({_DH}.execDX L (c0 / Real.sqrt L) η ηE ηv e ω l))
      (∑ l ∈ Finset.range j, (c0 / Real.sqrt L) • ({_DH}.Bof ({_DH}.Zof L ω) l).mulVec
        ({_DH}.execDX L (c0 / Real.sqrt L) η ηE ηv e ω l)) ∂Rules.Trained.Witness.gaussPi ({_DH}.Idx n L)
    ≤ Real.exp (3 * c0 ^ 2) * c0 ^ 2 * (5 + 3 * c0 ^ 2) / L *
      ∑ l ∈ Finset.range j, ∫ ω : {_DH}.Idx n L → ℝ,
        dotProduct ({_DH}.execDX L (c0 / Real.sqrt L) η ηE ηv e ω l) ({_DH}.execDX L (c0 / Real.sqrt L) η ηE ηv e ω l)
        ∂Rules.Trained.Witness.gaussPi ({_DH}.Idx n L)""",
)

CLAIMS = (DEPTH_RAY_SGD_EXPONENTS, AVG_OPNORM_EVENT, PRENORM_SGD_T_STEPS_ALPHA_ONE, PRENORM_SGD_T_STEPS_ALPHA_ONE_RHO,
          PRENORM_ONE_STEP_LOWER_ALPHA_ONE, PRENORM_ONE_STEP_LOWER_ALPHA_ONE_SMALL, DEPTH_COHERENCE_SLACK, PREFIX_L2,
          PREFIX_MAX_SLACK, STREAM_MIN_MS, INIT_BACKWARD_ALPHA_HALF, INIT_STREAM_MS_JOINT_RAY, PRENORM_MLP_TRAINED_ALPHA_ONE,
          NGPT_MLP_TRANSPORT, NGPT_TRANSPORT_LOCAL, NGPT_MLP_TRANSPORT_INIT, INIT_STREAM_LIMIT_ALPHA_ONE, BACKWARD_LEAVE_ONE_OUT,
          TRAINED_LIMIT_ONE_STEP_ALPHA_ONE, ZERO_BRANCH_ODE_ALPHA_ONE, TRAINED_LIMIT_JOINT_RAY_ALPHA_ONE,
          TRAINED_LIMIT_JOINT_RAY_NONDEGENERATE, PREFIX_LINEAR_ONE_STEP_ALPHA_HALF)
EXTRA_THEOREMS: tuple[str, ...] = (
    "DepthRay.sgd_core", "DepthRay.inv_run", "DepthRay.rr_run", "DepthRay.nrm_netX_le_avg", "DepthRay.nrm_netDk_le_avg",
    "DepthRay.align_of_small", "DepthRay.nrm_vjp_le_sharp", "Rules.TrainedDeep.prefix_slack_le",
    "DepthRay.kolmogorov_orth", "DepthRay.kolmogorov_orth_vec", "DepthRay.netX_min_ms", "DepthRay.init_suffix_bound",
    "DepthRay.stream_ms_init_limit_gap", "DepthRay.qseq_euler", "DepthRay.two_matrix_init_limit", "DepthRay.ngpt_transport",
    "DepthRay.ngpt_transport_init_bf", "DepthRay.ngpt_transport_expanding", "DepthRay.stream_init_limit",
    "DepthRay.flip_sum_ms", "DepthRay.hadamard_transpose", "Rules.TrainedDeep.PMStack.of_ptAdamW",
    "DepthRay.loo_core", "DepthRay.hadamard_loo", "DepthRay.init_fwd_L2", "DepthRay.init_bwd_L2", "DepthRay.x1_loo_L2",
    "DepthRay.noise_L2", "DepthRay.stream1_L2", "DepthRay.ode_exists", "DepthRay.lln_L2",
    "DepthRay.DriftHalf.prefix_iso", "DepthRay.DriftHalf.prefix_tangent", "DepthRay.euler_path",
    "NormStreamJoint.ngpt_transport_floor", "NormStreamJoint.ngpt_mlp_transport_local",
    "NormStreamJoint.ngpt_transport_local_witness", "DepthRay.zbeta_limit_pw", "DepthRay.event_compl_le", "DepthRay.prob_joint_le", "DepthRay.prob_zero_le",
)

__all__ = claim_exports(globals())
