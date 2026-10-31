"""Joint width-depth limit along the depth ray (task 45): the engine's depth exponents, the alpha = 1 SGD stability and
lower bounds on the executed single-matrix pre-norm stack, the depth-coherence predicate, and the init stream's scale.

Lean: statements generated into `formal/TensorEngine/Generated/DepthRay.lean`; proofs in `Proofs/DepthRay.lean` (one
`<claim>_identity_holds` per claim, each applying a module theorem of `Proofs/DepthRay/`)."""
from __future__ import annotations

from fractions import Fraction

from .core import Claim, claim_exports

AREA = "DepthRay"
LEAN_IMPORTS: tuple[str, ...] = (
    "Mathlib.Analysis.SpecialFunctions.Pow.Real", "TensorEngine.Proofs.DepthRay.Lower", "TensorEngine.Proofs.DepthRay.Prefix",
    "TensorEngine.Proofs.DepthRay.StreamScale", "TensorEngine.Proofs.DepthRay.TStep")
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
∀ (L c0 η0 : ℝ), 0 < L →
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
    statement=("For L independent n × n standard Gaussian blocks (`Programs.matsLaw`, n > 0), with probability at least "
               "1 - √n √((81 e^-8)^n), independently of L, there are R_l >= 0 with ‖W_l/√n‖ <= R_l for every block and "
               "Σ_{l<L} R_l <= 9 L: the block-averaged operator norm is at most 9 (blocks above 8 contribute their Frobenius "
               "norm, whose first moment on that event is small). This is the hypothesis of the alpha = 1 SGD theorems with "
               "R̄ = 9 on every ray n -> infinity, with no width-depth relation; the bound ‖W_l/√n‖ <= 8 for every block at "
               "once needs a union bound that grows with L. Gaussian init blocks only: nothing about trained weights."),
    terms=(),
    lean_identity="""∀ (L n : ℕ), 0 < n →
  Programs.matsLaw L n {Ws | ¬ ∃ R : ℕ → ℝ, (∀ l, 0 ≤ R l) ∧
      (∀ w : Fin L, Programs.Stab.OpNormLe (fun i j => Programs.blk Ws w i j / Real.sqrt n) (R w)) ∧
      ∑ l ∈ Finset.range L, R l ≤ 9 * L}
    ≤ ENNReal.ofReal (Real.sqrt n * Real.sqrt ((81 * Real.exp (-8)) ^ n))""",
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

_SGD_HEAD = """∀ (act dact dl : ℝ → ℝ) (ε γ ω A Bd Bl : ℝ), Programs.ResNet.Bounds act dact dl A Bd Bl → {eps} →{rho}
  ∀ (c0 η0 Rbar U V : ℝ) (T : ℕ), 0 ≤ c0 → 0 ≤ η0 → 0 ≤ ω → ω ≤ 1 → 0 ≤ Rbar →{uv}{theta}
  ∃ C : ℝ, 0 ≤ C ∧ ∀ (n L : ℕ), 0 < n → 0 < L → ∀ (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (R : ℕ → ℝ),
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
               "Upper bounds only (no lower bound on any change); the constants go through the norm's gain 2|γ|/√ε, "
               "vacuous at realistic eps, so `prenorm_sgd_t_steps_alpha_one_rho` is the usable form; a single-matrix "
               "block, not the engine's two-matrix MLP."),
    terms=(),
    lean_identity=(_SGD_HEAD.format(eps="0 < ε", rho="", uv="", theta="", scale="") + _SGD_CONCLUSIONS),
)

PRENORM_SGD_T_STEPS_ALPHA_ONE_RHO = Claim(
    name="prenorm_sgd_t_steps_alpha_one_rho",
    used_by=("derive_for(prenorm_mlp_stack-like single-matrix graph, SGD) at alpha = 1 (residual L^-1, hidden lr L: the "
             "constants of `depth_ray_sgd_exponents`): the same exponents at the engine's eps, in terms of the stream's scale"),
    statement=(_SGD_SCOPE + "As `prenorm_sgd_t_steps_alpha_one` for eps >= 0 (eps = 0 allowed) with the norm's gain read at "
               "the stream's scale: if every init stream has r(x_l) = √(ms x_l + ε) >= 2ρ and η0 + ω <= thetaStar (a "
               "threshold depending only on T, c0, A, Bd, Bl, γ, ρ, R̄, U, V), the norm's divisor stays >= ρ along all T "
               "steps and the five bounds hold with C independent of n and L. Upper bounds only; the lr-plus-decay "
               "threshold is sufficient, not shown necessary; the init scale r >= 2ρ is a hypothesis (the forward "
               "stream bound is `stream_min_ms`); single-matrix block, one input, one decay for all groups."),
    terms=(),
    lean_identity=(_SGD_HEAD.format(
        eps="0 ≤ ε", rho=" ∀ ρ : ℝ, 0 < ρ →", uv=" 0 ≤ U → 0 ≤ V →",
        theta="\n  η0 + ω ≤ DepthRay.thetaStar c0 A Bd Bl γ ρ Rbar T U V →",
        scale="\n    (∀ l ≤ L, 2 * ρ ≤ Programs.PreNorm.rr ε (Programs.PreNorm.netX act ε γ (c0 / L) W u l)) →")
        + _SGD_CONCLUSIONS),
)

# ---------------------------------------------------------------------------------------------------------------------
# the first step's lower bounds
# ---------------------------------------------------------------------------------------------------------------------

_LOWER_ARGS = "act dact dl ε γ (c0 / L) η0 (η0 * L) η0 L W u v"
_ALIGN = f"""(∀ l < L, θ * Programs.ResNet.nrm (Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L W u v 0) ^ 2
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
    lean_identity=f"""∀ (act dact dl : ℝ → ℝ) (ε γ : ℝ) (n L : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ), 0 < L →
  ∀ (c0 η0 θ ζ : ℝ), 0 ≤ η0 → 0 ≤ θ → 0 ≤ ζ →
    {_ALIGN} →
    (∀ l < L, ζ ≤ DepthRay.ipBlk {_LOWER_ARGS} l) →
    (∀ l < L, c0 ^ 2 * η0 * ζ * θ * Programs.ResNet.nrm (Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L W u v 0) / L
        ≤ Programs.ResNet.nrm (Programs.PreNorm.ownBlk {_LOWER_ARGS} l)) ∧
    c0 ^ 2 * η0 * ζ * θ * Programs.ResNet.nrm (Programs.PreNorm.netDk act dact dl ε γ (c0 / L) L W u v 0)
      ≤ Programs.ResNet.nrm (fun i => ∑ l ∈ Finset.range L, Programs.PreNorm.ownBlk {_LOWER_ARGS} l i)""",
)

_THETA = "(2 - Real.exp (c0 * Rbar * Bd * (|γ| / ρ)))"

PRENORM_ONE_STEP_LOWER_ALPHA_ONE_SMALL = Claim(
    name="prenorm_one_step_lower_alpha_one_small",
    used_by=("the same reading as `prenorm_one_step_lower_alpha_one` in the small-c0 regime: the alignment θ derived from "
             "the per-block operator norms and the stream's scale"),
    statement=("The core with θ discharged: for per-block ‖W_l/√n‖ <= R_l (Σ R_l <= R̄ L), the stream's scale ρ <= r(x⁰_l) and "
               "c0 R̄ Bd |γ|/ρ < log 2, the backward alignment holds with θ = 2 - exp(c0 R̄ Bd |γ|/ρ) > 0, so with μ <= |ℓ'(f)|, "
               "ν <= ‖v‖ and ζ as before each own update has norm at least c0² η0 ζ θ μ ν/L and their sum at least "
               "c0² η0 ζ θ μ ν. The smallness is a restriction on c0 R̄ Bd |γ|/ρ: alignment at c0 = O(1) is open, and ζ, μ, "
               "ν are hypotheses (nonvanishing is not derived)."),
    terms=(),
    lean_identity=f"""∀ (act dact dl : ℝ → ℝ) (A Bd Bl ε γ ρ : ℝ) (n L : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
    (R : ℕ → ℝ), 0 < L → 0 ≤ ε → Programs.ResNet.Bounds act dact dl A Bd Bl → 0 < ρ → (∀ l, 0 ≤ R l) →
  (∀ l < L, Programs.Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) →
  ∀ (Rbar c0 η0 μ ν ζ : ℝ), ∑ l ∈ Finset.range L, R l ≤ Rbar * L → 0 ≤ c0 → 0 ≤ η0 →
    (∀ l < L, ρ ≤ Programs.PreNorm.rr ε (Programs.PreNorm.netX act ε γ (c0 / L) W u l)) →
    c0 * Rbar * Bd * (|γ| / ρ) < Real.log 2 → 0 ≤ ν → 0 ≤ ζ →
    μ ≤ |dl (Programs.PreNorm.netOut act ε γ (c0 / L) L W u v)| → ν ≤ Programs.ResNet.nrm v →
    (∀ l < L, ζ ≤ DepthRay.ipBlk {_LOWER_ARGS} l) →
    (∀ l < L, c0 ^ 2 * η0 * ζ * {_THETA} * μ * ν / L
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
               "(4 mxs s_0 + 4 c2 + 4 K0 k² L y) exp(4 K0 k² L) (Gronwall; uniform in depth iff k² L = O(1)); a ReLU prop "
               "channel is DC(2γ² K0) up to an additive 2 c3 given DC of the base maps on the moved input and an additive "
               "remainder bound c3; and at k = c0/L with mxs s_l <= M the prop sum has mxs at most K0 c0² (M + y)/L, "
               "the engine's L^-1/2 root-mean-square entry (Cauchy-Schwarz alone gives O(1)). That the predicate holds "
               "for gradient histories is NOT proved (open); K0, y, c2, c3 are hypotheses."),
    terms=(),
    lean_identity=f"""(∀ (T n : ℕ) (S : ℕ → {_TD}.Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (c2 K0 y : ℝ) (L : ℕ), 0 < L →
    0 ≤ K0 → 0 ≤ y →
    (∀ j ≤ L, k ^ 2 * {_TD}.mxs T n ({_TD}.subsum S k x0 s0 j 0) + k ^ 2 * {_TD}.mxs T n ({_TD}.subsum S k x0 s0 j 1) ≤ c2) →
    {_TD}.PrefixSlack S k x0 s0 ({_DB}) L K0 y →
    ∀ j ≤ L, {_MS_S} ≤ (4 * {_TD}.mxs T n s0 + 4 * c2 + 4 * K0 * k ^ 2 * L * y) * Real.exp (4 * K0 * k ^ 2 * L)) ∧
  (∀ (T n : ℕ) (S : ℕ → {_TD}.Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (L : ℕ) (γ K0 y c3 : ℝ),
    {_TD}.PrefixSlack S k x0 s0 ({_TD}.initProp S k x0 s0) L K0 y →
    k ^ 2 * L * ∑ l ∈ Finset.range L, {_TD}.mxs T n ({_TD}.remProp S k x0 s0 γ l) ≤ c3 →
    ∀ j ≤ L, {_TD}.mxs T n (fun i a => ∑ l ∈ Finset.range j, k * (S l).db ({_TD}.subx S k x0 s0 l) ({_TD}.subs S k x0 s0 l) 2 i a)
      ≤ 2 * γ ^ 2 * K0 * k ^ 2 * (∑ l ∈ Finset.range j, {_TD}.mxs T n ({_TD}.subs S k x0 s0 l) + L * y) + 2 * c3) ∧
  (∀ (T n : ℕ) (S : ℕ → {_TD}.Sub T n) (x0 s0 : Fin T → Fin n → ℝ) (v : ℕ → Fin T → Fin n → ℝ) (L : ℕ), 0 < L →
    ∀ (c0 K0 y M : ℝ), 0 ≤ K0 → (∀ l < L, {_TD}.mxs T n ({_TD}.subs S (c0 / L) x0 s0 l) ≤ M) →
    {_TD}.PrefixSlack S (c0 / L) x0 s0 v L K0 y →
    ∀ j ≤ L, {_TD}.mxs T n (fun i a => ∑ l ∈ Finset.range j, c0 / L * v l i a) ≤ K0 * c0 ^ 2 * (M + y) / L)""",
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
    lean_identity=f"""∀ {{Ω : Type*}} [MeasureSpace Ω] {{n L : ℕ}}, 0 < L →
  ∀ (ξ b : ℕ → Ω → EuclideanSpace ℝ (Fin n)) (d : ℕ → Ω → ℝ) (V B : ℝ), 0 ≤ V → 0 ≤ B →
    (∀ l, MemLp (ξ l) 2 volume) → (∀ l, MemLp (b l) 2 volume) → {_ORTH} →
    (∀ l < L, ∫ ω, ‖ξ l ω‖ ^ 2 ≤ V / L * ∫ ω, d l ω ^ 2) →
    (∀ j ≤ L, ∑ l ∈ Finset.range j, ∫ ω, ‖b l ω‖ ^ 2 ≤ B / L ^ 2 * ∑ l ∈ Finset.range j, ∫ ω, d l ω ^ 2) →
    ∀ j ≤ L, ∫ ω, ‖∑ l ∈ Finset.range j, (ξ l ω + b l ω)‖ ^ 2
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
    lean_identity=f"""∀ {{Ω : Type*}} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {{n L : ℕ}}
    (ℱ : Filtration ℕ (inferInstance : MeasurableSpace Ω)) (ξ b : ℕ → Ω → EuclideanSpace ℝ (Fin n)),
  (∀ l, MemLp (ξ l) 2 volume) → (∀ l, MemLp (b l) 2 volume) → {_ORTH} →
  Submartingale (fun j ω => ‖∑ l ∈ Finset.range j, ξ l ω‖ ^ 2) ℱ volume →
  ∀ (y : ℝ), 0 < y →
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
             "depth) and the stated `norm eps dominance` assumption (`assumptions.NORM_EPS_DOMINANCE`) at init, on every ray"),
    statement=("A stream x_(k+1) = x_k + c B_k y_k(x_k)/√n with fresh Gaussian blocks B_k, causal branches y_k and "
               "ms y_k <= Y has, with probability at least 1 - 4 c² L Y (ms u + c² L Y)/(n t²), ms(x_l) >= ms(u) - t for every "
               "l <= L (Kolmogorov's inequality on orthogonal increments, no depth-dependent union bound). On the engine's ray "
               "c = c0 L^-α with α >= 1/2 the bound is independent of L and tends to 0 as n -> infinity, for the "
               "single-matrix pre-norm stack (Y = A²γ²) and, up to L (81 e^-8)^n, the two-matrix block with a relu branch. "
               "The stream's second moment is then at least the embedding's up to t, so the stated `norm eps dominance` "
               "(ε below the normalising second moment) holds at init whenever ms u - t exceeds a multiple of ε; "
               "covered at init only (not the trained stream) and for these two block shapes."),
    terms=(),
    lean_identity=f"""(∀ (L n : ℕ), 0 < n → ∀ (c Y t : ℝ), 0 < t → 0 ≤ Y → ∀ (u : Fin n → ℝ)
    (y : ℕ → (Programs.Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ),
    (∀ k, Measurable (fun p : (Programs.Idx (2 * L) n → ℝ) × (Fin n → ℝ) => y k p.1 p.2)) →
    (∀ k Ws Ws' x, (∀ p : Programs.Idx (2 * L) n, ((p.1 : ℕ) < k ∨ L ≤ (p.1 : ℕ)) → Ws p = Ws' p) → y k Ws x = y k Ws' x) →
    (∀ k Ws x, {_MS} (y k Ws x) ≤ Y) →
    Programs.matsLaw (2 * L) n {{Ws | ∃ l ≤ L, {_MS} (DepthRay.gstream c u y Ws l) < {_MS} u - t}}
      ≤ ENNReal.ofReal (4 * c ^ 2 * L * Y * ({_MS} u + c ^ 2 * L * Y) / (n * t ^ 2))) ∧
  (∀ (L n : ℕ), 0 < n → ∀ (act : ℝ → ℝ) (A ε γ c₀ α t : ℝ), 0 ≤ ε → 0 < t → 0 ≤ A → act 0 = 0 →
    (∀ x y, |act x - act y| ≤ A * |x - y|) → Measurable act → 1 / 2 ≤ α → 1 ≤ L → ∀ (u : Fin n → ℝ),
    Programs.matsLaw (2 * L) n {{Ws | ∃ l ≤ L,
        {_MS} (Programs.PreNorm.netX act ε γ (c₀ * (L : ℝ) ^ (-α)) (DepthRay.wOf Ws) u l) < {_MS} u - t}}
      ≤ ENNReal.ofReal (4 * c₀ ^ 2 * (A ^ 2 * γ ^ 2) * ({_MS} u + c₀ ^ 2 * (A ^ 2 * γ ^ 2)) / (n * t ^ 2))) ∧
  (∀ (L n : ℕ), 0 < n → ∀ (ε c t : ℝ), 0 ≤ ε → 0 < t → ∀ (u : Fin n → ℝ),
    Programs.matsLaw (2 * L) n {{Ws | ∃ l ≤ L, {_MS} (DepthRay.gstream c u (DepthRay.yRaw ε) Ws l) < {_MS} u - t}}
      ≤ ENNReal.ofReal (4 * c ^ 2 * L * 64 * ({_MS} u + c ^ 2 * L * 64) / (n * t ^ 2))
        + L * ENNReal.ofReal ((81 * Real.exp (-8)) ^ n))""",
)

CLAIMS = (DEPTH_RAY_SGD_EXPONENTS, AVG_OPNORM_EVENT, PRENORM_SGD_T_STEPS_ALPHA_ONE, PRENORM_SGD_T_STEPS_ALPHA_ONE_RHO,
          PRENORM_ONE_STEP_LOWER_ALPHA_ONE, PRENORM_ONE_STEP_LOWER_ALPHA_ONE_SMALL, DEPTH_COHERENCE_SLACK, PREFIX_L2,
          PREFIX_MAX_SLACK, STREAM_MIN_MS)
EXTRA_THEOREMS: tuple[str, ...] = (
    "DepthRay.sgd_core", "DepthRay.inv_run", "DepthRay.rr_run", "DepthRay.nrm_netX_le_avg", "DepthRay.nrm_netDk_le_avg",
    "DepthRay.align_of_small", "DepthRay.nrm_vjp_le_sharp", "Rules.TrainedDeep.prefix_slack_le",
    "DepthRay.kolmogorov_orth", "DepthRay.netX_min_ms",
)

__all__ = claim_exports(globals())
