"""Update response: how an update dW acts on the layer's input (aligned, independent, sign / Adam,
flat / Muon), and Newton-Schulz.

Lean: statements generated into `formal/TensorEngine/Generated/Updates.lean`; proofs in
`formal/TensorEngine/Proofs/Updates.lean`."""
from __future__ import annotations

from .core import Bounds, Claim, Enclosure, F, PROBABILITY, claim_exports
from ..assumptions import (ATTAINED_ACCUMULATED_UPDATE, ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, ATTAINED_STEP_ACTION,
                           CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, FLAT_SPECTRUM, ORTHOGONAL_SATURATED_BRANCH_PREMISE,
                           ROW_SPACE_SHARE, UPDATE_INPUT_ALIGNMENT)

AREA = "Updates"
# Lean modules the generated statements import: the area's executable ops (`Ops/Updates.lean`) and the shared
# bridge to ℝ (`OpsReal.lean`)
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Basic.Real.Sign",
                                 "Mathlib.Probability.Distributions.Gaussian.Real",
                                 "TensorEngine.Ops.Updates", "TensorEngine.OpsReal")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

ALIGNED_UPDATE_ACTION = Claim(
    name="aligned_update_action",
    bounds=Bounds.EXACT,
    used_by="rules.update_gains ('aligned': an update built from the input acts with gain fan_in)",
    statement=("An update aligned with the input, dW_ij = a_i x_j, acts on x through the executed linear map "
               "(`Ops.linear`, fused factor k) as y_i = k a_i sum_j x_j^2 (exactly). With n = N^f inputs of "
               "RMS N^x and update entries of scale N^u (u = exponent of a plus x), the output's exponent is "
               "u + f + x (plus the factor's exponent, which the rule adds as for every use of the map)."),
    terms=((("update", F(1)), ("fan_in", F(1)), ("x", F(1))),),
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (a : Fin m → ℝ) (x : Fin n → ℝ) (i : Fin m),
  Ops.linear k (fun i' j => a i' * x j) x i = k * (a i * ∑ j, x j ^ 2)
""",
    lean_scaling="""
∀ (N f α ξ : ℝ), 0 < N →
  N ^ α * (N ^ f * (N ^ ξ) ^ 2) = N ^ ({c0_update} * (α + ξ) + {c0_fan_in} * f + {c0_x} * ξ)
""",
    rests=(UPDATE_INPUT_ALIGNMENT,),
)

INDEPENDENT_UPDATE_ACTION = Claim(
    name="independent_update_action",
    bounds=Bounds.EXACT,
    used_by="rules.update_gains ('independent': an update independent of the input acts with gain fan_in/2)",
    statement=("An update independent of the input acts like a random matrix (CLT), through the executed "
               "linear map (`Ops.linear`, fused factor k): row i's entries D_ij independent (over j), mean zero, "
               "second moment s^2, in L^2; the input X_j random, in L^2, and the row (D_ij)_j independent of the "
               "input vector (X_j)_j: E[y_i^2] = k^2 s^2 sum_j E[X_j^2] (exact; x need not be independent across "
               "j or mean zero). With n = N^f inputs of RMS N^x and update entries of scale N^u, the output's "
               "exponent is u + f/2 + x (plus the factor's exponent, which the rule adds). Same mathematics as "
               "`linear_init_forward` (there x is fixed), stated for a random input independent of the update."),
    terms=((("update", F(1)), ("fan_in", F(1, 2)), ("x", F(1))),),
    lean_identity=PROBABILITY + """
  (m n : ℕ) (k s : ℝ) (D : Fin m → Fin n → Ω → ℝ) (X : Fin n → Ω → ℝ) (i : Fin m),
  ∀ (hr_memlp_two : ∀ j, MemLp (D i j) 2 volume),
  ∀ (hr_memlp_two : ∀ j, MemLp (X j) 2 volume),
  iIndepFun (D i) →
  IndepFun (fun ω j => D i j ω) (fun ω j => X j ω) →
  (∀ j, ∫ ω, D i j ω = 0) →
  (∀ j, ∫ ω, (D i j ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.linear k (fun i' j => D i' j ω) (fun j => X j ω) i) ^ 2
    = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (X j ω) ^ 2)
""",
    lean_scaling="""
∀ (N f α ξ : ℝ), 0 < N →
  (N ^ α) ^ 2 * (N ^ f * (N ^ ξ) ^ 2) = (N ^ ({c0_update} * α + {c0_fan_in} * f + {c0_x} * ξ)) ^ 2
""",
    rests=(ATTAINED_STEP_ACTION, ATTAINED_ACCUMULATED_UPDATE, ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR),
)

SIGN_UPDATE_COHERENCE = Claim(
    name="sign_update_coherence",
    bounds=Bounds.EXACT,
    used_by="rules.update_gains ('sign': Adam / sign descent, coherent part diluted by P_eff positions)",
    statement=("Sign (Adam-like) update dW_ij = sign(c_i x_j + R_ij) acting on x through the executed linear map "
               "(`Ops.linear`, fused factor k; sign(0) = 0 as torch.sign). Model (approximations, from "
               "docs/findings.md 'Theory of Adam's update coherence'): G_ij = c_i x_j + R_ij is the summed gradient "
               "with the input x's own contribution c_i x_j split off (c_i normalised); x_j ~ N(0, 1) i.i.d. "
               "(features independent across j), R_ij ~ N(0, v) Gaussian (CLT over the other positions), v > 0, and "
               "the pairs (x_j, R_ij) independent across j with x_j independent of R_ij (positions independent of "
               "x; correlated positions enter through c). Then, exactly: "
               "E[(sum_j x_j sign(c x_j + R_j))^2] = n^2 mu^2 + n (1 - mu^2) with "
               "mu = E[x sign(c x + R)] = sqrt(2/pi) c / sqrt(c^2 + v) (Stein-type identity, Lean "
               "`sign_stein_identity`), times k^2. With c^2 / (c^2 + v) = 1/P_eff (the definition of P_eff) the "
               "sum is diluted: within constant factors (1 - 2/pi and 1) it is n^2/P_eff + n, so the RMS gain "
               "exponent is max(f - p/2, f/2) for n = N^f, P_eff = N^p, P_eff >= 1. The rule uses only this "
               "exponent reading; the constant sqrt(2/pi) is in the Lean statement (Python cannot hold pi exactly). "
               "This covariance-based P_eff reading is an assumption for conditionally Gaussian coordinates "
               "(assumptions.CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE): for activated inputs covariance errs in both "
               "directions and in sign. "
               "Beyond step 1 (round 3): for the executed Adam EMAs (zero-initialised, bias-corrected) and a "
               "gradient whose direction is fixed across steps, g_t,ij = alpha_t G_ij (one scalar schedule alpha_t "
               "for all entries, e.g. a repeated example or a persistent direction with a varying loss scale), "
               "exactly m_t = G m^alpha_t, v_t = G^2 v^alpha_t, the step is m^^alpha G / (|G| sqrt(v^^alpha) + eps), "
               "and at eps = 0 it is rho_t sign(G) with rho_t = m^^alpha / sqrt(v^^alpha) the same for every entry "
               "(m^^, v^^ bias-corrected). So Adam's update is the step-1 sign update scaled by rho_t, and through "
               "the linear map (linear in the update) the identity above holds with the extra factor rho_t^2: "
               "rho = 1 for constant alpha, rho in [alpha_min/alpha_max, alpha_max/alpha_min] for 0 < alpha_min <= "
               "alpha_t <= alpha_max (`adam_step_bound`, (c)). Not covered: gradients whose direction changes "
               "between steps (different examples), where the EMAs mix directions; that this acts like a larger "
               "P_eff (positions over time) is a hypothesis, not proved."),
    terms=((("fan_in", F(1)), ("positions", F(-1, 2))), (("fan_in", F(1, 2)),)),
    counts=("fan_in", "positions"),
    terms_kind="identity",
    # n^2 mu^2 = (2/pi) n^2 / P_eff exactly (3.14159265358979323 < pi < 3.14159265358979324); n (1 - mu^2) read as
    # n, an over- not an under-estimate of that term
    term_constants=(Enclosure(F(2 * 10 ** 17, 314159265358979324), F(2 * 10 ** 17, 314159265358979323)), F(1)),
    lean_identity="(" + PROBABILITY + """
  (m n : ℕ) (k : ℝ) (c : Fin m → ℝ) (v : NNReal) (X : Fin n → Ω → ℝ) (R : Fin m → Fin n → Ω → ℝ)
  (i : Fin m),
  v ≠ 0 →
  ∀ (hp_conditionally_gaussian_update_coherence : iIndepFun (fun j ω => (X j ω, R i j ω)) volume),
  ∀ (hp_conditionally_gaussian_update_coherence : ∀ j, IndepFun (X j) (R i j) volume),
  ∀ (hp_conditionally_gaussian_update_coherence : ∀ j, HasLaw (X j) (gaussianReal 0 1) volume),
  ∀ (hp_conditionally_gaussian_update_coherence : ∀ j, HasLaw (R i j) (gaussianReal 0 v) volume),
  ∫ ω, (Ops.linear k (fun i' j => Real.sign (c i' * X j ω + R i' j ω)) (fun j => X j ω) i) ^ 2
    = k ^ 2 * ((n : ℝ) ^ 2 * (Real.sqrt (2 / Real.pi) * c i / Real.sqrt (c i ^ 2 + v)) ^ 2
        + n * (1 - (Real.sqrt (2 / Real.pi) * c i / Real.sqrt (c i ^ 2 + v)) ^ 2))) ∧
(∀ (b1 b2 : ℝ) (α mα vα : ℕ → ℝ), ∀ (hd_ema_recursion : mα 0 = 0), ∀ (hd_ema_recursion : vα 0 = 0),
  ∀ (hd_ema_recursion : ∀ t, mα (t + 1) = b1 * mα t + (1 - b1) * α t),
  ∀ (hd_ema_recursion : ∀ t, vα (t + 1) = b2 * vα t + (1 - b2) * α t ^ 2),
  ∀ (G : ℝ) (m v : ℕ → ℝ), ∀ (hd_ema_recursion : m 0 = 0), ∀ (hd_ema_recursion : v 0 = 0),
    ∀ (hd_ema_recursion : ∀ t, m (t + 1) = b1 * m t + (1 - b1) * (α t * G)),
    ∀ (hd_ema_recursion : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * (α t * G) ^ 2),
    ∀ t : ℕ, m t = G * mα t ∧ v t = G ^ 2 * vα t ∧
      (∀ ε : ℝ, m t / (1 - b1 ^ t) / (Real.sqrt (v t / (1 - b2 ^ t)) + ε)
        = mα t / (1 - b1 ^ t) * G / (|G| * Real.sqrt (vα t / (1 - b2 ^ t)) + ε)) ∧
      m t / (1 - b1 ^ t) / (Real.sqrt (v t / (1 - b2 ^ t)) + 0)
        = Real.sign G * (mα t / (1 - b1 ^ t) / Real.sqrt (vα t / (1 - b2 ^ t)))) ∧
∀ (m n : ℕ) (k ρ : ℝ) (G : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (i : Fin m),
  Ops.linear k (fun i' j => ρ * Real.sign (G i' j)) x i = ρ * Ops.linear k (fun i' j => Real.sign (G i' j)) x i
""",
    lean_scaling="""
∀ (N f p μ : ℝ), 0 < N → N ^ (-p) ≤ 1 → ∀ (hp_conditionally_gaussian_update_coherence : μ ^ 2 = 2 / Real.pi * N ^ (-p)),
  (1 - 2 / Real.pi) * ((N ^ ({c0_fan_in} * f + {c0_positions} * p)) ^ 2 + (N ^ ({c1_fan_in} * f)) ^ 2)
      ≤ (N ^ f) ^ 2 * μ ^ 2 + N ^ f * (1 - μ ^ 2) ∧
    (N ^ f) ^ 2 * μ ^ 2 + N ^ f * (1 - μ ^ 2)
      ≤ (N ^ ({c0_fan_in} * f + {c0_positions} * p)) ^ 2 + (N ^ ({c1_fan_in} * f)) ^ 2
""",
    rests=(CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, ATTAINED_ACCUMULATED_UPDATE, ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR),
)

FLAT_UPDATE_ACTION = Claim(
    name="flat_update_action",
    bounds=Bounds.EXACT,
    used_by=("rules.update_gains ('flat': orthogonalised update, Muon, of rank r = min(R, fan_in, fan_out) with R the "
             "rank of the orthogonalised gradient (`calculus.Orthogonal.rank`); gain fan_in - r/2; an exact rank "
             "`assumptions.ExactRank` is r itself: the rank term alone)"),
    statement=("A flat-spectrum update dW = sigma Q acts on x through the executed linear map (`Ops.linear`, fused "
               "factor k). Full rank r = min(m, n) (Q semi-orthogonal: rows orthonormal if m <= n, columns "
               "orthonormal if m >= n): rows orthonormal: sum_i y_i^2 = k^2 (||x||^2 - ||x - Q^T Q x||^2) <= "
               "k^2 ||x||^2, with equality iff x lies in the row space; columns orthonormal: sum_i y_i^2 = "
               "k^2 ||x||^2; ||Q||_F^2 = r. Any rank r (Muon's U V^T of a gradient of rank r, e.g. r ~ the "
               "positions per step when they are fewer than the fans): Q_ij = sum_c U_ic V_jc with r orthonormal "
               "columns in U (m x r) and in V (n x r): sum_i y_i^2 = k^2 (||x||^2 - ||x - V V^T x||^2) and "
               "||Q||_F^2 = r (exact). So update entries of RMS u have sigma^2 = u^2 m n / r, and an input of RMS x in "
               "the row space (the maximal-update case: the update is built from inputs) gives an output of RMS "
               "u n x / sqrt(r): exponent u + f - rank/2 + x for n = N^f, r = N^rank. The rule's rank is "
               "r = min(R, fan_in, fan_out): rank = min(fan_in, fan_out) (componentwise) and cap = R (absent: R >= "
               "every fan, the 'full' default), and N^(-min(rank, cap)/2) = max(N^(-rank/2), N^(-cap/2)) for N >= 1, "
               "hence two terms (plus the factor's exponent, which the rule adds). R = 1 gives the aligned gain f. "
               "An input outside the row space acts more weakly (the rule's gain is the maximum): the exact reading "
               "rests on the row space holding a width-uniform share of the input (`ROW_SPACE_SHARE`)."),
    terms=((("update", F(1)), ("fan_in", F(1)), ("rank", F(-1, 2)), ("x", F(1))),
           (("update", F(1)), ("fan_in", F(1)), ("cap", F(-1, 2)), ("x", F(1)))),
    counts=("fan_in", "rank", "cap"),   # the rank is min(rank, cap): alternatives, not a sum
    terms_kind="alternatives",
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (Q : Fin m → Fin n → ℝ) (x : Fin n → ℝ),
  (∀ (hd_partial_isometry : ∀ i i', ∑ j, Q i j * Q i' j = if i = i' then 1 else 0),
    ∑ i, (Ops.linear k Q x i) ^ 2
      = k ^ 2 * (∑ j, x j ^ 2 - ∑ j, (x j - ∑ i, Q i j * ∑ j', Q i j' * x j') ^ 2) ∧
    ∑ i, ∑ j, Q i j ^ 2 = m) ∧
  (∀ (hd_partial_isometry : ∀ j j', ∑ i, Q i j * Q i j' = if j = j' then 1 else 0),
    ∑ i, (Ops.linear k Q x i) ^ 2 = k ^ 2 * ∑ j, x j ^ 2 ∧
    ∑ i, ∑ j, Q i j ^ 2 = n) ∧
  (∀ (r : ℕ) (U : Fin m → Fin r → ℝ) (V : Fin n → Fin r → ℝ),
    ∀ (hd_partial_isometry : ∀ c c', ∑ i, U i c * U i c' = if c = c' then 1 else 0),
    ∀ (hd_partial_isometry : ∀ c c', ∑ j, V j c * V j c' = if c = c' then 1 else 0),
    ∑ i, (Ops.linear k (fun i' j => ∑ c, U i' c * V j c) x i) ^ 2
      = k ^ 2 * (∑ j, x j ^ 2 - ∑ j, (x j - ∑ c, V j c * ∑ j', V j' c * x j') ^ 2) ∧
    ∑ i, ∑ j, (∑ c, U i c * V j c) ^ 2 = r)
""",
    lean_scaling="""
∀ (N o f q p α ξ : ℝ), 1 ≤ N →
  ((N ^ α) ^ 2 * N ^ o * N ^ f / N ^ (min q p)) * (N ^ f * (N ^ ξ) ^ 2) / N ^ o
    = max ((N ^ ({c0_update} * α + {c0_fan_in} * f + {c0_rank} * q + {c0_x} * ξ)) ^ 2)
          ((N ^ ({c1_update} * α + {c1_fan_in} * f + {c1_cap} * p + {c1_x} * ξ)) ^ 2)
""",
    rests=(ROW_SPACE_SHARE,),
)

FLAT_UPDATE_BAND = Claim(
    name="flat_update_band",
    used_by=("no rule reads it: what `flat_update_action`'s exact reading becomes at the executed step's singular "
             "values (Muon's quintic, a preconditioned spectrum), which are not unit"),
    statement=("Q = U diag(s) V^T with r orthonormal columns in U (m x r) and in V (n x r) and 0 <= lo <= s_c <= hi "
               "(lo, hi the least and greatest singular value, so no restriction), acting through the executed "
               "linear map (`Ops.linear`, fused factor k): k^2 lo^2 P <= sum_i y_i^2 <= k^2 hi^2 P with P = "
               "||x||^2 - ||x - V V^T x||^2 the row-space part, and lo^2 r <= ||Q||_F^2 <= hi^2 r. So "
               "`flat_update_action`'s exponents hold with constants within (hi/lo)^2 wherever hi/lo stays "
               "bounded in the width (not proved here: Muon's quintic maps the normalised singular values above "
               "1/500 into [0.68, 1.21], `newton_schulz_band`, and a rank-one gradient to 0.6964, "
               "`step_first_order_gain`; a decaying spectrum, or normalised singular values below 1/500 as at a "
               "large rank, leave every such band)."),
    conditional_on=("a singular-value band whose ratio hi/lo is bounded in the width",),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (x : Fin n → ℝ) (r : ℕ) (U : Fin m → Fin r → ℝ) (V : Fin n → Fin r → ℝ) (s : Fin r → ℝ)
    (lo hi : ℝ),
  ∀ (hd_singular_value_decomposition : ∀ c c', ∑ i, U i c * U i c' = if c = c' then 1 else 0),
  ∀ (hd_singular_value_decomposition : ∀ c c', ∑ j, V j c * V j c' = if c = c' then 1 else 0),
  ∀ (hd_singular_value_band : 0 ≤ lo), ∀ (hd_singular_value_band : ∀ c, lo ≤ s c),
  ∀ (hd_singular_value_band : ∀ c, s c ≤ hi),
  k ^ 2 * lo ^ 2 * (∑ j, x j ^ 2 - ∑ j, (x j - ∑ c, V j c * ∑ j', V j' c * x j') ^ 2)
      ≤ ∑ i, (Ops.linear k (fun i' j => ∑ c, U i' c * s c * V j c) x i) ^ 2 ∧
    ∑ i, (Ops.linear k (fun i' j => ∑ c, U i' c * s c * V j c) x i) ^ 2
      ≤ k ^ 2 * hi ^ 2 * (∑ j, x j ^ 2 - ∑ j, (x j - ∑ c, V j c * ∑ j', V j' c * x j') ^ 2) ∧
    lo ^ 2 * r ≤ ∑ i, ∑ j, (∑ c, U i c * s c * V j c) ^ 2 ∧
    ∑ i, ∑ j, (∑ c, U i c * s c * V j c) ^ 2 ≤ hi ^ 2 * r
""",
)

NEWTON_SCHULZ_SPECTRAL = Claim(
    name="newton_schulz_spectral",
    used_by=("torch_optim.orthogonalise (executes calculus.Orthogonal, whose rules assume unit singular "
             "values; the band is in `newton_schulz_band`)"),
    statement=("Muon's Newton-Schulz as executed (`Ops.orthogonalise`, = torch_optim.orthogonalise: x = g / "
               "(||g||_F + eps), transposed if rows > cols, `steps` times x <- a x + (b x x^T + (c x x^T)(x x^T)) x "
               "with (a, b, c) = (3.4445, -4.7750, 2.0315)) acts on singular values only: for g = U diag(s) V^T with "
               "U^T U = I and V^T V = I (any thin SVD, zero singular values allowed, any eps), the output is "
               "U diag(p^steps(s_k / (||s||_2 + eps))) V^T, p(t) = a t + b t^3 + c t^5 (exact, over the reals; "
               "||g||_F = ||s||_2). The transpose for tall matrices changes nothing in exact arithmetic. "
               "(`Matrix.of` / `Matrix.of.symm` only convert between matrices and the ops' functions.)"),
    terms=(),
    lean_identity="""
∀ (m n r steps : ℕ) (eps : ℝ) (U : Matrix (Fin m) (Fin r) ℝ) (s : Fin r → ℝ)
  (V : Matrix (Fin n) (Fin r) ℝ),
  ∀ (hd_singular_value_decomposition : U.transpose * U = 1), ∀ (hd_singular_value_decomposition : V.transpose * V = 1),
  Matrix.of (Ops.orthogonalise steps eps (Matrix.of.symm (U * Matrix.diagonal s * V.transpose)))
    = U * Matrix.diagonal (fun k => (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[steps]
        (s k / (Real.sqrt (∑ k', s k' ^ 2) + eps))) * V.transpose
""",
    rests=(FLAT_SPECTRUM, ORTHOGONAL_SATURATED_BRANCH_PREMISE),
)

_BAND_STEPS = 5                     # Newton-Schulz steps from which the band holds
_DELTA, _LO, _HI, _GROWTH = F(1, 500), F(17, 25), F(121, 100), F(321, 100)
_A = 3.4445                         # the quintic's linear coefficient (`newton_schulz.NEWTON_SCHULZ`)

NEWTON_SCHULZ_BAND = Claim(
    name="newton_schulz_band",
    bounds=Bounds.EXACT,
    used_by=("torch_optim.orthogonalise: Muon's update has singular values in a band, not exactly 1 "
             "(calculus.Orthogonal's unit singular values hold up to this band; "
             "newton_schulz.orthogonal_saturated_branch and the diagnostic newton_schulz.spectrum_status read its "
             "constants; tests/test_lean_differential_updates.py)"),
    statement=("The executed quintic p(t) = 3.4445 t - 4.7750 t^3 + 2.0315 t^5 does NOT converge to 1 (it is not "
               f"the polar factor): (1) for k >= {_BAND_STEPS} steps and any normalised singular value t in [delta, 1], "
               f"p^k(t) lies in [lo, hi] = [{float(_LO):g}, {float(_HI):g}], delta = {_DELTA}, below the linear crossover "
               f"a^-{_BAND_STEPS} = {_A ** -_BAND_STEPS:.3g} (a = {_A}); (2) on [0, hi], p^k(t) >= min(g^k t, lo) with "
               f"g = {_GROWTH} "
               "and p^k(t) <= hi for every k: smaller values grow at least g-fold per step until they enter the band. "
               f"(1) follows from (2) since g^{_BAND_STEPS} delta >= lo. (Numerically the band is [0.6818, 1.2024] and "
               "the threshold ~0.0015; the stated rational constants are slightly looser.) Applied to the executed op "
               "by `orthogonal_pairing` (iii) (via `newton_schulz_spectral`) and `RankCap.nsIter_frobenius_ge` (via the Gram "
               "eigenvalues)."),
    terms=(),
    constants=(("delta", _DELTA), ("lo", _LO), ("hi", _HI), ("growth", _GROWTH), ("steps", F(_BAND_STEPS))),
    lean_identity="""
(∀ (k : ℕ) (t : ℝ), ∀ (hp_orthogonal_saturated_newton_schulz_branch : {n_steps} ≤ k),
  ∀ (hp_orthogonal_saturated_newton_schulz_branch : {k_delta} ≤ t), ∀ (hd_normalized_spectrum : t ≤ 1),
  {k_lo} ≤ (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[k] t ∧
    (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[k] t ≤ {k_hi}) ∧
(∀ (k : ℕ) (t : ℝ), ∀ (hd_nonnegative_singular_values : 0 ≤ t), ∀ (hd_normalized_spectrum : t ≤ {k_hi}),
  min ({k_growth} ^ k * t) {k_lo} ≤ (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[k] t ∧
    (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[k] t ≤ {k_hi})
""",
    rests=(ORTHOGONAL_SATURATED_BRANCH_PREMISE,),
)

CLAIMS = (ALIGNED_UPDATE_ACTION, INDEPENDENT_UPDATE_ACTION, SIGN_UPDATE_COHERENCE, FLAT_UPDATE_ACTION,
          FLAT_UPDATE_BAND, NEWTON_SCHULZ_SPECTRAL, NEWTON_SCHULZ_BAND)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ("sign_stein_identity", "Ops.Stored.get_ofFn", "Ops.nsStep_get",
                                   "Ops.orthogonalise_eq")

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
