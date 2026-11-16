"""Algebraic certificates for post-filter clock claims."""
from __future__ import annotations

from .core import F, Claim, claim_exports

AREA = "PostFilter"
LEAN_IMPORTS = ("Mathlib.Basic.Real.Sign", "Mathlib.Probability.Distributions.Gaussian.Real",
                "Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Topology.Algebra.InfiniteSum.Real",
                "Mathlib.LinearAlgebra.Matrix.PosDef", "TensorEngine.Ops.Updates", "TensorEngine.OpsReal.Gelu")

FILTER_MOMENTS = Claim(
    name="post_filter_moments",
    used_by=("not yet consumed by the engine; checks the taps returned by a transform's momentum_filter after "
             "removing a common scale"),
    statement=("For the complete taps w_0=1-mu^2 and w_(j+1)=(1-mu)mu^(j+2), the power sums are "
               "S_p=(1-mu^2)^p+(1-mu)^p mu^(2p)/(1-mu^p), p=2,3,4. The derived tau_w and "
               "N_cov are positive and satisfy their denominator-cleared relations when B>0."),
    terms=(),
    lean_identity="""
∀ (μ B : ℝ), 0 ≤ μ → μ < 1 → 0 < B →
  let w : ℕ → ℝ := fun j => match j with
    | 0 => 1 - μ ^ 2
    | k + 1 => (1 - μ) * μ ^ (k + 2)
  let S2 := (1 - μ ^ 2) ^ 2 + (1 - μ) ^ 2 * μ ^ 4 / (1 - μ ^ 2)
  let S3 := (1 - μ ^ 2) ^ 3 + (1 - μ) ^ 3 * μ ^ 6 / (1 - μ ^ 3)
  let S4 := (1 - μ ^ 2) ^ 4 + (1 - μ) ^ 4 * μ ^ 8 / (1 - μ ^ 4)
  let τw := S3 / S2 ^ ((3 : ℝ) / 2)
  let Ncov := B * S2 ^ 2 / S4
  HasSum (fun j => w j ^ 2) S2 ∧
  HasSum (fun j => w j ^ 3) S3 ∧
  HasSum (fun j => w j ^ 4) S4 ∧
  0 < τw ∧ 0 < Ncov ∧
  τw * S2 ^ ((3 : ℝ) / 2) = S3 ∧ Ncov * S4 = B * S2 ^ 2
""",
)

JOINT_CLOCK_ALGEBRA = Claim(
    name="post_filter_joint_clock_algebra",
    used_by="not yet consumed by the engine; conditional exponent arithmetic only",
    statement=("For 0<=kappa<=1, assuming mean-response exponent (1-kappa)/2 and integrated-covariance "
               "exponent -kappa, substitution gives the displayed lr and coupled-decay equalities."),
    terms=((('kappa', F(1, 2)), ('unit', F(1, 2))),),
    lean_identity="""
∀ (κ : ℝ), 0 ≤ κ → κ ≤ 1 →
  let m := (1 - κ) / 2
  let g := -κ
  let η := (1 + κ) / 2
  let dc := (1 - κ) / 2
  η + m - 1 = 0 ∧ 2 * η + g - 1 = 0 ∧ η + dc - 1 = 0
""",
    lean_scaling="""
∀ (κ unit : ℝ), {c0_kappa} * κ + {c0_unit} * unit = (κ + unit) / 2
""",
)

RESPONSE_EXPONENT_ALGEBRA = Claim(
    name="post_filter_response_exponent_algebra",
    used_by="not yet consumed by the engine; conditional exponent arithmetic only",
    statement=("If assumed response exponents m and g satisfy 2m-g=1, lr exponent 1-m matches the "
               "drift and variance powers and equals (1-g)/2."),
    terms=((('mean', F(-1)), ('unit', F(1))),),
    lean_identity="""
∀ (m g : ℝ), 2 * m - g = 1 →
  let η := 1 - m
  η + m - 1 = 0 ∧ 2 * η + g - 1 = 0 ∧ η = (1 - g) / 2
""",
    lean_scaling="""
∀ (m unit : ℝ), {c0_mean} * m + {c0_unit} * unit = unit - m
""",
)

SIGN_RESPONSE = Claim(
    name="post_filter_sign_response",
    used_by=("cited by `sde.SIGN_SUSCEPTIBILITY` (the sign readout's closed-form susceptibility in the fixed-memory "
             "certificate); no rule computes from it"),
    statement=("The Gaussian-CDF analytic response has derivative sqrt(2/pi)/s at zero. The explicit "
               "two-point average of sign(f+s) and sign(f-s) is zero for |f|<s and has derivative zero."),
    terms=(),
    lean_identity="""
∀ (s : ℝ), 0 < s →
  HasDerivAt (fun f => 2 * Ops.normCdf (f / s) - 1) (Real.sqrt (2 / Real.pi) / s) 0 ∧
  (∀ f : ℝ, |f| < s → (Real.sign (f + s) + Real.sign (f - s)) / 2 = 0) ∧
  HasDerivAt (fun f => (Real.sign (f + s) + Real.sign (f - s)) / 2) 0 0
""",
)

MUON_ODD = Claim(
    name="post_filter_muon_odd",
    used_by="not yet consumed by the engine; exact oddness of the executed Muon map `Ops.orthogonalise` over the reals",
    statement=("The executed Newton-Schulz orthogonalisation (any step count and eps, any shape) is odd in the "
               "gradient: orthogonalise(-g) = -orthogonalise(g). Over ℝ with Lean's x/0 = 0: at eps = 0 and g = 0 the "
               "Lean op returns 0 where torch returns NaN."),
    terms=(),
    lean_identity="""
∀ (m n steps : ℕ) (eps : ℝ) (g : Fin m → Fin n → ℝ),
  Ops.orthogonalise steps eps (-g) = -Ops.orthogonalise steps eps g
""",
)

MUON_SCALE = Claim(
    name="post_filter_muon_scale",
    used_by=("newton_schulz.QUINTIC_MONOTONICITY (its premise: J's sign does not move along batch and duration at a "
             "fixed shape, `Ops.orthogonalise` being 0-homogeneous with eps co-scaled); no rule computes from it"),
    statement=("For c > 0, scaling the gradient by c and eps by c leaves the executed Muon direction unchanged: "
               "orthogonalise(c g, c eps) = orthogonalise(g, eps). Over ℝ with Lean's x/0 = 0: at eps = 0 and g = 0 the "
               "Lean op returns 0 where torch returns NaN."),
    terms=(),
    lean_identity="""
∀ (m n steps : ℕ) (c eps : ℝ) (g : Fin m → Fin n → ℝ), 0 < c →
  Ops.orthogonalise steps (c * eps) (c • g) = Ops.orthogonalise steps eps g
""",
)

MUON_ZERO_MEAN = Claim(
    name="post_filter_muon_zero_mean",
    used_by=("not yet consumed by the engine; a negation-invariant law of the filtered gradient (e.g. any centred "
             "Gaussian) gives the executed Muon direction mean zero"),
    statement=("For eps > 0 and any probability law of the gradient matrix invariant under g -> -g, the executed "
               "Muon map is integrable (it is bounded and continuous) and its mean is zero."),
    terms=(),
    lean_identity="""
∀ (m n steps : ℕ) (eps : ℝ), 0 < eps → ∀ μ : MeasureTheory.Measure (Fin m → Fin n → ℝ),
  MeasureTheory.IsProbabilityMeasure μ → μ.map (fun g => -g) = μ →
  MeasureTheory.Integrable (fun g => Ops.orthogonalise steps eps g) μ ∧
  MeasureTheory.integral μ (fun g => Ops.orthogonalise steps eps g) = 0
""",
)

MUON_DESCENT_MEAN = Claim(
    name="post_filter_muon_descent_mean",
    used_by=("not yet consumed by the engine; the integral inequality behind `post_filter_muon_susceptibility_trace` "
             "(tr J > 0 for Muon's mean susceptibility J under iid Gaussian noise)"),
    statement=("For eps > 0, any step count and G with iid N(0, v) entries (v ≠ 0, m, n ≥ 1), <G, orthogonalise(G)> and "
               "‖G‖_F²/(‖G‖_F + eps) are integrable and E<G, orthogonalise(G)> ≥ (17/25) E[‖G‖_F²/(‖G‖_F + eps)] > 0. "
               "The pointwise inequality holds for every G (Capture.orthogonalise_descent); the Gaussian law supplies "
               "integrability and E[‖G‖_F²/(‖G‖_F + eps)] > 0."),
    terms=(),
    lean_identity="""
∀ (m n steps : ℕ) (eps : ℝ) (v : NNReal), 0 < eps → v ≠ 0 → 0 < m → 0 < n →
  let μ : MeasureTheory.Measure (Fin m → Fin n → ℝ) :=
    MeasureTheory.Measure.pi fun _ => MeasureTheory.Measure.pi fun _ => ProbabilityTheory.gaussianReal 0 v
  let D : (Fin m → Fin n → ℝ) → ℝ := fun g =>
    (∑ i, ∑ j, g i j ^ 2) / (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)
  let P : (Fin m → Fin n → ℝ) → ℝ := fun g => ∑ i, ∑ j, g i j * Ops.orthogonalise steps eps g i j
  MeasureTheory.Integrable P μ ∧ MeasureTheory.Integrable D μ ∧
  17 / 25 * MeasureTheory.integral μ D ≤ MeasureTheory.integral μ P ∧ 0 < MeasureTheory.integral μ D
""",
)

MUON_SUSCEPTIBILITY_TRACE = Claim(
    name="post_filter_muon_susceptibility_trace",
    used_by=("newton_schulz.QUINTIC_MONOTONICITY (a special case of its premise J ≻ 0: under iid Gaussian noise "
             "tr J = E<G, orthogonalise(G)>/v > 0; only the trace is proved, J = jI there (hence J ≻ 0) is a Schur "
             "argument on paper, docs/research/adam_sde_theorem.md Muon section 3); no rule computes from it"),
    statement=("For eps > 0, any step count and G with iid N(0, v) entries (v ≠ 0, m, n ≥ 1), every entry response "
               "tau -> E orthogonalise(G + tau E_ij)_ij is differentiable at 0 with derivative "
               "E[G_ij orthogonalise(G)_ij]/v (Gaussian shift), these derivatives sum to "
               "E<G, orthogonalise(G)>/v, and this trace is at least (17/25) E[‖G‖_F²/(‖G‖_F + eps)]/v > 0."),
    terms=(),
    lean_identity="""
∀ (m n steps : ℕ) (eps : ℝ) (v : NNReal), 0 < eps → v ≠ 0 → 0 < m → 0 < n →
  let μ : MeasureTheory.Measure (Fin m → Fin n → ℝ) :=
    MeasureTheory.Measure.pi fun _ => MeasureTheory.Measure.pi fun _ => ProbabilityTheory.gaussianReal 0 v
  let D : (Fin m → Fin n → ℝ) → ℝ := fun g =>
    (∑ i, ∑ j, g i j ^ 2) / (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)
  let R : Fin m → Fin n → ℝ → ℝ := fun i j τ => MeasureTheory.integral μ fun g =>
    Ops.orthogonalise steps eps (g + τ • (Pi.single i (Pi.single j 1) : Fin m → Fin n → ℝ)) i j
  (∀ i j, HasDerivAt (R i j)
    ((MeasureTheory.integral μ fun g => g i j * Ops.orthogonalise steps eps g i j) / v) 0) ∧
  ∑ i, ∑ j, deriv (R i j) 0 =
    MeasureTheory.integral μ (fun g => ∑ i, ∑ j, g i j * Ops.orthogonalise steps eps g i j) / v ∧
  17 / 25 * MeasureTheory.integral μ D / v ≤ ∑ i, ∑ j, deriv (R i j) 0 ∧ 0 < ∑ i, ∑ j, deriv (R i j) 0
""",
)

_QUINTIC = "(fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)"

QUINTIC_DERIV_RATIONAL = Claim(
    name="quintic_deriv_rational",
    used_by=("newton_schulz.QUINTIC_MONOTONICITY (the exact rational behind `newton_schulz.QUINTIC_DECREASING_AT`: "
             "its text's p' < 0 and the counterexample mechanism); no rule computes from it"),
    statement=("For the executed quintic p(t) = 3.4445 t - 4.7750 t^3 + 2.0315 t^5 and its five-step map q = p^5, at "
               "t = 1/sqrt(h) (h > 0) q is differentiable with derivative the product over k < 5 of "
               "3.4445 + 3 (-4.7750) x_k + 5 (2.0315) x_k^2, where x_0 = 1/h and x_(k+1) = x_k (3.4445 - 4.7750 x_k + "
               "2.0315 x_k^2)^2 (x_k = p^k(t)^2): an explicit rational function of h. It is negative at h = 2, 4 and "
               "25600 (t = 1/sqrt 2, 1/2, 1/160 = `QUINTIC_DECREASING_AT`), by exact rational arithmetic."),
    terms=(),
    lean_identity="""
let p : ℝ → ℝ := fun t => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5
let x : ℝ → ℕ → ℝ := fun h k =>
  (fun s : ℝ => s * (3.4445 + -4.7750 * s + 2.0315 * s ^ 2) ^ 2)^[k] (1 / h)
let Dq : ℝ → ℝ := fun h => ∏ k ∈ Finset.range 5, (3.4445 + 3 * -4.7750 * x h k + 5 * 2.0315 * x h k ^ 2)
(∀ h : ℝ, 0 < h → HasDerivAt (p^[5]) (Dq h) (1 / Real.sqrt h)) ∧ Dq 2 < 0 ∧ Dq 4 < 0 ∧ Dq 25600 < 0
""",
)

QUINTIC_GE_LINEAR = Claim(
    name="quintic_ge_linear",
    used_by=("newton_schulz.QUINTIC_MONOTONICITY (the positive part of the quintic's response: its singular-value "
             "map stays above (17/25) t on [0, 1], so a positive readout despite the sign changes of its slope); "
             "no rule computes from it"),
    statement=("For any step count k and t in [0, 1], the k-step quintic satisfies p^k(t) >= (17/25) t: the "
               "lower constant of `newton_schulz_band` (2) times t."),
    terms=(),
    lean_identity=f"""
∀ (k : ℕ) (t : ℝ), 0 ≤ t → t ≤ 1 → ((17 : ℝ) / 25) * t ≤ {_QUINTIC}^[k] t
""",
)

DIAG_BLOCK_PSD = Claim(
    name="diag_block_psd",
    used_by=("newton_schulz.QUINTIC_MONOTONICITY (its \"no band\" sentence: the Frobenius normalisation's diagonal "
             "block D - (alpha/2)(D u u^T + u u^T D) at alpha = 1); no rule computes from it"),
    statement=("For D = diag(d) with every d_i > 0, a unit vector u (sum u_i^2 = 1) and alpha >= 0, the matrix "
               "M = D - (alpha/2)(D u u^T + u u^T D) is positive semidefinite iff alpha (1 + sqrt(mu nu)) <= 2, "
               "mu = sum u_i^2 d_i, nu = sum u_i^2 / d_i. At alpha = 1, M is indefinite (not positive semidefinite, "
               "with a positive direction) iff D u is not parallel to u; D u parallel to u makes M positive "
               "semidefinite."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (d u : Fin n → ℝ) (α : ℝ), (∀ i, 0 < d i) → ∑ i, u i ^ 2 = 1 → 0 ≤ α →
  let M : Matrix (Fin n) (Fin n) ℝ :=
    Matrix.diagonal d - (α / 2) • (Matrix.vecMulVec (fun i => d i * u i) u + Matrix.vecMulVec u (fun i => d i * u i))
  let μ := ∑ i, u i ^ 2 * d i
  let ν := ∑ i, u i ^ 2 / d i
  (M.PosSemidef ↔ α * (1 + Real.sqrt (μ * ν)) ≤ 2) ∧
  (α = 1 → ((¬ M.PosSemidef ∧ ∃ x : Fin n → ℝ, 0 < dotProduct x (Matrix.mulVec M x)) ↔ ¬ ∃ c : ℝ, ∀ i, d i * u i = c * u i))
""",
)

LINEAR_FILTER_SUSCEPTIBILITY = Claim(
    name="linear_filter_susceptibility",
    used_by=("newton_schulz.QUINTIC_MONOTONICITY (its premise cites it: the filtered momentum's susceptibility is "
             "c / sqrt(v) times the unfiltered one at damping eps / sqrt(v), the reading the executed-step check of "
             "`validate` documents for a fresh state); no rule computes from it"),
    statement=("For T taps w and gradients g_t = z_t + tau E_ij with z_t iid and every entry N(0, V) (independent over "
               "entries and taps), the filtered momentum sum_t w_t g_t = sum_t w_t z_t + c tau E_ij has entries "
               "N(0, v V), c = sum w_t, v = sum w_t^2 > 0. For eps > 0 and any step count, the entry response "
               "tau -> E orthogonalise(sum_t w_t g_t, eps)_ij is differentiable at 0 with derivative "
               "(c / sqrt v) E[G_ij orthogonalise(G, eps / sqrt v)_ij] / V, G with iid N(0, V) entries: (c / sqrt v) "
               "times the unfiltered diagonal susceptibility at damping eps / sqrt v "
               "(`post_filter_muon_susceptibility_trace`), by the 0-homogeneity with eps co-scaled "
               "(`post_filter_muon_scale`). Only the diagonal entry responses of iid-entry noise are proved, as in "
               "`post_filter_muon_susceptibility_trace`."),
    terms=(),
    lean_identity="""
∀ (m n T steps : ℕ) (eps : ℝ) (V : NNReal) (w : Fin T → ℝ), 0 < eps → V ≠ 0 → 0 < m → 0 < n → 0 < ∑ t, w t ^ 2 →
  let c := ∑ t, w t
  let v := ∑ t, w t ^ 2
  let ν : MeasureTheory.Measure (Fin m → Fin n → Fin T → ℝ) :=
    MeasureTheory.Measure.pi fun _ => MeasureTheory.Measure.pi fun _ => MeasureTheory.Measure.pi fun _ =>
      ProbabilityTheory.gaussianReal 0 V
  let μ : MeasureTheory.Measure (Fin m → Fin n → ℝ) :=
    MeasureTheory.Measure.pi fun _ => MeasureTheory.Measure.pi fun _ => ProbabilityTheory.gaussianReal 0 V
  let R : Fin m → Fin n → ℝ → ℝ := fun i j τ => MeasureTheory.integral ν fun z =>
    Ops.orthogonalise steps eps (fun a b => ∑ t, w t * (z a b t +
      τ * (Pi.single i (Pi.single j (1 : ℝ)) : Fin m → Fin n → ℝ) a b)) i j
  ∀ i j, HasDerivAt (R i j)
    (c / Real.sqrt v * ((MeasureTheory.integral μ fun g => g i j * Ops.orthogonalise steps (eps / Real.sqrt v) g i j) / V)) 0
""",
)

NESTEROV_FILTER_CONSTANTS = Claim(
    name="nesterov_filter_constants",
    used_by=("verified against `calculus.Momentum.filter`'s Nesterov taps (`Filter.geometric(1 + mu, mu, mu)`) by "
             "tests/test_claims_post_filter.py: the code's dc gain, power sum and first moment are these closed forms; "
             "no engine function evaluates them"),
    statement=("For 0 <= beta < 1 and the Nesterov taps w_0 = 1 + beta, w_j = beta^(j+1), a window of T + 1 taps has "
               "c_T = sum w = (1 - beta^(T+2)) / (1 - beta), v_T = sum w^2 = (1 + 2 beta - 2 beta^3) / (1 - beta^2) - "
               "beta^(2T+4) / (1 - beta^2) and l_T = sum j w_j = beta^2 / (1 - beta)^2 - beta^(T+2) ((T+1) / (1 - beta) "
               "+ beta / (1 - beta)^2); the full sums are c = 1 / (1 - beta), v = (1 + 2 beta - 2 beta^3) / "
               "(1 - beta^2), l_1 = beta^2 / (1 - beta)^2. The stationary amplification squared c^2 / v is 12/7 at "
               "beta = 1/2, 156000/4741 at 19/20, and their ratio is 91000/4741 (c / sqrt v = 5.736 at 19/20, "
               "`post_filter_muon_scale` itself uses none of these constants)."),
    terms=(),
    lean_identity="""
(∀ β : ℝ, 0 ≤ β → β < 1 →
  let w : ℕ → ℝ := fun j => if j = 0 then 1 + β else β ^ (j + 1)
  (∀ T : ℕ, ∑ j ∈ Finset.range (T + 1), w j = (1 - β ^ (T + 2)) / (1 - β) ∧
    ∑ j ∈ Finset.range (T + 1), w j ^ 2 = (1 + 2 * β - 2 * β ^ 3) / (1 - β ^ 2) - β ^ (2 * T + 4) / (1 - β ^ 2) ∧
    ∑ j ∈ Finset.range (T + 1), (j : ℝ) * w j
      = β ^ 2 / (1 - β) ^ 2 - β ^ (T + 2) * ((T + 1) / (1 - β) + β / (1 - β) ^ 2)) ∧
  HasSum w (1 / (1 - β)) ∧ HasSum (fun j : ℕ => w j ^ 2) ((1 + 2 * β - 2 * β ^ 3) / (1 - β ^ 2)) ∧
  HasSum (fun j : ℕ => (j : ℝ) * w j) (β ^ 2 / (1 - β) ^ 2)) ∧
let ρ2 : ℝ → ℝ := fun β => (1 / (1 - β)) ^ 2 / ((1 + 2 * β - 2 * β ^ 3) / (1 - β ^ 2))
ρ2 (1 / 2) = 12 / 7 ∧ ρ2 (19 / 20) = 156000 / 4741 ∧ ρ2 (19 / 20) / ρ2 (1 / 2) = 91000 / 4741
""",
)

AFFINE_DRIFT_FILTER = Claim(
    name="affine_drift_filter",
    used_by=("not yet consumed by the engine; the lag tau = l_1 / c of a linearly drifting gradient mean would be read "
             "by the drift term of the Delta_1 response correction (`response_correction`) or by a drift reading of "
             "the mean-susceptibility check of `validate`"),
    statement=("For any taps w and gradient means mu - j d (j steps back), sum_(j<=T) w_j (mu - j d) = "
               "(sum w_j) mu - (sum j w_j) d. For the Nesterov taps this is c_T mu - l_T d (closed forms of "
               "`nesterov_filter_constants`), and in the limit (1 / (1 - beta)) mu - (beta^2 / (1 - beta)^2) d, a lag "
               "tau = l_1 / c = beta^2 / (1 - beta)."),
    terms=(),
    lean_identity="""
(∀ (T : ℕ) (w : ℕ → ℝ) (μ d : ℝ), ∑ j ∈ Finset.range (T + 1), w j * (μ - j * d)
    = (∑ j ∈ Finset.range (T + 1), w j) * μ - (∑ j ∈ Finset.range (T + 1), (j : ℝ) * w j) * d) ∧
∀ β μ d : ℝ, 0 ≤ β → β < 1 →
  let w : ℕ → ℝ := fun j => if j = 0 then 1 + β else β ^ (j + 1)
  (∀ T : ℕ, ∑ j ∈ Finset.range (T + 1), w j * (μ - j * d)
    = (1 - β ^ (T + 2)) / (1 - β) * μ
      - (β ^ 2 / (1 - β) ^ 2 - β ^ (T + 2) * ((T + 1) / (1 - β) + β / (1 - β) ^ 2)) * d) ∧
  HasSum (fun j : ℕ => w j * (μ - j * d)) (1 / (1 - β) * μ - β ^ 2 / (1 - β) ^ 2 * d) ∧
  β ^ 2 / (1 - β) ^ 2 / (1 / (1 - β)) = β ^ 2 / (1 - β)
""",
)

QUINTIC_ITERATE_BOUND = Claim(
    name="quintic_iterate_bound",
    used_by=("newton_schulz.QUINTIC_MONOTONICITY (the sup bound M = min(5/4, a^5 t) on the quintic's singular-value "
             "map next to `newton_schulz_band`); no rule computes from it"),
    statement=("The executed quintic p maps [0, 5/4] into [0, 5/4], and for t in [0, 1] the five-step map q = p^5 "
               "satisfies 0 <= q(t) <= min(5/4, 3.4445^5 t) (exact rationals; a = 3.4445 is p'(0))."),
    terms=(),
    lean_identity=f"""
(∀ t : ℝ, 0 ≤ t → t ≤ 5 / 4 → 0 ≤ {_QUINTIC} t ∧ {_QUINTIC} t ≤ 5 / 4) ∧
∀ t : ℝ, 0 ≤ t → t ≤ 1 → 0 ≤ {_QUINTIC}^[5] t ∧ {_QUINTIC}^[5] t ≤ min (5 / 4) (3.4445 ^ 5 * t)
""",
)

QUINTIC_H_DERIV_RATIONAL = Claim(
    name="quintic_h_deriv_rational",
    used_by=("newton_schulz.QUINTIC_MONOTONICITY (the exact numbers behind the refuted premise text: the equal-arm "
             "limit h'(1/2) < 0 of the quintic's cross-corner derivative); no rule computes from it"),
    statement=("For q = p^5 and r > 0, with x_0 = r, x_(k+1) = x_k (3.4445 - 4.7750 x_k + 2.0315 x_k^2)^2 (x_k = "
               "p^k(sqrt r)^2), q(sqrt r) = sqrt(r) U(r) and q'(sqrt r) = V(r), U and V the products over k < 5 of "
               "3.4445 - 4.7750 x_k + 2.0315 x_k^2 and of 3.4445 + 3 (-4.7750) x_k + 5 (2.0315) x_k^2, and h(s) = "
               "sqrt(s) q(sqrt s) has h'(r) = (U(r) + V(r)) / 2 = (q(sqrt r) / sqrt r + q'(sqrt r)) / 2. At r = 1/2 "
               "(t = 1/sqrt 2) this is in (-0.156672, -0.156670), exact rational arithmetic (P91 (47))."),
    terms=(),
    lean_identity="""
let p : ℝ → ℝ := fun t => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5
let x : ℝ → ℕ → ℝ := fun r k =>
  (fun s : ℝ => s * (3.4445 + -4.7750 * s + 2.0315 * s ^ 2) ^ 2)^[k] r
let U : ℝ → ℝ := fun r => ∏ k ∈ Finset.range 5, (3.4445 + -4.7750 * x r k + 2.0315 * x r k ^ 2)
let V : ℝ → ℝ := fun r => ∏ k ∈ Finset.range 5, (3.4445 + 3 * -4.7750 * x r k + 5 * 2.0315 * x r k ^ 2)
let h : ℝ → ℝ := fun s => Real.sqrt s * p^[5] (Real.sqrt s)
(∀ r : ℝ, 0 < r → p^[5] (Real.sqrt r) = Real.sqrt r * U r ∧ HasDerivAt (p^[5]) (V r) (Real.sqrt r) ∧
  HasDerivAt h ((U r + V r) / 2) r) ∧
-156672 / 10 ^ 6 < (U (1 / 2) + V (1 / 2)) / 2 ∧ (U (1 / 2) + V (1 / 2)) / 2 < -156670 / 10 ^ 6
""",
)

NS_UNIVERSAL_DAMPING = Claim(
    name="ns_universal_damping_301",
    used_by=("validate.mean_susceptibility (the proof shortcut at eps >= 301 sigma: its scalar core) and "
             "newton_schulz.QUINTIC_MONOTONICITY (its premise text: a law-free positivity rule); the law-level "
             "conclusion is not proved here"),
    statement=("For q = p^5, A = 3.4445^5 and K0 = (3 (4.775) / 3.4445) sum_(j<5) 3.4445^(2j) (K0 < 90000): at every "
               "t in [-1, 1] q is differentiable with |q'(t) - A| <= A K0 t^2 (P92 (9.4)); 301^4 - 90000 * 302^2 = "
               "181201 > 0; and K0 / e^3 < e / (1 + e)^2 for every e >= 301. Not proved: the matrix consequence "
               "(P92 (9.5)-(9.8), sym J >= (A/sigma)(e0/(1+e0)^2 - K0/e0^3) I for any centred law), which needs the "
               "singular-value derivative of Phi (`one_svd_sym_derivative`)."),
    terms=(),
    lean_identity="""
let p : ℝ → ℝ := fun t => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5
let K0 : ℝ := 3 * 4.775 / 3.4445 * ∑ j ∈ Finset.range 5, 3.4445 ^ (2 * j)
(∀ t : ℝ, |t| ≤ 1 → ∃ d : ℝ, HasDerivAt (p^[5]) d t ∧ |d - 3.4445 ^ 5| ≤ 3.4445 ^ 5 * K0 * t ^ 2) ∧
K0 < 90000 ∧ (301 : ℝ) ^ 4 - 90000 * 302 ^ 2 = 181201 ∧ ∀ e : ℝ, 301 ≤ e → K0 / e ^ 3 < e / (1 + e) ^ 2
""",
)

ONE_SVD_DIAG_DERIVATIVE = Claim(
    name="one_svd_diag_derivative",
    used_by=("not yet consumed by the engine; the singular-value-polynomial derivative T of P93 (2) (diagonal case) "
             "would be applied by the Jacobian reading of the mean-susceptibility check of `validate` once it "
             "calls an SVD-based derivative"),
    statement=("For any odd polynomial q(x) = sum_(j<N) c_j x^(2j+1) (the executed quintic's five-step map is one), "
               "Psi(X) = sum_j c_j X (X^T X)^j and a diagonal square X = diag(t): along the line X + tau H the entry "
               "(i, k) of Psi has derivative q[t_i, t_k] (H_ik + H_ki) / 2 + q[t_i, -t_k] (H_ik - H_ki) / 2 at tau = 0, "
               "q[x, y] = sum_j c_j sum_(l <= 2j) x^l y^(2j-l), which is (q(x) - q(y)) / (x - y) for x != y and "
               "q'(x) for x = y (P93 (2) restricted to a square diagonal point). Not proved: general X by the SVD's "
               "orthogonal equivariance, the rectangular rows (I - U U^T) H V diag(q(t) / t), and Theorem 1's "
               "sym D Phi = (T - (v u^T + u v^T) / 2) / s (the normalisation's chain rule and the self-adjointness "
               "of T)."),
    terms=(),
    lean_identity="""
∀ (n N : ℕ) (c : ℕ → ℝ) (t : Fin n → ℝ) (H : Matrix (Fin n) (Fin n) ℝ),
  let Ψ : Matrix (Fin n) (Fin n) ℝ → Matrix (Fin n) (Fin n) ℝ := fun X =>
    ∑ j ∈ Finset.range N, c j • (X * (Matrix.transpose X * X) ^ j)
  let q : ℝ → ℝ := fun x => ∑ j ∈ Finset.range N, c j * x ^ (2 * j + 1)
  let dd : ℝ → ℝ → ℝ := fun x y =>
    ∑ j ∈ Finset.range N, c j * ∑ l ∈ Finset.range (2 * j + 1), x ^ l * y ^ (2 * j - l)
  (∀ x y : ℝ, x ≠ y → dd x y = (q x - q y) / (x - y)) ∧ (∀ x : ℝ, HasDerivAt q (dd x x) x) ∧
  ∀ i k : Fin n, HasDerivAt (fun τ : ℝ => Ψ (Matrix.diagonal t + τ • H) i k)
    (dd (t i) (t k) * ((H i k + H k i) / 2) + dd (t i) (-t k) * ((H i k - H k i) / 2)) 0
""",
)

NESTEROV_HERMITE_MULTIPLIER = Claim(
    name="nesterov_hermite_multiplier",
    used_by=("verified against `calculus.Momentum.filter`'s Nesterov taps by tests/test_claims_post_filter.py (their "
             "lag sums are v r_1 beta^l and A_q = 1 + 2 sum_l r_l^q reproduces the referee's table); no engine "
             "function computes A_q yet: the Delta_1 correction of `response_correction` would read it from the "
             "declared filter"),
    statement=("For the Nesterov taps w_0 = 1 + beta, w_j = beta^(j+1) (0 <= beta < 1), v = sum w^2 = (1 + beta)^2 + "
               "beta^4 / (1 - beta^2) and the lag sums sum_j w_j w_(j+l+1) = v r_1 beta^l, r_1 = ((1 + beta) beta^2 + "
               "beta^5 / (1 - beta^2)) / v, so the standardised lag correlations are r_(l+1) = r_1 beta^l; their "
               "q-th power sums are r_1^q / (1 - beta^q) (q >= 1), hence A_q = 1 + 2 r_1^q / (1 - beta^q) and "
               "A_1 = c^2 / v with c = 1 / (1 - beta). A_1, A_3, A_5 = 32.90445, 8.11555, 3.85402 at beta = 19/20 and "
               "1.71429, 1.01302, 1.00037 at 1/2 (within 5e-6). The Hermite expansion of the nonlinear map (P116 "
               "(39)) that makes A_q the multiplier of the q-th chaos is not part of this claim."),
    terms=(),
    lean_identity="""
(∀ β : ℝ, 0 ≤ β → β < 1 →
  let w : ℕ → ℝ := fun j => if j = 0 then 1 + β else β ^ (j + 1)
  let v : ℝ := (1 + β) ^ 2 + β ^ 4 / (1 - β ^ 2)
  let r1 : ℝ := ((1 + β) * β ^ 2 + β ^ 5 / (1 - β ^ 2)) / v
  HasSum (fun j : ℕ => w j ^ 2) v ∧
  (∀ l : ℕ, HasSum (fun j : ℕ => w j * w (j + l + 1)) (v * (r1 * β ^ l))) ∧
  (∀ q : ℕ, 1 ≤ q → HasSum (fun l : ℕ => (r1 * β ^ l) ^ q) (r1 ^ q / (1 - β ^ q))) ∧
  1 + 2 * r1 / (1 - β) = (1 / (1 - β)) ^ 2 / v) ∧
let r1f : ℝ → ℝ := fun β => ((1 + β) * β ^ 2 + β ^ 5 / (1 - β ^ 2)) / ((1 + β) ^ 2 + β ^ 4 / (1 - β ^ 2))
let A : ℝ → ℕ → ℝ := fun β q => 1 + 2 * r1f β ^ q / (1 - β ^ q)
|A (19 / 20) 1 - 32.90445| ≤ 5 / 10 ^ 6 ∧ |A (19 / 20) 3 - 8.11555| ≤ 5 / 10 ^ 6 ∧
|A (19 / 20) 5 - 3.85402| ≤ 5 / 10 ^ 6 ∧ |A (1 / 2) 1 - 1.71429| ≤ 5 / 10 ^ 6 ∧
|A (1 / 2) 3 - 1.01302| ≤ 5 / 10 ^ 6 ∧ |A (1 / 2) 5 - 1.00037| ≤ 5 / 10 ^ 6
""",
)

SELF_INDUCED_SNR_CLOSED_FORM = Claim(
    name="self_induced_snr_closed_form",
    used_by=("verified against `linear_lag.stationary_snr` (a numeric Lyapunov solve of the same recursion) by "
             "tests/test_linear_lag.py: the closed form R(a, b); no engine code evaluates the closed form"),
    statement=("The polynomial identities behind P101's stationary formulas, for the momentum recursion with "
               "step a = eta h and momentum b, in the notation delta = 1 - b, c = 1 + b, k = 1 + 2b, s = 1 - b^2, "
               "l = 1 + b - b^2, N = 1 + 2b - 2b^3, K = delta + a b, H = 2c - a k, D = delta^2 c + a b l: with "
               "A = [[1 - a c, -a b^2], [1, b]] and B = (-a c, 1)^T, C0 = [[a (c + a b k), -a k], [-a k, 2]] solves "
               "C0 - A C0 A^T = K H B B^T (the Lyapunov equation for C = C0 / (K H), P101 (17)-(18)); "
               "(I - b A)(-a l, delta)^T = D B and det (I - b A) = D (P101 (19)); the stability factors "
               "1 - tr A + det A = a, 1 + tr A + det A = H, 1 - det A = K; v = c^2 + b^4 / s = N / s; "
               "L C0 L^T + c^2 K H = 2 (N + a b c k) for L = (c, b^2) ((21)); the covariance "
               "b^2 ((-a c l + b^2 delta) / D - b^2 / s) = -a b^2 l^2 / (s D) ((22)); and, from those, "
               "R = (Var(F + E) - v - 2 Cov(F, E)) / v = Q - 1 + 2 gamma, Q = 2 s (N + a b c k) / (N K H), gamma = "
               "a b^2 l^2 / (N D) (P101 (8)), with R(a, 0) = a / (2 - a) (P101 (11)). Not included: the "
               "correlation bound (60), the stationary-process interpretation of C (existence and uniqueness of the "
               "stationary law)."),
    terms=(),
    lean_identity="""
∀ a b : ℝ,
  let δ := 1 - b
  let c := 1 + b
  let k := 1 + 2 * b
  let s := 1 - b ^ 2
  let l := 1 + b - b ^ 2
  let N := 1 + 2 * b - 2 * b ^ 3
  let K := δ + a * b
  let H := 2 * c - a * k
  let D := δ ^ 2 * c + a * b * l
  let A : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of ![![1 - a * c, -(a * b ^ 2)], ![1, b]]
  let B : Fin 2 → ℝ := ![-(a * c), 1]
  let C0 : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of ![![a * (c + a * b * k), -(a * k)], ![-(a * k), 2]]
  C0 - A * C0 * Matrix.transpose A = (K * H) • Matrix.vecMulVec B B ∧
  Matrix.mulVec (1 - b • A) ![-(a * l), δ] = D • B ∧
  Matrix.det (1 - b • A) = D ∧
  1 - Matrix.trace A + Matrix.det A = a ∧ 1 + Matrix.trace A + Matrix.det A = H ∧ 1 - Matrix.det A = K ∧
  c ^ 2 * (a * (c + a * b * k)) + 2 * c * b ^ 2 * (-(a * k)) + 2 * b ^ 4 + c ^ 2 * (K * H)
    = 2 * (N + a * b * c * k) ∧
  (s ≠ 0 → c ^ 2 + b ^ 4 / s = N / s) ∧
  (s ≠ 0 → D ≠ 0 → b ^ 2 * ((-(a * c * l) + b ^ 2 * δ) / D - b ^ 2 / s) = -(a * b ^ 2 * l ^ 2) / (s * D)) ∧
  (s ≠ 0 → N ≠ 0 → K ≠ 0 → H ≠ 0 → D ≠ 0 →
    (2 * (N + a * b * c * k) / (K * H) - N / s - 2 * (-(a * b ^ 2 * l ^ 2) / (s * D))) / (N / s)
      = 2 * s * (N + a * b * c * k) / (N * K * H) - 1 + 2 * (a * b ^ 2 * l ^ 2 / (N * D))) ∧
  (b = 0 → a ≠ 2 → 2 * s * (N + a * b * c * k) / (N * K * H) - 1 + 2 * (a * b ^ 2 * l ^ 2 / (N * D)) = a / (2 - a))
""",
)

OU_OPTIMUM_UNIQUE = Claim(
    name="ou_optimum_unique",
    used_by=("not yet consumed by the engine; `linear_lag.optimum` grid-searches the exact recursion, not P99's "
             "linear-response objective F0; the root of e^z + z - 1 = R would seed or check that search at linear "
             "response"),
    statement=("For R > 0 and F0(z) = e^(-z) + (z / R)(1 - e^(-z)) (P99 (7)): F0'(z) = (1 - (R + 1 - z) e^(-z)) / R, "
               "F0''(z) = (R + 2 - z) e^(-z) / R; e^z + z - 1 = R has exactly one positive root z0 (P99 (8)); at it "
               "F0''(z0) = (1 + e^(-z0)) / R (P99 (9)) and z0 is the strict global minimiser of F0 on the reals. "
               "The Ornstein-Uhlenbeck derivation of F0 from the SDE is not part of this claim."),
    terms=(),
    lean_identity="""
∀ R : ℝ, 0 < R →
  let F0 : ℝ → ℝ := fun z => Real.exp (-z) + z / R * (1 - Real.exp (-z))
  let F1 : ℝ → ℝ := fun z => (1 - (R + 1 - z) * Real.exp (-z)) / R
  (∃! z : ℝ, 0 < z ∧ Real.exp z + z - 1 = R) ∧ (∀ z : ℝ, HasDerivAt F0 (F1 z) z) ∧
  (∀ z : ℝ, HasDerivAt F1 ((R + 2 - z) * Real.exp (-z) / R) z) ∧
  ∀ z0 : ℝ, 0 < z0 → Real.exp z0 + z0 - 1 = R →
    (R + 2 - z0) * Real.exp (-z0) / R = (1 + Real.exp (-z0)) / R ∧ ∀ z : ℝ, z ≠ z0 → F0 z0 < F0 z
""",
)

CUBIC_STEP_SIGN_AVERAGE = Claim(
    name="cubic_step_sign_average",
    used_by=("newton_schulz.QUINTIC_MONOTONICITY (its premise text: one Newton-Schulz step on an independent-entry law "
             "is positive, the five-step map is not shown to be); no rule computes from it"),
    statement=("For G = (independent +-1 signs) o M, averaged over all 2^(mn) sign patterns (an independent-sign law "
               "conditioned on the entry magnitudes M), the cubic step's (i, j) response E[G_ij (G G^T G)_ij] = "
               "M_ij^2 (|row_i|^2 + |col_j|^2 - M_ij^2) <= M_ij^2 ||M||_F^2, and with Psi = a G / (R + eps) - b G G^T G / "
               "(R + eps)^3, R = ||M||_F, b >= 0: E_signs[G_ij Psi_ij] >= (a - b) M_ij^2 / (R + eps) (P116 (10), "
               "before the Gaussian tilt and Jensen steps, which are not proved here). With the scalar "
               "3.4445 - 4.775 u + (3/4) 2.0315 u^2 >= 309/1600 on [0, 1] (the quintic coefficient of P116 (11)). Not "
               "proved: the quintic step's own sign-average identity (a six-entry path sum), hence not (11)."),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (M : Fin m → Fin n → ℝ) (i : Fin m) (j : Fin n) (a b ε : ℝ), 0 ≤ b → 0 ≤ ε →
  0 < Real.sqrt (∑ p, ∑ q, M p q ^ 2) + ε →
  let R := Real.sqrt (∑ p, ∑ q, M p q ^ 2)
  let G : (Fin m → Fin n → Bool) → Fin m → Fin n → ℝ := fun e p q => (if e p q then 1 else -1) * M p q
  (∑ e, G e i j * ∑ l, ∑ k, G e i k * G e l k * G e l j) / 2 ^ (m * n)
      = M i j ^ 2 * (∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2) ∧
  M i j ^ 2 * (∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2) ≤ M i j ^ 2 * R ^ 2 ∧
  (a - b) * M i j ^ 2 / (R + ε)
      ≤ (∑ e, G e i j * (a * G e i j / (R + ε) - b * (∑ l, ∑ k, G e i k * G e l k * G e l j) / (R + ε) ^ 3))
        / 2 ^ (m * n) ∧
  ∀ u : ℝ, 0 ≤ u → u ≤ 1 → 309 / 1600 ≤ 3.4445 - 4.775 * u + 3 / 4 * 2.0315 * u ^ 2
""",
)

CLAIMS = (FILTER_MOMENTS, JOINT_CLOCK_ALGEBRA, RESPONSE_EXPONENT_ALGEBRA, SIGN_RESPONSE, MUON_ODD, MUON_SCALE,
          MUON_ZERO_MEAN, MUON_DESCENT_MEAN, MUON_SUSCEPTIBILITY_TRACE, QUINTIC_DERIV_RATIONAL, QUINTIC_GE_LINEAR,
          DIAG_BLOCK_PSD, LINEAR_FILTER_SUSCEPTIBILITY, NESTEROV_FILTER_CONSTANTS, AFFINE_DRIFT_FILTER,
          QUINTIC_ITERATE_BOUND, QUINTIC_H_DERIV_RATIONAL, NS_UNIVERSAL_DAMPING,
          ONE_SVD_DIAG_DERIVATIVE, NESTEROV_HERMITE_MULTIPLIER,
          SELF_INDUCED_SNR_CLOSED_FORM, OU_OPTIMUM_UNIQUE, CUBIC_STEP_SIGN_AVERAGE)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
