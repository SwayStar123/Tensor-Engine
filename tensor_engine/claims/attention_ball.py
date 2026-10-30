"""Finite-dimensional nondegeneracy facts for attention backward at initialisation."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "AttnBall"
LEAN_IMPORTS = (
    "Mathlib.MeasureTheory.Integral.MeanInequalities",
    "TensorEngine.Ops.Attention",
    "TensorEngine.Ops.Norm",
    "TensorEngine.OpsReal.Elementwise",
    "TensorEngine.Proofs.AdamPositions.Defs",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_LAW = (
    "`attention_init_law`: q, k_j ~ N(0,s^2 I_d) and a ~ N(0,sigma^2 I_K), all independent; for W_v, "
    "u ~ N(0,sigma_u^2 I_d). Exact only conditional on orthonormal token inputs with independent Gaussian "
    "projection rows; a_j=<dO_h,v_j> being independent Gaussian is a width-limit reading."
)

ATTENTION_VALUE_BACKWARD_ENERGY = Claim(
    name="attention_value_backward_energy",
    used_by="P0.3 W_v initial Adam-step nondegeneracy; generic tested-use pairing consumes this row-energy bound",
    statement=(
        "For any causal row q (K=q+1 visible keys), `Ops.attendBackV` applied to one output cotangent u gives "
        "delta^v_j=p_j u. Consequently sum_(j,c) (delta^v_jc)^2 >= ||u||^2/K. This is deterministic, "
        "uses the executed causal softmax and attend VJP, and has no independence approximation. The "
        "probability statement for ||u||^2 under the law is `gaussian_norm_small_ball`. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ (T d : ℕ) (q : Fin T) (z : Fin T → ℝ) (u : Fin d → ℝ),
  (∑ j, ∑ c, Ops.attendBackV (fun _ : Fin 1 => Ops.causalSoftmaxRow q z)
      (fun _ : Fin 1 => u) j c ^ 2) ≥ (∑ c, u c ^ 2) / (((q : ℕ) : ℝ) + 1)
""",
)

ATTENTION_VALUE_WEIGHT_GRADIENT = Claim(
    name="attention_value_weight_gradient",
    used_by="coefficient_certificates: attend's value backward, W_v update",
    statement=(
        "One causal-softmax query row p (K=q+1 visible keys), output cotangent u, inputs a_j, x_bar=sum_j p_j a_j: "
        "the executed weight gradient of the value projection is k u x_bar^T; linear k D x_bar is the attend of the "
        "per-key outputs linear k D a_j (the attend output's change at fixed p); <G, D>_F = <u, linear k D x_bar>; "
        "the bias gradient is u. Exact, any K>=1, one head (H heads: H such terms)."
    ),
    terms=(),
    lean_identity="""
∀ (T n d : ℕ) (q : Fin T) (z : Fin T → ℝ) (u : Fin d → ℝ) (a : Fin T → Fin n → ℝ)
    (k : ℝ) (D : Fin d → Fin n → ℝ),
  let p := Ops.causalSoftmaxRow q z
  let δ := Ops.attendBackV (fun _ : Fin 1 => p) (fun _ : Fin 1 => u)
  let xbar : Fin n → ℝ := fun i => Ops.attend p fun j => a j i
  (∀ r i, Ops.linearWeightVjp k δ a r i = k * u r * xbar i) ∧
  (∀ r, Ops.linear k D xbar r = Ops.attend p fun j => Ops.linear k D (a j) r) ∧
  (∑ r, ∑ i, Ops.linearWeightVjp k δ a r i * D r i = ∑ r, u r * Ops.linear k D xbar r) ∧
  (∀ r, ∑ j, δ j r = u r)
""",
)

ATTENTION_AVERAGE_ENERGY = Claim(
    name="attention_average_energy",
    used_by="coefficient_certificates `_attended_input`",
    statement=(
        "Causal-softmax row p (any scores, K=q+1 visible keys), vectors y_j, x_bar=sum_j p_j y_j: if visible "
        "||y_j||^2>=m>=0 and <y_j,y_l> >= -c, c>=0 (j!=l visible), then ||x_bar||^2 >= (m+c)/K - c; if visible "
        "||y_j||^2<=M then ||x_bar||^2<=M (Jensen). Deterministic, any probabilities. With y_j the value "
        "projection's inputs (m = n ms(x), c = o(n)): ms(x_bar) >= ms(x)/K; with y_j = k D a_j: the change at fixed "
        "p is at most the largest per-key change. Sharp: `attention_average_energy_sharp`."
    ),
    terms=(),
    lean_identity="""
∀ (T n : ℕ) (q : Fin T) (z : Fin T → ℝ) (y : Fin T → Fin n → ℝ) (m c M : ℝ),
  let xbar : Fin n → ℝ := fun i => Ops.attend (Ops.causalSoftmaxRow q z) fun j => y j i
  ((0 ≤ m → 0 ≤ c → (∀ j, j ≤ q → m ≤ ∑ i, y j i ^ 2) →
      (∀ j l, j ≤ q → l ≤ q → j ≠ l → -c ≤ ∑ i, y j i * y l i) →
      (m + c) / (((q : ℕ) : ℝ) + 1) - c ≤ ∑ i, xbar i ^ 2) ∧
   ((∀ j, j ≤ q → ∑ i, y j i ^ 2 ≤ M) → ∑ i, xbar i ^ 2 ≤ M))
""",
)

ATTENTION_SINGLE_KEY_ZERO = Claim(
    name="attention_single_key_zero",
    used_by="P0.3 necessity witness for K >= 2",
    statement=(
        "For K=1 the executed causal softmax backward row is identically zero, for every score and contrast. "
        "Thus the score-mediated W_q/W_k and q_norm/k_norm gradients vanish. This is a non-vacuity guard, not "
        "a hypothesis that restates a positive conclusion."
    ),
    terms=(),
    lean_identity="""
∀ (z a : Fin 1 → ℝ) (j : Fin 1), Ops.causalSoftmaxBackRow (Fin.last 0) z a j = 0
""",
)

ATTENTION_ONE_DIM_NORM_VJP_ZERO = Claim(
    name="attention_one_dim_norm_vjp_zero",
    used_by="P0.3 necessity witness for d >= 2 when RMSNorm epsilon is zero",
    statement=(
        "In dimension d=1 with eps_norm=0 and a nonzero input, the executed `Ops.rmsnormGainVjp` is zero for every "
        "gain and output cotangent. Hence the W_q/W_k input-side gradients vanish after q/k norm. This proves "
        "that d>=2 is necessary rather than convenient."
    ),
    terms=(),
    lean_identity="""
∀ (g dy x : Fin 1 → ℝ), x 0 ≠ 0 → Ops.rmsnormGainVjp 0 g dy x 0 = 0
""",
)

ATTENTION_NONUNIFORM_GAIN_PROJECTION_COUNTEREXAMPLE = Claim(
    name="attention_nonuniform_gain_projection_counterexample",
    used_by="P0.3 A4: rules out the proposed unweighted P_q spread bound for non-uniform RMSNorm gains",
    statement=(
        "The proposed A4 deterministic step is false for merely coordinatewise-bounded gains. In d=2, take "
        "q=(1,1), gain=(1,2), eps_norm=0, and incoming cotangent y=(1,1/2). The executed "
        "`Ops.rmsnormGainVjp` is zero because gain*y=q is radial, although the unweighted tangent projection "
        "y-<y,q>/<q,q>q=(1/4,-1/4) has squared norm 1/8. Thus no positive lower bound proportional to "
        "(g_lo/rho_q)^2 ||(I-P_q)y||^2 follows from g_lo<=gain_c<=g_hi. A valid A4 must either assume the "
        "initial gain is scalar (as in the executed deep_transformer initialization) or use the gain-weighted "
        "projection `P_q diag(gain) y`; the requested covariance trace and assembled probability cannot be "
        "claimed for non-uniform gains."
    ),
    terms=(),
    lean_identity="""
let q : Fin 2 → ℝ := ![1, 1]
let gain : Fin 2 → ℝ := ![1, 2]
let y : Fin 2 → ℝ := ![1, 1 / 2]
(∀ i, Ops.rmsnormGainVjp 0 gain y q i = 0) ∧
  (∑ i, (y i - (Ops.dot 2 y q / Ops.dot 2 q q) * q i) ^ 2) = 1 / 8
""",
)

ATTENTION_SCALAR_GAIN_NORM_VJP = Claim(
    name="attention_scalar_gain_norm_vjp",
    used_by="P0.3 A4 conditional-trace bound at the executed scalar q-norm initialization",
    statement=(
        "For eps_norm=0, a nonzero q in dimension d>0, and the scalar gain vector gamma*1, the executed "
        "`Ops.rmsnormGainVjp` is exactly gamma/rho_q times the Euclidean projection of its incoming "
        "cotangent y onto q-perp: delta_i=(gamma/rho_q)(y_i-<y,q>/<q,q> q_i), where "
        "rho_q=sqrt(meanSquare(q)). This is the deterministic projection identity needed by A4. It applies "
        "at initialization, where the executed q/k-norm gain is scalar; the trained non-uniform-gain case is "
        "excluded by `attention_nonuniform_gain_projection_counterexample`."
    ),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (gamma : ℝ) (y q : Fin d → ℝ), 0 < d → (∃ i, q i ≠ 0) →
  ∀ i, Ops.rmsnormGainVjp 0 (fun _ ↦ gamma) y q i =
    (gamma / Real.sqrt (Ops.meanSquare d q)) *
      (y i - (Ops.dot d y q / Ops.dot d q q) * q i)
""",
)

GAUSSIAN_MATRIX_FOURTH = Claim(
    name="gaussian_matrix_fourth",
    used_by="P0.3 conditional Gaussian small-ball bounds for attention backward",
    statement=(
        "For a fixed real matrix M and standard independent Gaussian coordinates g, the executed finite sums satisfy "
        "E||Mg||^4 <= 3||M||_F^4. This is A2's fourth-moment input; M is deterministic here, so the conditional "
        "extension requires applying this theorem to each value of an independent measurable random M."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  (m d : ℕ) (M : Fin m → Fin d → ℝ) (g : Fin d → Ω → ℝ),
  AdamPositions.StdNoise g →
  ∫ ω, (∑ i, (AdamPositions.lin (M i) g ω) ^ 2) ^ 2
    ≤ 3 * (∑ i, ∑ j, M i j ^ 2) ^ 2
""",
)

GAUSSIAN_NORM_MOMENTS = Claim(
    name="gaussian_norm_moments",
    used_by="P0.3 sharpened W_v Paley-Zygmund probability bound",
    statement=(
        "For d independent standard Gaussian coordinates, E||g||^2=d and E||g||^4=d(d+2). These are the exact "
        "A3 moments which give P(||sigma_u g||^2 >= theta d sigma_u^2) >= (1-theta)^2 d/(d+2) by "
        "Paley-Zygmund. The probability inequality is `gaussian_norm_small_ball`."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  (d : ℕ) (g : Fin d → Ω → ℝ), AdamPositions.StdNoise g →
  (∫ ω, ∑ i, g i ω ^ 2) = d ∧
  (∫ ω, (∑ i, g i ω ^ 2) ^ 2) = d * (d + 2)
""",
)

PALEY_ZYGMUND_FINITE = Claim(
    name="paley_zygmund_finite",
    used_by="P0.3 distribution-free small-ball step on finite probability spaces",
    statement=(
        "Mathlib-free Paley--Zygmund: represent a finite probability mass by squared amplitudes h_i^2 with "
        "sum h_i^2=1. For nonnegative Y with mean mu>0, second moment nu>0, and 0<=theta<1, the mass of "
        "{Y>=theta mu} is at least (1-theta)^2 mu^2/nu. The proof is the indicator-event split followed by "
        "finite Cauchy--Schwarz; no probabilistic theorem is assumed."
    ),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (h y : Fin n → ℝ) (theta mu nu : ℝ),
  (∀ i, 0 ≤ y i) →
  (∑ i, h i ^ 2) = 1 →
  mu = ∑ i, h i ^ 2 * y i →
  nu = ∑ i, h i ^ 2 * y i ^ 2 →
  0 < mu → 0 < nu → 0 ≤ theta → theta < 1 →
  (1 - theta) ^ 2 * mu ^ 2 / nu ≤ ∑ i with theta * mu ≤ y i, h i ^ 2
""",
)

PALEY_ZYGMUND = Claim(
    name="paley_zygmund",
    used_by="P0.3 probability-space small-ball step for attention backward",
    statement=(
        "On a probability space, if a strongly measurable nonnegative real random variable Y is in L2 and has "
        "positive mean, then P(Y >= theta E[Y]) >= (1-theta)^2 E[Y]^2/E[Y^2] for 0<=theta<1. "
        "The event uses the non-strict inequality, exactly as required by the attention small-ball bounds."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  (Y : Ω → ℝ) (theta : ℝ), StronglyMeasurable Y → MemLp Y 2 → (∀ ω, 0 ≤ Y ω) →
  0 < ∫ ω, Y ω → 0 ≤ theta → theta < 1 →
  (1 - theta) ^ 2 * (∫ ω, Y ω) ^ 2 / (∫ ω, Y ω ^ 2) ≤
    (volume {ω | theta * (∫ ω, Y ω) ≤ Y ω}).toReal
""",
)

GAUSSIAN_NORM_SMALL_BALL = Claim(
    name="gaussian_norm_small_ball",
    used_by="P0.3 W_v initial backward small-ball probability",
    statement=(
        "For d>0 independent standard Gaussian coordinates with measurable representatives and 0<=theta<1, "
        "P(||g||^2 >= theta*d) >= (1-theta)^2*d/(d+2). Scaling g by sigma_u gives the stated A3 threshold "
        "theta*d*sigma_u^2 whenever sigma_u is nonzero (the zero scale is intentionally excluded)."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  (d : ℕ) (g : Fin d → Ω → ℝ) (theta : ℝ), AdamPositions.StdNoise g →
  (∀ i, StronglyMeasurable (g i)) → 0 < d → 0 ≤ theta → theta < 1 →
  (1 - theta) ^ 2 * d / (d + 2) ≤
    (volume {ω | theta * d ≤ ∑ i, g i ω ^ 2}).toReal
""",
)

GAUSSIAN_MATRIX_SMALL_BALL = Claim(
    name="gaussian_matrix_small_ball",
    used_by="P0.3 conditional W_q/W_k Gaussian small-ball step",
    statement=(
        "For a fixed nonzero real matrix M, standard independent Gaussian coordinates with measurable "
        "representatives, and 0<=theta<1, P(||Mg||^2 >= theta||M||_F^2) >= (1-theta)^2/3. "
        "This is the fixed-conditioning-value A2 corollary; the random-M form is "
        "`conditional_gaussian_matrix_small_ball`."
    ),
    terms=(),
    lean_identity="""
∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  (m d : ℕ) (M : Fin m → Fin d → ℝ) (g : Fin d → Ω → ℝ) (theta : ℝ),
  AdamPositions.StdNoise g → (∀ j, StronglyMeasurable (g j)) →
  0 < ∑ i, ∑ j, M i j ^ 2 → 0 ≤ theta → theta < 1 →
  (1 - theta) ^ 2 / 3 ≤
    (volume {ω | theta * (∑ i, ∑ j, M i j ^ 2) ≤
      ∑ i, (AdamPositions.lin (M i) g ω) ^ 2}).toReal
""",
)

CONDITIONAL_GAUSSIAN_MATRIX_SMALL_BALL = Claim(
    name="conditional_gaussian_matrix_small_ball",
    used_by="P0.3 W_q/W_k conditional Gaussian small-ball step on the explicit product law",
    statement=(
        "On the explicit product probability space Omega1 x Omega2, let M be a measurable matrix-valued "
        "function of Omega1, let g on Omega2 have independent standard Gaussian coordinates, and let E be a "
        "measurable Omega1-event on which ||M||_F^2>0. For 0<=theta<1, the product probability of "
        "{w1 in E and theta||M(w1)||_F^2<=||M(w1)g(w2)||^2} is at least "
        "ofReal((1-theta)^2/3) times the probability of E. This is A2 without an abstract independence "
        "hypothesis: Fubini and the fixed-matrix small-ball theorem apply to every w1 in E."
    ),
    terms=(),
    lean_identity="""
∀ {Omega1 Omega2 : Type*} [MeasureSpace Omega1] [MeasureSpace Omega2]
  [IsProbabilityMeasure (volume : Measure Omega1)] [IsProbabilityMeasure (volume : Measure Omega2)]
  (m d : ℕ) (M : Omega1 → Fin m → Fin d → ℝ) (g : Fin d → Omega2 → ℝ)
  (E : Set Omega1) (theta : ℝ),
  (∀ i j, StronglyMeasurable (fun w => M w i j)) →
  AdamPositions.StdNoise g → (∀ j, StronglyMeasurable (g j)) → MeasurableSet E →
  (∀ w ∈ E, 0 < ∑ i, ∑ j, M w i j ^ 2) → 0 ≤ theta → theta < 1 →
  ENNReal.ofReal ((1 - theta) ^ 2 / 3) * volume E ≤
    ((volume : Measure Omega1).prod (volume : Measure Omega2))
      {w | w.1 ∈ E ∧ theta * (∑ i, ∑ j, M w.1 i j ^ 2) ≤
        ∑ i, (AdamPositions.lin (M w.1 i) g w.2) ^ 2}
""",
)

ATTENTION_SCORE_BOUND = Claim(
    name="attention_score_bound",
    used_by="P0.3 deterministic bounded-score and softmax-mass step",
    statement=(
        "For the executed RMS-normalisation and contraction, gains bounded in absolute value by g_hi and "
        "eps_norm>=0 give |z|<=f*d*g_hi^2 when 0<=f. Therefore every unmasked executed causal-softmax "
        "entry is at least exp(-2*f*d*g_hi^2)/K. The Lean identity proves only the score bound "
        "|z|<=f*d*g_hi^2; the entry bound is the pre-existing `Positivity.softmax_entry_lower`. The centred "
        "score-gradient energy bound is open."
    ),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (q k gq gk : Fin d → ℝ) (eps f ghi : ℝ),
  0 < d → 0 ≤ eps → 0 ≤ f → 0 ≤ ghi → (∀ i, |gq i| ≤ ghi) → (∀ i, |gk i| ≤ ghi) →
  |Ops.contract f (fun _ : Fin 1 ↦ Ops.rmsnormGain eps gq q)
      (fun _ : Fin 1 ↦ Ops.rmsnormGain eps gk k) 0 0| ≤ f * d * ghi ^ 2
""",
)

ATTENTION_QUERY_CONDITIONAL_TRACE = Claim(
    name="attention_query_conditional_trace",
    used_by="P0.3 A4 conditional covariance of the scalar-gain query backward signal",
    statement=(
        "Fix K keys and let v_j be their projections onto q-perp, with S_q=sum_j ||v_j-mean(v)||^2 and "
        "m=exp(-2B)/K. The Lean identity is only the finite-matrix inequality: for any reals gamma, rho>0, f, "
        "sigma and scores with |z_j|<=B, (gamma/rho*f)^2*sigma^2*||Ops.causalSoftmaxBackRow(z)(v)||_F^2 >= "
        "(gamma/rho)^2*f^2*sigma^2*m^2*S_q. It does NOT contain the scalar-gain RMS VJP, the contract backward or "
        "the Gaussian covariance; their composition with this step over the executed chain is "
        "`attention_query_backward_energy`. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ (T d : ℕ) (q : Fin T) (z : Fin T → ℝ) (v : Fin T → Fin d → ℝ)
    (B f sigma gamma rho : ℝ),
  0 < rho → (∀ j, j ≤ q → |z j| ≤ B) →
  (gamma / rho * f) ^ 2 * sigma ^ 2 *
      (∑ c, ∑ l, Ops.causalSoftmaxBackRow q z (fun j ↦ v j c) l ^ 2) ≥
    (gamma / rho) ^ 2 * f ^ 2 * sigma ^ 2 *
      (Real.exp (-2 * B) / (((q : ℕ) : ℝ) + 1)) ^ 2 *
      (∑ c, ∑ j, if j ≤ q then
        (v j c - (∑ i, if i ≤ q then v i c else 0) / (((q : ℕ) : ℝ) + 1)) ^ 2 else 0)
""",
)

ATTENTION_QUERY_SPREAD = Claim(
    name="attention_query_spread",
    used_by="P0.3 A4 Gaussian projected-key spread",
    statement=(
        "For K>0, the centred projected-key spread has the exact deterministic decomposition "
        "S_q=sum_j||v_j||^2-||sum_j v_j||^2/K and hence 0<=S_q<=sum_j||v_j||^2; this is all the Lean identity "
        "proves. The expectation of S_q under the key law (K-1)(d-1)m_k, any eps_norm, is a step of "
        "`attention_query_backward_energy`."
    ),
    terms=(),
    lean_identity="""
∀ (K d : ℕ) (v : Fin K → Fin d → ℝ), 0 < K →
  (∑ c, ∑ j, (v j c - (∑ i, v i c) / K) ^ 2) =
    (∑ j, ∑ c, v j c ^ 2) - (∑ c, (∑ j, v j c) ^ 2) / K ∧
  (∑ c, ∑ j, (v j c - (∑ i, v i c) / K) ^ 2) ≤ ∑ j, ∑ c, v j c ^ 2
""",
)

GAUSSIAN_RMS_DIRECTION_MOMENT = Claim(
    name="gaussian_rms_direction_moment",
    used_by="P0.3 A4/A5 rotational-invariance moment for epsilon-zero scalar q/k norm",
    statement=(
        "Let z have the explicit product law of d independent N(0,v) coordinates, with d>0 and v>0. "
        "For the executed epsilon-zero RMS norm with scalar gain gamma, "
        "E[k_hat_c k_hat_c']=gamma^2 delta_cc'. Equivalently, "
        "E[k k^T/(||k||^2/d)]=I_d before applying the gain. The proof uses the sign/permutation symmetry of Mathlib's product Gaussian "
        "and the pointwise RMS trace off the Gaussian-null origin."
    ),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (v : NNReal) (gamma : ℝ), 0 < d → 0 < v → ∀ c c' : Fin d,
  (∫ z, Ops.rmsnormGain 0 (fun _ ↦ gamma) z c *
      Ops.rmsnormGain 0 (fun _ ↦ gamma) z c'
      ∂(Measure.pi fun _ : Fin d ↦ gaussianReal 0 v)) =
    if c = c' then gamma ^ 2 else 0
""",
)

ATTENTION_REVERSE_MARKOV = Claim(
    name="attention_reverse_markov",
    used_by="P0.3 key-spread events in the W_q/W_k attention backward bounds",
    statement=(
        "For a finite probability mass, if 0<=X<=M, E[X]>=mu>0, and 0<=alpha<1, then "
        "P(X>=alpha*mu)>=(1-alpha)*mu/(M-alpha*mu), provided M>alpha*mu. "
        "This is the bounded-variable reverse-Markov step needed for A4/A5; it does not by itself establish "
        "the Gaussian key-spread moment."
    ),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (h X : Fin n → ℝ) (M mu alpha : ℝ),
  (∑ i, h i ^ 2) = 1 → (∀ i, 0 ≤ X i) → (∀ i, X i ≤ M) →
  mu ≤ ∑ i, h i ^ 2 * X i → 0 < mu → 0 ≤ alpha → alpha < 1 →
  alpha * mu < M →
  (1 - alpha) * mu / (M - alpha * mu) ≤ ∑ i with alpha * mu ≤ X i, h i ^ 2
""",
)

ATTENTION_SPREAD_RADIUS_EVENT = Claim(
    name="attention_spread_radius_event",
    used_by="P0.3 A4 Gaussian spread/radius event under the explicit product law",
    statement=(
        "On a probability space, let S be the projected-key spread and rho2 the squared query RMS. "
        "If 0<=S<=M, E[S]=mu>0, E[rho2]=s^2, and 0<=alpha<1 with alpha*mu<M, then "
        "P(S>=alpha*mu and rho2<=R^2)>=(1-alpha)*mu/(M-alpha*mu)-s^2/R^2 (reverse Markov plus Markov). "
        "NOT proved here (open): the instantiation of mu, M and E[rho2] with the explicit L1 product Gaussian "
        "law (mu=(K-1)(d-1)gamma^2, M=K*d*gamma^2, E[rho2]=s^2); only the second-moment matrix of "
        "`gaussian_rms_direction_moment` is proved. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ {Omega : Type*} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
  (S rho2 : Omega → ℝ) (M mu s alpha R : ℝ),
  StronglyMeasurable S → StronglyMeasurable rho2 → Integrable S → Integrable rho2 →
  (∀ w, 0 ≤ S w) → (∀ w, S w ≤ M) → (∀ w, 0 ≤ rho2 w) →
  (∫ w, S w) = mu → (∫ w, rho2 w) = s ^ 2 → 0 < mu →
  0 ≤ alpha → alpha < 1 → alpha * mu < M → 0 < R →
  (1 - alpha) * mu / (M - alpha * mu) - s ^ 2 / R ^ 2 ≤
    volume.real {w | alpha * mu ≤ S w ∧ rho2 w ≤ R ^ 2}
""",
)

CONDITIONAL_EVENT_SMALL_BALL = Claim(
    name="conditional_event_small_ball",
    used_by="P0.3 conditional small ball on a fixed event, for the W_q route (not wired to the executed ops)",
    statement=(
        "Pure measure theory on OmegaQ x OmegaA. M is an arbitrary measurable matrix-valued function; B, f, "
        "sigma, glo, s, R, K, d only enter the constants beta and L. If E is measurable with "
        "P(E)>=beta-s^2/R^2>0 and ||M(w)||_F^2>=L on E, then for 0<theta<1 "
        "P(sum_i lin(M_i,g)^2 >= theta*L) >= (1-theta)^2/3*(beta-s^2/R^2). This is "
        "`conditional_gaussian_matrix_small_ball` plus monotonicity in the threshold. It is NOT the final W_q "
        "assembly: nothing ties M to `Ops.causalSoftmaxBackRow`, `Ops.contract` or `Ops.rmsnormGainVjp`, the "
        "event E is not shown to have the stated measure, and the conclusion is not about delta^q. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ {OmegaQ OmegaA : Type*} [MeasureSpace OmegaQ] [MeasureSpace OmegaA]
  [IsProbabilityMeasure (volume : Measure OmegaQ)] [IsProbabilityMeasure (volume : Measure OmegaA)]
  (out Knoise d K : ℕ) (M : OmegaQ → Fin out → Fin Knoise → ℝ)
  (g : Fin Knoise → OmegaA → ℝ) (E : Set OmegaQ)
  (B f sigma glo s theta R : ℝ),
  (∀ i j, StronglyMeasurable (fun w ↦ M w i j)) →
  AdamPositions.StdNoise g → (∀ j, StronglyMeasurable (g j)) → MeasurableSet E →
  2 ≤ d → 2 ≤ K → 0 < f → 0 < sigma → 0 < glo → 0 < s → 0 < R →
  0 < theta → theta < 1 →
  let beta := ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ) /
    (2 * K * d - ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ))
  let L := f ^ 2 * sigma ^ 2 * (Real.exp (-2 * B) / K) ^ 2 * glo ^ 4 *
    ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ) / (2 * R ^ 2)
  s ^ 2 / R ^ 2 < beta →
  ENNReal.ofReal (beta - s ^ 2 / R ^ 2) ≤ volume E →
  (∀ w ∈ E, L ≤ ∑ i, ∑ j, M w i j ^ 2) →
  ENNReal.ofReal ((1 - theta) ^ 2 / 3 * (beta - s ^ 2 / R ^ 2)) ≤
    ((volume : Measure OmegaQ).prod (volume : Measure OmegaA))
      {w | theta * L ≤ ∑ i, (AdamPositions.lin (M w.1 i) g w.2) ^ 2}
""",
)

ATTENTION_QUERY_BACKWARD_ENERGY = Claim(
    name="attention_query_backward_energy",
    used_by="P0.3 W_q's first-step update at init (the gradient at the W_q output, delta^q); not yet read by the "
            "coefficient certificates",
    statement=(
        "Lower bound on the energy of the executed query-side backward of one causal attention row at init. The "
        "query is the last of K+1 keys (all visible); q-norm and k-norm are RMS norms with scalar gains gq, gk and "
        "eps_norm >= 0; z = contract(f; q_hat, k_hat); the probability cotangent is dP; dz = causalSoftmaxBackRow(z, dP); "
        "y = contractBackA(f; dz, k_hat); delta = rmsnormGainVjp(eps_norm, gq; y, q). Explicit product law: "
        "q ~ N(0, vq I_d), k_j iid N(0, vk I_d), dP = sigma g with g iid N(0,1), all independent. Then E|delta|^2 "
        "(a lintegral: it may be infinite) >= gq^2 sigma^2 f^2 (exp(-2|f| d |gq| |gk|)/(K+1))^2 K (d-1) mk/(vq+eps_norm), "
        "mk = (1/d) sum_c E k_hat_c^2 (= gk^2 at eps_norm = 0, `gaussian_rms_direction_moment`). Steps (all over the "
        "executed ops): the VJP keeps the q-tangent part, |delta|^2 >= gq^2 |P_q^perp y|^2/(ms(q)+eps_norm); P_q^perp y "
        "is linear in g with matrix sigma f J_p P_q^perp k_hat (the softmax backward is self-adjoint); the softmax floor "
        "exp(-2B)/(K+1) with B = |f| d |gq| |gk| (deterministic score bound); after the norm and the projection, distinct "
        "keys are uncorrelated (sign flip), so the expected spread is exactly K E|P_q^perp k_hat|^2 = K (d-1 [q != 0]) mk "
        "(isotropy); E[1/(ms(q)+eps_norm)] >= 1/(vq+eps_norm) (Jensen). Positive for K >= 1, d >= 2, vk > 0 and nonzero "
        "gains, f, sigma; K = 0 and d = 1 are the zero witnesses `attention_single_key_zero`, "
        "`attention_one_dim_norm_vjp_zero`. Weakness: the deterministic softmax floor makes the bound decay like "
        "exp(-4 sqrt(d) gq gk) at the executed f = 1/sqrt(d) (very loose at large head_dim; the true value has no such "
        "factor). Joint-law assumption (not proved): dP_j = <u, v_j> is iid N(0, sigma^2) over keys and independent of "
        "(q, k): exact given u when the values at distinct keys are iid N(0, s_v^2 I) and independent of the query and "
        "key projections (sigma^2 = s_v^2 |u|^2), with u independent of W_q, W_k (`gradient_independence`). " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ {Omega : Type*} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
  (K d : ℕ) (vq vk : NNReal) (eps f sigma gq gk : ℝ) (g : Fin (K + 1) → Omega → ℝ),
  AdamPositions.StdNoise g → (∀ j, Measurable (g j)) → 0 < d → 0 < vq → 0 ≤ eps →
  ENNReal.ofReal (gq ^ 2 * sigma ^ 2 * f ^ 2 *
      (Real.exp (-(2 * (|f| * d * |gq| * |gk|))) / ((K : ℝ) + 1)) ^ 2 *
      (K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ ↦ gk) x c ^ 2
        ∂(Measure.pi fun _ : Fin d ↦ gaussianReal 0 vk)) / d)) / (vq + eps))
    ≤ ∫⁻ w, ENNReal.ofReal (∑ c, Ops.rmsnormGainVjp eps (fun _ ↦ gq)
        (Ops.contractBackA f (fun _ : Fin 1 ↦ Ops.causalSoftmaxBackRow (Fin.last K)
            (Ops.contract f (fun _ : Fin 1 ↦ Ops.rmsnormGain eps (fun _ ↦ gq) w.1)
              (fun j ↦ Ops.rmsnormGain eps (fun _ ↦ gk) (w.2.1 j)) 0)
            (fun j ↦ sigma * g j w.2.2))
          (fun j ↦ Ops.rmsnormGain eps (fun _ ↦ gk) (w.2.1 j)) 0) w.1 c ^ 2)
      ∂((Measure.pi fun _ : Fin d ↦ gaussianReal 0 vq).prod
        ((Measure.pi fun _ : Fin (K + 1) ↦ Measure.pi fun _ : Fin d ↦ gaussianReal 0 vk).prod volume))
""",
)

ATTENTION_QUERY_BACKWARD_ABS = Claim(
    name="attention_query_backward_abs",
    used_by="P0.3 W_q's Adam first step (E|delta^q|); not yet read by the coefficient certificates",
    statement=(
        "Mean-absolute companion of `attention_query_backward_energy`, same executed chain and explicit product law: "
        "E sum_c |delta_c| (a lintegral) >= (3/32) |gq| |sigma f| m K (d-1) mk / (sqrt((K+1) d gk^2) sqrt(vq+eps_norm)), "
        "m = exp(-2|f| d |gq| |gk|)/(K+1). Steps: sum_c |delta_c| >= |delta| >= |gq| |P_q^perp y|/sqrt(ms(q)+eps_norm); "
        "given (q, k), |P_q^perp y| = |M g| with M = sigma f J_p P_q^perp k_hat, and E|Mg| >= (3/32)|M|_F "
        "(`gaussian_matrix_small_ball` at theta = 1/4); |M|_F >= |sigma f| m sqrt(S), sqrt(S) >= S/sqrt((K+1) d gk^2) "
        "(S <= (K+1) d gk^2); E_k S >= K (d-1) mk; E[1/sqrt(ms(q)+eps_norm)] >= 1/sqrt(vq+eps_norm) (Jensen). The "
        "per-coordinate mean E|delta_c| is this over d (exchangeable coordinates); the bound sum_c |delta_c| >= |delta| "
        "loses up to sqrt(d) against the Gaussian ideal. Same weakness (deterministic softmax floor) and joint-law "
        "assumption as `attention_query_backward_energy`. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ {Omega : Type*} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
  (K d : ℕ) (vq vk : NNReal) (eps f sigma gq gk : ℝ) (g : Fin (K + 1) → Omega → ℝ),
  AdamPositions.StdNoise g → (∀ j, Measurable (g j)) → 0 < d → 0 < vq → 0 ≤ eps →
  ENNReal.ofReal (3 / 32 * |gq| * |sigma * f| *
      (Real.exp (-(2 * (|f| * d * |gq| * |gk|))) / ((K : ℝ) + 1)) *
      (K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ ↦ gk) x c ^ 2
        ∂(Measure.pi fun _ : Fin d ↦ gaussianReal 0 vk)) / d)) /
      Real.sqrt (((K + 1 : ℕ) : ℝ) * (d * gk ^ 2)) / Real.sqrt (vq + eps))
    ≤ ∫⁻ w, ENNReal.ofReal (∑ c, |Ops.rmsnormGainVjp eps (fun _ ↦ gq)
        (Ops.contractBackA f (fun _ : Fin 1 ↦ Ops.causalSoftmaxBackRow (Fin.last K)
            (Ops.contract f (fun _ : Fin 1 ↦ Ops.rmsnormGain eps (fun _ ↦ gq) w.1)
              (fun j ↦ Ops.rmsnormGain eps (fun _ ↦ gk) (w.2.1 j)) 0)
            (fun j ↦ sigma * g j w.2.2))
          (fun j ↦ Ops.rmsnormGain eps (fun _ ↦ gk) (w.2.1 j)) 0) w.1 c|)
      ∂((Measure.pi fun _ : Fin d ↦ gaussianReal 0 vq).prod
        ((Measure.pi fun _ : Fin (K + 1) ↦ Measure.pi fun _ : Fin d ↦ gaussianReal 0 vk).prod volume))
""",
)

ATTENTION_QUERY_BACKWARD_ENERGY_UPPER = Claim(
    name="attention_query_backward_energy_upper",
    used_by="P0.3 W_q's Adam first step (the upper bound on ms(delta^q)); not yet read by the coefficient certificates",
    statement=(
        "Upper companion of `attention_query_backward_energy`, same executed chain and product law, d >= 3: "
        "E|delta|^2 <= gq^2 sigma^2 f^2 (K+1) d gk^2 d/(vq (d-2)). Steps: |rmsnormVjp(u)|^2 <= |u|^2/(ms(q)+eps_norm) "
        "for every u; y is linear in g with matrix sigma f J_p k_hat, and sum_l (J_p v)_l^2 <= sum_l v_l^2 (weights <= 1), "
        "so E_g|y|^2 <= sigma^2 f^2 (K+1) d gk^2; 1/(ms(q)+eps_norm) <= d/|q|^2 and E[1/|q|^2] = 1/(vq (d-2)) (Laplace "
        "transform: 1/s = int_0^inf exp(-ts) dt, the Gaussian factor (1+2 vq t)^(-1/2) per coordinate). d >= 3 is "
        "needed when eps_norm can be 0: E[1/|q|^2] is infinite for d <= 2. The (K+1) factor is loose (the true value "
        "has sum_l p_l |k_hat_l|^2 <= d gk^2). " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ {Omega : Type*} [MeasureSpace Omega] [IsProbabilityMeasure (volume : Measure Omega)]
  (K d : ℕ) (vq vk : NNReal) (eps f sigma gq gk : ℝ) (g : Fin (K + 1) → Omega → ℝ),
  AdamPositions.StdNoise g → 3 ≤ d → 0 < vq → 0 ≤ eps →
  ∫⁻ w, ENNReal.ofReal (∑ c, Ops.rmsnormGainVjp eps (fun _ ↦ gq)
        (Ops.contractBackA f (fun _ : Fin 1 ↦ Ops.causalSoftmaxBackRow (Fin.last K)
            (Ops.contract f (fun _ : Fin 1 ↦ Ops.rmsnormGain eps (fun _ ↦ gq) w.1)
              (fun j ↦ Ops.rmsnormGain eps (fun _ ↦ gk) (w.2.1 j)) 0)
            (fun j ↦ sigma * g j w.2.2))
          (fun j ↦ Ops.rmsnormGain eps (fun _ ↦ gk) (w.2.1 j)) 0) w.1 c ^ 2)
      ∂((Measure.pi fun _ : Fin d ↦ gaussianReal 0 vq).prod
        ((Measure.pi fun _ : Fin (K + 1) ↦ Measure.pi fun _ : Fin d ↦ gaussianReal 0 vk).prod volume))
    ≤ ENNReal.ofReal (gq ^ 2 * sigma ^ 2 * f ^ 2 * (((K + 1 : ℕ) : ℝ) * (d * gk ^ 2)) * d / (vq * (d - 2)))
""",
)

CLAIMS = (ATTENTION_VALUE_BACKWARD_ENERGY, ATTENTION_VALUE_WEIGHT_GRADIENT, ATTENTION_AVERAGE_ENERGY,
          ATTENTION_SINGLE_KEY_ZERO, ATTENTION_ONE_DIM_NORM_VJP_ZERO,
          ATTENTION_NONUNIFORM_GAIN_PROJECTION_COUNTEREXAMPLE,
          ATTENTION_SCALAR_GAIN_NORM_VJP,
          GAUSSIAN_MATRIX_FOURTH, GAUSSIAN_NORM_MOMENTS, PALEY_ZYGMUND_FINITE, PALEY_ZYGMUND,
          GAUSSIAN_NORM_SMALL_BALL, GAUSSIAN_MATRIX_SMALL_BALL,
          CONDITIONAL_GAUSSIAN_MATRIX_SMALL_BALL, ATTENTION_SCORE_BOUND,
          ATTENTION_QUERY_CONDITIONAL_TRACE, ATTENTION_QUERY_SPREAD,
          GAUSSIAN_RMS_DIRECTION_MOMENT,
          ATTENTION_REVERSE_MARKOV, ATTENTION_SPREAD_RADIUS_EVENT, CONDITIONAL_EVENT_SMALL_BALL,
          ATTENTION_QUERY_BACKWARD_ENERGY, ATTENTION_QUERY_BACKWARD_ABS, ATTENTION_QUERY_BACKWARD_ENERGY_UPPER)
EXTRA_THEOREMS: tuple[str, ...] = ("attention_average_energy_sharp",)
__all__ = claim_exports(globals())
