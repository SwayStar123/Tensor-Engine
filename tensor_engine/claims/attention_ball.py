"""Finite-dimensional nondegeneracy facts for attention backward at initialisation."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "AttnBall"
LEAN_IMPORTS = (
    "Mathlib.Algebra.BigOperators.Ring.Finset",
    "Mathlib.MeasureTheory.Integral.MeanInequalities",
    "TensorEngine.OpsReal.Attention",
    "TensorEngine.OpsReal.Norm",
    "TensorEngine.Proofs.AdamPositions.Linear",
    "TensorEngine.Proofs.AttnCond.Norm",
    "TensorEngine.Proofs.Composition.Lemmas",
    "TensorEngine.Proofs.StepConstants.Chi",
    "TensorEngine.Proofs.TrainedAttention.NormDet",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_LAW = (
    "The intended `attention_init_law` is: q, k_0, ..., k_(K-1) are independent N(0,s^2 I_d), s>0; "
    "a is N(0,sigma^2 I_K) and independent of (q,k); and, for W_v, u is N(0,sigma_u^2 I_d) and "
    "independent of (q,k). At network initialisation q=W_q x_K and k_j=W_k x_j is exact conditional "
    "on orthonormal token inputs when the projection matrices have independent Gaussian rows. Treating distinct "
    "finite-width learned token vectors as orthonormal is only the width-limit reading. The identification "
    "a_j=<dO_h,v_j> has the stated independent Gaussian law only as a width-limit reading using W_v and W_o "
    "independent of W_q and W_k; it is not an exact finite-width consequence."
)

ATTENTION_VALUE_BACKWARD_ENERGY = Claim(
    name="attention_value_backward_energy",
    used_by="P0.3 W_v initial Adam-step nondegeneracy; generic tested-use pairing consumes this row-energy bound",
    statement=(
        "For the last causal row with K>0, `Ops.attendBackV` applied to one output cotangent u gives "
        "delta^v_j=p_j u. Consequently sum_(j,c) (delta^v_jc)^2 >= ||u||^2/K. This is deterministic, "
        "uses the executed causal softmax and attend VJP, and has no independence approximation. Under "
        "`attention_init_law`, the remaining probability statement is the standard chi-square small-ball bound "
        "P(||u||^2 >= theta d sigma_u^2) >= (1-theta)^2 d/(d+2), not yet formalised here. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ (T d : ℕ) (q : Fin T) (z : Fin T → ℝ) (u : Fin d → ℝ),
  (∑ j, ∑ c, Ops.attendBackV (fun _ : Fin 1 => Ops.causalSoftmaxRow q z)
      (fun _ : Fin 1 => u) j c ^ 2) ≥ (∑ c, u c ^ 2) / (((q : ℕ) : ℝ) + 1)
""",
)

ATTENTION_SINGLE_KEY_ZERO = Claim(
    name="attention_single_key_zero",
    used_by="P0.3 necessity witness for K >= 2",
    statement=(
        "For K=1 the executed causal softmax backward row is identically zero, for every score and contrast. "
        "Thus the score-mediated W_q/W_k and q_norm/k_norm gradients vanish. This is a non-vacuity guard, not "
        "a hypothesis that restates a positive conclusion. " + _LAW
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
        "that d>=2 is necessary rather than convenient. " + _LAW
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
        "claimed under Setting S as written. " + _LAW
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
        "excluded by `attention_nonuniform_gain_projection_counterexample`. " + _LAW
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
        "extension requires applying this theorem to each value of an independent measurable random M. " + _LAW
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
        "Paley-Zygmund. The probability inequality itself remains to be kernel-checked. " + _LAW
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
        "finite Cauchy--Schwarz; no probabilistic theorem is assumed. " + _LAW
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
        "The event uses the non-strict inequality, exactly as required by the attention small-ball bounds. " + _LAW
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
        "theta*d*sigma_u^2 whenever sigma_u is nonzero (the zero scale is intentionally excluded). " + _LAW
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
        "This is the fixed-conditioning-value A2 corollary; integrating it over an independent random M and an "
        "M-measurable event is the still-open conditional form. " + _LAW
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
        "hypothesis: Fubini and the fixed-matrix small-ball theorem apply to every w1 in E. " + _LAW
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
        "entry is at least exp(-2*f*d*g_hi^2)/K. This is the score and probability-mass part of A1; the "
        "centred score-gradient energy bound remains open. " + _LAW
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
        "Fix K keys and let v_j be their projections onto q-perp. If every executed score satisfies "
        "|z_j|<=B, a has conditional law N(0,sigma^2 I_K), eps_norm=0, and the query RMS gain is the "
        "scalar gamma, then the conditional covariance trace of delta^q is at least "
        "(gamma/rho_q)^2*f^2*sigma^2*m^2*S_q, where m=exp(-2B)/K and "
        "S_q=sum_j ||v_j-mean(v)||^2. The Lean identity proves the finite-matrix trace inequality for the "
        "executed `Ops.causalSoftmaxBackRow`; Gaussian covariance and the scalar RMS-VJP identity identify its "
        "left side with the stated conditional trace. No independence of the keys is used in this conditional step. "
        + _LAW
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
        "S_q=sum_j||v_j||^2-||sum_j v_j||^2/K and hence 0<=S_q<=sum_j||v_j||^2. For L1 with "
        "scalar key gain gamma and eps_norm=0, rotational invariance gives E[v_j v_j^T]=gamma^2(I-P_q), "
        "so independence of the K keys evaluates the decomposition to "
        "E[S_q]=(K-1)(d-1)gamma^2; also ||v_j||^2<=d gamma^2 pointwise, hence S_q<=K d gamma^2. "
        "Lean proves the exact decomposition and bound; `gaussian_rms_direction_moment` proves the Gaussian "
        "matrix moment from the explicit product law. The displayed projected moment follows by contracting that "
        "matrix identity with the fixed projection I-P_q. " + _LAW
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
        "E[k k^T/(||k||^2/d)]=I_d before applying the gain. This is the missing L1 rotational-invariance "
        "bridge: the proof uses the already-proved sign/permutation symmetry of Mathlib's product Gaussian, "
        "the pointwise RMS trace off the Gaussian-null origin, and no assumed moment conclusion. " + _LAW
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

ATTENTION_QUERY_PROBABILITY_ASSEMBLY = Claim(
    name="attention_query_probability_assembly",
    used_by="P0.3 A4 reverse-Markov, radius-Markov, and conditional-small-ball assembly",
    statement=(
        "If a spread event has probability at least beta, the bad-radius event has probability at most eta, "
        "and the conditional Gaussian small-ball contributes the factor c=(1-theta)^2/3 on their difference, "
        "then the resulting product-space event has probability at least c*(beta-eta). This is the union-bound "
        "arithmetic in A4. Substituting beta=(K-1)(d-1)/(2Kd-(K-1)(d-1)) and eta=s^2/R^2 gives pi_q from "
        "`attention_query_constants_positive`; positivity still requires eta<beta. Lean proves the assembly for "
        "arbitrary nonnegative masses, while `conditional_gaussian_matrix_small_ball` supplies c on the explicit "
        "product space. " + _LAW
    ),
    terms=(),
    lean_identity="""
∀ (spread bad good joint beta eta c : ℝ),
  beta ≤ spread → bad ≤ eta → good ≥ spread - bad → joint ≥ c * good →
  0 ≤ c → joint ≥ c * (beta - eta)
""",
)

ATTENTION_REVERSE_MARKOV = Claim(
    name="attention_reverse_markov",
    used_by="P0.3 key-spread events in the W_q/W_k attention backward bounds",
    statement=(
        "For a finite probability mass, if 0<=X<=M, E[X]>=mu>0, and 0<=alpha<1, then "
        "P(X>=alpha*mu)>=(1-alpha)*mu/(M-alpha*mu), provided M>alpha*mu. "
        "This is the bounded-variable reverse-Markov step needed for A4/A5; it does not by itself establish "
        "the Gaussian key-spread moment. " + _LAW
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
        "P(S>=alpha*mu and rho2<=R^2)>=(1-alpha)*mu/(M-alpha*mu)-s^2/R^2. "
        "For the explicit L1 product Gaussian law, `gaussian_rms_direction_moment` and independence give "
        "mu=(K-1)(d-1)gamma^2, the deterministic spread bound gives M=K*d*gamma^2, and the Gaussian "
        "query coordinates give E[rho2]=s^2. At alpha=1/2 this is exactly "
        "beta_q-s^2/R^2, beta_q=(K-1)(d-1)/(2Kd-(K-1)(d-1)). This theorem proves the "
        "reverse-Markov/Markov event step; the three displayed moments are the already proved consequences "
        "of the explicit product law, not small-ball assumptions. " + _LAW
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

ATTENTION_QUERY_CONSTANTS_POSITIVE = Claim(
    name="attention_query_constants_positive",
    used_by="P0.3 A4 explicit W_q threshold and probability constants",
    statement=(
        "Put beta_q=(K-1)(d-1)/(2Kd-(K-1)(d-1)), m=exp(-2B)/K, "
        "T_q=theta*f^2*sigma^2*m^2*g_lo^4*(K-1)(d-1)/(2R^2), and "
        "pi_q=(1-theta)^2/3*(beta_q-s^2/R^2). For d>=2, K>=2, positive f, sigma, g_lo, "
        "R, and 0<theta<1, T_q>0; pi_q>0 requires the explicit and necessary Markov-route condition "
        "s^2/R^2<beta_q. Thus the requested positivity for every free R>0 is false for the suggested "
        "union-bound formula. The remaining law-to-event W_q inequality is not claimed by this algebraic lemma. "
        + _LAW
    ),
    terms=(),
    lean_identity="""
∀ (d K : ℕ) (B f sigma glo s theta R : ℝ), 2 ≤ d → 2 ≤ K →
  0 < f → 0 < sigma → 0 < glo → 0 < R → 0 < theta → theta < 1 →
  s ^ 2 / R ^ 2 < ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ) /
    (2 * K * d - ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ)) →
  0 < theta * f ^ 2 * sigma ^ 2 * (Real.exp (-2 * B) / K) ^ 2 * glo ^ 4 *
      ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ) / (2 * R ^ 2) ∧
  0 < (1 - theta) ^ 2 / 3 *
      (((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ) /
        (2 * K * d - ((K - 1 : ℕ) : ℝ) * ((d - 1 : ℕ) : ℝ)) - s ^ 2 / R ^ 2)
""",
)

ATTENTION_QUERY_FINAL_SMALL_BALL = Claim(
    name="attention_query_final_small_ball",
    used_by="P0.3 A4 final explicit-product W_q small-ball assembly",
    statement=(
        "Let the first factor carry the Gaussian q and K keys from `attention_init_law`, and let the second "
        "factor carry the independent standard Gaussian contrast a/sigma.  Write M(q,k) for the matrix of the "
        "executed score backward, contraction backward, and scalar-gain epsilon-zero query RMS VJP.  On the "
        "spread-and-radius event E, the preceding trace and spread lemmas give ||M||_F^2 >= L_q, where "
        "L_q=f^2*sigma^2*(exp(-2B)/K)^2*g_lo^4*(K-1)*(d-1)/(2R^2), and reverse Markov plus Markov give "
        "P(E)>=beta_q-s^2/R^2, beta_q=(K-1)(d-1)/(2Kd-(K-1)(d-1)).  The theorem below performs the remaining "
        "product-space integration: for 0<theta<1, P(||delta^q||^2>=T_q)>=pi_q, with "
        "T_q=theta*L_q and pi_q=(1-theta)^2/3*(beta_q-s^2/R^2)>0.  Its hypotheses are precisely the measurable "
        "event and matrix inequalities supplied by those earlier ingredients, rather than the conclusion. "
        "Thus this is the final A4 assembly on the explicit independent (q,k) x a product; the identification of "
        "the first factor with finite product Gaussians and M with the executed ops is the proved preceding chain. "
        + _LAW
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

ATTENTION_KEY_CONSTANTS_POSITIVE = Claim(
    name="attention_key_constants_positive",
    used_by="P0.3 A5 explicit W_k threshold and probability constants",
    statement=(
        "Put beta_k=(d-1)/(d+1), m=exp(-2B)/K, "
        "T_k=theta*f^2*sigma^2*m^2*(1-1/K)*g_lo^4*K*(d-1)/(2R^2), and "
        "pi_k=(1-theta)^2/3*(beta_k-K*s^2/R^2). For d>=2, K>=2 and positive f, sigma, "
        "g_lo, R with 0<theta<1, T_k>0; pi_k>0 requires K*s^2/R^2<beta_k because the "
        "suggested union bound uses Markov on the maximum of K key radii. The Gaussian angle-spread, "
        "`(C^2)_jj` and executed W_k inequality remain open and are not claimed by this algebraic lemma. "
        + _LAW
    ),
    terms=(),
    lean_identity="""
∀ (d K : ℕ) (B f sigma glo s theta R : ℝ), 2 ≤ d → 2 ≤ K →
  0 < f → 0 < sigma → 0 < glo → 0 < R → 0 < theta → theta < 1 →
  K * s ^ 2 / R ^ 2 < ((d - 1 : ℕ) : ℝ) / (d + 1) →
  0 < theta * f ^ 2 * sigma ^ 2 * (Real.exp (-2 * B) / K) ^ 2 *
      (1 - 1 / (K : ℝ)) * glo ^ 4 * K * ((d - 1 : ℕ) : ℝ) / (2 * R ^ 2) ∧
  0 < (1 - theta) ^ 2 / 3 *
      (((d - 1 : ℕ) : ℝ) / (d + 1) - K * s ^ 2 / R ^ 2)
""",
)

CLAIMS = (ATTENTION_VALUE_BACKWARD_ENERGY, ATTENTION_SINGLE_KEY_ZERO, ATTENTION_ONE_DIM_NORM_VJP_ZERO,
          ATTENTION_NONUNIFORM_GAIN_PROJECTION_COUNTEREXAMPLE,
          ATTENTION_SCALAR_GAIN_NORM_VJP,
          GAUSSIAN_MATRIX_FOURTH, GAUSSIAN_NORM_MOMENTS, PALEY_ZYGMUND_FINITE, PALEY_ZYGMUND,
          GAUSSIAN_NORM_SMALL_BALL, GAUSSIAN_MATRIX_SMALL_BALL,
          CONDITIONAL_GAUSSIAN_MATRIX_SMALL_BALL, ATTENTION_SCORE_BOUND,
          ATTENTION_QUERY_CONDITIONAL_TRACE, ATTENTION_QUERY_SPREAD,
          GAUSSIAN_RMS_DIRECTION_MOMENT,
          ATTENTION_QUERY_PROBABILITY_ASSEMBLY, ATTENTION_REVERSE_MARKOV,
          ATTENTION_SPREAD_RADIUS_EVENT, ATTENTION_QUERY_CONSTANTS_POSITIVE, ATTENTION_QUERY_FINAL_SMALL_BALL,
          ATTENTION_KEY_CONSTANTS_POSITIVE)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
