"""Algebraic certificates for post-filter clock claims."""
from __future__ import annotations

from .core import F, Claim, claim_exports

AREA = "PostFilter"
LEAN_IMPORTS = ("Mathlib.Basic.Real.Sign", "Mathlib.Probability.Distributions.Gaussian.Real",
                "TensorEngine.Ops.Updates", "TensorEngine.OpsReal.Gelu")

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
    used_by="`Orthogonal.response_claims`: `Ops.orthogonalise` is degree 0 with eps co-scaled, the hypothesis of "
            "`post_filter_degree_zero_scaling`; no rule computes from it",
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
    used_by=("`Orthogonal.centring_claims`: a negation-invariant law of the filtered gradient (e.g. any centred "
             "Gaussian) gives the executed Muon direction mean zero, the fixed-memory offset's exact zero"),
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
    used_by=("`Orthogonal.response_claims`: the integral inequality behind j > 0 in "
             "`post_filter_muon_isotropic_susceptibility`; no rule computes from it"),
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
    used_by=("not yet consumed by the engine; the identification tr J = E<G, orthogonalise(G)>/v for the trace of "
             "Muon's susceptibility (tr J) under isotropic noise (docs/research/adam_sde_theorem.md, Muon section 3; "
             "J = jI itself is `post_filter_muon_isotropic_susceptibility`), whence tr J > 0"),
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

DEGREE_ZERO_SCALING = Claim(
    name="post_filter_degree_zero_scaling",
    used_by=("cited by `sde.INVARIANT_LINEAR_RESPONSE` (the degree-0 instance of sde_fixed_mean_response and "
             "sde_fixed_integrated_covariance: response exponent mean - noise, covariance exponent 0); no rule "
             "computes from it"),
    statement=("For a map Q of (eps, M) with Q(c eps, c M) = Q(eps, M) for every c > 0 (`post_filter_muon_scale` "
               "for the executed Muon map) and any noise matrices Z, Z' on one space, the mean of Q(s eps, S + s Z) "
               "and every second moment of Q(s eps, S + s Z), Q(s eps, S + s Z') equal those at (eps, S / s + Z): "
               "with eps co-scaled they depend on the signal S and the noise scale s > 0 through S / s only. Pointwise "
               "in the noise: it needs no law, moment or integrability."),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (Q : ℝ → (Fin m → Fin n → ℝ) → Fin m → Fin n → ℝ),
  (∀ (c e : ℝ) (M : Fin m → Fin n → ℝ), 0 < c → Q (c * e) (c • M) = Q e M) →
  ∀ (Ω : Type) [MeasurableSpace Ω] (P : MeasureTheory.Measure Ω) (Z Z' : Ω → Fin m → Fin n → ℝ)
    (S : Fin m → Fin n → ℝ) (s e : ℝ), 0 < s →
    (∀ i j, MeasureTheory.integral P (fun ω => Q (s * e) (S + s • Z ω) i j) =
      MeasureTheory.integral P (fun ω => Q e (s⁻¹ • S + Z ω) i j)) ∧
    ∀ i j k l, MeasureTheory.integral P (fun ω => Q (s * e) (S + s • Z ω) i j * Q (s * e) (S + s • Z' ω) k l) =
      MeasureTheory.integral P (fun ω => Q e (s⁻¹ • S + Z ω) i j * Q e (s⁻¹ • S + Z' ω) k l)
""",
)

INVARIANT_SUSCEPTIBILITY = Claim(
    name="post_filter_invariant_susceptibility",
    used_by=("cited by `sde.INVARIANT_LINEAR_RESPONSE` (the fixed-memory certificate of a readout declaring "
             "`Transform.invariant_response`: J = j I under isotropic Gaussian innovations); no rule computes from it"),
    statement=("For a bounded measurable matrix map Q equivariant under signed row and column permutations, "
               "Q(P M R) = P Q(M) R, and G with iid N(0, v) entries (v ≠ 0): every response "
               "tau -> E Q(G + tau E_kl)_ij is differentiable at 0 with derivative E[Q(G)_ij G_kl] / v (Gaussian "
               "shift), which vanishes unless (i, j) = (k, l) (a sign flip of row k, or of column l) and on the "
               "diagonal equals E<Q(G), G> / (m n v) (permutations): the susceptibility is j I at every finite "
               "size. Its sign is not claimed."),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (v : NNReal) (C : ℝ) (Q : (Fin m → Fin n → ℝ) → Fin m → Fin n → ℝ), v ≠ 0 →
  Measurable Q → (∀ g i j, |Q g i j| ≤ C) →
  (∀ (σ : Equiv.Perm (Fin m)) (τ : Equiv.Perm (Fin n)) (a : Fin m → ℝ) (b : Fin n → ℝ),
    (∀ i, a i = 1 ∨ a i = -1) → (∀ j, b j = 1 ∨ b j = -1) → ∀ g : Fin m → Fin n → ℝ,
    Q (fun i j => a i * b j * g (σ i) (τ j)) = fun i j => a i * b j * Q g (σ i) (τ j)) →
  let μ : MeasureTheory.Measure (Fin m → Fin n → ℝ) :=
    MeasureTheory.Measure.pi fun _ => MeasureTheory.Measure.pi fun _ => ProbabilityTheory.gaussianReal 0 v
  let R : Fin m → Fin n → Fin m → Fin n → ℝ → ℝ := fun i j k l t => MeasureTheory.integral μ fun g =>
    Q (g + t • (Pi.single k (Pi.single l 1) : Fin m → Fin n → ℝ)) i j
  let J : ℝ := MeasureTheory.integral μ (fun g => ∑ i, ∑ j, Q g i j * g i j) / (m * n * v)
  ∀ i j k l, HasDerivAt (R i j k l) (if i = k ∧ j = l then J else 0) 0
""",
)

MUON_EQUIVARIANT = Claim(
    name="post_filter_muon_equivariant",
    used_by=("cited by `newton_schulz` (`OrthogonaliserRules.invariant_response`): the executed Muon map satisfies "
             "the equivariance `post_filter_invariant_susceptibility` assumes; no rule computes from it"),
    statement=("The executed Newton-Schulz orthogonalisation (any step count, eps and shape) commutes with signed "
               "row and column permutations: orthogonalise(P g R) = P orthogonalise(g) R."),
    terms=(),
    lean_identity="""
∀ (m n steps : ℕ) (eps : ℝ) (σ : Equiv.Perm (Fin m)) (τ : Equiv.Perm (Fin n)) (a : Fin m → ℝ) (b : Fin n → ℝ),
  (∀ i, a i = 1 ∨ a i = -1) → (∀ j, b j = 1 ∨ b j = -1) → ∀ g : Fin m → Fin n → ℝ,
  Ops.orthogonalise steps eps (fun i j => a i * b j * g (σ i) (τ j)) =
    fun i j => a i * b j * Ops.orthogonalise steps eps g (σ i) (τ j)
""",
)

MUON_ISOTROPIC_SUSCEPTIBILITY = Claim(
    name="post_filter_muon_isotropic_susceptibility",
    used_by=("cited by `newton_schulz.QUINTIC_INVARIANCE` for the executed Muon map: its susceptibility under isotropic "
             "Gaussian innovations is j I with j > 0; no rule computes from it"),
    statement=("For eps > 0, any step count and G with iid N(0, v) entries (v ≠ 0, m, n ≥ 1): the response "
               "tau -> E orthogonalise(G + tau E_kl)_ij has derivative j at 0 if (i, j) = (k, l) and 0 otherwise, "
               "j = E<G, orthogonalise(G)> / (m n v) > 0."),
    terms=(),
    lean_identity="""
∀ (m n steps : ℕ) (eps : ℝ) (v : NNReal), 0 < eps → v ≠ 0 → 0 < m → 0 < n →
  let μ : MeasureTheory.Measure (Fin m → Fin n → ℝ) :=
    MeasureTheory.Measure.pi fun _ => MeasureTheory.Measure.pi fun _ => ProbabilityTheory.gaussianReal 0 v
  let R : Fin m → Fin n → Fin m → Fin n → ℝ → ℝ := fun i j k l t => MeasureTheory.integral μ fun g =>
    Ops.orthogonalise steps eps (g + t • (Pi.single k (Pi.single l 1) : Fin m → Fin n → ℝ)) i j
  let J : ℝ := MeasureTheory.integral μ (fun g => ∑ i, ∑ j, Ops.orthogonalise steps eps g i j * g i j) / (m * n * v)
  0 < J ∧ ∀ i j k l, HasDerivAt (R i j k l) (if i = k ∧ j = l then J else 0) 0
""",
)

CLAIMS = (FILTER_MOMENTS, JOINT_CLOCK_ALGEBRA, RESPONSE_EXPONENT_ALGEBRA, SIGN_RESPONSE, MUON_ODD, MUON_SCALE,
          MUON_ZERO_MEAN, MUON_DESCENT_MEAN, MUON_SUSCEPTIBILITY_TRACE, DEGREE_ZERO_SCALING, INVARIANT_SUSCEPTIBILITY,
          MUON_EQUIVARIANT, MUON_ISOTROPIC_SUSCEPTIBILITY)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
