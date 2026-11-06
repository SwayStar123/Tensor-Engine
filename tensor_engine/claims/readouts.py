"""Readout claims (`Proofs/Readouts/`): the aligned-update exponent at a readout, Adam's eps damping on the executed
update, and research lemmas toward p20's random-readout composition; no rule or assumption cites them yet."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Readouts"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Readouts.AlignedUpdate",
                                 "TensorEngine.Proofs.Readouts.AlignedAsymptotics",
                                 "TensorEngine.Proofs.Readouts.GaussianAlignment",
                                 "TensorEngine.Proofs.Readouts.CompositionLaw",
                                 "TensorEngine.Proofs.Readouts.Transfer",
                                 "TensorEngine.Proofs.Readouts.Certificate",
                                 "TensorEngine.Proofs.Readouts.GeometricChaining")
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")
EXTRA_THEOREMS: tuple[str, ...] = ()

ALIGNED_READOUT_EXPONENT = Claim(
    name="aligned_readout_exponent",
    used_by="research justification for the alignment assumption behind the d^-1/2 readout multiplier; no engine computation reads it",
    statement=("A reader update d^-a v changes the readout d^-1/2 (w + d^-a v)^T x by exactly d^(1/2-a) Q_d, Q_d = "
               "(1/d) v^T x the empirical alignment. Assuming Q_d tight, the change vanishes in probability for "
               "a > 1/2. Assuming Q_d converges in law to M with P(M != 0) > 0, it is not tight for a < 1/2, and "
               "diverges if |M| >= c > 0 almost surely. So a = 1/2 (effective weight change d^-1) is the only "
               "order-one exponent under tight alignment with a nonzero limit; the alignment law is an assumption. "
               "It is satisfiable: for v = x with i.i.d. standard Gaussian coordinates, Q_d = mean(x_i^2) is "
               "tight and converges in law to M = 1 (strong law)."),
    terms=(),
    lean_identity="""
(∀ {d : ℕ}, 1 ≤ d → ∀ (a : ℝ) (v x : Fin d → ℝ),
    (d : ℝ)⁻¹ ^ (1 / 2 : ℝ) * ∑ i, ((d : ℝ) ^ (-a) * v i) * x i =
      (d : ℝ) ^ (1 / 2 - a) * Readouts.Q d v x) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (Q : ℕ → Ω → ℝ), Readouts.BoundedInProb μ Q → ∀ a : ℝ, 1 / 2 < a →
      TendstoInMeasure μ (fun (d : ℕ) ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω) atTop (fun _ => 0)) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (M : Ω → ℝ) (hM : Measurable M)
    (hlaw : Tendsto (fun d => ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) (Q d)) atTop
      (𝓝 (ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) M)))
    (hM0 : 0 < μ {ω | M ω ≠ 0}) (a : ℝ), a < 1 / 2 →
      ¬ Readouts.BoundedInProb μ (fun (d : ℕ) ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω)) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (Q : ℕ → Ω → ℝ) (hQ : ∀ d, Measurable (Q d)) (M : Ω → ℝ) (hM : Measurable M)
    (hlaw : Tendsto (fun d => ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) (Q d)) atTop
      (𝓝 (ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) M)))
    (c : ℝ) (hc : 0 < c) (hMc : ∀ᵐ ω ∂μ, c ≤ |M ω|) (a : ℝ), a < 1 / 2 → ∀ A : ℝ,
      Tendsto (fun (d : ℕ) => μ {ω | A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|}) atTop (𝓝 1)) ∧
  ((∀ d, Measurable fun ω : ℕ → ℝ => Readouts.Q d (fun i => ω i) (fun i => ω i)) ∧
    Readouts.BoundedInProb (Measure.infinitePi fun _ : ℕ => ProbabilityTheory.gaussianReal 0 1)
      (fun d ω => Readouts.Q d (fun i => ω i) (fun i => ω i)) ∧
    Tendsto (fun d => ProbabilityMeasure.map
        (⟨Measure.infinitePi fun _ : ℕ => ProbabilityTheory.gaussianReal 0 1, inferInstance⟩ :
          ProbabilityMeasure (ℕ → ℝ)) fun ω => Readouts.Q d (fun i => ω i) (fun i => ω i)) atTop
      (𝓝 (ProbabilityMeasure.map
        (⟨Measure.infinitePi fun _ : ℕ => ProbabilityTheory.gaussianReal 0 1, inferInstance⟩ :
          ProbabilityMeasure (ℕ → ℝ)) fun _ => (1 : ℝ))))
""",
)

ADAM_DAMPING_EXECUTED = Claim(
    name="adam_damping_executed",
    used_by="calculus.Elementwise.eps (eps tracks the gradient), cf. `adam_damping`",
    statement=("On the executed Adam update (`Ops.adamUpdate`, `calculus.Elementwise.execute`), scaling every "
               "gradient by c > 0 is dividing eps by c; scaling lr and eps with c scales the step exactly; with "
               "eps fixed the update on gradients c g is (c / eps) m up to (c / eps)^2 |m| sqrt v, m and v the "
               "bias-corrected moments of g (informative when c sqrt v < eps: small gradients make Adam "
               "momentum SGD with lr / eps)."),
    terms=(),
    lean_identity="""
(∀ (b1 b2 eps c : ℝ), 0 < c → ∀ (a : ℕ → ℝ) (t : ℕ),
    Ops.adamUpdate b1 b2 eps (fun k => c * a k) t = Ops.adamUpdate b1 b2 (eps / c) a t) ∧
  (∀ (b1 b2 epsBar etaBar c : ℝ), 0 < c → ∀ (a : ℕ → ℝ) (t : ℕ),
    (etaBar * c) * Ops.adamUpdate b1 b2 (epsBar * c) (fun k => c * a k) t =
      c * (etaBar * Ops.adamUpdate b1 b2 epsBar a t)) ∧
  (∀ (b1 b2 eps c : ℝ), 0 < eps → 0 < c → ∀ (a : ℕ → ℝ) (t : ℕ),
    |Ops.adamUpdate b1 b2 eps (fun k => c * a k) t - (c / eps) * ∑ k : Fin t, Ops.emaWeights b1 t k * a (k + 1)| ≤
      (c ^ 2 / eps ^ 2) * |∑ k : Fin t, Ops.emaWeights b1 t k * a (k + 1)| *
        Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2))
""",
)

READOUT_TRANSFER_LEMMAS = Claim(
    name="readout_transfer_lemmas",
    used_by=("no rule yet: lemmas a stated readout-feedback assumption for stream-computed scalars "
             "(hyper_residual mixing, route scores) would cite"),
    statement=("Research lemmas toward p20 Theorem 3.1 and Theorem 7.1. In-law composition (p20 (3.3)): if the "
               "causal stage fields and initial field are a continuous function of a fluctuation converging in law "
               "and a part converging in probability to a constant, both in separable seminormed groups (e.g. "
               "fields on a compact domain, uniform norm), every causal execution converges in law; the "
               "drift/remainder limit must be deterministic (a constant), so random drifts are not covered. If "
               "bounded-Lipschitz tests separate two laws by at most d and both have p-th moment at most C "
               "(p > 1), their means differ by at most M d + 2 C M^(1-p) (the clipping step of (7.5)). "
               "A uniform objective error eps over all of H moves an eps'-approximate minimiser to a "
               "(2 eps + eps')-approximate one ((7.6)). Scalar causal "
               "stages (`causalRun`, which is `causalExecution` over a one-point hyperparameter space) with "
               "per-stage errors alpha_k uniform over all of R^R and Lipschitz constants L_k have sum error at "
               "most sum_k alpha_k prod_(j>k) (1 + L_j). NOT proved: (3.5)/(3.6), drift fields on a non-compact "
               "domain, and Theorem 7.1's (7.1), (7.2), (7.4)."),
    terms=(),
    lean_identity="""
(∀ {Ω Ω' E E' H V : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {μ : Measure Ω} {μ' : Measure Ω'}
    [IsProbabilityMeasure μ] [IsProbabilityMeasure μ'] [SeminormedAddCommGroup E] [SecondCountableTopology E]
    [MeasurableSpace E] [BorelSpace E] [SeminormedAddCommGroup E'] [SecondCountableTopology E']
    [MeasurableSpace E'] [BorelSpace E'] [TopologicalSpace H] [TopologicalSpace V] [LocallyCompactSpace H]
    [LocallyCompactSpace V] [MeasurableSpace C(H, V)] [BorelSpace C(H, V)]
    (stages : E × E' → (ℕ → C(H × V, V)) × C(H, V)), Continuous stages →
    ∀ (F : ℕ → Ω → E) (Fl : Ω' → E) (B : ℕ → Ω → E') (b : E'),
      TendstoInDistribution F atTop Fl (fun _ ↦ μ) μ' → TendstoInMeasure μ B atTop (fun _ ↦ b) →
      (∀ n, AEMeasurable (B n) μ) → ∀ r : ℕ,
      TendstoInDistribution
        (fun n ω ↦ Readouts.causalExecution (stages (F n ω, B n ω)).1 (stages (F n ω, B n ω)).2 r) atTop
        (fun ω ↦ Readouts.causalExecution (stages (Fl ω, b)).1 (stages (Fl ω, b)).2 r) (fun _ ↦ μ) μ') ∧
  (∀ {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω']
    (μ : Measure Ω) (ν : Measure Ω') [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (X : Ω → ℝ) (Y : Ω' → ℝ) (hX : Measurable X) (hY : Measurable Y) (p C δ M : ℝ) (hp : 1 < p)
    (hM : 1 ≤ M) (hXp : Integrable (fun ω => |X ω| ^ p) μ) (hYp : Integrable (fun ω => |Y ω| ^ p) ν)
    (hXC : ∫ ω, |X ω| ^ p ∂μ ≤ C) (hYC : ∫ ω, |Y ω| ^ p ∂ν ≤ C)
    (hbl : ∀ f : ℝ → ℝ, (∀ x, |f x| ≤ 1) → LipschitzWith 1 f →
      |∫ ω, f (X ω) ∂μ - ∫ ω, f (Y ω) ∂ν| ≤ δ),
    |∫ ω, X ω ∂μ - ∫ ω, Y ω ∂ν| ≤ M * δ + 2 * C * M ^ (1 - p)) ∧
  (∀ {H : Type*} [Nonempty H] (md m : H → ℝ) (eps eps' : ℝ) (hstar hd : H)
    (hunif : ∀ h, |md h - m h| ≤ eps) (hmin : ∀ h, m hstar ≤ m h)
    (happrox : md hd ≤ sInf (Set.range md) + eps'),
    m hd - m hstar ≤ 2 * eps + eps') ∧
  (∀ {R : ℕ} (T T' : Fin R → (Fin R → ℝ) → ℝ) (L α : Fin R → ℝ) (hL : ∀ r, 0 ≤ L r)
    (hlip : ∀ r (z w : Fin R → ℝ),
      |T r z - T r w| ≤ L r * ∑ j ∈ Finset.univ.filter (· < r), |z j - w j|)
    (happrox : ∀ r z, |T' r z - T r z| ≤ α r),
    ∑ r, |Readouts.causalRun T' r - Readouts.causalRun T r| ≤
      ∑ k, α k * ∏ j ∈ Finset.univ.filter (k < ·), (1 + L j)) ∧
  (∀ {R : ℕ} (T : Fin R → C(Fin R → ℝ, ℝ)),
    Readouts.causalRun (fun r => T r) =
      Readouts.causalExecution (Readouts.scalarStage T) (ContinuousMap.const Unit 0) R ())
""",
)

GAUSSIAN_READOUT_LEMMAS = Claim(
    name="gaussian_readout_lemmas",
    used_by="no rule yet: steps toward p20 Lemma 4.2 (a Gaussian limit of a width-d random readout field)",
    statement=("p20 Lemma 4.1 (qualitative part) and steps toward Lemma 4.2. On a compact metric space, pointwise "
               "limits in probability plus Lipschitz constants with q-th moment at most L^q (q >= 1) give an L-Lipschitz "
               "limit and uniform convergence in probability. A conditionally centred Gaussian vector whose "
               "conditional covariance converges in probability entrywise has the Gaussian limiting "
               "characteristic function. E max of N nonnegative variables is at most N^(1/q) times their "
               "largest L^q norm. Interpolations with geometric steps A r^j converging to f are within "
               "A r^(J+1) / (1 - r) of f at level J. NOT proved: the interpolation operators, the edge-counting "
               "estimate, the identification of the limiting field (Lemma 4.2) and Corollary 4.3."),
    terms=(),
    lean_identity="""
(∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {X : Type*} [MetricSpace X] [CompactSpace X]
    (B : ℕ → Ω → X → ℝ) (b : X → ℝ) (K : ℕ → Ω → ℝ) (L q : ℝ) (hq : 1 ≤ q) (hL : 0 ≤ L)
    (hK0 : ∀ d ω, 0 ≤ K d ω) (hKi : ∀ d, Integrable (fun ω => K d ω ^ q) μ)
    (hKq : ∀ d, ∫ ω, K d ω ^ q ∂μ ≤ L ^ q)
    (hlip : ∀ d ω x y, |B d ω x - B d ω y| ≤ K d ω * dist x y)
    (hpt : ∀ x, TendstoInMeasure μ (fun d ω => B d ω x) atTop (fun _ => b x)),
    (∀ x y, |b x - b y| ≤ L * dist x y) ∧
      ∀ η > 0, Tendsto (fun d => μ {ω | ∃ x, η < |B d ω x - b x|}) atTop (𝓝 0)) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {k : ℕ} (𝓑 : ℕ → MeasurableSpace Ω)
    (h𝓑 : ∀ d, 𝓑 d ≤ ‹MeasurableSpace Ω›) (Y : ℕ → Ω → Fin k → ℝ)
    (Kd : ℕ → Ω → Fin k → Fin k → ℝ) (K : Fin k → Fin k → ℝ)
    (hKd : ∀ d i j, Measurable fun ω => Kd d ω i j)
    (hcond : ∀ d (t : Fin k → ℝ),
      μ[fun ω => Complex.exp (Complex.I * ∑ i, t i * Y d ω i) | 𝓑 d] =ᵐ[μ]
        fun ω => Complex.exp (-(∑ i, ∑ j, t i * Kd d ω i j * t j : ℝ) / 2))
    (hK : ∀ i j, TendstoInMeasure μ (fun d ω => Kd d ω i j) atTop (fun _ => K i j))
    (t : Fin k → ℝ),
    Tendsto (fun d => ∫ ω, Complex.exp (Complex.I * ∑ i, t i * Y d ω i) ∂μ) atTop
      (𝓝 (Complex.exp (-(∑ i, ∑ j, t i * K i j * t j : ℝ) / 2)))) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (Z : ι → Ω → ℝ)
    (q A : ℝ) (hq : 1 ≤ q) (hZm : ∀ i, Measurable (Z i)) (hZ0 : ∀ i ω, 0 ≤ Z i ω)
    (hZi : ∀ i, Integrable (fun ω => Z i ω ^ q) μ) (hA : ∀ i ∈ S, ∫ ω, Z i ω ^ q ∂μ ≤ A ^ q)
    (hA0 : 0 ≤ A),
    ∫ ω, S.sup' hS (fun i => Z i ω) ∂μ ≤ (S.card : ℝ) ^ (1 / q) * A) ∧
  (∀ {X : Type*} [PseudoMetricSpace X] (I : ℕ → X) (f : X) (A r : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1)
    (hstep : ∀ j, dist (I j) (I (j + 1)) ≤ A * r ^ (j + 1))
    (hlim : Tendsto I atTop (𝓝 f)) (J : ℕ),
    dist f (I J) ≤ A * r ^ (J + 1) / (1 - r))
""",
)

CLAIMS = (ALIGNED_READOUT_EXPONENT, ADAM_DAMPING_EXECUTED, READOUT_TRANSFER_LEMMAS, GAUSSIAN_READOUT_LEMMAS)

__all__ = claim_exports(globals())
