"""Readout claims (`Proofs/Readouts/`): the aligned-update exponent at a readout, Adam's eps damping on the executed
update, and the transfer lemmas a readout-feedback assumption would cite."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Readouts"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Readouts.AlignedUpdate",
                                 "TensorEngine.Proofs.Readouts.AlignedAsymptotics",
                                 "TensorEngine.Proofs.Readouts.CompositionProb",
                                 "TensorEngine.Proofs.Readouts.Transfer",
                                 "TensorEngine.Proofs.Readouts.Certificate",
                                 "TensorEngine.Proofs.Readouts.GaussianField")
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")
# each instantiates its theorems' hypotheses (constant alignment on a point mass; a constant objective; zero stage maps)
EXTRA_THEOREMS: tuple[str, ...] = (
    "Readouts.aligned_witness", "Readouts.aligned_vanishes_witness", "Readouts.aligned_not_tight_witness",
    "Readouts.aligned_diverges_witness", "Readouts.causalExecution_constant_witness",
    "Readouts.mean_diff_hypotheses_witness", "Readouts.approximate_minimizer_hypotheses_witness",
    "Readouts.causalRun_hypotheses_witness")

ALIGNED_READOUT_EXPONENT = Claim(
    name="aligned_readout_exponent",
    used_by="rules.update_gains ('aligned': gain fan_in) at a readout, cf. `aligned_update_action`",
    statement=("A reader update d^-a v changes the readout d^-1/2 (w + d^-a v)^T x by exactly d^(1/2-a) Q_d, Q_d = "
               "(1/d) v^T x the empirical alignment. Assuming Q_d tight, the change vanishes in probability for "
               "a > 1/2. Assuming Q_d converges in law to M with P(M != 0) > 0, it is not tight for a < 1/2, and "
               "diverges if |M| >= c > 0 almost surely. So a = 1/2 (effective weight change d^-1) is the only "
               "order-one exponent under tight alignment with a nonzero limit; the alignment law is an assumption."),
    terms=(),
    lean_identity="""
(∀ {d : ℕ}, 1 ≤ d → ∀ (a : ℝ) (v x : Fin d → ℝ),
    (d : ℝ)⁻¹ ^ (1 / 2 : ℝ) * ∑ i, ((d : ℝ) ^ (-a) * v i) * x i =
      (d : ℝ) ^ (1 / 2 - a) * Readouts.Q d v x) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    (Q : ℕ → Ω → ℝ), (∀ d, Measurable (Q d)) → Readouts.BoundedInProb μ Q → ∀ a : ℝ, 1 / 2 < a →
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
      Tendsto (fun (d : ℕ) => μ {ω | A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|}) atTop (𝓝 1))
""",
)

ADAM_DAMPING_EXECUTED = Claim(
    name="adam_damping_executed",
    used_by="calculus.Elementwise.eps (eps tracks the gradient), cf. `adam_damping`",
    statement=("On the executed Adam update (`Ops.adamUpdate`, `calculus.Elementwise.execute`), scaling every "
               "gradient by c > 0 is dividing eps by c; scaling lr and eps with c scales the step exactly; with "
               "eps fixed the damped ratio m / (sqrt v + eps / c) is (c / eps) m up to (c^2 / eps^2) |m| sqrt v "
               "(m, v the bias-corrected moments). So eps must scale with the gradient for a scale-free step."),
    terms=(),
    lean_identity="""
(∀ (b1 b2 eps c : ℝ), 0 < c → ∀ (a : ℕ → ℝ) (t : ℕ),
    Ops.adamUpdate b1 b2 eps (fun k => c * a k) t = Ops.adamUpdate b1 b2 (eps / c) a t) ∧
  (∀ (b1 b2 epsBar etaBar c : ℝ), 0 < c → ∀ (a : ℕ → ℝ) (t : ℕ),
    (etaBar * c) * Ops.adamUpdate b1 b2 (epsBar * c) (fun k => c * a k) t =
      c * (etaBar * Ops.adamUpdate b1 b2 epsBar a t)) ∧
  (∀ {m v eps c : ℝ}, 0 ≤ v → 0 < eps → 0 < c →
    |m / (Real.sqrt v + eps / c) - (c / eps) * m| ≤ (c ^ 2 / eps ^ 2) * |m| * Real.sqrt v)
""",
)

READOUT_TRANSFER = Claim(
    name="readout_transfer",
    used_by=("no rule yet: the lemmas a stated readout-feedback assumption for stream-computed scalars "
             "(hyper_residual mixing, route scores) would cite"),
    statement=("Deterministic and in-probability transfer lemmas. Causal substitution of readout fields "
               "(`causalExecution`) preserves convergence in probability, for random fields converging locally "
               "uniformly on locally compact domains. If bounded-Lipschitz tests separate two laws by at most d "
               "and both have p-th moment at most C (p > 1), their means differ by at most M d + 2 C M^(1-p). "
               "A uniform objective error eps moves an eps'-approximate minimiser to a (2 eps + eps')-approximate "
               "one. Scalar causal stages with per-stage error alpha_k and Lipschitz L_k propagate to a sum "
               "error at most sum_k alpha_k prod_(j>k) (1 + L_j). NOT proved: the in-law composition with a "
               "functional Gaussian fluctuation limit (the limiting field's construction) and the training closure."),
    terms=(),
    lean_identity="""
(∀ {Ω H V : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [TopologicalSpace H] [TopologicalSpace V]
    [LocallyCompactSpace H] [LocallyCompactSpace V] [TopologicalSpace.PseudoMetrizableSpace C(H × V, V)]
    [TopologicalSpace.PseudoMetrizableSpace C(H, V)] [IsFiniteMeasure μ],
    letI : PseudoMetricSpace C(H × V, V) := TopologicalSpace.pseudoMetrizableSpacePseudoMetric C(H × V, V)
    letI : PseudoMetricSpace C(H, V) := TopologicalSpace.pseudoMetrizableSpacePseudoMetric C(H, V)
    ∀ (T : ℕ → Ω → ℕ → C(H × V, V)) (Tl : Ω → ℕ → C(H × V, V))
      (Z₀ : ℕ → Ω → C(H, V)) (Zl : Ω → C(H, V))
      (hTm : ∀ r n, AEStronglyMeasurable (fun ω ↦ T n ω r) μ)
      (hZ₀m : ∀ n, AEStronglyMeasurable (Z₀ n) μ)
      (hp : ∀ r, TendstoInMeasure μ (fun n ω ↦ T n ω r) atTop (fun ω ↦ Tl ω r))
      (hZ₀ : TendstoInMeasure μ Z₀ atTop Zl) (r : ℕ),
      TendstoInMeasure μ (fun n ω ↦ Readouts.causalExecution (T n ω) (Z₀ n ω) r) atTop
        (fun ω ↦ Readouts.causalExecution (Tl ω) (Zl ω) r)) ∧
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
      ∑ k, α k * ∏ j ∈ Finset.univ.filter (k < ·), (1 + L j))
""",
)

READOUT_CERTIFICATE_STEPS = Claim(
    name="readout_certificate_steps",
    used_by="no rule yet: the steps a limiting-Gaussian-field readout assumption would cite, with `readout_transfer`",
    statement=("Steps toward a Gaussian limit of a width-d random readout field. On a compact metric space, pointwise "
               "limits in probability plus Lipschitz constants with q-th moment at most L^q (q >= 1) give an "
               "L-Lipschitz limit and uniform convergence in probability. A conditionally centred Gaussian vector "
               "whose conditional covariance converges in probability entrywise has the Gaussian limiting "
               "characteristic function; Gaussian characteristic functions converge when their quadratic forms do. "
               "E max of N nonnegative variables is at most N^(1/q) times their largest L^q norm. Interpolations "
               "with summable steps D_j converging to f satisfy dist(f, I_J) <= sum_n D_(J+1+n), geometric A r^j "
               "giving A r^(J+1) / (1 - r). NOT proved: the construction of the interpolation operators, the "
               "edge-counting estimate and the identification of the limiting field."),
    terms=(),
    lean_identity="""
(∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {X : Type*} [MetricSpace X] [CompactSpace X]
    (B : ℕ → Ω → X → ℝ) (b : X → ℝ) (K : ℕ → Ω → ℝ) (L q : ℝ) (hq : 1 ≤ q) (hL : 0 ≤ L)
    (hBm : ∀ d x, Measurable fun ω => B d ω x) (hKm : ∀ d, Measurable (K d))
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
    (hY : ∀ d, Measurable (Y d)) (hKd : ∀ d i j, Measurable fun ω => Kd d ω i j)
    (hcond : ∀ d (t : Fin k → ℝ),
      μ[fun ω => Complex.exp (Complex.I * ∑ i, t i * Y d ω i) | 𝓑 d] =ᵐ[μ]
        fun ω => Complex.exp (-(∑ i, ∑ j, t i * Kd d ω i j * t j : ℝ) / 2))
    (hK : ∀ i j, TendstoInMeasure μ (fun d ω => Kd d ω i j) atTop (fun _ => K i j))
    (hKd_psd : ∀ d ω (u : Fin k → ℝ), 0 ≤ ∑ i, ∑ j, u i * Kd d ω i j * u j) (t : Fin k → ℝ),
    Tendsto (fun d => ∫ ω, Complex.exp (Complex.I * ∑ i, t i * Y d ω i) ∂μ) atTop
      (𝓝 (Complex.exp (-(∑ i, ∑ j, t i * K i j * t j : ℝ) / 2)))) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {ι : Type*} (S : Finset ι) (hS : S.Nonempty) (Z : ι → Ω → ℝ)
    (q A : ℝ) (hq : 1 ≤ q) (hZm : ∀ i, Measurable (Z i)) (hZ0 : ∀ i ω, 0 ≤ Z i ω)
    (hZi : ∀ i, Integrable (fun ω => Z i ω ^ q) μ) (hA : ∀ i ∈ S, ∫ ω, Z i ω ^ q ∂μ ≤ A ^ q)
    (hA0 : 0 ≤ A),
    ∫ ω, S.sup' hS (fun i => Z i ω) ∂μ ≤ (S.card : ℝ) ^ (1 / q) * A) ∧
  (∀ {T : Type*} (Q : ℕ → T → ℝ) (Qlim : T → ℝ) (φ : ℕ → T → ℂ)
    (hφ : ∀ n t, φ n t = Complex.exp (-(Q n t : ℂ) / 2))
    (hQ : ∀ t, Tendsto (fun n ↦ Q n t) atTop (𝓝 (Qlim t))),
    ∀ t, Tendsto (fun n ↦ φ n t) atTop (𝓝 (Complex.exp (-(Qlim t : ℂ) / 2)))) ∧
  (∀ {X : Type*} [PseudoMetricSpace X] (I : ℕ → X) (f : X) (D : ℕ → ℝ)
    (hstep : ∀ j, dist (I j) (I (j + 1)) ≤ D (j + 1))
    (hsum : Summable D) (hlim : Tendsto I atTop (𝓝 f)) (J : ℕ),
    dist f (I J) ≤ ∑' n : ℕ, D (J + 1 + n)) ∧
  (∀ {X : Type*} [PseudoMetricSpace X] (I : ℕ → X) (f : X) (A r : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1)
    (hstep : ∀ j, dist (I j) (I (j + 1)) ≤ A * r ^ (j + 1))
    (hlim : Tendsto I atTop (𝓝 f)) (J : ℕ),
    dist f (I J) ≤ A * r ^ (J + 1) / (1 - r))
""",
)

CLAIMS = (ALIGNED_READOUT_EXPONENT, ADAM_DAMPING_EXECUTED, READOUT_TRANSFER, READOUT_CERTIFICATE_STEPS)

__all__ = claim_exports(globals())
