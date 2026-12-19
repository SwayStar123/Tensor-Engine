"""Operator-norm event constants, L^r moments of the Gaussian tail, the complement part, energy polynomials and the
swap mean bound of the pseudo-Lipschitz VarDim moment argument (p7c). No rule computes from these claims and no engine
computation consumes them.
"""
from .core import Claim, claim_exports

AREA = "VardimUniform"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.VardimReal.UniformNet",
    "TensorEngine.Proofs.VardimReal.EnergyPoly",
    "TensorEngine.Proofs.VardimReal.SwapGram",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
_USED = "Research infrastructure for the pseudo-Lipschitz VarDim uniform-moment theorem; no rule consumes it"

OPERATOR_NORM_TAIL = Claim(
    name="operator_norm_tail_kstar",
    used_by=_USED,
    statement=(
        "For a VarDim Spec with Gaussian seeds and class sizes N c in [nu, R nu], nu >= 1, R >= 1, and J >= max(1, "
        "#matrices): the shipped operator event at K_* = sqrt(48R + 8 log(4J) + 16) fails with probability at most "
        "e^(-2 nu) / 2 (p7c 2.3), and for s >= 0 opNormMax exceeds K_* + s with probability at most "
        "e^(-2 nu) / 2 * e^(-nu s^2 / 8). The class sizes' ratio bound is the only shape hypothesis; matrices of any "
        "aspect ratio inside it are covered."),
    terms=(),
    lean_identity="""
∀ {C : Type} (S : VardimReal.Spec C) {N : C → ℕ} {R ν J : ℝ}, VardimReal.Balanced N R ν →
  ∀ (hd_matrix_count_bound : (S.M : ℝ) ≤ J) (hd_matrix_count_bound : 1 ≤ J),
  VardimReal.law S N (VardimReal.operatorEvent S N (VardimReal.Kstar R J))ᶜ ≤
    ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))) ∧
  ∀ (s : ℝ) (hd_tail_threshold : 0 ≤ s),
    VardimReal.law S N {W | VardimReal.Kstar R J + s < VardimReal.opNormMax S N W} ≤
      ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν)) * Real.exp (-(ν * s ^ 2 / 8)))
""",
)

TAIL_MOMENTS = Claim(
    name="gaussian_tail_moments",
    used_by=_USED,
    statement=(
        "A nonnegative measurable V on a probability space with P(V > K + s) <= e^(-s^2/8) for all s >= 0 satisfies "
        "||c + V||_(L^2a) <= c + K + 2 sqrt(2a) for every integer a >= 1 and c >= 0 (p7c 2.4: c = 0, 1). Abstract in "
        "V; instantiated for V = opNormMax by operator_norm_moments."),
    terms=(),
    lean_identity="""
∀ {Ω : Type} [MeasurableSpace Ω] (P : Measure Ω) [hd_probability_space : IsProbabilityMeasure P] {V : Ω → ℝ},
  ∀ (hr_measurable : Measurable V), (∀ ω, 0 ≤ V ω) → ∀ {K : ℝ}, 0 ≤ K →
  (∀ s : ℝ, 0 ≤ s → P {ω | K + s < V ω} ≤ ENNReal.ofReal (Real.exp (-(s ^ 2 / 8)))) →
  ∀ (a : ℕ) (hd_moment_order : 1 ≤ a) {c : ℝ}, 0 ≤ c →
    eLpNorm (fun ω => c + V ω) (2 * a : ℕ) P ≤ ENNReal.ofReal (c + K + 2 * Real.sqrt (2 * a))
""",
)

OPERATOR_NORM_MOMENTS = Claim(
    name="operator_norm_moments",
    used_by=_USED,
    statement=(
        "p7c (2.4) for the shipped operator norm: under the class-size hypotheses of operator_norm_tail_kstar, "
        "||c + opNormMax||_(L^2a(law)) <= c + K_* + 2 sqrt(2a) for integers a >= 1 and c >= 0 (c = 0, 1 give "
        "o_r and o_r^+, r = 2a); and the event {opNormMax <= K_*} has positive probability. Gaussian seeds only; "
        "no initial data."),
    terms=(),
    lean_identity="""
∀ {C : Type} (S : VardimReal.Spec C) {N : C → ℕ} {R ν J : ℝ}, VardimReal.Balanced N R ν →
  ∀ (hd_matrix_count_bound : (S.M : ℝ) ≤ J) (hd_matrix_count_bound : 1 ≤ J),
  0 < VardimReal.law S N (VardimReal.operatorEvent S N (VardimReal.Kstar R J)) ∧
  ∀ (a : ℕ) (hd_moment_order : 1 ≤ a) {c : ℝ}, 0 ≤ c →
    eLpNorm (fun W => c + VardimReal.opNormMax S N W) (2 * a : ℕ) (VardimReal.law S N) ≤
      ENNReal.ofReal (c + VardimReal.Kstar R J + 2 * Real.sqrt (2 * a))
""",
)

COMPLEMENT_MOMENT = Claim(
    name="complement_moment_bound",
    used_by=_USED,
    statement=(
        "p7c (3.19): if |h| <= sqrt(R nu) E (1+V)^d e pointwise, V independent of e, P(V > K) <= e^(-2 nu)/2, "
        "||1+V||_(L^(2d r)) <= Op and ||e||_(L^r) <= Ip for r = 2a, then ||1_(V>K) h||_(L^r) <= sqrt(R r / 2) E Ip "
        "Op^d. The pointwise bound, the tail and the two moment bounds are hypotheses supplied by the program "
        "induction and by operator_norm_tail_kstar / gaussian_tail_moments; nothing here concerns a particular "
        "program. Needs a, d >= 1 and nu >= 0, R >= 0, E, Ip, Op >= 0."),
    terms=(),
    lean_identity="""
∀ {Ω : Type} [MeasurableSpace Ω] (P : Measure Ω) {V e h : Ω → ℝ},
  ∀ (hr_measurable : Measurable V) (hr_measurable : Measurable e) (hr_measurable : Measurable h), (∀ ω, 0 ≤ V ω) →
    (∀ ω, 0 ≤ e ω) → IndepFun V e P →
  ∀ {R ν K Ecoef Ip Op : ℝ} {a d : ℕ}, 0 ≤ R → 0 ≤ ν → ∀ (hd_moment_order : 1 ≤ a), 1 ≤ d → 0 ≤ Ecoef → 0 ≤ Ip →
  0 ≤ Op →
  P {ω | K < V ω} ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))) →
  (∀ ω, |h ω| ≤ Real.sqrt (R * ν) * Ecoef * (1 + V ω) ^ d * e ω) →
  eLpNorm (fun ω => 1 + V ω) (2 * (d * (2 * a)) : ℕ) P ≤ ENNReal.ofReal Op →
  eLpNorm e (2 * a : ℕ) P ≤ ENNReal.ofReal Ip →
    eLpNorm ({ω | K < V ω}.indicator h) (2 * a : ℕ) P ≤
      ENNReal.ofReal (Real.sqrt (R * ((2 * a : ℕ) : ℝ) / 2) * Ecoef * Ip * Op ^ d)
""",
)

ENERGY_POLYNOMIAL = Claim(
    name="energy_polynomial_growth",
    used_by=_USED,
    statement=(
        "The energy polynomials E_k of p7c (3.1)-(3.3) (vector: sqrt(R) t X_k, scalar: X_k, "
        "X_k = b_k + l_k (1 + sum_(j<k) E_j)) have nonnegative coefficients and degree at "
        "most k+1, so E_k(t) <= E_k(1) (1+t)^(k+1) for t >= 0 "
        "(3.16). Pure algebra on the recursion; says nothing about a program's energy."),
    terms=(),
    lean_identity="""
∀ (b ℓ : ℕ → ℝ) (isVec : ℕ → Bool) (R : ℝ), (∀ k, 0 ≤ b k) → (∀ k, 0 ≤ ℓ k) → ∀ k : ℕ,
  VardimReal.NonnegCoeffs (VardimReal.energy b ℓ isVec R k) ∧
  (VardimReal.energy b ℓ isVec R k).natDegree ≤ k + 1 ∧
  ∀ {t : ℝ}, 0 ≤ t →
    (VardimReal.energy b ℓ isVec R k).eval t ≤ (VardimReal.energy b ℓ isVec R k).eval 1 * (1 + t) ^ (k + 1)
""",
)

COMPLEMENT_MOMENT_OPNORM = Claim(
    name="complement_moment_opnorm",
    used_by=_USED,
    statement=(
        "complement_moment_bound on the product of the Gaussian seed law and a probability space for the initial-data "
        "energy e, with V = opNormMax and K = K_*: if |h| <= sqrt(R nu) E (1 + opNormMax)^d e pointwise and "
        "||e||_(L^2a) <= Ip, then ||1_(opNormMax > K_*) h||_(L^2a) <= sqrt(R 2a / 2) E Ip (1 + K_* + 2 "
        "sqrt(2 d 2a))^d. The tail and moments of opNormMax come from operator_norm_tail_kstar and "
        "operator_norm_moments; independence of seeds and data is the product structure. The pointwise bound "
        "(3.17) is a hypothesis: it is the deterministic program estimate, not proved here."),
    terms=(),
    lean_identity="""
∀ {C : Type} (S : VardimReal.Spec C) {N : C → ℕ} {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
  [hd_probability_space : IsProbabilityMeasure μ] {e : Ω → ℝ} {h : (VardimReal.WIdx S N → ℝ) × Ω → ℝ},
  ∀ (hr_measurable : Measurable e) (hr_measurable : Measurable h), (∀ ω, 0 ≤ e ω) →
  ∀ {R ν J Ecoef Ip : ℝ} {a d : ℕ}, VardimReal.Balanced N R ν → ∀ (hd_matrix_count_bound : (S.M : ℝ) ≤ J)
    (hd_matrix_count_bound : 1 ≤ J) (hd_moment_order : 1 ≤ a),
  1 ≤ d → 0 ≤ Ecoef → 0 ≤ Ip →
  (∀ p : (VardimReal.WIdx S N → ℝ) × Ω, |h p| ≤
    Real.sqrt (R * ν) * Ecoef * (1 + VardimReal.opNormMax S N p.1) ^ d * e p.2) →
  eLpNorm e (2 * a : ℕ) μ ≤ ENNReal.ofReal Ip →
    eLpNorm ({p : (VardimReal.WIdx S N → ℝ) × Ω | VardimReal.Kstar R J < VardimReal.opNormMax S N p.1}.indicator h)
        (2 * a : ℕ) ((VardimReal.law S N).prod μ) ≤
      ENNReal.ofReal (Real.sqrt (R * ((2 * a : ℕ) : ℝ) / 2) * Ecoef * Ip *
        (1 + VardimReal.Kstar R J + 2 * Real.sqrt (2 * ((d * (2 * a) : ℕ) : ℝ))) ^ d)
""",
)

GRAM_MEAN_MOMENT = Claim(
    name="gram_mean_moment",
    used_by=_USED,
    statement=(
        "p7c (3.14) for A^T A xi: for K >= 0, 0 < N(source w) and positive event mass, a probability law of the "
        "initial array (measurable, all N(source w) coordinates with L^p norm <= I, p >= 2), the L^p(xi) norm of the "
        "event mean mu_i(xi) "
        "of (A^T A xi)_i is at most (K^2 + 2 sqrt 2 K^2)(1 + I). Measurability of xi -> mu_i(xi) is proved, not "
        "assumed. Hand-built instance (the shipped evaluator has no initial arrays); see gram_swap_bound."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} (w : Fin S.M) {K : ℝ}, 0 ≤ K →
  ∀ (hr_at_least_one_term : 0 < N (S.source w))
    (hd_conditioning_event : 0 < VardimReal.law S N (VardimReal.operatorEvent S N K)),
  ∀ {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [hd_probability_space : IsProbabilityMeasure μ] (X : Ω → Fin 1 → ℕ → ℝ),
  ∀ (hr_measurable : AEMeasurable X μ), ∀ {p : ℝ}, 2 ≤ p → ∀ {I : ℝ}, 0 ≤ I →
  (∀ j : Fin (N (S.source w)), eLpNorm (fun ω => X ω 0 j) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal I) →
  ∀ i : Fin (N (S.source w)),
    eLpNorm (fun ω => VardimReal.eventMean S N K (fun W => VardimReal.gramStat S N w W (X ω) i))
        (ENNReal.ofReal p) μ ≤
      ENNReal.ofReal ((K ^ 2 + 2 * Real.sqrt 2 * K ^ 2) * (1 + I))
""",
)

SWAP_MEAN = Claim(
    name="swap_mean_bound",
    used_by=_USED,
    statement=(
        "p7c (3.12)-(3.13) for any statistic h(W, xi) that is equivariant under independent coordinate relabelling "
        "of the Gaussian seeds and the initial arrays (VardimReal.execute_permute proves it for the shipped "
        "evaluator when there are no initial arrays), xi-Lipschitz with constant H on the operator event "
        "operatorEvent K in the un-normalised Euclidean norms of the arrays, measurable in W and bounded on the event "
        "for each xi: the mean on the event satisfies |mu_i(xi) - mu_j(xi)| <= sqrt 2 H sum_(rows r of the class) "
        "|xi_r,i - xi_r,j|. The event must have positive mass (operator_norm_moments gives positive mass at "
        "K = K_*). The Lipschitz hypothesis is a deterministic estimate on the program, not proved here for general "
        "programs."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} {a : ℕ} (cls : Fin a → C) (c : C)
  (h : (VardimReal.WIdx S N → ℝ) → (Fin a → ℕ → ℝ) → ℕ → ℝ) {K H : ℝ},
  VardimReal.Equivariant S cls c h → VardimReal.XiLipschitz S cls c K H h →
  ∀ (hr_measurable : ∀ ξ i, Measurable fun W => h W ξ i),
  (∀ ξ i, ∃ B, ∀ W ∈ VardimReal.operatorEvent S N K, |h W ξ i| ≤ B) →
  ∀ (hd_conditioning_event : 0 < VardimReal.law S N (VardimReal.operatorEvent S N K)),
  ∀ (ξ : Fin a → ℕ → ℝ) (i j : Fin (N c)),
    |VardimReal.eventMean S N K (fun W => h W ξ i) - VardimReal.eventMean S N K (fun W => h W ξ j)| ≤
      Real.sqrt 2 * H * ∑ r ∈ Finset.univ.filter (fun r => cls r = c), |ξ r i - ξ r j|
""",
)

GRAM_SWAP = Claim(
    name="gram_swap_bound",
    used_by=_USED,
    statement=(
        "The concrete instance of swap_mean_bound for A^T A xi, A = W / sqrt(fan-in) a Gaussian matrix of the Spec "
        "applied through Ops.linear / Ops.linearT with the fused factor, one initial array in the source class: "
        "|mu_i - mu_j| <= sqrt 2 K^2 |xi_i - xi_j| on {opNormMax <= K}, K >= 0, with positive event mass. All "
        "hypotheses of swap_mean_bound are proved for it (equivariance, K^2-Lipschitz via transpose_operator_bound, "
        "measurability, boundedness). Second conjunct: for the shipped evaluator VardimReal.execute (Lipschitz "
        "moment-free program), the "
        "coordinates of one class have equal event means, by execute_permute."),
    terms=(),
    lean_identity="""
(∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} (w : Fin S.M) {K : ℝ}, 0 ≤ K →
  ∀ (hd_conditioning_event : 0 < VardimReal.law S N (VardimReal.operatorEvent S N K)),
  ∀ (ξ : Fin 1 → ℕ → ℝ) (i j : Fin (N (S.source w))),
    |VardimReal.eventMean S N K (fun W => VardimReal.gramStat S N w W ξ i) -
        VardimReal.eventMean S N K (fun W => VardimReal.gramStat S N w W ξ j)| ≤
      Real.sqrt 2 * K ^ 2 * |ξ 0 i - ξ 0 j|) ∧
(∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} {T : ℕ} {L : ℝ},
  VardimReal.LipschitzProgram S T L → ∀ (K : ℝ) (k : Fin T) (i j : Fin (N (S.outputClass k))),
    VardimReal.eventMean S N K (fun W => VardimReal.execute S N W T k i) =
      VardimReal.eventMean S N K (fun W => VardimReal.execute S N W T k j))
""",
)

CLAIMS: tuple[Claim, ...] = (
    OPERATOR_NORM_TAIL,
    TAIL_MOMENTS,
    OPERATOR_NORM_MOMENTS,
    COMPLEMENT_MOMENT,
    COMPLEMENT_MOMENT_OPNORM,
    ENERGY_POLYNOMIAL,
    SWAP_MEAN,
    GRAM_SWAP,
    GRAM_MEAN_MOMENT,
)
EXTRA_THEOREMS: tuple[str, ...] = ()

__all__ = claim_exports(globals())
