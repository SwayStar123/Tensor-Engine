"""The real-ratio VarDim master theorem for pseudo-Lipschitz moment-free programs and tests (p7c rounds C and D):
width-uniform all-order moments (the Lipschitz stage, the clipping defect from predecessor moments, the layer-cake
closure and the induction), then truncation, law stability and the headline. No rule computes from these claims; the
headline's evaluator is checked against the TP calculator's VarDim limit.
"""
from .core import Claim, claim_exports
from .vardim_recursion import real_ratio_limit

AREA = "VardimPL"
LEAN_IMPORTS = ("TensorEngine.Proofs.VardimPL.Clip", "TensorEngine.Proofs.VardimPL.LipMoments",
                "TensorEngine.Proofs.VardimPL.Witness")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
_USED = ("Research infrastructure for round D's real-ratio master theorem for pseudo-Lipschitz nonlinearities and "
         "tests (SwiGLU / GEGLU, GELU / tanh with W^T reuse); no engine rule consumes it yet.")

UNIFORM_MOMENTS_PL = Claim(
    name="uniform_moments_pl",
    used_by=_USED,
    statement=(
        "p7c Theorem 1 on the shipped evaluator, for vector-only, moment-free programs with no initial arrays (the "
        "first input is the constant f0 1); empirical class-averaged moments, natural q: if the nonlinearities satisfy "
        "p7c (1.1), |f(u) - f(v)| <= L (1 + |u|_inf + |v|_inf)^p |u - v|_inf (products such as SiLU(a) b allowed), "
        "with arbitrary matrix reuse and transposes and biases |f_k(0)| <= B, there are constants M k q such that at "
        "every width profile with class sizes in [nu, R nu] (nu >= 1, R >= 1) every instruction's empirical moment "
        "(1/n) sum_i |h_i^k|^q is integrable with mean <= M k q, for every order q. M does not depend on the widths. "
        "Proof: clip every argument at K, bound the clipped (l1-Lipschitz, constant L(1+2K)^p) program by Gaussian "
        "Poincare on the operator-norm event plus the complement tail, bound the clipping defect by earlier "
        "instructions' moments only, take K = t^(1/2a) and integrate the tail (layer cake). NOT covered: initial "
        "arrays, scalar instructions or moment feedback into nonlinearities, per-coordinate bounds E|h_i^k|^q "
        "(p7c 1.5), real q, normalisation layers (RMSNorm / LayerNorm need moment feedback)."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {T : ℕ} {L B R : ℝ} {p : ℕ},
  VardimReal.PLProgram S T L p → (∀ k < T, |S.σ k * S.φ k 0 0| ≤ B) →
  ∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), VardimReal.Balanced N R ν → ∀ k < T, ∀ q : ℕ,
    Integrable (fun W => VardimReal.empMoment S N W k q) (VardimReal.law S N) ∧
      ∫ W, VardimReal.empMoment S N W k q ∂VardimReal.law S N ≤ M k q
""",
)

PL_WITNESS_MOMENTS = Claim(
    name="pl_witness_moments",
    used_by="Nondegenerate witnesses for uniform_moments_pl; no engine rule",
    statement=(
        "Two concrete programs meet every hypothesis of uniform_moments_pl, which is satisfiable (equal class sizes "
        "1 are balanced at R = 1), and so have width-uniform moments at every ratio bound R. SwiGLU-type (model / "
        "hidden classes): h0 = W 1, h1 = V 1, h2 = U (SiLU(h0) h1), h3 = W^T (SiLU(h0) h1), h4 = W (SiLU(h3) h3), "
        "which reuses W forward, transposed and forward again on the transpose's output; it is pseudo-Lipschitz of "
        "degree 1 (L = 2) and of degree 0 for no L. Gram type: h0 = A 1, h1 = A^T ReLU(h0), a Lipschitz (p = 0) "
        "transpose-reusing instance."),
    terms=(),
    lean_identity="""
∀ R : ℝ,
  VardimReal.PLProgram VardimReal.swigluSpec 5 2 1 ∧
  (∀ L, ¬ VardimReal.PLProgram VardimReal.swigluSpec 5 L 0) ∧
  VardimReal.swigluSpec.mat 3 = VardimReal.swigluSpec.mat 0 ∧ VardimReal.swigluSpec.tr 3 = true ∧
  VardimReal.swigluSpec.mat 4 = VardimReal.swigluSpec.mat 0 ∧ VardimReal.swigluSpec.tr 4 = false ∧
  VardimReal.PLProgram VardimReal.reluGramSpec 2 1 0 ∧ VardimReal.Balanced (fun _ : Bool => (1 : ℕ)) 1 1 ∧
  (∃ M : ℕ → ℕ → ℝ, ∀ (N : Bool → ℕ) (ν : ℝ), VardimReal.Balanced N R ν → ∀ k < 5, ∀ q : ℕ,
    Integrable (fun W => VardimReal.empMoment VardimReal.swigluSpec N W k q)
      (VardimReal.law VardimReal.swigluSpec N) ∧
      ∫ W, VardimReal.empMoment VardimReal.swigluSpec N W k q ∂VardimReal.law VardimReal.swigluSpec N ≤ M k q) ∧
  (∃ M : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), VardimReal.Balanced N R ν → ∀ k < 2, ∀ q : ℕ,
    Integrable (fun W => VardimReal.empMoment VardimReal.reluGramSpec N W k q)
      (VardimReal.law VardimReal.reluGramSpec N) ∧
      ∫ W, VardimReal.empMoment VardimReal.reluGramSpec N W k q ∂VardimReal.law VardimReal.reluGramSpec N ≤ M k q)
""",
)

LIPSCHITZ_PROGRAM_MOMENTS = Claim(
    name="lipschitz_program_moments",
    used_by=_USED,
    statement=(
        "p7c (3.4)-(3.5) on the shipped evaluator: for a moment-free L-Lipschitz program with biases <= B, at class "
        "sizes in [nu, R nu] and J >= max(1, #matrices), every coordinate satisfies ||h_i^k||_(L^2a) <= "
        "lipMoment(R, J, B, a, k) (1 + L)^k, the constant free of the widths and polynomial in L of degree k (the "
        "clipping induction needs that fixed degree). Sum of the operator-event mean, the Poincare fluctuation on "
        "the event (W-Lipschitz constant lipD) and the complement tail."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} {T : ℕ} {L B R ν J : ℝ},
  VardimReal.LipschitzProgram S T L → (∀ k < T, |S.σ k * S.φ k 0 0| ≤ B) → VardimReal.Balanced N R ν →
  (S.M : ℝ) ≤ J → 1 ≤ J → ∀ {k : ℕ}, k < T → ∀ {a : ℕ}, 1 ≤ a → ∀ i : Fin (N (S.outputClass k)),
    eLpNorm (fun W => VardimReal.outVec S N W k i) (2 * a : ℕ) (VardimReal.law S N) ≤
      ENNReal.ofReal (VardimReal.lipMoment R J B a k * (1 + L) ^ k)
""",
)

CLIPPING_DEFECT = Claim(
    name="clipping_defect_from_predecessor_moments",
    used_by=_USED,
    statement=(
        "p7c (5.7): for a pseudo-Lipschitz program, the normalised l2 gap e_k between the execution and the "
        "K-clipped execution (same seed), K >= 1, satisfies E e_k^2 <= clipErr K^(2(k+1)p) / K^(2 beta) for every "
        "integer beta, where clipErr uses only moment bounds Mo j r of instructions j < k (at order 4(p+1+beta)), "
        "never instruction k's own output nor regression coefficients (p7b's no-moments obstruction)."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} {T : ℕ} {L : ℝ} {p : ℕ},
  VardimReal.PLProgram S T L p → ∀ {R ν J : ℝ}, VardimReal.Balanced N R ν → (S.M : ℝ) ≤ J → 1 ≤ J →
  ∀ {k : ℕ}, k < T → ∀ {Mo : ℕ → ℕ → ℝ},
  (∀ j < k, ∀ r : ℕ, ∫⁻ W, ENNReal.ofReal (VardimReal.empMoment S N W j r) ∂VardimReal.law S N ≤
    ENNReal.ofReal (Mo j r)) →
  ∀ (β : ℕ) {K : ℝ}, 1 ≤ K →
    ∫⁻ W, ENNReal.ofReal (VardimReal.clipGap S N K W k ^ 2) ∂VardimReal.law S N ≤
      ENNReal.ofReal (VardimReal.clipErr R J L p Mo k β * K ^ (2 * ((k + 1) * p)) / K ^ (2 * β))
""",
)

ADAPTIVE_CLIPPING = Claim(
    name="adaptive_clipping_closes_moments",
    used_by=_USED,
    statement=(
        "p7c (5.13)-(5.17), abstract: if for every K >= 1 approximants z_K of a random vector y have "
        "E avg |z_K|^(4q) <= C1 K^(4qP) and E avg (y - z_K)^2 <= C2 / K^(2a(q+1)) with P <= a, then "
        "E avg |y|^q <= 1 + 2^(4q) C1 + (4q/3) C2 (K = t^(1/2a), Markov, layer cake). The clipped moments may grow "
        "polynomially in K as long as the root-moment exponent P does not grow with q."),
    terms=(),
    lean_identity="""
∀ {Ω ι : Type} [MeasurableSpace Ω] {μ : Measure Ω} [Fintype ι] [Nonempty ι] [IsProbabilityMeasure μ]
  {q a P : ℕ}, 1 ≤ q → 1 ≤ a → P ≤ a → ∀ {C₁ C₂ : ℝ}, 0 ≤ C₁ → 0 ≤ C₂ → ∀ {y : ι → Ω → ℝ}
  {z : ℝ → ι → Ω → ℝ}, (∀ i, Measurable (y i)) → (∀ K i, Measurable (z K i)) →
  (∀ K : ℝ, 1 ≤ K → ∫⁻ ω, ENNReal.ofReal ((∑ i, |z K i ω| ^ (4 * q)) / Fintype.card ι) ∂μ ≤
    ENNReal.ofReal (C₁ * K ^ (4 * q * P))) →
  (∀ K : ℝ, 1 ≤ K → ∫⁻ ω, ENNReal.ofReal ((∑ i, (y i ω - z K i ω) ^ 2) / Fintype.card ι) ∂μ ≤
    ENNReal.ofReal (C₂ / K ^ (2 * a * (q + 1)))) →
  ∫⁻ ω, ENNReal.ofReal ((∑ i, |y i ω| ^ q) / Fintype.card ι) ∂μ ≤
    ENNReal.ofReal (1 + 2 ^ (4 * q) * C₁ + 4 * q / 3 * C₂)
""",
)

EVENT_POINCARE = Claim(
    name="event_poincare_moments",
    used_by=_USED,
    statement=(
        "p7c (2.10)/(3.15) on the seed law: a statistic f that is D-Lipschitz in the raw Gaussian entries on the "
        "shipped operator event S at K_* (J >= max(1, #matrices), class sizes in [nu, R nu]) satisfies "
        "||1_S (f - E[f | S])||_(L^2r) <= (r + sqrt 2) D. Via Mathlib's map_pi_eq_stdGaussian, the restricted-event "
        "Poincare moment bound and P(S) >= 1/2; f need not be measurable or Lipschitz off S."),
    terms=(),
    lean_identity="""
∀ {C : Type} (S : VardimReal.Spec C) {N : C → ℕ} {R ν J D : ℝ}, VardimReal.Balanced N R ν →
  (S.M : ℝ) ≤ J → 1 ≤ J → ∀ {f : (VardimReal.WIdx S N → ℝ) → ℝ}, 0 ≤ D →
  (∀ W ∈ VardimReal.operatorEvent S N (VardimReal.Kstar R J),
    ∀ W' ∈ VardimReal.operatorEvent S N (VardimReal.Kstar R J),
      |f W - f W'| ≤ D * Real.sqrt (∑ x, (W x - W' x) ^ 2)) → ∀ r : ℕ, 1 ≤ r →
  eLpNorm ((VardimReal.operatorEvent S N (VardimReal.Kstar R J)).indicator
      (fun W => f W - VardimReal.eventMean S N (VardimReal.Kstar R J) f)) (2 * r : ℕ) (VardimReal.law S N) ≤
    ENNReal.ofReal ((r + Real.sqrt 2) * D)
""",
)

PROGRAM_ESTIMATES = Claim(
    name="lipschitz_program_estimates",
    used_by=_USED,
    statement=(
        "p7c (3.8) and (3.17) for the shipped evaluator, discharging #96's deterministic hypotheses: for a "
        "moment-free L-Lipschitz program with biases <= B at class sizes in [nu, R nu], on the operator event at "
        "K >= 0 the k-th vector is lipD(R, B, L, K, k)-Lipschitz in the raw entries (Euclidean norms), and at every "
        "seed ||h^k||_2 <= sqrt(R nu) B (1+L)^k (1 + opNormMax)^(k+1). Arbitrary reuse and transposes."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} {T : ℕ} {L B R ν K : ℝ},
  VardimReal.LipschitzProgram S T L → (∀ k < T, |S.σ k * S.φ k 0 0| ≤ B) → VardimReal.Balanced N R ν →
  0 ≤ K → ∀ {k : ℕ}, k < T →
  (∀ {W W' : VardimReal.WIdx S N → ℝ}, W ∈ VardimReal.operatorEvent S N K → W' ∈ VardimReal.operatorEvent S N K →
    ‖VardimReal.outVec S N W k - VardimReal.outVec S N W' k‖ ≤
      VardimReal.lipD R B L K k * Real.sqrt (∑ x, (W x - W' x) ^ 2)) ∧
  ∀ W : VardimReal.WIdx S N → ℝ,
    ‖VardimReal.outVec S N W k‖ ≤ Real.sqrt (R * ν) * (B * (1 + L) ^ k) * (1 + VardimReal.opNormMax S N W) ^ (k + 1)
""",
)

CLAIMS = (UNIFORM_MOMENTS_PL, PL_WITNESS_MOMENTS, LIPSCHITZ_PROGRAM_MOMENTS, CLIPPING_DEFECT, ADAPTIVE_CLIPPING,
          EVENT_POINCARE, PROGRAM_ESTIMATES)
EXTRA_THEOREMS: tuple[str, ...] = ()

__all__ = claim_exports(globals())
