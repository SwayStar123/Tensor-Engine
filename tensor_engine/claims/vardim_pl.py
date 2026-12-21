"""The real-ratio VarDim master theorem for pseudo-Lipschitz moment-free programs and tests, and
width-uniform all-order moments with jointly pseudo-Lipschitz moment feedback from the shared ClipMom
proof. Truncation and law stability give the moment-free limit. No rule computes from these claims; the
headline's evaluator is checked against the TP calculator's VarDim limit.
"""
from .core import Claim, claim_exports
from .vardim_recursion import real_ratio_limit

AREA = "VardimPL"
LEAN_IMPORTS = ("TensorEngine.Proofs.Programs.BPLikePlus.VarDimScalars",
                "TensorEngine.Proofs.VardimPL.FeedbackWitness", "TensorEngine.Proofs.VardimPL.MasterWitness")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "Filter", "Topology")
LEAN_UNIVERSES = ("u",)
_USED = ("Ingredient of netsor_master_vardim_real_pl, the real-ratio VarDim limit for pseudo-Lipschitz programs and "
         "tests; no engine rule consumes it")

UNIFORM_MOMENTS_FEEDBACK = Claim(
    name="uniform_moments_feedback",
    used_by=("Bounds the executed and frozen feedback programs in executed_frozen_gap and gives uniform_moments_pl "
             "for moment-free programs. No engine rule consumes it directly"),
    statement=(
        "On the shipped evaluator, for programs with no initial arrays: if every input sigma_k "
        "phi_k(mu, u) and every moment map psi_b(mu, u) is jointly pseudo-Lipschitz of degree p with constant L in "
        "(scalar moments, history row) (sup norm on R^(k+k)), with arbitrary matrix reuse and transposes, there are "
        "constants M such that at every width profile with class sizes in [nu, R nu] (nu >= 1, R >= 1) every instruction's empirical "
        "moment (1/n) sum_i |h_i^k|^q and every scalar moment's |mu_b|^q is integrable with mean <= M, for every "
        "natural order q, and every coordinate's |h_i^k|^q is integrable with mean <= M for every real q >= 0 "
        "(a class's coordinates are exchangeable, so each one's moment is the expected class average, and "
        "|x|^q <= 1 + |x|^ceil(q)). M does not depend on the widths and no rank hypothesis is made. "
        "`Programs.ClipMom.FeedbackCase.moment_tables` applies `Programs.ClipMom.profile_moment_tables` to the "
        "balanced feedback family for the vector bounds and uses Jensen for the scalar bounds. The same vector "
        "estimate gives square tightness through `Programs.ClipMom.momBdd_of_clippable`. "
        "NOT covered: initial arrays, normalisation without epsilon (only locally "
        "pseudo-Lipschitz)."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {T : ℕ} {L R : ℝ} {p : ℕ},
  VardimReal.FeedbackPLProgram S T L p →
  (∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), VardimReal.Balanced N R ν → ∀ k < T, ∀ q : ℕ,
    Integrable (fun W => VardimReal.empMoment S N W k q) (VardimReal.law S N) ∧
      ∫ W, VardimReal.empMoment S N W k q ∂VardimReal.law S N ≤ M k q) ∧
  (∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), VardimReal.Balanced N R ν → ∀ b < T, ∀ q : ℕ,
    Integrable (fun W => |VardimReal.outMoment S N W b| ^ q) (VardimReal.law S N) ∧
      ∫ W, |VardimReal.outMoment S N W b| ^ q ∂VardimReal.law S N ≤ M b q) ∧
  ∃ M : ℕ → ℝ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), VardimReal.Balanced N R ν → ∀ k < T, ∀ q : ℝ, 0 ≤ q →
    ∀ i : Fin (N (S.outputClass k)), Integrable (fun W => |VardimReal.outVec S N W k i| ^ q) (VardimReal.law S N) ∧
      ∫ W, |VardimReal.outVec S N W k i| ^ q ∂VardimReal.law S N ≤ M k q
""",
)

FEEDBACK_WITNESS_MOMENTS = Claim(
    name="feedback_witness_moments",
    used_by=("Nondegenerate witness for uniform_moments_feedback (moment feedback, matrix reuse on an earlier output); "
             "no engine rule"),
    statement=(
        "uniform_moments_feedback applies to an RMSNorm-type program with genuine moment feedback (one class, one "
        "square matrix A used three times, each use reading the first one's output): h0 = A 1, h1 = A h0, mu_1 = "
        "(1/n) sum_i (h0_i)^2, h2 = A (h0 / sqrt(max(mu_1, 0) + 1)) (instruction k reads only mu_b, b < k, so h2 is "
        "the first to read mu_1). Its inputs and moment maps are jointly pseudo-Lipschitz of degree 1 with L = 2, its "
        "third input changes with the moment it reads at its realised limit mu_1 = 1 (so it is not moment-free), and its empirical moments and its "
        "scalar moments' absolute moments of every order are bounded uniformly over all balanced profiles."),
    terms=(),
    lean_identity="""
∀ R : ℝ,
  VardimReal.FeedbackPLProgram VardimReal.rmsSpec 3 2 1 ∧
  VardimReal.rmsSpec.φ 2 (fun _ => 1) (fun _ => 1) ≠ VardimReal.rmsSpec.φ 2 (fun _ => 0) (fun _ => 1) ∧
  (∃ M : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), VardimReal.Balanced N R ν → ∀ k < 3, ∀ q : ℕ,
    Integrable (fun W => VardimReal.empMoment VardimReal.rmsSpec N W k q) (VardimReal.law VardimReal.rmsSpec N) ∧
      ∫ W, VardimReal.empMoment VardimReal.rmsSpec N W k q ∂VardimReal.law VardimReal.rmsSpec N ≤ M k q) ∧
  ∃ M : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), VardimReal.Balanced N R ν → ∀ b < 3, ∀ q : ℕ,
    Integrable (fun W => |VardimReal.outMoment VardimReal.rmsSpec N W b| ^ q) (VardimReal.law VardimReal.rmsSpec N) ∧
      ∫ W, |VardimReal.outMoment VardimReal.rmsSpec N W b| ^ q ∂VardimReal.law VardimReal.rmsSpec N ≤ M b q
""",
)

UNIFORM_MOMENTS_PL = Claim(
    name="uniform_moments_pl",
    used_by=_USED,
    statement=(
        "p7c Theorem 1 on the shipped evaluator, for vector-only, moment-free programs with no initial arrays (the "
        "first input is the constant f0 1); empirical class-averaged moments, natural q: if the nonlinearities satisfy "
        "p7c (1.1), |f(u) - f(v)| <= L (1 + |u|_inf + |v|_inf)^p |u - v|_inf (products such as SiLU(a) b allowed), "
        "with arbitrary matrix reuse and transposes, there are constants M k q such that at every width profile with "
        "class sizes in [nu, R nu] (nu >= 1, R >= 1) every instruction's empirical moment (1/n) sum_i |h_i^k|^q is "
        "integrable with mean <= M k q, for every order q. M does not depend on the widths. Proof: "
        "uniform_moments_feedback for the normalised program (psi = 0, phi = sigma phi(0, .)), which executes alike. "
        "Per-coordinate bounds E|h_i^k|^q (p7c 1.5), real q and moment feedback are uniform_moments_feedback's. "
        "NOT covered: initial arrays."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {T : ℕ} {L R : ℝ} {p : ℕ},
  VardimReal.PLProgram S T L p →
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
        "p7c (3.4)-(3.5) on the shipped evaluator with moment feedback: for a program whose inputs are l1-Lipschitz "
        "with constant L in the history row and Lm in the moments, and whose moment maps are jointly l1-Lipschitz "
        "with constant Lm, biases |f(0, 0)| <= B, at class sizes in [nu, R nu] and J >= max(1, #matrices), every "
        "coordinate satisfies ||h_i^k||_(L^2a) <= lipMoment(R, J, B, a, k) (1 + max(L, sqrt R Lm))^k, the constant "
        "free of the widths and polynomial in (L, Lm) of degree k (the clipping induction needs that fixed degree). "
        "The sqrt R multiplies only the moment part: Lm = 0 (a moment-free program without its moment maps, "
        "S.dropMoments, which executes alike) gives the moment-free (1 + L)^k, and L = Lm gives (1 + sqrt R L)^k. "
        "Sum of the operator-event mean, the Poincare fluctuation on the event (W-Lipschitz constant lipD at "
        "max(L, sqrt R Lm)) and the complement tail."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} {T : ℕ} {L Lm B R ν J : ℝ},
  VardimReal.FeedbackLipProgram S T L Lm → (∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) →
  VardimReal.Balanced N R ν → ∀ (hd_matrix_count_bound : (S.M : ℝ) ≤ J) (hd_matrix_count_bound : 1 ≤ J), ∀ {k : ℕ}
    (hd_program_index : k < T), ∀ {a : ℕ} (hd_moment_order : 1 ≤ a),
  ∀ i : Fin (N (S.outputClass k)),
    eLpNorm (fun W => VardimReal.outVec S N W k i) (2 * a : ℕ) (VardimReal.law S N) ≤
      ENNReal.ofReal (VardimReal.lipMoment R J B a k * (1 + max L (Real.sqrt R * Lm)) ^ k)
""",
)

CLIPPING_DEFECT = Claim(
    name="clipping_defect_from_predecessor_moments",
    used_by=("Explicit clipping coefficient (bias-free, predecessor tables as hypotheses); "
             "no theorem or engine rule consumes it"),
    statement=(
        "For a program with jointly pseudo-Lipschitz inputs and moment maps, the normalised "
        "l2 gap e_k between the execution and the K-clipped execution (every argument clipped, moment reads "
        "included; same seed), K >= 1, satisfies E e_k^2 <= clipErr K^(2(k+1)p) / K^(2 beta) for every integer beta, "
        "where clipErr uses only the empirical-moment bounds Mo j r of vectors j < k and the absolute-moment bounds "
        "Ms b r of scalars b < k (at order 4(p+1+beta)), never instruction k's own output nor regression "
        "coefficients (p7b's no-moments obstruction)."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} {T : ℕ} {L : ℝ} {p : ℕ},
  VardimReal.FeedbackPLProgram S T L p → ∀ {R ν J : ℝ}, VardimReal.Balanced N R ν →
    ∀ (hd_matrix_count_bound : (S.M : ℝ) ≤ J) (hd_matrix_count_bound : 1 ≤ J),
  ∀ {k : ℕ} (hd_program_index : k < T), ∀ {Mo Ms : ℕ → ℕ → ℝ},
  (∀ j < k, ∀ r : ℕ, ∫⁻ W, ENNReal.ofReal (VardimReal.empMoment S N W j r) ∂VardimReal.law S N ≤
    ENNReal.ofReal (Mo j r)) →
  (∀ b < k, ∀ r : ℕ, ∫⁻ W, ENNReal.ofReal (|VardimReal.outMoment S N W b| ^ r) ∂VardimReal.law S N ≤
    ENNReal.ofReal (Ms b r)) →
  ∀ (β : ℕ) {K : ℝ}, 1 ≤ K →
    ∫⁻ W, ENNReal.ofReal (VardimReal.clipGap S N K W k ^ 2) ∂VardimReal.law S N ≤
      ENNReal.ofReal (VardimReal.clipErr R J L p Mo Ms k β * K ^ (2 * ((k + 1) * p)) / K ^ (2 * β))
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
∀ {Ω ι : Type} [MeasurableSpace Ω] {μ : Measure Ω} [Fintype ι] [hd_nonempty_index : Nonempty ι]
  [hd_probability_space : IsProbabilityMeasure μ]
  {q a P : ℕ} (hd_average_order : 1 ≤ q) (hd_clipping_power : 1 ≤ a), P ≤ a → ∀ {C₁ C₂ : ℝ}, 0 ≤ C₁ → 0 ≤ C₂ →
    ∀ {y : ι → Ω → ℝ}
  {z : ℝ → ι → Ω → ℝ} (hr_measurable : (∀ i, Measurable (y i))) (hr_measurable : (∀ K i, Measurable (z K i))),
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
  ∀ (hd_matrix_count_bound : (S.M : ℝ) ≤ J) (hd_matrix_count_bound : 1 ≤ J), ∀ {f : (VardimReal.WIdx S N → ℝ) → ℝ}, 0 ≤ D →
  (∀ W ∈ VardimReal.operatorEvent S N (VardimReal.Kstar R J),
    ∀ W' ∈ VardimReal.operatorEvent S N (VardimReal.Kstar R J),
      |f W - f W'| ≤ D * Real.sqrt (∑ x, (W x - W' x) ^ 2)) → ∀ (r : ℕ) (hd_moment_order : 1 ≤ r),
  eLpNorm ((VardimReal.operatorEvent S N (VardimReal.Kstar R J)).indicator
      (fun W => f W - VardimReal.eventMean S N (VardimReal.Kstar R J) f)) (2 * r : ℕ) (VardimReal.law S N) ≤
    ENNReal.ofReal ((r + Real.sqrt 2) * D)
""",
)

PROGRAM_ESTIMATES = Claim(
    name="lipschitz_program_estimates",
    used_by=_USED,
    statement=(
        "Execution stability with moment feedback under the following "
        "deterministic hypotheses: for a program whose inputs are l1-Lipschitz with constant L in the history row "
        "and Lm in the moments, and whose moment maps are jointly l1-Lipschitz with constant Lm, biases <= B, at "
        "class sizes in [nu, R nu], on the operator event at K >= 0 the k-th vector is "
        "lipD(R, B, max(L, sqrt R Lm), K, k)-Lipschitz in the raw entries (Euclidean norms): a moment averages, so "
        "its sensitivity carries 1/sqrt(nu), which cancels its broadcast's sqrt(nu). At every seed ||h^k||_2 <= "
        "sqrt(R nu) B (1 + max(L, sqrt R Lm))^k (1 + opNormMax)^(k+1). Arbitrary reuse and transposes. The sqrt R "
        "multiplies only the moment part: Lm = 0 (a moment-free program without its moment maps, S.dropMoments) "
        "gives the moment-free lipD at L and (1 + L)^k, and L = Lm gives sqrt R L."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {N : C → ℕ} {T : ℕ} {L Lm B R ν K : ℝ},
  VardimReal.FeedbackLipProgram S T L Lm → (∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B) →
  VardimReal.Balanced N R ν → 0 ≤ K → ∀ {k : ℕ} (hd_program_index : k < T),
  (∀ {W W' : VardimReal.WIdx S N → ℝ} (hd_truncation_event : W ∈ VardimReal.operatorEvent S N K)
    (hd_truncation_event : W' ∈ VardimReal.operatorEvent S N K),
    ‖VardimReal.outVec S N W k - VardimReal.outVec S N W' k‖ ≤
      VardimReal.lipD R B (max L (Real.sqrt R * Lm)) K k * Real.sqrt (∑ x, (W x - W' x) ^ 2)) ∧
  ∀ W : VardimReal.WIdx S N → ℝ,
    ‖VardimReal.outVec S N W k‖ ≤
      Real.sqrt (R * ν) * (B * (1 + max L (Real.sqrt R * Lm)) ^ k) * (1 + VardimReal.opNormMax S N W) ^ (k + 1)
""",
)

NETSOR_MASTER_VARDIM_REAL_PL = Claim(
    name="netsor_master_vardim_real_pl",
    used_by=("the TP calculator's VarDim limit for SwiGLU/GELU at non-commensurate shapes: tp/program.py "
             "LimitModel from base sizes rho = (sqrt 2, 1) on SwiGLU/GEGLU-type graphs with W^T reuse, checked against "
             "this claim's evaluator with wrong-ratio controls (tests/test_claims_vardim_pl.py). No rule consumes it"),
    statement=(
        "p7c Theorem 9.1-9.2 on the shipped evaluator: for a moment-free engine program (VardimReal.execute) whose "
        "nonlinearities are pseudo-Lipschitz, |f(u) - f(v)| <= L (1 + |u|_inf + |v|_inf)^p |u - v|_inf (products such "
        "as SiLU(a) b and GELU(a) b allowed, arbitrary matrix reuse and transposes), and a test psi pseudo-Lipschitz "
        "of any degree pPsi (the energy x^2, cross moments x_j x_l, polynomials), every width sequence with "
        "n_c(m)/m -> rho_c > 0 has its class-c average of psi converge in probability and in every L^r (r >= 1 "
        "natural; the r-th absolute deviation is eventually integrable) to E psi(Z_rho) "
        "(VardimReal.Spec.realLimit, the real-ratio Z_VarDim recursion of cdc_master_real_ratios), and rho -> E "
        "psi(Z_rho) is continuous at rho. Proof: clip every argument at K (the clipped program is l1-Lipschitz, the "
        "clipped test degree-1 pseudo-Lipschitz, so cdc_master_real_ratios applies), the clipping error is O(1/K) in "
        "L1 uniformly over balanced widths (truncation_l1, from uniform_moments_pl), the clipped limits converge "
        "(vardim_pl_law_stability), epsilon/3 split; L^r from eventually bounded 2r-th moments of the class average "
        "(uniform_moments_pl at balanced widths). NOT covered: scalar "
        "instructions or moment feedback into "
        "nonlinearities (so no RMSNorm / LayerNorm; their uniform moments are uniform_moments_feedback), initial "
        "arrays (the first input is a constant)."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] (S : VardimReal.Spec C) {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ},
  VardimReal.PLProgram S T L p → ∀ (c : C) (ψ : (Fin T → ℝ) → ℝ), Limits.PseudoLipschitz ψ Lψ pψ →
  ∀ (ρ : C → ℝ), (∀ c, 0 < ρ c) → ∀ n : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) →
    Programs.CvP (fun m => VardimReal.law S (n m))
      (fun m W => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ) (S.realLimit ρ c ψ) ∧
      ContinuousAt (fun ρ' => S.realLimit ρ' c ψ) ρ ∧
      ∀ (r : ℕ) (hd_average_order : 1 ≤ r),
        (∀ᶠ m in atTop, Integrable (fun W => |VardimReal.empiricalAverage S (n m)
          (VardimReal.execute S (n m) W T) c ψ - S.realLimit ρ c ψ| ^ r) (VardimReal.law S (n m))) ∧
        Tendsto (fun m => ∫ W, |VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) c ψ -
          S.realLimit ρ c ψ| ^ r ∂VardimReal.law S (n m)) atTop (𝓝 0)
""",
    evaluator=real_ratio_limit,
)

VARDIM_PL_LAW_STABILITY = Claim(
    name="vardim_pl_law_stability",
    used_by=_USED,
    statement=(
        "p7 Theorem vardim_pl_law_stability: along ratios rho_j -> rho (all positive), nonlinearities phi_j -> phi "
        "pointwise (sigma_k phi_j,k(0, u) -> sigma_k phi_k(0, u)) with common pseudo-Lipschitz constants (L, p) and "
        "tests psi_j -> psi pointwise with common constants (L_psi, p_psi), the real-ratio limits converge: E "
        "psi_j(Z_(rho_j) of S with phi_j) -> E psi(Z_rho of S). Through the Gaussian covariance square roots, the "
        "coefficient normal equations and dominated convergence on the recursion's stages. Moment-free programs "
        "only."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}
  (φs : ℕ → (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ), VardimReal.PLProgram S T L p →
  (∀ j, VardimReal.PLProgram ({ S with φ := φs j } : VardimReal.Spec C) T L p) →
  (∀ k < T, ∀ u, Tendsto (fun j => S.σ k * φs j k 0 u) atTop (𝓝 (S.σ k * S.φ k 0 u))) →
  ∀ (ψs : ℕ → (Fin T → ℝ) → ℝ) (ψ : (Fin T → ℝ) → ℝ), (∀ j, Limits.PseudoLipschitz (ψs j) Lψ pψ) →
  (∀ x, Tendsto (fun j => ψs j x) atTop (𝓝 (ψ x))) →
  ∀ {ρs : ℕ → C → ℝ} {ρ : C → ℝ}, (∀ j c, 0 < ρs j c) → (∀ c, 0 < ρ c) → Tendsto ρs atTop (𝓝 ρ) → ∀ c : C,
    Tendsto (fun j => ({ S with φ := φs j } : VardimReal.Spec C).realLimit (ρs j) c (ψs j)) atTop
      (𝓝 (S.realLimit ρ c ψ))
""",
)

TRUNCATION_L1 = Claim(
    name="truncation_l1",
    used_by=_USED,
    statement=(
        "p7c Lemma 7.3 / p7 execution_clip_l1 on the shipped evaluator: for a pseudo-Lipschitz moment-free program "
        "and pseudo-Lipschitz test psi, there is Ctr such that at every width profile with class sizes in [nu, R nu] "
        "and every K >= 1 the class average of psi on the execution and the class average of psi o clip_K on the "
        "K-clipped execution (same seed) differ by an integrable quantity with L1 norm <= Ctr / K, Ctr independent "
        "of the widths and K. uniform_moments_pl bounds the test tail and `Programs.ClipMom.FeedbackCase.mean_gap` "
        "bounds the change in the execution after dropping the unread moments."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) {T : ℕ} {L Lψ R : ℝ} {p pψ : ℕ},
  VardimReal.PLProgram S T L p → ∀ {ψ : (Fin T → ℝ) → ℝ}, Limits.PseudoLipschitz ψ Lψ pψ →
  ∃ Ctr : ℝ, ∀ (N : C → ℕ) (ν : ℝ), VardimReal.Balanced N R ν → ∀ (c : C) {K : ℝ}, 1 ≤ K →
    Integrable (fun W => |VardimReal.empiricalAverage S N (VardimReal.execute S N W T) c ψ -
      VardimReal.empiricalAverage (S.clipped K) N (VardimReal.execute (S.clipped K) N W T) c
        (VardimReal.clipTest K ψ)|) (VardimReal.law S N) ∧
    ∫ W, |VardimReal.empiricalAverage S N (VardimReal.execute S N W T) c ψ -
      VardimReal.empiricalAverage (S.clipped K) N (VardimReal.execute (S.clipped K) N W T) c
        (VardimReal.clipTest K ψ)| ∂VardimReal.law S N ≤ Ctr / K
""",
)

def _limit(spec, act):
    lim = f"VardimReal.{spec}.realLimit (T := 5)"
    e = f"({lim} VardimReal.tanhRatio false (fun u => u 3 * u 3))"
    return f"""{e} = (∫ x, {act} x ^ 2 ∂gaussianReal 0 1) / Real.sqrt 2 ∧ 0 < {e} ∧
    {lim} (fun _ => 1) false (fun u => u 3 * u 3) = Real.sqrt 2 * {e}"""


def _instance(spec):
    return f"""∀ (c : Bool) (j l : Fin 5) (n : ℕ → Bool → ℕ),
    (∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (VardimReal.tanhRatio c))) →
    Programs.CvP (fun m => VardimReal.law VardimReal.{spec} (n m))
      (fun m W => VardimReal.empiricalAverage VardimReal.{spec} (n m)
        (VardimReal.execute VardimReal.{spec} (n m) W 5) c fun u => u j * u l)
      (VardimReal.{spec}.realLimit VardimReal.tanhRatio c fun u => u j * u l) ∧
      ContinuousAt (fun ρ => VardimReal.{spec}.realLimit ρ c fun u => u j * u l) VardimReal.tanhRatio"""


PL_MASTER_WITNESSES = Claim(
    name="pl_master_witnesses",
    used_by="Nondegenerate witnesses for netsor_master_vardim_real_pl; no engine rule",
    statement=(
        "netsor_master_vardim_real_pl applies to the SwiGLU-type program of pl_witness_moments and to its GEGLU "
        "twin (same wiring, GELU(a) b): both are pseudo-Lipschitz of degree 1 (L = 2) and the GEGLU one is "
        "Lipschitz for no constant (degree 0 fails, so cdc_master_real_ratios does not apply). At the irrational "
        "ratios (sqrt 2, 1) (model class false at sqrt 2, hidden class true at 1) with product tests u_j u_l "
        "(the energy for j = l) the class averages converge in probability to the real-ratio limit, which is "
        "continuous in the ratios. "
        "Hence the headline is satisfiable and its hypotheses are met by programs with W^T reuse. The limits are "
        "nondegenerate and ratio-dependent: the class-false energy of h3 = W^T(f(h0) h1) is (rho_true / rho_false) "
        "E[f(g)^2] (the transpose's correction vanishes since E[g0 f(g0)] E[g1] = 0), i.e. E[f(g)^2] / sqrt 2 > 0 at "
        "(sqrt 2, 1) and sqrt 2 times that at equal widths."),
    terms=(),
    lean_identity=f"""
VardimReal.PLProgram VardimReal.gegluSpec 5 2 1 ∧ (∀ L, ¬ VardimReal.PLProgram VardimReal.gegluSpec 5 L 0) ∧
  ({_instance("swigluSpec")}) ∧
  ({_instance("gegluSpec")}) ∧
  ({_limit("swigluSpec", "Ops.silu")}) ∧
  ({_limit("gegluSpec", "Ops.gelu")})
""",
)

EXECUTED_FROZEN_GAP = Claim(
    name="executed_frozen_gap",
    used_by=("Ingredient of cdc_plus_master_real_ratios (moment feedback at real ratios); no engine "
             "rule consumes it"),
    statement=(
        "On the shipped evaluator: for a program whose inputs and moment maps are jointly "
        "pseudo-Lipschitz of any degree in (moments, history row) (VardimReal.FeedbackPLProgram) and widths "
        "n_c(m)/m -> rho_c > 0, the executed program and the program frozen at the limit scalars alpha "
        "(VardimReal.Spec.freeze, Spec.alpha), run on the same weights, agree asymptotically: for every instruction k "
        "and natural q >= 1 the empirical gap moment (1/n) sum_i |h_i^k - hbar_i^k|^q (VardimReal.gapMoment) tends to "
        "zero, and every scalar mu_b tends to alpha_b, in probability. No rank hypothesis. Proof, in instruction "
        "order: VardimReal.rowGap_sq_le (Cauchy-Schwarz) bounds a jointly "
        "pseudo-Lipschitz map's squared empirical gap by the growth budgets of both executions (bounded in "
        "probability by uniform_moments_feedback; the frozen program is again a feedback program, "
        "FeedbackPLProgram.freeze) times the scalar and vector gaps it reads; a matrix moves the L^2 gap by its "
        "operator norm (operator event); higher orders by Cauchy-Schwarz against tight moments; a scalar's gap is "
        "a Lemma 11 gap plus the frozen fluctuation, which vanishes by netsor_master_vardim_real_pl."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] (S : VardimReal.Spec C) {T : ℕ} {L : ℝ} {p : ℕ},
  VardimReal.FeedbackPLProgram S T L p → ∀ (ρ : C → ℝ), (∀ c, 0 < ρ c) → ∀ n : ℕ → C → ℕ,
  (∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) →
    (∀ (k : ℕ) (hd_program_index : k < T) (q : ℕ) (hd_average_order : 1 ≤ q), Programs.CvP (fun m => VardimReal.law S (n m))
      (fun m W => VardimReal.gapMoment S (n m) W (S.alpha ρ) k q) 0) ∧
    ∀ (b : ℕ) (hd_moment_index : b < T), Programs.CvP (fun m => VardimReal.law S (n m)) (fun m W => VardimReal.outMoment S (n m) W b)
      (S.alpha ρ b)
""",
)

_SCALARS_SETUP = (
    "Initial vectors: VardimReal.ClassSeeds E, N(mean_c, cov_c) per class, possibly singular. Initial scalars: "
    "E.setScalars c writes the registers c as the first r moments; registers b < D are overwritten by input slots "
    "and have no effect, so only D <= b < r are initial scalars, read from instruction b + 1 on (pad with an "
    "unused instruction; r <= D is cdc_plus_initial_master_as). Program: jointly "
    "pseudo-Lipschitz feedback (VardimReal.FeedbackPLProgram on E.body; no parameter-controlled phi such as "
    "z / theta); no rank or BP-like hypothesis. ")
_SCALARS_DIFF = (
    "TP2's computed C-vars (eqn:mathringthetaVarDim) only as the moments b < T, no terminal read b = T; PL tests "
    "(as corrected in tp2 9a#22, tp3 9a#16); couplings of the seed W, not of the sampled inputs. The limit at "
    "E.setScalars c0 is TP3's Z (class_zdot_identification) given E.body.MomentPL T, and TP2's N(mu^c, Sigma^c) "
    "(cdc_bplike_plus_master_as) given BP-like too.")

VARDIM_INITIAL_SCALARS_BALANCED_RATE = Claim(
    name="vardim_initial_scalars_balanced_rate",
    used_by="No rule consumes this claim",
    statement=(
        "VarDim+ with Gaussian initial vectors and initial scalars near c0, as a rate uniform in the registers "
        "(against TP2 VarDim+ [F:577-636] under [F:298-301], TP3 [A:366-379] with [A:31], [A:311]). "
        + _SCALARS_SETUP +
        "For every jointly PL test, class c, tolerance eps > 0 and order s there are delta > 0 and K such that, "
        "uniformly on each balanced box, the seed draws for which SOME register within delta of c0 moves the class "
        "average eps away from the decoded frozen class-row limit of E.setScalars c0 at the profile's own ratios "
        "have outer probability at most K (min n)^-s (the set need not be measurable). Proof: clipping, uniform over "
        "registers on an O((min n)^-s) event, then vardim_feedback_balanced_rate at c0. Differences: a moving limit (no ratio convergence) and a rate, "
        "neither in TP; " + _SCALARS_DIFF),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] [hd_nonempty_index : Nonempty C] {S : VardimReal.Spec C} {D T r : ℕ}
  (E : VardimReal.ClassSeeds S D T) {L : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram E.body T L p →
  ∀ (c₀ : Fin r → ℝ) (c : C) {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ}, VardimReal.JointRowPL f →
  ∀ {R ε : ℝ} (hd_positive_tolerance : 0 < ε), ∀ s : ℕ, ∃ δ : ℝ, 0 < δ ∧ ∃ K : ℝ, 0 ≤ K ∧
    ∀ N : C → ℕ, VardimReal.Balanced N R (VardimReal.minDim N) →
      VardimReal.law S N {W | ∃ θ : Fin r → ℝ, ‖θ - c₀‖ ≤ δ ∧
        ε ≤ |(E.setScalars θ).average N (E.sample N W) c f -
          (E.setScalars c₀).rowLimit (VardimRate.minimumRatios N) c f|} ≤
        ENNReal.ofReal (K * (VardimReal.minDim N : ℝ) ^ (-(s : ℤ)))
""",
)

VARDIM_INITIAL_SCALARS_AS_OF_SUMMABLE = Claim(
    name="vardim_initial_scalars_as_of_summable",
    used_by="No rule consumes this claim",
    statement=(
        "vardim_initial_scalars_balanced_rate (same setup and differences) almost surely: on every balanced schedule "
        "with summable (min n_m)^-s, even with oscillating ratios, for any coupling W_m of the Gaussian seed and "
        "registers theta_m -> c0 almost surely (theta may depend on the draws and needs no measurability), for each "
        "class and test, a.s., class averages under E.setScalars (theta_m) and tests jointly PL in a.s. convergent "
        "external parameters Theta_m track their limits frozen at c0 at the profile's own ratios, and a.s. every "
        "moment b < T does. TP assumes ratio convergence and states a.s. along every schedule; schedules without "
        "summability are not covered (the slow-min failure, vardim_slow_min_not_as, is for unbalanced schedules). Proof: Borel-Cantelli on the outer bad sets (no measurability needed) at "
        "tolerances 1/(j+1), intersected with theta_m -> c0. Witness for the class-average clause "
        "(VardimReal.VarDimWitness.random_scalars_alternating): the seeds of vardim_initial_scalars_as on the "
        "widths (m + 1, (m + 1)(1 + m mod 2)), whose ratios do not converge."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] [hd_nonempty_index : Nonempty C] {S : VardimReal.Spec C} {D T r : ℕ}
  (E : VardimReal.ClassSeeds S D T) {L : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram E.body T L p →
  ∀ (n : ℕ → C → ℕ) {R : ℝ}, (∀ m, VardimReal.Balanced (n m) R (VardimReal.minDim (n m))) →
  ∀ {s : ℕ}, (∑' m, ((VardimReal.minDim (n m) : ENNReal)⁻¹) ^ s) ≠ ⊤ → ∀ (c₀ : Fin r → ℝ) {Ω : Type u}
  [MeasurableSpace Ω] (Pr : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ),
  ∀ (hr_measurable : (∀ m, Measurable (W m))), (∀ m, Pr.map (W m) = VardimReal.law S (n m)) →
  ∀ θ : ℕ → Ω → Fin r → ℝ, (∀ᵐ ω ∂Pr, Tendsto (fun m => θ m ω) atTop (𝓝 c₀)) →
  let E₀ := E.setScalars c₀
  let ρ := fun m => VardimRate.minimumRatios (n m)
  (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), VardimReal.JointRowPL f →
    ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f -
      E₀.rowLimit (ρ m) c f) atTop (𝓝 0)) ∧
  (∀ᵐ ω ∂Pr, ∀ b < T, Tendsto (fun m => (E.setScalars (θ m ω)).moment (n m) (E.sample (n m) (W m ω)) b -
    E₀.encoded.alpha (ρ m) b) atTop (𝓝 0)) ∧
  ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
    (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
    ∀ (c : C) (f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ), VardimReal.ParamRowPL f →
      ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c (f (Θ m ω)) -
        E₀.rowLimit (ρ m) c (f Θ₀)) atTop (𝓝 0)
""",
)

VARDIM_INITIAL_SCALARS_IN_PROBABILITY = Claim(
    name="vardim_initial_scalars_in_probability",
    used_by="No rule consumes this claim",
    statement=(
        "vardim_initial_scalars_balanced_rate (same setup and differences) in probability, with no summability: on "
        "every balanced schedule with min n_m -> infinity, for any coupling W_m of the Gaussian seed and registers "
        "theta_m -> c0 in outer probability (no measurability), the outer probability that a class average under "
        "E.setScalars (theta_m) is eps away from its limit frozen at c0 at the profile's own ratios tends to 0. "
        "Proof: subadditivity of outer measure over {|theta_m - c0| > delta} and the box bad set."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] [hd_nonempty_index : Nonempty C] {S : VardimReal.Spec C} {D T r : ℕ}
  (E : VardimReal.ClassSeeds S D T) {L : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram E.body T L p →
  ∀ (n : ℕ → C → ℕ) {R : ℝ}, (∀ m, VardimReal.Balanced (n m) R (VardimReal.minDim (n m))) →
  Tendsto (fun m => VardimReal.minDim (n m)) atTop atTop → ∀ (c₀ : Fin r → ℝ) {Ω : Type u}
  [MeasurableSpace Ω] (Pr : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ),
  ∀ (hr_measurable : (∀ m, Measurable (W m))), (∀ m, Pr.map (W m) = VardimReal.law S (n m)) →
  ∀ θ : ℕ → Ω → Fin r → ℝ, (∀ δ > (0 : ℝ), Tendsto (fun m => Pr {ω | δ < ‖θ m ω - c₀‖}) atTop (𝓝 0)) →
  ∀ (c : C) {f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ}, VardimReal.JointRowPL f → ∀ {ε : ℝ} (hd_positive_tolerance : 0 < ε),
    Tendsto (fun m => Pr {ω | ε ≤ |(E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f -
      (E.setScalars c₀).rowLimit (VardimRate.minimumRatios (n m)) c f|}) atTop (𝓝 0)
""",
)

VARDIM_INITIAL_SCALARS_AS = Claim(
    name="vardim_initial_scalars_as",
    used_by="No rule consumes this claim",
    statement=(
        "VarDim+ with Gaussian initial vectors and random initial scalars, almost surely (TP2 VarDim+ [F:577-636] "
        "under [F:298-301], TP3 [A:366-379] with [A:31], [A:311]). " + _SCALARS_SETUP +
        "Widths n_c(m)/w_m -> rho_c > 0 for a normaliser w with summable w_m^-s for some s; proportional schedules "
        "are w = m + 1, s = 2. For any coupling W_m of the full Gaussian seed, whose image E.sample is the initial "
        "vectors and matrices with law E.sampleLaw, and registers theta_m -> c0 almost surely, where theta may "
        "depend on the draws and needs no measurability: for each class and jointly PL test of (moments, class row), "
        "a.s. the class average under E.setScalars (theta_m) converges to the frozen limit of "
        "E.setScalars c0 at rho, a.s. every moment b < T converges to its alpha, and each test jointly PL in a.s. "
        "convergent external parameters converges a.s. Differences: ratio schedules without summability are not "
        "covered (the slow-min failure, vardim_slow_min_not_as, is for unbalanced schedules); " + _SCALARS_DIFF + " Proof: "
        "vardim_initial_scalars_as_of_summable on the eventually balanced schedule (eventually min n >= a w), and "
        "the frozen limit is continuous in the ratios. Witness for the class-average clause "
        "(VardimReal.VarDimWitness.random_scalars): the "
        "two-class seeds with a mean-1 input, r = 3, register 2 read by the encoded instruction 3, widths m, under "
        "the independent coupling with registers moved on an arbitrary set of draws."),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] {S : VardimReal.Spec C} {D T r : ℕ}
  (E : VardimReal.ClassSeeds S D T) {L : ℝ} {p : ℕ}, VardimReal.FeedbackPLProgram E.body T L p →
  ∀ {ρ : C → ℝ}, (∀ c, 0 < ρ c) → ∀ (n : ℕ → C → ℕ) {w : ℕ → ℝ},
  (∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) →
  ∀ {s : ℕ}, (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ⊤ → ∀ (c₀ : Fin r → ℝ) {Ω : Type u}
  [MeasurableSpace Ω] (Pr : Measure Ω) (W : ∀ m, Ω → VardimReal.WIdx S (n m) → ℝ),
  ∀ (hr_measurable : (∀ m, Measurable (W m))), (∀ m, Pr.map (W m) = VardimReal.law S (n m)) →
  ∀ θ : ℕ → Ω → Fin r → ℝ, (∀ᵐ ω ∂Pr, Tendsto (fun m => θ m ω) atTop (𝓝 c₀)) →
  let E₀ := E.setScalars c₀
  (∀ (c : C) (f : (Fin T → ℝ) → (Fin T → ℝ) → ℝ), VardimReal.JointRowPL f →
    ∀ᵐ ω ∂Pr, Tendsto (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c f)
      atTop (𝓝 (∫ h, f (fun b => E₀.encoded.alpha ρ b) (E.decode c (E₀.encoded.feedbackRow ρ T c h))
        ∂(E₀.encoded.feedbackHats ρ T)))) ∧
  (∀ᵐ ω ∂Pr, ∀ b < T,
    Tendsto (fun m => (E.setScalars (θ m ω)).moment (n m) (E.sample (n m) (W m ω)) b) atTop
      (𝓝 (E₀.encoded.alpha ρ b))) ∧
  ∀ {l : ℕ} (Θ : ℕ → Ω → Fin l → ℝ) (Θ₀ : Fin l → ℝ),
    (∀ᵐ ω ∂Pr, Tendsto (fun m => Θ m ω) atTop (𝓝 Θ₀)) →
    ∀ (c : C) (f : (Fin l → ℝ) → (Fin T → ℝ) → (Fin T → ℝ) → ℝ), VardimReal.ParamRowPL f →
      ∀ᵐ ω ∂Pr, Tendsto
        (fun m => (E.setScalars (θ m ω)).average (n m) (E.sample (n m) (W m ω)) c (f (Θ m ω))) atTop
        (𝓝 (∫ h, f Θ₀ (fun b => E₀.encoded.alpha ρ b) (E.decode c (E₀.encoded.feedbackRow ρ T c h))
          ∂(E₀.encoded.feedbackHats ρ T)))
""",
)

CLAIMS = (NETSOR_MASTER_VARDIM_REAL_PL, VARDIM_PL_LAW_STABILITY, TRUNCATION_L1, PL_MASTER_WITNESSES,
          UNIFORM_MOMENTS_FEEDBACK, FEEDBACK_WITNESS_MOMENTS, UNIFORM_MOMENTS_PL, PL_WITNESS_MOMENTS,
          LIPSCHITZ_PROGRAM_MOMENTS, CLIPPING_DEFECT, ADAPTIVE_CLIPPING, EVENT_POINCARE, PROGRAM_ESTIMATES,
          EXECUTED_FROZEN_GAP, VARDIM_INITIAL_SCALARS_BALANCED_RATE, VARDIM_INITIAL_SCALARS_AS_OF_SUMMABLE,
          VARDIM_INITIAL_SCALARS_IN_PROBABILITY, VARDIM_INITIAL_SCALARS_AS)
EXTRA_THEOREMS = ("VardimReal.rowGap_sq_le", "VardimReal.avg_transfer_sq_le", "VardimReal.FeedbackPLProgram.freeze_pl",
                  "VardimReal.FeedbackPLProgram.freeze", "VardimReal.frozenGap_cvp_pl",
                  "VardimReal.VarDimWitness.random_scalars",
                  "VardimReal.VarDimWitness.random_scalars_alternating",
                  "VardimReal.ClassSeeds.feedbackPL_setScalars")

__all__ = claim_exports(globals())
