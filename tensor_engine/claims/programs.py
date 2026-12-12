"""Tensor Programs master theorem, stage 2+: NETSOR programs with matrix reuse (and later transposes), by Gaussian resampling.

Lean: statements generated into `formal/TensorEngine/Generated/Programs.lean`; proofs in
`formal/TensorEngine/Proofs/Programs.lean` (lemmas in `formal/TensorEngine/Proofs/Programs/`); the objects the
statements are about (the program with reused matrices built from the executed `Ops.linear`, the Cholesky /
Gram-Schmidt coefficients, the resampled program, the limit coefficient matrix) in
`formal/TensorEngine/Proofs/Programs/Defs.lean`.

These claims validate reading the hidden vectors of an init-time forward pass in which the SAME matrix is applied
several times (several inputs / positions through one layer, weight tying, recurrence) as Θ(1) per coordinate,
with a deterministic limit kernel. No rule computes from them and they have no exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Programs"
# definitions the statements are about
LEAN_IMPORTS: tuple[str, ...] = (
                                 "Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Basic",
                                 "Mathlib.Probability.Distributions.Gaussian.Real",
                                 "TensorEngine.Proofs.Gelu.Pointwise", "TensorEngine.Proofs.Programs.Degenerate.Defs",
                                 "TensorEngine.Proofs.Programs.Degenerate.FrozenDefs",
                                 "TensorEngine.Proofs.Programs.General.X.MMom",
                                 "TensorEngine.Proofs.Programs.General.X.MZdotDefs",
                                 "TensorEngine.Proofs.Programs.General.X.MlpTDefs",
                                 "TensorEngine.Proofs.Programs.Training.Defs",
                                 "TensorEngine.Proofs.Programs.Transpose.Defs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_PROGRAM = ("Program (`Programs.gvarsR`): M square n x n matrices W_0, ..., W_(M-1) with iid N(0, 1) entries "
            "(one iid family over all entries, `Programs.matsLaw`); instruction k computes the G-var "
            "g^k = `Ops.linear (σ_k/√n) W_(mat k) x^k` (the executed op) with x^k_j = φ_k(g^0_j, ..., g^(k-1)_j), a "
            "function of ALL earlier G-vars (skip connections, sums and products of branches; initial Gaussian "
            "vectors are φ_0 = constant), and the same matrix may be used by any number of instructions, also on "
            "inputs that depend on its own earlier outputs (several inputs or positions through one layer, weight "
            "tying, recurrence). No transposes.")

NETSOR_RESAMPLE_LAW = Claim(
    name="netsor_resample_law",
    used_by=("validation (tests/test_claims_programs.py): the exact finite-width structure behind the limit of "
             "programs with matrix reuse; part (I) of `netsor_reuse_master_theorem`"),
    statement=("Exact resampling at EVERY width n (no limit, no nondegeneracy). " + _PROGRAM + " Hypothesis: "
               "every φ_k measurable. Then the joint law of the first k G-vars (g^0_i, ..., g^(k-1)_i)_(i<n) equals "
               "the law of the resampled program (`Programs.resG`) driven by an n x k array e of iid N(0, 1) "
               "entries: g^t = Σ_(s<t) L_ts e^s + L_tt e^t, where L = `Programs.cholRec` of the empirical Gram "
               "matrix ⟨x̃^a, x̃^b⟩_n = (1/n) Σ_j x̃^a_j x̃^b_j of the σ-scaled inputs x̃^a = σ_a x^a "
               "(`Programs.empGram`) restricted to the instructions of one matrix (L_ts = 0 when mat s ≠ mat t), "
               "i.e. the Gram-Schmidt coefficients of the inputs of each matrix (division by 0 read as 0). Proof: "
               "induction over instructions with the invariant (G-vars, matrices) =d (resampled G-vars, "
               "Σ_s e^s q_sᵀ + W'' Π) (q_s the Gram-Schmidt directions of the matrix's inputs, Π the projection "
               "onto their orthogonal complement, W'' an independent copy), conditioning fibre by fibre on the "
               "past and using rank-one Gaussian conditioning (W v ~ N(0, I) independent of W (I - v vᵀ) for a "
               "unit v). Gaussian weights are assumed."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ), (∀ k, Measurable (φ k)) →
  ∀ n k : ℕ, (Programs.matsLaw M n).map (Programs.gvarsR mat σ φ n k)
      = (Limits.weightLaw n k).map (Programs.resG mat σ φ n k)
""",
)

NETSOR_REUSE_MASTER_THEOREM = Claim(
    name="netsor_reuse_master_theorem",
    used_by=("validation (tests/test_claims_programs.py): the Tensor Programs master theorem for NETSOR programs "
             "WITH matrix reuse, behind reading every hidden vector of an init-time forward pass that applies one "
             "matrix several times (the same network on >= 2 inputs or positions: the cross-input kernel every "
             "attention / sequence argument needs; tied weights; recurrence) as Θ(1) per coordinate with a "
             "deterministic limit kernel. Generalizes `netsor_master_theorem` (the first k instructions on distinct "
             "matrices). "
             "Inputs of a fixed fan-in d are encodable (d initial instructions on fresh matrices with constant φ, "
             "combined by the next φ) and μP 1/n readouts are ψ-averages. NOT covered: transposes (backward "
             "passes; see the transposed claims), non-Gaussian weights, 1/√n readout fluctuations"),
    statement=("Master theorem (Tensor Programs I) for NETSOR programs WITHOUT transposes, matrices REUSED, in "
               "probability, with NO nondegeneracy hypothesis. " + _PROGRAM + " Hypothesis: every φ_k "
               "pseudo-Lipschitz, |φ(u) - φ(u')| <= L (1 + ‖u‖ + ‖u'‖)^p ‖u - u'‖ (sup norm). Degenerate programs "
               "are included: an input repeated, x and -x, a zero input, any linear dependence among the limit "
               "inputs of the uses of a matrix that is used again afterwards (round 2 assumed `Programs.NonDegenerate`, "
               "nonzero limit pivots, a hypothesis of that proof only; it is no longer assumed). Then for every k, "
               "every pseudo-Lipschitz test function ψ : R^k -> R and ε > 0: "
               "P(|(1/n) Σ_i ψ(g^0_i, ..., g^(k-1)_i) - E ψ(L* ξ)| >= ε) -> 0 as n -> infinity, where ξ ~ N(0, I_k) "
               "and L* = `Programs.limStage k` is the lower-triangular limit coefficient matrix: row t is "
               "`Programs.cholRec` (Cholesky / Gram-Schmidt within the instructions of matrix mat t, a division by a "
               "zero pivot read as 0) of the limit Gram matrix Γ*_ab = E x̃^a(L*_t ξ) x̃^b(L*_t ξ) of the inputs "
               "(`Programs.limGram`), computed from the first t rows. So the limit (Z^0, ..., Z^(k-1)) = L* ξ is a "
               "centred Gaussian vector (a linear image of ξ); its covariance is Yang's kernel "
               "Σ_ab = [mat a = mat b] E x̃^a(Z) x̃^b(Z) (`netsor_reuse_limit_kernel`). Proof: the general NETSOR⊤ "
               "theorem, which has no nondegeneracy hypothesis (`netsor_general_master_theorem`), restricted to "
               "tr ≡ false: the executed programs coincide and the general limit row map is `mv (limStage k)` at "
               "every Gaussian row, zero pivots included (`netsor_general_special_cases` (1)). In the general proof "
               "(exact resampling, a law of large numbers with random parameters, convergence of the empirical "
               "Cholesky coefficients by induction) a zero limit pivot is handled by rank stability: the input of "
               "such a use is EXACTLY a fixed linear combination of the inputs of the earlier uses of its matrix at "
               "every width (`netsor_rank_stability`), so its empirical pivot is 0 and both the empirical and the "
               "limit quotients are x/0 = 0. Gaussian weights are assumed; no rate is stated. No exponent reading."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (k : ℕ) (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {Ws | ε ≤ |(∑ i, ψ (Programs.gvarsR mat σ φ n k Ws i)) / n
                  - ∫ ξ, ψ (Programs.mv (Programs.limStage mat σ φ k) ξ) ∂(Programs.stdPi k)|})
      Filter.atTop (nhds 0)
""",
)

NETSOR_REUSE_LIMIT_KERNEL = Claim(
    name="netsor_reuse_limit_kernel",
    used_by=("validation (tests/test_claims_programs.py): the limit kernel of programs with matrix reuse, e.g. the "
             "cross-input covariance of the same network on two inputs (the 2 x 2 kernel recursion of an MLP at "
             "init on inputs x, x': Σ_(l+1)(x, x') = σ² E φ(Z) φ(Z'), (Z, Z') ~ N(0, Σ_l restricted to x, x')), "
             "which attention / sequence reasoning needs"),
    statement=("Yang's kernel for NETSOR programs with matrix reuse. Setting and hypothesis of "
               "`netsor_reuse_master_theorem` (pseudo-Lipschitz φ_k; no nondegeneracy hypothesis). (1) The limit "
               "Z = L* ξ, ξ ~ N(0, I_k), L* = `Programs.limStage k`, has second moments "
               "E Z_a Z_b = [mat a = mat b] E x̃^a(Z) x̃^b(Z) (`Programs.limGram`): G-vars produced by different "
               "matrices are uncorrelated, and those of one matrix have the limit Gram matrix of their inputs as "
               "covariance (computed from the earlier coordinates of the same Z: a recursion over instructions). "
               "Since Z is a linear image of a standard Gaussian vector, its law is the centred Gaussian with this "
               "covariance. (2) Consequently (1/n) Σ_i g^a_i g^b_i -> [mat a = mat b] E x̃^a(Z) x̃^b(Z) in "
               "probability. Proof of (1): the limit Gram matrix does not depend on the stage at which it is "
               "computed (integrating out trailing coordinates of ξ), so L* is the Cholesky factor of its own Gram "
               "matrix and L* L*ᵀ = Σ (Cholesky identity with zero pivots allowed: the limit Gram matrix is the Gram "
               "matrix of the L² functions x̃^a(L* ξ), so every pivot radicand is >= 0 and a zero pivot b forces "
               "Γ_ab = Σ_(t<b) L_bt L_at; Gram-Schmidt for a positive semidefinite form, `Programs.gs_bilin0`). "
               "(2) is `netsor_reuse_master_theorem` with the test function u_a u_b. No exponent reading."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (k : ℕ) (a b : Fin k),
    ∫ ξ, Programs.mv (Programs.limStage mat σ φ k) ξ a * Programs.mv (Programs.limStage mat σ φ k) ξ b
        ∂(Programs.stdPi k)
      = (if mat a = mat b then Programs.limGram σ φ (Programs.limStage mat σ φ k) a b else 0) ∧
    ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw M n
          {Ws | ε ≤ |(∑ i, Programs.gvarsR mat σ φ n k Ws i a * Programs.gvarsR mat σ φ n k Ws i b) / n
                    - (if mat a = mat b then Programs.limGram σ φ (Programs.limStage mat σ φ k) a b else 0)|})
        Filter.atTop (nhds 0)
""",
)

_PROGRAM_T = ("Program (`Programs.gvarsT`): M square n x n matrices with iid N(0, 1) entries (`Programs.matsLaw`); "
              "instruction k computes g^k = `Ops.linear (σ_k/√n) W_(mat k) x^k` or, when `tr k`, "
              "g^k = `Ops.linearT (σ_k/√n) W_(mat k) x^k` = (σ_k/√n) Wᵀ x^k (the executed ops), x^k_j = "
              "φ_k(g^0_j, ..., g^(k-1)_j). Class `Programs.FwdThenBwd … k` (horizon k = the number of instructions "
              "in the statement): among the first k instructions every matrix is used at most once forward and "
              "at most once transposed, the forward use first (one forward pass followed by one backward pass at "
              "init, e.g. backpropagation through an MLP or ResNet; the backward input may depend on the forward "
              "outputs of the same matrix). The class is single-input: a forward and backward pass on a batch of >= 2 "
              "inputs uses each matrix >= 2 times forward, and one SGD step uses W forward, Wᵀ, then W forward "
              "again; both are general NETSOR⊤ programs (`netsor_general_master_theorem`), not in this "
              "class.")

NETSOR_TRANSPOSE_RESAMPLE_LAW = Claim(
    name="netsor_transpose_resample_law",
    used_by=("validation (tests/test_claims_programs.py): the exact finite-width structure of one backward pass "
             "at init, behind the gradient-independence question; part (I) of `netsor_transpose_master_theorem`"),
    statement=("Exact resampling with transposes at EVERY width n (no limit, no nondegeneracy). " + _PROGRAM_T +
               " Hypotheses: every φ_k measurable; FwdThenBwd. Then the joint law of the first k G-vars equals the "
               "law of the resampled program (`Programs.resT`) driven by an n x k iid N(0, 1) array e: a forward use "
               "or a transposed use of an unused matrix gives g^k = â_k e^k, â_k = ‖x̃^k‖_n (x̃ = σ x); a transposed "
               "use of the matrix whose forward use was instruction s gives g^k = b̂_k x̃^s + â_k e^k with "
               "b̂_k = (⟨g^s, x̃^k⟩_n − â_k ⟨x̃^s, e^k⟩_n) / ‖x̃^s‖_n² (0/0 := 0). b̂_k x̃^s is the finite-n "
               "Ż correction: Wᵀ x̃^k / √n = q (Wq)ᵀ x̃^k/√n + (I − q qᵀ) Wᵀ x̃^k/√n with q = x̃^s/‖x̃^s‖, "
               "W q = g^s/‖x̃^s‖_n revealed by the forward pass, and (I − q qᵀ) Wᵀ x̃^k/√n = â_k (f − q ⟨q, f⟩), "
               "f ~ N(0, I) independent of the past (column splitting, `Programs.col_kill`). Proof: induction over "
               "instructions with the invariant (G-vars, matrices not yet used transposed) =d (resampled G-vars, "
               "reconstructed matrices); a matrix is dropped (masked) after its transposed use. Gaussian weights."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) →
  ∀ n k : ℕ, Programs.FwdThenBwd mat tr k → (Programs.matsLaw M n).map (Programs.gvarsT mat tr σ φ n k)
      = (Limits.weightLaw n k).map (Programs.resT mat tr σ φ n k)
""",
)

NETSOR_TRANSPOSE_MASTER_THEOREM = Claim(
    name="netsor_transpose_master_theorem",
    used_by=("validation (tests/test_claims_programs.py): one backward pass at init through matrices used in the "
             "forward pass (Tensor Programs II/III), and the gradient-independence assumption (GIA) the engine's "
             "backward rules rely on: GIA is the limit when every Ż coefficient b*_t vanishes (sufficient "
             "direction only; the converse is not formalised)"),
    statement=("Master theorem for NETSOR⊤ programs of class FwdThenBwd, in probability. " + _PROGRAM_T +
               " Hypothesis: every φ_k pseudo-Lipschitz; no nondegeneracy (round 2 assumed "
               "`Programs.NonDegenerateT`, E x̃^s(Z)² > 0 for the forward input of a matrix used transposed later; a "
               "zero forward input is now included, with b*_t = (…)/0 = 0). Then (1) for every pseudo-Lipschitz ψ "
               "and ε > 0: "
               "P(|(1/n) Σ_i ψ(g^0_i, ..., g^(k-1)_i) − E ψ(Z)| >= ε) -> 0, where Z = `Programs.phiT k θ* ξ`, "
               "ξ ~ N(0, I_k), is the in general nonlinear (not jointly Gaussian) limit Z_t = b*_t x̃^s(Z) + a*_t ξ_t with "
               "a*_t = √(E x̃^t(Z)²) and the Ż coefficient b*_t = E[Z_s x̃^t(Z)] / E[x̃^s(Z)²] for a transposed use "
               "t of the matrix used forward at s (b*_t = 0 otherwise) (`Programs.thetaStar`). Yang's Ż form "
               "(σ folded into x̃): b*_t = E[∂x̃^t/∂Ẑ_s], ∂ the TOTAL derivative, also through the Ż terms of the "
               "intermediate coordinates (TP IV Remark F.1); formalized for differentiable pseudo-Lipschitz φ in "
               "`netsor_transpose_zdot` (via Stein's lemma, `gaussian_stein`); for a.e.-differentiable inputs (relu) "
               "checked numerically only (0.21618 vs the moment form 0.21596; dropping the Ż path through the "
               "intermediate coordinates gives -0.336). (2) Gradient "
               "independence: if every b*_t = 0 the limit is the GIA prediction Z_t = a*_t ξ_t (independent "
               "Gaussians, as if every use drew a fresh matrix). Converse (not formalized): if some b*_t ≠ 0, GIA is "
               "wrong for that program (E[Z_t x̃^s(Z)] = b*_t E[x̃^s(Z)²] ≠ 0 where GIA predicts 0). Example: in "
               "backprop through an MLP at init GIA holds when the backward pass is seeded by a fresh zero-mean "
               "readout vector not used in the forward pass (b* = 0 even though a layer's backward input may depend "
               "on its forward output: in the test, W0's backward input depends on g0), and fails when the seed "
               "reuses the forward output (loss ½‖h‖² on the output h: b* = σ for W1ᵀ and ≈ 0.216 for W0ᵀ); both "
               "checked numerically. Proof of (1): the general NETSOR⊤ theorem without nondegeneracy "
               "(`netsor_general_master_theorem`) and the identity of its limit row map with `phiT k θ*` at every "
               "Gaussian row for programs of class FwdThenBwd (`netsor_general_special_cases` (2), "
               "`Programs.zG_eq_phiT`). (Round 2 proved (1) directly by exact resampling + LLN with random "
               "parameters + convergence of the parameters, `Programs.netsorT_master`, which needs NonDegenerateT.) "
               "Gaussian weights; no rate."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (k : ℕ), Programs.FwdThenBwd mat tr k →
  ∀ (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
    (∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw M n
          {Ws | ε ≤ |(∑ i, ψ (Programs.gvarsT mat tr σ φ n k Ws i)) / n
                    - ∫ ξ, ψ (Programs.phiT mat σ φ k (Programs.thetaStar mat tr σ φ k) ξ) ∂(Programs.stdPi k)|})
        Filter.atTop (nhds 0)) ∧
    ((∀ t : Fin k, (Programs.thetaStar mat tr σ φ k t).2 = 0) →
      ∫ ξ, ψ (Programs.phiT mat σ φ k (Programs.thetaStar mat tr σ φ k) ξ) ∂(Programs.stdPi k)
        = ∫ ξ, ψ (fun t => (Programs.thetaStar mat tr σ φ k t).1 * ξ t) ∂(Programs.stdPi k))
""",
)

GAUSSIAN_STEIN = Claim(
    name="gaussian_stein",
    used_by=("validation (tests/test_programs_stein_k4.py): Gaussian integration by parts behind Yang's Ż formula "
             "(`netsor_transpose_zdot`)"),
    statement=("Stein's lemma (Gaussian integration by parts), exact. (1) Z ~ N(0, v), any v >= 0 (v = 0: Dirac): "
               "for f differentiable everywhere with derivative f' and |f(x)|, |f'(x)| <= C (1 + |x|)^q, "
               "E[Z f(Z)] = v E[f'(Z)]. (2) ξ ~ N(0, I_k) (`Programs.stdPi`): for f Fréchet-differentiable "
               "everywhere with derivative f' and |f(ξ)|, |f'(ξ) e_j| <= C (1 + ‖ξ‖)^q (sup norm), "
               "E[ξ_j f(ξ)] = E[∂_j f(ξ)]. Proof: (1) integration by parts against the density "
               "(pdf' = -(x/v) pdf; f pdf integrable, so no boundary limits); (2) Fubini over coordinate j and (1)."),
    terms=(),
    lean_identity="""
(∀ (v : NNReal) (f f' : ℝ → ℝ), (∀ x, HasDerivAt f (f' x) x) → ∀ (C : ℝ) (q : ℕ),
    (∀ x, |f x| ≤ C * (1 + |x|) ^ q) → (∀ x, |f' x| ≤ C * (1 + |x|) ^ q) →
    ∫ x, x * f x ∂(gaussianReal 0 v) = v * ∫ x, f' x ∂(gaussianReal 0 v)) ∧
(∀ (k : ℕ) (j : Fin k) (f : (Fin k → ℝ) → ℝ) (f' : (Fin k → ℝ) → (Fin k → ℝ) →L[ℝ] ℝ),
    (∀ x, HasFDerivAt f (f' x) x) → ∀ (C : ℝ) (q : ℕ),
    (∀ x, |f x| ≤ C * (1 + ‖x‖) ^ q) → (∀ x, |f' x (Pi.single j 1)| ≤ C * (1 + ‖x‖) ^ q) →
    ∫ ξ, ξ j * f ξ ∂(Programs.stdPi k) = ∫ ξ, f' ξ (Pi.single j 1) ∂(Programs.stdPi k))
""",
)

NETSOR_TRANSPOSE_ZDOT = Claim(
    name="netsor_transpose_zdot",
    used_by=("validation (tests/test_programs_stein_k4.py): Yang's Ż formula for the limit of "
             "`netsor_transpose_master_theorem`, and when the gradient-independence assumption (GIA) holds"),
    statement=("Yang's Ż formula for NETSOR⊤ programs of class FwdThenBwd (limit of "
               "`netsor_transpose_master_theorem`): each matrix used at most once forward, then at most once "
               "transposed, which is why ξ_s = Ẑ_s/a*_s is an independent standard coordinate and ∂/∂ξ_s with the "
               "others fixed is Yang's ∂/∂Ẑ_s. Yang's general formula sums over several correlated forward uses of "
               "one matrix (a weight at several positions or batch items); that case is not covered here. Hypotheses: every φ_m pseudo-Lipschitz and differentiable "
               "everywhere (excludes relu); t a transposed use of the matrix whose forward use is s < t. "
               "Let F_t(ξ) = x̃^t(Z(ξ)) = σ_t φ_t(Z), Z = `Programs.phiT t θ* ξ`, ξ ~ N(0, I_t). Then "
               "(1) b*_t = a*_s E[∂F_t/∂ξ_s] / (a*_s)² (always; Stein on Z_s = a*_s ξ_s); "
               "(2) if a*_s ≠ 0, b*_t = E[∂F_t/∂ξ_s] / a*_s = E[∂x̃^t/∂Ẑ_s], Ẑ_s = Z_s = a*_s ξ_s, total "
               "derivative through every later coordinate. So the Ż term b*_t x̃^s = σ_s σ_t E[∂φ_t/∂Ẑ_s] φ_s, "
               "Yang's σ_W² E[∂x^t/∂Ẑ^(Wx)] x^s when both uses carry the same σ_W. GIA at t (b*_t = 0) iff "
               "E[∂F_t/∂ξ_s] = 0; "
               "(3) b*_t = 0 if F_t does not depend on ξ_s (backward signal independent of the forward output, "
               "e.g. a fresh readout); (4) b*_t = σ_t if φ_t(u) = u_s (loss ½‖h‖² on the output h of the "
               "forward use: GIA fails)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) → (∀ k, Differentiable ℝ (φ k)) →
  ∀ (s t : ℕ) (hst : s < t), mat s = mat t → tr t = true → Programs.FwdThenBwd mat tr (t + 1) →
    (Programs.thetaStar mat tr σ φ (t + 1) (Fin.last t)).2
        = (Programs.thetaStar mat tr σ φ t ⟨s, hst⟩).1
            * (∫ ξ, fderiv ℝ (fun ξ' => Programs.inp σ φ t t
                  (Programs.phiT mat σ φ t (Programs.thetaStar mat tr σ φ t) ξ')) ξ (Pi.single ⟨s, hst⟩ 1)
                ∂(Programs.stdPi t))
            / (Programs.thetaStar mat tr σ φ t ⟨s, hst⟩).1 ^ 2 ∧
    ((Programs.thetaStar mat tr σ φ t ⟨s, hst⟩).1 ≠ 0 →
      (Programs.thetaStar mat tr σ φ (t + 1) (Fin.last t)).2
        = (∫ ξ, fderiv ℝ (fun ξ' => Programs.inp σ φ t t
              (Programs.phiT mat σ φ t (Programs.thetaStar mat tr σ φ t) ξ')) ξ (Pi.single ⟨s, hst⟩ 1)
            ∂(Programs.stdPi t))
          / (Programs.thetaStar mat tr σ φ t ⟨s, hst⟩).1) ∧
    ((∀ (ξ : Fin t → ℝ) (c : ℝ),
        Programs.inp σ φ t t (Programs.phiT mat σ φ t (Programs.thetaStar mat tr σ φ t)
          (Function.update ξ ⟨s, hst⟩ c))
          = Programs.inp σ φ t t (Programs.phiT mat σ φ t (Programs.thetaStar mat tr σ φ t) ξ)) →
      (Programs.thetaStar mat tr σ φ (t + 1) (Fin.last t)).2 = 0) ∧
    ((Programs.thetaStar mat tr σ φ t ⟨s, hst⟩).1 ≠ 0 → (∀ u : Fin t → ℝ, φ t u = u ⟨s, hst⟩) →
      (Programs.thetaStar mat tr σ φ (t + 1) (Fin.last t)).2 = σ t)
""",
)

NETSOR_USED_ONCE_FROM_REUSE = Claim(
    name="netsor_used_once_from_reuse",
    used_by=("consistency: `netsor_master_theorem` (area Limits, matrices used once) is a special case of "
             "`netsor_reuse_master_theorem`"),
    statement=("For a NETSOR program whose first k instructions use distinct matrices (φ pseudo-Lipschitz): "
               "(1) at every width n the G-vars of the nested presentation (`Limits.gvars` under `Limits.progLaw`) "
               "and of the flat one (`Programs.gvarsR` under `Programs.matsLaw`) have the same law (the first k "
               "matrices of the flat family, nested, have law `progLaw`: disjoint coordinates of an iid family "
               "are independent, each matrix has iid N(0,1) entries); (2) `Programs.limStage k` is diagonal with "
               "diagonal √(progVar) (the limit G-vars are independent N(0, progVar)); (3) "
               "E ψ(limStage k ξ) = gaussIter k (progVar k) ψ; (4) hence `Limits.netsor_master` follows from "
               "`Programs.netsor_master_reuse`, whose nondegeneracy hypothesis is vacuous here."),
    terms=(),
    lean_identity="""
∀ (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  (∀ {M : ℕ} (mat : ℕ → Fin M) (k : ℕ), (∀ s j, s < j → j < k → mat s ≠ mat j) →
    (∀ n : ℕ, (Limits.progLaw n k).map (Limits.gvars σ φ n k)
        = (Programs.matsLaw M n).map (Programs.gvarsR mat σ φ n k)) ∧
    Programs.limStage mat σ φ k
      = (fun a b => if a = b then (NNReal.sqrt (Limits.progVar σ φ k a) : ℝ) else 0) ∧
    (∀ (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
      ∫ ξ, ψ (Programs.mv (Programs.limStage mat σ φ k) ξ) ∂(Programs.stdPi k)
        = Limits.gaussIter k (Limits.progVar σ φ k) ψ)) ∧
  (∀ k (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Limits.progLaw n k {ω | ε ≤ |(∑ i, ψ (Limits.gvars σ φ n k ω i)) / n
        - Limits.gaussIter k (Limits.progVar σ φ k) ψ|}) Filter.atTop (nhds 0))
""",
)

_PROGRAM_G = ("Program (`Programs.gvarsT`, any `tr`): M square n x n matrices with iid N(0, 1) entries "
              "(`Programs.matsLaw`); instruction k computes g^k = `Ops.linear (σ_k/√n) W_(mat k) x^k` or, when "
              "`tr k`, g^k = `Ops.linearT (σ_k/√n) W_(mat k) x^k`, x^k_j = φ_k(g^0_j, ..., g^(k-1)_j). General "
              "NETSOR⊤: each matrix may be used any number of times forward and transposed, in any order (one SGD "
              "step: W forward, Wᵀ, W forward again; forward and backward passes on a batch of inputs; weight tying "
              "with transposes).")

NETSOR_GENERAL_RESAMPLE_LAW = Claim(
    name="netsor_general_resample_law",
    used_by=("validation (tests/test_claims_programs.py): the exact finite-width structure of general NETSOR⊤ "
             "programs (training steps at init, batches through forward and backward passes); part (I) of the "
             "general master theorem"),
    statement=("Exact resampling for general NETSOR⊤ at EVERY width n (no limit, no nondegeneracy, no class "
               "restriction). " + _PROGRAM_G + " Hypothesis: every φ_k measurable. Then the joint law of the first "
               "k G-vars equals the law of the resampled program `Programs.resGen` driven by an n x k iid N(0, 1) "
               "array e. Construction: the uses of each matrix W split into two classes (forward, transposed); "
               "within a class the inputs x̃ = σ x are Gram-Schmidt orthonormalised (directions q_s, Euclidean unit, "
               "or 0); use s reveals the answer a_s = Π_opp W q_s (forward) or Π_opp Wᵀ q_s (transposed), Π_opp "
               "projecting out the directions of the EARLIER uses of the opposite class; the revealed column is "
               "W q_s = a_s + Σ_t ⟨a_t, q_s⟩ q_t (t earlier uses of the opposite class: the finite-n Ż term) and "
               "g^k = Σ_s L_ks (W q_s), L the Cholesky coefficients of the inputs within the class "
               "(`Programs.Fprog`). The resampled program replaces a_s by Π_opp e^s (0 if the input's residual is 0) "
               "(`Programs.ansS`). Proof: induction over instructions with the invariant (answers, unrevealed part "
               "Π_Y W Π_X) =d (resampled answers, unrevealed part of an independent copy); one step is rank-one "
               "conditioning (W q ~ N(0, I) independent of W (I - q qᵀ), `Programs.rank_one`, for a forward use; "
               "Wᵀ q independent of (I - q qᵀ) W, `Programs.col_rest`, for a transposed use) and the unrevealed part "
               "after the step is that of W (I - q qᵀ) or (I - q qᵀ) W (`Programs.Ustep_Umat_fwd`, "
               "`Programs.Ustep_Umat_bwd`). Gaussian weights are assumed."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, Measurable (φ k)) →
  ∀ n k : ℕ, (Programs.matsLaw M n).map (Programs.gvarsT mat tr σ φ n k)
      = (Limits.weightLaw n k).map (Programs.resGen mat tr σ φ (n := n) k)
""",
)

NETSOR_GENERAL_MASTER_THEOREM = Claim(
    name="netsor_general_master_theorem",
    used_by=("validation (tests/test_claims_programs.py): the Tensor Programs master theorem for general NETSOR⊤ "
             "programs at init: a training step (W forward, Wᵀ backward, W forward again on an input that depends "
             "on the backward pass), forward and backward passes on a batch (each matrix used several times in each "
             "direction), weight tying with transposes. Contains `netsor_reuse_master_theorem` and "
             "`netsor_transpose_master_theorem` (`netsor_general_special_cases`)"),
    statement=("Master theorem for general NETSOR⊤ programs, in probability, with NO nondegeneracy hypothesis. "
               + _PROGRAM_G + " Hypothesis: every φ_k pseudo-Lipschitz. Degenerate programs are included (round 2 "
               "assumed `Programs.NonDegenerateG`: every use of a matrix used again has a nonzero limit pivot; a "
               "hypothesis of that proof only, now dropped): (a) a batch containing the same input twice, or two "
               "inputs whose limit features coincide, or x and -x, followed by another use of the matrix; (b) a "
               "backward input with limit 0 (a zero input) followed by another use of the matrix; (c) linear-span "
               "cases such as linear activations or inputs x^b = c x^a. Then for every pseudo-Lipschitz ψ and "
               "ε > 0: P(|(1/n) Σ_i ψ(g^0_i, ..., g^(K-1)_i) − E ψ(Z)| >= ε) -> 0, where Z = `Programs.zG K θ* ξ`, "
               "ξ ~ N(0, I_K): the limit row map with state (Z_s, dir_s) and limit parameters θ* "
               "(`Programs.thetaStarG`): Z_k = Σ_(s<k, same class) L*_ks γ_s + L*_kk ξ_k + Σ_(t<k, opposite class) "
               "c*_tk dir_t, γ_s = λ_s (L*_ss ξ_s + Σ_(t<s, opposite) c*_ts dir_t), dir_k = λ_k (x̃^k − Σ_(u<k, "
               "same) L*_ku dir_u) (the limit Gram-Schmidt direction), λ_k = 1/L*_kk for a use whose matrix is used "
               "again (0⁻¹ = 0: a zero pivot gives γ = dir = 0, and every later coefficient L*_jk = (…)/0 = 0), L* "
               "the Cholesky factor of the limit Gram matrix of the inputs within each class (forward or transposed "
               "uses of one matrix), and the Ż coefficients c*_tk = E[ξ_t res_k(Z)] (res_k = x̃^k − Σ L*_ku dir_u the "
               "limit Gram-Schmidt residual of x̃^k; Stein form `netsor_moment_zdot_stein`). Z is in general not "
               "jointly Gaussian (a nonzero c*_tk alone does not make it non-Gaussian). Proof: the program is the moment-free case of NETSOR⊤+ "
               "(`Programs.gvarsT_eq_genX`; the limit row maps agree, `Programs.zG_eq_genX`), whose master theorem "
               "holds under rank stability (`netsor_moment_master_theorem`), and moment-free programs are rank "
               "stable (`netsor_rank_stability`: a zero limit pivot forces an exact linear relation between the "
               "inputs at every width). The NETSOR⊤+ proof: exact resampling (`netsor_general_resample_law`); the "
               "resampled program is the row map applied to the rows of the driving array with empirical "
               "parameters (every n, no hypothesis); the row map is locally uniformly pseudo-Lipschitz in "
               "(parameters, row); the empirical parameters converge in probability by induction "
               "(`Programs.GenX.thetaHatGM_cvp_deg`: at a zero limit pivot the empirical pivot is 0, so both "
               "quotients are x/0 = 0); the LLN with a random parameter. Gaussian weights, square n x n matrices; "
               "no rate. (Round 2's direct proof, `Programs.netsorGen_master`, under NonDegenerateG, is kept.)"),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {Ws | ε ≤ |(∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n
                  - ∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ)
                      ∂(Programs.stdPi K)|})
      Filter.atTop (nhds 0)
""",
)

NETSOR_GENERAL_SPECIAL_CASES = Claim(
    name="netsor_general_special_cases",
    used_by=("consistency: `netsor_reuse_master_theorem` (no transposes) and `netsor_transpose_master_theorem` "
             "(class FwdThenBwd) are special cases of `netsor_general_master_theorem`"),
    statement=("Every φ_k pseudo-Lipschitz; no nondegeneracy hypothesis. (1) No transposes (tr ≡ false): the executed programs coincide "
               "(`gvarsT` with tr ≡ false is `gvarsR`) and the general limit row map IS the stage-2 linear map at "
               "every Gaussian row, `zG K θ*` ξ = `limStage K` ξ, zero pivots allowed (`Programs.zG_false_free`: "
               "without transposes every Ż term vanishes, γ_s = ξ_s for a nonzero pivot, and a zero pivot s makes "
               "every later coefficient L*_ks of its matrix (…)/0 = 0, so the term L*_ks γ_s vanishes on both "
               "sides); so the general theorem restricted to tr ≡ false is `netsor_reuse_master_theorem`. (2) Class "
               "FwdThenBwd: the general limit row map IS the stage-3 limit, `zG K θ*` ξ = `phiT K θ*` ξ at every "
               "Gaussian row (`Programs.zG_eq_phiT`, a direct computation: the Ż term c*_sk λ_s x̃^s of a transposed "
               "use k of the matrix used forward at s equals stage 3's b*_k x̃^s, since c*_sk = E[ξ_s x̃^k], "
               "λ_s = 1/a*_s and Z_s = a*_s ξ_s give b*_k = E[Z_s x̃^k]/E[(x̃^s)²] = c*_sk / a*_s; both are 0 when "
               "a*_s = 0). Round 2 identified the two limits only for test averages, through the uniqueness of "
               "limits in probability, which needed both NonDegenerateT and NonDegenerateG."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  (∀ (K : ℕ),
    (∀ n, Programs.gvarsT mat (fun _ => false) σ φ n K = Programs.gvarsR mat σ φ n K) ∧
    ∀ ξ, Programs.zG mat (fun _ => false) σ φ K (Programs.thetaStarG mat (fun _ => false) σ φ K K) ξ
      = Programs.mv (Programs.limStage mat σ φ K) ξ) ∧
  (∀ (tr : ℕ → Bool) (K : ℕ), Programs.FwdThenBwd mat tr K →
    ∀ ξ, Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ
      = Programs.phiT mat σ φ K (Programs.thetaStar mat tr σ φ K) ξ)
""",
)

NETSOR_HYPOTHESES_SATISFIABLE = Claim(
    name="netsor_hypotheses_satisfiable",
    used_by=("historical: non-vacuity of round 2's nondegeneracy hypotheses (`NonDegenerateG`, `NonDegenerateT`), "
             "which the master theorems no longer assume (`netsor_general_master_theorem`, "
             "`netsor_transpose_master_theorem`); (2) is the witness cited by `netsor_transpose_master_theorem` that "
             "GIA fails on a program of "
             "class FwdThenBwd; no engine reader"),
    statement=("(1) `NonDegenerateG` holds for a program OUTSIDE the class FwdThenBwd: one matrix W used forward, then "
               "transposed, then forward again (g0 = W 1, g1 = Wᵀ 1, g2 = W x² with x² = φ_2(g0, g1) any input, e.g. "
               "g2 = W Wᵀ 1), whenever σ_0, σ_1 ≠ 0 (the reused uses have constant inputs, so their limit pivots are "
               "|σ_0|, |σ_1|). (2) GIA fails on a program of class FwdThenBwd whenever σ_2 ≠ 0: "
               "the linear backprop program g0 = W0 1, g1 = W1 g0, g2 = W1ᵀ g1 (loss ½‖g1‖² through W1) is of class "
               "FwdThenBwd, satisfies `NonDegenerateT` (σ_0, σ_1 ≠ 0; historical: round 2's hypothesis, no longer "
               "assumed by `netsor_transpose_master_theorem`), and its Ż coefficient is b*_2 = σ_2, which GIA sets "
               "to 0. "
               "Witnesses with more reuse need the limit pivots computed (here they are explicit)."),
    terms=(),
    lean_identity="""
(∀ (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ), (∀ v, φ 0 v = 1) → (∀ v, φ 1 v = 1) → σ 0 ≠ 0 → σ 1 ≠ 0 →
    Programs.NonDegenerateG (fun _ => (0 : Fin 1)) (fun k => decide (k = 1)) σ φ 3 ∧
      ¬ Programs.FwdThenBwd (fun _ => (0 : Fin 1)) (fun k => decide (k = 1)) 3) ∧
(∀ (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ), (∀ v, φ 0 v = 1) → (∀ v, φ 1 v = v 0) → (∀ v, φ 2 v = v 1) →
    σ 0 ≠ 0 → σ 1 ≠ 0 →
    Programs.FwdThenBwd (fun k => if k = 0 then (0 : Fin 2) else 1) (fun k => decide (k = 2)) 3 ∧
      Programs.NonDegenerateT (fun k => if k = 0 then (0 : Fin 2) else 1) (fun k => decide (k = 2)) σ φ 3 ∧
      (Programs.thetaStar (fun k => if k = 0 then (0 : Fin 2) else 1) (fun k => decide (k = 2)) σ φ 3
        (Fin.last 2)).2 = σ 2)
""",
)

_PROGRAM_M = ("NETSOR⊤+ program (`Programs.GenX.gvarsT` with the input map `Programs.GenX.xM σ φ ψ`): as in general "
              "NETSOR⊤ (M square n x n matrices with iid N(0, 1) entries, `Programs.matsLaw`; g^k = "
              "`Ops.linear (1/√n) W_(mat k) x̃^k` or `Ops.linearT (1/√n) W_(mat k) x̃^k` when `tr k`), with scalar "
              "moments: m_b = (1/n) Σ_i ψ_b(m_0, ..., m_(b-1); g^0_i, ..., g^(b-1)_i) (`Programs.GenX.momF`; a moment "
              "may use earlier moments), and inputs x̃^k_j = σ_k φ_k(m_0, ..., m_(k-1); g^0_j, ..., g^(k-1)_j): the "
              "earlier moments enter the nonlinearities as coefficients (the output of a network and its loss "
              "derivative in a training step, inner products ⟨x, x̄⟩_n of a weight update, normalisations).")

NETSOR_MOMENT_MASTER_THEOREM = Claim(
    name="netsor_moment_master_theorem",
    used_by=("validation (tests/test_claims_programs.py): the Tensor Programs master theorem for NETSOR⊤+ programs, "
             "the class that expresses SGD training steps at finite width (moments carry the output, the loss "
             "derivative and the inner products of a weight update): instance `netsor_mlp_sgd_step_limit`"),
    statement=("Master theorem for NETSOR⊤+, in probability, with convergence of the moments. " + _PROGRAM_M + " "
               "Hypotheses: φ and ψ jointly pseudo-Lipschitz in (moments, row) (`Programs.GenX.JointPL`; a product "
               "of a moment and a pseudo-Lipschitz function of the row is; a division by a moment is not, so "
               "normalisations need ε > 0 or a separate argument); `Programs.GenX.RankStableG … K` (a pivot-wise, "
               "in-probability form of Yang's rank stability: one-directional, in probability, and only for the "
               "pivots the proof divides by): every use u of a matrix used again before K whose limit pivot "
               "(`cholRec` u u of the stage-u limit Gram matrix within u's class, the moments read from the limit "
               "parameters) is ZERO has a zero empirical pivot (`Programs.GenX.empPivot`: its input lies exactly in "
               "the span of the inputs of the earlier uses of its class) with probability -> 1. Nonzero limit "
               "pivots are unconstrained, so round 2's `GenX.NonDegenerateG` (no zero limit pivot) implies it; "
               "programs whose inputs do not read the moments satisfy it, and so do programs whose zero-pivot uses "
               "and the earlier uses of their classes do not read the moments (`netsor_rank_stability`). Not "
               "covered: a zero limit pivot with a nonzero empirical pivot, which needs the zero-pivot use or an "
               "earlier use of its class to read the moments and to leave the span only through a moment-dependent "
               "term that vanishes in the limit (the moment itself need not tend to 0: e.g. x^u = x^s + m v with "
               "m = (1/n) Σ_i g_i -> 0, or x^u = x^s + (m − 1) v with m -> 1, or x^s = w + m v with x^u = w); "
               "there the stated "
               "limit still holds numerically (tests/test_claims_programs.py), and Yang (TP IV Thm 7.4, citing TP "
               "III Thm E.15) states the theorem without rank stability for nonlinearities pseudo-Lipschitz in the "
               "moments too, but this proof does not cover it (the empirical Gram-Schmidt coefficients do not "
               "converge there); `netsor_moment_master_stable` covers it for mean-square stable nonlinearities and "
               "test functions of degree 1, with no rank hypothesis. Then (1) for every pseudo-Lipschitz f and ε > 0: "
               "P(|(1/n) Σ_i f(g^0_i, ..., g^(K-1)_i) − "
               "E f(Z)| >= ε) -> 0 with Z = `Programs.GenX.zG K θ* ξ`, ξ ~ N(0, I_K), the limit row map of "
               "`netsor_general_master_theorem` whose parameters θ* (`Programs.GenX.thetaStarG`) carry a fifth slot "
               "with the limit moments; (2) every moment m_b, b <= K (m_K uses all K G-vars), converges in probability "
               "to m*_b = E ψ_b(m*_0, ..., m*_(b-1); Z^(b)), Z^(b) the stage-b limit row map (the limit moments are "
               "the Gaussian expectations at the earlier limit moments). Proof: as an input map the moments make "
               "the program a general NETSOR⊤ program with an abstract measurable input map, so exact resampling "
               "holds (`Programs.GenX.resampleGen_law`, every n); the resampled program is the row map with the "
               "empirical parameters AND the stored moments are the empirical moments of the row map's G-vars "
               "(`Programs.GenX.rowInv_succ`, every n, no hypothesis); every coordinate of the row map is locally "
               "uniformly pseudo-Lipschitz in (parameters incl. moments, row) (`Programs.GenX.locPL_stGM`); the "
               "empirical parameters and moments converge by induction (`Programs.GenX.thetaHatGM_cvp_deg`: at a "
               "zero limit pivot, on the event of probability -> 1 where the empirical pivot vanishes, both the "
               "empirical and the limit Cholesky quotients and inverse pivots are x/0 = 0, `Programs.cholRec_cvp_deg`; "
               "the row map's empirical pivot has the law of the executed program's, "
               "`Programs.GenX.rowPivot_measure`); the LLN with a random parameter. Gaussian weights, square n x n "
               "matrices, fixed number of instructions; no rate."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ →
  ∀ (K : ℕ), Programs.GenX.RankStableG mat tr σ φ ψ K →
  (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws i)) / n
                  - ∫ ξ, f (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ)
                      ∂(Programs.stdPi K)|})
      Filter.atTop (nhds 0)) ∧
  (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {Ws | ε ≤ |Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b
                  - ∫ ξ, ψ b (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG mat tr σ φ ψ K b) 4 c c)
                      (Programs.GenX.zG mat tr σ φ b (Programs.GenX.thetaStarG mat tr σ φ ψ K b) ξ)
                      ∂(Programs.stdPi b)|})
      Filter.atTop (nhds 0))
""",
)

NETSOR_RANK_STABILITY = Claim(
    name="netsor_rank_stability",
    used_by=("the hypothesis `RankStableG` of `netsor_moment_master_theorem`: with it the general NETSOR⊤ master "
             "theorem (moment-free) needs no nondegeneracy hypothesis (`netsor_general_master_theorem`, "
             "`netsor_reuse_master_theorem`, `netsor_transpose_master_theorem`)"),
    statement=("Rank stability of NETSOR⊤+ programs (" + "φ and ψ jointly pseudo-Lipschitz, horizon K). (1) "
               "`Programs.GenX.NonDegenerateG … K` implies `Programs.GenX.RankStableG … K` (it excludes the zero "
               "limit pivots that rank stability constrains). (2) If every use u < K with a zero limit pivot, and "
               "every earlier use of its class, has an input that does not read the moments "
               "(`Programs.GenX.DegMomentFree`; the other inputs may read them), then the input of every such u is "
               "EXACTLY a fixed linear combination of the inputs of the earlier uses of its class: there are "
               "coefficients β, independent of the width and of the matrices, with x̃^u_j = Σ_(s<u, same class) "
               "β_s x̃^s_j for every n, every draw of the matrices and every row j; hence its empirical pivot is 0 at "
               "every width, and `RankStableG … K` holds. (3) In particular programs whose inputs never read the "
               "moments (`Programs.GenX.MomentFree φ`: general NETSOR⊤; moments may still be computed as outputs) "
               "are rank stable at every horizon. Proof of (2), strong induction on u: the earlier zero-pivot uses "
               "are exact (induction hypothesis), so their empirical pivots are 0 (Gram-Schmidt for a positive "
               "semidefinite form, `Programs.pivot_zero_of_span`) and the master theorem holds at stage u "
               "(`Programs.GenX.netsorGenM_master_deg`); an exact earlier use k has g^k = Σ β_s g^s at every width "
               "(the executed op is linear; one matrix and orientation per class), and averaging "
               "(g^k − Σ β_s g^s)², identically 0, gives the same relation for the limit row map at every Gaussian "
               "row (continuity; the Gaussian charges open sets); so every row of the executed program is a value "
               "of the limit row map (`Programs.GenX.rowmap_surj`: solve coordinate by coordinate, a nonzero pivot "
               "makes coordinate k affine in ξ_k with slope L*_kk); a zero limit pivot of u makes the limit input of "
               "u a fixed combination of the earlier limit inputs of its class at every Gaussian row "
               "(`Programs.GenX.limit_span_of_pivot_zero`: Gram-Schmidt in L² with zero pivots, the residual is "
               "continuous with zero mean square, the directions are combinations of the inputs); at the rows of "
               "the executed program the inputs (not reading the moments) are these limit inputs, which gives the "
               "exact relation. Not covered: zero-pivot uses whose inputs read a moment (see "
               "`netsor_moment_master_theorem`)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → ∀ (K : ℕ),
    (Programs.GenX.NonDegenerateG mat tr σ φ ψ K → Programs.GenX.RankStableG mat tr σ φ ψ K) ∧
    (Programs.GenX.DegMomentFree mat tr σ φ ψ K →
      (∀ u < K, Programs.cholRec (Programs.cls mat tr)
          (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) u u = 0 →
        ∃ β : ℕ → ℝ, ∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ) (j : Fin n),
          Programs.GenX.xin (Programs.GenX.xM σ φ ψ) (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n u Ws) u j
            = ∑ s : Fin u, if Programs.cls mat tr s = Programs.cls mat tr u then
                β s * Programs.GenX.xin (Programs.GenX.xM σ φ ψ)
                  (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n u Ws) s j else 0) ∧
      Programs.GenX.RankStableG mat tr σ φ ψ K) ∧
    (Programs.GenX.MomentFree φ → Programs.GenX.RankStableG mat tr σ φ ψ K)
""",
)

NETSOR_RANK_STABILITY_GENERAL = Claim(
    name="netsor_rank_stability_general",
    used_by=("TP3's rank stability (`thm:rankstabilitymain`) and TP1/TP2's zero stability "
             "(`lemma:zerofunStability`) for any vectors of a general NETSOR⊤ program (docs/formalization.md, L4 "
             "coverage, G4)"),
    statement=("Exact at every width and draw. (1) NETSOR⊤+ (φ, ψ jointly pseudo-Lipschitz) whose zero-limit-pivot "
               "uses and the earlier uses of their classes do not read the moments (`Programs.GenX.DegMomentFree`): "
               "(a) every executed G-var row is a limit row zG K θ* ξ; (b) rank stability: for continuous y, "
               "f_1..f_m of the G-var row, Z^y = Σ b_i Z^(f_i) a.s. implies y = Σ b_i f_i at every row; (c) zero "
               "stability: f >= 0 pseudo-Lipschitz whose average tends to 0 in probability (weaker than Yang's a.s. "
               "hypothesis, so the theorem is stronger) vanishes at every row. (2) (b) and (c) for general NETSOR⊤ "
               "(pseudo-Lipschitz φ), where y, f_i cover G-vars, inputs and other vectors. Proof: zero-pivot uses "
               "are exact (`Programs.GenX.exact_of_momentFree`), so their G-var relation holds at every limit row "
               "(master theorem on the squared residual, continuity), then `Programs.GenX.rowmap_surj`; a "
               "continuous function vanishing a.e. on the limit rows vanishes on all. Z is Lean's (G3); "
               "discontinuous y, f are not covered."),
    terms=(),
    lean_identity="""
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → ∀ (K : ℕ), Programs.GenX.DegMomentFree mat tr σ φ ψ K →
    (∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ) (j : Fin n), ∃ ξ,
      Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ
        = Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws j) ∧
    (∀ (m : ℕ) (y : (Fin K → ℝ) → ℝ) (f : Fin m → (Fin K → ℝ) → ℝ) (b : Fin m → ℝ),
      Continuous y → (∀ i, Continuous (f i)) →
      (∀ᵐ ξ ∂(Programs.stdPi K), y (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ)
          = ∑ i, b i * f i (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ)) →
      ∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ) (j : Fin n),
        y (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws j)
          = ∑ i, b i * f i (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws j)) ∧
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → (∀ x, 0 ≤ f x) →
      (∀ (ε : ℝ), 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw M n
          {Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws i)) / n|})
          Filter.atTop (nhds 0)) →
      ∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ) (j : Fin n),
        f (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws j) = 0)) ∧
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) → ∀ (K : ℕ),
  (∀ (m : ℕ) (y : (Fin K → ℝ) → ℝ) (f : Fin m → (Fin K → ℝ) → ℝ) (b : Fin m → ℝ),
    Continuous y → (∀ i, Continuous (f i)) →
    (∀ᵐ ξ ∂(Programs.stdPi K), y (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ)
        = ∑ i, b i * f i (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ)) →
    ∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ) (j : Fin n),
      y (Programs.gvarsT mat tr σ φ n K Ws j) = ∑ i, b i * f i (Programs.gvarsT mat tr σ φ n K Ws j)) ∧
  (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → (∀ x, 0 ≤ f x) →
    (∀ (ε : ℝ), 0 < ε → Filter.Tendsto (fun n => Programs.matsLaw M n
        {Ws | ε ≤ |(∑ i, f (Programs.gvarsT mat tr σ φ n K Ws i)) / n|}) Filter.atTop (nhds 0)) →
    ∀ (n : ℕ) (Ws : Programs.Idx M n → ℝ) (j : Fin n), f (Programs.gvarsT mat tr σ φ n K Ws j) = 0)
""",
)

NETSOR_MOMENT_MASTER_STABLE = Claim(
    name="netsor_moment_master_stable",
    used_by=("the NETSOR⊤+ master theorem with NO rank or nondegeneracy hypothesis for the nonlinearities of training "
             "programs (`netsor_mlp_sgd_step_limit_free`, `netsor_mlp_t_steps_free`), including the degenerate uses "
             "that read a moment, which `netsor_moment_master_theorem` needs rank stability for"),
    statement=("Master theorem for NETSOR⊤+ with mean-square stable nonlinearities, in probability, with NO rank or "
               "nondegeneracy hypothesis. " + _PROGRAM_M + " Hypotheses (none on the joint regularity of ψ in "
               "the moments): every input nonlinearity φ_k (k < K) is mean-square stable at the limit "
               "moments m* (`Programs.GenX.MsStab`, m*_b = `Programs.GenX.momStar … K b` = E ψ_b(m*_(<b); Z^(b))): "
               "φ_k(m*; ·) is pseudo-Lipschitz and, for every width-indexed array G obeying the master theorem with "
               "a pseudo-Lipschitz limit row map (`Programs.GenX.Good`), every array G' whose columns are close to "
               "G's in mean square in probability, and every moment vector m → m* in probability, "
               "φ_k(m; G'_i) − φ_k(m*; G_i) → 0 in mean square in probability; and every moment nonlinearity ψ_b "
               "(b <= K) has stable averages (`Programs.GenX.AvgStab`: (1/n) Σ_i ψ_b(m; G'_i) − (1/n) Σ_i ψ_b(m*; G_i) "
               "-> 0 in probability under the same conditions). The class (`Degenerate/FrozenStab.lean`) contains "
               "every Lipschitz function of the row (`msStab_lip`) and is closed under sums and differences, "
               "Lipschitz compositions (`msStab_comp`), coefficients continuous in the moments (`msStab_smul`) and "
               "products with a BOUNDED stable factor (`msStab_mul_bdd`, by truncation and empirical uniform "
               "integrability); products of two stable functions have stable averages (`avgStab_mul`). E.g. "
               "ℓ'(m) v act'(h) with act' bounded Lipschitz and ℓ' continuous, act(h̄ − η m g act'(h)) with act "
               "Lipschitz, inner products ⟨x, x̄⟩_n of such inputs. A product of two unbounded G-vars as an input "
               "(x = g g') is not in the class. Then (1) for every test function f pseudo-Lipschitz of DEGREE 1 "
               "(|f(u) − f(u')| <= L (1 + ‖u‖ + ‖u'‖) ‖u − u'‖: second moments and inner products of G-vars "
               "included) and ε > 0: P(|(1/n) Σ_i f(g^0_i, ..., g^(K-1)_i) − E f(Z)| >= ε) -> 0, Z = "
               "`Programs.GenX.zG K θ* ξ` the limit row map of `netsor_moment_master_theorem`; (2) every moment m_b "
               "(b <= K) converges in probability to m*_b. Higher-degree test functions are not covered (the "
               "comparison below controls G-var differences in mean square only). Proof: the FROZEN program (every "
               "moment in the inputs replaced by its limit value, `Programs.GenX.phiFrozen`) is moment-free, hence "
               "rank stable (`netsor_rank_stability`), so its master theorem holds at every stage "
               "(`Programs.GenX.good_frozen`; its G-vars read ψ only through inputs that ignore it, so it is also the "
               "frozen program of ψ frozen at m*, `Programs.GenX.psiFrozen`, jointly pseudo-Lipschitz as each "
               "ψ_b(m*; ·) is), and it has the same limit parameters (`Programs.GenX.thetaStar_frozen`: "
               "the original limit row map reads the moments from the limit parameters, which are m*). On the same "
               "matrices the original program's G-vars stay within o(1) of the frozen program's in mean square in "
               "probability (`Programs.Stab.gvars_msClose`, the operator-norm bound discharged), by induction over "
               "instructions with the moments: at instruction k the earlier G-vars are close, so the earlier "
               "moments converge (AvgStab) and the inputs are close (MsStab). Degree-1 test averages then transfer "
               "(`Programs.Stab.avg_limit_transfer`). Gaussian weights, square n x n matrices; no rate."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ),
  (∀ k < K, Programs.GenX.MsStab (φ k) (fun c : Fin k => Programs.GenX.momStar mat tr σ φ ψ K c)) →
  (∀ b ≤ K, Programs.GenX.AvgStab (ψ b) (fun c : Fin b => Programs.GenX.momStar mat tr σ φ ψ K c)) →
  (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws i)) / n
                  - ∫ ξ, f (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ)
                      ∂(Programs.stdPi K)|})
      Filter.atTop (nhds 0)) ∧
  (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
        {Ws | ε ≤ |Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b
                  - Programs.GenX.momStar mat tr σ φ ψ K b|})
      Filter.atTop (nhds 0))
""",
)

_TANH_NOTE = ("Discharged in Lean only for act = tanh: its Lipschitz facts and those of the logistic loss are "
              "`netsor_mlp_tanh_logistic`, and the bound |1 − tanh²| <= 1 on act' is part (2) here; gelu and silu "
              "satisfy the hypotheses mathematically (not formalized); relu is still excluded (act' must be "
              "Lipschitz; relu is treated separately in the NonSmooth area).")

NETSOR_MLP_SGD_STEP_LIMIT_FREE = Claim(
    name="netsor_mlp_sgd_step_limit_free",
    used_by=("validation (tests/test_claims_programs.py, test_mlp_sgd_step_zero_loss_derivative_numeric): one μP "
             "SGD step of an MLP at the infinite-width limit without the pivot hypotheses of "
             "`netsor_mlp_sgd_step_limit`, e.g. the squared loss with target 0 (ℓ'(f) = f, a vanishing limit loss "
             "derivative: the limit pivot of Wᵀ is 0, its empirical pivot is not)"),
    statement=("The program of `netsor_mlp_sgd_step_limit` (one μP SGD step of x ↦ ⟨v, act(W act(U x)/√n)⟩_n, "
               "`Programs.GenX.mlpPhi`, `mlpPsi`). (1) Hypotheses: act, act' (`dact`) and ℓ' (`dl`) Lipschitz and "
               "act' bounded (the logistic or the squared loss). " + _TANH_NOTE + " NOT assumed (round 2 needed them to prove "
               "the limit pivots nonzero): act ≢ 0, act' ≢ 0, ℓ'(0) ≠ 0. Then every degree-1 pseudo-Lipschitz "
               "average of the seven G-vars and every moment m_b (b <= 7; the output after the step f' = m7) "
               "converge in probability to the limit row map values. Proof: the inputs and moments are mean-square "
               "stable at every moment vector (`Programs.GenX.msStab_mlpPhi`, `avgStab_mlpPsi`: δh2 = ℓ'(m4) v act'(h2) "
               "is a continuous coefficient times a bounded stable factor times a coordinate; act(h̄1') a Lipschitz "
               "composition), so `netsor_moment_master_stable` applies. The conclusion is restricted to test functions "
               "of degree 1 (round 2's claim, under its hypotheses, has every degree); act' bounded is new. (2) For act = "
               "tanh: |act'| = |1 − tanh²| <= 1."),
    terms=(),
    lean_identity="""
(∀ (act dact dl : ℝ → ℝ) (ρ s η : ℝ), Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl →
  (∃ B, ∀ x, |dact x| ≤ B) →
  (∀ (f : (Fin 7 → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw 5 n {Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT Programs.GenX.mlpMat
          Programs.GenX.mlpTr (Programs.GenX.xM (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η)
            (Programs.GenX.mlpPsi act dact dl ρ s η)) n 7 Ws i)) / n
        - ∫ ξ, f (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
            (Programs.GenX.mlpPhi act dact dl ρ s η) 7
            (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
              (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 7) ξ)
          ∂(Programs.stdPi 7)|}) Filter.atTop (nhds 0)) ∧
  (∀ b ≤ 7, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw 5 n {Ws | ε ≤ |Programs.GenX.momF (Programs.GenX.mlpPsi act dact dl ρ s η)
        (Programs.GenX.gvarsT Programs.GenX.mlpMat Programs.GenX.mlpTr (Programs.GenX.xM (fun _ => 1)
          (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η)) n 7 Ws) b
        - ∫ ξ, Programs.GenX.mlpPsi act dact dl ρ s η b
            (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr
              (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 b) 4 c c)
            (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
              (Programs.GenX.mlpPhi act dact dl ρ s η) b
              (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
                (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 b) ξ)
          ∂(Programs.stdPi b)|}) Filter.atTop (nhds 0))) ∧
  (∀ x : ℝ, |1 - Real.tanh x ^ 2| ≤ 1)
""",
)

NETSOR_MLP_T_STEPS_FREE = Claim(
    name="netsor_mlp_t_steps_free",
    used_by=("T μP SGD steps of an MLP at the infinite-width limit without the pivot hypotheses of "
             "`netsor_mlp_t_steps`; the executed outputs, `netsor_mlp_t_steps_executed_free` (the program itself is "
             "checked numerically in the round-2 setting, tests/test_claims_programs.py::test_tsteps_limit_numeric)"),
    statement=("The program of `netsor_mlp_t_steps` (T μP SGD steps, U, W and v trained, `Programs.GenX.tPhi`, "
               "`tPsi`). Hypotheses: act, act' (`dact`) and ℓ' (`dl`) Lipschitz and act' bounded. NOT assumed "
               "(round 2 needed them to prove the later-use pivots nonzero): act injective, act bounded, act' never 0, "
               "act' not constant, ℓ' never 0, η ≠ 0. Then every degree-1 pseudo-Lipschitz average of the G-vars and "
               "every moment (the outputs f_0, ..., f_T, the update inner products) converge in probability to the "
               "limit row map values. Proof: the recursively defined inputs h1_t, h2_t, v_t, δh2_t and the moments "
               "are mean-square stable at every moment vector (`Programs.GenX.msStab_tPhi`, `avgStab_tPsi`, by "
               "induction over t), so `netsor_moment_master_stable` applies. Restricted to test functions of degree 1; "
               "act' bounded is new. " + _TANH_NOTE.replace(" is part (2) here", " is `netsor_mlp_sgd_step_limit_free` (2)")),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl →
  (∃ B, ∀ x, |dact x| ≤ B) →
  (∀ (f : (Fin (Programs.GenX.tK T) → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |(∑ i, f
        (Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T) (Programs.GenX.xM (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)) n (Programs.GenX.tK T) Ws i)) / n
      - ∫ ξ, f (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tK T)
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
            (Programs.GenX.tK T)) ξ) ∂(Programs.stdPi (Programs.GenX.tK T))|}) Filter.atTop (nhds 0)) ∧
  (∀ b ≤ Programs.GenX.tK T, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |Programs.GenX.momF
        (Programs.GenX.tPsi act dact dl η T)
        (Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T) (Programs.GenX.xM (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)) n (Programs.GenX.tK T) Ws) b
      - ∫ ξ, Programs.GenX.tPsi act dact dl η T b
          (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T)
            (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)
            (Programs.GenX.tK T) b) 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) b
            (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
              (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) b) ξ)
        ∂(Programs.stdPi b)|}) Filter.atTop (nhds 0))
""",
)

NETSOR_MLP_T_STEPS_EXECUTED_FREE = Claim(
    name="netsor_mlp_t_steps_executed_free",
    used_by=("the EXECUTED network's outputs along T μP SGD steps converge at infinite width without the round-2 pivot "
             "hypotheses (corollary of `netsor_mlp_t_steps_executed` (1) and `netsor_mlp_t_steps_free`)"),
    statement=("The executed network of `netsor_mlp_t_steps_executed` (x ↦ ⟨v, act(W act(U x)/√n)⟩_n trained for T "
               "μP SGD steps on x0 = (1, 0), starting from the program's arrays, `Programs.GenX.tState`). Hypotheses: "
               "act, act' (`dact`) and ℓ' (`dl`) Lipschitz, act' bounded. NOT assumed: act injective, act bounded, act' "
               "never 0, act' not constant, ℓ' never 0, η ≠ 0. Then for every t <= T the executed output after t "
               "steps converges in probability to the limit moment f*_t (the Gaussian expectation of the row map). "
               "Proof: the output is exactly the program's moment f_t at every width (`netsor_mlp_t_steps_executed` "
               "(1), `Programs.GenX.tState_out`), and every moment of the program converges "
               "(`netsor_mlp_t_steps_free`, `Programs.GenX.tExec_out_limit_free`). The output is a moment, so the "
               "degree-1 restriction of `netsor_mlp_t_steps_free` (on test functions of the G-vars) does not apply "
               "to this conclusion."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl →
  (∃ B, ∀ x, |dact x| ≤ B) → ∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |Programs.GenX.netOut act
        (Programs.GenX.tState act dact dl η T Ws t).2.1 (Programs.GenX.tState act dact dl η T Ws t).1
        (Programs.GenX.tState act dact dl η T Ws t).2.2 ![1, 0]
      - ∫ ξ, Programs.GenX.tPsi act dact dl η T (Programs.GenX.outIdx T t)
          (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg (Programs.GenX.thetaStarG
            (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T)
            (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.outIdx T t)
            (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
              (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
              (Programs.GenX.outIdx T t)) ξ)
          ∂(Programs.stdPi (Programs.GenX.outIdx T t))|}) Filter.atTop (nhds 0)
""",
)

NETSOR_FIRST_USE_PIVOT = Claim(
    name="netsor_first_use_pivot",
    used_by=("checking `NonDegenerateG` on concrete programs (`netsor_mlp_sgd_step_limit`): the pivots of first uses"),
    statement=("For the FIRST use u of its class (no earlier use of the same matrix in the same direction) of a "
               "NETSOR⊤+ program with φ jointly pseudo-Lipschitz, the limit pivot is "
               "`cholRec` u u = √(E x̃_u(Z)²) (Z the stage-u limit row map; `Programs.GenX.cholRec_first`), so it is "
               "nonzero iff the limit input x̃_u(Z) is not a.e. zero under ξ ~ N(0, I_u): iff its support has "
               "positive Gaussian measure (`Programs.GenX.pivot_first_ne_iff`); since x̃_u(Z) is continuous and the "
               "Gaussian charges open sets, one point where it is nonzero suffices (`Programs.GenX.pivot_first_ne`). "
               "Pivots of later uses of a class (a residual after projecting out the earlier inputs) are not covered: "
               "they need the limit inputs to be L²-independent."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → ∀ {K u : ℕ}, (∀ t < u, Programs.cls mat tr t ≠ Programs.cls mat tr u) →
    (Programs.cholRec (Programs.cls mat tr)
        (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) u u ≠ 0
      ↔ 0 < Programs.stdPi u (Function.support fun ξ =>
          Programs.GenX.inpM σ φ (Programs.GenX.thetaStarG mat tr σ φ ψ K u) u u
            (Programs.GenX.zG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u) ξ)))
""",
)

NETSOR_MOMENT_ZDOT_STEIN = Claim(
    name="netsor_moment_zdot_stein",
    used_by=("reading the Ż terms of `netsor_moment_master_theorem` / `netsor_general_master_theorem` (the deviation "
             "from gradient independence in training steps) as Yang's E ∂/∂Ẑ, for any number of correlated uses"),
    statement=("Stein form of the limit Ż coefficients of a NETSOR⊤+ program (contains general NETSOR⊤: no moments), "
               "for any number of forward and transposed uses. For an instruction k and an earlier use t of the "
               "opposite class (same matrix, other direction), the limit coefficient c*_tk (slot 2 of the limit "
               "parameters, `Programs.GenX.thetaStarG`) is (1) c*_tk = E[ξ_t res_k(ξ)], ξ ~ N(0, I_k), res_k = "
               "x̃^k(Z) − Σ_(u<k, same class) L*_ku dir_u the limit Gram-Schmidt residual of the input of k as a "
               "function of the Gaussian row (`Programs.GenX.resStar`; φ jointly pseudo-Lipschitz); and (2) when every "
               "φ_a(m; ·) is differentiable in the row, c*_tk = E[∂res_k/∂ξ_t] (multivariate Stein, "
               "`Programs.stein_stdPi_pl`; the row map is differentiable, `Programs.GenX.differentiable_stGM`). The "
               "derivative is TOTAL in ξ_t: it follows ξ_t through every later G-var (all later uses of t's class via "
               "the Cholesky coefficients, and the Ż terms of later uses). Yang's expected-partial formula in "
               "the Gaussian hats is proved by `netsor_zdot_identification` for square programs and "
               "`cdc_plus_zdot_derivative` at real width ratios. GIA at "
               "(t, k): c*_tk = 0 when res_k does not depend on ξ_t (`Programs.GenX.zdotGM_eq_zero_of_indep`). "
               "Excludes non-differentiable φ (relu) in (2)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → ∀ {K k t : ℕ} (htk : t < k), Programs.cls mat tr t = Programs.oppClass mat tr k →
    Programs.GenX.pg (Programs.GenX.thetaStarG mat tr σ φ ψ K (k + 1)) 2 k t
        = ∫ ξ, ξ ⟨t, htk⟩ * Programs.GenX.resStar mat tr σ φ ψ K k ξ ∂(Programs.stdPi k) ∧
      ((∀ a (v : Fin a → ℝ), Differentiable ℝ (φ a v)) →
        Programs.GenX.pg (Programs.GenX.thetaStarG mat tr σ φ ψ K (k + 1)) 2 k t
          = ∫ ξ, fderiv ℝ (Programs.GenX.resStar mat tr σ φ ψ K k) ξ (Pi.single ⟨t, htk⟩ 1) ∂(Programs.stdPi k))
""",
)

NETSOR_YANG_ZDOT = Claim(
    name="netsor_yang_zdot",
    used_by=("reading the Ż terms of `netsor_moment_master_theorem` / `netsor_general_master_theorem` exactly as "
             "Yang's Ż^(Wᵀy) = Σ_j x^j E[∂y/∂Ẑ^(Wx^j)] (and its transposed counterpart), for any number of correlated "
             "uses; with `netsor_moment_zdot_stein`"),
    statement=("NETSOR⊤+ (contains general NETSOR⊤), φ jointly pseudo-Lipschitz, an instruction k < K, and C' the class "
               "opposite to k (the earlier uses of the same matrix in the other direction), all with nonzero limit "
               "pivots L = `Programs.GenX.cholK` (Cholesky factor of the stage-k limit Gram matrix of the inputs). "
               "(1) The directions w_j = `Programs.GenX.yangDir` (forward substitution in L, `yangW`) are dual to the "
               "Gaussian parts Ẑ_i = Σ_s L_is ξ_s of the uses of C': Σ_s L_is w_j(s) = δ_ij, so the derivative along w_j "
               "is ∂/∂Ẑ_j with the other Ẑ_i held fixed. (2) Yang's coefficients a = `Programs.GenX.yangA` (back "
               "substitution) satisfy c*_t = Σ_j a_j L_jt for the limit Ż coefficients c*_tk = `zdotC`. (3) Pointwise in "
               "the Gaussian row, the Ż term of k equals Yang's form: Σ_(t, C') c*_tk dir_t = Σ_(j, C') a_j x̃^j(Z) "
               "(using x̃^j = Σ_s L_js dir_s, the Gram-Schmidt identity of the limit row map). (4) a_j = E[⟨w_j, ξ⟩ "
               "res_k(ξ)] and, if every φ is differentiable in the row, a_j = E[∂res_k/∂w_j] = E[∂res_k/∂Ẑ_j] (Stein, "
               "`netsor_moment_zdot_stein`; res_k the Gram-Schmidt residual of the input of k, `resStar`). The "
               "derivative is total in the row (it follows ξ through every later G-var), which is Yang's convention in "
               "the program; that Ẑ_j is the Gaussian part of Z_j in the row map (Z_j = Ẑ_j + terms in the opposite "
               "class's directions) is by construction, not a separate theorem here."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → ∀ {K k : ℕ}, k < K →
  (∀ t < k, Programs.cls mat tr t = Programs.oppClass mat tr k → Programs.GenX.cholK mat tr σ φ ψ K k t t ≠ 0) →
  (∀ i < k, Programs.cls mat tr i = Programs.oppClass mat tr k → ∀ j,
    ∑ s : Fin k, (if Programs.cls mat tr s = Programs.oppClass mat tr k then
      Programs.GenX.cholK mat tr σ φ ψ K k i s * Programs.GenX.yangW mat tr σ φ ψ K k j s else 0)
      = if i = j then 1 else 0) ∧
  (∀ t < k, Programs.cls mat tr t = Programs.oppClass mat tr k →
    Programs.GenX.zdotC mat tr σ φ ψ K k t = ∑ i : Fin k, if Programs.cls mat tr i = Programs.oppClass mat tr k then
      Programs.GenX.yangA mat tr σ φ ψ K k i * Programs.GenX.cholK mat tr σ φ ψ K k i t else 0) ∧
  (∀ ξ : Fin k → ℝ,
    (∑ t : Fin k, if Programs.cls mat tr t = Programs.oppClass mat tr k then
        Programs.GenX.zdotC mat tr σ φ ψ K k t
          * Programs.sg (Programs.GenX.stG mat tr σ φ k (Programs.GenX.thetaStarG mat tr σ φ ψ K k) ξ) 1 t else 0)
      = ∑ j : Fin k, if Programs.cls mat tr j = Programs.oppClass mat tr k then
        Programs.GenX.yangA mat tr σ φ ψ K k j
          * Programs.GenX.inpM σ φ (Programs.GenX.thetaStarG mat tr σ φ ψ K k) k j
            (Programs.GenX.zG mat tr σ φ k (Programs.GenX.thetaStarG mat tr σ φ ψ K k) ξ) else 0) ∧
  (∀ j < k, Programs.cls mat tr j = Programs.oppClass mat tr k →
    Programs.GenX.yangA mat tr σ φ ψ K k j
      = ∫ ξ, (∑ t, Programs.GenX.yangDir mat tr σ φ ψ K k j t * ξ t) * Programs.GenX.resStar mat tr σ φ ψ K k ξ
          ∂(Programs.stdPi k)) ∧
  ((∀ a (v : Fin a → ℝ), Differentiable ℝ (φ a v)) → ∀ j < k, Programs.cls mat tr j = Programs.oppClass mat tr k →
    Programs.GenX.yangA mat tr σ φ ψ K k j
      = ∫ ξ, fderiv ℝ (Programs.GenX.resStar mat tr σ φ ψ K k) ξ (Programs.GenX.yangDir mat tr σ φ ψ K k j)
          ∂(Programs.stdPi k))
""",
)

NETSOR_ZDOT_IDENTIFICATION = Claim(
    name="netsor_zdot_identification",
    used_by=("reading the limit of `netsor_moment_master_theorem` / `netsor_general_master_theorem` as Yang's Z of TP4 "
             "Def 7.3 / Remark F.2 at every program, zero pivots included (gap G3 of docs/formalization.md); "
             "`netsor_yang_zdot` is the nonzero-pivot special case"),
    statement=("Every NETSOR⊤+ program (`Programs.GenX`, moments allowed), φ jointly pseudo-Lipschitz, NO pivot "
               "hypothesis (0⁻¹ = 0). Stage-K limit row: ξ ~ N(0, I_K), Z = `zG`, x̃^a = `xStar`, Ẑ_j = `zHat` = "
               "Σ_(s in j's class) L_js ξ_s (L = `cholK K K`; linear in ξ, so jointly Gaussian). (1) Cov(Ẑ_i, Ẑ_j) "
               "= [same class] E x̃^i x̃^j; each class's Ẑ is independent of the rest. For each k, Ż_k = Z_k − Ẑ_k: "
               "(2) is a combination of the x̃^t, t < k of the opposite class; (3) E[x̃^t Ż_k] = E[Ẑ_t x̃^k]; (4) "
               "every a with C a = b (C_tt' = E x̃^t x̃^t', b_t = E Ẑ_t x̃^k) gives Ż_k at every row, so Rem F.2's "
               "C⁺b does; (5) every differentiable PL unwinding x̃^k = Φ(Ẑ_<k) gives Ż_k = Σ_t E[∂_tΦ] x̃^t "
               "(eqn:Zdot); (6) one exists if φ is differentiable in the row. By induction over k, (1), (2), (4) are "
               "Yang's recursive definition (σ_W² in x̃; θ̊ = E ψ read as Yang's for PL ψ); unused earlier uses get coefficient 0 (prose, not stated)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → ∀ K : ℕ,
  (∀ i j : ℕ, i < K → j < K →
    ∫ ξ, Programs.GenX.zHat mat tr σ φ ψ K i ξ * Programs.GenX.zHat mat tr σ φ ψ K j ξ ∂(Programs.stdPi K)
      = if Programs.cls mat tr i = Programs.cls mat tr j then
          Programs.GenX.gramG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) i j else 0) ∧
  (∀ c : Fin (2 * M),
    IndepFun (fun ξ (j : Fin K) => if Programs.cls mat tr j = c then Programs.GenX.zHat mat tr σ φ ψ K j ξ else 0)
      (fun ξ (j : Fin K) => if Programs.cls mat tr j = c then 0 else Programs.GenX.zHat mat tr σ φ ψ K j ξ)
      (Programs.stdPi K)) ∧
  ∀ k (hk : k < K),
    (∃ b : ℕ → ℝ, ∀ ξ, Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
        = Programs.GenX.zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if Programs.cls mat tr t = Programs.oppClass mat tr k
            then b t * Programs.GenX.xStar mat tr σ ψ (φ := φ) K t ξ else 0) ∧
    (∀ t < k, Programs.cls mat tr t = Programs.oppClass mat tr k →
      ∫ ξ, Programs.GenX.xStar mat tr σ ψ (φ := φ) K t ξ
          * (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
            - Programs.GenX.zHat mat tr σ φ ψ K k ξ) ∂(Programs.stdPi K)
        = ∫ ξ, Programs.GenX.zHat mat tr σ φ ψ K t ξ * Programs.GenX.xStar mat tr σ ψ (φ := φ) K k ξ ∂(Programs.stdPi K)) ∧
    (∀ a : ℕ → ℝ, (∀ t < k, Programs.cls mat tr t = Programs.oppClass mat tr k →
        ∑ t' : Fin k, (if Programs.cls mat tr t' = Programs.oppClass mat tr k then
            a t' * Programs.GenX.gramG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) t t' else 0)
          = ∫ ξ, Programs.GenX.zHat mat tr σ φ ψ K t ξ * Programs.GenX.xStar mat tr σ ψ (φ := φ) K k ξ
              ∂(Programs.stdPi K)) →
      ∀ ξ, Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
        = Programs.GenX.zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if Programs.cls mat tr t = Programs.oppClass mat tr k
            then a t * Programs.GenX.xStar mat tr σ ψ (φ := φ) K t ξ else 0) ∧
    (∀ Φ : (Fin k → ℝ) → ℝ, Differentiable ℝ Φ → (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz Φ L p) →
      (∀ ξ, Programs.GenX.xStar mat tr σ ψ (φ := φ) K k ξ = Φ (fun j : Fin k => Programs.GenX.zHat mat tr σ φ ψ K j ξ)) →
      ∀ ξ, Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ ⟨k, hk⟩
        = Programs.GenX.zHat mat tr σ φ ψ K k ξ + ∑ t : Fin k, if Programs.cls mat tr t = Programs.oppClass mat tr k
            then (∫ η, fderiv ℝ Φ (fun j : Fin k => Programs.GenX.zHat mat tr σ φ ψ K j η) (Pi.single t 1)
                ∂(Programs.stdPi K)) * Programs.GenX.xStar mat tr σ ψ (φ := φ) K t ξ else 0) ∧
    ((∀ a (v : Fin a → ℝ), Differentiable ℝ (φ a v)) →
      ∃ Φ : (Fin k → ℝ) → ℝ, Differentiable ℝ Φ ∧ (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz Φ L p) ∧
        ∀ ξ, Programs.GenX.xStar mat tr σ ψ (φ := φ) K k ξ = Φ (fun j : Fin k => Programs.GenX.zHat mat tr σ φ ψ K j ξ))
""",
)

NETSOR_MLP_SGD_STEP_LIMIT = Claim(
    name="netsor_mlp_sgd_step_limit",
    used_by=("validation (tests/test_claims_programs.py): one μP SGD step of an MLP with an n x n hidden matrix at "
             "the infinite-width limit (feature learning in the first layer and through W), checked against torch "
             "autograd at finite width and the Monte Carlo limit row map. μP SGD here: lr η n on each raw weight, "
             "i.e. lr ∝ n on the input layer, Θ(1) on the hidden matrix W/√n and ∝ 1/n on the readout weights v/n "
             "(the engine's SGD μP exponents, in this gauge)"),
    statement=("Instance of `netsor_moment_master_theorem`: one μP SGD step (learning rate η n on each weight, "
               "single sample ξ, loss derivative ℓ' = dl) of x ↦ f = ⟨v, act(W act(U x)/√n)⟩_n, evaluated after the "
               "step on ξ̄ = ρ ξ + s ξ⊥ (|ξ| = |ξ⊥| = 1, ξ⊥ ⊥ ξ, so ⟨ξ, ξ̄⟩ = ρ and |ξ̄|² = ρ² + s²; in the executed "
               "network ξ = (1, 0), ξ̄ = (ρ, s)) (`Programs.GenX.mlpMat`, `mlpTr`, `mlpPhi`, `mlpPsi`, σ ≡ 1). "
               "G-vars: g0 = A1/√n = h1 = Uξ, g1 = B1/√n (Uξ̄ = h̄1 = ρ g0 + s g1), g2 = C1/√n = v, g3 = W act(g0)/√n = "
               "h2, g4 = a placeholder (a moment of stage b is available to the inputs of later stages only), g5 = "
               "Wᵀ δh2/√n with δh2 = ℓ'(f) v act'(h2) (backward through Wᵀ; δh1 = g5 act'(g0)), g6 = W act(h̄1')/√n "
               "with h̄1' = h̄1 − η ρ δh1 (W forward again, on an input that depends on the backward pass); moments "
               "m4 = f, m5 = ms(δh2), m6 = ⟨act(h1), act(h̄1')⟩_n, m7 = f' = ⟨v − η ℓ'(f) act(h2), act(h̄2')⟩_n with "
               "h̄2' = g6 − η m6 δh2 (= (W'/√n) act(h̄1'), W' = W − η δh2 act(h1)ᵀ/√n). Hypotheses: act, act' (any "
               "function dact; it is act' for the SGD reading) and ℓ' Lipschitz, act ≢ 0, dact ≢ 0 and ℓ'(0) ≠ 0 "
               "(tanh, gelu, silu; the logistic loss, the squared loss with target y ≠ 0; relu is excluded: act' "
               "must be Lipschitz). Then `NonDegenerateG … 7` holds (the only pivots needed are those of the first "
               "forward use of W, E act(ξ_0)² > 0, and of the first transposed use, E (ℓ'(m*_4) ξ_2 act'(L*_33 ξ_3))² "
               "> 0, with L*_33 > 0 by the first and m*_4 = E[ξ_2 act(L*_33 ξ_3)] = 0, `mlp_m4_zero`: first-of-class "
               "pivots, `netsor_first_use_pivot`), so every pseudo-Lipschitz average of the seven G-vars (e.g. the "
               "first-layer feature change on ξ̄, h̄1' − h̄1 = −η ρ g5 act'(g0)) and every moment (the output after "
               "the step f' = m7) converge in probability to the limit row map values. Continuous functions of these "
               "limits converge too (continuous mapping; e.g. the W-induced feature change ms(η m6 δh2) = η² m6² m5), "
               "but those are corollaries, not conclusions of this claim. That the program IS the executed SGD step "
               "is `netsor_mlp_sgd_step_executed`; the limit is the row-map form (Ż coefficients c*_tk = E[ξ_t res_k], "
               "Stein form `netsor_moment_zdot_stein`)."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (ρ s η : ℝ), Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl →
  (∃ x, act x ≠ 0) → (∃ y, dact y ≠ 0) → dl 0 ≠ 0 →
  Programs.GenX.NonDegenerateG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
      (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 ∧
  (∀ (f : (Fin 7 → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw 5 n {Ws | ε ≤ |(∑ i, f (Programs.GenX.gvarsT Programs.GenX.mlpMat
          Programs.GenX.mlpTr (Programs.GenX.xM (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η)
            (Programs.GenX.mlpPsi act dact dl ρ s η)) n 7 Ws i)) / n
        - ∫ ξ, f (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
            (Programs.GenX.mlpPhi act dact dl ρ s η) 7
            (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
              (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 7) ξ)
          ∂(Programs.stdPi 7)|}) Filter.atTop (nhds 0)) ∧
  (∀ b ≤ 7, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw 5 n {Ws | ε ≤ |Programs.GenX.momF (Programs.GenX.mlpPsi act dact dl ρ s η)
        (Programs.GenX.gvarsT Programs.GenX.mlpMat Programs.GenX.mlpTr (Programs.GenX.xM (fun _ => 1)
          (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η)) n 7 Ws) b
        - ∫ ξ, Programs.GenX.mlpPsi act dact dl ρ s η b
            (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr
              (fun _ => 1) (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 b) 4 c c)
            (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
              (Programs.GenX.mlpPhi act dact dl ρ s η) b
              (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
                (Programs.GenX.mlpPhi act dact dl ρ s η) (Programs.GenX.mlpPsi act dact dl ρ s η) 7 b) ξ)
          ∂(Programs.stdPi b)|}) Filter.atTop (nhds 0))
""",
)

NETSOR_LATER_USE_PIVOT = Claim(
    name="netsor_later_use_pivot",
    used_by=("checking `NonDegenerateG` for programs that use a matrix several times in the same direction "
             "(`netsor_mlp_t_steps`): the pivots of LATER uses of a class"),
    statement=("NETSOR⊤+, φ jointly pseudo-Lipschitz, u < K. (1) Gram-Schmidt in L²: if the limit pivots of the "
               "earlier uses of u's class are nonzero, then E res_u(ξ)² = L*_uu², res_u = x̃^u(Z) − Σ_(s<u, class) "
               "L*_us dir_s the limit Gram-Schmidt residual (`Programs.GenX.resStar`; the limit directions are "
               "L²-orthonormal; proved for any symmetric positive bilinear form, `Programs.GenX.gs_bilin`, applied "
               "to E[f g] on pseudo-Lipschitz functions). (2) Later-use pivot lemma: if moreover the limit input of u "
               "depends on a Gaussian row coordinate j that comes after every earlier use of u's class (some ξ and x "
               "with x̃^u(Z(ξ with ξ_j := x)) ≠ x̃^u(Z(ξ))), then L*_uu ≠ 0: the earlier directions do not depend on "
               "ξ_j (the row map is causal, `Programs.GenX.stG_update_lt`), so res_u is not constant, hence (being "
               "continuous) not a.e. zero. Sufficient, not necessary."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → ∀ {K u : ℕ}, u < K →
  (∀ s < u, Programs.cls mat tr s = Programs.cls mat tr u →
    Programs.cholRec (Programs.cls mat tr)
      (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) s s ≠ 0) →
  (∫ ξ, Programs.GenX.resStar mat tr σ φ ψ K u ξ * Programs.GenX.resStar mat tr σ φ ψ K u ξ ∂(Programs.stdPi u)
      = Programs.cholRec (Programs.cls mat tr)
          (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) u u ^ 2) ∧
  ∀ {j : ℕ} (hju : j < u), (∀ s < u, Programs.cls mat tr s = Programs.cls mat tr u → s < j) →
    (∃ (ξ : Fin u → ℝ) (x : ℝ),
      Programs.GenX.inpM σ φ (Programs.GenX.thetaStarG mat tr σ φ ψ K u) u u
          (Programs.GenX.zG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u) (Function.update ξ ⟨j, hju⟩ x))
        ≠ Programs.GenX.inpM σ φ (Programs.GenX.thetaStarG mat tr σ φ ψ K u) u u
          (Programs.GenX.zG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u) ξ)) →
    Programs.cholRec (Programs.cls mat tr)
      (Programs.GenX.gramG mat tr σ φ u (Programs.GenX.thetaStarG mat tr σ φ ψ K u)) u u ≠ 0
""",
)

NETSOR_MLP_T_STEPS = Claim(
    name="netsor_mlp_t_steps",
    used_by=("validation (tests/test_claims_programs.py): T μP SGD steps of an MLP with an n x n hidden matrix at "
             "the infinite-width limit (the outputs f_0, ..., f_T along training converge), checked against torch "
             "autograd at finite width and the Monte Carlo limit row map"),
    statement=("T SGD steps (learning rate η n on U, W and v) of x ↦ ⟨v, act(W act(U x)/√n)⟩_n on one input ξ "
               "(|ξ| = 1) as a NETSOR⊤+ program (`Programs.GenX.tMat`, `tTr`, `tPhi`, `tPsi`, `tK T` = 2 + (2T + 3)(T + 1) "
               "instructions): W_t = W_0 − η Σ_(s<t) δh2_s x1_sᵀ/√n is never formed; W_0 is used forward on "
               "x1_t = act(h1_t) (t ≤ T) and transposed on δh2_t = ℓ'(f_t) v_t act'(h2_t) (t < T), with "
               "h2_t = W_0 x1_t/√n − η Σ_(r<t) ⟨x1_r, x1_t⟩_n δh2_r, δx1_t = W_0ᵀ δh2_t/√n − η Σ_(r<t) ⟨δh2_r, δh2_t⟩_n "
               "x1_r, h1_(t+1) = h1_t − η δx1_t act'(h1_t), v_t = v_0 − η Σ_(s<t) ℓ'(f_s) act(h2_s); the inner products "
               "and the outputs f_t = ⟨v_t, act(h2_t)⟩_n are moments, each on its own placeholder instruction (fresh "
               "matrix, constant input). Hypotheses: act, act', ℓ' Lipschitz; act injective and bounded; act' never 0 "
               "and not constant; ℓ' never 0; η ≠ 0 (tanh with the logistic loss: `tanh_logistic_T_hyps` with "
               "`netsor_mlp_tanh_logistic`'s Lipschitz facts; act bounded is used only to find a row with v_t ≠ 0). "
               "Then `NonDegenerateG` holds — every needed pivot by `netsor_later_use_pivot`: the forward use at step t "
               "depends on the Gaussian coordinate of the transposed use at step t − 1 (through h1_t, act injective, "
               "act' ≠ 0), the transposed use at step t on that of the forward use at step t (through act'(h2_t), act' "
               "not constant, v_t ≠ 0 at a row with ξ_1 large) — so the NETSOR⊤+ master theorem and the moment "
               "convergence apply: every output f_t (t ≤ T) and every pseudo-Lipschitz average of the G-vars converge "
               "in probability to the limit row map values. That this program is T executed SGD steps is checked "
               "numerically against torch autograd (tests), not proved in Lean for T > 1 "
               "(`netsor_mlp_sgd_step_executed` is the one-step identity of the related one-step program)."),
    terms=(),
    lean_identity="""
(∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl →
  η ≠ 0 → Function.Injective act → (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ f, dl f ≠ 0) →
  (∃ B, ∀ x, |act x| ≤ B) →
  Programs.GenX.NonDegenerateG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
      (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) ∧
  (∀ (f : (Fin (Programs.GenX.tK T) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |(∑ i, f
        (Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T) (Programs.GenX.xM (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)) n (Programs.GenX.tK T) Ws i)) / n
      - ∫ ξ, f (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tK T)
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
            (Programs.GenX.tK T)) ξ) ∂(Programs.stdPi (Programs.GenX.tK T))|}) Filter.atTop (nhds 0)) ∧
  (∀ b ≤ Programs.GenX.tK T, ∀ (ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |Programs.GenX.momF
        (Programs.GenX.tPsi act dact dl η T)
        (Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T) (Programs.GenX.xM (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)) n (Programs.GenX.tK T) Ws) b
      - ∫ ξ, Programs.GenX.tPsi act dact dl η T b
          (fun c : Fin b => Programs.GenX.pg (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T)
            (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T)
            (Programs.GenX.tK T) b) 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) b
            (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
              (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) b) ξ)
        ∂(Programs.stdPi b)|}) Filter.atTop (nhds 0))) ∧
  (Function.Injective Real.tanh ∧ (∀ x, 1 - Real.tanh x ^ 2 ≠ 0) ∧
    (∃ y1 y2, 1 - Real.tanh y1 ^ 2 ≠ 1 - Real.tanh y2 ^ 2) ∧ (∀ f, Programs.GenX.dlogistic f ≠ 0) ∧
    (∃ B, ∀ x, |Real.tanh x| ≤ B))
""",
)

NETSOR_MLP_T_STEPS_EXECUTED = Claim(
    name="netsor_mlp_t_steps_executed",
    used_by=("makes `netsor_mlp_t_steps` a statement about T executed SGD steps of the network computed with "
             "`Ops.linear` / `Ops.linearT`"),
    statement=("Exact, every width n, every weight value, by induction on the steps. Executed network of "
               "`netsor_mlp_sgd_step_executed` on the training input x0 = (1, 0), starting from the T-step program's "
               "arrays as weights (U = [g0, 0], W = W_0 = the matrix of the uses of W, v = g1; `Programs.GenX.tState` "
               "iterates the executed SGD step `netStepU`/`netStepW`/`netStepV`, learning rate η n on U, W, v, whose "
               "gradients are the derivatives of the loss, `netsor_mlp_sgd_step_executed`). After t ≤ T steps: the "
               "output is the program moment f_t (`momF … (outIdx T t)`), the first layer is h1_t (`h1F`), the second "
               "layer is h2_t (`h2F`), the readout weights are v_t (`vF`), all evaluated on the program's G-vars "
               "(`tRw`) and moments (`tMo`); the invariant also states W_t x/√n = W_0 x/√n − η Σ_(s<t) "
               "⟨act(h1_s), x⟩_n δh2_s and its transpose (`Programs.GenX.tInv`). Consequently, under the hypotheses "
               "of `netsor_mlp_t_steps`, the executed output after t ≤ T steps converges in probability to the limit "
               "f*_t (`Programs.GenX.tExec_out_limit`). Not formalized: that U = [A1/√n, 0], v = C1/√n have iid "
               "N(0, 1) entries."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ),
  (∀ {n : ℕ} (Ws : Programs.Idx (Programs.GenX.tK T + 1) n → ℝ) (t : ℕ), t ≤ T →
    Programs.GenX.netOut act (Programs.GenX.tState act dact dl η T Ws t).2.1
        (Programs.GenX.tState act dact dl η T Ws t).1 (Programs.GenX.tState act dact dl η T Ws t).2.2 ![1, 0]
      = Programs.GenX.momF (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tG act dact dl η T Ws)
          (Programs.GenX.outIdx T t) ∧
    (∀ i, Programs.GenX.netH1 (Programs.GenX.tState act dact dl η T Ws t).1 ![1, 0] i
      = Programs.GenX.h1F act dact η T (Programs.GenX.tRw act dact dl η T Ws i)
          (Programs.GenX.tMo act dact dl η T Ws) t) ∧
    (∀ i, Programs.GenX.netH2 act (Programs.GenX.tState act dact dl η T Ws t).2.1
        (Programs.GenX.tState act dact dl η T Ws t).1 ![1, 0] i
      = Programs.GenX.h2F act dact dl η T (Programs.GenX.tRw act dact dl η T Ws i)
          (Programs.GenX.tMo act dact dl η T Ws) t) ∧
    (∀ i, (Programs.GenX.tState act dact dl η T Ws t).2.2 i
      = Programs.GenX.vF act dact dl η T (Programs.GenX.tRw act dact dl η T Ws i)
          (Programs.GenX.tMo act dact dl η T Ws) t)) ∧
  (Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → η ≠ 0 → Function.Injective act →
    (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ f, dl f ≠ 0) → (∃ B, ∀ x, |act x| ≤ B) →
    ∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
      Filter.Tendsto (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {Ws | ε ≤ |Programs.GenX.netOut act
          (Programs.GenX.tState act dact dl η T Ws t).2.1 (Programs.GenX.tState act dact dl η T Ws t).1
          (Programs.GenX.tState act dact dl η T Ws t).2.2 ![1, 0]
        - ∫ ξ, Programs.GenX.tPsi act dact dl η T (Programs.GenX.outIdx T t)
            (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg (Programs.GenX.thetaStarG
              (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T)
              (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) 4 c c)
            (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
              (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.outIdx T t)
              (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
                (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
                (Programs.GenX.outIdx T t)) ξ)
          ∂(Programs.stdPi (Programs.GenX.outIdx T t))|}) Filter.atTop (nhds 0))
""",
)

NETSOR_MLP_SGD_STEP_EXECUTED = Claim(
    name="netsor_mlp_sgd_step_executed",
    used_by=("makes `netsor_mlp_sgd_step_limit` a statement about the executed network: its program IS one SGD step of "
             "x ↦ ⟨v, act(W act(U x)/√n)⟩_n computed with `Ops.linear` / `Ops.linearT`"),
    statement=("Exact, every width n, every weight value. The executed network (`Programs.GenX.netH1`, `netH2`, "
               "`netOut`: h1 = `Ops.linear 1 U x`, h2 = `Ops.linear (1/√n) W act(h1)`, f = `Ops.linear (1/n) [v] "
               "act(h2)`; input x ∈ ℝ², U : n x 2, W : n x n, v : n). (1) The backward map is the gradient of ℓ ∘ f: "
               "for act with derivative act' (`dact`) and ℓ with derivative ℓ' (`dl`), the coordinate derivatives of "
               "t ↦ ℓ(f) along v_i, W_ij, U_ij are `netGradV` = ℓ'(f) act(h2_i)/n, `netGradW` = δh2_i act(h1_j)/(n√n), "
               "`netGradU` = δx1_i act'(h1_i) x_j / n, with δh2 = ℓ'(f) v act'(h2) and δx1 = `Ops.linearT (1/√n) W δh2` "
               "(backprop through Wᵀ). (2) With the program's arrays as the weights (U = [g0, g1] = [A1/√n, B1/√n], W "
               "the hidden matrix, v = g2 = C1/√n; `mlpNetU`, `mlpNetV`), x = (1, 0), x̄ = (ρ, s), and one SGD step "
               "with learning rate η n on U, W, v (`netStepU`, `netStepW`, `netStepV`): h1 = g0, h̄1 = ρ g0 + s g1, "
               "h2 = g3, f = m4, δx1 = g5, the first layer after the step on x̄ is h̄1' = h̄1 − η ρ g5 act'(g0) "
               "(`hbarNew`), the second layer is g6 − η m6 ℓ'(m4) g2 act'(g3), and the output is m7 "
               "(`Programs.GenX.net_step_eq_program`). So the conclusions of `netsor_mlp_sgd_step_limit` are about "
               "the executed step (e.g. `Programs.GenX.out_after_limit`, `feature_change_limit`). Not formalized: the "
               "law statement that U = [A1/√n, B1/√n] has iid N(0, 1) entries (true: A1/√n ~ N(0, I_n))."),
    terms=(),
    lean_identity="""
∀ (act dact dl ℓ : ℝ → ℝ) (ρ s η : ℝ), (∀ x, HasDerivAt act (dact x) x) → (∀ f, HasDerivAt ℓ (dl f) f) →
  (∀ {n : ℕ} (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ),
    (∀ i, HasDerivAt (fun t => ℓ (Programs.GenX.netOut act W U (fun k => v k + if k = i then t else 0) x))
        (Programs.GenX.netGradV act dl W U v x i) 0) ∧
    (∀ i j, HasDerivAt
        (fun t => ℓ (Programs.GenX.netOut act (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x))
        (Programs.GenX.netGradW act dact dl W U v x i j) 0) ∧
    (∀ i j, HasDerivAt
        (fun t => ℓ (Programs.GenX.netOut act W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x))
        (Programs.GenX.netGradU act dact dl W U v x i j) 0)) ∧
  (∀ {n : ℕ} (Ws : Programs.Idx 5 n → ℝ),
    (∀ i, Programs.GenX.netH1 (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![1, 0] i
        = Programs.GenX.mlpG act dact dl ρ s η Ws i 0) ∧
    (∀ i, Programs.GenX.netH1 (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![ρ, s] i
        = ρ * Programs.GenX.mlpG act dact dl ρ s η Ws i 0 + s * Programs.GenX.mlpG act dact dl ρ s η Ws i 1) ∧
    (∀ i, Programs.GenX.netH2 act (Programs.blk Ws 3) (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws))
        ![1, 0] i = Programs.GenX.mlpG act dact dl ρ s η Ws i 3) ∧
    Programs.GenX.netOut act (Programs.blk Ws 3) (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws))
        (Programs.GenX.mlpNetV (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![1, 0]
      = Programs.GenX.momF (Programs.GenX.mlpPsi act dact dl ρ s η) (Programs.GenX.mlpG act dact dl ρ s η Ws) 4 ∧
    (∀ i, Programs.GenX.netDx1 act dact dl (Programs.blk Ws 3)
        (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws))
        (Programs.GenX.mlpNetV (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![1, 0] i
      = Programs.GenX.mlpG act dact dl ρ s η Ws i 5) ∧
    (∀ i, Programs.GenX.netH1 (Programs.GenX.netStepU act dact dl η (Programs.blk Ws 3)
        (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws))
        (Programs.GenX.mlpNetV (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![1, 0]) ![ρ, s] i
      = Programs.GenX.hbarNew dact ρ s η (Programs.GenX.mlpG act dact dl ρ s η Ws i 0)
          (Programs.GenX.mlpG act dact dl ρ s η Ws i 1) (Programs.GenX.mlpG act dact dl ρ s η Ws i 5)) ∧
    (∀ i, Programs.GenX.netH2 act (Programs.GenX.netStepW act dact dl η (Programs.blk Ws 3)
          (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws))
          (Programs.GenX.mlpNetV (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![1, 0])
        (Programs.GenX.netStepU act dact dl η (Programs.blk Ws 3)
          (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws))
          (Programs.GenX.mlpNetV (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![1, 0]) ![ρ, s] i
      = Programs.GenX.mlpG act dact dl ρ s η Ws i 6
        - η * Programs.GenX.momF (Programs.GenX.mlpPsi act dact dl ρ s η) (Programs.GenX.mlpG act dact dl ρ s η Ws) 6
          * dl (Programs.GenX.momF (Programs.GenX.mlpPsi act dact dl ρ s η) (Programs.GenX.mlpG act dact dl ρ s η Ws) 4)
          * Programs.GenX.mlpG act dact dl ρ s η Ws i 2 * dact (Programs.GenX.mlpG act dact dl ρ s η Ws i 3)) ∧
    Programs.GenX.netOut act (Programs.GenX.netStepW act dact dl η (Programs.blk Ws 3)
          (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws))
          (Programs.GenX.mlpNetV (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![1, 0])
        (Programs.GenX.netStepU act dact dl η (Programs.blk Ws 3)
          (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws))
          (Programs.GenX.mlpNetV (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![1, 0])
        (Programs.GenX.netStepV act dl η (Programs.blk Ws 3)
          (Programs.GenX.mlpNetU (Programs.GenX.mlpG act dact dl ρ s η Ws))
          (Programs.GenX.mlpNetV (Programs.GenX.mlpG act dact dl ρ s η Ws)) ![1, 0]) ![ρ, s]
      = Programs.GenX.momF (Programs.GenX.mlpPsi act dact dl ρ s η) (Programs.GenX.mlpG act dact dl ρ s η Ws) 7)
""",
)

NETSOR_MLP_TANH_LOGISTIC = Claim(
    name="netsor_mlp_tanh_logistic",
    used_by=("non-vacuity of `netsor_mlp_sgd_step_limit` / `netsor_mlp_sgd_step_executed` for a concrete network"),
    statement=("act = tanh (act' = 1 − tanh², `Programs.GenX.hasDerivAt_tanh`) with the logistic loss "
               "ℓ(f) = log(1 + e^(−f)) (`Programs.GenX.logistic`, ℓ'(f) = −(1 + e^f)⁻¹ = `dlogistic`) satisfies every "
               "hypothesis of `netsor_mlp_sgd_step_limit` and `netsor_mlp_sgd_step_executed` (derivatives; act, act', "
               "ℓ' Lipschitz via bounded derivatives; tanh 1 ≠ 0, act'(0) = 1, ℓ'(0) = −1/2); so does the squared loss "
               "(f − y)²/2 with y ≠ 0 (ℓ' = f − y). For this network the EXECUTED output after one μP SGD step on "
               "x̄ = (ρ, s) (weights from the iid N(0, 1) matrices as in `netsor_mlp_sgd_step_executed`) converges in "
               "probability to the limit m*_7 (`Programs.GenX.tanh_logistic_out_after_limit`)."),
    terms=(),
    lean_identity="""
((∀ x, HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x) ∧
    (∀ f, HasDerivAt Programs.GenX.logistic (Programs.GenX.dlogistic f) f) ∧
    Programs.GenX.Lip Real.tanh ∧ Programs.GenX.Lip (fun y => 1 - Real.tanh y ^ 2) ∧
    Programs.GenX.Lip Programs.GenX.dlogistic ∧ (∃ x, Real.tanh x ≠ 0) ∧ (∃ y, 1 - Real.tanh y ^ 2 ≠ 0) ∧
    Programs.GenX.dlogistic 0 ≠ 0) ∧
  (∀ y : ℝ, y ≠ 0 → (∀ f, HasDerivAt (fun f => (f - y) ^ 2 / 2) (f - y) f) ∧ Programs.GenX.Lip (fun f => f - y) ∧
    (fun f => f - y) 0 ≠ 0) ∧
  ∀ (ρ s η ε : ℝ), 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw 5 n {Ws | ε ≤ |Programs.GenX.netOut Real.tanh
        (Programs.GenX.netStepW Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η (Programs.blk Ws 3)
          (Programs.GenX.mlpNetU (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws))
          (Programs.GenX.mlpNetV (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws))
          ![1, 0])
        (Programs.GenX.netStepU Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η (Programs.blk Ws 3)
          (Programs.GenX.mlpNetU (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws))
          (Programs.GenX.mlpNetV (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws))
          ![1, 0])
        (Programs.GenX.netStepV Real.tanh Programs.GenX.dlogistic η (Programs.blk Ws 3)
          (Programs.GenX.mlpNetU (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws))
          (Programs.GenX.mlpNetV (Programs.GenX.mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η Ws))
          ![1, 0]) ![ρ, s]
      - ∫ ξ, Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η 7
          (fun c : Fin 7 => Programs.GenX.pg (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
            (Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η)
            (Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7 7) 4 c c)
          (Programs.GenX.zG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
            (Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7
            (Programs.GenX.thetaStarG Programs.GenX.mlpMat Programs.GenX.mlpTr (fun _ => 1)
              (Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η)
              (Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η) 7 7) ξ)
          ∂(Programs.stdPi 7)|}) Filter.atTop (nhds 0)
""",
)

_TRAINING_NET = ("Network (`Programs.Training`): fixed input ξ ∈ R^d (d fixed), width n; one iid N(0, 1) array "
                 "E : n x (d+1) (`Limits.weightLaw n (d+1)`) whose row i is (U_i, v_i) (`Programs.Training.Ue`, `ve`); "
                 "pre-activation h = `Ops.linear (1/√d) U ξ` (`Programs.Training.hid`), output f = "
                 "`Ops.linear m [v] φ(h)` (`Programs.Training.out`, readout multiplier m; μP: m = 1/n); loss gradient "
                 "χ = ℓ'(f) (`chi`, `dloss` a fixed scalar function, e.g. f - y for squared loss); one SGD step "
                 "U' = U - lrU ∇_U, v' = v - lrV ∇_v with ∇_v = χ m φ(h) (`gradV`), ∇_U = χ m (v ⊙ φ'(h)) ξᵀ/√d "
                 "(`gradU`); after the step, on a (possibly new) input ξ̄: h̄' = `Ops.linear (1/√d) U' ξ̄` (`hidAfter`), "
                 "f' = `Ops.linear m [v'] φ(h̄')` (`outAfter`). μP: m = 1/n, lrU = lrV = η n (the engine's SGD μP "
                 "rules lr(W_in) ∝ n, lr(W_out) ∝ 1/n, init(W_out) ∝ 1/n are this network in the gauge where the "
                 "readout multiplier is folded into the init: abc symmetry). One hidden layer with fixed fan-in d and "
                 "no n x n matrix: every quantity after one step is a row average of a function of the row and of the "
                 "scalar χ, so no Gaussian conditioning and no transposes are needed.")

# the network alone (no optimizer), for the batch and Adam claims
_TRAINING_NET_BASE = ("Network (`Programs.Training`): fixed inputs in R^d (d fixed), width n; one iid N(0, 1) array "
                      "E : n x (d+1) (`Limits.weightLaw n (d+1)`) whose row i is (U_i, v_i) (`Programs.Training.Ue`, "
                      "`ve`); pre-activation h = `Ops.linear (1/√d) U x` (`Programs.Training.hid`), output f = "
                      "`Ops.linear (1/n) [v] φ(h)` (`Programs.Training.out`, μP readout multiplier 1/n); loss "
                      "derivatives ℓ' (`dloss`, per sample). One hidden layer with fixed fan-in d and no n x n matrix: "
                      "every quantity during training is a row average of a function of the row and of finitely many "
                      "realised loss gradients.")

TRAINING_STEP_EXACT = Claim(
    name="training_step_exact",
    used_by=("validation (tests/test_programs_training.py): the exact finite-width algebra of one SGD step of the "
             "one-hidden-layer network, the starting point of `training_step_mup_limit`"),
    statement=("Exact at EVERY width n and every weight value. " + _TRAINING_NET + " (1) The backward map is the "
               "gradient: for ℓ differentiable at f with derivative ℓ'(f), the coordinate derivatives of "
               "t ↦ ℓ(f(v + t e_i)) and t ↦ ℓ(f(U + t e_ij)) at 0 are `gradV` and `gradU` (the latter for φ "
               "differentiable everywhere with derivative φ'; this is what torch autograd computes on the executed "
               "ops, checked numerically). (2) For any m, lrU, lrV: h̄'_i = h̄_i - lrU χ m (⟨ξ,ξ̄⟩/d) v_i φ'(h_i) "
               "(`gram` = ⟨ξ,ξ̄⟩/d) and f' = m Σ_i (v_i - lrV χ m φ(h_i)) φ(h̄'_i). (3) μP (m = 1/n, lrU = lrV = η n): "
               "f' = (1/n) Σ_i stepMap(χ, row i) with stepMap(χ, r) = (Z^v - η χ φ(Z^h)) φ(Z^h̄ - η χ (⟨ξ,ξ̄⟩/d) "
               "Z^v φ'(Z^h)) (Z^h = `hrow ξ r`, Z^h̄ = `hrow ξ̄ r`, Z^v = `vrow r`), and the feature change per "
               "coordinate is h̄'_i - h̄_i = -η χ (⟨ξ,ξ̄⟩/d) v_i φ'(h_i), with no width factor. Pure algebra; φ' need "
               "not be the derivative of φ in (2)-(3)."),
    terms=(),
    lean_identity="""
(∀ {n d : ℕ} (φ φ' ℓ dloss : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (ξ : Fin d → ℝ),
  HasDerivAt ℓ (dloss (Programs.Training.out φ m U v ξ)) (Programs.Training.out φ m U v ξ) →
  (∀ i, HasDerivAt (fun t => ℓ (Programs.Training.out φ m U (fun k => v k + if k = i then t else 0) ξ))
      (Programs.Training.gradV φ m (Programs.Training.chi φ dloss m U v ξ) U ξ i) 0) ∧
  ((∀ x, HasDerivAt φ (φ' x) x) → ∀ i j,
    HasDerivAt (fun t => ℓ (Programs.Training.out φ m (fun k l => U k l + if k = i ∧ l = j then t else 0) v ξ))
      (Programs.Training.gradU φ' m (Programs.Training.chi φ dloss m U v ξ) U v ξ i j) 0)) ∧
(∀ {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (m lrU lrV : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ ξ' : Fin d → ℝ),
  (∀ i, Programs.Training.hidAfter φ φ' dloss m lrU U v ξ ξ' i
      = Programs.Training.hid U ξ' i - lrU * Programs.Training.chi φ dloss m U v ξ * m
          * Programs.Training.gram ξ ξ' * (v i * φ' (Programs.Training.hid U ξ i))) ∧
  Programs.Training.outAfter φ φ' dloss m lrU lrV U v ξ ξ'
    = (∑ i, (v i - lrV * Programs.Training.chi φ dloss m U v ξ * m * φ (Programs.Training.hid U ξ i))
        * φ (Programs.Training.hid U ξ' i - lrU * Programs.Training.chi φ dloss m U v ξ * m
            * Programs.Training.gram ξ ξ' * (v i * φ' (Programs.Training.hid U ξ i)))) * m) ∧
(∀ {n d : ℕ} (φ φ' dloss : ℝ → ℝ) (η : ℝ) (E : Fin n → Fin (d + 1) → ℝ) (ξ ξ' : Fin d → ℝ),
  Programs.Training.outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ ξ'
      = (∑ i, Programs.Training.stepMap φ φ' η
          (Programs.Training.chi φ dloss (1 / n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ) ξ ξ' (E i)) / n ∧
  ∀ i, Programs.Training.hidAfter φ φ' dloss (1 / n) (η * n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ ξ' i
        - Programs.Training.hid (Programs.Training.Ue E) ξ' i
      = -(η * Programs.Training.chi φ dloss (1 / n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ
          * Programs.Training.gram ξ ξ')
        * (Programs.Training.vrow (E i) * φ' (Programs.Training.hrow ξ (E i))))
""",
)

TRAINING_STEP_MUP_LIMIT = Claim(
    name="training_step_mup_limit",
    used_by=("validation (tests/test_programs_training.py): stage 4 of the Tensor Programs master theorem, minimal "
             "version: the μP limit after one SGD step (TP4) of a one-hidden-layer network; backs the engine's "
             "width exponent 0 for the feature change (delta of W_in / h0) and the output change (delta of W_out) "
             "under μP SGD, and n^(-1/2) for the output at init (forward of W_out), so χ → ℓ'(0)"),
    statement=("Limit in probability as n → ∞ (weights redrawn at every n), no rate. " + _TRAINING_NET +
               " Hypotheses: φ Lipschitz (|φ x - φ y| <= Lφ |x - y|); φ' measurable and bounded (|φ'| <= M), NOT "
               "necessarily continuous nor the derivative of φ: tanh, sigmoid, gelu, silu and relu (any value of "
               "relu'(0)) are covered (only an iid law of large numbers over rows is used); ℓ' continuous at 0. "
               "Then, with χ̊ = ℓ'(0): (1) χ → χ̊ (f → E[Z^v φ(Z^h)] = 0 at init); (2) f' → f̊' = `outLimit` = "
               "E[(Z^v - η χ̊ φ(Z^h)) φ(Z^h̄ - η χ̊ (⟨ξ,ξ̄⟩/d) Z^v φ'(Z^h))] (Tensor Programs IV's formula; Δv "
               "contributes the -η χ̊ φ(Z^h) term); (3) the mean square of the feature change, `Ops.meanSquare` of "
               "h̄' - h̄, → (η χ̊ ⟨ξ,ξ̄⟩/d)² E φ'(Z^h)², Z^h ~ N(0, |ξ|²/d) (`hinit` under N(0, I_d)); (4) "
               "the empirical mean-square SGD limit is positive under positive derivative-support measure and a "
               "nonzero coefficient (`Programs.Training.featureChange_limit_pos`). The `hinit` pushforward law discharges the support "
               "condition for ReLU with nonzero input and for GELU/SiLU; (5) the "
               "limit as a Gaussian expectation: f̊' = E limF(Z) under the law of Z = (Z^h, Z^h̄, Z^v) = `rowZ ξ ξ̄` "
               "of a row r ~ N(0, I_(d+1)), and Z is a Gaussian vector (HasGaussianLaw), centred, with covariance "
               "`zCov` = [[|ξ|²/d, ⟨ξ,ξ̄⟩/d, 0], [⟨ξ̄,ξ⟩/d, |ξ̄|²/d, 0], [0, 0, 1]] (input Gram / d, Z^v independent); "
               "(6) law-level: for ANY Gaussian law ν on R³ with mean 0 and covariance `zCov`, f̊' = E_ν limF(Z) (a "
               "Gaussian measure is determined by its mean and covariance: Mathlib's "
               "`IsGaussian.ext_covarianceBilinDual` on Fin 3 → ℝ, `Programs.Training.gaussian_ext_fin`). "
               "Gaussian weights; one step, one training sample, one hidden layer. Proof: exact algebra "
               "(`training_step_exact`) + a law of large numbers with a random scalar parameter (χ depends on all "
               "rows; local Lipschitz bound in χ, L² envelope) + Fubini over the readout coordinate. Several steps: "
               "`training_multistep_mup_limit`; Adam: `training_adam_step_limit`, `training_adam_multistep_limit`; "
               "fixed batches and relu beyond step 1: `training_batch_sgd_limit`; deeper networks (an n x n hidden "
               "matrix, NETSOR⊤ with Moment instructions): `netsor_moment_master_theorem`, instance "
               "`netsor_mlp_sgd_step_limit`."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ M η : ℝ) (ξ ξ' : Fin d → ℝ),
  (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → Measurable φ' → (∀ x, |φ' x| ≤ M) → ContinuousAt dloss 0 →
  Programs.CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Programs.Training.chi φ dloss (1 / n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ)
      (dloss 0) ∧
  Programs.CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Programs.Training.outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Programs.Training.Ue E)
        (Programs.Training.ve E) ξ ξ')
      (Programs.Training.outLimit φ φ' η (dloss 0) ξ ξ') ∧
  Programs.CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n
        (fun i => Programs.Training.hidAfter φ φ' dloss (1 / n) (η * n) (Programs.Training.Ue E)
            (Programs.Training.ve E) ξ ξ' i - Programs.Training.hid (Programs.Training.Ue E) ξ' i))
      ((η * dloss 0 * Programs.Training.gram ξ ξ') ^ 2
        * ∫ u, φ' (Programs.Training.hinit ξ u) ^ 2 ∂(Programs.stdPi d)) ∧
  (0 < ∫ u, φ' (Programs.Training.hinit ξ u) ^ 2 ∂(Programs.stdPi d) →
    η * dloss 0 * Programs.Training.gram ξ ξ' ≠ 0 →
    0 < (η * dloss 0 * Programs.Training.gram ξ ξ') ^ 2
      * ∫ u, φ' (Programs.Training.hinit ξ u) ^ 2 ∂(Programs.stdPi d)) ∧
  (∀ c, ξ ≠ 0 → c ≠ 0 →
    0 < c ^ 2 * ∫ u, Ops.reluVjp 1 (Programs.Training.hinit ξ u) ^ 2 ∂(Programs.stdPi d)) ∧
  (∀ c, c ≠ 0 →
    0 < c ^ 2 * ∫ u, Ops.siluVjp 1 (Programs.Training.hinit ξ u) ^ 2 ∂(Programs.stdPi d)) ∧
  (∀ c, c ≠ 0 →
    0 < c ^ 2 * ∫ u, Gelu.geluD (Programs.Training.hinit ξ u) ^ 2 ∂(Programs.stdPi d)) ∧
  Programs.Training.outLimit φ φ' η (dloss 0) ξ ξ'
    = ∫ z, Programs.Training.limF φ φ' η (dloss 0) (Programs.Training.gram ξ ξ') z
        ∂((Programs.stdPi (d + 1)).map (Programs.Training.rowZ ξ ξ')) ∧
  HasGaussianLaw (Programs.Training.rowZ ξ ξ') (Programs.stdPi (d + 1)) ∧
  (∀ a, ∫ r, Programs.Training.rowZ ξ ξ' r a ∂(Programs.stdPi (d + 1)) = 0) ∧
  (∀ a b, cov[fun r => Programs.Training.rowZ ξ ξ' r a, fun r => Programs.Training.rowZ ξ ξ' r b;
      Programs.stdPi (d + 1)] = Programs.Training.zCov ξ ξ' a b) ∧
  (∀ ν : Measure (Fin 3 → ℝ), IsGaussian ν → (∀ a, ∫ z, z a ∂ν = 0) →
    (∀ a b, cov[fun z => z a, fun z => z b; ν] = Programs.Training.zCov ξ ξ' a b) →
    Programs.Training.outLimit φ φ' η (dloss 0) ξ ξ'
      = ∫ z, Programs.Training.limF φ φ' η (dloss 0) (Programs.Training.gram ξ ξ') z ∂ν)
""",
)

TRAINING_STEP_NTK_CONTRAST = Claim(
    name="training_step_ntk_contrast",
    used_by=("validation (tests/test_programs_training.py): the contrast to `training_step_mup_limit`: under NTK "
             "scaling the features do not move (lazy training)"),
    statement=("NTK scaling of the same network (" "readout multiplier m = 1/√n, lrU = lrV = η; "
               "`training_step_exact` otherwise): (1) exactly, at every width, h̄'_i - h̄_i = "
               "-η χ (⟨ξ,ξ̄⟩/d) n^(-1/2) v_i φ'(h_i); (2) with φ Lipschitz, φ' measurable and bounded and ANY "
               "continuous loss derivative ℓ' (e.g. χ = f - y, squared loss), the mean square of the feature change "
               "→ 0 in probability (it is O(1/n): checked numerically, slope -1). Proof of (2): the NTK output at "
               "init f = (1/√n) Σ_i v_i φ(h_i) is not a constant in the limit but it is tight: E f = 0 and "
               "Var f = Var(Z^v φ(Z^h)) at every width, so P(|f| >= K) <= Var/K² (Chebyshev, "
               "`Programs.Training.ntk_out_tight`); on |f| < K, |χ| <= max over [-K, K] of |ℓ'|, and the n^(-1) "
               "factor does the rest."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ M η : ℝ) (ξ ξ' : Fin d → ℝ),
  (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → Measurable φ' → (∀ x, |φ' x| ≤ M) → Continuous dloss →
  (∀ (n : ℕ) (E : Fin n → Fin (d + 1) → ℝ) (i : Fin n),
    Programs.Training.hidAfter φ φ' dloss (1 / Real.sqrt n) η (Programs.Training.Ue E) (Programs.Training.ve E)
        ξ ξ' i - Programs.Training.hid (Programs.Training.Ue E) ξ' i
      = -(η * Programs.Training.chi φ dloss (1 / Real.sqrt n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ
          * Programs.Training.gram ξ ξ') * (1 / Real.sqrt n)
        * (Programs.Training.vrow (E i) * φ' (Programs.Training.hrow ξ (E i)))) ∧
  Programs.CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n
        (fun i => Programs.Training.hidAfter φ φ' dloss (1 / Real.sqrt n) η (Programs.Training.Ue E)
            (Programs.Training.ve E) ξ ξ' i - Programs.Training.hid (Programs.Training.Ue E) ξ' i))
      0
""",
)

TRAINING_MULTISTEP_MUP_LIMIT = Claim(
    name="training_multistep_mup_limit",
    used_by=("validation (tests/test_programs_training.py): stage 4 of the Tensor Programs master theorem for T "
             "μP SGD steps of the one-hidden-layer network (TP4's limit recursion); backs the engine's width "
             "exponent 0 for the feature and output change after any fixed number of steps"),
    statement=("T μP SGD steps (m = 1/n, lrU = lrV = η n) on one training input ξ, in probability as n → ∞, no "
               "rate. " + _TRAINING_NET + " The network after t steps is `Programs.Training.traj t` (the executed "
               "step iterated) and χ_t = ℓ'(f_t) (`chiHat`). (1) Exactly, at every width: the pre-activations on ξ "
               "and on any ξ̄ and the readout after t steps are the per-row recursion `rs t` (Tensor Programs IV: "
               "h^(t+1) = h^t - η χ_t (|ξ|²/d) v^t φ'(h^t), h̄^(t+1) = h̄^t - η χ_t (⟨ξ,ξ̄⟩/d) v^t φ'(h^t), "
               "v^(t+1) = v^t - η χ_t φ(h^t)) applied to the initial row and the realised χ_0, ..., χ_(t-1). "
               "(2) The limit loss gradients χ̊ (`thetaStar`) satisfy the TP4 recursion χ̊_t = ℓ'(E fRow_t(χ̊)), "
               "f̊_t = E[Z^(v_t) φ(Z^(h_t))] under the row law N(0, I_(d+1)), and χ̊_0 = ℓ'(0). (3) For every t: "
               "χ_t → χ̊_t; the output on any ξ̄ after t steps → E[Z^(v_t) φ(Z^(h̄_t))]; ms(h̄^t - h̄^0) → "
               "E[(Z^(h̄_t) - Z^(h̄_0))²]. (4) At t = 1 the limit is the one-step `outLimit`. Hypotheses: φ and φ' "
               "Lipschitz (tanh, sigmoid, gelu, silu; relu is excluded HERE from step 2 on: φ' is then evaluated at a "
               "pre-activation that depends on χ_0, and the Lipschitz-in-χ bound needs φ' Lipschitz; relu is covered "
               "by the sandwich argument in `training_batch_sgd_limit`, B = 1), ℓ' continuous. "
               "Proof: by strong induction over t, a law of large numbers with the VECTOR of random parameters "
               "(χ_0, ..., χ_(t-1)) converging coordinatewise (`Programs.Training.lln_paramT`), applied to row "
               "functions that are locally Lipschitz in the parameters with polynomial envelopes in the row "
               "(`Programs.Training.LocPoly`, closed under +, ×, Lipschitz maps), then continuity of ℓ'. No "
               "Gaussian conditioning: with fixed fan-in d and no n x n matrix the rows stay iid. Single training "
               "input; a fixed batch (one parameter per (step, sample)) is `training_batch_sgd_limit`."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ Lφ' η : ℝ) (ξ ξ' : Fin d → ℝ),
  (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → (∀ x y, |φ' x - φ' y| ≤ Lφ' * |x - y|) → Continuous dloss →
  (∀ t, Programs.Training.thetaStar φ φ' dloss η ξ t
      = dloss (∫ r, Programs.Training.fRow φ φ' η ξ t (Programs.Training.thetaStar φ φ' dloss η ξ) r
          ∂(Programs.stdPi (d + 1)))) ∧
  Programs.Training.thetaStar φ φ' dloss η ξ 0 = dloss 0 ∧
  (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) (i : Fin n),
    Programs.Training.hid (Programs.Training.traj φ φ' dloss η ξ E t).1 ξ i
        = (Programs.Training.rs φ φ' η ξ ξ' t (Programs.Training.chiHat φ φ' dloss η ξ E) (E i)).1 ∧
    Programs.Training.hid (Programs.Training.traj φ φ' dloss η ξ E t).1 ξ' i
        = (Programs.Training.rs φ φ' η ξ ξ' t (Programs.Training.chiHat φ φ' dloss η ξ E) (E i)).2.1 ∧
    (Programs.Training.traj φ φ' dloss η ξ E t).2 i
        = (Programs.Training.rs φ φ' η ξ ξ' t (Programs.Training.chiHat φ φ' dloss η ξ E) (E i)).2.2) ∧
  (∀ t, Programs.CvP (fun n => Limits.weightLaw n (d + 1))
      (fun _ E => Programs.Training.chiHat φ φ' dloss η ξ E t) (Programs.Training.thetaStar φ φ' dloss η ξ t)) ∧
  (∀ t, Programs.CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Programs.Training.out φ (1 / n) (Programs.Training.traj φ φ' dloss η ξ E t).1
        (Programs.Training.traj φ φ' dloss η ξ E t).2 ξ')
      (∫ r, (Programs.Training.rs φ φ' η ξ ξ' t (Programs.Training.thetaStar φ φ' dloss η ξ) r).2.2
          * φ (Programs.Training.rs φ φ' η ξ ξ' t (Programs.Training.thetaStar φ φ' dloss η ξ) r).2.1
          ∂(Programs.stdPi (d + 1)))) ∧
  (∀ t, Programs.CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n (fun i => Programs.Training.hid (Programs.Training.traj φ φ' dloss η ξ E t).1 ξ' i
        - Programs.Training.hid (Programs.Training.Ue E) ξ' i))
      (∫ r, ((Programs.Training.rs φ φ' η ξ ξ' t (Programs.Training.thetaStar φ φ' dloss η ξ) r).2.1
          - Programs.Training.hrow ξ' r) ^ 2 ∂(Programs.stdPi (d + 1)))) ∧
  ∫ r, (Programs.Training.rs φ φ' η ξ ξ' 1 (Programs.Training.thetaStar φ φ' dloss η ξ) r).2.2
      * φ (Programs.Training.rs φ φ' η ξ ξ' 1 (Programs.Training.thetaStar φ φ' dloss η ξ) r).2.1
      ∂(Programs.stdPi (d + 1))
    = Programs.Training.outLimit φ φ' η (dloss 0) ξ ξ'
""",
)

TRAINING_ADAM_STEP_LIMIT = Claim(
    name="training_adam_step_limit",
    used_by=("validation (tests/test_programs_training.py): the shipped EngineOptimizer's first parameter update "
             "equals Lean's adamDir formula for several bias pairs, and the μP limit of one Adam step of the "
             "one-hidden-layer "
             "network (Tensor Programs IVb, simplest case); backs the engine's Adam rules for it (lr Θ(1) on the "
             "input weights, ε ∝ 1/n for gradients of size 1/n) and the Θ(1) feature change under Adam"),
    statement=("One μP Adam step, in probability as n → ∞, no rate. " + _TRAINING_NET_BASE + " Adam's first step "
               "(`Programs.Training.adamFirst`, the formula of `calculus.Elementwise.execute` at t = 1 with zero initial "
               "moments and bias correction) is, for β₁, β₂ ≠ 1, the entrywise sign-like map g / (|g| + ε) "
               "(`adamDir`), which is (1/ε)-Lipschitz for ε > 0. μP in this gauge: learning rate η and epsilon "
               "ε/n on both U and v (the gradients are O(1/n) per entry; ε must scale with them, as the engine "
               "derives, else the step is pure sign or pure SGD). (1) Exactly, at every width: h̄'_i = h̄_i + "
               "adamFeat(χ, row i) = h̄_i - η (1/√d) Σ_j ξ̄_j ψ(χ v_i φ'(h_i) ξ_j/√d) and f' = (1/n) Σ_i "
               "adamMap(χ, row i), ψ = adamDir ε. (2) f' → E adamMap(χ̊, Z) and ms(h̄' - h̄) → E adamFeat(χ̊, Z)² "
               "(Θ(1): feature learning), χ̊ = ℓ'(0). Unlike SGD the limit depends on the coordinates ξ_j of the "
               "input, not only on the Gram ⟨ξ,ξ̄⟩ (Adam is not rotation invariant). Hypotheses: φ Lipschitz, φ' "
               "measurable and bounded (relu included), ε > 0 FIXED (ε → 0, pure sign, is discontinuous and "
               "excluded), β₁, β₂ ≠ 1, ℓ' continuous at 0. Proof: `lln_paramT` with the one parameter χ and the "
               "`LocPoly` calculus (ψ Lipschitz). Later Adam steps (moments, t >= 2, on a batch): "
               "`training_adam_multistep_limit`. Adam on n x n matrices (entrywise nonlinear in a rank-one gradient: "
               "TP IVb's outer nonlinearities) is not covered."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ M β₁ β₂ ε η : ℝ) (ξ ξ' : Fin d → ℝ),
  (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → Measurable φ' → (∀ x, |φ' x| ≤ M) → ContinuousAt dloss 0 →
  β₁ ≠ 1 → β₂ ≠ 1 → 0 < ε →
  (∀ g, Programs.Training.adamFirst β₁ β₂ ε g = Programs.Training.adamDir ε g) ∧
  (∀ x y, |Programs.Training.adamDir ε x - Programs.Training.adamDir ε y| ≤ 1 / ε * |x - y|) ∧
  (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ),
    Programs.Training.out φ (1 / n)
        (Programs.Training.adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Programs.Training.Ue E) (Programs.Training.ve E) ξ)
        (Programs.Training.adamV φ dloss (1 / n) η (ε / n) β₁ β₂ (Programs.Training.Ue E) (Programs.Training.ve E) ξ) ξ'
      = (∑ i, Programs.Training.adamMap φ φ' η ε
          (Programs.Training.chi φ dloss (1 / n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ) ξ ξ' (E i)) / n ∧
    ∀ i, Programs.Training.hid
        (Programs.Training.adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Programs.Training.Ue E) (Programs.Training.ve E) ξ)
        ξ' i
      = Programs.Training.hrow ξ' (E i) + Programs.Training.adamFeat φ' η ε
          (Programs.Training.chi φ dloss (1 / n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ) ξ ξ' (E i)) ∧
  Programs.CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Programs.Training.out φ (1 / n)
        (Programs.Training.adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Programs.Training.Ue E) (Programs.Training.ve E) ξ)
        (Programs.Training.adamV φ dloss (1 / n) η (ε / n) β₁ β₂ (Programs.Training.Ue E) (Programs.Training.ve E) ξ) ξ')
      (∫ r, Programs.Training.adamMap φ φ' η ε (dloss 0) ξ ξ' r ∂(Programs.stdPi (d + 1))) ∧
  Programs.CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n
        (fun i => Programs.Training.hid (Programs.Training.adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂
            (Programs.Training.Ue E) (Programs.Training.ve E) ξ) ξ' i
          - Programs.Training.hid (Programs.Training.Ue E) ξ' i))
      (∫ r, Programs.Training.adamFeat φ' η ε (dloss 0) ξ ξ' r ^ 2 ∂(Programs.stdPi (d + 1)))
""",
)

TRAINING_ADAM_FEATURE_POSITIVITY = Claim(
    name="training_adam_feature_positivity",
    used_by=("validation (tests/test_programs_training.py): EngineOptimizer self-input updates match the "
             "coordinatewise formula for ReLU, exact GELU, and SiLU, including sparse and zero-update cases"),
    statement=("For fixed-fan-in one-hidden-layer μP, the first Adam self-input feature-change limit is positive "
               "when η, χ, and ξ are nonzero, ε > 0, and the bounded measurable derivative has positive Gaussian "
               "support. ReLU, exact GELU, and SiLU satisfy the support condition."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (Lφ M β₁ β₂ η ε : ℝ) (ξ : Fin d → ℝ),
  (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → Measurable φ' → (∀ x, |φ' x| ≤ M) →
  ContinuousAt dloss 0 → β₁ ≠ 1 → β₂ ≠ 1 → η ≠ 0 → 0 < ε → dloss 0 ≠ 0 → ξ ≠ 0 →
  0 < (Programs.stdPi d) {u | φ' (Programs.Training.hinit ξ u) ≠ 0} →
  ∃ c, 0 < c ∧ Programs.CvP (fun n => Limits.weightLaw n (d + 1))
    (fun n E => Ops.meanSquare n (fun i =>
      Programs.Training.hid (Programs.Training.adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂
        (Programs.Training.Ue E) (Programs.Training.ve E) ξ) ξ i -
      Programs.Training.hid (Programs.Training.Ue E) ξ i)) c
""",
)

_ROW_PROGRAM = ("Proof (`Training/RowProg.lean`): with fixed fan-in d and no n x n matrix every quantity is a row "
                "average of a function of the iid row and of the realised loss gradients θ (one per (step, sample)); "
                "`rowProg_limit` proves θ_p → θ*_p (`progStar`) by strong induction from a law of large numbers at "
                "random parameters (`lln_LPS`) for row functions that are locally Lipschitz in θ outside 'bad' sets "
                "of vanishing measure, with polynomial envelopes (`LocPolyS`, closed under +, ×, Lipschitz maps of one "
                "and two variables, jump maps and Adam's ratio). The bad sets are the sandwich argument for relu': near "
                "the kink a small change of θ flips relu', on a region whose measure → 0 when the limit pre-activation "
                "has no atom at 0. ")

_JUMP = ("φ': either Lipschitz (tanh, sigmoid, gelu, silu), or bounded, measurable and Lipschitz on each side of 0 "
         "(relu' = 1[x > 0] with any value at 0) under the NO-ATOM hypothesis that the limit pre-activation of every "
         "training input has no atom at 0 at every step (proved at step 0 for a nonzero input: it is N(0, |x|²/d), "
         "`noAtom_zero`; at later steps it is ASSUMED; tests/test_programs_training.py measures P(|h| < δ)/δ "
         "bounded as δ → 0 at steps 1 and 2, i.e. a bounded density near 0). It requires every training input "
         "ξ_b ≠ 0: for ξ_b = 0 the pre-activation is identically 0 and the hypothesis is false, so the relu branch "
         "is then vacuous. It is stated for every step s, not only s < t (a horizon-restricted version would need "
         "a horizon-restricted `rowProg_limit`). ")

TRAINING_BATCH_SGD_LIMIT = Claim(
    name="training_batch_sgd_limit",
    conditional_on=("no atom at 0 of later steps' limit pre-activations",),
    used_by=("validation (tests/test_programs_training.py): Tensor Programs IV for T μP SGD steps on a fixed batch of "
             "the one-hidden-layer network, relu included; backs the engine's width exponent 0 for the feature and "
             "output change after any fixed number of batch steps"),
    statement=("T μP SGD steps on a fixed batch ξ_0, ..., ξ_(B-1) (gradient of the mean loss (1/B) Σ_b ℓ_b(f(ξ_b)), "
               "m = 1/n, lr = η n), in probability as n → ∞, no rate. " + _TRAINING_NET_BASE + " Executed run: "
               "`Programs.Training.trajB`; realised loss gradients χ_(t,b) at index p = t B + b: `chiHatB`. (1) Exactly, "
               "at every width: every row (U_i, v_i) after t steps is the per-row recursion `rsB t` of the initial row "
               "at the realised χ's (u ← u - η (1/B) Σ_b χ_b v φ'(⟨u,ξ_b⟩/√d) ξ_b/√d, v ← v - η (1/B) Σ_b χ_b "
               "φ(⟨u,ξ_b⟩/√d)), and χ_p = ℓ'_b((1/n) Σ_i fRowB_p(χ, row i)). (2) The limit gradients `thetaStarB` "
               "satisfy χ̊_p = ℓ'_b(E fRowB_p(χ̊)) under the row law N(0, I_(d+1)). (3) Under the hypotheses on φ' "
               "below: χ_p → χ̊_p for every p; the output on any input x after t steps → E[v^t φ(⟨u^t,x⟩/√d)]; "
               "ms(h^t(x) - h^0(x)) → E[(⟨u^t - u^0, x⟩/√d)²]. Per-sample weights are fully general: "
               "for arbitrary fixed a_b, set the theorem's dloss b = a_b ℓ'_b, giving SGD on "
               "(1/B) Σ_b a_b ℓ_b(f(ξ_b)); neither equal nor nonzero weights are required. Hypotheses: φ Lipschitz, "
               "each weighted derivative a_b ℓ'_b continuous; " + _JUMP +
               _ROW_PROGRAM + "A learned input bias is the special case of an extra constant input coordinate (bias "
               "init N(0, 1/(d+1)) and lr in the same μP scaling, up to O(1) constants); a second readout is not "
               "formalized (same argument, row (u, v_1, v_2))."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (Lφ η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ),
  (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → (∀ b, Continuous (dloss b)) →
  (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) (i : Fin n),
    (Programs.Training.trajB φ φ' dloss η B ξs E t).1 i
      = (Programs.Training.rsB φ φ' η B ξs t (Programs.Training.chiHatB φ φ' dloss η B ξs E) (E i)).1 ∧
    (Programs.Training.trajB φ φ' dloss η B ξs E t).2 i
      = (Programs.Training.rsB φ φ' η B ξs t (Programs.Training.chiHatB φ φ' dloss η B ξs E) (E i)).2) ∧
  (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (p : ℕ), Programs.Training.chiHatB φ φ' dloss η B ξs E p
    = dloss (p % B) ((∑ i, Programs.Training.fRowB φ φ' η B ξs p (Programs.Training.chiHatB φ φ' dloss η B ξs E)
        (E i)) / n)) ∧
  (∀ p, Programs.Training.thetaStarB φ φ' dloss η B ξs p
    = dloss (p % B) (∫ r, Programs.Training.fRowB φ φ' η B ξs p (Programs.Training.thetaStarB φ φ' dloss η B ξs) r
        ∂(Programs.stdPi (d + 1)))) ∧
  (∀ x : Fin d → ℝ, x ≠ 0 → Programs.stdPi (d + 1) {r | Programs.Training.hu (Fin.init r) x = 0} = 0) ∧
  ((∃ L', ∀ x y, |φ' x - φ' y| ≤ L' * |x - y|) ∨
    (Measurable φ' ∧ ∃ M L', (∀ x, |φ' x| ≤ M) ∧ 0 ≤ L' ∧
      (∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|) ∧
      (∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|) ∧
      (∀ s b, b < B →
        Programs.stdPi (d + 1) {r | Programs.Training.hu (Programs.Training.rsB φ φ' η B ξs s
          (Programs.Training.thetaStarB φ φ' dloss η B ξs) r).1 (ξs b) = 0} = 0)) →
    (∀ p, Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun _ E => Programs.Training.chiHatB φ φ' dloss η B ξs E p) (Programs.Training.thetaStarB φ φ' dloss η B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Programs.Training.out φ (1 / n) (Programs.Training.trajB φ φ' dloss η B ξs E t).1
          (Programs.Training.trajB φ φ' dloss η B ξs E t).2 x)
        (∫ r, (Programs.Training.rsB φ φ' η B ξs t (Programs.Training.thetaStarB φ φ' dloss η B ξs) r).2
          * φ (Programs.Training.hu (Programs.Training.rsB φ φ' η B ξs t (Programs.Training.thetaStarB φ φ' dloss η B ξs)
              r).1 x) ∂(Programs.stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n (fun i => Programs.Training.hid (Programs.Training.trajB φ φ' dloss η B ξs E t).1 x i
          - Programs.Training.hid (Programs.Training.Ue E) x i))
        (∫ r, (Programs.Training.hu (Programs.Training.rsB φ φ' η B ξs t (Programs.Training.thetaStarB φ φ' dloss η B ξs)
            r).1 x - Programs.Training.hu (Fin.init r) x) ^ 2 ∂(Programs.stdPi (d + 1)))))
""",
)

TRAINING_ADAM_MULTISTEP_LIMIT = Claim(
    name="training_adam_multistep_limit",
    conditional_on=("no atom at 0 of later steps' limit pre-activations",),
    used_by=("validation (tests/test_programs_training.py): the μP limit of T Adam steps (bias-corrected EMA "
             "moments) on a fixed batch of the one-hidden-layer network, relu included; backs the engine's Adam rules "
             "(lr Θ(1) and ε ∝ 1/n on the input weights) beyond the first step"),
    statement=("T μP Adam steps on a fixed batch, in probability as n → ∞, no rate. " + _TRAINING_NET_BASE + " Executed "
               "run `Programs.Training.trajA`: the shipped Adam of `calculus.Elementwise.execute` entrywise (m ← β₁ m + (1-β₁) g, "
               "w ← β₂ w + (1-β₂) g², update (m/(1-β₁^t))/(√(w/(1-β₂^t)) + ε/n), `adamUpd`), lr η and epsilon ε/n on "
               "U and v (μP in this gauge), gradient of the mean batch loss; loss gradients `chiHatA`. (1) Exactly, at "
               "every width: after t steps U_i, v_i follow the per-row recursion `rsA` at the realised "
               "χ's, with rescaled moments m_exec = m/n, w_exec = N²/n² (N = n √w_exec, so the per-row update is "
               "(m/(1-β₁^t))/(N/√(1-β₂^t) + ε), Θ(1)); χ_p is ℓ'_b of a row average. (2) Unless β₂ = 0 < β₁, |m| <= K_t N per "
               "coordinate (`momK`: K_0 = 0, K_(t+1) = β₁ K_t/√β₂ + (1-β₁)/√(1-β₂); β₂ = 0, β₁ = 0: K_(t+1) = 1), a "
               "gradient-free bound on the step; the limit does not need it (N = √(β₂ N² + (1-β₂) g²) is Lipschitz, "
               "`emaN_lip`, and the ε > 0 in the denominator bounds the ratio by |m|/ε, so the update is locally "
               "Lipschitz in the loss gradients with polynomial growth, `LPS.ratio`). Throughout: "
               "0 <= β₁ < 1 (β₁ = 1 would divide by 1 - β₁^t = 0: Lean's x/0 = 0 against torch's NaN), "
               "0 <= β₂ < 1 (β₂ = 0: the second moment is the current g²). (3) The limit gradients `thetaStarA` "
               "satisfy χ̊_p = ℓ'_b(E fRowA_p(χ̊)); χ_p → χ̊_p, the output after t steps on any x and ms(h^t(x) - "
               "h^0(x)) converge, under the hypotheses on φ' below and ε > 0 FIXED (ε → 0, pure sign, is "
               "discontinuous and excluded). Hypotheses: φ Lipschitz, ℓ'_b continuous; " + _JUMP + _ROW_PROGRAM +
               "Adam on an n x n matrix (TP IVb's outer nonlinearities) is not covered."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (Lφ η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ),
  (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → (∀ b, Continuous (dloss b)) →
  0 ≤ β₁ → β₁ < 1 → 0 ≤ β₂ → β₂ < 1 → 0 < ε →
  (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (t : ℕ) (i : Fin n),
    (Programs.Training.trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U i
      = (Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs t (Programs.Training.chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)).u ∧
    (Programs.Training.trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v i
      = (Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs t (Programs.Training.chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)).v ∧
    (∀ j, (Programs.Training.trajA φ φ' dloss η ε β₁ β₂ B ξs E t).mU i j
      = (Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs t (Programs.Training.chiHatA φ φ' dloss η ε β₁ β₂ B ξs E)
          (E i)).m j / n) ∧
    (∀ j, (Programs.Training.trajA φ φ' dloss η ε β₁ β₂ B ξs E t).wU i j
      = (Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs t (Programs.Training.chiHatA φ φ' dloss η ε β₁ β₂ B ξs E)
          (E i)).N j ^ 2 / n ^ 2)) ∧
  (∀ {n : ℕ} (E : Fin n → Fin (d + 1) → ℝ) (p : ℕ), Programs.Training.chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p
    = dloss (p % B) ((∑ i, Programs.Training.fRowA φ φ' η ε β₁ β₂ B ξs p
        (Programs.Training.chiHatA φ φ' dloss η ε β₁ β₂ B ξs E) (E i)) / n)) ∧
  (∀ p, Programs.Training.thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p = dloss (p % B)
    (∫ r, Programs.Training.fRowA φ φ' η ε β₁ β₂ B ξs p (Programs.Training.thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r
      ∂(Programs.stdPi (d + 1)))) ∧
  ((β₂ = 0 → β₁ = 0) → ∀ (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) (j : Fin d),
    |(Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs t θ r).m j|
      ≤ Programs.Training.momK β₁ β₂ t * (Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs t θ r).N j) ∧
  ((∃ L', ∀ x y, |φ' x - φ' y| ≤ L' * |x - y|) ∨
    (Measurable φ' ∧ ∃ M L', (∀ x, |φ' x| ≤ M) ∧ 0 ≤ L' ∧
      (∀ x y, 0 < x → 0 < y → |φ' x - φ' y| ≤ L' * |x - y|) ∧
      (∀ x y, x < 0 → y < 0 → |φ' x - φ' y| ≤ L' * |x - y|) ∧
      (∀ s b, b < B → Programs.stdPi (d + 1)
        {r | Programs.Training.hu (Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs s
          (Programs.Training.thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u (ξs b) = 0} = 0)) →
    (∀ p, Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun _ E => Programs.Training.chiHatA φ φ' dloss η ε β₁ β₂ B ξs E p)
        (Programs.Training.thetaStarA φ φ' dloss η ε β₁ β₂ B ξs p)) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Programs.Training.out φ (1 / n) (Programs.Training.trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U
          (Programs.Training.trajA φ φ' dloss η ε β₁ β₂ B ξs E t).v x)
        (∫ r, (Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs t (Programs.Training.thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).v
          * φ (Programs.Training.hu (Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs t
              (Programs.Training.thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x) ∂(Programs.stdPi (d + 1)))) ∧
    (∀ (t : ℕ) (x : Fin d → ℝ), Programs.CvP (fun n => Limits.weightLaw n (d + 1))
        (fun n E => Ops.meanSquare n
          (fun i => Programs.Training.hid (Programs.Training.trajA φ φ' dloss η ε β₁ β₂ B ξs E t).U x i
            - Programs.Training.hid (Programs.Training.Ue E) x i))
        (∫ r, (Programs.Training.hu (Programs.Training.rsA φ φ' η ε β₁ β₂ B ξs t
            (Programs.Training.thetaStarA φ φ' dloss η ε β₁ β₂ B ξs) r).u x
          - Programs.Training.hu (Fin.init r) x) ^ 2 ∂(Programs.stdPi (d + 1)))))
""",
)

CLAIMS: tuple[Claim, ...] = (NETSOR_RESAMPLE_LAW, NETSOR_REUSE_MASTER_THEOREM, NETSOR_REUSE_LIMIT_KERNEL,
                             NETSOR_TRANSPOSE_RESAMPLE_LAW, NETSOR_TRANSPOSE_MASTER_THEOREM, GAUSSIAN_STEIN,
                             NETSOR_TRANSPOSE_ZDOT, NETSOR_USED_ONCE_FROM_REUSE, NETSOR_GENERAL_RESAMPLE_LAW,
                             NETSOR_GENERAL_MASTER_THEOREM, NETSOR_GENERAL_SPECIAL_CASES,
                             NETSOR_HYPOTHESES_SATISFIABLE, NETSOR_MOMENT_MASTER_THEOREM, NETSOR_RANK_STABILITY,
                             NETSOR_RANK_STABILITY_GENERAL,
                             NETSOR_MOMENT_MASTER_STABLE, NETSOR_MLP_SGD_STEP_LIMIT_FREE, NETSOR_MLP_T_STEPS_FREE,
                             NETSOR_MLP_T_STEPS_EXECUTED_FREE,
                             NETSOR_FIRST_USE_PIVOT,
                             NETSOR_MOMENT_ZDOT_STEIN, NETSOR_MLP_SGD_STEP_LIMIT, NETSOR_MLP_SGD_STEP_EXECUTED,
                             NETSOR_MLP_TANH_LOGISTIC, NETSOR_LATER_USE_PIVOT, NETSOR_MLP_T_STEPS, NETSOR_YANG_ZDOT,
                             NETSOR_ZDOT_IDENTIFICATION, NETSOR_MLP_T_STEPS_EXECUTED,
    TRAINING_STEP_EXACT, TRAINING_STEP_MUP_LIMIT, TRAINING_STEP_NTK_CONTRAST,
    TRAINING_MULTISTEP_MUP_LIMIT, TRAINING_ADAM_STEP_LIMIT, TRAINING_ADAM_FEATURE_POSITIVITY,
    TRAINING_BATCH_SGD_LIMIT,
    TRAINING_ADAM_MULTISTEP_LIMIT)

# further Lean theorems (the lemmas the claims are built from) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "Programs.rank_one", "Programs.map_linear_orthonormal", "Programs.indepFun_linear",
    "Programs.map_prod_congr", "Programs.measurePreserving_snocCol", "Programs.weightLaw_map_initCol",
    "Programs.lln_pi_gen", "Programs.CvP.comp₂", "Programs.CvP.transport",
    "Programs.measurable_cholRec", "Programs.cholRec_cvp",
    "Programs.gs_orth", "Programs.gs_chol", "Programs.gs_congr",
    "Programs.linear_recon", "Programs.reconWith_eq_split", "Programs.recon_snocCol",
    "Programs.fibre", "Programs.resample_joint", "Programs.resample_law",
    "Programs.lln_mv", "Programs.resG_eq_mv", "Programs.gram_cvp", "Programs.Lmat_cvp",
    "Programs.netsor_master_reuse", "Programs.nonDegenerate_of_used_once",
    "Programs.limGram_stage", "Programs.cholRec_congr", "Programs.limStage_eq_cholRec",
    "Programs.cholRec_inner_offdiag", "Programs.cholRec_inner_diag", "Programs.cholRec_inner_ne",
    "Programs.gs_radicand", "Programs.limGram_radicand_nonneg", "Programs.integral_mv_mul",
    "Programs.limit_kernel", "Programs.netsor_reuse_second_moments",
    "Programs.cholRec_delta", "Programs.nonDegenerate_example",
    "Programs.col_kill", "Programs.map_colSplit", "Programs.map_rowSplit", "Programs.resT_col_fwd",
    "Programs.linear_reconWith_fwd", "Programs.linearT_reconWith", "Programs.reconWith_snoc", "Programs.fibreT",
    "Programs.resampleT_joint", "Programs.resampleT_law", "Programs.LocPL.comp_pl", "Programs.LocPL.mul",
    "Programs.lln_param", "Programs.resT_eq_phi", "Programs.locPL_phiT", "Programs.integral_init_mul_last",
    "Programs.thetaHat_cvp", "Programs.netsorT_master", "Programs.phiT_of_b_zero", "Programs.limit_gia",
    "Programs.fwdThenBwd_example",
    "Programs.stein_gaussianReal", "Programs.stein_stdPi", "Programs.stein_stdPi_pl", "Programs.norm_fderiv_le_of_pl",
    "Programs.phiT_castLE", "Programs.thetaStar_castLE", "Programs.stdPi_map_castLE", "Programs.differentiable_phiT",
    "Programs.phiT_fwd_coord", "Programs.integral_inp_sq", "Programs.zdot_numerator",
    "Programs.zdot_stein", "Programs.zdot_eq_zero_iff", "Programs.zdot_eq_zero_of_indep", "Programs.zdot_of_input_eq_out",
    "Programs.stdG_map_comp", "Programs.matsLaw_map_blk", "Programs.indepFun_toPS_blk", "Programs.matsLaw_map_toPS",
    "Programs.progLaw_map_gvars", "Programs.integral_scaled_eq_gaussIter", "Programs.limStage_used_once",
    "Programs.integral_limStage_used_once", "Programs.netsor_master_of_reuse",
    "Programs.col_rest", "Programs.map_colSplitT", "Programs.gvarsT_eq_Fprog", "Programs.ansStep_eq_ansU",
    "Programs.Umat_snoc", "Programs.Ustep_Umat_fwd", "Programs.Ustep_Umat_bwd", "Programs.fibreG",
    "Programs.resampleGen_joint", "Programs.resampleGen_law",
    "Programs.rowInv_succ", "Programs.resGen_eq_rowmap", "Programs.locPL_stG", "Programs.cvp_norm_parG",
    "Programs.gramG_stage", "Programs.thetaHatG_cvp", "Programs.netsorGen_master", "Programs.limit_unique",
    "Programs.cholRec_classmap", "Programs.gvarsT_false",
    "Programs.netsorGen_reduces_to_reuse", "Programs.netsorGen_agrees_fwdThenBwd",
    "Programs.nonDegenerateG_example", "Programs.gia_fails_example",
    "Programs.Training.lln_param", "Programs.Training.outLimit_eq_map",
    "Programs.Training.lln_paramT", "Programs.Training.gaussian_ext_fin", "Programs.Training.ntk_out_tight",
    "Programs.GenX.resampleGen_law", "Programs.GenX.meas_xM", "Programs.GenX.momF_snoc", "Programs.GenX.inpM_eq_xin",
    "Programs.GenX.rowInv_succ", "Programs.GenX.resGenM_eq_rowmap", "Programs.GenX.momF_resGenM",
    "Programs.GenX.momF_top_resGenM", "Programs.GenX.locPL_inpM", "Programs.GenX.locPL_stGM",
    "Programs.GenX.locPL_mom_zGM", "Programs.GenX.thetaHatGM_cvp", "Programs.GenX.momStar_eq",
    "Programs.GenX.netsorGenM_master", "Programs.GenX.netsorGenM_moments", "Programs.GenX.cholRec_first",
    "Programs.isOpenPosMeasure_stdPi", "Programs.GenX.pivot_first_ne", "Programs.GenX.zG_first_use",
    "Programs.GenX.jointPL_mlpPhi", "Programs.GenX.jointPL_mlpPsi", "Programs.GenX.mlp_nonDegenerate",
    "Programs.GenX.mlp_step_limit", "Programs.GenX.differentiable_stGM", "Programs.GenX.zdotStar_eq_cov",
    "Programs.GenX.zdotGM_stein", "Programs.GenX.zdotGM_eq_zero_of_indep",
    "Programs.GenX.mlp_m4_zero", "Programs.GenX.integral_coord_mul_eq_zero", "Programs.GenX.gvarsT_restrict",
    "Programs.GenX.gvarsT_col", "Programs.GenX.netGradV_hasDerivAt", "Programs.GenX.netGradW_hasDerivAt",
    "Programs.GenX.netGradU_hasDerivAt", "Programs.GenX.net_step_eq_program", "Programs.GenX.out_after_limit",
    "Programs.GenX.feature_change_limit", "Programs.GenX.hasDerivAt_tanh", "Programs.GenX.hasDerivAt_logistic",
    "Programs.GenX.tanh_logistic_hyps", "Programs.GenX.tanh_logistic_out_after_limit",
    "Programs.GenX.stG_castLE", "Programs.GenX.stG_update_lt", "Programs.GenX.zG_update_self",
    "Programs.GenX.sg_dir_rec", "Programs.GenX.gs_bilin", "Programs.GenX.pivot_sq_eq", "Programs.GenX.pivot_ne_of_dep",
    "Programs.GenX.jointPL_tPhi", "Programs.GenX.jointPL_tPsi", "Programs.GenX.t_pivots",
    "Programs.GenX.mlpT_nonDegenerate", "Programs.GenX.mlpT_limit", "Programs.GenX.tanh_logistic_T_hyps",
    "Programs.GenX.yangW_dual", "Programs.GenX.zdotC_eq_sum", "Programs.GenX.yangA_eq_sum",
    "Programs.GenX.xin_eq_sum_dir", "Programs.GenX.yang_form", "Programs.GenX.yangA_eq_cov",
    "Programs.GenX.yangA_eq_deriv", "Programs.GenX.h1F_congr2", "Programs.GenX.h2F_congr2",
    "Programs.GenX.tG_fIdx", "Programs.GenX.tG_bIdx", "Programs.GenX.tMo_out", "Programs.GenX.tMo_p",
    "Programs.GenX.tMo_q", "Programs.GenX.tInv_succ", "Programs.GenX.tState_out", "Programs.GenX.tExec_out_limit",
    "Programs.Training.rowProg_limit", "Programs.Training.lln_LPS", "Programs.Training.LPS.jump",
    "Programs.Training.LPS.ratio", "Programs.Training.noAtom_zero", "Programs.Training.rsA_moment_bound",
    "Programs.Training.rsA_one_first_moment", "Programs.Training.rsA_one_first_moment_coeff_nonneg",
    "Programs.Training.rsA_one_second_moment", "Programs.Training.rsA_one_second_moment_sqrt",
    "Programs.Training.rsA_one_second_moment_coeff_nonneg",
    "Programs.Training.rsA_one_preactivation", "Programs.Training.adam_moving_event_iff",
    "Programs.Training.relu_adam_moving_event_iff", "Programs.Training.silu_adam_moving_event_iff",
    "Programs.Training.gelu_adam_moving_event_iff", "Programs.Training.adam_moving_meanSquare_pos_iff",
    "Programs.Training.adamT_featureMove_limit_of_rule_le", "Programs.Training.relu_adam_feature_moves",
    "Programs.Training.silu_adam_feature_moves", "Programs.Training.gelu_adam_feature_moves",
    "Programs.Training.adam_first_step_magnitude", "Programs.Training.adam_second_moment_le",
    "Programs.Training.sum_sqrt_quad_ge_spread", "Programs.Training.col_norm_sum_ge_spread",
    "Programs.Training.adam_late_pairing", "Programs.Training.adam_momentum_hat_step",
    "Programs.Training.adam_momentum_hat_weights_sum", "Programs.Training.adam_momentum_hat_weight_ge",
    "Programs.Training.tail_sum_ge", "Programs.Training.exists_zLim_ne", "Programs.Training.zLim_eq_zero",
    "Programs.Training.rsA_one_large_second_moment", "Programs.Training.rsA_one_large_displacement",
    "Programs.Training.adam_cumulative_moving_event_iff", "Programs.Training.relu_adam_cumulative_moving_event_iff",
    "Programs.Training.silu_adam_cumulative_moving_event_iff",
    "Programs.Training.gelu_adam_cumulative_moving_event_iff",
    "Programs.Training.adam_cumulative_meanSquare_pos_iff", "Programs.Training.adam_moving_event_iff_beta_zero",
    "Programs.Training.adam_feature_moves_pos_of_rule", "Programs.Training.relu_adam_feature_moves_pos",
    "Programs.Training.silu_adam_feature_moves_pos", "Programs.Training.gelu_adam_feature_moves_pos",
    "Programs.Training.relu_adam_feature_integral_pos", "Programs.Training.silu_adam_feature_integral_pos",
    "Programs.Training.gelu_adam_feature_integral_pos", "Programs.Training.relu_adam_feature_limit_pos",
    "Programs.Training.silu_adam_feature_limit_pos", "Programs.Training.gelu_adam_feature_limit_pos",
    "Programs.Training.adam_moving_event_iff_slow", "Programs.Training.slowTail_tanh",
    "Programs.Training.slowTail_sigmoid", "Programs.Training.tanh_adam_moving_event_iff",
    "Programs.Training.sigmoid_adam_moving_event_iff",
    "Programs.Training.adam_moving_meanSquare_pos_iff_slow", "Programs.Training.adam_feature_moves_of_rule_slow",
    "Programs.Training.tanh_adam_feature_moves", "Programs.Training.sigmoid_adam_feature_moves",
    "Programs.Training.exists_theta_ne_of_cumulative_event", "Programs.Training.rsA_one_exp_limit",
    "Programs.Training.exists_ldY_ne", "Programs.Training.adam_cumulative_moving_event_iff_exp",
    "Programs.Training.expTail_tanh", "Programs.Training.expTail_sigmoid",
    "Programs.Training.tanh_adam_cumulative_moving_event_iff",
    "Programs.Training.sigmoid_adam_cumulative_moving_event_iff",
    "Programs.Training.adam_cumulative_meanSquare_pos_iff_exp", "Programs.Training.adam_feature_moves_of_rule_exp",
    "Programs.Training.tanh_adam_feature_moves_pos", "Programs.Training.sigmoid_adam_feature_moves_pos",
    "Programs.Training.measure_pos_of_row", "Programs.Training.theta_ne_of_moving_event",
    "Programs.Training.adam_cumulative_moving_event_iff_flat", "Programs.Training.flatEdge_relu6",
    "Programs.Training.flatEdge_hardSigmoid", "Programs.Training.relu6_adam_cumulative_moving_event_iff",
    "Programs.Training.hardSigmoid_adam_cumulative_moving_event_iff",
    "Programs.Training.adam_cumulative_meanSquare_pos_iff_flat",
    "Programs.Training.relu6_adam_cumulative_meanSquare_pos_iff",
    "Programs.Training.hardSigmoid_adam_cumulative_meanSquare_pos_iff", "Programs.Training.adam_moving_event_of_window",
    "Programs.Training.adam_moving_event_iff_of_window", "Programs.Training.relu6_adam_moving_event_iff_of_window",
    "Programs.Training.hardSigmoid_adam_moving_event_iff_of_window",
    "Programs.Training.relu6_adam_moving_event_counterexample", "Programs.Training.relu6_adam_moving_event_iff_fails",
    "Programs.Training.rsA_flip", "Programs.Training.adam_cumulative_moving_event_iff_flat_left",
    "Programs.Training.flatEdge_relu_flip", "Programs.Training.relu_adam_moving_event_counterexample_beta2_zero",
    "Programs.Training.relu_adam_moving_event_iff_fails_beta2_zero",
    "Programs.cholRec_cvp_deg", "Programs.gs_bilin0", "Programs.gs_bilin0_cross", "Programs.pivot_zero_of_span",
    "Programs.dir_mem_span",
    "Programs.GenX.rowPivot_measure", "Programs.GenX.thetaHatGM_cvp_deg", "Programs.GenX.netsorGenM_master_deg",
    "Programs.GenX.netsorGenM_moments_deg", "Programs.GenX.limit_span_of_pivot_zero", "Programs.GenX.rowmap_surj",
    "Programs.GenX.exact_of_momentFree", "Programs.GenX.rankStableG_of_momentFree", "Programs.gvarsT_eq_genX",
    "Programs.zG_eq_genX", "Programs.netsorGen_master_free", "Programs.zG_false_free",
    "Programs.netsor_master_reuse_free", "Programs.zG_eq_phiT", "Programs.netsorT_master_free",
    "Programs.limit_kernel_free", "Programs.GenX.thetaStar_frozen", "Programs.GenX.good_frozen",
    "Programs.GenX.netsorGenM_master_frozen", "Programs.GenX.msStab_mul_bdd", "Programs.GenX.msStab_smul",
    "Programs.GenX.avgStab_mul", "Programs.GenX.msStab_mlpPhi", "Programs.GenX.avgStab_mlpPsi",
    "Programs.GenX.msStab_tPhi", "Programs.GenX.avgStab_tPsi", "Programs.GenX.tExec_out_limit_free",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
