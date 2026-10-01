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

from .core import Claim

AREA = "Programs"
# definitions the statements are about
LEAN_IMPORTS = ("TensorEngine.Proofs.Programs.Defs", "TensorEngine.Proofs.Programs.Transpose.Defs",
                "TensorEngine.Proofs.Programs.General.Defs", "TensorEngine.Proofs.Programs.Training.Defs")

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
             "deterministic limit kernel. Generalizes `netsor_master_theorem` (when the first k instructions use "
             "distinct matrices the nondegeneracy hypothesis is vacuous, `Programs.nonDegenerate_of_used_once`). "
             "Inputs of a fixed fan-in d are encodable (d initial instructions on fresh matrices with constant φ, "
             "combined by the next φ) and μP 1/n readouts are ψ-averages. NOT covered: transposes (backward "
             "passes; see the transposed claims), non-Gaussian weights, 1/√n readout fluctuations"),
    statement=("Master theorem (Tensor Programs I) for NETSOR programs WITHOUT transposes, matrices REUSED, in "
               "probability. " + _PROGRAM + " Hypotheses: every φ_k pseudo-Lipschitz, |φ(u) - φ(u')| <= "
               "L (1 + ‖u‖ + ‖u'‖)^p ‖u - u'‖ (sup norm); `Programs.NonDegenerate … k` (horizon k = the number of "
               "instructions in the statement): for every instruction j < k and every earlier instruction s < j of "
               "the same matrix, the limit pivot of s (`cholRec` s s of the stage-j limit Gram matrix) is nonzero, "
               "i.e. (inductively) the limit input of s is not in the L² span of the limit inputs of the earlier "
               "uses of its matrix; only pivots that a later use divides by are constrained. For an MLP applied to "
               "B inputs (each layer's matrix used on the B inputs in turn) it says: per layer, the limit inputs of "
               "the first B - 1 inputs are linearly independent in L². Satisfiable with heavy reuse "
               "(`Programs.nonDegenerate_example`: one matrix reused at every instruction of a linear recurrence). "
               "NonDegenerate is a hypothesis of THIS proof, not of Yang's theorem (for pseudo-Lipschitz "
               "nonlinearities that needs no rank condition): it fails on natural programs where the conclusion "
               "still holds (an input repeated, or x and -x, through a matrix that is used again afterwards; zero "
               "inputs), because a limit pivot is then 0; with the convention 0/0 = 0 the stated L* is still the "
               "right limit (checked numerically in tests/test_claims_programs.py), only the continuity step of "
               "this proof (Cholesky coefficients converge) breaks there. Then for "
               "every k, every pseudo-Lipschitz test function ψ : R^k -> R and ε > 0: "
               "P(|(1/n) Σ_i ψ(g^0_i, ..., g^(k-1)_i) - E ψ(L* ξ)| >= ε) -> 0 as n -> infinity, where ξ ~ N(0, I_k) "
               "and L* = `Programs.limStage k` is the lower-triangular limit coefficient matrix: row t is "
               "`Programs.cholRec` (Cholesky / Gram-Schmidt within the instructions of matrix mat t) of the limit "
               "Gram matrix Γ*_ab = E x̃^a(L*_t ξ) x̃^b(L*_t ξ) of the inputs (`Programs.limGram`), computed from the "
               "first t rows. So the limit (Z^0, ..., Z^(k-1)) = L* ξ is a centred Gaussian vector (a linear image "
               "of ξ); its covariance is Yang's kernel Σ_ab = [mat a = mat b] E x̃^a(Z) x̃^b(Z) "
               "(`netsor_reuse_limit_kernel`). Proof: exact resampling (`netsor_resample_law`) + a law of large "
               "numbers with a random coefficient matrix (rows of the resampled array are iid) + continuity of "
               "the Cholesky map at the limit Gram matrix (where NonDegenerate is used) + induction over "
               "instructions. Gaussian weights are assumed; no rate is stated. No exponent reading."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (k : ℕ), Programs.NonDegenerate mat σ φ k →
  ∀ (ψ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p → ∀ (ε : ℝ), 0 < ε →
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
    statement=("Yang's kernel for NETSOR programs with matrix reuse. Setting and hypotheses of "
               "`netsor_reuse_master_theorem` (pseudo-Lipschitz φ_k, `Programs.NonDegenerate … k`). (1) The limit "
               "Z = L* ξ, ξ ~ N(0, I_k), L* = `Programs.limStage k`, has second moments "
               "E Z_a Z_b = [mat a = mat b] E x̃^a(Z) x̃^b(Z) (`Programs.limGram`): G-vars produced by different "
               "matrices are uncorrelated, and those of one matrix have the limit Gram matrix of their inputs as "
               "covariance (computed from the earlier coordinates of the same Z: a recursion over instructions). "
               "Since Z is a linear image of a standard Gaussian vector, its law is the centred Gaussian with this "
               "covariance. (2) Consequently (1/n) Σ_i g^a_i g^b_i -> [mat a = mat b] E x̃^a(Z) x̃^b(Z) in "
               "probability. Proof of (1): the limit Gram matrix does not depend on the stage at which it is "
               "computed (integrating out trailing coordinates of ξ), so L* is the Cholesky factor of its own Gram "
               "matrix and L* L*ᵀ = Σ (Cholesky identity; the pivot radicands are >= 0 because they are limits in "
               "probability of squared Gram-Schmidt residual norms at finite n). No exponent reading."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (k : ℕ), Programs.NonDegenerate mat σ φ k → ∀ (a b : Fin k),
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
             "backward rules rely on: GIA is the limit exactly when every Ż coefficient b*_t vanishes"),
    statement=("Master theorem for NETSOR⊤ programs of class FwdThenBwd, in probability. " + _PROGRAM_T +
               " Hypotheses: every φ_k pseudo-Lipschitz; `Programs.NonDegenerateT … k`: for every transposed use "
               "j < k of a matrix used forward at s, E x̃^s(Z)² > 0 in the limit (a hypothesis of this proof; it "
               "excludes a zero forward input). Then (1) for every pseudo-Lipschitz ψ and ε > 0: "
               "P(|(1/n) Σ_i ψ(g^0_i, ..., g^(k-1)_i) − E ψ(Z)| >= ε) -> 0, where Z = `Programs.phiT k θ* ξ`, "
               "ξ ~ N(0, I_k), is the NONLINEAR (not jointly Gaussian) limit Z_t = b*_t x̃^s(Z) + a*_t ξ_t with "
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
               "checked numerically. Proof: exact resampling + LLN with random parameters "
               "(`Programs.lln_param`, locally uniformly pseudo-Lipschitz row maps) + convergence of the "
               "parameters by induction (`Programs.thetaHat_cvp`). Gaussian weights; no rate."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (k : ℕ), Programs.FwdThenBwd mat tr k → Programs.NonDegenerateT mat tr σ φ k →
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
    statement=("Master theorem for general NETSOR⊤ programs, in probability. " + _PROGRAM_G + " Hypotheses: every "
               "φ_k pseudo-Lipschitz; `Programs.NonDegenerateG … K` (horizon K = the number of instructions in the "
               "statement): every use u of a matrix that is used again (in either direction) before K has a nonzero "
               "limit pivot, `cholRec` u u of the stage-u limit Gram matrix within u's class (forward or transposed "
               "uses of that matrix), i.e. the limit input of u is not in the L² span of the limit inputs of the "
               "earlier uses of its class (a hypothesis of this proof, not of Yang's theorem; same shape as stage 2's "
               "`NonDegenerate`, and implied by it without transposes). Then for every pseudo-Lipschitz ψ and "
               "ε > 0: P(|(1/n) Σ_i ψ(g^0_i, ..., g^(K-1)_i) − E ψ(Z)| >= ε) -> 0, where Z = `Programs.zG K θ* ξ`, "
               "ξ ~ N(0, I_K): the limit row map with state (Z_s, dir_s) and limit parameters θ* "
               "(`Programs.thetaStarG`): Z_k = Σ_(s<k, same class) L*_ks γ_s + L*_kk ξ_k + Σ_(t<k, opposite class) "
               "c*_tk dir_t, γ_s = ξ_s + Σ_(t<s, opposite) (c*_ts / L*_ss) dir_t, dir_k = (x̃^k − Σ_(u<k, same) "
               "L*_ku dir_u) / L*_kk (the limit Gram-Schmidt direction), L* the Cholesky factor of the limit Gram "
               "matrix of the inputs within each class, and the Ż coefficients c*_tk = E[ξ_t res_k(Z)] "
               "(res_k = L*_kk dir_k the limit Gram-Schmidt residual of x̃^k; by Stein's lemma, not formalized "
               "here, this is E ∂res_k/∂ξ_t, Yang's Ż summed over the correlated uses). Z is NOT jointly Gaussian "
               "when some c*_tk ≠ 0. Proof: exact resampling (`netsor_general_resample_law`); the resampled program "
               "is exactly the row map applied to the rows of the driving array with empirical parameters "
               "(`Programs.resGen_eq_rowmap`, every n, no hypothesis); every coordinate of the row map is "
               "pseudo-Lipschitz in (parameters, row) locally uniformly (`Programs.locPL_stG`); the empirical "
               "parameters (Cholesky coefficients, inverse pivots of uses whose matrix is used again, the finite-n "
               "Ż coefficients ⟨a_t, res_k⟩_n and the projections ⟨dir_t, e^k⟩_n -> 0) converge in probability by "
               "induction (`Programs.thetaHatG_cvp`, the only place NonDegenerateG is used); the LLN with a random "
               "parameter (`Programs.lln_param`). Gaussian weights, square n x n matrices; no rate."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (K : ℕ), Programs.NonDegenerateG mat tr σ φ K →
  ∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p → ∀ (ε : ℝ), 0 < ε →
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
    statement=("(1) No transposes (tr ≡ false): stage 2's `NonDegenerate … K` implies `NonDegenerateG … K`, the "
               "executed programs coincide (`gvarsT` with tr ≡ false is `gvarsR`), and for every test function ψ "
               "E ψ(`zG K θ*` ξ) = E ψ(`limStage K` ξ): the general limit row map is the stage-2 linear map "
               "(`Programs.zG_false`, a direct computation: without transposes every Ż term vanishes and "
               "γ_s = ξ_s), so the general theorem restricted to tr ≡ false is `netsor_reuse_master_theorem`. "
               "(2) Class FwdThenBwd: when both `NonDegenerateT … K` and `NonDegenerateG … K` hold, the general limit "
               "equals the stage-3 limit E ψ(`phiT K θ*` ξ) for every pseudo-Lipschitz ψ (both are limits in "
               "probability of the same averages, which are unique). Under FwdThenBwd the two nondegeneracy "
               "conditions say the same thing mathematically (the forward input of a matrix used transposed later "
               "has nonzero limit mean square), but that identification is not formalized, so (2) assumes both."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  (∀ (K : ℕ), Programs.NonDegenerate mat σ φ K →
    Programs.NonDegenerateG mat (fun _ => false) σ φ K ∧
    (∀ n, Programs.gvarsT mat (fun _ => false) σ φ n K = Programs.gvarsR mat σ φ n K) ∧
    ∀ ψ : (Fin K → ℝ) → ℝ,
      ∫ ξ, ψ (Programs.zG mat (fun _ => false) σ φ K (Programs.thetaStarG mat (fun _ => false) σ φ K K) ξ)
          ∂(Programs.stdPi K)
        = ∫ ξ, ψ (Programs.mv (Programs.limStage mat σ φ K) ξ) ∂(Programs.stdPi K)) ∧
  (∀ (tr : ℕ → Bool) (K : ℕ), Programs.FwdThenBwd mat tr K → Programs.NonDegenerateT mat tr σ φ K →
    Programs.NonDegenerateG mat tr σ φ K →
    ∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
      ∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ) ∂(Programs.stdPi K)
        = ∫ ξ, ψ (Programs.phiT mat σ φ K (Programs.thetaStar mat tr σ φ K) ξ) ∂(Programs.stdPi K))
""",
)

NETSOR_HYPOTHESES_SATISFIABLE = Claim(
    name="netsor_hypotheses_satisfiable",
    used_by=("non-vacuity of the hypotheses of `netsor_general_master_theorem` and `netsor_transpose_master_theorem` "
             "in the cases that matter"),
    statement=("(1) `NonDegenerateG` holds for a program OUTSIDE the class FwdThenBwd: one matrix W used forward, then "
               "transposed, then forward again (g0 = W 1, g1 = Wᵀ 1, g2 = W x² with x² = φ_2(g0, g1) any input, e.g. "
               "g2 = W Wᵀ 1), whenever σ_0, σ_1 ≠ 0 (the reused uses have constant inputs, so their limit pivots are "
               "|σ_0|, |σ_1|). (2) GIA fails under the hypotheses of `netsor_transpose_master_theorem`: the linear "
               "backprop program g0 = W0 1, g1 = W1 g0, g2 = W1ᵀ g1 (loss ½‖g1‖² through W1) is of class FwdThenBwd, "
               "satisfies `NonDegenerateT` (σ_0, σ_1 ≠ 0), and its Ż coefficient is b*_2 = σ_2 (nonzero for "
               "σ_2 ≠ 0). Witnesses with more reuse need the limit pivots computed (here they are explicit)."),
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
               "h̄' - h̄, → (η χ̊ ⟨ξ,ξ̄⟩/d)² E φ'(Z^h)², Z^h ~ N(0, |ξ|²/d) (`hinit` under N(0, I_d)); (4) this limit "
               "is > 0 when φ' never vanishes and η χ̊ ⟨ξ,ξ̄⟩ ≠ 0 (feature learning: Θ(1) per coordinate); (5) the "
               "limit as a Gaussian expectation: f̊' = E limF(Z) under the law of Z = (Z^h, Z^h̄, Z^v) = `rowZ ξ ξ̄` "
               "of a row r ~ N(0, I_(d+1)), and Z is a Gaussian vector (HasGaussianLaw), centred, with covariance "
               "`zCov` = [[|ξ|²/d, ⟨ξ,ξ̄⟩/d, 0], [⟨ξ̄,ξ⟩/d, |ξ̄|²/d, 0], [0, 0, 1]] (input Gram / d, Z^v independent). "
               "Gaussian weights; one step, one training sample, one hidden layer. Proof: exact algebra "
               "(`training_step_exact`) + a law of large numbers with a random scalar parameter (χ depends on all "
               "rows; local Lipschitz bound in χ, L² envelope) + Fubini over the readout coordinate. NOT covered: "
               "several steps, batches, deeper networks (they need NETSOR⊤ with Moment instructions), Adam/sign."),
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
  ((∀ x, φ' x ≠ 0) → η * dloss 0 * Programs.Training.gram ξ ξ' ≠ 0 →
    0 < (η * dloss 0 * Programs.Training.gram ξ ξ') ^ 2
      * ∫ u, φ' (Programs.Training.hinit ξ u) ^ 2 ∂(Programs.stdPi d)) ∧
  Programs.Training.outLimit φ φ' η (dloss 0) ξ ξ'
    = ∫ z, Programs.Training.limF φ φ' η (dloss 0) (Programs.Training.gram ξ ξ') z
        ∂((Programs.stdPi (d + 1)).map (Programs.Training.rowZ ξ ξ')) ∧
  HasGaussianLaw (Programs.Training.rowZ ξ ξ') (Programs.stdPi (d + 1)) ∧
  (∀ a, ∫ r, Programs.Training.rowZ ξ ξ' r a ∂(Programs.stdPi (d + 1)) = 0) ∧
  (∀ a b, cov[fun r => Programs.Training.rowZ ξ ξ' r a, fun r => Programs.Training.rowZ ξ ξ' r b;
      Programs.stdPi (d + 1)] = Programs.Training.zCov ξ ξ' a b)
""",
)

TRAINING_STEP_NTK_CONTRAST = Claim(
    name="training_step_ntk_contrast",
    used_by=("validation (tests/test_programs_training.py): the contrast to `training_step_mup_limit`: under NTK "
             "scaling the features do not move (lazy training)"),
    statement=("NTK scaling of the same network (" "readout multiplier m = 1/√n, lrU = lrV = η; "
               "`training_step_exact` otherwise): (1) exactly, at every width, h̄'_i - h̄_i = "
               "-η χ (⟨ξ,ξ̄⟩/d) n^(-1/2) v_i φ'(h_i); (2) with φ' measurable and bounded and a BOUNDED loss "
               "derivative (|ℓ'| <= B, e.g. logistic loss; for squared loss χ = f - y is only tight, since f is an "
               "O(1) Gaussian fluctuation under NTK, and that case is not formalized), the mean square of the "
               "feature change → 0 in probability (it is O(1/n): checked numerically, slope -1)."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (φ φ' dloss : ℝ → ℝ) (M B η : ℝ) (ξ ξ' : Fin d → ℝ),
  Measurable φ' → (∀ x, |φ' x| ≤ M) → (∀ x, |dloss x| ≤ B) →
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

CLAIMS: tuple[Claim, ...] = (NETSOR_RESAMPLE_LAW, NETSOR_REUSE_MASTER_THEOREM, NETSOR_REUSE_LIMIT_KERNEL,
                             NETSOR_TRANSPOSE_RESAMPLE_LAW, NETSOR_TRANSPOSE_MASTER_THEOREM, GAUSSIAN_STEIN,
                             NETSOR_TRANSPOSE_ZDOT, NETSOR_USED_ONCE_FROM_REUSE, NETSOR_GENERAL_RESAMPLE_LAW,
                             NETSOR_GENERAL_MASTER_THEOREM, NETSOR_GENERAL_SPECIAL_CASES,
                             NETSOR_HYPOTHESES_SATISFIABLE,
    TRAINING_STEP_EXACT, TRAINING_STEP_MUP_LIMIT, TRAINING_STEP_NTK_CONTRAST)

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
    "Programs.cholRec_classmap", "Programs.gvarsT_false", "Programs.zG_false",
    "Programs.netsorGen_reduces_to_reuse", "Programs.netsorGen_agrees_fwdThenBwd",
    "Programs.nonDegenerateG_example", "Programs.gia_fails_example",
    "Programs.Training.lln_param", "Programs.Training.outLimit_eq_map",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
