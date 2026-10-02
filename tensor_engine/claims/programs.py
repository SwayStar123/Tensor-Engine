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
                "TensorEngine.Proofs.Programs.General.Defs", "TensorEngine.Proofs.Programs.Training.Defs",
                "TensorEngine.Proofs.Programs.General.X.MMom", "TensorEngine.Proofs.Programs.General.X.MlpDefs",
                "TensorEngine.Proofs.Programs.General.X.MlpTDefs")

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
               "parameter (`Programs.lln_param`). Gaussian weights, square n x n matrices; no rate. What "
               "NonDegenerateG excludes that Yang's theorem covers (his proof conditions with pseudo-inverses): every "
               "program in which a use whose matrix is used again has a limit input in the L² span of the limit "
               "inputs of the earlier uses of its class, e.g. (a) a batch containing the same input twice (or two "
               "inputs whose limit features coincide) followed by another use of the matrix; (b) a training step whose "
               "limit loss derivative χ̊ vanishes (the backward input of Wᵀ has limit 0) followed by a forward use of "
               "W; (c) linear-span cases such as linear activations or inputs x^b = c x^a. In these cases the stated "
               "limit is still expected to hold (numerically checked for a repeated input, "
               "tests/test_claims_programs.py) but is not proved here."),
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
               "normalisations need ε > 0 or a separate argument); `Programs.GenX.NonDegenerateG … K` (as in "
               "`netsor_general_master_theorem`, with the moments read from the limit parameters; a hypothesis of "
               "this proof). Then (1) for every pseudo-Lipschitz f and ε > 0: P(|(1/n) Σ_i f(g^0_i, ..., g^(K-1)_i) − "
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
               "empirical parameters and moments converge by induction (`Programs.GenX.thetaHatGM_cvp`); the LLN with "
               "a random parameter. Gaussian weights, square n x n matrices, fixed number of instructions; no rate."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ →
  ∀ (K : ℕ), Programs.GenX.NonDegenerateG mat tr σ φ ψ K →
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
               "the Cholesky coefficients, and the Ż terms of later uses). Rewriting Σ_t c*_tk dir_t as Yang's "
               "Σ_j E[∂res_k/∂Ẑ_j] x̃^j (the triangular change of variables Ẑ = L* ξ within t's class) is linear "
               "algebra and is not formalized; nor is the identification with Yang's definition of ∂/∂Ẑ. GIA at "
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
               "h̄' - h̄, → (η χ̊ ⟨ξ,ξ̄⟩/d)² E φ'(Z^h)², Z^h ~ N(0, |ξ|²/d) (`hinit` under N(0, I_d)); (4) this limit "
               "is > 0 when E φ'(Z^h)² > 0 and η χ̊ ⟨ξ,ξ̄⟩ ≠ 0 (feature learning: Θ(1) per coordinate; for tanh "
               "E φ'(Z^h)² > 0 since φ' never vanishes, `Programs.Training.featureChange_limit_pos`; for relu it is "
               "1/2 when ξ ≠ 0, checked numerically, not formalized); (5) the "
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
    used_by=("validation (tests/test_programs_training.py): the μP limit of one Adam step of the one-hidden-layer "
             "network (Tensor Programs IVb, simplest case); backs the engine's Adam rules for it (lr Θ(1) on the "
             "input weights, ε ∝ 1/n for gradients of size 1/n) and the Θ(1) feature change under Adam"),
    statement=("One μP Adam step, in probability as n → ∞, no rate. " + _TRAINING_NET_BASE + " Adam's first step "
               "(`Programs.Training.adamFirst`, the formula of `torch_precond._adam` at t = 1 with zero initial "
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
               "ms(h^t(x) - h^0(x)) → E[(⟨u^t - u^0, x⟩/√d)²]. Hypotheses: φ Lipschitz, ℓ'_b continuous; " + _JUMP +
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
    used_by=("validation (tests/test_programs_training.py): the μP limit of T Adam steps (bias-corrected EMA "
             "moments) on a fixed batch of the one-hidden-layer network, relu included; backs the engine's Adam rules "
             "(lr Θ(1) and ε ∝ 1/n on the input weights) beyond the first step"),
    statement=("T μP Adam steps on a fixed batch, in probability as n → ∞, no rate. " + _TRAINING_NET_BASE + " Executed "
               "run `Programs.Training.trajA`: the shipped Adam of `torch_precond._adam` entrywise (m ← β₁ m + (1-β₁) g, "
               "w ← β₂ w + (1-β₂) g², update (m/(1-β₁^t))/(√(w/(1-β₂^t)) + ε/n), `adamUpd`), lr η and epsilon ε/n on "
               "U and v (μP in this gauge), gradient of the mean batch loss; loss gradients `chiHatA`. (1) Exactly, at "
               "every width: after t steps U_i, v_i follow the per-row recursion `rsA` at the realised "
               "χ's, with rescaled moments m_exec = m/n, w_exec = N²/n² (N = n √w_exec, so the per-row update is "
               "(m/(1-β₁^t))/(N/√(1-β₂^t) + ε), Θ(1)); χ_p is ℓ'_b of a row average. (2) |m| <= K_t N per coordinate "
               "(`momK`: K_0 = 0, K_(t+1) = β₁ K_t/√β₂ + (1-β₁)/√(1-β₂)): this makes the update Lipschitz in the "
               "loss gradients although √ is not. Throughout: 0 <= β₁ < 1 (β₁ = 1 would divide by 1 - β₁^t = 0: "
               "Lean's x/0 = 0 against torch's NaN), 0 < β₂ < 1. (3) The limit gradients `thetaStarA` "
               "satisfy χ̊_p = ℓ'_b(E fRowA_p(χ̊)); χ_p → χ̊_p, the output after t steps on any x and ms(h^t(x) - "
               "h^0(x)) converge, under the hypotheses on φ' below and ε > 0 FIXED (ε → 0, pure sign, is "
               "discontinuous and excluded). Hypotheses: φ Lipschitz, ℓ'_b continuous; " + _JUMP + _ROW_PROGRAM +
               "Adam on an n x n matrix (TP IVb's outer nonlinearities) is not covered."),
    terms=(),
    lean_identity="""
∀ {d : ℕ} (φ φ' : ℝ → ℝ) (dloss : ℕ → ℝ → ℝ) (Lφ η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ),
  (∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) → (∀ b, Continuous (dloss b)) →
  0 ≤ β₁ → β₁ < 1 → 0 < β₂ → β₂ < 1 → 0 < ε →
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
  (∀ (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) (j : Fin d),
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
                             NETSOR_HYPOTHESES_SATISFIABLE, NETSOR_MOMENT_MASTER_THEOREM, NETSOR_FIRST_USE_PIVOT,
                             NETSOR_MOMENT_ZDOT_STEIN, NETSOR_MLP_SGD_STEP_LIMIT, NETSOR_MLP_SGD_STEP_EXECUTED,
                             NETSOR_MLP_TANH_LOGISTIC, NETSOR_LATER_USE_PIVOT, NETSOR_MLP_T_STEPS, NETSOR_YANG_ZDOT,
                             NETSOR_MLP_T_STEPS_EXECUTED,
    TRAINING_STEP_EXACT, TRAINING_STEP_MUP_LIMIT, TRAINING_STEP_NTK_CONTRAST,
    TRAINING_MULTISTEP_MUP_LIMIT, TRAINING_ADAM_STEP_LIMIT, TRAINING_BATCH_SGD_LIMIT,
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
    "Programs.cholRec_classmap", "Programs.gvarsT_false", "Programs.zG_false",
    "Programs.netsorGen_reduces_to_reuse", "Programs.netsorGen_agrees_fwdThenBwd",
    "Programs.nonDegenerateG_example", "Programs.gia_fails_example",
    "Programs.Training.lln_param", "Programs.Training.outLimit_eq_map",
    "Programs.Training.lln_paramT", "Programs.Training.gaussian_ext_fin", "Programs.Training.ntk_out_tight",
    "Programs.GenX.resampleGen_law", "Programs.GenX.meas_xM", "Programs.GenX.momF_snoc", "Programs.GenX.inpM_eq_xin",
    "Programs.GenX.rowInv_succ", "Programs.GenX.resGenM_eq_rowmap", "Programs.GenX.momF_resGenM",
    "Programs.GenX.momF_top_resGenM", "Programs.GenX.locPL_inpM", "Programs.GenX.locPL_stGM",
    "Programs.GenX.locPL_mom_zGM", "Programs.GenX.thetaHatGM_cvp", "Programs.GenX.momStar_eq",
    "Programs.GenX.netsorGenM_master", "Programs.GenX.netsorGenM_moments", "Programs.GenX.cholRec_first",
    "Programs.GenX.isOpenPosMeasure_stdPi", "Programs.GenX.pivot_first_ne", "Programs.GenX.zG_first_use",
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
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
