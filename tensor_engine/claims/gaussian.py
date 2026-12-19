"""Reusable Gaussian probability machinery for the Tensor Programs master theorem: conditioning a Gaussian matrix on linear constraints (W given W x = y, W^T u = v).

Stage 1 of the master theorem (Yang, TP2/TP3 "Gaussian conditioning trick"), stated in distributional form
(an equality of joint laws with an independent copy W~ of W), which avoids regular conditional probabilities:

    (observations, W)  =d  (observations, E[W | observations] + P_Y^⊥ W~ P_X^⊥).

The observations are the executed ops: W x_a = `Ops.linear 1 W x_a`, W^T y_c = `Ops.linearT 1 W y_c`.
No engine rule computes from these claims (no exponent reading); they are the probabilistic lemma the
master-theorem stages build on (resampling a matrix that was already used, given what was observed).

Lean: statements generated into `formal/TensorEngine/Generated/Gaussian.lean`; the objects they are about
(`GaussianCond.law`, the iid N(0, v) matrix law, and `GaussianCond.perp`, I - X (X^T X)^-1 X^T) in
`formal/TensorEngine/Proofs/Gaussian/Defs.lean`; general lemmas (independence of orthogonal linear pieces of
a Gaussian matrix, conditioning from independence, projection identities) in
`formal/TensorEngine/Proofs/Gaussian/Basic.lean`; proofs of the claims in `formal/TensorEngine/Proofs/Gaussian.lean`.
"""
from __future__ import annotations

from .core import F, Claim, PROBABILITY, claim_exports  # noqa: F401

AREA = "Gaussian"
# the matrix law and the complement projection the statements are about
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Measure.FiniteMeasurePi",
                                 "Mathlib.Analysis.Matrix.MeasurableSpace", "Mathlib.Probability.Independence.Basic",
                                 "TensorEngine.Proofs.Gaussian.AdaptiveQueries.Matrix")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_FIXED_QUERY_USED_BY = ("stage 1 of the Tensor Programs master theorem (resampling a weight matrix given the products "
                        "already computed with it); no engine rule computes from it")

GAUSSIAN_CONDITIONING_ONE_SIDED = Claim(
    name="gaussian_conditioning_one_sided",
    used_by=_FIXED_QUERY_USED_BY,
    statement=("Gaussian conditioning, one-sided (only products W x, no transposes), exact at finite size. W is "
               "an n x m matrix with iid N(0, v) entries (`GaussianCond.law n m v`, v >= 0 any, v = 0 allowed); X "
               "is a fixed m x k matrix whose columns x_a are the vectors W was applied to, with X^T X "
               "invertible (columns linearly independent; k = 1: x != 0). Observations: the k vectors "
               "W x_a = `Ops.linear 1 W x_a` (in R^n). P^⊥ = I - X (X^T X)^-1 X^T (`GaussianCond.perp X`). Then "
               "(1) W = (W X) (X^T X)^-1 X^T + W P^⊥ for every W (algebra); (2) the observations W X and the "
               "remainder W P^⊥ are independent (they are jointly Gaussian and uncorrelated: X^T P^⊥ = 0); "
               "(3) the conditioning statement in distributional form: the joint law of (W X, W) equals the "
               "joint law of (W X, (W X) (X^T X)^-1 X^T + W~ P^⊥) with W~ an independent copy of W, i.e. given "
               "W X = A, W is distributed as A (X^T X)^-1 X^T + W~ P^⊥ (conditional mean A (X^T X)^-1 X^T). "
               "Exact (no approximation); Gaussian entries are essential for (2), (3)."),
    terms=(),
    lean_identity="""
open Matrix in
∀ (n m k : ℕ) (v : NNReal) (X : Matrix (Fin m) (Fin k) ℝ)
  (hd_projection_domain : IsUnit (Xᵀ * X).det),
  (∀ W : Fin n → Fin m → ℝ,
      Matrix.of W = Matrix.of (fun i a => Ops.linear 1 W (Xᵀ a) i) * (Xᵀ * X)⁻¹ * Xᵀ
        + Matrix.of W * GaussianCond.perp X) ∧
  IndepFun (fun W : Fin n → Fin m → ℝ => fun a => Ops.linear 1 W (Xᵀ a))
    (fun W => Matrix.of W * GaussianCond.perp X) (GaussianCond.law n m v) ∧
  (GaussianCond.law n m v).map (fun W => (fun a => Ops.linear 1 W (Xᵀ a), Matrix.of W))
    = ((GaussianCond.law n m v).prod (GaussianCond.law n m v)).map (fun p =>
        (fun a => Ops.linear 1 p.1 (Xᵀ a),
         Matrix.of (fun i a => Ops.linear 1 p.1 (Xᵀ a) i) * (Xᵀ * X)⁻¹ * Xᵀ
           + Matrix.of p.2 * GaussianCond.perp X))
""",
)

GAUSSIAN_CONDITIONING_TWO_SIDED = Claim(
    name="gaussian_conditioning_two_sided",
    used_by=_FIXED_QUERY_USED_BY,
    statement=("Gaussian conditioning, two-sided (products W x and transposed products W^T y), exact at finite "
               "size; Yang's TP2/TP3 conditioning lemma. W: n x m, iid N(0, v) entries (`GaussianCond.law n m "
               "v`). X: fixed m x k (input-side vectors x_a), Y: fixed n x l (output-side vectors y_c), with "
               "X^T X and Y^T Y invertible. Observations A = W X (the k vectors W x_a = `Ops.linear 1 W x_a`) and "
               "B = W^T Y (the l vectors W^T y_c = `Ops.linearT 1 W y_c`). P_X^⊥ = I - X (X^T X)^-1 X^T, "
               "P_Y^⊥ likewise (`GaussianCond.perp`). E(A, B) = A (X^T X)^-1 X^T + Y (Y^T Y)^-1 B^T "
               "- Y (Y^T Y)^-1 Y^T A (X^T X)^-1 X^T (the formula checked: it equals W P_X + P_Y W P_X^⊥). Then "
               "(1) W = E(W X, W^T Y) + P_Y^⊥ W P_X^⊥ for every W; (2) the three pieces' data W X, "
               "Y^T W P_X^⊥ and P_Y^⊥ W P_X^⊥ are mutually independent (stated as: W X indep. of "
               "Y^T W P_X^⊥, and the pair indep. of P_Y^⊥ W P_X^⊥); (3) the observations (W X, W^T Y) are "
               "independent of P_Y^⊥ W P_X^⊥; (4) distributional conditioning: the joint law of "
               "((W X, W^T Y), W) equals that of ((W X, W^T Y), E(W X, W^T Y) + P_Y^⊥ W~ P_X^⊥) with W~ an "
               "independent copy, i.e. given W X = A, W^T Y = B, W is distributed as E(A, B) + P_Y^⊥ W~ P_X^⊥ "
               "(E(A, B) is the conditional mean). Exact; Gaussian entries essential. The one-sided claim is "
               "the case l = 0."),
    terms=(),
    lean_identity="""
open Matrix in
∀ (n m k l : ℕ) (v : NNReal) (X : Matrix (Fin m) (Fin k) ℝ) (Y : Matrix (Fin n) (Fin l) ℝ),
  ∀ (hd_projection_domain : IsUnit (Xᵀ * X).det) (hd_projection_domain : IsUnit (Yᵀ * Y).det),
  let obsX := fun (W : Fin n → Fin m → ℝ) (a : Fin k) => Ops.linear 1 W (Xᵀ a)
  let obsY := fun (W : Fin n → Fin m → ℝ) (c : Fin l) => Ops.linearT 1 W (Yᵀ c)
  let condMean := fun (A : Fin k → Fin n → ℝ) (B : Fin l → Fin m → ℝ) =>
    (Matrix.of A)ᵀ * (Xᵀ * X)⁻¹ * Xᵀ + Y * (Yᵀ * Y)⁻¹ * Matrix.of B
      - Y * (Yᵀ * Y)⁻¹ * Yᵀ * (Matrix.of A)ᵀ * (Xᵀ * X)⁻¹ * Xᵀ
  (∀ W : Fin n → Fin m → ℝ,
      Matrix.of W = condMean (obsX W) (obsY W) + GaussianCond.perp Y * Matrix.of W * GaussianCond.perp X) ∧
  IndepFun (fun W : Fin n → Fin m → ℝ => Matrix.of W * X)
    (fun W => Yᵀ * Matrix.of W * GaussianCond.perp X) (GaussianCond.law n m v) ∧
  IndepFun (fun W : Fin n → Fin m → ℝ => (Matrix.of W * X, Yᵀ * Matrix.of W * GaussianCond.perp X))
    (fun W => GaussianCond.perp Y * Matrix.of W * GaussianCond.perp X) (GaussianCond.law n m v) ∧
  IndepFun (fun W => (obsX W, obsY W))
    (fun W => GaussianCond.perp Y * Matrix.of W * GaussianCond.perp X) (GaussianCond.law n m v) ∧
  (GaussianCond.law n m v).map (fun W => ((obsX W, obsY W), Matrix.of W))
    = ((GaussianCond.law n m v).prod (GaussianCond.law n m v)).map (fun p =>
        ((obsX p.1, obsY p.1),
         condMean (obsX p.1) (obsY p.1) + GaussianCond.perp Y * Matrix.of p.2 * GaussianCond.perp X))
""",
)

GAUSSIAN_CONDITIONING_PROJECTIONS = Claim(
    name="gaussian_conditioning_projections",
    used_by=_FIXED_QUERY_USED_BY,
    statement=("Gaussian conditioning for arbitrary orthogonal projections (the form the master-theorem "
               "induction consumes), exact. W: n x m, iid N(0, v) entries. P (m x m) and Q (n x n) symmetric "
               "and idempotent (P^T = P, P P = P; same for Q), e.g. projections onto the spans of the vectors "
               "W has been applied to (P) and transposed-applied to (Q). Data: (W P, Q W). Then (1) the data "
               "are independent of (I - Q) W (I - P); (2) the joint law of ((W P, Q W), W) equals that of "
               "((W P, Q W), W P + Q W (I - P) + (I - Q) W~ (I - P)) with W~ an independent copy (W P + "
               "Q W (I - P) is a function of the data: the conditional mean). Exact; no rank condition."),
    terms=(),
    lean_identity="""
open Matrix in
∀ (n m : ℕ) (v : NNReal) (P : Matrix (Fin m) (Fin m) ℝ) (Q : Matrix (Fin n) (Fin n) ℝ),
  ∀ (hd_orthogonal_projection : Pᵀ = P) (hd_orthogonal_projection : P * P = P)
    (hd_orthogonal_projection : Qᵀ = Q) (hd_orthogonal_projection : Q * Q = Q),
  IndepFun (fun W : Fin n → Fin m → ℝ => (Matrix.of W * P, Q * Matrix.of W))
    (fun W => (1 - Q) * Matrix.of W * (1 - P)) (GaussianCond.law n m v) ∧
  (GaussianCond.law n m v).map (fun W => ((Matrix.of W * P, Q * Matrix.of W), Matrix.of W))
    = ((GaussianCond.law n m v).prod (GaussianCond.law n m v)).map (fun p =>
        ((Matrix.of p.1 * P, Q * Matrix.of p.1),
         Matrix.of p.1 * P + Q * Matrix.of p.1 * (1 - P) + (1 - Q) * Matrix.of p.2 * (1 - P)))
""",
)

GAUSSIAN_CONDITIONING_RANK_ONE = Claim(
    name="gaussian_conditioning_rank_one",
    used_by=_FIXED_QUERY_USED_BY,
    statement=("Rank-one conditioning with the observation's law, exact (k = 1 of the one-sided claim, plus "
               "the marginal). W: n x m, iid N(0, v) entries; x in R^m fixed, x != 0; factor κ (the executed "
               "`Ops.linear κ W x`, e.g. κ = σ/√fan_in). P^⊥ = I - x x^T / |x|². Then the joint law of "
               "(`Ops.linear κ W x`, W P^⊥) is the product of N(0, v κ² |x|²)^n (iid coordinates) and the law of "
               "W P^⊥: the observation is independent of the remainder and has iid Gaussian coordinates."),
    terms=(),
    lean_identity="""
∀ (n m : ℕ) (v : NNReal) (κ : ℝ) (x : Fin m → ℝ) (hd_projection_domain : x ≠ 0),
  (GaussianCond.law n m v).map (fun W =>
      (Ops.linear κ W x, Matrix.of W * (1 - (∑ j, x j ^ 2)⁻¹ • Matrix.vecMulVec x x)))
    = (Measure.pi fun _ : Fin n => gaussianReal 0 (v * κ ^ 2 * ∑ j, x j ^ 2).toNNReal).prod
        ((GaussianCond.law n m v).map (fun W => Matrix.of W * (1 - (∑ j, x j ^ 2)⁻¹ • Matrix.vecMulVec x x)))
""",
)

_USED_BY = ("G10 transcript chain, VarDim beta-star conditioning, and Borel-feedback induction; "
            "no engine rule computes from it")

AXIOM_IMPORTS = ("TensorEngine.Proofs.Gaussian.AdaptiveQueries.Witness",)

ADAPTIVE_GAUSSIAN = Claim(
    name="adaptive_gaussian",
    used_by=_USED_BY,
    statement=("Observe scalar linear queries of m + b G, with coefficients measurable in the mark and earlier answers. "
               "At a fixed mark the posterior of G, transcript-almost everywhere, is the reconstructed part "
               "plus a fresh standard Gaussian projected onto the orthogonal complement of the realised query span."),
    terms=(),
    lean_identity="""
open Gaussian.AdaptiveQueries in
∀ {A X : Type} [Fintype A] [DecidableEq A] [MeasurableSpace X]
    (q : Queries A X) (x : X) (m : A → ℝ) (b : ℝ), 0 < b → ∀ k : ℕ,
  let s := fun G => observe q x (m + b • G) k
  Measurable (fun z : X × (A → ℝ) => observe q z.1 z.2 k) ∧
  Measurable (fun z : X × (Fin k → ℝ) => projection q z.1 k z.2) ∧
  Measurable (fun z : X × (Fin k → ℝ) => residual q z.1 k z.2) ∧
  Measurable (fun z : X × (A → ℝ) × (Fin k → ℝ) => measuredPart q z.1 z.2.1 b k z.2.2) ∧
  (∀ h : Fin k → ℝ,
    let P := projection q x k h
    residual q x k h = 1 - P ∧ P.transpose = P ∧ P * P = P ∧
    ∀ H : A → ℝ, P.mulVec H = 0 ↔
      ∀ i : Fin k, dotProduct (q.coeff i (x, h ∘ Fin.castLE i.isLt.le)) H = 0) ∧
  (∀ G, measuredPart q x m b k (s G) = (projection q x k (s G)).mulVec G) ∧
  (∀ᵐ h ∂(Programs.stdG A).map s, condDistrib id s (Programs.stdG A) h =
    (Programs.stdG A).map fun Z => measuredPart q x m b k h + (residual q x k h).mulVec Z)
""",
)

ADAPTIVE_MATRIX_GAUSSIAN = Claim(
    name="adaptive_matrix_gaussian",
    used_by=_USED_BY,
    statement=("Observe interleaved products W u and Wᵀ v, with orientation and input measurable in the mark "
               "and earlier products. At a fixed mark the posterior of the affine Gaussian matrix W "
               "with entry means m and scale b > 0 is, transcript-almost everywhere, the reconstructed "
               "part plus fresh Gaussian noise of scale b projected on both sides."),
    terms=(),
    lean_identity="""
open Gaussian.AdaptiveQueries in
∀ {M N X : Type} [Fintype M] [Fintype N] [DecidableEq M] [DecidableEq N] [MeasurableSpace X]
    (q : MatrixQueries M N X) (x : X) (m : Matrix M N ℝ) (b : ℝ), 0 < b → ∀ k : ℕ,
  let μ := matrixEntryLaw m (Real.toNNReal (b ^ 2))
  Measurable (fun z : X × (Fin (k * matrixWidth M N) → ℝ) => q.affineKnownPart z.1 m b z.2) ∧
  Measurable (fun z : X × (Fin (k * matrixWidth M N) → ℝ) => q.inputProjection z.1 z.2) ∧
  Measurable (fun z : X × (Fin (k * matrixWidth M N) → ℝ) => q.outputProjection z.1 z.2) ∧
  (∀ h : Fin (k * matrixWidth M N) → ℝ,
    ProjectsOnto (q.inputProjection x h) (fun i : Fin k => q.u i (x, MatrixQueries.past h i)) ∧
    ProjectsOnto (q.outputProjection x h) (fun i : Fin k => q.v i (x, MatrixQueries.past h i))) ∧
  (∀ (W : Matrix M N ℝ) (i : Fin k) (j : M ⊕ N),
    let s := q.transcript x k W
    let p := (x, MatrixQueries.past s i)
    s (finProdFinEquiv (i, Fintype.equivFin (M ⊕ N) j)) =
      Sum.elim (W.mulVec (q.u i p)) (W.transpose.mulVec (q.v i p)) j) ∧
  (∀ W : Matrix M N ℝ,
    let s := q.transcript x k W
    q.affineKnownPart x m b s +
      (1 - q.outputProjection x s) * (W - m) * (1 - q.inputProjection x s) = W) ∧
  (∀ᵐ h ∂μ.map (q.transcript x k),
    condDistrib id (q.transcript x k) μ h =
      (matrixLaw M N).map fun Z => q.affineKnownPart x m b h +
        b • ((1 - q.outputProjection x h) * Z * (1 - q.inputProjection x h)))
""",
)

CLAIMS: tuple[Claim, ...] = (GAUSSIAN_CONDITIONING_ONE_SIDED, GAUSSIAN_CONDITIONING_TWO_SIDED,
                             GAUSSIAN_CONDITIONING_PROJECTIONS, GAUSSIAN_CONDITIONING_RANK_ONE,
                             ADAPTIVE_GAUSSIAN, ADAPTIVE_MATRIX_GAUSSIAN)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "Gaussian.AdaptiveQueries.hasCondDistrib_adaptive_marked",
    "Gaussian.AdaptiveQueries.hasCondDistrib_of_indepFun_prod",
    "Gaussian.AdaptiveQueries.hasCondDistrib_adaptive_indep",
    "Gaussian.AdaptiveQueries.hasCondDistrib_adaptive_matrix_marked",
    "Gaussian.AdaptiveQueries.hasCondDistrib_adaptive_matrix_indep",
    "Gaussian.AdaptiveQueries.markedMatrixPosteriorKernel_apply",
    "Gaussian.AdaptiveQueries.map_affine_ofFlat", "Gaussian.AdaptiveQueries.matrixLaw_fin",
    "Gaussian.AdaptiveQueries.matsLaw_map_matrix",
    "Gaussian.AdaptiveQueries.MatrixQueries.transcript_apply_ops",
    "Gaussian.AdaptiveQueries.Witness.interleaved_posterior",
    "Gaussian.AdaptiveQueries.gaussian_orthogonal_split", "Gaussian.AdaptiveQueries.affine_gaussian_step",
    "Gaussian.AdaptiveQueries.hasCondDistrib_adaptive",
    "GaussianCond.isGaussian_pi", "GaussianCond.covariance_entry", "GaussianCond.covariance_form",
    "GaussianCond.indepFun_forms", "GaussianCond.indepFun_sandwich_pair", "GaussianCond.indepFun_sandwich",
    "GaussianCond.map_eq_of_indepFun", "GaussianCond.transpose_mul_perp", "GaussianCond.perp_mul",
    "GaussianCond.map_linear_law", "GaussianCond.law_map_transpose", "GaussianCond.law_one_eq_weightLaw",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
