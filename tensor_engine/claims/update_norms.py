"""Update normalisations of the frontier models' optimizers (`tensor_engine/update_norms.py`, `score_clip.py`).

* Update-RMS matching (Moonlight / Kimi K2 / DeepSeek-V4: Muon's step rescaled so its entries have RMS gamma, the
  same as a typical AdamW step): `UnitRMS`. The published rule divides by the RMS a *full-rank* orthogonalised
  update has at that shape (1/sqrt(max(n, m))), not by the actual RMS: `orthogonal_full_rank_rms` says exactly what
  that gives for a rank-deficient update.
* The Sinkhorn-balanced update (DeepSeek-V4.1-Flash, embeddings / head / Engram tables): alternating row / column
  l2 normalisations of the momentum: `Balanced`. It is a diagonal rescaling of its input (rank preserved), its rows
  have unit RMS, it is degree-0 homogeneous, and on a rank-one gradient it is a sign outer product.
* QK-Clip: the engine generalizes Kimi K2's signed-maximum clipping to a maximum-absolute-score bound, rescaling the
  two factors of a bilinear score. Under engine-derived rules the scores are O(1), so it binds by at most a constant.

Every claim is about the mathematical transform (Mathlib matrices, sums, square roots); the executed code is
`calculus.Balanced` (`balance`), `update_norms.UnitRMS.execute` and `score_clip.ScoreClip`, compared with
these formulas by `tests/test_update_norms.py`. Lean's division by zero is 0, which is what the executed
normalisations do on an exactly zero row or column (they divide by the norm clamped at a tiny positive number).

Lean: statements generated into `formal/TensorEngine/Generated/UpdateNorms.lean`, proofs in
`formal/TensorEngine/Proofs/UpdateNorms.lean`."""
from __future__ import annotations

from .core import F, Bounds, Claim, claim_exports
from .updates import NEWTON_SCHULZ_BAND

# what `orthogonal_full_rank_rms` assumes and the executed step does not meet (`orthogonal_band_rms`)
EXACT_POLAR = ("an exact polar factor (unit singular values): the executed Newton-Schulz step's lie in "
               "newton_schulz_band's band")
from ..assumptions import (BALANCED_ROW_ENERGY, CLIP_AS_MULTIPLIER, DENSE_RANK_ONE_FACTOR,
                           ORTHOGONAL_SATURATED_BRANCH_PREMISE)

AREA = "UpdateNorms"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.LinearAlgebra.Matrix.Rank")

# the row / column l2 normalisations of the balanced update, on (m x n) matrices (Lean: x / 0 = 0, so a zero row or
# column stays zero)
_NORMALISATIONS = """
  let rowN : Matrix (Fin m) (Fin n) ℝ → Matrix (Fin m) (Fin n) ℝ :=
    fun U => Matrix.of fun i j => U i j / Real.sqrt (∑ j', U i j' ^ 2)
  let colN : Matrix (Fin m) (Fin n) ℝ → Matrix (Fin m) (Fin n) ℝ :=
    fun U => Matrix.of fun i j => U i j / Real.sqrt (∑ i', U i' j ^ 2)"""

_SIGN = "((SignType.sign ({x}) : SignType) : ℝ)"
# a rank-one gradient's balanced step is a sign outer product from the first row normalisation and _SIGN_PAIRS
# row-column pairs on: _SIGN_ITERATIONS normalisations (odd by construction)
_SIGN_PAIRS = 1
_SIGN_ITERATIONS = 1 + 2 * _SIGN_PAIRS
_PAIRS = f"k + {_SIGN_PAIRS}"

UNIT_RMS_RESCALE = Claim(
    name="unit_rms_rescale",
    bounds=Bounds.EXACT,
    used_by=("update_norms.UnitRMS.entry (the RMS-matched step gamma Q(G) / rho: rho = RMS(Q(G)) measured "
             "(by='actual') or the inner transform's full-rank RMS at the shape (by='shape'); this claim gives the "
             "homogeneity only: by='shape' reads its ratio from the inner's own entry claims and their rank premises)"),
    statement=("The RMS of an (m x n) matrix, sqrt(sum_ij Q_ij^2 / (m n)), is homogeneous of degree one: RMS(c Q) = "
               "|c| RMS(Q) (exact, any c and shape). So the step gamma Q / rho has RMS |gamma| RMS(Q) / rho, and dividing "
               "by the actual RMS (rho = RMS(Q)) gives RMS exactly |gamma| for every Q != 0 (a zero Q stays zero). "
               "Exponent reading: with gamma = N^gamma and RMS(Q) / rho = N^ratio the step's entry scale is gamma + ratio; the rule passes "
               "ratio = (the inner transform's entry exponent) - (the exponent of rho): 0 for by='actual', and for "
               "by='shape' the inner's entry minus its full-rank entry (0 at full rank; -min(fan_in, fan_out)/2 for "
               "Muon on a rank-one gradient, `orthogonal_full_rank_rms`). gamma is a constant (exponent 0). About "
               "the mathematical rescaling; the executed one (`UnitRMS.execute`) is compared with it in "
               "tests/test_update_norms.py."),
    terms=((("gamma", F(1)), ("ratio", F(1))),),
    lean_identity="""
∀ (m n : ℕ) (Q : Fin m → Fin n → ℝ) (c γ : ℝ),
  Real.sqrt ((∑ i, ∑ j, (c * Q i j) ^ 2) / (m * n)) = |c| * Real.sqrt ((∑ i, ∑ j, Q i j ^ 2) / (m * n)) ∧
  Real.sqrt ((∑ i, ∑ j, (γ / Real.sqrt ((∑ i', ∑ j', Q i' j' ^ 2) / (m * n)) * Q i j) ^ 2) / (m * n))
    = if ∑ i, ∑ j, Q i j ^ 2 = 0 then 0 else |γ|
""",
    lean_scaling="""
∀ (N g r : ℝ), 0 < N → N ^ g * N ^ r = N ^ ({c0_gamma} * g + {c0_ratio} * r)
""",
)

ORTHOGONAL_FULL_RANK_RMS = Claim(
    name="orthogonal_full_rank_rms",
    used_by=("calculus.Orthogonal.full_rank_rms (what the published update-RMS matching divides by: Moonlight's "
             "0.2 sqrt(max(n, m)), DeepSeek-V4: gamma sqrt(max(n, m)), `UnitRMS(by='shape')`)"),
    conditional_on=(EXACT_POLAR,),
    statement=("A matrix Q = U V^T with U (m x r) and V (n x r) having orthonormal columns (Muon's orthogonalised "
               "update of a rank-r gradient, unit singular values) has ||Q||_F^2 = r exactly (constant "
               "frobenius_per_rank = 1), so its mean square entry is r / (m n); at full rank r = min(m, n) it is "
               "1 / max(m, n): RMS = 1/sqrt(max(m, n)) (Moonlight's Lemma 1). The published RMS matching multiplies "
               "by gamma sqrt(max(m, n)), the full-rank formula, not by gamma / RMS(Q): for a rank-r update its "
               "mean square entry is exactly gamma^2 r / min(m, n), i.e. RMS gamma sqrt(r / min(m, n)) < gamma when "
               "r < min(m, n) (a rank-one gradient: gamma / sqrt(min(m, n))). The published step is a fixed "
               "per-shape rescaling of Muon, so it keeps Muon's rank-independent learning rate; normalising by the "
               "actual RMS would make the step's effect depend on the gradient's rank. About the mathematical "
               "matrix: the rule reads only the constant, the published divisor; the executed Newton-Schulz step's "
               "singular values lie in `newton_schulz_band`'s band, not at 1, so its RMS is within that band of the "
               "divisor's (`orthogonal_band_rms`)."),
    terms=(),
    constants=(("frobenius_per_rank", F(1)),),
    bounds=Bounds.EXACT,
    lean_identity="""
∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ),
  ∀ (hd_partial_isometry : Matrix.transpose U * U = 1), ∀ (hd_partial_isometry : Matrix.transpose V * V = 1),
  ∀ (hr_at_least_one_term : 0 < m), ∀ (hr_at_least_one_term : 0 < n),
  (∑ i, ∑ j, (U * Matrix.transpose V) i j ^ 2) / (m * n) = {k_frobenius_per_rank} * r / (m * n) ∧
  (r = min m n → (∑ i, ∑ j, (U * Matrix.transpose V) i j ^ 2) / (m * n) =
    {k_frobenius_per_rank} / ((max m n : ℕ) : ℝ)) ∧
  (∀ γ : ℝ, (γ * Real.sqrt ((max m n : ℕ) : ℝ)) ^ 2 * ((∑ i, ∑ j, (U * Matrix.transpose V) i j ^ 2) / (m * n))
      = γ ^ 2 * r / ((min m n : ℕ) : ℝ))
""",
)

ORTHOGONAL_BAND_RMS = Claim(
    name="orthogonal_band_rms",
    bounds=Bounds.EXACT,
    used_by=("none read it: the executed Newton-Schulz step's RMS against the published divisor "
             "(`calculus.Orthogonal.full_rank_rms` reads `orthogonal_full_rank_rms`'s exact polar constant)"),
    statement=("A matrix Q = U diag(s) V^T with U (m x r), V (n x r) having orthonormal columns has ||Q||_F^2 = "
               "sum_k s_k^2 exactly; with every singular value in `newton_schulz_band`'s band [lo, hi] (the executed "
               "quintic after its steps, on its saturated branch: `assumptions.ORTHOGONAL_SATURATED_BRANCH_PREMISE`), "
               "lo^2 r <= ||Q||_F^2 <= hi^2 r, so at full rank r = min(m, n) its mean square entry is within "
               "[lo^2, hi^2] / max(m, n): the published rescaling gamma sqrt(max(m, n)) gives the executed step an RMS "
               "within [lo, hi] gamma, not gamma (the exact polar factor's, `orthogonal_full_rank_rms`)."),
    terms=(),
    constants=tuple((k, NEWTON_SCHULZ_BAND.value(k)) for k in ("lo", "hi")),
    rests=(ORTHOGONAL_SATURATED_BRANCH_PREMISE,),
    lean_identity="""
∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (s : Fin r → ℝ),
  ∀ (hd_partial_isometry : Matrix.transpose U * U = 1), ∀ (hd_partial_isometry : Matrix.transpose V * V = 1),
  ∑ i, ∑ j, (U * Matrix.diagonal s * Matrix.transpose V) i j ^ 2 = ∑ k, s k ^ 2 ∧
  ∀ (hp_orthogonal_saturated_newton_schulz_branch : ∀ k, {k_lo} ≤ s k ∧ s k ≤ {k_hi}),
    {k_lo} ^ 2 * r ≤ ∑ i, ∑ j, (U * Matrix.diagonal s * Matrix.transpose V) i j ^ 2 ∧
      ∑ i, ∑ j, (U * Matrix.diagonal s * Matrix.transpose V) i j ^ 2 ≤ {k_hi} ^ 2 * r
""",
)

BALANCED_UNIT_ROWS = Claim(
    name="balanced_unit_rows",
    rests=(BALANCED_ROW_ENERGY,),
    used_by=("update_norms.Balanced.entry (the Sinkhorn-balanced step sqrt(n) U^(K) ends with a row normalisation: "
             "every nonzero row has RMS exactly 1, whatever the gradient's scale)"),
    statement=("For any (m x n) matrix U, its row normalisation (each row divided by its l2 norm; a zero row stays "
               "zero) has rows of squared l2 norm exactly 1 (nonzero rows) or 0, so sqrt(n) times it has rows of "
               "RMS exactly 1: the balanced step's entries are O(1), exponent 0. Row and column normalisations are "
               "homogeneous of degree 0 (U -> c U, c > 0, leaves them unchanged), and so is the zero-row test rho_i "
               "<= tau mean(rho) (rho_i the row norms): the balanced step does not depend on the gradient's scale "
               "(no damping: tau is relative, its eps 1e-20 only guards a division by zero). Exponent reading: "
               "scaling the gradient by N^gamma scales the step by N^(0 gamma). About the mathematical "
               "normalisations; the executed `update_norms.Balanced.balance` is compared with them in "
               "tests/test_update_norms.py."),
    terms=((("grad", F(0)),),),
    lean_identity="""
∀ (m n : ℕ) (U : Fin m → Fin n → ℝ),
  (∀ i, ∑ j, (U i j / Real.sqrt (∑ j', U i j' ^ 2)) ^ 2 = if ∑ j', U i j' ^ 2 = 0 then 0 else 1) ∧
  (∀ i, ∀ (hr_at_least_one_term : 0 < n), ∀ (hp_balanced_row_energy : ∑ j', U i j' ^ 2 ≠ 0),
    (∑ j, (Real.sqrt n * (U i j / Real.sqrt (∑ j', U i j' ^ 2))) ^ 2) / n = 1) ∧
  (∀ c : ℝ, ∀ (hd_positive_rescaling : 0 < c), ∀ i j,
    c * U i j / Real.sqrt (∑ j', (c * U i j') ^ 2) = U i j / Real.sqrt (∑ j', U i j' ^ 2) ∧
    c * U i j / Real.sqrt (∑ i', (c * U i' j) ^ 2) = U i j / Real.sqrt (∑ i', U i' j ^ 2)) ∧
  (∀ c τ : ℝ, ∀ (hd_positive_rescaling : 0 < c), ∀ i,
    (Real.sqrt (∑ j, (c * U i j) ^ 2) ≤ τ * (∑ i', Real.sqrt (∑ j, (c * U i' j) ^ 2)) / m ↔
      Real.sqrt (∑ j, U i j ^ 2) ≤ τ * (∑ i', Real.sqrt (∑ j, U i' j ^ 2)) / m))
""",
    lean_scaling="""
∀ (m n : ℕ) (U : Fin m → Fin n → ℝ) (N γ : ℝ), ∀ (hd_positive_scale_base : 0 < N), ∀ i j,
  N ^ γ * U i j / Real.sqrt (∑ j', (N ^ γ * U i j') ^ 2)
    = N ^ ({c0_grad} * γ) * (U i j / Real.sqrt (∑ j', U i j' ^ 2))
""",
)

BALANCED_DIAGONAL = Claim(
    name="balanced_diagonal",
    used_by=("Core/Structure.lean, Core/Rank.lean and update_norms.Balanced.cap (a rank-one gradient's balanced step "
             "has rank one; on more terms the step D_r G D_c is read as a normalised sum over positions, "
             "`update_norms.BALANCED_POSITION_SUM`)"),
    statement=("The balanced step before its sqrt(n) factor, U^(K) = (rowN o colN)^k (rowN (D_keep G)) with K = 2k + 1 "
               "normalisations (rowN / colN: l2 normalisation of every row / column, a zero one staying zero) and "
               "D_keep the diagonal zero-row mask, is a diagonal rescaling D_r G D_c of the gradient G for some "
               "vectors d_r, d_c (exact, any G, any mask, any k), hence rank U^(K) <= rank G: a rank-one gradient's "
               "step is rank one (`balanced_rank_one_sign`: the sign outer product). On more terms the engine "
               "reads it as Adafactor's factored D_r G D_c (`update_norms.BALANCED_POSITION_SUM`). About the "
               "mathematical normalisations (Mathlib `Matrix.rank`)."),
    terms=(),
    facts={"step_rank_at_most_gradient_rank": "∀ (m n : ℕ)," + _NORMALISATIONS + """
  ∀ (G : Matrix (Fin m) (Fin n) ℝ) (keep : Fin m → ℝ) (k : ℕ),
    ((fun U => rowN (colN U))^[k] (rowN (Matrix.diagonal keep * G))).rank ≤ G.rank"""},
    lean_identity="∀ (m n : ℕ)," + _NORMALISATIONS + """
  ∀ (G : Matrix (Fin m) (Fin n) ℝ) (keep : Fin m → ℝ) (k : ℕ),
    ∃ (d : Fin m → ℝ) (e : Fin n → ℝ),
      (fun U => rowN (colN U))^[k] (rowN (Matrix.diagonal keep * G)) = Matrix.diagonal d * G * Matrix.diagonal e ∧
      ((fun U => rowN (colN U))^[k] (rowN (Matrix.diagonal keep * G))).rank ≤ G.rank
""",
)

BALANCED_RANK_ONE_SIGN = Claim(
    name="balanced_rank_one_sign",
    used_by=("Core/Structure.lean, whose reading update_norms.Balanced's assumes / first_step take (a rank-one "
             "gradient: the balanced step is a sign outer product, an aligned rank-one update acting coherently on the "
             "example's input)"),
    statement=("On a rank-one gradient G = a b^T (a in R^m, b in R^n, any signs or zeros): the row normalisation is "
               f"exactly sign(a) (b / |b|)^T; after K = 2k + {_SIGN_ITERATIONS} >= {_SIGN_ITERATIONS} alternating "
               "normalisations (row first and last) the "
               "result is exactly sign(a) sign(b)^T / sqrt(n_b), n_b = #{j : b_j != 0} = sum_j sign(b_j)^2, and every "
               "further row-column pair leaves it unchanged (a fixed point). The zero-row mask keeps it rank one "
               "(D_keep a b^T = (keep a) b^T). So the balanced step sqrt(n) U^(K) = sqrt(n / n_b) sign(a) sign(b)^T is "
               "sign descent's step on that gradient (sign(a_i b_j) = sign(a_i) sign(b_j)) up to the factor sqrt(n / "
               "n_b) (1 for an input without zeros): entries +-1, a rank-one update with unit singular vectors "
               "sign(a)/sqrt(n_a), sign(b)/sqrt(n_b), and on the example's own input it is coherent: (sqrt(n) U^(K) "
               "b)_i = sign(a_i) sqrt(n / n_b) sum_j |b_j| (a law of large numbers sum over the fan-in, the aligned "
               "gain). Only K = 1 (one row normalisation) differs: sign(a) (b / RMS(b))^T, the input's magnitudes "
               "kept. About the mathematical normalisations (Mathlib `Matrix.vecMulVec`)."),
    terms=(),
    constants=(("sign_iterations", F(_SIGN_ITERATIONS)),),
    facts={"rank_one_step_is_sign_outer_product": "∀ (m n : ℕ) (a : Fin m → ℝ) (b : Fin n → ℝ)," + _NORMALISATIONS
           + f"""
  ∀ (keep : Fin m → ℝ) (k : ℕ),
    (fun U => rowN (colN U))^[{_PAIRS}] (rowN (Matrix.diagonal keep * Matrix.vecMulVec a b))
      = Matrix.vecMulVec (fun i => {_SIGN.format(x='keep i * a i')})
          (fun j => {_SIGN.format(x='b j')} / Real.sqrt (∑ j', {_SIGN.format(x="b j'")} ^ 2))"""},
    lean_identity="∀ (m n : ℕ) (a : Fin m → ℝ) (b : Fin n → ℝ)," + _NORMALISATIONS + f"""
  rowN (Matrix.vecMulVec a b)
      = Matrix.vecMulVec (fun i => {_SIGN.format(x='a i')}) (fun j => b j / Real.sqrt (∑ j', b j' ^ 2)) ∧
  (∀ k : ℕ, (fun U => rowN (colN U))^[{_PAIRS}] (rowN (Matrix.vecMulVec a b))
      = Matrix.vecMulVec (fun i => {_SIGN.format(x='a i')})
          (fun j => {_SIGN.format(x='b j')} / Real.sqrt (∑ j', {_SIGN.format(x="b j'")} ^ 2))) ∧
  (∀ keep : Fin m → ℝ, Matrix.diagonal keep * Matrix.vecMulVec a b = Matrix.vecMulVec (fun i => keep i * a i) b) ∧
  (∑ j, {_SIGN.format(x='b j')} ^ 2 = ∑ j, if b j ≠ 0 then (1 : ℝ) else 0) ∧
  (∀ k : ℕ, ∀ i, Matrix.mulVec (Real.sqrt n • (fun U => rowN (colN U))^[{_PAIRS}] (rowN (Matrix.vecMulVec a b))) b i
      = {_SIGN.format(x='a i')} * (Real.sqrt n / Real.sqrt (∑ j', {_SIGN.format(x="b j'")} ^ 2)) * ∑ j, |b j|)
""",
    rests=(DENSE_RANK_ONE_FACTOR,),
)

QK_CLIP = Claim(
    name="qk_clip",
    used_by=("update_norms.clip_factor (the clip's factor on a bilinear score, from the score's trained scale) and "
             "score_clip.ScoreClip (the executed rescaling)"),
    statement=("Engine QK-Clip generalizes Kimi K2's signed-maximum clipping to a maximum-absolute-score bound. For a "
               "score s = c <u, v> bilinear in the two factors u = W_u x, v = W_v y: (1) Scaling "
               "u by eta^alpha and v by eta^(1 - alpha) (eta > 0, any alpha) scales s by eta exactly; with "
               "decoupled parts s = c (<u_c, v_c> + <u_r, v_r>), scaling u_c, v_c by sqrt(eta) and u_r by eta (v_r, "
               "e.g. a rope key shared by all heads, untouched) also scales s by eta exactly. (2) If every score of "
               "a head has |s| <= M (M > 0, its largest) and tau > 0, the factor eta = min(1, tau / M) gives "
               "|eta s| <= tau, leaves the head unchanged when M <= tau, and makes its largest score exactly tau when "
               "M > tau. (3) Exponent reading: for a largest score M = C N^s (C, tau > 0 constants, N >= 1) the "
               "factor is eta = Theta(N^-max(0, s)): min(1, tau / C) <= eta N^max(0, s) <= max(1, tau / C). So under "
               "rules that keep the scores O(1) (s <= 0, the engine's: softmax needs bounded scores) the clip binds "
               "by at most the constant min(1, tau / C) and changes no exponent; where a parameterisation lets the "
               "scores grow (s > 0) the clip's factor is the score multiplier N^-s that the engine's derivation "
               "would put there. That the repeated clip acts like that multiplier in training (rather than only at "
               "the step it fires) is a stated assumption (`update_norms.CLIP_AS_MULTIPLIER`)."),
    terms=((("score", F(0)),), (("score", F(1)),)),
    counts=(),                          # min(1, tau / M): alternatives, not a sum
    terms_kind="alternatives",
    lean_identity="""
(∀ (d : ℕ) (u v : Fin d → ℝ) (c η α : ℝ), 0 < η →
  c * dotProduct (η ^ α • u) (η ^ (1 - α) • v) = η * (c * dotProduct u v)) ∧
(∀ (d e : ℕ) (uc vc : Fin d → ℝ) (ur vr : Fin e → ℝ) (c η : ℝ), 0 ≤ η →
  c * (dotProduct (Real.sqrt η • uc) (Real.sqrt η • vc) + dotProduct (η • ur) vr)
    = η * (c * (dotProduct uc vc + dotProduct ur vr))) ∧
(∀ (s M τ : ℝ), ∀ (hf_positive_clip_threshold : 0 < τ), 0 < M → ∀ (hd_clip_maximum : |s| ≤ M),
  |min 1 (τ / M) * s| ≤ τ ∧ (∀ (hd_clip_branch : M ≤ τ), min 1 (τ / M) * s = s) ∧ (∀ (hd_clip_branch : τ < M),
  ∀ (hd_clip_maximum : |s| = M), |min 1 (τ / M) * s| = τ))
""",
    lean_scaling="""
∀ (N s C τ : ℝ), 1 ≤ N → 0 < C → ∀ (hf_positive_clip_threshold : 0 < τ),
  min 1 (τ / C) ≤ min 1 (τ / (C * N ^ s)) * max (N ^ ({c0_score} * s)) (N ^ ({c1_score} * s)) ∧
  min 1 (τ / (C * N ^ s)) * max (N ^ ({c0_score} * s)) (N ^ ({c1_score} * s)) ≤ max 1 (τ / C)
""",
    rests=(CLIP_AS_MULTIPLIER,),
)

CLAIMS = (UNIT_RMS_RESCALE, ORTHOGONAL_FULL_RANK_RMS, ORTHOGONAL_BAND_RMS, BALANCED_UNIT_ROWS, BALANCED_DIAGONAL,
          BALANCED_RANK_ONE_SIGN, QK_CLIP)

# further Lean theorems whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
