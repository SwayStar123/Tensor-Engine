"""Optimizer calculus (`tensor_engine/calculus.py`): each transform's entry scale and where its damping sits.

The claims are about the *mathematical* transform (plain Mathlib matrices, sums, square roots, the continuous
functional calculus): the transforms are executed by `torch_optim.py`, and the Newton-Schulz
iteration behind Muon belongs to the Updates area. Exceptions state executed Lean ops: `spectral_entry_scale`
(`Ops.orthogonalise`) and `adam_damping` (`Ops.adamUpdate`).
Where a claim restates an executed recursion (Adam's moments, Lion's momentum, SGD momentum) the recursion is
the one of the executed code (zero-initialised EMAs, bias correction by 1 - beta^t).

Notation: a gradient block G has fan_out rows and fan_in columns, entries of scale N^g. The engine's exponent
rules read each claim through `Claim.exponent` (see `tensor_engine/calculus.py`).

Lean: statements generated into `formal/TensorEngine/Generated/Calculus.lean`; proofs in
`formal/TensorEngine/Proofs/Calculus.lean`."""
from __future__ import annotations

from .core import ADAM_BETAS, ADAM_BOUND_BETAS, B2_RANGE, F, Claim, beta_hypotheses, claim_exports  # noqa: F401
from .updates import NEWTON_SCHULZ_BAND
from ..assumptions import (ATTAINED_STEP_MAGNITUDE, BOUNDED_GRADIENT_RATIO, EIGENBASIS_DIAGONAL_GRADIENT,
                          FLAT_GRADIENT_SPECTRUM, FLAT_SPECTRUM, NONZERO_SIGN_ARGUMENTS, SPECTRUM_SIZED_EPS)

AREA = "Calculus"
# Lean modules the generated statements import: Muon's executed `Ops.orthogonalise` over ℝ (for the Newton-Schulz band
# of `spectral_entry_scale`) and Adam's `Ops.adamUpdate` with its EMA weights (`adam_damping`)
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.Matrix.HermitianFunctionalCalculus", "TensorEngine.OpsReal.Updates")

# Hypotheses and recursions shared by the statements about Adam's moments (executed in
# `torch_optim.EngineOptimizer._direction` / `Transform.execute`): zero-initialised EMAs
# m_t = b1 m + (1 - b1) g, v_t = b2 v + (1 - b2) g^2, step m_t / (1 - b1^t) / (sqrt(v_t / (1 - b2^t)) + eps).


def _beta_hypotheses(domain: str) -> str:
    return "\n  ".join(f"(hf_optimizer_betas : {p})" for p in domain.split(" → "))


def _adam_moments(g: str, m: str, v: str) -> str:
    return (f"(hd_zero_state : {m} 0 = 0) (hd_zero_state : {v} 0 = 0)\n"
            f"    (hd_moment_update : ∀ t, {m} (t + 1) = b1 * {m} t + (1 - b1) * {g} t)\n"
            f"    (hd_moment_update : ∀ t, {v} (t + 1) = b2 * {v} t + (1 - b2) * {g} t ^ 2)")


def _pair(a: str, b: str) -> str:
    """The Frobenius pairing <a, b> of two matrix expressions, as Lean."""
    def term(x: str) -> str:
        return x if x.isidentifier() else f"({x})"
    return f"∑ i, ∑ j, {term(a)} i j * {term(b)} i j"


# ------------------------------------------------------------------------------------------------ Frobenius

ENTRY_FROBENIUS = Claim(
    name="entry_frobenius",
    credit=True,
    used_by=("the exponent of ||G||_F: calculus.Orthogonal.eps, calculus._frobenius (Kronecker._lam), "
             "calculus.Grafted.eps, dual.Dual.eps, calculus._singular, calculus._check_spectral_cap, update_norms"),
    statement=("Any block G in R^(m x n) (any rank) whose entries have RMS rho, sum_ij G_ij^2 = m n rho^2, has "
               "||G||_F = sqrt(m n) |rho| (exact). With m = N^fan_out, n = N^fan_in and entry scale N^entry: "
               "||G||_F = N^(entry + (fan_in + fan_out)/2). About mathematical matrices, not an executable op."),
    terms=((("entry", F(1)), ("fan_in", F(1, 2)), ("fan_out", F(1, 2))),),
    lean_identity="""
∀ (m n : ℕ) (G : Fin m → Fin n → ℝ) (ρ : ℝ) (hd_entry_rms : ∑ i, ∑ j, G i j ^ 2 = m * n * ρ ^ 2),
  ⟪Real.sqrt (∑ i, ∑ j, G i j ^ 2)⟫ = Real.sqrt (m * n) * |ρ|
""",
    lean_scaling="""
∀ (N g fi fo : ℝ), 0 < N →
  Real.sqrt (N ^ fo * N ^ fi * (N ^ g) ^ 2)
    = N ^ ({c0_entry} * g + {c0_fan_in} * fi + {c0_fan_out} * fo)
""",
)

# ------------------------------------------------------------------------------------------------ Orthogonal

_DELTA, _LO, _HI, _GROWTH = (NEWTON_SCHULZ_BAND.value(k) for k in ("delta", "lo", "hi", "growth"))

SPECTRAL_ENTRY_SCALE = Claim(
    name="spectral_entry_scale",
    credit=True,
    used_by=("calculus.Orthogonal.entry (Muon: U V^T, singular values 1, rank r = min(R, fan_in, fan_out) with R the "
             "rank of the orthogonalised gradient: 'full' R >= every fan, 'one' R = 1, or a Mono), "
             "dual.Dual.entry (singular values `dual_step`'s), "
             "calculus.Kronecker.entry (full rank: singular values s^(1-2e)), calculus.Rotated.entry "
             "(two-sided SOAP, full rank: U V^T)"),
    statement=("A matrix Q = U diag(sigma) V^T with U (m x r) and V (n x r) having orthonormal columns (U^T U = V^T V "
               "= 1) has ||Q||_F^2 = sum_k sigma_k^2 (exact) = r s^2 for s the RMS of the sigma_k (the rule's sing; "
               "for equal singular values their value), so the RMS of the m n entries is exactly s sqrt(r / (m n)); the "
               "rule reads s at the singular values' common scale, so it rests on their being comparable (stated: "
               "`orthogonal_flat_spectrum`, `flat_gradient_spectrum`, `spectrum_sized_eps`). "
               "Muon's Q = U V^T has s = 1; the 'flat' assumption of the rule is that the entries are all of this RMS "
               "scale (the identity fixes only the RMS). With m = N^fan_out, n = "
               "N^fan_in, r = N^rank and s = N^sing the entry exponent is sing + (rank - fan_in - fan_out)/2: for r = "
               "min(fan_in, fan_out) this is sing - max(fan_in, fan_out)/2, for r = 1 it is sing - (fan_in + "
               "fan_out)/2. For r = min(R, min(fan_in, fan_out)) the entry N^((r - fan_in - fan_out)/2) is increasing "
               "in r, so it is the min of this reading at rank = R and at rank = min(fan_in, fan_out): the rule "
               "applies the claim to each and takes the min (one power law when R and the fans are ordered on every "
               "axis, else an Envelope). About the mathematical matrix (Mathlib `Matrix`), not an executable op. "
               "Second part (round 3), how far the executed Muon (`Ops.orthogonalise` = torch_optim.orthogonalise, k "
               "Newton-Schulz steps of the quintic p(t) = 3.4445 t - 4.7750 t^3 + 2.0315 t^5 on the normalised "
               "singular values t = s / (||s||_2 + eps), `newton_schulz_spectral`) realises s = 1, with the band "
               f"[lo, hi] = [{_LO}, {_HI}] and growth g = {_GROWTH} of `newton_schulz_band`: (a) for t in [0, 1], "
               "min(g^k t, lo) <= p^k(t) <= min(3.4445^k t, hi): below the band the orbit grows geometrically, "
               "between g and 3.4445 times per step, so a small singular value comes out as Theta(t) times a "
               "k-dependent constant, not 1; (b) explicit step count: if g^k t_min >= lo (k >= log_g(lo / t_min)), "
               f"every t in [t_min, 1] ends in the band (k = 5: t_min = delta = {_DELTA}, `newton_schulz_band` (1)); "
               "(c) for the executed output O of G = U diag(s) V^T (orthonormal columns, s >= 0, eps >= 0) and "
               "g^k t_min >= lo: lo^2 #{i : s_i > 0, s_i >= t_min (||s||_2 + eps)} <= ||O||_F^2 <= hi^2 "
               "#{i : s_i != 0}; (d) the honest condition on the normalisation: s_i >= t_min (sqrt(r) s_max + eps) "
               "implies s_i >= t_min (||s||_2 + eps) (r = number of singular values, s_max >= all of them). "
               "Normalisation alone guarantees no t_min > 0: t_i <= s_i / ||s||_2 can be arbitrarily small, and for r "
               "comparable singular values t ~ r^-1/2. So the s = 1 reading of the rule (sing = 0) holds within "
               f"[{float(_LO):g}, {float(_HI):g}] for the singular values with s_i / s_max >= t_min (sqrt(r) + "
               "eps / s_max); with the fixed k = 5 a flat spectrum (eps = 0) is covered for r <= delta^-2 = "
               f"{int(_DELTA ** -2)} (proved; ~4e5 numerically), while for r -> infinity at fixed k the output "
               "singular values are <= 3.4445^5 r^-1/2 -> 0, i.e. exponent -rank/2 instead of 0 (a fixed step count "
               "is a finite-width approximation of the polar factor)."),
    terms=((("sing", F(1)), ("rank", F(1, 2)), ("fan_in", F(-1, 2)), ("fan_out", F(-1, 2))),),
    constants=(("lo", _LO), ("hi", _HI), ("growth", _GROWTH)),
    lean_identity="""
(∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
  (hd_singular_value_decomposition : Matrix.transpose U * U = 1)
  (hd_singular_value_decomposition : Matrix.transpose V * V = 1),
  (⟪∑ i, ∑ j, (U * Matrix.diagonal σ * Matrix.transpose V) i j ^ 2⟫ = ∑ k, σ k ^ 2) ∧
  (∀ (s : ℝ) (hp_flat_gradient_spectrum : ∀ k, σ k = s),
    ⟪∑ i, ∑ j, (U * Matrix.diagonal σ * Matrix.transpose V) i j ^ 2⟫ = r * s ^ 2)) ∧
(∀ (k : ℕ) (t : ℝ), 0 ≤ t → t ≤ 1 →
  min ({k_growth} ^ k * t) {k_lo} ≤ (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[k] t ∧
    (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[k] t ≤ min (3.4445 ^ k * t) {k_hi}) ∧
(∀ (k : ℕ) (tmin t : ℝ), 0 < tmin → {k_lo} ≤ {k_growth} ^ k * tmin → tmin ≤ t → t ≤ 1 →
  {k_lo} ≤ (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[k] t ∧
    (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)^[k] t ≤ {k_hi}) ∧
(∀ (m n r k : ℕ) (eps tmin : ℝ) (U : Matrix (Fin m) (Fin r) ℝ) (s : Fin r → ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
  (hd_singular_value_decomposition : Matrix.transpose U * U = 1)
  (hd_singular_value_decomposition : Matrix.transpose V * V = 1)
  (hd_nonnegative_singular_values : ∀ i, 0 ≤ s i) (hf_nonnegative_eps : 0 ≤ eps), 0 < tmin →
  {k_lo} ≤ {k_growth} ^ k * tmin →
  {k_lo} ^ 2 * (∑ i, if 0 < s i ∧ tmin * (Real.sqrt (∑ i', s i' ^ 2) + eps) ≤ s i then (1 : ℝ) else 0)
      ≤ ∑ a, ∑ b, (Matrix.of (Ops.orthogonalise k eps
          (Matrix.of.symm (U * Matrix.diagonal s * Matrix.transpose V)))) a b ^ 2 ∧
    ∑ a, ∑ b, (Matrix.of (Ops.orthogonalise k eps
          (Matrix.of.symm (U * Matrix.diagonal s * Matrix.transpose V)))) a b ^ 2
      ≤ {k_hi} ^ 2 * ∑ i, (if s i ≠ 0 then (1 : ℝ) else 0)) ∧
∀ (r : ℕ) (s : Fin r → ℝ) (smax eps tmin : ℝ) (hd_nonnegative_singular_values : ∀ i, 0 ≤ s i)
  (hd_spectral_max : ∀ i, s i ≤ smax), 0 ≤ tmin →
  ∀ i, tmin * (Real.sqrt r * smax + eps) ≤ s i → tmin * (Real.sqrt (∑ i', s i' ^ 2) + eps) ≤ s i
""",
    lean_scaling="""
∀ (N s r fi fo : ℝ), 0 < N →
  Real.sqrt (N ^ r * (N ^ s) ^ 2 / (N ^ fi * N ^ fo))
    = N ^ ({c0_sing} * s + {c0_rank} * r + {c0_fan_in} * fi + {c0_fan_out} * fo)
""",
    rests=(FLAT_SPECTRUM, FLAT_GRADIENT_SPECTRUM, SPECTRUM_SIZED_EPS),
)

DUAL_STEP = Claim(
    name="dual_step",
    conditional_on=("a norm that is the max over independent blocks",),
    credit=True,
    used_by=("dual.Dual.entry (steepest descent in each parameter's derived norm, `param_geometry.ParamNorm`: the "
             "singular values of its unit-norm step, which `spectral_entry_scale` turns into the entry scale)"),
    statement=("A block from R^n (RMS norm) to R^m (RMS norm) has operator norm sqrt(n / m) ||W||_op. Let G = U "
               "diag(s) V^T (U, V orthonormal columns, s >= 0) and D = sqrt(m / n) U V^T. Exact: (a) RMS(D x) <= "
               "RMS(x) for every x, with equality on V's column span, so D has unit RMS→RMS norm; (b) <G, D>_F = "
               "sqrt(m / n) sum_k s_k; (c) every D' with RMS(D' x) <= RMS(x) for all x has <G, D'>_F <= sqrt(m / n) "
               "sum_k s_k: D is the steepest-descent direction at unit norm. Exponent reading: its singular values are "
               "sqrt(m / n); with m = N^fan_out and n = N^fan_in, sing = (fan_out - fan_in) / 2. The vector blocks of "
               "a `ParamNorm` are this formula at r = 1: a unit-RMS column (n = 1), a row against an RMS input (m = "
               "1), a sign (m = n = 1). A norm that is the max over independent blocks (diag "
               "indices, a stack's members, a lookup's columns, whose ℓ1→RMS operator norm is the largest column's "
               "RMS) has its dual step block by block: for blocks of RMS→RMS shapes (m_b, n_b), the blockwise D_b "
               "lies in the max-norm ball, attains sum_b sqrt(m_b / n_b) sum_k s_bk and bounds <G, D'> for every D' "
               "in it. That the engine's norm is such a max is a premise the Lean setting does not model: uses that "
               "overlap (a tied lookup and head) are not independent blocks. About the mathematical step; the "
               "executed `dual.Dual` reaches a matrix block's polar factor by Newton-Schulz "
               "(`spectral_entry_scale`'s band) and normalises vector blocks exactly."),
    terms=((("fan_out", F(1, 2)), ("fan_in", F(-1, 2))),),
    lean_identity="""
(∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (s : Fin r → ℝ)
  (hr_at_least_one_term : 0 < m) (hr_at_least_one_term : 0 < n)
  (hd_singular_value_decomposition : Matrix.transpose U * U = 1)
  (hd_singular_value_decomposition : Matrix.transpose V * V = 1),
  (∀ x : Fin n → ℝ,
    (∑ i, ((Real.sqrt ((m : ℝ) / n) • (U * Matrix.transpose V)).mulVec x i) ^ 2) / m ≤ (∑ j, x j ^ 2) / n) ∧
  (∀ y : Fin r → ℝ,
    (∑ i, ((Real.sqrt ((m : ℝ) / n) • (U * Matrix.transpose V)).mulVec (V.mulVec y) i) ^ 2) / m
      = (∑ j, (V.mulVec y j) ^ 2) / n) ∧
  ∑ i, ∑ j, (U * Matrix.diagonal s * Matrix.transpose V) i j
      * (Real.sqrt ((m : ℝ) / n) • (U * Matrix.transpose V)) i j
    = Real.sqrt ((m : ℝ) / n) * ∑ k, s k ∧
  ∀ (D : Matrix (Fin m) (Fin n) ℝ) (hd_nonnegative_singular_values : ∀ k, 0 ≤ s k)
    (hd_rms_operator_ball : ∀ x : Fin n → ℝ, (∑ i, (D.mulVec x i) ^ 2) / m ≤ (∑ j, x j ^ 2) / n),
    ∑ i, ∑ j, (U * Matrix.diagonal s * Matrix.transpose V) i j * D i j ≤ Real.sqrt ((m : ℝ) / n) * ∑ k, s k) ∧
∀ (B : ℕ) (m n r : Fin B → ℕ) (U : ∀ b, Matrix (Fin (m b)) (Fin (r b)) ℝ) (V : ∀ b, Matrix (Fin (n b)) (Fin (r b)) ℝ)
  (s : ∀ b, Fin (r b) → ℝ),
  ∀ (hr_at_least_one_term : ∀ b, 0 < m b ∧ 0 < n b)
    (hd_singular_value_decomposition : ∀ b, Matrix.transpose (U b) * U b = 1 ∧ Matrix.transpose (V b) * V b = 1),
  (∀ b (x : Fin (n b) → ℝ),
    (∑ i, ((Real.sqrt ((m b : ℝ) / n b) • (U b * Matrix.transpose (V b))).mulVec x i) ^ 2) / m b
      ≤ (∑ j, x j ^ 2) / n b) ∧
  ∑ b, ∑ i, ∑ j, (U b * Matrix.diagonal (s b) * Matrix.transpose (V b)) i j
      * (Real.sqrt ((m b : ℝ) / n b) • (U b * Matrix.transpose (V b))) i j
    = ∑ b, Real.sqrt ((m b : ℝ) / n b) * ∑ k, s b k ∧
  ∀ (D : ∀ b, Matrix (Fin (m b)) (Fin (n b)) ℝ) (hd_nonnegative_singular_values : ∀ b k, 0 ≤ s b k)
    (hd_rms_operator_ball : ∀ b (x : Fin (n b) → ℝ),
      (∑ i, ((D b).mulVec x i) ^ 2) / m b ≤ (∑ j, x j ^ 2) / n b),
    ∑ b, ∑ i, ∑ j, (U b * Matrix.diagonal (s b) * Matrix.transpose (V b)) i j * D b i j
      ≤ ∑ b, Real.sqrt ((m b : ℝ) / n b) * ∑ k, s b k
""",
    lean_scaling="""
∀ (N fo fi : ℝ), 0 < N →
  Real.sqrt (N ^ fo / N ^ fi) = N ^ ({c0_fan_out} * fo + {c0_fan_in} * fi)
""",
)

def _damped_lines(line: str, inner: str) -> str:
    """`max_norm_step` (h) for the lines indexed by ``line`` (rows: "i", columns: "j"), as Lean."""
    norm = f"Real.sqrt (∑ {inner}, X i j ^ 2)"
    sum_norms = f"(∑ {line}, {norm})"
    ball = lambda b: f"∀ {line}, ∑ {inner}, {b} i j ^ 2 ≤ r ^ 2"
    nonzero = f"∑ {inner}, X i j ^ 2 ≠ 0"
    primed = "X i j'" if line == "i" else "X i' j"
    return f"""(∀ (m n : ℕ) (X L : Matrix (Fin m) (Fin n) ℝ) (r eps γ : ℝ)
  (hd_ball_radius : 0 ≤ r) (hf_nonnegative_eps : 0 ≤ eps)
  (hd_linear_oracle : ∀ i j, L i j = r * (X i j / (Real.sqrt (∑ {inner}', {primed} ^ 2) + eps)))
  (hd_damping_gap : γ = eps * (∑ {line}, {norm} / ({norm} + eps)) / {sum_norms}),
  ({ball('L')}) ∧ {_pair('X', 'L')} = (1 - γ) * (r * {sum_norms}) ∧
  (∀ (B : Matrix (Fin m) (Fin n) ℝ) (hd_norm_ball : {ball('B')}), (1 - γ) * ({_pair('X', 'B')}) ≤ {_pair('X', 'L')}) ∧
  γ ≤ eps * ((Finset.univ.filter (fun {line} => {nonzero})).card : ℝ) / {sum_norms} ∧
  ∀ μ : ℝ, 0 < μ → (∀ {line}, ∑ {inner}, X i j ^ 2 = 0 ∨ μ ≤ {norm}) → γ ≤ eps / (μ + eps) ∧
    ∀ (B : Matrix (Fin m) (Fin n) ℝ)
      (hd_norm_ball : {ball('B')}), (1 - eps / (μ + eps)) * ({_pair('X', 'B')}) ≤ {_pair('X', 'L')})"""


MAX_NORM_STEP = Claim(
    name="max_norm_step",
    credit=True,
    used_by=("max_norm.bound (an upper bound on the ratio of two use norms of a parameter: the use governing their "
             "max, `max_norm.governing` along the scaling axes and `max_norm.plan` at the executed sizes), "
             "max_norm.rescaled (the own step rescaled into every use's ball, which `max_norm.step` takes per group), "
             "max_norm.certified (the duality gap of the ADMM solve), unit_ball.UnitBall.lmo with eps (a line use's "
             "damped own step, which `dual.Dual.direction` and `max_norm.step` take: (h))"),
    statement=("On a real m x n matrix (columns of length m, rows of length n): (a) a column's and a row's l2 norm are at "
               "most any c with ||M x|| <= c ||x|| for all x; (b) if every column (row) has norm <= b, ||M x|| <= sqrt(n) "
               "b ||x|| (sqrt(m) b ||x||); (c) if every |M_ij| <= a, every column has norm <= sqrt(m) a; if every row has "
               "norm <= b, every column has norm <= sqrt(m) b; an entry is at most its column's norm (rows: on the "
               "transpose, as are the row versions of (e)'s witnesses). So between scaled operator, largest-line and "
               "largest-entry norms, n_j <= C n_k with C the scales' ratio times 1, the square root of one count (a "
               "line's length or the number of lines) or of the product of both (operator norm against entry: sqrt(mn)). "
               "(d) Restricting to injectively chosen columns (a use's part) does not raise the operator norm, the "
               "largest row norm, column norm or entry, nor does zero-padding a part back. (e) The bounds are "
               "attained, so every `max_norm.bound` case is exact: for b, a > 0, equal columns of norm b (op = sqrt(n) b), the row b e_0^T repeated (op = column = "
               "sqrt(m) b at row norm b), the constant matrix a (column sqrt(m) a, row sqrt(n) a, op sqrt(mn) a) and a "
               "single entry a (entry = column = row = op = a). (f) Weak duality over parts, the bound `certified` "
               "computes: G = sum_k G_k with G_k zero off the columns e_k of use k; d_k with <G_k restricted, Z> <= d_k "
               "for every Z of use-norm n_k <= 1; then <G, X> <= sum_k d_k for every X with every n_k(X restricted) <= 1. "
               "The d_k are, for n_k = a ||.||_op the nuclear norm / a (G_k restricted = U diag(s) V^T: sum s / a, "
               "orthonormal U, V, s >= 0), for a times the largest column (row) norm the sum of the columns' (rows') "
               "norms / a, for the largest entry the sum of |entries|. Not formalised: that `certified`'s multipliers and "
               "residual parts add up to g with each zero off its part (its arithmetic), and that the code's scaled "
               "operator, line and entry values are the n_k of these statements (the definitions). (g) Over any "
               "nonnegative positively homogeneous n_j and any set P of matrices closed under nonnegative scaling (the "
               "plain step: all matrices; the tangent step: a tangent space), with D in P, n_k(D) <= 1, D a (1 - "
               "gamma)-maximiser ((1 - gamma) <G, X> <= <G, D> for every X in P with n_k(X) <= 1), n_j <= C n_k on P, "
               "s = max(1, max_j n_j(D)) (`rescaled`, and the tangent step through `max_norm.within_uses`): D / s is in "
               "P and every n_j(D / s) <= 1, and every X in P and all balls has (1 - gamma) <G, X> / max(1, C) <= "
               "<G, D / s>; if C <= 1, s = 1 and (1 - gamma) <G, X> <= <G, D> there. gamma is the tangent step's "
               "certified gap (`tangent.steepest`: <G, D> >= (1 - gap) ||G + N||_* >= (1 - gap) <G, A> for tangent A in "
               "its ball, `tangent_duality` (i); its zero step below the rounding floor is gamma = 1, the gap it "
               "records). (h) The own step of a line use damped by eps (`UnitBall.lmo`), by rows and by columns, L_i = "
               "r x_i / (N_i + eps) with N_i = |x_i|, is in the ball, has <X, L> = (1 - gamma) r Sum_i N_i exactly "
               "with gamma = eps Sum_i N_i / (N_i + eps) / Sum_i N_i, and is a (1 - gamma)-maximiser over the ball; "
               "gamma <= k eps / Sum_i N_i (k nonzero lines: small where the mass is) and gamma <= eps / (mu + eps), "
               "mu > 0 at most every nonzero line's norm, with the maximiser at that gamma too. The sign's step is "
               "exact (gamma = 0, `tangent_duality` (h)); an operator use's Newton-Schulz step is not covered (its "
               "band, `spectral_entry_scale`). Exponent reading: sqrt(N^size) = N^(size / 2)."),
    terms=((("size", F(1, 2)),),),
    lean_identity=f"""
(∀ (m n : ℕ) (M : Matrix (Fin m) (Fin n) ℝ) (c : ℝ)
  (hd_norm_ball : ∀ x : Fin n → ℝ, ∑ i, (M.mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2),
    (∀ j, ∑ i, M i j ^ 2 ≤ c ^ 2) ∧ ∀ i, ∑ j, M i j ^ 2 ≤ c ^ 2) ∧
(∀ (m n : ℕ) (M : Matrix (Fin m) (Fin n) ℝ) (b : ℝ) (hd_norm_ball : ∀ j, ∑ i, M i j ^ 2 ≤ b ^ 2),
  ∀ x : Fin n → ℝ, ∑ i, (M.mulVec x i) ^ 2 ≤ (Real.sqrt n * b) ^ 2 * ∑ j, x j ^ 2) ∧
(∀ (m n : ℕ) (M : Matrix (Fin m) (Fin n) ℝ) (b : ℝ) (hd_norm_ball : ∀ i, ∑ j, M i j ^ 2 ≤ b ^ 2),
  ∀ x : Fin n → ℝ, ∑ i, (M.mulVec x i) ^ 2 ≤ (Real.sqrt m * b) ^ 2 * ∑ j, x j ^ 2) ∧
(∀ (m n : ℕ) (M : Matrix (Fin m) (Fin n) ℝ) (a : ℝ) (hd_norm_ball : ∀ i j, M i j ^ 2 ≤ a ^ 2),
  ∀ j, ∑ i, M i j ^ 2 ≤ (Real.sqrt m * a) ^ 2) ∧
(∀ (m n : ℕ) (M : Matrix (Fin m) (Fin n) ℝ) (b : ℝ) (hd_norm_ball : ∀ i, ∑ j, M i j ^ 2 ≤ b ^ 2),
  ∀ j, ∑ i, M i j ^ 2 ≤ (Real.sqrt m * b) ^ 2) ∧
(∀ (m n : ℕ) (M : Matrix (Fin m) (Fin n) ℝ) (i : Fin m) (j : Fin n), M i j ^ 2 ≤ ∑ i', M i' j ^ 2) ∧
(∀ (m n w : ℕ) (e : Fin w → Fin n) (hd_column_inclusion : Function.Injective e), ∀ M : Matrix (Fin m) (Fin n) ℝ,
  (∀ (c : ℝ) (hd_norm_ball : ∀ x : Fin n → ℝ, ∑ i, (M.mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2),
    ∀ x : Fin w → ℝ, ∑ i, ((M.submatrix id e).mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2) ∧
  (∀ (b : ℝ) (hd_norm_ball : ∀ i, ∑ j, M i j ^ 2 ≤ b ^ 2), ∀ i, ∑ j, (M.submatrix id e) i j ^ 2 ≤ b ^ 2) ∧
  (∀ (b : ℝ) (hd_norm_ball : ∀ j, ∑ i, M i j ^ 2 ≤ b ^ 2), ∀ j, ∑ i, (M.submatrix id e) i j ^ 2 ≤ b ^ 2) ∧
  (∀ (a : ℝ) (hd_norm_ball : ∀ i j, M i j ^ 2 ≤ a ^ 2), ∀ i j, (M.submatrix id e) i j ^ 2 ≤ a ^ 2) ∧
  (∀ (hd_zero_padding : ∀ i j, j ∉ Set.range e → M i j = 0),
    (∀ (c : ℝ) (hd_norm_ball : ∀ x : Fin w → ℝ, ∑ i, ((M.submatrix id e).mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2),
      ∀ x : Fin n → ℝ, ∑ i, (M.mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2) ∧
    (∀ (b : ℝ) (hd_norm_ball : ∀ i, ∑ j, (M.submatrix id e) i j ^ 2 ≤ b ^ 2), ∀ i, ∑ j, M i j ^ 2 ≤ b ^ 2) ∧
    (∀ (b : ℝ) (hd_norm_ball : ∀ j, ∑ i, (M.submatrix id e) i j ^ 2 ≤ b ^ 2), ∀ j, ∑ i, M i j ^ 2 ≤ b ^ 2) ∧
    (∀ (a : ℝ) (hd_norm_ball : ∀ i j, (M.submatrix id e) i j ^ 2 ≤ a ^ 2), ∀ i j, M i j ^ 2 ≤ a ^ 2))) ∧
(∀ (m n : ℕ) (b : ℝ) (hr_at_least_one_term : 0 < m) (hr_at_least_one_term : 0 < n) (hd_witness_size : 0 < b),
  ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), (∀ j, ∑ i, M i j ^ 2 = b ^ 2) ∧ x ≠ 0 ∧
    ∑ i, (M.mulVec x i) ^ 2 = (Real.sqrt n * b) ^ 2 * ∑ j, x j ^ 2) ∧
(∀ (m n : ℕ) (b : ℝ) (hr_at_least_one_term : 0 < n) (hd_witness_size : 0 < b),
  ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), (∀ i, ∑ j, M i j ^ 2 = b ^ 2) ∧ x ≠ 0 ∧
    ∑ i, (M.mulVec x i) ^ 2 = (Real.sqrt m * b) ^ 2 * ∑ j, x j ^ 2 ∧ ∃ j, ∑ i, M i j ^ 2 = (Real.sqrt m * b) ^ 2) ∧
(∀ (m n : ℕ) (a : ℝ) (hr_at_least_one_term : 0 < m) (hr_at_least_one_term : 0 < n) (hd_witness_size : 0 < a),
  ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), (∀ i j, M i j = a) ∧ x ≠ 0 ∧
    (∀ j, ∑ i, M i j ^ 2 = (Real.sqrt m * a) ^ 2) ∧ (∀ i, ∑ j, M i j ^ 2 = (Real.sqrt n * a) ^ 2) ∧
    ∑ i, (M.mulVec x i) ^ 2 = (Real.sqrt ((m : ℝ) * n) * a) ^ 2 * ∑ j, x j ^ 2) ∧
(∀ (m n : ℕ) (i : Fin m) (j : Fin n) (a : ℝ) (hd_witness_size : 0 < a),
  ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), M i j = a ∧ (∀ i' j', M i' j' ^ 2 ≤ a ^ 2) ∧
    ∑ i', M i' j ^ 2 = a ^ 2 ∧ ∑ j', M i j' ^ 2 = a ^ 2 ∧ x ≠ 0 ∧
    ∑ i', (M.mulVec x i') ^ 2 = a ^ 2 * ∑ j', x j' ^ 2) ∧
(∀ (K m n : ℕ) (w : Fin K → ℕ) (e : ∀ k, Fin (w k) → Fin n) (hd_column_inclusion : ∀ k, Function.Injective (e k)),
  ∀ (G : Fin K → Matrix (Fin m) (Fin n) ℝ) (nrm : ∀ k, Matrix (Fin m) (Fin (w k)) ℝ → ℝ) (d : Fin K → ℝ)
    (X : Matrix (Fin m) (Fin n) ℝ)
  (hd_zero_padding : ∀ k i j, j ∉ Set.range (e k) → G k i j = 0)
  (hd_dual_bound : ∀ k (Z : Matrix (Fin m) (Fin (w k)) ℝ), nrm k Z ≤ 1 → {_pair('(G k).submatrix id (e k)', 'Z')} ≤ d k)
  (hd_norm_ball : ∀ k, nrm k (X.submatrix id (e k)) ≤ 1),
  ∑ i, ∑ j, (∑ k, G k i j) * X i j ≤ ∑ k, d k) ∧
(∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (s : Fin r → ℝ) (a : ℝ)
    (D : Matrix (Fin m) (Fin n) ℝ)
  (hd_norm_scale : 0 < a) (hd_singular_value_decomposition : Matrix.transpose U * U = 1)
  (hd_singular_value_decomposition : Matrix.transpose V * V = 1) (hd_nonnegative_singular_values : ∀ k, 0 ≤ s k)
  (hd_norm_ball : ∀ x : Fin n → ℝ, a ^ 2 * ∑ i, (D.mulVec x i) ^ 2 ≤ ∑ j, x j ^ 2),
  {_pair('U * Matrix.diagonal s * Matrix.transpose V', 'D')} ≤ (∑ k, s k) / a) ∧
(∀ (m n : ℕ) (H D : Matrix (Fin m) (Fin n) ℝ) (a : ℝ) (hd_norm_scale : 0 < a)
  (hd_norm_ball : ∀ j, a ^ 2 * ∑ i, D i j ^ 2 ≤ 1),
  {_pair('H', 'D')} ≤ (∑ j, Real.sqrt (∑ i, H i j ^ 2)) / a) ∧
(∀ (m n : ℕ) (H D : Matrix (Fin m) (Fin n) ℝ) (a : ℝ) (hd_norm_scale : 0 < a)
  (hd_norm_ball : ∀ i, a ^ 2 * ∑ j, D i j ^ 2 ≤ 1),
  {_pair('H', 'D')} ≤ (∑ i, Real.sqrt (∑ j, H i j ^ 2)) / a) ∧
(∀ (m n : ℕ) (H D : Matrix (Fin m) (Fin n) ℝ) (hd_norm_ball : ∀ i j, |D i j| ≤ 1),
  {_pair('H', 'D')} ≤ ∑ i, ∑ j, |H i j|) ∧
(∀ (K m n : ℕ) (nrm : Fin K → Matrix (Fin m) (Fin n) ℝ → ℝ) (k : Fin K) (C γ : ℝ)
    (G D : Matrix (Fin m) (Fin n) ℝ) (P : Matrix (Fin m) (Fin n) ℝ → Prop)
  (hd_feasible_cone : ∀ (t : ℝ) X, P X → 0 ≤ t → P (t • X))
  (hd_use_norm : ∀ j (t : ℝ) X, 0 ≤ t → nrm j (t • X) = t * nrm j X)
  (hd_use_norm : ∀ j X, 0 ≤ nrm j X) (hd_feasible_cone : P D) (hd_norm_ball : nrm k D ≤ 1),
  (∀ X, P X → nrm k X ≤ 1 → (1 - γ) * ({_pair('G', 'X')}) ≤ {_pair('G', 'D')}) →
  ∀ (hf_use_norm_bound : ∀ j X, P X → nrm j X ≤ C * nrm k X),
  ∀ s, ∀ (hd_ball_rescaling : s = max 1 (Finset.univ.sup' ⟨k, Finset.mem_univ k⟩ fun j => nrm j D)),
    P (s⁻¹ • D) ∧ (∀ j, nrm j (s⁻¹ • D) ≤ 1) ∧
    (∀ X, ∀ (hd_feasible_cone : P X) (hd_norm_ball : ∀ j, nrm j X ≤ 1),
      (1 - γ) * ({_pair('G', 'X')}) / max 1 C ≤ {_pair('G', 's⁻¹ • D')}) ∧
    (∀ (hf_governing_use : C ≤ 1), s = 1 ∧ (∀ j, nrm j D ≤ 1) ∧
      ∀ X, ∀ (hd_feasible_cone : P X) (hd_norm_ball : ∀ j, nrm j X ≤ 1),
        (1 - γ) * ({_pair('G', 'X')}) ≤ {_pair('G', 'D')})) ∧
{_damped_lines('i', 'j')} ∧
{_damped_lines('j', 'i')}
""",
    lean_scaling="""
∀ (N s : ℝ), 0 < N → Real.sqrt (N ^ s) = N ^ ({c0_size} * s)
""",
)

# The unit balls of `unit_ball.UnitBall` with the executed LMO (`unit_ball.UnitBall.lmo`): the radius-r ball's
# hypothesis on a matrix A, and what an LMO value L of X (a free variable of the statement) is: its Lean tail from the
# premise "A in the ball" (the free variables G, A, X, r) to the certificate <G, A> <= <X, L>.
_BALL_ROWS = "∀ i, ∑ j, A i j ^ 2 ≤ r ^ 2"
_BALL_COLUMNS = "∀ j, ∑ i, A i j ^ 2 ≤ r ^ 2"
_BALL_ENTRIES = "∀ i j, |A i j| ≤ r"
_BALL_SPECTRAL = "∀ x : Fin n → ℝ, ∑ i, (A.mulVec x i) ^ 2 ≤ r ^ 2 * ∑ j, x j ^ 2"
_LMO_ROWS = "∀ i j, L i j = r * (X i j / Real.sqrt (∑ j', X i j' ^ 2))"
_LMO_COLUMNS = "∀ i j, L i j = r * (X i j / Real.sqrt (∑ i', X i' j ^ 2))"
_LMO_ENTRIES = "∀ i j, L i j = r * ((SignType.sign (X i j) : SignType) : ℝ)"


def _lmo_certificate(ball: str, lmo: str) -> str:
    """<G, A> <= <X, L> for A in the ball with <N, A> = 0, X = G + N and L the LMO of X, as Lean."""
    if lmo == "spectral":
        tail = ("∀ (q : ℕ) (U : Matrix (Fin m) (Fin q) ℝ) (V : Matrix (Fin n) (Fin q) ℝ) (s : Fin q → ℝ)\n"
                "    (hd_singular_value_decomposition : Matrix.transpose U * U = 1)\n"
                "    (hd_singular_value_decomposition : Matrix.transpose V * V = 1)\n"
                "    (hd_nonnegative_singular_values : ∀ k, 0 ≤ s k)\n"
                "    (hd_singular_value_decomposition : X = U * Matrix.diagonal s * Matrix.transpose V),\n"
                f"    {_pair('G', 'A')} ≤ {_pair('X', 'r • (U * Matrix.transpose V)')}")
    else:
        tail = (f"∀ (L : Matrix (Fin m) (Fin n) ℝ) (hd_linear_oracle : {lmo}),\n"
                f"    {_pair('G', 'A')} ≤ {_pair('X', 'L')}")
    return ("(∀ (m n : ℕ) (A G N X : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hd_ball_radius : 0 ≤ r)\n"
            f"  (hd_normal_shift : X = G + N) (hd_normal_pairing : {_pair('N', 'A')} = 0)\n"
            f"  (hd_norm_ball : {ball}), {tail})")


TANGENT_DUALITY = Claim(
    name="tangent_duality",
    used_by=("tangent.steepest (the step made tangent, to float64 rounding, by `tangent.normal`'s projection, and its "
             "certified gap), executed by `torch_optim.EngineOptimizer` for step='tangent'"),
    statement=("Steepest descent over a constraint's tangent space: max <G, A>_F over tangent A with ||A|| <= 1. "
               "Exact: (a) Stiefel (tall W, tangent W^T A + A^T W = 0): <W S, A> = 0 for every symmetric S; (b) if S "
               "is symmetric and W^T W S + S W^T W = W^T A + A^T W, then A - W S is tangent; (c), (d): the same for a "
               "per-row sphere (tangent <w_i, a_i> = 0 for each row; normal diag(c) W; projection a_i - (<w_i, a_i> / "
               "|w_i|^2) w_i); (e) the normals `tangent.normal` reaches through a transpose or a flattening: wide "
               "Stiefel (tangent W A^T + A W^T = 0) S W, a per-column sphere W diag(c), the Frobenius sphere (tangent "
               "<W, A> = 0) c W, all orthogonal to tangent A, and the Frobenius projection A - (<W, A> / |W|^2) W is "
               "tangent (wide Stiefel's and the per-column projections are (b), (d) for W^T, A^T). (f) The solve "
               "`tangent.normal` executes: for V orthonormal, W^T W = V diag(d) V^T and every d_i + d_j != 0 (full "
               "column rank, which the execution checks), S = V ((V^T M V)_ij / (d_i + d_j)) V^T, M = W^T A + A^T W, "
               "is symmetric, the unique solution of W^T W S + S W^T W = M, and A - W S is tangent (exact "
               "arithmetic; the float64 execution is tangent to rounding, amplified by cond(W^T W)). The unit balls "
               "{||A|| <= r} of `unit_ball.UnitBall`, r = rows^a cols^b >= 0 (rows: every row's l2 norm; columns; "
               "entries; spectral: the operator norm), their dual values and LMOs: (g) <X, B> <= r Sum_i |x_i| when "
               "every row of B has norm <= r, the same for columns, <X, B> <= r Sum |X_ij| when every |B_ij| <= r; "
               "(h) the executed LMOs attain them, inside the ball: L = r x_i / |x_i| row by row (0 for a zero row, "
               "as the code's division by 1), by column, r sign(X), and for X = U diag(s) V^T (orthonormal U, V, "
               "s >= 0) L = r U V^T, with <X, L> = r Sum |x_i| (resp. Sum |X_ij|, Sum s) and <X, D> <= r Sum s for "
               "every D of operator norm <= r (`dual_step` (c) is r = sqrt(m / n)). So ||X||_* = <X, L> "
               "is the dual norm, whose formula `tangent.steepest` computes (`UnitBall.dual`; the executed spectral "
               "LMO drops singular values below `unit_ball.RANK_TOLERANCE` of the top, so <X, L> can fall short of "
               "it), and (i), the certificate: for A in the ball, N with <N, A> = 0 (every normal of (a), (c), (e) "
               "at a tangent A), X = G + N and L the LMO of X, <G, A> <= <X, L>; so ||X||_* - <G, A> bounds the "
               "step's suboptimality for every such X and every tangent A in the ball. About the mathematical step; "
               "the execution is in float64."),
    terms=(),
    lean_identity=f"""
(∀ (m n : ℕ) (W A : Matrix (Fin m) (Fin n) ℝ) (S : Matrix (Fin n) (Fin n) ℝ)
  (hd_symmetric_multiplier : Matrix.transpose S = S)
  (hd_tangent_space : Matrix.transpose W * A + Matrix.transpose A * W = 0), {_pair('W * S', 'A')} = 0) ∧
(∀ (m n : ℕ) (W A : Matrix (Fin m) (Fin n) ℝ) (S : Matrix (Fin n) (Fin n) ℝ)
  (hd_symmetric_multiplier : Matrix.transpose S = S)
  (hd_sylvester_solution : Matrix.transpose W * W * S + S * (Matrix.transpose W * W)
    = Matrix.transpose W * A + Matrix.transpose A * W),
  Matrix.transpose W * (A - W * S) + Matrix.transpose (A - W * S) * W = 0) ∧
(∀ (m n : ℕ) (W A : Matrix (Fin m) (Fin n) ℝ) (c : Fin m → ℝ)
  (hd_tangent_space : ∀ i, ∑ j, W i j * A i j = 0), {_pair('Matrix.diagonal c * W', 'A')} = 0) ∧
(∀ (m n : ℕ) (W A : Matrix (Fin m) (Fin n) ℝ) (hf_tangent_nondegenerate : ∀ i, ∑ j, W i j ^ 2 ≠ 0),
  ∀ i, ∑ j, W i j * (A i j - (∑ j', W i j' * A i j') / (∑ j', W i j' ^ 2) * W i j) = 0) ∧
(∀ (m n : ℕ) (W A : Matrix (Fin m) (Fin n) ℝ) (S : Matrix (Fin m) (Fin m) ℝ)
  (hd_symmetric_multiplier : Matrix.transpose S = S)
  (hd_tangent_space : W * Matrix.transpose A + A * Matrix.transpose W = 0), {_pair('S * W', 'A')} = 0) ∧
(∀ (m n : ℕ) (W A : Matrix (Fin m) (Fin n) ℝ) (c : Fin n → ℝ)
  (hd_tangent_space : ∀ j, ∑ i, W i j * A i j = 0), {_pair('W * Matrix.diagonal c', 'A')} = 0) ∧
(∀ (m n : ℕ) (W A : Matrix (Fin m) (Fin n) ℝ) (c : ℝ)
  (hd_tangent_space : {_pair('W', 'A')} = 0), {_pair('c • W', 'A')} = 0) ∧
(∀ (m n : ℕ) (W A : Matrix (Fin m) (Fin n) ℝ) (hf_tangent_nondegenerate : ∑ i, ∑ j, W i j ^ 2 ≠ 0),
  ∑ i, ∑ j, W i j * (A i j - (∑ i', ∑ j', W i' j' * A i' j') / (∑ i', ∑ j', W i' j' ^ 2) * W i j) = 0) ∧
(∀ (m n : ℕ) (W A : Matrix (Fin m) (Fin n) ℝ) (V : Matrix (Fin n) (Fin n) ℝ) (d : Fin n → ℝ)
    (S : Matrix (Fin n) (Fin n) ℝ)
  (hd_gram_eigendecomposition : Matrix.transpose V * V = 1)
  (hd_gram_eigendecomposition : Matrix.transpose W * W = V * Matrix.diagonal d * Matrix.transpose V)
  (hf_tangent_nondegenerate : ∀ i j, d i + d j ≠ 0)
  (hd_sylvester_solution : S = V * Matrix.of (fun i j => (Matrix.transpose V
    * (Matrix.transpose W * A + Matrix.transpose A * W) * V) i j
    / (d i + d j)) * Matrix.transpose V),
  Matrix.transpose S = S ∧
  Matrix.transpose W * W * S + S * (Matrix.transpose W * W) = Matrix.transpose W * A + Matrix.transpose A * W ∧
  Matrix.transpose W * (A - W * S) + Matrix.transpose (A - W * S) * W = 0 ∧
  ∀ S' : Matrix (Fin n) (Fin n) ℝ,
    ∀ (hd_sylvester_solution : Matrix.transpose W * W * S' + S'
      * (Matrix.transpose W * W) = Matrix.transpose W * A + Matrix.transpose A * W),
    S' = S) ∧
(∀ (m n : ℕ) (X B : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hd_ball_radius : 0 ≤ r)
  (hd_norm_ball : ∀ i, ∑ j, B i j ^ 2 ≤ r ^ 2),
  {_pair('X', 'B')} ≤ r * ∑ i, Real.sqrt (∑ j, X i j ^ 2)) ∧
(∀ (m n : ℕ) (X B : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hd_ball_radius : 0 ≤ r)
  (hd_norm_ball : ∀ j, ∑ i, B i j ^ 2 ≤ r ^ 2),
  {_pair('X', 'B')} ≤ r * ∑ j, Real.sqrt (∑ i, X i j ^ 2)) ∧
(∀ (m n : ℕ) (X B : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hd_norm_ball : ∀ i j, |B i j| ≤ r),
  {_pair('X', 'B')} ≤ r * ∑ i, ∑ j, |X i j|) ∧
(∀ (m n : ℕ) (X L : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hd_linear_oracle : {_LMO_ROWS}),
  {_pair('X', 'L')} = r * ∑ i, Real.sqrt (∑ j, X i j ^ 2) ∧ ∀ i, ∑ j, L i j ^ 2 ≤ r ^ 2) ∧
(∀ (m n : ℕ) (X L : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hd_linear_oracle : {_LMO_COLUMNS}),
  {_pair('X', 'L')} = r * ∑ j, Real.sqrt (∑ i, X i j ^ 2) ∧ ∀ j, ∑ i, L i j ^ 2 ≤ r ^ 2) ∧
(∀ (m n : ℕ) (X L : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hd_ball_radius : 0 ≤ r) (hd_linear_oracle : {_LMO_ENTRIES}),
  {_pair('X', 'L')} = r * ∑ i, ∑ j, |X i j| ∧ ∀ i j, |L i j| ≤ r) ∧
(∀ (m n q : ℕ) (U : Matrix (Fin m) (Fin q) ℝ) (V : Matrix (Fin n) (Fin q) ℝ) (s : Fin q → ℝ) (r : ℝ)
  (hd_ball_radius : 0 ≤ r)
  (hd_singular_value_decomposition : Matrix.transpose U * U = 1)
  (hd_singular_value_decomposition : Matrix.transpose V * V = 1) (hd_nonnegative_singular_values : ∀ k, 0 ≤ s k),
  {_pair('U * Matrix.diagonal s * Matrix.transpose V', 'r • (U * Matrix.transpose V)')} = r * ∑ k, s k ∧
  (∀ x : Fin n → ℝ, ∑ i, ((r • (U * Matrix.transpose V)).mulVec x i) ^ 2 ≤ r ^ 2 * ∑ j, x j ^ 2) ∧
  ∀ D : Matrix (Fin m) (Fin n) ℝ, ∀ (hd_norm_ball : ∀ x : Fin n → ℝ, ∑ i, (D.mulVec x i) ^ 2 ≤ r ^ 2 * ∑ j, x j ^ 2),
    {_pair('U * Matrix.diagonal s * Matrix.transpose V', 'D')} ≤ r * ∑ k, s k) ∧
{_lmo_certificate(_BALL_ROWS, _LMO_ROWS)} ∧
{_lmo_certificate(_BALL_COLUMNS, _LMO_COLUMNS)} ∧
{_lmo_certificate(_BALL_ENTRIES, _LMO_ENTRIES)} ∧
{_lmo_certificate(_BALL_SPECTRAL, "spectral")}
""",
)

FLAT_SINGULAR_VALUE = Claim(
    name="flat_singular_value",
    used_by=("calculus._singular (full-rank block: ||G||_F spread over r = min(b_in, b_out) comparable singular "
             "values), calculus.Orthogonal.entry (linear branch: the values of G / ||G||_F)"),
    statement=("If G = U diag(s, ..., s) V^T with r orthonormal columns in U and V (all r singular values "
               "equal, the 'comparable singular values' assumption), then s = ||G||_F / sqrt(r) (exact; "
               "this is `spectral_entry_scale` read the other way). Exponent: sing = frob - rank/2. The "
               "equal-singular-value hypothesis is an assumption of the rule: the identity says nothing "
               "about a general spectrum. About the mathematical matrix, not an executable op."),
    terms=((("frob", F(1)), ("rank", F(-1, 2))),),
    lean_identity="""
∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (s : ℝ)
  (hr_at_least_one_term : 0 < r) (hd_singular_value_decomposition : Matrix.transpose U * U = 1)
  (hd_singular_value_decomposition : Matrix.transpose V * V = 1),
  Real.sqrt ((∑ i, ∑ j, (U * Matrix.diagonal (fun _ : Fin r => s) * Matrix.transpose V) i j ^ 2) / r) = |s|
""",
    lean_scaling="""
∀ (N Fr r : ℝ), 0 < N →
  Real.sqrt ((N ^ Fr) ^ 2 / N ^ r) = N ^ ({c0_frob} * Fr + {c0_rank} * r)
""",
    rests=(FLAT_GRADIENT_SPECTRUM, SPECTRUM_SIZED_EPS),
)

# ------------------------------------------------------------------------------------------------ Kronecker

GRAM_EIGENVALUE = Claim(
    name="gram_eigenvalue",
    credit=True,
    used_by="calculus.Kronecker._lam, calculus.Kronecker.eps (Shampoo's L = G G^T, R = G^T G have eigenvalues sigma^2)",
    statement=("For G = U diag(sigma) V^T with orthonormal columns in U and V, the Gram matrices act as "
               "(G G^T) U = U diag(sigma^2) and (G^T G) V = V diag(sigma^2) (exact): on the range of G the "
               "eigenvalue of L = G G^T and of R = G^T G is the squared singular value. For a rank-one G = a b^T "
               "the only singular value is ||G||_F = |a||b| (`kronecker_rank_one`). Exponent: eigenvalue = "
               "2 * singular value. About mathematical matrices, not an executable op."),
    terms=((("sing", F(2)),),),
    lean_identity="""
∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
  (hd_singular_value_decomposition : Matrix.transpose U * U = 1)
  (hd_singular_value_decomposition : Matrix.transpose V * V = 1),
  ((U * Matrix.diagonal σ * Matrix.transpose V) * Matrix.transpose (U * Matrix.diagonal σ * Matrix.transpose V) * U
      = U * Matrix.diagonal (fun k => σ k ^ 2)) ∧
  (Matrix.transpose (U * Matrix.diagonal σ * Matrix.transpose V) * (U * Matrix.diagonal σ * Matrix.transpose V) * V
      = V * Matrix.diagonal (fun k => σ k ^ 2))
""",
    lean_scaling="""
∀ (N s : ℝ), 0 < N → (N ^ s) ^ 2 = N ^ ({c0_sing} * s)
""",
    rests=(EIGENBASIS_DIAGONAL_GRADIENT,),
)

KRONECKER_RANK_ONE = Claim(
    name="kronecker_rank_one",
    conditional_on=("rank-one Kronecker statistics (one example per step)",),
    used_by="calculus.Kronecker.entry (rank one: Q(G) = lambda^-(e_left + e_right) G, lambda = ||G||_F^2)",
    statement=("For a rank-one G = a b^T (a, b nonzero) with lambda = ||G||_F^2 = sum_ij G_ij^2, and ANY functions f, "
               "h of the eigenvalues (the matrix function is Mathlib's continuous functional calculus `cfc` of the "
               "symmetric matrices L = G G^T and R = G^T G, equal to the spectral function on the spectrum {0, "
               "lambda}): f(L) G h(R) = f(lambda) h(lambda) G (exact; f(0), h(0) drop out because G lives on the "
               "eigenvalue-lambda eigenspaces). With f(x) = (x + eps)^-e_left, h(x) = (x + eps)^-e_right (Shampoo's "
               "damped inverse roots, eps >= 0, executed as `calculus.Kronecker.inverse_root`) this gives Q(G) = "
               "(lambda + eps)^-(e_left + e_right) G. Entry exponent (eps = 0): entry - e lambda with e = e_left + "
               "e_right and lambda's exponent as in `gram_eigenvalue` read for the singular value ||G||_F (the rule "
               "passes lam_power = e * lambda's exponent). Matrix powers are Mathlib's `cfc`, a mathematical "
               "transform, not an executable op. The executed Shampoo accumulates L, R as EMAs of G G^T over steps "
               "(using the group's beta2), which is rank one only for one example / step: that the statistics are rank "
               "one is the rule's assumption (Qiu et al.), the identity is about L = G G^T itself."),
    terms=((("entry", F(1)), ("lam_power", F(-1))),),
    lean_identity="""
∀ (m n : ℕ) (a : Fin m → ℝ) (b : Fin n → ℝ)
  (hp_rank_one_kronecker_statistics_one_example_per_step_ : a ≠ 0)
  (hp_rank_one_kronecker_statistics_one_example_per_step_ : b ≠ 0),
  ∀ (G : Matrix (Fin m) (Fin n) ℝ) (lam : ℝ)
    (hp_rank_one_kronecker_statistics_one_example_per_step_ : G = Matrix.vecMulVec a b)
    (hd_squared_frobenius : lam = ∑ i, ∑ j, G i j ^ 2),
    (∀ f h : ℝ → ℝ,
      cfc f (G * Matrix.transpose G) * G * cfc h (Matrix.transpose G * G) = (f lam * h lam) • G) ∧
    (∀ (ε eL eR : ℝ) (hf_nonnegative_eps : 0 ≤ ε),
      cfc (fun x => (x + ε) ^ (-eL)) (G * Matrix.transpose G) * G
          * cfc (fun x => (x + ε) ^ (-eR)) (Matrix.transpose G * G)
        = (lam + ε) ^ (-(eL + eR)) • G)
""",
    lean_scaling="""
∀ (N g ℓ e : ℝ), 0 < N →
  N ^ g * (N ^ ℓ) ^ (-e) = N ^ ({c0_entry} * g + {c0_lam_power} * (e * ℓ))
""",
)

KRONECKER_SINGULAR_MAP = Claim(
    name="kronecker_singular_map",
    credit=True,
    used_by="calculus.Kronecker.entry (full rank: Q maps every singular value s to s^(1 - 2e), e = e_left + e_right)",
    statement=("For G = U diag(sigma) V^T with orthonormal columns in U and V and all sigma_k > 0, define the "
               "matrix powers on the range of L = G G^T = U diag(sigma^2) U^T and R = G^T G spectrally: "
               "L^-e_left := U diag((sigma^2)^-e_left) U^T (likewise R). Then L^-e_left G R^-e_right = "
               "U diag(sigma^(1 - 2 e_left - 2 e_right)) V^T (exact): Q maps singular value s to "
               "s^(1-2e). (For rank one this agrees with `kronecker_rank_one` at eps = 0; the spectral "
               "definition here is a definition, not Mathlib's cfc, and damping eps is not included.) "
               "Exponent: s - e * lambda with lambda = 2 s (`gram_eigenvalue`); the rule passes "
               "lam_power = e * lambda's exponent. About mathematical matrices, not an executable op."),
    terms=((("sing", F(1)), ("lam_power", F(-1))),),
    lean_identity="""
∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ) (eL eR : ℝ)
  (hd_singular_value_decomposition : Matrix.transpose U * U = 1)
  (hd_singular_value_decomposition : Matrix.transpose V * V = 1), (∀ k, 0 < σ k) →
  (U * Matrix.diagonal (fun k => (σ k ^ 2) ^ (-eL)) * Matrix.transpose U)
      * (U * Matrix.diagonal σ * Matrix.transpose V)
      * (V * Matrix.diagonal (fun k => (σ k ^ 2) ^ (-eR)) * Matrix.transpose V)
    = U * Matrix.diagonal (fun k => σ k ^ (1 - 2 * eL - 2 * eR)) * Matrix.transpose V
""",
    lean_scaling="""
∀ (N s ℓ e : ℝ), 0 < N →
  N ^ s * (N ^ ℓ) ^ (-e) = N ^ ({c0_sing} * s + {c0_lam_power} * (e * ℓ))
""",
    rests=(EIGENBASIS_DIAGONAL_GRADIENT,),
)

# ------------------------------------------------------------------------------------------------ Elementwise

ADAM_STEP_BOUND = Claim(
    name="adam_step_bound",
    credit=True,
    used_by=("calculus.Elementwise.entry (the damped Adam family, any second-moment estimator: entries O(1), exponent 0) "
             "and calculus.Elementwise.also_reads (the step a wrapper scales without reading its entry)"),
    statement=("The executed Adam step u_t = (m_t / (1 - b1^t)) / (sqrt(v_t / (1 - b2^t)) + eps) with zero-initialised "
               "EMAs m_t = b1 m + (1 - b1) g, v_t = b2 v + (1 - b2) g^2 (0 <= b1 < 1, 0 <= b2 < 1, 0 < b2 or b1 = 0, eps >= 0) "
               "(the executed step at eps = 0 is 0 / 0 = nan where a slot's state is zero, Lean's total division 0) "
               "satisfies, for t = n + 1 updates, |u_t| <= (1 - b1)/(1 - b1^t) * sqrt((1 - b2^t)/(1 - b2)) * "
               "sum_{k<t} (b1/sqrt(b2))^k, a number depending on (b1, b2, t) only, not on the gradients "
               "(equality 1 at t = 1; tends to (1 - b1)/sqrt(1 - b2) / (1 - b1/sqrt b2) as t grows if "
               "b1 < sqrt(b2)). So the entry is O(1) whatever the gradient's scale, and it is homogeneous of "
               "degree 0: scaling every gradient by c = N^gamma and eps by c leaves the step unchanged "
               "(scaling reading, entry exponent 0). The bound is an upper bound: it shows the entries are "
               "at most O(1), not that they are of order 1 (a sign-like gradient makes them order 1; the "
               "coherence of Adam's update is a separate matter, see the update-coherence item). It is about "
               "the per-entry recursion; Adafactor's factored second moment is not covered by the bound "
               "(only by the degree-0 homogeneity of the damped ratio). "
               "Round 3, explicit constants and the two-sided regime: (a) if b1^2 < b2 the bound is at most its "
               "t -> infinity value (1 - b1) / ((1 - b1/sqrt(b2)) sqrt(1 - b2)) for EVERY t (about 31.8 at "
               "(0.9, 0.999)); (b) a constant gradient g gives u_t = g / (|g| + eps) exactly at every step (|u| = 1 "
               "at eps = 0: the O(1) reading is attained); (c) gradients of one sign with 0 < g_min <= g_t <= g_max "
               "for all steps give g_min / (g_max + eps) <= u_t <= g_max / (g_min + eps), so 1 / (2K) <= u_t <= K when "
               "g_max and eps are at most K g_min (`attained step magnitude`). So the entry exponent 0 is two-sided "
               "for a persistent gradient sign with bounded magnitude ratio. Not covered: zero-mean sign-flipping "
               "gradients, where the bias-corrected first moment averages over ~1/(1 - b1) steps and the step is about "
               "sqrt((1 - b1)/(1 + b1)) for i.i.d. noise (a heuristic, not a Lean statement): O(1) for fixed b1, "
               "but not if the duration rules scale 1 - b1 with the axes."),
    terms=((("grad", F(0)),),),
    betas=ADAM_BOUND_BETAS,
    lean_identity=f"""
(∀ (b1 b2 ε : ℝ) {_beta_hypotheses(ADAM_BETAS)} (hf_nonnegative_eps : 0 ≤ ε),
  ∀ (g m v : ℕ → ℝ) {_adam_moments('g', 'm', 'v')},
    ∀ n : ℕ,
      ⟪|m (n + 1) / (1 - b1 ^ (n + 1))| / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε)⟫
        ≤ (1 - b1) / (1 - b1 ^ (n + 1)) * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2))
            * ∑ k ∈ Finset.range (n + 1), (b1 / Real.sqrt b2) ^ k) ∧
(∀ (b1 b2 : ℝ) (hf_optimizer_betas : 0 ≤ b1), 0 < b2 → ∀ (hf_optimizer_betas : b2 < 1), b1 ^ 2 < b2 → ∀ n : ℕ,
  (1 - b1) / (1 - b1 ^ (n + 1)) * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2))
      * ∑ k ∈ Finset.range (n + 1), (b1 / Real.sqrt b2) ^ k
    ≤ (1 - b1) / ((1 - b1 / Real.sqrt b2) * Real.sqrt (1 - b2))) ∧
(∀ (b1 b2 ε : ℝ) {_beta_hypotheses(ADAM_BETAS)},
  ∀ (g : ℝ) (m v : ℕ → ℝ) {_adam_moments('(fun _ => g)', 'm', 'v')},
    ∀ n : ℕ, m (n + 1) / (1 - b1 ^ (n + 1)) / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε) = g / (|g| + ε)) ∧
∀ (K : ℝ) (hp_attained_step_magnitude : 0 < K) (b1 b2 ε : ℝ) {_beta_hypotheses(ADAM_BETAS)}
  (hf_nonnegative_eps : 0 ≤ ε), ∀ (g m v : ℕ → ℝ) {_adam_moments('g', 'm', 'v')},
    ∀ (gmin gmax : ℝ) (hp_attained_step_magnitude : 0 < gmin) (hp_attained_step_magnitude : gmax ≤ K * gmin)
      (hp_attained_step_magnitude : ε ≤ K * gmin), (∀ t, gmin ≤ g t ∧ g t ≤ gmax) → ∀ n : ℕ,
      1 / (2 * K) ≤ ⟪m (n + 1) / (1 - b1 ^ (n + 1)) / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε)⟫ ∧
        ⟪m (n + 1) / (1 - b1 ^ (n + 1)) / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε)⟫ ≤ K
""",
    lean_scaling=f"""
∀ (b1 b2 ε : ℝ), {ADAM_BETAS} →
  ∀ (N γ : ℝ) (hd_positive_rescaling : 0 < N),
    ∀ (g m v m' v' : ℕ → ℝ) {_adam_moments('g', 'm', 'v')}
      {_adam_moments('(fun t => N ^ γ * g t)', "m'", "v'")},
      ∀ n : ℕ,
        (m' (n + 1) / (1 - b1 ^ (n + 1))) / (Real.sqrt (v' (n + 1) / (1 - b2 ^ (n + 1))) + N ^ γ * ε)
          = N ^ ({{c0_grad}} * γ)
              * ((m (n + 1) / (1 - b1 ^ (n + 1))) / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε))
""",
    rests=(ATTAINED_STEP_MAGNITUDE,),
)

SHAMPOO_STEP_BOUND = Claim(
    name="shampoo_step_bound",
    credit=True,
    conditional_on=("gradients diagonal in a common basis (the only slice proved; the general-matrix bound is checked "
                    "on the executed step, tests/test_claims_calculus.py, and open in Lean: docs/todo.md)",),
    used_by="calculus.Kronecker.also_reads (Shampoo's beta domain: the step's moments are Adam's)",
    statement=("The executed Shampoo step with fresh roots (`Kronecker.execute`, `every` = 1) is "
               "(L^ + eps I)^-e_left M^ (R^ + eps I)^-e_right with L^, R^ the bias-corrected EMAs (beta2) of G G^T and "
               "G^T G and M^ the bias-corrected momentum (beta1). For gradients diagonal in a common basis and "
               "e_left + e_right = 1/2 each entry is m^ / sqrt(v^ + eps): Adam with eps inside the root, so "
               "|step| <= B, `adam_step_bound`'s constant (0 <= b1 < 1, 0 <= b2 < 1, 0 < b2 or b1 = 0, eps >= 0). For "
               "general matrices the operator norm of the step is at most B on every executed sequence tried (eps above "
               "the statistics' roundoff, `DAMPING_ABOVE_ROUNDOFF`; tight at step 1), not proved. Other exponents: "
               "the domain is necessary (the unbounded witness below holds for any e_left + e_right > 0) and no "
               "gradient-scale-free bound exists (the step scales as gradient^(1 - 2 (e_left + e_right))). Outside the domain the step is unbounded: at b2 = 0 < b1, "
               "L^ holds only the current gradient while M^ holds older directions, which meet eps^-(e_left + "
               "e_right) (gradients diag(1, 0) then diag(0, 1) at eps 1e-8 give a step of ~5e3). Roots "
               "whose statistics have drifted from the gradients they multiply (`every` > 1) leave it unbounded "
               "(`EIGENBASIS_DIAGONAL_GRADIENT`). Lean reads x / 0 as 0 (torch: nan at eps = 0)."),
    terms=(),
    betas=ADAM_BOUND_BETAS,
    lean_identity=f"""
∀ (b1 b2 ε : ℝ), {ADAM_BETAS} → ∀ (hf_nonnegative_eps : 0 ≤ ε),
  ∀ (g m v : ℕ → ℝ) {_adam_moments('g', 'm', 'v')},
    ∀ n : ℕ,
      |m (n + 1) / (1 - b1 ^ (n + 1))| / Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1)) + ε)
        ≤ (1 - b1) / (1 - b1 ^ (n + 1)) * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2))
            * ∑ k ∈ Finset.range (n + 1), (b1 / Real.sqrt b2) ^ k
""",
)

SIGN_STEP = Claim(
    name="sign_step",
    credit=True,
    used_by=("calculus.Elementwise.entry (sign descent / Lion, undamped: entries are exactly +-1 off zero, exponent 0 "
             "under `sign arguments nonzero`)"),
    statement=("sign(x) has absolute value exactly 1 for x != 0 (and 0 at 0), and sign(c x) = sign(x) for c > 0 "
               "(degree-0 homogeneity). Lion's step is sign(b1 m + (1 - b1) g) with the executed momentum "
               "m_{t+1} = b2 m_t + (1 - b2) g_t: the argument is linear in the gradient sequence, so scaling "
               "every gradient by c = N^gamma leaves the step unchanged (entry exponent 0, no damping)."),
    terms=((("grad", F(0)),),),
    lean_identity="""
(∀ (x : ℝ) (hp_sign_arguments_nonzero : x ≠ 0), ⟪|((SignType.sign x : SignType) : ℝ)|⟫ = 1) ∧
(∀ (x c : ℝ) (hd_positive_rescaling : 0 < c), SignType.sign (c * x) = SignType.sign x)
""",
    lean_scaling="""
∀ (b1 b2 N γ : ℝ) (hd_positive_rescaling : 0 < N),
  ∀ (g m m' : ℕ → ℝ) (hd_zero_state : m 0 = 0) (hd_zero_state : m' 0 = 0)
    (hd_moment_update : ∀ t, m (t + 1) = b2 * m t + (1 - b2) * g t)
    (hd_moment_update : ∀ t, m' (t + 1) = b2 * m' t + (1 - b2) * (N ^ γ * g t)),
    ∀ t : ℕ,
      ((SignType.sign (b1 * m' t + (1 - b1) * (N ^ γ * g t)) : SignType) : ℝ)
        = N ^ ({c0_grad} * γ) * ((SignType.sign (b1 * m t + (1 - b1) * g t) : SignType) : ℝ)
""",
    rests=(NONZERO_SIGN_ARGUMENTS,),
)

# ------------------------------------------------------------------------------------------------ Identity

SGD_MOMENTUM = Claim(
    name="sgd_momentum",
    credit=True,
    used_by="calculus.Identity.entry (SGD: Q(G) = G, entry g; the update is homogeneous of degree 1 in the gradient)",
    statement=("The executed SGD momentum buffer m_{t+1} = b m_t + g_t (zero-initialised) is the exact weighted "
               "sum m_t = sum_{j<t} b^(t-1-j) g_j, so the update is linear: scaling every gradient by "
               "c = N^gamma scales the update by c (degree 1, entry exponent = gradient exponent, "
               "`noise_powers` e = 1), unlike the normalising transforms (degree 0)."),
    terms=((("grad", F(1)),),),
    lean_identity="""
∀ (b : ℝ) (g m : ℕ → ℝ) (hd_zero_state : m 0 = 0) (hd_moment_update : ∀ t, m (t + 1) = b * m t + g t),
  ∀ t : ℕ, m t = ∑ j ∈ Finset.range t, b ^ (t - 1 - j) * g j
""",
    lean_scaling="""
∀ (b N γ : ℝ) (hd_positive_rescaling : 0 < N),
  ∀ (g m m' : ℕ → ℝ) (hd_zero_state : m 0 = 0) (hd_zero_state : m' 0 = 0)
    (hd_moment_update : ∀ t, m (t + 1) = b * m t + g t)
    (hd_moment_update : ∀ t, m' (t + 1) = b * m' t + N ^ γ * g t),
    ∀ t : ℕ, m' t = N ^ ({c0_grad} * γ) * m t
""",
)

# ------------------------------------------------------------------------------------------------ eps

ADAM_DAMPING = Claim(
    name="adam_damping",
    credit=True,
    used_by=("calculus.Elementwise.eps (Adam, Adam-mini: eps is added to sqrt(v), exponent = gradient's; Adafactor: "
             "eps1 added to g^2, twice that)"),
    statement=("The quantity Adam's eps is added to, sqrt(v_t/(1 - b2^t)) with the executed zero-initialised "
               "second-moment EMA v_t = b2 v + (1 - b2) g^2, is homogeneous of degree 1 in the gradient "
               "sequence: scaling every gradient by c = N^gamma scales it by c (scaling reading, exponent "
               "= the gradient's). The bias-corrected second moment under the root, v_t/(1 - b2^t), is "
               "homogeneous of degree 2 (exact, the identity), and so are the other executed estimators when "
               "eps1 scales as g^2: Adafactor's V = R C^T / sum R (R, C the EMAs of the row and column sums "
               "of g^2 + eps1; any c, V = 0 while R = 0) and Adam-mini's row and column EMAs of mean(g^2 + eps1). "
               "Adafactor adds eps1 to g^2, so `Elementwise.eps` multiplies the exponent by `power` = 2 there. "
               "So eps must be of the same order as the gradient for the damped ratio to be scale-free "
               "(`adam_step_bound`'s scaling reading). On the executed update (`Ops.adamUpdate`, which "
               "`Elementwise.execute` runs) scaling every gradient by c > 0 is dividing eps by c, scaling lr and "
               "eps with c scales the step by c, and with eps fixed the update on gradients c g is (c / eps) m up "
               "to (c / eps)^2 |m| sqrt v, m and v the bias-corrected moments of g: an eps too large for the "
               "gradient makes Adam momentum SGD with lr / eps. Two-sided, for the entrywise second moment: "
               "gradients with s <= |g_t| <= K s at every step (K >= 1 fixed, `gradient within a fixed ratio of its "
               "scale`) keep sqrt(v_t/(1 - b2^t)) in [s, K s], so it is Theta of the gradient's scale; the factored "
               "and block readings rest on their degree-2 homogeneity identities above."),
    terms=((("grad", F(1)),),),
    betas=(B2_RANGE,),     # of the scaling reading; the factored conjuncts hold for every b2
    lean_identity="""
(∀ (b2 c : ℝ) (g v v' : ℕ → ℝ) (hd_zero_state : v 0 = 0) (hd_zero_state : v' 0 = 0)
    (hd_moment_update : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2)
    (hd_moment_update : ∀ t, v' (t + 1) = b2 * v' t + (1 - b2) * (c * g t) ^ 2),
    ∀ t : ℕ, v' t / (1 - b2 ^ t) = c ^ 2 * (v t / (1 - b2 ^ t))) ∧
  (∀ (b2 : ℝ) (m n : ℕ) (c e : ℝ) (g : ℕ → Fin m → Fin n → ℝ) (R R' : ℕ → Fin m → ℝ) (C C' : ℕ → Fin n → ℝ)
    (hd_zero_state : ∀ i, R 0 i = 0) (hd_zero_state : ∀ i, R' 0 i = 0)
    (hd_zero_state : ∀ j, C 0 j = 0) (hd_zero_state : ∀ j, C' 0 j = 0)
    (hd_moment_update : ∀ t i, R (t + 1) i = b2 * R t i + (1 - b2) * ∑ j, (g t i j ^ 2 + e))
    (hd_moment_update : ∀ t i, R' (t + 1) i = b2 * R' t i + (1 - b2) * ∑ j, ((c * g t i j) ^ 2 + c ^ 2 * e))
    (hd_moment_update : ∀ t j, C (t + 1) j = b2 * C t j + (1 - b2) * ∑ i, (g t i j ^ 2 + e))
    (hd_moment_update : ∀ t j, C' (t + 1) j = b2 * C' t j + (1 - b2) * ∑ i, ((c * g t i j) ^ 2 + c ^ 2 * e)),
    ∀ (t : ℕ) (i : Fin m) (j : Fin n),
      (R' t i / ∑ k, R' t k) * C' t j / (1 - b2 ^ t) = c ^ 2 * ((R t i / ∑ k, R t k) * C t j / (1 - b2 ^ t))) ∧
  (∀ (b2 : ℝ) (m n : ℕ) (c e : ℝ) (g : ℕ → Fin m → Fin n → ℝ) (v v' : ℕ → Fin m → ℝ) (w w' : ℕ → Fin n → ℝ)
    (hd_zero_state : ∀ i, v 0 i = 0) (hd_zero_state : ∀ i, v' 0 i = 0)
    (hd_zero_state : ∀ j, w 0 j = 0) (hd_zero_state : ∀ j, w' 0 j = 0)
    (hd_moment_update : ∀ t i, v (t + 1) i = b2 * v t i + (1 - b2) * ((∑ j, (g t i j ^ 2 + e)) / n))
    (hd_moment_update : ∀ t i, v' (t + 1) i = b2 * v' t i + (1 - b2) * ((∑ j, ((c * g t i j) ^ 2 + c ^ 2 * e)) / n))
    (hd_moment_update : ∀ t j, w (t + 1) j = b2 * w t j + (1 - b2) * ((∑ i, (g t i j ^ 2 + e)) / m))
    (hd_moment_update : ∀ t j, w' (t + 1) j = b2 * w' t j + (1 - b2) * ((∑ i, ((c * g t i j) ^ 2 + c ^ 2 * e)) / m)),
    ∀ t : ℕ, (∀ i, v' t i / (1 - b2 ^ t) = c ^ 2 * (v t i / (1 - b2 ^ t))) ∧
      (∀ j, w' t j / (1 - b2 ^ t) = c ^ 2 * (w t j / (1 - b2 ^ t)))) ∧
  (∀ (b1 b2 eps c : ℝ) (hd_positive_rescaling : 0 < c), ∀ (a : ℕ → ℝ) (t : ℕ),
    Ops.adamUpdate b1 b2 eps (fun k => c * a k) t = Ops.adamUpdate b1 b2 (eps / c) a t) ∧
  (∀ (b1 b2 epsBar etaBar c : ℝ) (hd_positive_rescaling : 0 < c), ∀ (a : ℕ → ℝ) (t : ℕ),
    (etaBar * c) * Ops.adamUpdate b1 b2 (epsBar * c) (fun k => c * a k) t =
      c * (etaBar * Ops.adamUpdate b1 b2 epsBar a t)) ∧
  (∀ (b1 b2 eps c : ℝ), 0 < eps → ∀ (hd_positive_rescaling : 0 < c), ∀ (a : ℕ → ℝ) (t : ℕ),
    |Ops.adamUpdate b1 b2 eps (fun k => c * a k) t - (c / eps) * ∑ k : Fin t, Ops.emaWeights b1 t k * a (k + 1)| ≤
      (c ^ 2 / eps ^ 2) * |∑ k : Fin t, Ops.emaWeights b1 t k * a (k + 1)| *
        Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * a (k + 1) ^ 2)) ∧
  ∀ (K s : ℝ) (hd_bound_constant : 0 < K) (hd_bound_constant : 1 ≤ K) (b2 : ℝ)
    (hf_optimizer_betas : 0 ≤ b2) (hf_optimizer_betas : b2 < 1) (g v : ℕ → ℝ) (hd_zero_state : v 0 = 0)
    (hd_moment_update : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2)
    (hp_gradient_within_a_fixed_ratio_of_its_scale : ∀ t, s ≤ |g t| ∧ |g t| ≤ K * s), ∀ n : ℕ,
    s ≤ ⟪Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1)))⟫ ∧ ⟪Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1)))⟫ ≤ K * s
""",
    lean_scaling=f"""
∀ (b2 : ℝ), {beta_hypotheses((B2_RANGE,))} →
  ∀ (N γ : ℝ) (hd_positive_rescaling : 0 < N),
    ∀ (g v v' : ℕ → ℝ) (hd_zero_state : v 0 = 0) (hd_zero_state : v' 0 = 0)
      (hd_moment_update : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2)
      (hd_moment_update : ∀ t, v' (t + 1) = b2 * v' t + (1 - b2) * (N ^ γ * g t) ^ 2),
      ∀ t : ℕ, Real.sqrt (v' t / (1 - b2 ^ t)) = N ^ ({{c0_grad}} * γ) * Real.sqrt (v t / (1 - b2 ^ t))
""",
    rests=(BOUNDED_GRADIENT_RATIO,),
)

ORTHOGONAL_DAMPING = Claim(
    name="orthogonal_damping",
    credit=True,
    used_by=("calculus.Orthogonal.eps (Muon: x = G / (||G||_F + eps) before Newton-Schulz, "
             "`torch_optim.orthogonalise`), calculus.Grafted.eps (the grafting damping normalises ||Q2(G)||_F), "
             "dual.Dual.eps (each block's G / (||G||_F + eps))"),
    statement=("The executed Muon input normalisation X = G / (||G||_F + eps) is invariant under "
               "G -> c G, eps -> c eps for c > 0 (entrywise c G_ij / (||c G||_F + c eps) = G_ij / (||G||_F + eps)); "
               "||G||_F = sqrt(sum_ij G_ij^2) is homogeneous of degree 1, so eps tracks the Frobenius norm, "
               "whose exponent is `entry_frobenius`. Scaling reading: if ||G||_F scales by "
               "N^frob and eps by N^(frob), the damped norm ||G||_F + eps scales by N^frob. About the "
               "mathematical normalisation, not an executable op (the executed `orthogonalise` also runs "
               "Newton-Schulz, a separate item)."),
    terms=((("frob", F(1)),),),
    lean_identity="""
∀ (m n : ℕ) (G : Fin m → Fin n → ℝ) (c ε : ℝ) (hd_positive_rescaling : 0 < c),
  ∀ i j, c * G i j / (Real.sqrt (∑ i', ∑ j', (c * G i' j') ^ 2) + c * ε)
    = G i j / (Real.sqrt (∑ i', ∑ j', G i' j' ^ 2) + ε)
""",
    lean_scaling="""
∀ (N Fr x ε₀ : ℝ), 0 < N →
  N ^ Fr * x + N ^ ({c0_frob} * Fr) * ε₀ = N ^ Fr * (x + ε₀)
""",
)

KRONECKER_DAMPING = Claim(
    name="kronecker_damping",
    used_by=("calculus.Kronecker.eps (Shampoo: eps is added to the eigenvalues of L and R, "
             "`calculus.Kronecker.inverse_root`; exponent = lambda's)"),
    statement=("Shampoo's damped inverse root of an eigenvalue is f(lambda) = (lambda + eps)^-e. The eigenvalue "
               "lambda = sigma^2 is homogeneous of degree 2 in the gradient (`gram_eigenvalue`), so eps must be "
               "of degree 2 as well: scaling G by c and eps by c^2 gives f_{c^2 eps}(c^2 lambda) = c^-2e "
               "f_eps(lambda) (exact, any real c, lambda + eps > 0: torch's root of a negative or zero base is NaN or "
               "inf), i.e. the damped step Q(c G) = c^(1 - 2e) Q(G) is the undamped one's scaling. Scaling "
               "reading: if lambda scales by N^lam and eps by N^lam, lambda + eps scales by N^lam."),
    terms=((("lam", F(1)),),),
    lean_identity="""
∀ (c lam ε e : ℝ), 0 < lam + ε →
  (c ^ 2 * lam + c ^ 2 * ε) ^ (-e) = (c ^ 2) ^ (-e) * (lam + ε) ^ (-e)
""",
    lean_scaling="""
∀ (N ℓ x ε₀ : ℝ), 0 < N →
  N ^ ℓ * x + N ^ ({c0_lam} * ℓ) * ε₀ = N ^ ℓ * (x + ε₀)
""",
)

GRAFT_NORM = Claim(
    name="graft_norm",
    credit=True,
    used_by="calculus.Grafted.entry (Q1#Q2: the step has the direction of Q2 and the Frobenius norm of Q1)",
    statement=("Grafting rescales the direction B = Q2(G) to the Frobenius norm of A = Q1(G): the step "
               "S = (||A||_F / ||B||_F) B has ||S||_F = ||A||_F exactly wherever it executes (B != 0, or A = 0 with "
               "S = 0; `Grafted.execute` refuses B = 0 with A != 0). So the RMS of S's entries is the RMS "
               "of A's: with entries of scale N^norm_entry for Q1 the grafted step's entry scale is the same "
               "(`Grafted.entry` = Q1's). This is the Frobenius (RMS-entry) statement. The step's action on its "
               "inputs, which sets the lr, is not read from Frobenius ~ spectral at low stable rank (Qiu et al. "
               "B.4): S is a positive multiple of B, so the engine reads it from Q2's structure and rank cap "
               "(`rules.update_gains`). About mathematical matrices, not an executable op."),
    terms=((("norm_entry", F(1)),),),
    lean_identity="""
∀ (m n : ℕ) (A B : Fin m → Fin n → ℝ) (hf_graft_direction : (∑ i, ∑ j, B i j ^ 2 ≠ 0 ∨ ∑ i, ∑ j, A i j ^ 2 = 0)),
  ⟪Real.sqrt (∑ i, ∑ j, (Real.sqrt (∑ i', ∑ j', A i' j' ^ 2) / Real.sqrt (∑ i', ∑ j', B i' j' ^ 2) * B i j) ^ 2)⟫
    = Real.sqrt (∑ i, ∑ j, A i j ^ 2)
""",
    lean_scaling="""
∀ (N s fi fo : ℝ), 0 < N →
  Real.sqrt (N ^ fo * N ^ fi * (N ^ s) ^ 2 / (N ^ fo * N ^ fi)) = N ^ ({c0_norm_entry} * s)
""",
)

# a rank-one gradient a b^T in bases whose first columns are a / |a| and b / |b| (its own eigenbases)
_OWN_EIGENBASES = """∀ (m n : ℕ) (a : Fin (m + 1) → ℝ) (b : Fin (n + 1) → ℝ), a ≠ 0 → b ≠ 0 →
  ∀ (QL : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ) (QR : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ)
    (hd_orthogonal_basis : Matrix.transpose QL * QL = 1) (hd_orthogonal_basis : Matrix.transpose QR * QR = 1)
    (hd_leading_vector : ∀ i, QL i 0 = a i / Real.sqrt (dotProduct a a))
    (hd_leading_vector : ∀ j, QR j 0 = b j / Real.sqrt (dotProduct b b)),
    ∀ (G : Matrix (Fin (m + 1)) (Fin (n + 1)) ℝ) (hd_outer_product : G = Matrix.vecMulVec a b),"""
# its sign step rotated back is the unit rank-one (a / |a|)(b / |b|)^T
_UNIT_RANK_ONE_STEP = """∀ i j, (QL
          * Matrix.of (fun k l => ((SignType.sign ((Matrix.transpose QL * G * QR) k l) : SignType) : ℝ))
          * Matrix.transpose QR) i j
        = a i / Real.sqrt (dotProduct a a) * (b j / Real.sqrt (dotProduct b b))"""

ROTATED_RANK_ONE = Claim(
    name="rotated_rank_one",
    used_by=("Core/Structure.lean (SOAP, two-sided, rank one, spread 0: Q(G) = u v^T with unit u, v, an aligned step; "
             "its entries, the r = 1, sing = 1 case of `spectral_entry_scale`, are `rotated_damping` at spread 0)"),
    statement=("SOAP (Adam in the eigenbasis of L = G G^T and R = G^T G) on a rank-one G = a b^T (a, b nonzero), "
               "with eigenbases QL, QR (orthogonal) whose leading eigenvectors are a/|a| and b/|b|: the rotated "
               "gradient QL^T G QR has the single nonzero entry |a||b| at (0, 0) (exact); its entrywise sign "
               "(Adam's first step at eps = 0, and sign descent's step) is the single entry 1; rotating back, "
               "QL (sign) QR^T = (a/|a|)(b/|b|)^T, a rank-one matrix with unit singular value, whose Frobenius "
               "norm is 1 (`spectral_entry_scale`, r = 1, sigma = 1). This is the model of the rule with "
               "spread 0 on both sides. "
               "Round 3, what `spread` measures (SOAP's first step, zero-initialised EMAs, i.e. the Adam ratio "
               "Phi(x) = x / (sqrt(x^2) + eps) of the rotated gradient R = QL^T G QR, rotated back): (1) for ANY "
               "orthogonal bases QL, QR (square, Q^T Q = 1), any G and eps >= 0, the step S = QL Phi(R) QR^T has "
               "||S||_F^2 = sum_kl Phi(R_kl)^2 <= #{R_kl != 0}, with equality at eps = 0 (a count of the rotated "
               "gradient's nonzero entries; with eps > 0 a soft count of the entries above eps). At eps = 0 the "
               "statement uses Lean's convention 0 / 0 = 0, so Phi(0) = 0; the executed torch formula gives NaN "
               "there (0 / 0), so the eps = 0 case is a limit statement for the executed code (eps -> 0+, where "
               "Phi(0) = 0 for every eps > 0). ||R||_F = ||G||_F; and G = QL D QR^T gives R = D. So in PAIRED "
               "singular bases of a rank-r G (columns u_k of QL and v_k of QR with G v_k = sigma_k u_k, e.g. the "
               "bases `eigh` returns when the nonzero singular values are distinct, up to order and sign) R has r "
               "nonzero entries and the count is r. `eigh` chooses QL and QR independently inside a repeated "
               "eigenspace: a singular value of multiplicity d then gives a d x d block sigma O with O an arbitrary "
               "orthogonal matrix (QL_block^T U_block V_block^T QR_block), generically dense, so the count is up "
               "to the sum of d^2 over the blocks: a flat spectrum of rank r (G = sigma U V^T) gives up to r^2 "
               "(r^2 generically; measured on the executed SOAP: rank 4, 16 entries, ||S||_F^2 = 16). "
               "The rule's entry reading -(fan_out (1 - s_L) + fan_in (1 - s_R))/2 is the RMS of S's m n entries "
               "exactly when this count n_eff = ||S||_F^2 equals fan_out^s_L fan_in^s_R: that is the identity "
               "defining `spread`; since 1 <= n_eff <= m n for G != 0 at eps = 0, only s_L fan_out + s_R fan_in in "
               "[0, fan_out + fan_in] is constrained (each spread in [0, 1] is the natural range). (2) Rank-one "
               "G = a b^T in ANY bases: R = x y^T with x = QL^T a, y = QR^T b, the sign step is the rank-one "
               "(QL sign x)(QR sign y)^T with ||S||_F^2 = #{x != 0} #{y != 0}: the two sides separate exactly, "
               "fan_out^s_L = #{x != 0} and fan_in^s_R = #{y != 0} (so a per-side spread is the exact "
               "parameterisation); it acts on the example's input b as S b = (QL sign x) sum_l |y_l| (coherent, "
               "like sign descent). Theory values: s = 0 for the gradient's own eigenbases (rank one: x = |a| e_0; "
               "rank r with paired bases, i.e. distinct nonzero singular values: s_L fan_out + s_R fan_in = log_N r; "
               "a flat rank-r spectrum: up to log_N r^2), s = 1 on a side whose basis is generic for the "
               "current gradient (e.g. stale bases between refreshes: x dense), and when x, y are flat on their "
               "supports the rotated entries are |a||b| / sqrt(#x #y), which is the rule's eps reading with the "
               "rotated fans scaled by (1 - spread) (a consequence of (2), not a separate Lean statement). The "
               "measured (0.75, 0.2) with EMA statistics and Adam's time-averaged second moment is not fixed by "
               "this theory (it depends on how the gradients' directions spread over the statistics' "
               "eigenbases): it stays a structural input. (3) One-sided (left rotation only) on a rank-one G with "
               "QL's first column a/|a|: the sign step is (a/|a|) sign(b)^T with ||S||_F^2 = #{b != 0}: the "
               "rotated side collects into one coordinate, the unrotated side keeps Adam's dense +-1 entries "
               "(the one-sided rule's rotated_in = 1). About mathematical matrices, not an executable op "
               "(tests/test_claims_calculus.py checks (1) on the executed `torch_optim` SOAP at step 1)."),
    terms=(),
    facts={"own_eigenbasis_sign_step_is_unit_rank_one": _OWN_EIGENBASES + "\n      " + _UNIT_RANK_ONE_STEP},
    lean_identity="\n(" + _OWN_EIGENBASES + """
      (∀ i j, (Matrix.transpose QL * G * QR) i j
          = if i = 0 ∧ j = 0 then Real.sqrt (dotProduct a a) * Real.sqrt (dotProduct b b) else 0) ∧
      (∀ i j, ((SignType.sign ((Matrix.transpose QL * G * QR) i j) : SignType) : ℝ)
          = if i = 0 ∧ j = 0 then 1 else 0) ∧
      (""" + _UNIT_RANK_ONE_STEP + """)) ∧
(∀ (m n : ℕ) (G : Matrix (Fin m) (Fin n) ℝ) (QL : Matrix (Fin m) (Fin m) ℝ) (QR : Matrix (Fin n) (Fin n) ℝ)
  (hd_orthogonal_basis : Matrix.transpose QL * QL = 1)
  (hd_orthogonal_basis : Matrix.transpose QR * QR = 1), ∀ (eps : ℝ) (hf_nonnegative_eps : 0 ≤ eps),
  (∑ i, ∑ j, (QL * Matrix.of (fun k l => (Matrix.transpose QL * G * QR) k l
        / (Real.sqrt ((Matrix.transpose QL * G * QR) k l ^ 2) + eps)) * Matrix.transpose QR) i j ^ 2
      = ∑ k, ∑ l, ((Matrix.transpose QL * G * QR) k l
          / (Real.sqrt ((Matrix.transpose QL * G * QR) k l ^ 2) + eps)) ^ 2) ∧
  (∑ k, ∑ l, ((Matrix.transpose QL * G * QR) k l / (Real.sqrt ((Matrix.transpose QL * G * QR) k l ^ 2) + eps)) ^ 2
      ≤ ∑ k, ∑ l, (if (Matrix.transpose QL * G * QR) k l ≠ 0 then (1 : ℝ) else 0)) ∧
  (eps = 0 → ∑ k, ∑ l, ((Matrix.transpose QL * G * QR) k l
          / (Real.sqrt ((Matrix.transpose QL * G * QR) k l ^ 2) + eps)) ^ 2
      = ∑ k, ∑ l, (if (Matrix.transpose QL * G * QR) k l ≠ 0 then (1 : ℝ) else 0)) ∧
  (∑ k, ∑ l, (Matrix.transpose QL * G * QR) k l ^ 2 = ∑ i, ∑ j, G i j ^ 2) ∧
  (∀ D : Matrix (Fin m) (Fin n) ℝ, ∀
  (hd_basis_coordinates : G = QL * D * Matrix.transpose QR), Matrix.transpose QL * G * QR = D)) ∧
(∀ (m n : ℕ) (a : Fin m → ℝ) (b : Fin n → ℝ) (QL : Matrix (Fin m) (Fin m) ℝ) (QR : Matrix (Fin n) (Fin n) ℝ)
  (hd_orthogonal_basis : Matrix.transpose QL * QL = 1) (hd_orthogonal_basis : Matrix.transpose QR * QR = 1),
  (∀ k l, (Matrix.transpose QL * Matrix.vecMulVec a b * QR) k l
      = Matrix.mulVec (Matrix.transpose QL) a k * Matrix.mulVec (Matrix.transpose QR) b l) ∧
  (∀ i j, (QL * Matrix.of (fun k l =>
        ((SignType.sign ((Matrix.transpose QL * Matrix.vecMulVec a b * QR) k l) : SignType) : ℝ))
        * Matrix.transpose QR) i j
      = Matrix.mulVec QL (fun k => ((SignType.sign (Matrix.mulVec (Matrix.transpose QL) a k) : SignType) : ℝ)) i
        * Matrix.mulVec QR (fun l => ((SignType.sign (Matrix.mulVec (Matrix.transpose QR) b l) : SignType) : ℝ)) j) ∧
  (∑ i, ∑ j, (QL * Matrix.of (fun k l =>
        ((SignType.sign ((Matrix.transpose QL * Matrix.vecMulVec a b * QR) k l) : SignType) : ℝ))
        * Matrix.transpose QR) i j ^ 2
      = (∑ k, if Matrix.mulVec (Matrix.transpose QL) a k ≠ 0 then (1 : ℝ) else 0)
        * ∑ l, if Matrix.mulVec (Matrix.transpose QR) b l ≠ 0 then (1 : ℝ) else 0) ∧
  (∀ i, ∑ j, (QL * Matrix.of (fun k l =>
        ((SignType.sign ((Matrix.transpose QL * Matrix.vecMulVec a b * QR) k l) : SignType) : ℝ))
        * Matrix.transpose QR) i j * b j
      = Matrix.mulVec QL (fun k => ((SignType.sign (Matrix.mulVec (Matrix.transpose QL) a k) : SignType) : ℝ)) i
        * ∑ l, |Matrix.mulVec (Matrix.transpose QR) b l|)) ∧
∀ (m n : ℕ) (a : Fin (m + 1) → ℝ) (b : Fin n → ℝ), a ≠ 0 →
  ∀ QL : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ, ∀ (hd_orthogonal_basis : Matrix.transpose QL * QL = 1)
    (hd_leading_vector : ∀ i, QL i 0 = a i / Real.sqrt (dotProduct a a)),
    (∀ i j, (QL * Matrix.of (fun k l =>
          ((SignType.sign ((Matrix.transpose QL * Matrix.vecMulVec a b) k l) : SignType) : ℝ))) i j
        = a i / Real.sqrt (dotProduct a a) * ((SignType.sign (b j) : SignType) : ℝ)) ∧
    ∑ i, ∑ j, (QL * Matrix.of (fun k l =>
          ((SignType.sign ((Matrix.transpose QL * Matrix.vecMulVec a b) k l) : SignType) : ℝ))) i j ^ 2
      = ∑ j, if b j ≠ 0 then (1 : ℝ) else 0
""",
)

ROTATED_DAMPING = Claim(
    name="rotated_damping",
    conditional_on=("the step-1 reading holding at later steps (EMA statistics, stale bases)", "the spread reduction"),
    used_by=("calculus.Rotated.eps (SOAP, rank one: eps is added to the rotated entry, g + the rotated sides' "
             "fans / 2), calculus.Rotated._rotated (the norm a rotation collects into one coordinate) and "
             "calculus.Rotated.also_reads (SOAP's step bound, which its flat model does not read)"),
    statement=("SOAP's first step as executed (`Rotated.execute` at t = 1: zero-initialised "
               "EMAs, so the bias-corrected first moment is G and the second moment the squared rotated gradient "
               "R*R; step QL (R / (sqrt(R^2) + eps)) QR^T entrywise; the eigenbases do not depend on the eps "
               "added to L and R before `eigh`) on a rank-one G = a b^T (a, b nonzero), eigenbases whose leading "
               "vectors are a/|a| and b/|b| (`rotated_rank_one`), eps > 0. Two-sided: the step is exactly "
               "(|a||b| / (|a||b| + eps)) (a/|a|)(b/|b|)^T: eps is compared with the single rotated entry "
               "|a||b| = ||G||_F. One-sided (left rotation only, the right side unrotated): the rotated gradient "
               "QL^T G has the single nonzero row |a| b, and the step's entry (i, j) is exactly "
               "(a_i/|a|) |a| b_j / (|a| |b_j| + eps): eps is compared with |a| |b_j|, the gradient's entry "
               "times the rotated side's collected norm (right-only is the transpose). Exponent reading (eps "
               "must track the quantity it is added to): |a| = sqrt(m) alpha, |b| = sqrt(n) beta with entry "
               "scale g = alpha beta give grad + rotated_out/2 + rotated_in/2, with rotated_out = fan_out "
               "(rotated left side) or 0 (unrotated), likewise rotated_in. The rule also passes the rotated fans "
               "scaled by (1 - spread) for SOAP with full-rank EMA statistics (`Rotated.spread`): that "
               "reduction is an assumption, not covered (the identity is the spread-0, rank-one case). The "
               "full-rank two-sided case (eps on the singular values) is not this claim. About the mathematical "
               "transform (Mathlib matrices); tests/test_claims_calculus.py compares the two-sided formula with "
               "the executed `torch_optim` code (the one-sided variant is not executed anywhere). Blocked "
               "SOAP (the rule passes block sizes: rotated_out = the block's fan) is covered by applying the "
               "identity per block (each block is its own rank-one problem with its own bases). The claim is "
               "about step 1 (zero EMAs, fresh bases), the fixed-basis bound below reaches the steps before the first refresh; that the "
               "same reading holds at every later step (EMA statistics, stale bases) is an assumption. torch's `eigh` orders the eigenvectors differently "
               "(ascending eigenvalues) and with arbitrary signs; the step is invariant under reordering and "
               "sign flips of the basis vectors, which is checked numerically only (not proved: the executed "
               "step matches the formula in test_executed_soap_first_step_damping). While the bases are unchanged since "
               "the state began (the first `every` steps), the executed step is Adam in the slots of the rotated "
               "gradient (m is linear in G, v accumulates the rotated squares): every slot obeys `adam_step_bound`'s "
               "bound B (0 <= b1 < 1, 0 <= b2 < 1, b2 > 0 unless b1 = 0) and, the bases orthogonal, "
               "||S||_F^2 <= m n B^2. Outside that domain it is unbounded (at b2 = 0 < b1 a dying row reads a1 g / "
               "eps). Past the first refresh with b1 > 0, m (kept in the original coordinates) and v (per slot of the "
               "bases then current) pair an older lag with another slot's second moment and the step is not "
               "bounded (`STABLE_EIGENBASES`); at b1 = 0 it is: m is the current gradient and v >= (1 - b2) R^2 in "
               "the current bases, so ||S||_F^2 <= m n (1 - b2^t) / (1 - b2) for bases changing every step."),
    terms=((("grad", F(1)), ("rotated_out", F(1, 2)), ("rotated_in", F(1, 2))),),
    betas=ADAM_BOUND_BETAS,
    lean_identity=f"""
(∀ (m n : ℕ) (a : Fin (m + 1) → ℝ) (b : Fin (n + 1) → ℝ), a ≠ 0 → b ≠ 0 → ∀ ε : ℝ, 0 < ε →
  ∀ (QL : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ) (QR : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ)
    (hd_orthogonal_basis : Matrix.transpose QL * QL = 1) (hd_orthogonal_basis : Matrix.transpose QR * QR = 1)
    (hd_leading_vector : ∀ i, QL i 0 = a i / Real.sqrt (dotProduct a a))
    (hd_leading_vector : ∀ j, QR j 0 = b j / Real.sqrt (dotProduct b b)),
    ∀ (G : Matrix (Fin (m + 1)) (Fin (n + 1)) ℝ) (hd_outer_product : G = Matrix.vecMulVec a b),
      (∀ i j, (QL * Matrix.of (fun k l => (Matrix.transpose QL * G * QR) k l
            / (Real.sqrt ((Matrix.transpose QL * G * QR) k l ^ 2) + ε)) * Matrix.transpose QR) i j
        = Real.sqrt (dotProduct a a) * Real.sqrt (dotProduct b b)
            / (Real.sqrt (dotProduct a a) * Real.sqrt (dotProduct b b) + ε)
          * (a i / Real.sqrt (dotProduct a a) * (b j / Real.sqrt (dotProduct b b)))) ∧
      (∀ i j, (QL * Matrix.of (fun k l => (Matrix.transpose QL * G) k l
            / (Real.sqrt ((Matrix.transpose QL * G) k l ^ 2) + ε))) i j
        = a i / Real.sqrt (dotProduct a a)
          * (Real.sqrt (dotProduct a a) * b j / (Real.sqrt (dotProduct a a) * |b j| + ε))))
∧ (
∀ (b1 b2 ε : ℝ), {ADAM_BETAS} → ∀ (hf_nonnegative_eps : 0 ≤ ε),
  ∀ (m n : ℕ) (G Mo : ℕ → Matrix (Fin m) (Fin n) ℝ) (V : ℕ → Matrix (Fin m) (Fin n) ℝ)
    (hd_zero_state : Mo 0 = 0) (hd_zero_state : V 0 = 0),
    ∀ (QL : Matrix (Fin m) (Fin m) ℝ) (QR : Matrix (Fin n) (Fin n) ℝ)
      (hd_orthogonal_basis : Matrix.transpose QL * QL = 1) (hd_orthogonal_basis : Matrix.transpose QR * QR = 1)
      (hd_moment_update : ∀ t, Mo (t + 1) = b1 • Mo t + (1 - b1) • G t)
      (hd_moment_update : ∀ t i j, V (t + 1) i j = b2 * V t i j + (1 - b2) * (Matrix.transpose QL * G t * QR) i j ^ 2),
      ∀ k : ℕ,
        ∑ i, ∑ j, (QL * Matrix.of (fun a c => (Matrix.transpose QL * Mo (k + 1) * QR) a c / (1 - b1 ^ (k + 1))
            / (Real.sqrt (V (k + 1) a c / (1 - b2 ^ (k + 1))) + ε)) * Matrix.transpose QR) i j ^ 2
          ≤ m * n * ((1 - b1) / (1 - b1 ^ (k + 1)) * Real.sqrt ((1 - b2 ^ (k + 1)) / (1 - b2))
              * ∑ l ∈ Finset.range (k + 1), (b1 / Real.sqrt b2) ^ l) ^ 2
)
∧ (
∀ (b2 ε : ℝ) {_beta_hypotheses(B2_RANGE.lean())} (hf_nonnegative_eps : 0 ≤ ε),
  ∀ (m n : ℕ) (G V : ℕ → Matrix (Fin m) (Fin n) ℝ) (hd_zero_state : V 0 = 0),
    ∀ (QL : ℕ → Matrix (Fin m) (Fin m) ℝ) (QR : ℕ → Matrix (Fin n) (Fin n) ℝ)
      (hd_orthogonal_basis : ∀ t, Matrix.transpose (QL t) * QL t = 1)
      (hd_orthogonal_basis : ∀ t, Matrix.transpose (QR t) * QR t = 1)
      (hd_moment_update : ∀ t i j, V (t + 1) i j = b2 * V t i j + (1 - b2)
        * (Matrix.transpose (QL t) * G t * QR t) i j ^ 2),
      ∀ k : ℕ,
        ∑ i, ∑ j, (QL k * Matrix.of (fun a c => (Matrix.transpose (QL k) * G k * QR k) a c
            / (Real.sqrt (V (k + 1) a c / (1 - b2 ^ (k + 1))) + ε)) * Matrix.transpose (QR k)) i j ^ 2
          ≤ m * n * ((1 - b2 ^ (k + 1)) / (1 - b2))
)
""",
    lean_scaling="""
∀ (N α β fo fi : ℝ), 0 < N →
  Real.sqrt (N ^ fo * (N ^ α) ^ 2) * Real.sqrt (N ^ fi * (N ^ β) ^ 2)
    = N ^ ({c0_grad} * (α + β) + {c0_rotated_out} * fo + {c0_rotated_in} * fi)
""",
)

CLAIMS: tuple[Claim, ...] = (
    ENTRY_FROBENIUS, SPECTRAL_ENTRY_SCALE, DUAL_STEP, MAX_NORM_STEP, TANGENT_DUALITY, FLAT_SINGULAR_VALUE,
    GRAM_EIGENVALUE, KRONECKER_RANK_ONE, KRONECKER_SINGULAR_MAP, ADAM_STEP_BOUND, SHAMPOO_STEP_BOUND, SIGN_STEP,
    SGD_MOMENTUM, ADAM_DAMPING,
    ORTHOGONAL_DAMPING, KRONECKER_DAMPING, GRAFT_NORM, ROTATED_RANK_ONE, ROTATED_DAMPING,
)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
