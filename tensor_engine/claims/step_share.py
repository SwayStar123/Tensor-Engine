"""Step-one entry share and rank window (pro answer P40, reconciled): finite-form criteria behind `attained step
magnitude`, the `orthogonal saturated Newton-Schulz branch` window and the `damped normalisation floor`
(`Proofs/StepShare/`)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "StepShare"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.LinearAlgebra.Matrix.Trace", "Mathlib.Analysis.SpecialFunctions.Sqrt",
                                 "Mathlib.Topology.Instances.Real.Lemmas")
EXTRA_THEOREMS: tuple[str, ...] = ()

# A = sum_i u_i u_i^T, B_X = sum_j x_j^2 v_j v_j^T, B = sum_j v_j v_j^T, m = sum_j x_j v_j
_A = "(∑ i, Matrix.vecMulVec (U i) (U i))"
_BX = "(∑ j, X j ^ 2 • Matrix.vecMulVec (V j) (V j))"
_B = "(∑ j, Matrix.vecMulVec (V j) (V j))"
_M = "(∑ j, X j • V j)"

ENTRY_ATTAINMENT_CRITERION = Claim(
    name="entry_attainment_criterion",
    used_by=("assumptions.ATTAINED_STEP_MAGNITUDE (a special case: its step-one entry share, read off tr(A B_X), "
             "never off a nonzero gradient)"),
    statement=("Step one of a matrix fed by P uses: output rows u_i, input columns v_j in R^P, gradient entries "
               "G_ij = u_i . v_j, tested input x (finite empirical laws). With A = sum_i u_i u_i^T, "
               "B_X = sum_j x_j^2 v_j v_j^T, B = sum_j v_j v_j^T, m = sum_j x_j v_j: (1) tr(A B_X) = "
               "sum_ij x_j^2 G_ij^2; the x^2-weighted share of nonzero entries is positive iff tr(A B_X) > 0 (the "
               "finite form of the entry-attainment criterion 1 - F(0) > 0; its width-limit equivalence is not formalised); "
               "m^T A m = sum_i (sum_j G_ij x_j)^2 <= M tr(A B_X) and tr(A B_X) > 0 implies tr(A B) > 0, so spectral "
               "=> entry => Frobenius attainment (the m^T A m > 0 band criterion itself is not formalised). (2) Neither "
               "converse holds: u = (1, -1), v in {(1, 0), (1, 1)}, x = v_2 (a training coordinate) has G != 0 and "
               "tr(A B) > 0 but zero weighted share (the discrete form of the reconciled counterexample "
               "V = (|Z|, (-Z)_+), X = V_2); u = 1, v = 1, x = +-1 has tr(A B_X) = 2 but m = 0."),
    terms=(),
    lean_identity=f"""
(∀ {{N M P : ℕ}} (U : Fin N → Fin P → ℝ) (V : Fin M → Fin P → ℝ) (X : Fin M → ℝ),
  Matrix.trace ({_A} * {_BX}) = ∑ i, ∑ j, X j ^ 2 * (U i ⬝ᵥ V j) ^ 2 ∧
  (0 < ∑ i, ∑ j, (if U i ⬝ᵥ V j = 0 then 0 else X j ^ 2) ↔ 0 < Matrix.trace ({_A} * {_BX})) ∧
  {_M} ⬝ᵥ Matrix.mulVec {_A} {_M} = ∑ i, (∑ j, (U i ⬝ᵥ V j) * X j) ^ 2 ∧
  {_M} ⬝ᵥ Matrix.mulVec {_A} {_M} ≤ M * Matrix.trace ({_A} * {_BX}) ∧
  (0 < Matrix.trace ({_A} * {_BX}) → 0 < Matrix.trace ({_A} * {_B}))) ∧
(let U : Fin 1 → Fin 2 → ℝ := fun _ => ![1, -1]
 let V : Fin 2 → Fin 2 → ℝ := ![![1, 0], ![1, 1]]
 let X : Fin 2 → ℝ := ![0, 1]
 (∀ j, X j = V j 1) ∧ U 0 ⬝ᵥ V 0 ≠ 0 ∧ 0 < Matrix.trace ({_A} * {_B}) ∧
   (∀ i j, X j ≠ 0 → U i ⬝ᵥ V j = 0) ∧ Matrix.trace ({_A} * {_BX}) = 0) ∧
(let U : Fin 1 → Fin 1 → ℝ := fun _ => ![1]
 let V : Fin 2 → Fin 1 → ℝ := fun _ => ![1]
 let X : Fin 2 → ℝ := ![1, -1]
 Matrix.trace ({_A} * {_BX}) = 2 ∧ {_M} ⬝ᵥ Matrix.mulVec {_A} {_M} = 0)
""",
)

DAMPED_ENTRY_SHARE = Claim(
    name="damped_entry_share",
    used_by="assumptions.ATTAINED_STEP_MAGNITUDE (a special case: the damped step-one entries' weighted magnitude)",
    statement=("Executed step-one damped entries D_k = g_k / (|g_k| + eps) (Adam's bias-corrected first step; "
               "uncorrected moments add beta-dependent factors): for weights w >= 0, a scale r > 0 (e.g. rms(G)), "
               "c > 0, d >= 0 and eps <= d r, a weight share eta on the entries with |g_k| >= c r gives sum_k w_k "
               "D_k^2 >= eta (c / (c + d))^2. Sharp: one entry, g = r = c = d = eps = eta = w = 1 meets the "
               "hypotheses and attains 1/4."),
    terms=(),
    lean_identity="""
(∀ {n : ℕ} (w g : Fin n → ℝ) (r c d ε η : ℝ), (∀ k, 0 ≤ w k) → 0 < r → 0 < c → 0 ≤ d →
  ∀ (hf_nonnegative_eps : 0 ≤ ε), ε ≤ d * r →
  η ≤ ∑ k ∈ Finset.univ.filter (fun k => c * r ≤ |g k|), w k →
  η * (c / (c + d)) ^ 2 ≤ ∑ k, w k * (g k / (|g k| + ε)) ^ 2) ∧
(let w : Fin 1 → ℝ := ![1]
 let g : Fin 1 → ℝ := ![1]
 (1 : ℝ) ≤ ∑ k ∈ Finset.univ.filter (fun k => 1 * 1 ≤ |g k|), w k ∧ (1 : ℝ) ≤ 1 * 1 ∧
   (1 : ℝ) * (1 / (1 + 1)) ^ 2 = ∑ k, w k * (g k / (|g k| + 1)) ^ 2)
""",
)

_NORM = "Real.sqrt (∑ l, s l ^ 2)"

RANK_WINDOW = Claim(
    name="rank_window",
    used_by=("newton_schulz.orthogonal_saturated_branch (a special case: the rank window of its damped values "
             "s_k / (||M||_F + eps), the argument `newton_schulz_spectral` feeds the quintic)"),
    statement=("Over a singular-value sequence s (not derived from a matrix): damped values d_k = s_k / "
               "(sqrt(sum s^2) + eps), s_k >= 0, eps >= 0, floor v0 <= sqrt(sum s^2) / (sqrt(sum s^2) + eps): "
               "(1) #{k : d_k >= delta} delta^2 <= sum_k d_k^2 for any d and delta >= 0; (2) r delta^2 <= v0^2 gives at least one k with d_k >= delta; (3) with s > 0 and "
               "squared condition number <= K (s_k^2 <= K s_l^2), r K delta^2 <= v0^2 gives d_k >= delta on every "
               "positive direction. (4) The endpoint is attained (G = [1], eps = 1, r = K = 1, v0 = delta = 1/2: "
               "d = 1/2), so the conclusion is non-strict; s = (1, 0), eps = 0, v0 = 1, delta = 1/2 (outside (3)'s "
               "hypotheses) illustrates (2): one direction stays below delta."),
    terms=(),
    lean_identity=f"""
(∀ {{r : ℕ}} (d : Fin r → ℝ) (δ : ℝ), 0 ≤ δ →
  ((Finset.univ.filter (fun k => δ ≤ d k)).card : ℝ) * δ ^ 2 ≤ ∑ k, d k ^ 2) ∧
(∀ {{r : ℕ}} (s : Fin r → ℝ) (ε v0 δ : ℝ), 0 < r → ∀ (hd_nonnegative_singular_values : ∀ k, 0 ≤ s k)
  (hf_nonnegative_eps : 0 ≤ ε),
  v0 ≤ {_NORM} / ({_NORM} + ε) → (r : ℝ) * δ ^ 2 ≤ v0 ^ 2 → 0 ≤ v0 →
  ∃ k, δ ≤ s k / ({_NORM} + ε)) ∧
(∀ {{r : ℕ}} (s : Fin r → ℝ) (ε v0 δ K : ℝ), (∀ k, 0 < s k) → ∀ (hf_nonnegative_eps : 0 ≤ ε), 0 ≤ δ → 0 ≤ v0 →
  (∀ k l, s k ^ 2 ≤ K * s l ^ 2) → v0 ≤ {_NORM} / ({_NORM} + ε) → (r : ℝ) * K * δ ^ 2 ≤ v0 ^ 2 →
  ∀ k, δ ≤ s k / ({_NORM} + ε)) ∧
(let s : Fin 1 → ℝ := ![1]
 (1 / 2 : ℝ) ≤ {_NORM} / ({_NORM} + 1) ∧ ((1 : ℕ) : ℝ) * 1 * (1 / 2) ^ 2 ≤ (1 / 2 : ℝ) ^ 2 ∧
   s 0 / ({_NORM} + 1) = 1 / 2) ∧
(let s : Fin 2 → ℝ := ![1, 0]
 (1 : ℝ) ≤ {_NORM} / ({_NORM} + 0) ∧ ((2 : ℕ) : ℝ) * (1 / 2) ^ 2 ≤ (1 : ℝ) ^ 2 ∧
   s 1 / ({_NORM} + 0) < 1 / 2)
""",
)

_SPREAD = "(if (k : ℕ) = 0 then 1 else ((P : ℝ) ^ 3)⁻¹)"
_SPREAD_L = "(if (l : ℕ) = 0 then 1 else ((P : ℝ) ^ 3)⁻¹)"

RANK_FRACTION_SPREAD = Claim(
    name="rank_fraction_spread",
    used_by=("newton_schulz.orthogonal_saturated_branch (what a trace-spread bound gives: a fraction of directions "
             "at delta / sqrt(r), not at the branch's fixed delta)"),
    statement=("Over a real sequence lam_k (read as the eigenvalues of H = A^1/2 B A^1/2, not derived from it; "
               "normalised squared singular values t_k^2 = lam_k / tr H) with tr H > 0 and lam_max <= K tr H / P: for "
               "0 < delta < 1, #{k : t_k^2 >= delta^2 / P} / P >= "
               "(1 - delta^2) / (K - delta^2). It does not establish a fraction at a fixed delta. tr H > 0 is needed "
               "(a hypothesis-necessity example: H = 0 meets the spread bound with no such direction). Conditioning "
               "alone leaves one: lam = (1, P^-3, ..., P^-3) (B = I, A = diag(1, P^-3, ...), both positive definite; "
               "lam_max / (tr H / P) ~ P, so no fixed-K spread bound) has exactly one direction at delta / sqrt(P) "
               "once delta^2 P^2 > 1, a fraction 1 / P."),
    terms=(),
    lean_identity=f"""
(∀ {{P : ℕ}} (lam : Fin P → ℝ) (K δ : ℝ) (hr_at_least_one_term : 0 < P), 0 < ∑ k, lam k →
  (∀ k, lam k ≤ K * (∑ l, lam l) / P) → 0 < δ → δ < 1 →
  (1 - δ ^ 2) / (K - δ ^ 2) ≤ ((Finset.univ.filter (fun k => δ ^ 2 / P ≤ lam k / ∑ l, lam l)).card : ℝ) / P) ∧
(∀ {{P : ℕ}} (K δ : ℝ), 0 < δ → 0 ≤ K →
  (∀ _k : Fin P, (0 : ℝ) ≤ K * (∑ _l : Fin P, (0 : ℝ)) / P) ∧
    (Finset.univ.filter (fun _k : Fin P => δ ^ 2 / P ≤ (0 : ℝ) / ∑ _l : Fin P, (0 : ℝ))).card = 0) ∧
(∀ (P : ℕ) (δ : ℝ), 2 ≤ P → 0 < δ → δ < 1 → 1 < δ ^ 2 * (P : ℝ) ^ 2 →
  (Finset.univ.filter (fun k : Fin P => δ ^ 2 / P ≤ {_SPREAD} / ∑ l : Fin P, {_SPREAD_L})).card = 1)
""",
)

DAMPING_FLOOR_LIMIT = Claim(
    name="damping_floor_limit",
    used_by=("assumptions.NORMALISATION_FLOOR (a special case: the floor from a positive relative Frobenius scale under a "
             "damping on the same scale)"),
    statement=("Relative-scale damping floor, over real sequences: with F_n = ||G_n||_F >= 0, a reference scale "
               "c_n = a_n sqrt(N M) > 0, "
               "F_n / c_n -> s >= 0 and damping eps_n = eps c_n (eps > 0), F_n / (F_n + eps_n) -> s / (s + eps); "
               "for s > 0 it is eventually >= v0 = s / (s + 2 eps), for s = 0 it tends to 0 (no floor). The "
               "unscaled scale may vanish: F_n = c_n = 1 / (n + 1) gives the ratio 1 / (1 + eps) at every n."),
    terms=(),
    lean_identity="""
(∀ (F c : ℕ → ℝ) (s ε : ℝ) (hd_frobenius_norm : ∀ n, 0 ≤ F n), (∀ n, 0 < c n) → 0 ≤ s → 0 < ε →
  Filter.Tendsto (fun n => F n / c n) Filter.atTop (nhds s) →
  Filter.Tendsto (fun n => F n / (F n + ε * c n)) Filter.atTop (nhds (s / (s + ε))) ∧
    (0 < s → ∀ᶠ n in Filter.atTop, s / (s + 2 * ε) ≤ F n / (F n + ε * c n))) ∧
(∀ ε : ℝ, 0 < ε →
  Filter.Tendsto (fun n : ℕ => ((n : ℝ) + 1)⁻¹) Filter.atTop (nhds 0) ∧
    ∀ n : ℕ, ((n : ℝ) + 1)⁻¹ / (((n : ℝ) + 1)⁻¹ + ε * ((n : ℝ) + 1)⁻¹) = 1 / (1 + ε))
""",
)

CLAIMS = (ENTRY_ATTAINMENT_CRITERION, DAMPED_ENTRY_SHARE, RANK_WINDOW, RANK_FRACTION_SPREAD, DAMPING_FLOOR_LIMIT)

__all__ = claim_exports(globals())
